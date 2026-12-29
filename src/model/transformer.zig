//! Zeller Static-Slab Looped/Standard GQA Transformer Trainer (Zero Python, Zero Runtime Malloc).
//!
//! Features:
//! 1. Single contiguous 128-byte TMA-aligned `cudaMalloc` slab with liveness-aliased scratchpads.
//! 2. Exact forward & backward schedule for both standard (`n_passes=1`) and Looped Transformers
//!    (`n_passes>1` weight-shared core layers `[core_start..core_end)`).
//! 3. Optional `--fused-bwd-opt 1` breaking PyTorch's full-gradient-buffer assumption: reuses ONE
//!    shared single-layer `dW` scratchpad (`L`x smaller gradient HBM!) and updates weights in-place
//!    while `W` and `dW` are still hot in L2 cache.
//! 4. Whole-step CUDA Graph capture (`~2 us` host overhead per step, zero host sync!).
//! 5. Zero-copy `mmap` `.safetensors` loader for exact bit-tight parity audits against PyTorch.

const std = @import("std");
const arena = @import("../core/arena.zig");
const cfg_mod = @import("../core/config.zig");
const hal = @import("../hal/cuda.zig");
const dist_hal = @import("../hal/dist.zig");
const st = @import("../core/safetensors.zig");
const stw = @import("../core/safetensors_writer.zig");

const SlabSlice = arena.SlabSlice;
const SlabPlanner = arena.SlabPlanner;
const ScratchPlanner = arena.ScratchPlanner;
const ModelConfig = cfg_mod.ModelConfig;
const Precision = cfg_mod.Precision;

pub const LayerWeights = struct {
    attn_norm: SlabSlice, // [D]
    wqkv: SlabSlice, // [qDim + 2*kvDim, D]
    wo: SlabSlice, // [D, qDim]
    mlp_norm: SlabSlice, // [D]
    w_router: SlabSlice, // [E, D] when isMoe(), else empty
    w_gu: SlabSlice, // [2*FF, D] dense OR [E, 2*FF_exp, D] MoE
    w_down: SlabSlice, // [D, FF] dense OR [E, D, FF_exp] MoE
};

pub const SlotActivations = struct {
    h_in: SlabSlice, // [BT, D]
    attn_rstd: SlabSlice, // [BT] f32
    q: SlabSlice, // [B, H, T, Dh]
    k: SlabSlice, // [B, Hkv, T, Dh]
    v: SlabSlice, // [B, Hkv, T, Dh]
    attn_out: SlabSlice, // [BT, qDim]
    lse: SlabSlice, // [B, H, T] f32
    h_mid: SlabSlice, // [BT, D]
    mlp_rstd: SlabSlice, // [BT] f32
    gu: SlabSlice, // [BT, 2*FF] dense (empty when MoE; MoE recomputes in Scope A!)
    // Compact per-slot Sparse Top-K MoE routing state (empty when dense!)
    router_logits: SlabSlice, // [BT, E] bf16
    topk_idx: SlabSlice, // [BT, K] i32
    topk_weights: SlabSlice, // [BT, K] f32
    expert_counts: SlabSlice, // [E] i32
    expert_offsets: SlabSlice, // [E + 1] i32
    perm_tok: SlabSlice, // [BT * K] i32
    perm_slot_of_tk: SlabSlice, // [BT * K] i32
};

pub const ScheduleStep = struct {
    phys_layer: usize,
    pass_idx: usize,
    slot_idx: usize,
    /// True if this is the first backward visit to `phys_layer` (beta=0), else accumulate (beta=1).
    first_bwd_visit: bool,
    /// True if this is the final backward visit to `phys_layer` (safe for immediate fused opt update!).
    last_bwd_visit: bool,
};

pub const OptimizerKind = enum {
    adamw,
    normuon,
};

pub const MlpAct = enum {
    swiglu,
    relu2,

    pub fn parse(s: []const u8) !MlpAct {
        if (std.mem.eql(u8, s, "swiglu")) return .swiglu;
        if (std.mem.eql(u8, s, "relu2")) return .relu2;
        return error.UnknownMlpAct;
    }
};

pub const BwdPrec = enum {
    default,
    bf16,
    fp8,
    nvfp4_sr,

    pub fn parse(s: []const u8) !BwdPrec {
        if (std.mem.eql(u8, s, "default")) return .default;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "fp8")) return .fp8;
        if (std.mem.eql(u8, s, "nvfp4_sr")) return .nvfp4_sr;
        return error.UnknownBwdPrec;
    }
};

pub const TimingBreakdown = struct {
    fwd_ms: f64,
    bwd_ms: f64,
    opt_ms: f64,
};

pub const TrainOptions = struct {
    device_id: c_int = 0,
    dist_ctx: ?*dist_hal.OsaiDistCtx = null,
    batch: usize = 8,
    seq: usize = 1024,
    precision: Precision = .bf16,
    mlp_act: MlpAct = .swiglu,
    sub1x_bwd: bool = false,
    sub1x_alpha: f32 = 0.10,
    bwd_prec: BwdPrec = .default,
    attn_dw_stride: usize = 1,
    fp4_rht: bool = false,
    fp4_sr: bool = false,
    fp4_sr_all: bool = false,
    fp4_2d_weights: bool = false,
    fp4_emulate: bool = false,
    optimizer: OptimizerKind = .adamw,
    use_wmma_attn: bool = true,
    use_cce: bool = true,
    cce_chunk_tokens: usize = 0,
    use_cuda_graph: bool = true,
    fused_bwd_opt: bool = false,
    /// Optional override for PTX mma.sync FP8 MoE grouped GEMM (null = auto: Blackwell sm>=100 only; Hopper sm90 uses BF16 MoE + cuBLASLt WGMMA FP8 dense).
    force_fp8_moe: ?bool = null,
    lr: f32 = 3e-4,
    muon_lr: f32 = 1e-2,
    beta1: f32 = 0.9,
    beta2: f32 = 0.95,
    eps: f32 = 1e-8,
    wd: f32 = 0.01,
    grad_clip: f32 = 1.0,
    seed: u64 = 42,
};

pub const MemoryStats = struct {
    total_slab_bytes: usize,
    weights_bytes: usize,
    grads_bytes: usize,
    opt_bytes: usize,
    acts_bytes: usize,
    scratch_high_water_bytes: usize,
    scratch_naive_bytes: usize,
    scratch_savings_pct: f64,
};

pub const StepReport = struct {
    loss: f32,
    grad_norm: f32,
    w_checksum_sq: f32,
};

pub const ZellerTrainer = struct {
    allocator: std.mem.Allocator,
    cfg: ModelConfig,
    opts: TrainOptions,
    ctx: *hal.OsaiCudaCtx,
    slab_raw: *anyopaque,
    slab_base: usize,
    mem_stats: MemoryStats,
    world_size: usize,
    weights_region_offset: usize,
    weights_region_bytes: usize,
    grads_region_offset: usize,
    grads_region_bytes: usize,
    opt_region_offset: usize,
    opt_region_bytes: usize,

    schedule: []ScheduleStep,

    // Persistent weights, grads, opt m/v
    w_emb: SlabSlice,
    dw_emb: SlabSlice,
    m_emb: SlabSlice,
    v_emb: SlabSlice,

    layers_w: []LayerWeights,
    layers_dw: []LayerWeights, // len == n_layers if !fused_bwd_opt, or aliased to shared_dw for non-looped
    layers_m: []LayerWeights,
    layers_v: []LayerWeights,
    shared_layer_dw: LayerWeights,
    moe_expert_bias: []SlabSlice, // per physical layer [E] f32 aux-loss-free bias (empty if dense)
    moe_counts_f32_dev: SlabSlice, // [L * E] f32 staging for multi-rank bias AllReduce
    moe_counts_i32_dev: SlabSlice, // [L * E] i32 reduced counts for multi-rank bias update

    w_final_norm: SlabSlice,
    dw_final_norm: SlabSlice,
    m_final_norm: SlabSlice,
    v_final_norm: SlabSlice,

    w_head: SlabSlice,
    dw_head: SlabSlice,
    m_head: SlabSlice,
    v_head: SlabSlice,

    // Per effective-layer activations
    slots: []SlotActivations,
    h_final_in: SlabSlice,
    final_rstd: SlabSlice,

    // Input / Target buffers + scalar device state (zero host sync inside CUDA Graph!)
    input_ids: SlabSlice,
    target_ids: SlabSlice,
    loss_dev: SlabSlice,
    grad_norm_sq_dev: SlabSlice,
    clip_scale_dev: SlabSlice,
    step_counter_dev: SlabSlice,
    checksum_dev: SlabSlice,
    fp8_states: SlabSlice,

    // cuBLASLt workspace (persistent inside slab)
    lt_workspace: SlabSlice,

    // Liveness-aliased scratch slices
    s_xnorm: SlabSlice,
    s_qkv: SlabSlice,
    s_oproj: SlabSlice,
    s_ffn_act: SlabSlice,
    s_h_cur: SlabSlice,
    s_dh_a: SlabSlice,
    s_do: SlabSlice,
    s_dq: SlabSlice,
    s_dk: SlabSlice,
    s_dv: SlabSlice,
    s_attn_d: SlabSlice,
    s_dqkv: SlabSlice,
    s_d_xnorm: SlabSlice,
    s_d_ffn: SlabSlice,
    s_d_gu: SlabSlice,
    s_dw_norm_f32: SlabSlice,
    s_logits: SlabSlice,
    s_fp8_a: SlabSlice,
    s_fp8_b: SlabSlice,
    s_fp8_c: SlabSlice,
    s_fp4_scratch: SlabSlice,
    s_sub1x_scratch: SlabSlice,
    sub1x_layer_states: []SlabSlice,
    sub1x_stats_dev: SlabSlice,
    sub1x_use_sparse: []bool,
    s_muon_x: SlabSlice,
    s_muon_a: SlabSlice,
    s_muon_b: SlabSlice,
    // Liveness-aliased Scope A Sparse Top-K MoE scratch (zero-sized when dense)
    s_moe_x_perm: SlabSlice,
    s_moe_gu_perm: SlabSlice,
    s_moe_h_perm: SlabSlice,
    s_moe_y_perm: SlabSlice,
    s_moe_dy_perm: SlabSlice,
    s_moe_dh_perm: SlabSlice,
    s_moe_dgu_perm: SlabSlice,
    s_moe_dx_perm: SlabSlice,
    s_moe_d_topk_w: SlabSlice,
    s_moe_d_router_logits: SlabSlice,
    s_moe_fp8_scratch: SlabSlice,
    s_moe_fp4_scratch: SlabSlice,

    use_fp8_moe: bool = false,
    use_fp4_moe: bool = false,
    graph_captured: bool = false,
    cooldown_rearm_graph: bool = false,
    in_eval: bool = false,
    grad_norm_valid: bool = false,
    fp8_bootstrapped: bool = false,
    resumed_batches_served: u64 = 0,
    batches_served: u64 = 0,

    fn buildSchedule(allocator: std.mem.Allocator, cfg: ModelConfig) ![]ScheduleStep {
        const l_eff = cfg.effectiveLayers();
        var list = try allocator.alloc(ScheduleStep, l_eff);
        var idx: usize = 0;
        if (cfg.n_passes <= 1 or cfg.core_end <= cfg.core_start) {
            for (0..cfg.n_layers) |li| {
                list[idx] = .{
                    .phys_layer = li,
                    .pass_idx = 0,
                    .slot_idx = idx,
                    .first_bwd_visit = true,
                    .last_bwd_visit = true,
                };
                idx += 1;
            }
        } else {
            for (0..cfg.core_start) |li| {
                list[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx, .first_bwd_visit = true, .last_bwd_visit = true };
                idx += 1;
            }
            for (0..cfg.n_passes) |p| {
                for (cfg.core_start..cfg.core_end) |li| {
                    list[idx] = .{
                        .phys_layer = li,
                        .pass_idx = p,
                        .slot_idx = idx,
                        .first_bwd_visit = (p == cfg.n_passes - 1),
                        .last_bwd_visit = (p == 0),
                    };
                    idx += 1;
                }
            }
            for (cfg.core_end..cfg.n_layers) |li| {
                list[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx, .first_bwd_visit = true, .last_bwd_visit = true };
                idx += 1;
            }
        }
        return list;
    }

    fn reserveLayerWeights(p: *SlabPlanner, cfg: ModelConfig, mlp_act: MlpAct) LayerWeights {
        const d = cfg.d_model;
        const qd = cfg.qDim();
        const qkv_dim = qd + 2 * cfg.kvDim();
        const empty = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        if (cfg.isMoe()) {
            const e = cfg.n_experts;
            const ffe = cfg.d_ff_exp;
            return .{
                .attn_norm = p.reserveElems(u16, d),
                .wqkv = p.reserveElems(u16, qkv_dim * d),
                .wo = p.reserveElems(u16, d * qd),
                .mlp_norm = p.reserveElems(u16, d),
                .w_router = p.reserveElems(u16, e * d),
                .w_gu = p.reserveElems(u16, e * (2 * ffe) * d),
                .w_down = p.reserveElems(u16, e * d * ffe),
            };
        }
        const ff = cfg.d_ff;
        const ff_gu: usize = if (mlp_act == .relu2) ff else 2 * ff;
        return .{
            .attn_norm = p.reserveElems(u16, d),
            .wqkv = p.reserveElems(u16, qkv_dim * d),
            .wo = p.reserveElems(u16, d * qd),
            .mlp_norm = p.reserveElems(u16, d),
            .w_router = empty,
            .w_gu = p.reserveElems(u16, ff_gu * d),
            .w_down = p.reserveElems(u16, d * ff),
        };
    }

    pub fn init(allocator: std.mem.Allocator, cfg: ModelConfig, opts: TrainOptions) !ZellerTrainer {
        if (opts.batch == 0 or opts.seq == 0) return error.InvalidBatchOrSeq;
        if (cfg.d_model == 0 or cfg.n_layers == 0 or cfg.vocab_size == 0) return error.InvalidModelConfig;
        if (cfg.n_heads == 0 or cfg.n_kv_heads == 0 or (cfg.n_heads % cfg.n_kv_heads) != 0) return error.InvalidGqaHeadRatio;
        if (cfg.head_dim == 0 or cfg.head_dim > 256 or (cfg.head_dim % 2) != 0) return error.UnsupportedHeadDim;
        if (opts.use_wmma_attn and cfg.head_dim != 64 and cfg.head_dim != 128) return error.UnsupportedWmmaHeadDim;
        if (cfg.isMoe() and (cfg.n_experts == 0 or cfg.top_k == 0 or cfg.top_k > cfg.n_experts or cfg.d_ff_exp == 0)) {
            return error.InvalidMoeConfig;
        }
        const world_size: usize = if (opts.dist_ctx) |dctx|
            @intCast(@max(dist_hal.osai_dist_world_size(dctx), 1))
        else
            1;
        if (opts.fused_bwd_opt and world_size > 1) return error.UnsupportedFusedOptMultiRank;

        const schedule = try buildSchedule(allocator, cfg);
        errdefer allocator.free(schedule);

        const b = opts.batch;
        const t = opts.seq;
        const bt = try std.math.mul(usize, b, t);
        const d = cfg.d_model;
        const v = cfg.vocab_size;
        const h = cfg.n_heads;
        const hkv = cfg.n_kv_heads;
        const dh = cfg.head_dim;
        const qd = cfg.qDim();
        const kvd = cfg.kvDim();
        const qkv_dim = qd + 2 * kvd;
        const ff = cfg.d_ff;
        _ = std.math.cast(c_int, bt) orelse return error.ExtentOverflow;
        _ = std.math.cast(c_int, v) orelse return error.ExtentOverflow;
        _ = std.math.cast(c_int, d) orelse return error.ExtentOverflow;
        _ = std.math.cast(c_int, qkv_dim) orelse return error.ExtentOverflow;
        _ = std.math.cast(c_int, try std.math.mul(usize, 2, ff)) orelse return error.ExtentOverflow;
        if (cfg.isMoe()) {
            _ = std.math.cast(c_int, try std.math.mul(usize, bt, cfg.top_k)) orelse return error.ExtentOverflow;
            _ = std.math.cast(c_int, try std.math.mul(usize, 2, cfg.d_ff_exp)) orelse return error.ExtentOverflow;
        }

        var p = SlabPlanner{};

        // 1. Weights
        const w_start = p.totalBytes();
        const w_emb = p.reserveElems(u16, v * d);
        const layers_w = try allocator.alloc(LayerWeights, cfg.n_layers);
        errdefer allocator.free(layers_w);
        for (0..cfg.n_layers) |li| {
            layers_w[li] = reserveLayerWeights(&p, cfg, opts.mlp_act);
        }
        const w_final_norm = p.reserveElems(u16, d);
        const w_head = p.reserveElems(u16, v * d);
        const weights_bytes = p.totalBytes() - w_start;

        // 2. Gradients (standard full-L grads OR PyTorch-defying 1-layer shared dW scratchpad!)
        const g_start = p.totalBytes();
        const dw_emb = p.reserveElems(u16, v * d);
        const layers_dw = try allocator.alloc(LayerWeights, cfg.n_layers);
        errdefer allocator.free(layers_dw);
        const empty_dw_sl = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const empty_dw_lw = LayerWeights{
            .attn_norm = empty_dw_sl,
            .wqkv = empty_dw_sl,
            .wo = empty_dw_sl,
            .mlp_norm = empty_dw_sl,
            .w_router = empty_dw_sl,
            .w_gu = empty_dw_sl,
            .w_down = empty_dw_sl,
        };
        const has_non_looped = blk: {
            if (!opts.fused_bwd_opt) break :blk false;
            for (0..cfg.n_layers) |li| {
                const is_looped_core = (cfg.n_passes > 1 and li >= cfg.core_start and li < cfg.core_end);
                if (!is_looped_core) break :blk true;
            }
            break :blk false;
        };
        const shared_layer_dw = if (has_non_looped) reserveLayerWeights(&p, cfg, opts.mlp_act) else empty_dw_lw;
        for (0..cfg.n_layers) |li| {
            const is_looped_core = (cfg.n_passes > 1 and li >= cfg.core_start and li < cfg.core_end);
            if (opts.fused_bwd_opt and !is_looped_core) {
                // Non-looped layers share ONE single-layer dW slab -> Lx gradient VRAM reduction!
                layers_dw[li] = shared_layer_dw;
            } else {
                layers_dw[li] = reserveLayerWeights(&p, cfg, opts.mlp_act);
            }
        }
        const dw_final_norm = p.reserveElems(u16, d);
        const dw_head = p.reserveElems(u16, v * d);
        const grads_bytes = p.totalBytes() - g_start;

        // 3. Low-Precision BF16 Optimizer States (m, v — ZERO FP32 master weights!)
        const o_start = p.totalBytes();
        const m_emb = p.reserveElems(u16, v * d);
        const v_emb = p.reserveElems(u16, v * d);
        const layers_m = try allocator.alloc(LayerWeights, cfg.n_layers);
        errdefer allocator.free(layers_m);
        const layers_v = try allocator.alloc(LayerWeights, cfg.n_layers);
        errdefer allocator.free(layers_v);
        for (0..cfg.n_layers) |li| {
            layers_m[li] = reserveLayerWeights(&p, cfg, opts.mlp_act);
            const empty_sl = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
            if (opts.optimizer == .normuon and !cfg.isMoe()) {
                // PolarExpress NorMuon needs ONLY 1 momentum buffer (m) for 2D matrices — ZERO v state!
                layers_v[li] = .{
                    .attn_norm = p.reserveElems(u16, d),
                    .wqkv = empty_sl,
                    .wo = empty_sl,
                    .mlp_norm = p.reserveElems(u16, d),
                    .w_router = empty_sl,
                    .w_gu = empty_sl,
                    .w_down = empty_sl,
                };
            } else if (opts.optimizer == .normuon and cfg.isMoe()) {
                // MoE + NorMuon: wqkv/wo use NorMuon (no v state); router & sparse experts use AdamW!
                const e = cfg.n_experts;
                const ffe = cfg.d_ff_exp;
                layers_v[li] = .{
                    .attn_norm = p.reserveElems(u16, d),
                    .wqkv = empty_sl,
                    .wo = empty_sl,
                    .mlp_norm = p.reserveElems(u16, d),
                    .w_router = p.reserveElems(u16, e * d),
                    .w_gu = p.reserveElems(u16, e * (2 * ffe) * d),
                    .w_down = p.reserveElems(u16, e * d * ffe),
                };
            } else {
                layers_v[li] = reserveLayerWeights(&p, cfg, opts.mlp_act);
            }
        }
        const m_final_norm = p.reserveElems(u16, d);
        const v_final_norm = p.reserveElems(u16, d);
        const m_head = p.reserveElems(u16, v * d);
        const v_head = p.reserveElems(u16, v * d);
        const opt_bytes = p.totalBytes() - o_start;

        // 4. Saved per-effective-layer activations
        const a_start = p.totalBytes();
        const slots = try allocator.alloc(SlotActivations, schedule.len);
        errdefer allocator.free(slots);
        const empty_act = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const ff_gu: usize = if (opts.mlp_act == .relu2) ff else 2 * ff;
        for (0..schedule.len) |si| {
            slots[si] = .{
                .h_in = p.reserveElems(u16, bt * d),
                .attn_rstd = p.reserveElems(f32, bt),
                .q = p.reserveElems(u16, b * h * t * dh),
                .k = p.reserveElems(u16, b * hkv * t * dh),
                .v = p.reserveElems(u16, b * hkv * t * dh),
                .attn_out = p.reserveElems(u16, bt * qd),
                .lse = p.reserveElems(f32, b * h * t),
                .h_mid = p.reserveElems(u16, bt * d),
                .mlp_rstd = p.reserveElems(f32, bt),
                .gu = if (cfg.isMoe()) empty_act else p.reserveElems(u16, bt * ff_gu),
                .router_logits = if (cfg.isMoe()) p.reserveElems(u16, bt * cfg.n_experts) else empty_act,
                .topk_idx = if (cfg.isMoe()) p.reserveElems(i32, bt * cfg.top_k) else empty_act,
                .topk_weights = if (cfg.isMoe()) p.reserveElems(f32, bt * cfg.top_k) else empty_act,
                .expert_counts = if (cfg.isMoe()) p.reserveElems(i32, cfg.n_experts) else empty_act,
                .expert_offsets = if (cfg.isMoe()) p.reserveElems(i32, cfg.n_experts + 1) else empty_act,
                .perm_tok = if (cfg.isMoe()) p.reserveElems(i32, bt * cfg.top_k) else empty_act,
                .perm_slot_of_tk = if (cfg.isMoe()) p.reserveElems(i32, bt * cfg.top_k) else empty_act,
            };
        }
        const sub1x_layer_states = try allocator.alloc(SlabSlice, if (opts.sub1x_bwd and opts.mlp_act == .relu2 and !cfg.isMoe()) schedule.len else 0);
        errdefer allocator.free(sub1x_layer_states);
        for (0..sub1x_layer_states.len) |si| {
            const st_b = hal.osai_sub1x_layer_state_bytes(@intCast(bt), @intCast(ff));
            sub1x_layer_states[si] = p.reserveBytes(st_b);
        }
        const sub1x_use_sparse = try allocator.alloc(bool, schedule.len);
        errdefer allocator.free(sub1x_use_sparse);
        @memset(sub1x_use_sparse, false);
        const h_final_in = p.reserveElems(u16, bt * d);
        const final_rstd = p.reserveElems(f32, bt);
        const acts_bytes = p.totalBytes() - a_start;

        // 5. Inputs, scalars, delayed-scaling FP8 states, and persistent 32 MiB cuBLASLt workspace
        const input_ids = p.reserveElems(u32, bt);
        const target_ids = p.reserveElems(u32, bt);
        const loss_dev = p.reserveElems(f32, 1);
        const grad_norm_sq_dev = p.reserveElems(f32, 1);
        const clip_scale_dev = p.reserveElems(f32, 1);
        const step_counter_dev = p.reserveElems(u32, 1);
        const checksum_dev = p.reserveElems(f32, 1);
        const sub1x_stats_dev = if (opts.sub1x_bwd)
            p.reserveElems(u64, 6)
        else
            SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const eff_bwd_prec: BwdPrec = if (opts.bwd_prec != .default)
            opts.bwd_prec
        else if (opts.sub1x_bwd)
            .nvfp4_sr
        else
            .default;
        const need_fp8_bufs = (opts.precision == .fp8) or (eff_bwd_prec == .fp8) or (eff_bwd_prec == .nvfp4_sr and !opts.use_cce);
        const need_sub1x_nvfp4 = (eff_bwd_prec == .nvfp4_sr) or (opts.sub1x_bwd and opts.mlp_act == .relu2);
        // 4 dense linears (wqkv, wo, w_gu, w_down) x 6 operand roles (fwd/dx/dw x A/B) x 4 f32 (16 B) per slot
        const fp8_states = if (need_fp8_bufs)
            p.reserveElems(f32, schedule.len * 4 * 6 * 4)
        else
            SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const moe_expert_bias = try allocator.alloc(SlabSlice, if (cfg.isMoe()) cfg.n_layers else 0);
        errdefer allocator.free(moe_expert_bias);
        for (0..moe_expert_bias.len) |li| {
            moe_expert_bias[li] = p.reserveElems(f32, cfg.n_experts);
        }
        const moe_counts_f32_dev = if (cfg.isMoe() and world_size > 1)
            p.reserveElems(f32, try std.math.mul(usize, cfg.n_layers, cfg.n_experts))
        else
            SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const moe_counts_i32_dev = if (cfg.isMoe() and world_size > 1)
            p.reserveElems(i32, try std.math.mul(usize, cfg.n_layers, cfg.n_experts))
        else
            SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const lt_workspace = p.reserveBytes(32 * 1024 * 1024);

        // 6. Liveness-Aliased Scratchpad Planner (reuses exact same HBM across non-overlapping scopes!)
        var sp = ScratchPlanner{ .base_offset = p.totalBytes() };

        // Persistent across backward pass within a step (in-place residual dH accumulation!)
        const s_h_cur = sp.allocElems(u16, bt * d);
        const s_dh_a = sp.allocElems(u16, bt * d);
        const s_dw_norm_f32 = sp.allocElems(f32, d);

        // Scope A: Attention / MLP forward & backward temporaries + 3-GEMM FP8 scratch (aliases over Scope B & C!)
        const mark_a = sp.beginScope();
        const s_xnorm = sp.allocElems(u16, bt * d);
        const s_qkv = sp.allocElems(u16, bt * qkv_dim);
        const s_oproj = sp.allocElems(u16, bt * d);
        const s_ffn_act = sp.allocElems(u16, bt * ff);
        const s_do = sp.allocElems(u16, bt * qd);
        const s_dq = sp.allocElems(u16, b * h * t * dh);
        const s_dk = sp.allocElems(u16, b * hkv * t * dh);
        const s_dv = sp.allocElems(u16, b * hkv * t * dh);
        const s_attn_d = sp.allocElems(f32, b * h * t);
        const s_dqkv = sp.allocElems(u16, bt * qkv_dim);
        const s_d_xnorm = sp.allocElems(u16, bt * d);
        const s_d_ffn = sp.allocElems(u16, bt * ff);
        const s_d_gu = sp.allocElems(u16, bt * ff_gu);
        // 3-GEMM FP8 quantization scratch:
        //   s_fp8_a: X [M,K], dY [M,N], dY^T [N,M] -> bt * max(d, qkv_dim, ff_gu)
        //   s_fp8_b: W [N,K], W^T [K,N], X^T [K,M] -> max(qkv_dim*d, ff_gu*d, bt * max(d, qd, ff))
        const head_v_fp8: usize = if (eff_bwd_prec == .nvfp4_sr and !opts.use_cce and v <= 8192) v else 0;
        const max_a_fp8 = bt * @max(@max(@max(d, qkv_dim), ff_gu), head_v_fp8);
        const max_b_fp8 = @max(@max(@max(qkv_dim * d, ff_gu * d), head_v_fp8 * d), bt * @max(@max(d, qd), ff));
        const s_fp8_a = if (need_fp8_bufs) sp.allocElems(u8, max_a_fp8) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const s_fp8_b = if (need_fp8_bufs) sp.allocElems(u8, max_b_fp8) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const s_fp8_c = if (need_fp8_bufs) sp.allocElems(u8, max_a_fp8) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        // FP4 single scratch slab (BlockFP4 / MXFP4 / NVFP4, covers both Blackwell native & Hopper emulated paths; aliases under s_logits!)
        const fp4_bytes: usize = if (opts.precision.isFp4())
            hal.osai_fp4_scratch_bytes(
                @intCast(bt),
                @intCast(@max(qkv_dim, ff_gu)),
                @intCast(@max(@max(d, qd), ff)),
                fp4FormatOf(opts.precision),
            )
        else
            0;
        const s_fp4_scratch = if (fp4_bytes > 0) sp.allocElems(u8, fp4_bytes) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const sub1x_bytes: usize = if (need_sub1x_nvfp4)
            hal.osai_sub1x_scratch_bytes(
                @intCast(bt),
                @intCast(@max(qkv_dim, ff_gu)),
                @intCast(@max(@max(d, qd), ff)),
            )
        else
            0;
        const s_sub1x_scratch = if (sub1x_bytes > 0) sp.allocBytes(sub1x_bytes) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const empty_s = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const moe_tot = if (cfg.isMoe()) bt * cfg.top_k else 0;
        const s_moe_x_perm = if (cfg.isMoe()) sp.allocElems(u16, moe_tot * d) else empty_s;
        const s_moe_gu_perm = if (cfg.isMoe()) sp.allocElems(u16, moe_tot * 2 * cfg.d_ff_exp) else empty_s;
        const s_moe_h_perm = if (cfg.isMoe()) sp.allocElems(u16, moe_tot * cfg.d_ff_exp) else empty_s;
        const s_moe_y_perm = if (cfg.isMoe()) sp.allocElems(u16, moe_tot * d) else empty_s;
        const s_moe_dy_perm = if (cfg.isMoe()) sp.allocElems(u16, moe_tot * d) else empty_s;
        const s_moe_dh_perm = if (cfg.isMoe()) sp.allocElems(u16, moe_tot * cfg.d_ff_exp) else empty_s;
        const s_moe_dgu_perm = if (cfg.isMoe()) sp.allocElems(u16, moe_tot * 2 * cfg.d_ff_exp) else empty_s;
        const s_moe_dx_perm = if (cfg.isMoe()) sp.allocElems(u16, moe_tot * d) else empty_s;
        const s_moe_d_topk_w = if (cfg.isMoe()) sp.allocElems(f32, moe_tot) else empty_s;
        const s_moe_d_router_logits = if (cfg.isMoe()) sp.allocElems(u16, bt * cfg.n_experts) else empty_s;
        var dev_name_buf: [64]u8 = std.mem.zeroes([64]u8);
        var dev_sm_maj: c_int = 0;
        var dev_sm_min: c_int = 0;
        var dev_sm_cnt: c_int = 0;
        var dev_vram_gb: f64 = 0.0;
        hal.osai_cuda_device_info(opts.device_id, &dev_name_buf, dev_name_buf.len, &dev_sm_maj, &dev_sm_min, &dev_sm_cnt, &dev_vram_gb);
        const use_fp8_moe = cfg.isMoe() and (opts.precision == .fp8) and (opts.force_fp8_moe orelse (dev_sm_maj >= 10));
        const moe_fp8_bytes: usize = if (use_fp8_moe)
            @max(
                hal.osai_moe_fp8_scratch_bytes(@intCast(cfg.n_experts), @intCast(moe_tot), @intCast(2 * cfg.d_ff_exp), @intCast(d)),
                hal.osai_moe_fp8_scratch_bytes(@intCast(cfg.n_experts), @intCast(moe_tot), @intCast(d), @intCast(cfg.d_ff_exp)),
            )
        else
            0;
        const s_moe_fp8_scratch = if (moe_fp8_bytes > 0) sp.allocBytes(moe_fp8_bytes) else empty_s;
        const use_fp4_moe = cfg.isMoe() and (opts.precision == .mxfp4 or opts.precision == .nvfp4);
        const moe_fp4_fmt: c_int = if (opts.precision == .mxfp4) hal.OSAI_MOE_FP4_MXFP4 else hal.OSAI_MOE_FP4_NVFP4;
        const moe_fp4_bytes: usize = if (use_fp4_moe)
            @max(
                hal.osai_moe_fp4_scratch_bytes(@intCast(cfg.n_experts), @intCast(moe_tot), @intCast(2 * cfg.d_ff_exp), @intCast(d), moe_fp4_fmt),
                hal.osai_moe_fp4_scratch_bytes(@intCast(cfg.n_experts), @intCast(moe_tot), @intCast(d), @intCast(cfg.d_ff_exp), moe_fp4_fmt),
            )
        else
            0;
        const s_moe_fp4_scratch = if (moe_fp4_bytes > 0) sp.allocBytes(moe_fp4_bytes) else empty_s;
        sp.endScope(mark_a);

        // Scope B: Chunked Cut-Cross-Entropy [C, V] (default) OR legacy full [BT, V] logits — ALIASES over Scope A!
        const mark_b = sp.beginScope();
        const logits_bytes: usize = if (opts.use_cce)
            hal.osai_cce_scratch_bytes(@intCast(bt), @intCast(v), @intCast(opts.cce_chunk_tokens))
        else
            bt * v * @sizeOf(u16);
        const s_logits = sp.allocBytes(@max(logits_bytes, @sizeOf(u16)));
        sp.endScope(mark_b);

        // Scope C: PolarExpress NorMuon Newton-Schulz ping-pong scratch — ALIASES directly over Scope A & B!
        // `s_muon_x` & `s_muon_a` both hold max(rows*cols) so NS runs 3 pure Tensor-Core GEMMs/iter with zero tiling!
        const mark_c = sp.beginScope();
        const max_2d_elems = @max(@max(qkv_dim * d, d * qd), @max((2 * ff) * d, d * ff));
        const max_s = @max(@max(@min(qkv_dim, d), @min(d, qd)), @max(@min(2 * ff, d), @min(d, ff)));
        const s_muon_x = if (opts.optimizer == .normuon) sp.allocElems(u16, max_2d_elems) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const s_muon_a = if (opts.optimizer == .normuon) sp.allocElems(u16, max_2d_elems) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const s_muon_b = if (opts.optimizer == .normuon) sp.allocElems(u16, max_s * max_s) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        sp.endScope(mark_c);

        const total_slab_bytes = p.totalBytes() + sp.high_water;
        try hal.check(hal.osai_cuda_set_device(opts.device_id));
        const slab_raw = hal.osai_cuda_malloc(total_slab_bytes) orelse return error.CudaOutOfMemory;
        errdefer hal.osai_cuda_free(slab_raw);
        const slab_base = @intFromPtr(slab_raw);

        const ctx = hal.osai_cuda_init(opts.device_id, lt_workspace.ptrAt(slab_base), lt_workspace.bytes) orelse return error.CudaInitFailed;
        errdefer hal.osai_cuda_destroy(ctx);

        // Zero entire slab once on init (guarantees zero optimizer m/v, zero step counter, clean state)
        try hal.check(hal.osai_cuda_memset_zero(ctx, slab_raw, total_slab_bytes));

        var self = ZellerTrainer{
            .allocator = allocator,
            .cfg = cfg,
            .opts = opts,
            .ctx = ctx,
            .slab_raw = slab_raw,
            .slab_base = slab_base,
            .mem_stats = .{
                .total_slab_bytes = total_slab_bytes,
                .weights_bytes = weights_bytes,
                .grads_bytes = grads_bytes,
                .opt_bytes = opt_bytes,
                .acts_bytes = acts_bytes,
                .scratch_high_water_bytes = sp.high_water,
                .scratch_naive_bytes = sp.naive_sum,
                .scratch_savings_pct = sp.savingsPct(),
            },
            .world_size = world_size,
            .weights_region_offset = w_start,
            .weights_region_bytes = weights_bytes,
            .grads_region_offset = g_start,
            .grads_region_bytes = grads_bytes,
            .opt_region_offset = o_start,
            .opt_region_bytes = opt_bytes,
            .schedule = schedule,
            .w_emb = w_emb,
            .dw_emb = dw_emb,
            .m_emb = m_emb,
            .v_emb = v_emb,
            .layers_w = layers_w,
            .layers_dw = layers_dw,
            .layers_m = layers_m,
            .layers_v = layers_v,
            .shared_layer_dw = shared_layer_dw,
            .moe_expert_bias = moe_expert_bias,
            .moe_counts_f32_dev = moe_counts_f32_dev,
            .moe_counts_i32_dev = moe_counts_i32_dev,
            .w_final_norm = w_final_norm,
            .dw_final_norm = dw_final_norm,
            .m_final_norm = m_final_norm,
            .v_final_norm = v_final_norm,
            .w_head = w_head,
            .dw_head = dw_head,
            .m_head = m_head,
            .v_head = v_head,
            .slots = slots,
            .h_final_in = h_final_in,
            .final_rstd = final_rstd,
            .input_ids = input_ids,
            .target_ids = target_ids,
            .loss_dev = loss_dev,
            .grad_norm_sq_dev = grad_norm_sq_dev,
            .clip_scale_dev = clip_scale_dev,
            .step_counter_dev = step_counter_dev,
            .checksum_dev = checksum_dev,
            .fp8_states = fp8_states,
            .lt_workspace = lt_workspace,
            .s_xnorm = s_xnorm,
            .s_qkv = s_qkv,
            .s_oproj = s_oproj,
            .s_ffn_act = s_ffn_act,
            .s_h_cur = s_h_cur,
            .s_dh_a = s_dh_a,
            .s_do = s_do,
            .s_dq = s_dq,
            .s_dk = s_dk,
            .s_dv = s_dv,
            .s_attn_d = s_attn_d,
            .s_dqkv = s_dqkv,
            .s_d_xnorm = s_d_xnorm,
            .s_d_ffn = s_d_ffn,
            .s_d_gu = s_d_gu,
            .s_dw_norm_f32 = s_dw_norm_f32,
            .s_logits = s_logits,
            .s_fp8_a = s_fp8_a,
            .s_fp8_b = s_fp8_b,
            .s_fp8_c = s_fp8_c,
            .s_fp4_scratch = s_fp4_scratch,
            .s_sub1x_scratch = s_sub1x_scratch,
            .sub1x_layer_states = sub1x_layer_states,
            .sub1x_stats_dev = sub1x_stats_dev,
            .sub1x_use_sparse = sub1x_use_sparse,
            .s_muon_x = s_muon_x,
            .s_muon_a = s_muon_a,
            .s_muon_b = s_muon_b,
            .s_moe_x_perm = s_moe_x_perm,
            .s_moe_gu_perm = s_moe_gu_perm,
            .s_moe_h_perm = s_moe_h_perm,
            .s_moe_y_perm = s_moe_y_perm,
            .s_moe_dy_perm = s_moe_dy_perm,
            .s_moe_dh_perm = s_moe_dh_perm,
            .s_moe_dgu_perm = s_moe_dgu_perm,
            .s_moe_dx_perm = s_moe_dx_perm,
            .s_moe_d_topk_w = s_moe_d_topk_w,
            .s_moe_d_router_logits = s_moe_d_router_logits,
            .s_moe_fp8_scratch = s_moe_fp8_scratch,
            .s_moe_fp4_scratch = s_moe_fp4_scratch,
            .use_fp8_moe = use_fp8_moe,
            .use_fp4_moe = use_fp4_moe,
        };

        try self.initRandomWeights();
        return self;
    }

    pub fn deinit(self: *ZellerTrainer) void {
        hal.osai_cce_plan_cache_clear();
        hal.osai_fp4_plan_cache_clear();
        hal.osai_sub1x_plan_cache_clear();
        hal.osai_normuon_plan_cache_clear();
        hal.osai_cuda_destroy(self.ctx);
        hal.osai_cuda_free(self.slab_raw);
        self.allocator.free(self.sub1x_use_sparse);
        self.allocator.free(self.sub1x_layer_states);
        self.allocator.free(self.slots);
        self.allocator.free(self.moe_expert_bias);
        self.allocator.free(self.layers_v);
        self.allocator.free(self.layers_m);
        self.allocator.free(self.layers_dw);
        self.allocator.free(self.layers_w);
        self.allocator.free(self.schedule);
    }

    inline fn ptr(self: *const ZellerTrainer, sl: SlabSlice) *anyopaque {
        return sl.ptrAt(self.slab_base);
    }

    fn initRandomWeights(self: *ZellerTrainer) !void {
        const d_f: f32 = @floatFromInt(self.cfg.d_model);
        const std_w: f32 = 1.0 / @sqrt(d_f);
        const std_out: f32 = std_w / @sqrt(@as(f32, @floatFromInt(2 * self.cfg.effectiveLayers())));
        var seed = self.opts.seed;

        try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(self.w_emb), self.w_emb.elem_count, std_w, seed));
        seed += 1;
        for (self.layers_w) |lw| {
            try hal.check(hal.osai_init_bf16_const(self.ctx, self.ptr(lw.attn_norm), lw.attn_norm.elem_count, 1.0));
            try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.wqkv), lw.wqkv.elem_count, std_w, seed));
            seed += 1;
            try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.wo), lw.wo.elem_count, std_out, seed));
            seed += 1;
            try hal.check(hal.osai_init_bf16_const(self.ctx, self.ptr(lw.mlp_norm), lw.mlp_norm.elem_count, 1.0));
            if (self.cfg.isMoe()) {
                try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.w_router), lw.w_router.elem_count, std_w * 0.5, seed));
                seed += 1;
            }
            try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.w_gu), lw.w_gu.elem_count, std_w, seed));
            seed += 1;
            try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.w_down), lw.w_down.elem_count, std_out, seed));
            seed += 1;
        }
        try hal.check(hal.osai_init_bf16_const(self.ctx, self.ptr(self.w_final_norm), self.w_final_norm.elem_count, 1.0));
        try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(self.w_head), self.w_head.elem_count, std_w, seed));
        seed += 1;

        try hal.check(hal.osai_init_u32_synthetic_tokens(self.ctx, self.ptr(self.input_ids), self.input_ids.elem_count, @intCast(self.cfg.vocab_size), seed));
        try hal.check(hal.osai_init_u32_synthetic_tokens(self.ctx, self.ptr(self.target_ids), self.target_ids.elem_count, @intCast(self.cfg.vocab_size), seed + 999));
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    fn uploadNamed(
        self: *ZellerTrainer,
        view: st.SafetensorsView,
        name: []const u8,
        expected_dtype: []const u8,
        expected_shape: []const usize,
        dst: SlabSlice,
    ) !void {
        const meta = view.tensors.get(name) orelse return error.MissingSafetensorsKey;
        if (!std.mem.eql(u8, meta.dtype, expected_dtype)) return error.TensorDtypeMismatch;
        if (!std.mem.eql(usize, meta.shape, expected_shape)) return error.TensorShapeMismatch;
        if (meta.nbytes() != dst.bytes) return error.TensorByteLengthMismatch;
        const raw = view.getBytes(name) orelse return error.MissingSafetensorsKey;
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(dst), raw.ptr, raw.len));
    }

    fn validateTokenBytes(self: *const ZellerTrainer, raw: []const u8, allow_ignore: bool) !void {
        if (raw.len % @sizeOf(u32) != 0) return error.TensorByteLengthMismatch;
        const vocab_u32 = std.math.cast(u32, self.cfg.vocab_size) orelse return error.InvalidVocabSize;
        var off: usize = 0;
        while (off < raw.len) : (off += 4) {
            const tid = std.mem.readInt(u32, raw[off..][0..4], .little);
            if (tid >= vocab_u32 and !(allow_ignore and tid == 0xFFFFFFFF)) {
                return if (allow_ignore) error.TargetTokenOutOfRange else error.InputTokenOutOfRange;
            }
        }
    }

    /// Load model weights from a `.safetensors` checkpoint (does not require `input_ids`/`target_ids`).
    pub fn loadWeightsSafetensors(self: *ZellerTrainer, path: []const u8) !void {
        var view = try st.SafetensorsView.openFile(self.allocator, path);
        defer view.deinit();

        const d = self.cfg.d_model;
        const v = self.cfg.vocab_size;
        const qd = self.cfg.qDim();
        const qkv_dim = qd + 2 * self.cfg.kvDim();
        const ff = self.cfg.d_ff;

        try self.uploadNamed(view, "w_emb", "BF16", &.{ v, d }, self.w_emb);
        try self.uploadNamed(view, "w_final_norm", "BF16", &.{d}, self.w_final_norm);
        try self.uploadNamed(view, "w_head", "BF16", &.{ v, d }, self.w_head);

        var key_buf: [128]u8 = undefined;
        for (self.layers_w, 0..) |lw, li| {
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.attn_norm", .{li}), "BF16", &.{d}, lw.attn_norm);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.wqkv", .{li}), "BF16", &.{ qkv_dim, d }, lw.wqkv);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.wo", .{li}), "BF16", &.{ d, qd }, lw.wo);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp_norm", .{li}), "BF16", &.{d}, lw.mlp_norm);
            if (self.cfg.isMoe()) {
                const e = self.cfg.n_experts;
                const ffe = self.cfg.d_ff_exp;
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_router", .{li}), "BF16", &.{ e, d }, lw.w_router);
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_gu", .{li}), "BF16", &.{ e, 2 * ffe, d }, lw.w_gu);
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_down", .{li}), "BF16", &.{ e, d, ffe }, lw.w_down);
                const bias_key = try std.fmt.bufPrint(&key_buf, "layers.{d}.expert_bias", .{li});
                if (view.tensors.get(bias_key)) |bmeta| {
                    if (!std.mem.eql(u8, bmeta.dtype, "F32")) return error.TensorDtypeMismatch;
                    if (!std.mem.eql(usize, bmeta.shape, &.{e})) return error.TensorShapeMismatch;
                    if (bmeta.nbytes() != self.moe_expert_bias[li].bytes) return error.TensorByteLengthMismatch;
                    const raw_b = view.getBytes(bias_key) orelse return error.MissingSafetensorsKey;
                    try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.moe_expert_bias[li]), raw_b.ptr, raw_b.len));
                } else {
                    try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.moe_expert_bias[li]), self.moe_expert_bias[li].bytes));
                }
            } else {
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_gu", .{li}), "BF16", &.{ 2 * ff, d }, lw.w_gu);
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_down", .{li}), "BF16", &.{ d, ff }, lw.w_down);
            }
        }
        self.fp8_bootstrapped = false;
        if (self.fp8_states.bytes > 0) {
            hal.osai_fp8_set_skip_bootstrap(0);
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.fp8_states), self.fp8_states.bytes));
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    /// Load exact PyTorch weights + input/target token IDs from a `.safetensors` dump for parity audit.
    pub fn loadParitySafetensors(self: *ZellerTrainer, path: []const u8) !void {
        var view = try st.SafetensorsView.openFile(self.allocator, path);
        defer view.deinit();

        const b = self.opts.batch;
        const t = self.opts.seq;
        const d = self.cfg.d_model;
        const v = self.cfg.vocab_size;
        const qd = self.cfg.qDim();
        const qkv_dim = qd + 2 * self.cfg.kvDim();
        const ff = self.cfg.d_ff;

        const in_raw = view.getBytes("input_ids") orelse return error.MissingSafetensorsKey;
        try self.validateTokenBytes(in_raw, false);
        const tgt_raw = view.getBytes("target_ids") orelse return error.MissingSafetensorsKey;
        try self.validateTokenBytes(tgt_raw, true);

        try self.uploadNamed(view, "w_emb", "BF16", &.{ v, d }, self.w_emb);
        try self.uploadNamed(view, "w_final_norm", "BF16", &.{d}, self.w_final_norm);
        try self.uploadNamed(view, "w_head", "BF16", &.{ v, d }, self.w_head);
        try self.uploadNamed(view, "input_ids", "U32", &.{ b, t }, self.input_ids);
        try self.uploadNamed(view, "target_ids", "U32", &.{ b, t }, self.target_ids);

        var key_buf: [128]u8 = undefined;
        for (self.layers_w, 0..) |lw, li| {
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.attn_norm", .{li}), "BF16", &.{d}, lw.attn_norm);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.wqkv", .{li}), "BF16", &.{ qkv_dim, d }, lw.wqkv);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.wo", .{li}), "BF16", &.{ d, qd }, lw.wo);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp_norm", .{li}), "BF16", &.{d}, lw.mlp_norm);
            if (self.cfg.isMoe()) {
                const e = self.cfg.n_experts;
                const ffe = self.cfg.d_ff_exp;
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_router", .{li}), "BF16", &.{ e, d }, lw.w_router);
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_gu", .{li}), "BF16", &.{ e, 2 * ffe, d }, lw.w_gu);
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_down", .{li}), "BF16", &.{ e, d, ffe }, lw.w_down);
            } else {
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_gu", .{li}), "BF16", &.{ 2 * ff, d }, lw.w_gu);
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_down", .{li}), "BF16", &.{ d, ff }, lw.w_down);
            }
        }
        self.fp8_bootstrapped = false;
        if (self.fp8_states.bytes > 0) {
            hal.osai_fp8_set_skip_bootstrap(0);
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.fp8_states), self.fp8_states.bytes));
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    /// Atomically export all model weights (including per-layer MoE `layers.{i}.expert_bias`)
    /// to a standard HuggingFace-compatible `.safetensors` checkpoint.
    pub fn saveCheckpointSafetensors(self: *ZellerTrainer, path: []const u8) !void {
        try hal.check(hal.osai_cuda_sync(self.ctx));

        var arena_alloc = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_alloc.deinit();
        const a = arena_alloc.allocator();

        const per_layer_tensors: usize = if (self.cfg.isMoe()) 8 else 6;
        const n_tensors = 3 + self.cfg.n_layers * per_layer_tensors;
        var specs = try std.ArrayList(stw.TensorSpec).initCapacity(a, n_tensors);

        const d = self.cfg.d_model;
        const v = self.cfg.vocab_size;
        const qd = self.cfg.qDim();
        const qkv_dim = qd + 2 * self.cfg.kvDim();
        const ff = self.cfg.d_ff;

        const addTensor = struct {
            fn call(
                tr: *const ZellerTrainer,
                alloc: std.mem.Allocator,
                list: *std.ArrayList(stw.TensorSpec),
                name: []const u8,
                dtype: stw.DType,
                shape: []const usize,
                sl: SlabSlice,
            ) !void {
                const buf = try alloc.alloc(u8, sl.bytes);
                try hal.check(hal.osai_cuda_memcpy_d2h_async(tr.ctx, buf.ptr, tr.ptr(sl), sl.bytes));
                const shape_copy = try alloc.dupe(usize, shape);
                try list.append(.{
                    .name = name,
                    .dtype = dtype,
                    .shape = shape_copy,
                    .bytes = buf,
                });
            }
        }.call;

        try addTensor(self, a, &specs, "w_emb", .BF16, &.{ v, d }, self.w_emb);
        for (self.layers_w, 0..) |lw, li| {
            try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.attn_norm", .{li}), .BF16, &.{d}, lw.attn_norm);
            try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.wqkv", .{li}), .BF16, &.{ qkv_dim, d }, lw.wqkv);
            try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.wo", .{li}), .BF16, &.{ d, qd }, lw.wo);
            try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.mlp_norm", .{li}), .BF16, &.{d}, lw.mlp_norm);
            if (self.cfg.isMoe()) {
                const e = self.cfg.n_experts;
                const ffe = self.cfg.d_ff_exp;
                try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.w_router", .{li}), .BF16, &.{ e, d }, lw.w_router);
                try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.w_gu", .{li}), .BF16, &.{ e, 2 * ffe, d }, lw.w_gu);
                try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.w_down", .{li}), .BF16, &.{ e, d, ffe }, lw.w_down);
                try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.expert_bias", .{li}), .F32, &.{e}, self.moe_expert_bias[li]);
            } else {
                try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.w_gu", .{li}), .BF16, &.{ 2 * ff, d }, lw.w_gu);
                try addTensor(self, a, &specs, try std.fmt.allocPrint(a, "layers.{d}.w_down", .{li}), .BF16, &.{ d, ff }, lw.w_down);
            }
        }
        try addTensor(self, a, &specs, "w_final_norm", .BF16, &.{d}, self.w_final_norm);
        try addTensor(self, a, &specs, "w_head", .BF16, &.{ v, d }, self.w_head);
        try hal.check(hal.osai_cuda_sync(self.ctx));

        const meta = [_]stw.MetaEntry{
            .{ .key = "engine", .value = "zeller" },
            .{ .key = "preset", .value = self.cfg.name },
            .{ .key = "precision", .value = @tagName(self.opts.precision) },
            .{ .key = "optimizer", .value = @tagName(self.opts.optimizer) },
        };
        try stw.writeSafetensorsFile(self.allocator, path, specs.items, &meta);
    }

    /// Atomically export full optimizer slab + step counter + FP8/MoE bias state + loader cursor.
    pub fn saveOptimSafetensors(self: *ZellerTrainer, path: []const u8) !void {
        return self.saveOptimSafetensorsWithCursor(path, self.batches_served);
    }

    pub fn saveOptimSafetensorsWithCursor(self: *ZellerTrainer, path: []const u8, batches_served: u64) !void {
        try hal.check(hal.osai_cuda_sync(self.ctx));

        var arena_alloc = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_alloc.deinit();
        const a = arena_alloc.allocator();

        var specs = std.ArrayList(stw.TensorSpec).init(a);

        // 1. Contiguous optimizer slab (m/v moments, single bulk D2H!)
        const opt_buf = try a.alloc(u8, self.opt_region_bytes);
        try hal.check(hal.osai_cuda_memcpy_d2h_async(
            self.ctx,
            opt_buf.ptr,
            @ptrFromInt(self.slab_base + self.opt_region_offset),
            self.opt_region_bytes,
        ));
        try specs.append(.{
            .name = "opt_slab",
            .dtype = .U8,
            .shape = try a.dupe(usize, &.{self.opt_region_bytes}),
            .bytes = opt_buf,
        });

        // 2. Step counter
        const sc_buf = try a.alloc(u8, @sizeOf(u32));
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, sc_buf.ptr, self.ptr(self.step_counter_dev), sc_buf.len));
        try specs.append(.{
            .name = "step_counter",
            .dtype = .U32,
            .shape = try a.dupe(usize, &.{1}),
            .bytes = sc_buf,
        });

        // 3. Optional FP8 delayed-scaling states
        if (self.fp8_states.bytes > 0) {
            const fp8_buf = try a.alloc(u8, self.fp8_states.bytes);
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, fp8_buf.ptr, self.ptr(self.fp8_states), fp8_buf.len));
            try specs.append(.{
                .name = "fp8_states",
                .dtype = .F32,
                .shape = try a.dupe(usize, &.{self.fp8_states.elem_count}),
                .bytes = fp8_buf,
            });
        }

        // 4. Optional MoE aux-loss-free expert biases
        if (self.moe_expert_bias.len > 0) {
            const e = self.cfg.n_experts;
            const row_b = e * @sizeOf(f32);
            const bias_buf = try a.alloc(u8, self.moe_expert_bias.len * row_b);
            for (self.moe_expert_bias, 0..) |bsl, li| {
                try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, bias_buf.ptr + li * row_b, self.ptr(bsl), row_b));
            }
            try specs.append(.{
                .name = "moe_expert_bias",
                .dtype = .F32,
                .shape = try a.dupe(usize, &.{ self.moe_expert_bias.len, e }),
                .bytes = bias_buf,
            });
        }

        try hal.check(hal.osai_cuda_sync(self.ctx));
        const cur_step = std.mem.readInt(u32, sc_buf[0..4], .little);
        var step_str_buf: [16]u8 = undefined;
        const step_str = try std.fmt.bufPrint(&step_str_buf, "{d}", .{cur_step});
        var batches_str_buf: [32]u8 = undefined;
        const batches_str = try std.fmt.bufPrint(&batches_str_buf, "{d}", .{batches_served});

        const meta = [_]stw.MetaEntry{
            .{ .key = "engine", .value = "zeller_optim" },
            .{ .key = "preset", .value = self.cfg.name },
            .{ .key = "optimizer", .value = @tagName(self.opts.optimizer) },
            .{ .key = "step", .value = step_str },
            .{ .key = "batches_served", .value = batches_str },
        };
        try stw.writeSafetensorsFile(self.allocator, path, specs.items, &meta);
    }

    /// Restore optimizer slab + step counter + FP8/MoE bias state + loader cursor for exact resume.
    /// Returns the restored `step_counter` value (and populates `self.resumed_batches_served`).
    pub fn loadOptimSafetensors(self: *ZellerTrainer, path: []const u8) !u32 {
        var view = try st.SafetensorsView.openFile(self.allocator, path);
        defer view.deinit();

        if (view.getMetadata("optimizer")) |opt_name| {
            if (!std.mem.eql(u8, opt_name, @tagName(self.opts.optimizer))) {
                return error.OptimizerMismatch;
            }
        }

        const opt_meta = view.tensors.get("opt_slab") orelse return error.MissingSafetensorsKey;
        if (!std.mem.eql(u8, opt_meta.dtype, "U8")) return error.TensorDtypeMismatch;
        if (opt_meta.nbytes() != self.opt_region_bytes) return error.OptimizerStateMismatch;
        const opt_raw = view.getBytes("opt_slab") orelse return error.MissingSafetensorsKey;
        try hal.check(hal.osai_cuda_memcpy_h2d_async(
            self.ctx,
            @ptrFromInt(self.slab_base + self.opt_region_offset),
            opt_raw.ptr,
            opt_raw.len,
        ));

        var restored_step: u32 = 0;
        if (view.tensors.get("step_counter")) |sc_meta| {
            if (!std.mem.eql(u8, sc_meta.dtype, "U32")) return error.TensorDtypeMismatch;
            if (sc_meta.nbytes() != @sizeOf(u32)) return error.TensorByteLengthMismatch;
            const sc_raw = view.getBytes("step_counter") orelse return error.MissingSafetensorsKey;
            restored_step = std.mem.readInt(u32, sc_raw[0..4], .little);
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.step_counter_dev), sc_raw.ptr, sc_raw.len));
        }

        self.fp8_bootstrapped = false;
        if (self.fp8_states.bytes > 0) {
            if (view.tensors.get("fp8_states")) |fp8_meta| {
                if (!std.mem.eql(u8, fp8_meta.dtype, "F32")) return error.TensorDtypeMismatch;
                if (fp8_meta.nbytes() != self.fp8_states.bytes) return error.TensorByteLengthMismatch;
                const fp8_raw = view.getBytes("fp8_states") orelse return error.MissingSafetensorsKey;
                try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.fp8_states), fp8_raw.ptr, fp8_raw.len));
                if (restored_step > 0) {
                    hal.osai_fp8_set_skip_bootstrap(1);
                    self.fp8_bootstrapped = true;
                }
            }
        }

        if (self.moe_expert_bias.len > 0) {
            if (view.tensors.get("moe_expert_bias")) |bias_meta| {
                const row_b = self.cfg.n_experts * @sizeOf(f32);
                if (!std.mem.eql(u8, bias_meta.dtype, "F32")) return error.TensorDtypeMismatch;
                if (bias_meta.nbytes() != self.moe_expert_bias.len * row_b) return error.TensorByteLengthMismatch;
                const bias_raw = view.getBytes("moe_expert_bias") orelse return error.MissingSafetensorsKey;
                for (self.moe_expert_bias, 0..) |bsl, li| {
                    try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(bsl), bias_raw.ptr + li * row_b, row_b));
                }
            }
        }

        const restored_batches: u64 = if (view.getMetadata("batches_served")) |bs|
            try std.fmt.parseInt(u64, bs, 10)
        else
            @as(u64, restored_step);
        self.resumed_batches_served = restored_batches;
        self.batches_served = restored_batches;

        try hal.check(hal.osai_cuda_sync(self.ctx));
        return restored_step;
    }

    pub fn readStepCounter(self: *const ZellerTrainer) !u32 {
        var sc: u32 = 0;
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &sc, self.ptr(self.step_counter_dev), @sizeOf(u32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));
        return sc;
    }

    /// Switch cleanly from FP4/FP8 into BF16 precision cooldown (EXP-0068 recipe: final 10-15% in BF16).
    /// Zero HBM reallocation and zero phantom steps: the first cooldown step warms BF16 cuBLASLt plans
    /// eagerly, and the subsequent step automatically re-captures the BF16 CUDA Graph if enabled.
    pub fn switchToBf16Cooldown(self: *ZellerTrainer) !void {
        if (self.opts.precision == .bf16) return;
        try hal.check(hal.osai_cuda_sync(self.ctx));
        if (self.graph_captured) {
            hal.osai_cuda_graph_destroy(self.ctx);
            self.graph_captured = false;
            self.cooldown_rearm_graph = true;
        }
        self.opts.precision = .bf16;
        self.use_fp8_moe = false;
        self.use_fp4_moe = false;
    }

    inline fn moeFp4Format(self: *const ZellerTrainer) c_int {
        return if (self.opts.precision == .mxfp4) hal.OSAI_MOE_FP4_MXFP4 else hal.OSAI_MOE_FP4_NVFP4;
    }

    inline fn moeFp4Flags(self: *const ZellerTrainer, is_bwd: bool) u32 {
        var f: u32 = hal.OSAI_MOE_FP4_FLAG_NONE;
        if (self.opts.fp4_rht) f |= hal.OSAI_MOE_FP4_FLAG_RHT;
        if (self.opts.fp4_sr_all or (is_bwd and self.opts.fp4_sr)) f |= hal.OSAI_MOE_FP4_FLAG_SR;
        if (self.opts.fp4_2d_weights) f |= hal.OSAI_MOE_FP4_FLAG_2D_WEIGHTS;
        return f;
    }

    inline fn fp4FormatOf(prec: Precision) c_int {
        return switch (prec) {
            .blockfp4 => hal.OSAI_FP4_BLOCKFP4,
            .mxfp4 => hal.OSAI_FP4_MXFP4,
            .nvfp4 => hal.OSAI_FP4_NVFP4,
            else => hal.OSAI_FP4_NVFP4,
        };
    }

    inline fn fp4Flags(self: *const ZellerTrainer) u32 {
        var f: u32 = hal.OSAI_FP4_FLAG_NONE;
        if (self.opts.fp4_rht) f |= hal.OSAI_FP4_FLAG_RHT;
        if (self.opts.fp4_sr) f |= hal.OSAI_FP4_FLAG_SR_BWD;
        if (self.opts.fp4_sr_all) f |= hal.OSAI_FP4_FLAG_SR_ALL;
        if (self.opts.fp4_2d_weights) f |= hal.OSAI_FP4_FLAG_2D_WEIGHT_SCALE;
        if (self.opts.fp4_emulate) f |= hal.OSAI_FP4_FLAG_FORCE_EMULATE;
        return f;
    }

    inline fn fp4Seed(self: *const ZellerTrainer, slot_idx: usize, lin_idx: usize, role_idx: usize) u64 {
        const tag: u64 = @intCast((slot_idx * 4 + lin_idx) * 3 + role_idx + 1);
        return self.opts.seed ^ (tag *% 0x9e3779b97f4a7c15);
    }

    inline fn effBwdPrec(self: *const ZellerTrainer) BwdPrec {
        if (self.opts.bwd_prec != .default) return self.opts.bwd_prec;
        if (self.opts.sub1x_bwd) return .nvfp4_sr;
        return .default;
    }

    inline fn sub1xSlotOffsets(self: *const ZellerTrainer, slot_idx: usize) struct {
        row_mask: *anyopaque,
        col_mask: *anyopaque,
        nnz_u64: *anyopaque,
        mode_i32: *anyopaque,
    } {
        const base = self.slab_base + self.sub1x_layer_states[slot_idx].offset;
        const bt: usize = self.opts.batch * self.opts.seq;
        const ff: usize = self.cfg.d_ff;
        const n_fw = (ff + 31) / 32;
        const n_sw = (bt + 31) / 32;
        const alignUp = struct {
            fn f(v: usize) usize {
                return (v + 255) & ~@as(usize, 255);
            }
        }.f;
        const p0 = alignUp(base);
        const rm = p0;
        const cm = rm + alignUp(bt * n_fw * @sizeOf(u32));
        const nnz = cm + alignUp(ff * n_sw * @sizeOf(u32));
        const mode = nnz + alignUp(@sizeOf(u64));
        return .{
            .row_mask = @ptrFromInt(rm),
            .col_mask = @ptrFromInt(cm),
            .nnz_u64 = @ptrFromInt(nnz),
            .mode_i32 = @ptrFromInt(mode),
        };
    }

    pub fn readSub1xStats(self: *ZellerTrainer) !hal.OsaiSub1xStats {
        var out = hal.OsaiSub1xStats{
            .total_calls = 0,
            .csr_hits = 0,
            .csc_hits = 0,
            .dense_hits = 0,
            .nnz_sum = 0,
            .elem_sum = 0,
        };
        if (self.sub1x_stats_dev.bytes == 0) return out;
        try hal.check(hal.osai_sub1x_read_stats(
            hal.osai_cuda_get_stream(self.ctx),
            self.ptr(self.sub1x_stats_dev),
            &out,
        ));
        return out;
    }

    /// 1-step-lagged dispatch refresh (called outside CUDA Graph capture):
    /// promotes L1+ layers from dense NVFP4-SR into Family K sparse CSR/CSC once nnz <= 2.5%.
    /// Returns true if any layer flipped mode (caller should re-capture CUDA Graph).
    pub fn refreshSub1xDispatch(self: *ZellerTrainer) !bool {
        if (!self.opts.sub1x_bwd or self.opts.mlp_act != .relu2 or self.cfg.isMoe()) return false;
        const bt: usize = self.opts.batch * self.opts.seq;
        const elems_f: f64 = @floatFromInt(bt * self.cfg.d_ff);
        if (elems_f <= 0.0) return false;
        try hal.check(hal.osai_cuda_sync(self.ctx));
        var changed = false;
        for (self.schedule, 0..) |step_s, si| {
            if (step_s.phys_layer == 0) continue; // EXP-0128 keeps L0 dense
            const sp = self.sub1xSlotOffsets(si);
            var nnz: u64 = 0;
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &nnz, sp.nnz_u64, @sizeOf(u64)));
            try hal.check(hal.osai_cuda_sync(self.ctx));
            const frac = @as(f64, @floatFromInt(nnz)) / elems_f;
            const want_sparse = (frac <= 0.025);
            if (want_sparse != self.sub1x_use_sparse[si]) {
                self.sub1x_use_sparse[si] = want_sparse;
                changed = true;
            }
        }
        if (changed) self.graph_captured = false;
        return changed;
    }

    pub fn profileStepBreakdown(self: *ZellerTrainer, n_iters: usize) !TimingBreakdown {
        const iters = @max(@as(usize, 1), n_iters);
        const save_state = true;
        _ = save_state;
        // Measure fwd, fwd+bwd, and fwd+bwd+opt on the stream cleanly (outside graph).
        try hal.check(hal.osai_cuda_sync(self.ctx));
        try hal.check(hal.osai_cuda_timer_start(self.ctx));
        for (0..iters) |_| try self.recordForwardPass();
        const fwd_ms = @as(f64, hal.osai_cuda_timer_stop_ms(self.ctx)) / @as(f64, @floatFromInt(iters));

        try hal.check(hal.osai_cuda_timer_start(self.ctx));
        for (0..iters) |_| try self.recordStepOps(false);
        const fb_ms = @as(f64, hal.osai_cuda_timer_stop_ms(self.ctx)) / @as(f64, @floatFromInt(iters));

        // Save step counter / weights only when desired; here caller invokes before final eval on throwaway or after warmup.
        try hal.check(hal.osai_cuda_timer_start(self.ctx));
        for (0..iters) |_| try self.recordStepOps(true);
        const full_ms = @as(f64, hal.osai_cuda_timer_stop_ms(self.ctx)) / @as(f64, @floatFromInt(iters));

        const bwd_ms = @max(0.0, fb_ms - fwd_ms);
        const opt_ms = @max(0.0, full_ms - fb_ms);
        return .{ .fwd_ms = fwd_ms, .bwd_ms = bwd_ms, .opt_ms = opt_ms };
    }

    inline fn fp8StatePtr(self: *const ZellerTrainer, slot_idx: usize, lin_idx: usize, role_idx: usize) ?*anyopaque {
        if (self.fp8_states.bytes == 0 or self.in_eval) return null;
        const state_idx = (slot_idx * 4 + lin_idx) * 6 + role_idx;
        return @ptrFromInt(self.slab_base + self.fp8_states.offset + state_idx * 16);
    }

    /// Dispatch linear forward `Y[M, N] = X[M, K] @ W[N, K]^T` in BF16, FP8 E4M3, or FP4 (BlockFP4/MXFP4/NVFP4).
    fn linearFwd(
        self: *ZellerTrainer,
        slot_idx: usize,
        lin_idx: usize,
        M: usize,
        N: usize,
        K: usize,
        X: SlabSlice,
        W: SlabSlice,
        Y: SlabSlice,
    ) !void {
        if (self.opts.precision.isFp4()) {
            try hal.check(hal.osai_fp4_linear_fwd(
                hal.osai_cuda_get_stream(self.ctx),
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                @intCast(M),
                @intCast(N),
                @intCast(K),
                self.ptr(X),
                self.ptr(W),
                self.ptr(Y),
                self.ptr(self.s_fp4_scratch),
                self.s_fp4_scratch.bytes,
                fp4FormatOf(self.opts.precision),
                self.fp4Flags(),
                self.fp4Seed(slot_idx, lin_idx, 0),
                self.ptr(self.step_counter_dev),
            ));
        } else if (self.opts.precision == .fp8) {
            try hal.check(hal.osai_fp8_linear_fwd(
                hal.osai_cuda_get_stream(self.ctx),
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                @intCast(M),
                @intCast(N),
                @intCast(K),
                self.ptr(X),
                self.ptr(W),
                self.ptr(Y),
                self.ptr(self.s_fp8_a),
                self.ptr(self.s_fp8_b),
                self.fp8StatePtr(slot_idx, lin_idx, 0),
                self.fp8StatePtr(slot_idx, lin_idx, 1),
            ));
        } else {
            try hal.check(hal.osai_gemm_bf16(
                self.ctx,
                0,
                1,
                @intCast(M),
                @intCast(N),
                @intCast(K),
                1.0,
                self.ptr(X),
                self.ptr(W),
                0.0,
                self.ptr(Y),
            ));
        }
    }

    /// Dispatch linear backward `dX[M, K] = dY[M, N] @ W[N, K]` in BF16, FP8 E4M3, or FP4.
    fn linearBwdDx(
        self: *ZellerTrainer,
        slot_idx: usize,
        lin_idx: usize,
        M: usize,
        N: usize,
        K: usize,
        dY: SlabSlice,
        W: SlabSlice,
        dX: SlabSlice,
    ) !void {
        if (self.opts.precision.isFp4()) {
            try hal.check(hal.osai_fp4_linear_bwd_dx(
                hal.osai_cuda_get_stream(self.ctx),
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                @intCast(M),
                @intCast(N),
                @intCast(K),
                self.ptr(dY),
                self.ptr(W),
                self.ptr(dX),
                self.ptr(self.s_fp4_scratch),
                self.s_fp4_scratch.bytes,
                fp4FormatOf(self.opts.precision),
                self.fp4Flags(),
                self.fp4Seed(slot_idx, lin_idx, 1),
                self.ptr(self.step_counter_dev),
            ));
        } else if (self.opts.precision == .fp8) {
            try hal.check(hal.osai_fp8_linear_bwd_dx(
                hal.osai_cuda_get_stream(self.ctx),
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                @intCast(M),
                @intCast(N),
                @intCast(K),
                self.ptr(dY),
                self.ptr(W),
                self.ptr(dX),
                self.ptr(self.s_fp8_a),
                self.ptr(self.s_fp8_b),
                self.fp8StatePtr(slot_idx, lin_idx, 2),
                self.fp8StatePtr(slot_idx, lin_idx, 3),
            ));
        } else {
            try hal.check(hal.osai_gemm_bf16(
                self.ctx,
                0,
                0,
                @intCast(M),
                @intCast(K),
                @intCast(N),
                1.0,
                self.ptr(dY),
                self.ptr(W),
                0.0,
                self.ptr(dX),
            ));
        }
    }

    /// Dispatch linear backward `dW[N, K] = dY[M, N]^T @ X[M, K] + beta * dW[N, K]` in BF16, FP8 E4M3, or FP4.
    fn linearBwdDw(
        self: *ZellerTrainer,
        slot_idx: usize,
        lin_idx: usize,
        M: usize,
        N: usize,
        K: usize,
        dY: SlabSlice,
        X: SlabSlice,
        beta: f32,
        dW: SlabSlice,
    ) !void {
        if (self.opts.precision.isFp4()) {
            try hal.check(hal.osai_fp4_linear_bwd_dw(
                hal.osai_cuda_get_stream(self.ctx),
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                @intCast(M),
                @intCast(N),
                @intCast(K),
                self.ptr(dY),
                self.ptr(X),
                beta,
                self.ptr(dW),
                self.ptr(self.s_fp4_scratch),
                self.s_fp4_scratch.bytes,
                fp4FormatOf(self.opts.precision),
                self.fp4Flags(),
                self.fp4Seed(slot_idx, lin_idx, 2),
                self.ptr(self.step_counter_dev),
            ));
        } else if (self.opts.precision == .fp8) {
            try hal.check(hal.osai_fp8_linear_bwd_dw(
                hal.osai_cuda_get_stream(self.ctx),
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                @intCast(M),
                @intCast(N),
                @intCast(K),
                self.ptr(dY),
                self.ptr(X),
                beta,
                self.ptr(dW),
                self.ptr(self.s_fp8_a),
                self.ptr(self.s_fp8_b),
                self.fp8StatePtr(slot_idx, lin_idx, 4),
                self.fp8StatePtr(slot_idx, lin_idx, 5),
            ));
        } else {
            try hal.check(hal.osai_gemm_bf16(
                self.ctx,
                1,
                0,
                @intCast(N),
                @intCast(K),
                @intCast(M),
                1.0,
                self.ptr(dY),
                self.ptr(X),
                beta,
                self.ptr(dW),
            ));
        }
    }

    /// Fused backward pair: computes BOTH `dX = dY @ W` and `dW = dY^T @ X + beta * dW`!
    fn linearBwdPair(
        self: *ZellerTrainer,
        slot_idx: usize,
        lin_idx: usize,
        M: usize,
        N: usize,
        K: usize,
        dY: SlabSlice,
        W: SlabSlice,
        X: SlabSlice,
        beta: f32,
        dX: SlabSlice,
        dW: SlabSlice,
    ) !void {
        const eff_bwd = self.effBwdPrec();
        if (eff_bwd == .nvfp4_sr and lin_idx <= 3 and self.s_sub1x_scratch.bytes > 0) {
            const dw_stride: c_int = if (lin_idx <= 1) @intCast(@max(@as(usize, 1), self.opts.attn_dw_stride)) else 1;
            try hal.check(hal.osai_sub1x_nvfp4_bwd_pair(
                hal.osai_cuda_get_stream(self.ctx),
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                @intCast(M),
                @intCast(N),
                @intCast(K),
                self.ptr(dY),
                self.ptr(W),
                self.ptr(X),
                beta,
                self.ptr(dX),
                self.ptr(dW),
                self.ptr(self.s_sub1x_scratch),
                self.s_sub1x_scratch.bytes,
                dw_stride,
                1,
                self.fp4Seed(slot_idx, lin_idx, 2),
                self.ptr(self.step_counter_dev),
            ));
        } else if (eff_bwd == .fp8 or (eff_bwd == .default and self.opts.precision == .fp8)) {
            try hal.check(hal.osai_fp8_linear_bwd_pair(
                hal.osai_cuda_get_stream(self.ctx),
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                @intCast(M),
                @intCast(N),
                @intCast(K),
                self.ptr(dY),
                self.ptr(W),
                self.ptr(X),
                beta,
                self.ptr(dX),
                self.ptr(dW),
                self.ptr(self.s_fp8_a),
                self.ptr(self.s_fp8_c),
                self.ptr(self.s_fp8_b),
                self.fp8StatePtr(slot_idx, lin_idx, 2),
                self.fp8StatePtr(slot_idx, lin_idx, 3),
                self.fp8StatePtr(slot_idx, lin_idx, 5),
            ));
        } else if (eff_bwd == .bf16) {
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, @intCast(M), @intCast(K), @intCast(N), 1.0, self.ptr(dY), self.ptr(W), 0.0, self.ptr(dX)));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, @intCast(N), @intCast(K), @intCast(M), 1.0, self.ptr(dY), self.ptr(X), beta, self.ptr(dW)));
        } else {
            try self.linearBwdDx(slot_idx, lin_idx, M, N, K, dY, W, dX);
            try self.linearBwdDw(slot_idx, lin_idx, M, N, K, dY, X, beta, dW);
        }
    }

    fn applyOpt(self: *ZellerTrainer, w: SlabSlice, dw: SlabSlice, m: SlabSlice, v: SlabSlice, clip_dev: ?*const anyopaque, salt: u32) !void {
        try hal.check(hal.osai_stochastic_bf16_adamw_fast(
            hal.osai_cuda_get_stream(self.ctx),
            self.ptr(w),
            self.ptr(dw),
            self.ptr(m),
            self.ptr(v),
            clip_dev,
            self.ptr(self.step_counter_dev),
            w.elem_count,
            self.opts.lr,
            self.opts.beta1,
            self.opts.beta2,
            self.opts.eps,
            self.opts.wd,
            salt,
        ));
    }

    inline fn applyNorMuon2D(
        self: *ZellerTrainer,
        w: SlabSlice,
        dw: SlabSlice,
        m: SlabSlice,
        rows: usize,
        cols: usize,
        clip_dev: ?*const anyopaque,
        salt: u32,
    ) !void {
        try hal.check(hal.osai_normuon_step_fast(
            hal.osai_cuda_get_stream(self.ctx),
            hal.osai_cuda_get_lt_handle(self.ctx),
            hal.osai_cuda_get_lt_workspace(self.ctx),
            hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
            self.ptr(w),
            self.ptr(dw),
            self.ptr(m),
            self.ptr(self.s_muon_x),
            self.ptr(self.s_muon_a),
            self.ptr(self.s_muon_b),
            clip_dev,
            self.ptr(self.step_counter_dev),
            @intCast(rows),
            @intCast(cols),
            self.opts.muon_lr,
            self.opts.beta2,
            self.opts.wd,
            5,
            salt,
        ));
    }

    inline fn applyLayerOpt(self: *ZellerTrainer, li: usize, clip_dev: ?*const anyopaque) !void {
        const lw = self.layers_w[li];
        const ldw = self.layers_dw[li];
        const lm = self.layers_m[li];
        const lv = self.layers_v[li];
        const base_salt: u32 = @intCast((li + 1) * 16);
        const d = self.cfg.d_model;
        const qd = self.cfg.qDim();
        const qkv_dim = qd + 2 * self.cfg.kvDim();
        const ff = self.cfg.d_ff;

        // 1D norms (and MoE router) always use Stochastic-BF16 Cautious AdamW
        try self.applyOpt(lw.attn_norm, ldw.attn_norm, lm.attn_norm, lv.attn_norm, clip_dev, base_salt + 1);
        try self.applyOpt(lw.mlp_norm, ldw.mlp_norm, lm.mlp_norm, lv.mlp_norm, clip_dev, base_salt + 4);
        if (self.cfg.isMoe()) {
            try self.applyOpt(lw.w_router, ldw.w_router, lm.w_router, lv.w_router, clip_dev, base_salt + 7);
        }

        if (self.opts.optimizer == .normuon) {
            try self.applyNorMuon2D(lw.wqkv, ldw.wqkv, lm.wqkv, qkv_dim, d, clip_dev, base_salt + 2);
            try self.applyNorMuon2D(lw.wo, ldw.wo, lm.wo, d, qd, clip_dev, base_salt + 3);
            if (self.cfg.isMoe()) {
                try self.applyOpt(lw.w_gu, ldw.w_gu, lm.w_gu, lv.w_gu, clip_dev, base_salt + 5);
                try self.applyOpt(lw.w_down, ldw.w_down, lm.w_down, lv.w_down, clip_dev, base_salt + 6);
            } else {
                const ff_gu: usize = if (self.opts.mlp_act == .relu2) ff else 2 * ff;
                try self.applyNorMuon2D(lw.w_gu, ldw.w_gu, lm.w_gu, ff_gu, d, clip_dev, base_salt + 5);
                try self.applyNorMuon2D(lw.w_down, ldw.w_down, lm.w_down, d, ff, clip_dev, base_salt + 6);
            }
        } else {
            try self.applyOpt(lw.wqkv, ldw.wqkv, lm.wqkv, lv.wqkv, clip_dev, base_salt + 2);
            try self.applyOpt(lw.wo, ldw.wo, lm.wo, lv.wo, clip_dev, base_salt + 3);
            try self.applyOpt(lw.w_gu, ldw.w_gu, lm.w_gu, lv.w_gu, clip_dev, base_salt + 5);
            try self.applyOpt(lw.w_down, ldw.w_down, lm.w_down, lv.w_down, clip_dev, base_salt + 6);
        }
    }

    /// Record the transformer forward pass (embedding -> looped/standard blocks -> final RMSNorm into `s_h_cur`).
    fn recordForwardPass(self: *ZellerTrainer) !void {
        @setEvalBranchQuota(20000);
        const cfg = self.cfg;
        const b: c_int = @intCast(self.opts.batch);
        const t: c_int = @intCast(self.opts.seq);
        const bt: usize = self.opts.batch * self.opts.seq;
        const bt_i: c_int = @intCast(bt);
        const d: usize = cfg.d_model;
        const d_i: c_int = @intCast(d);
        const h_i: c_int = @intCast(cfg.n_heads);
        const hkv_i: c_int = @intCast(cfg.n_kv_heads);
        const dh_i: c_int = @intCast(cfg.head_dim);
        const qd: usize = cfg.qDim();
        const qkv_dim: usize = qd + 2 * cfg.kvDim();
        const ff: usize = cfg.d_ff;
        const soft_swiglu: c_int = if (cfg.use_soft_swiglu) 1 else 0;
        const stream = hal.osai_cuda_get_stream(self.ctx);

        // === FORWARD PASS (Fused Residual-Add + RMSNorm pipeline, 128-bit vectorized!) ===
        try hal.check(hal.osai_embed_fwd(self.ctx, self.ptr(self.input_ids), self.ptr(self.w_emb), self.ptr(self.slots[0].h_in), bt_i, d_i));
        try hal.check(hal.osai_rmsnorm_fwd_fast(
            stream,
            self.ptr(self.slots[0].h_in),
            self.ptr(self.layers_w[self.schedule[0].phys_layer].attn_norm),
            self.ptr(self.s_xnorm),
            self.ptr(self.slots[0].attn_rstd),
            bt_i,
            d_i,
            cfg.rms_eps,
        ));

        for (self.schedule, 0..) |step_s, si| {
            const lw = self.layers_w[step_s.phys_layer];
            const sl = self.slots[si];

            // Attention sub-block (s_xnorm already holds rmsnorm(sl.h_in, lw.attn_norm)!)
            try self.linearFwd(si, 0, bt, qkv_dim, d, self.s_xnorm, lw.wqkv, self.s_qkv);
            try hal.check(hal.osai_qkv_split_rope_fwd(self.ctx, self.ptr(self.s_qkv), self.ptr(sl.q), self.ptr(sl.k), self.ptr(sl.v), b, t, h_i, hkv_i, dh_i, cfg.rope_theta));
            if (self.opts.use_wmma_attn) {
                try hal.check(hal.osai_flash_attn_wmma_fwd(stream, self.ptr(sl.q), self.ptr(sl.k), self.ptr(sl.v), self.ptr(sl.attn_out), self.ptr(sl.lse), b, t, h_i, hkv_i, dh_i));
            } else {
                try hal.check(hal.osai_flash_attn_gqa_fwd(self.ctx, self.ptr(sl.q), self.ptr(sl.k), self.ptr(sl.v), self.ptr(sl.attn_out), self.ptr(sl.lse), b, t, h_i, hkv_i, dh_i));
            }
            try self.linearFwd(si, 1, bt, d, qd, sl.attn_out, lw.wo, self.s_oproj);
            // Fused residual add + MLP RMSNorm (single HBM pass!)
            try hal.check(hal.osai_add_rmsnorm_fwd_fast(
                stream,
                self.ptr(sl.h_in),
                self.ptr(self.s_oproj),
                self.ptr(lw.mlp_norm),
                self.ptr(sl.h_mid),
                self.ptr(self.s_xnorm),
                self.ptr(sl.mlp_rstd),
                bt_i,
                d_i,
                cfg.rms_eps,
            ));

            // MLP / Sparse Top-K MoE sub-block (s_xnorm already holds rmsnorm(sl.h_mid, lw.mlp_norm)!)
            if (cfg.isMoe()) {
                const e_i: c_int = @intCast(cfg.n_experts);
                const k_i: c_int = @intCast(cfg.top_k);
                const ffe_i: c_int = @intCast(cfg.d_ff_exp);
                const tot_i: c_int = @intCast(bt * cfg.top_k);
                const use_sig: c_int = if (cfg.moe_use_sigmoid) 1 else 0;
                const exp_bias_ptr = self.ptr(self.moe_expert_bias[step_s.phys_layer]);
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, e_i, d_i, 1.0, self.ptr(self.s_xnorm), self.ptr(lw.w_router), 0.0, self.ptr(sl.router_logits)));
                try hal.check(hal.osai_moe_router_topk_fwd(stream, self.ptr(sl.router_logits), exp_bias_ptr, self.ptr(sl.topk_idx), self.ptr(sl.topk_weights), self.ptr(sl.expert_counts), self.ptr(sl.expert_offsets), self.ptr(sl.perm_tok), self.ptr(sl.perm_slot_of_tk), bt_i, e_i, k_i, cfg.route_scale, use_sig));
                try hal.check(hal.osai_moe_gather_tokens(stream, self.ptr(self.s_xnorm), self.ptr(sl.perm_tok), self.ptr(self.s_moe_x_perm), bt_i, d_i, k_i));
                if (self.use_fp4_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp4_fwd(stream, self.ptr(self.s_moe_x_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_gu_perm), self.ptr(self.s_moe_fp4_scratch), self.s_moe_fp4_scratch.bytes, e_i, tot_i, 2 * ffe_i, d_i, self.moeFp4Format(), self.moeFp4Flags(false), self.fp4Seed(si, 2, 0), self.ptr(self.step_counter_dev)));
                } else if (self.use_fp8_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp8_fwd(stream, self.ptr(self.s_moe_x_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_gu_perm), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, e_i, tot_i, 2 * ffe_i, d_i));
                } else {
                    try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(self.s_moe_x_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_gu_perm), e_i, tot_i, 2 * ffe_i, d_i));
                }
                try hal.check(hal.osai_swiglu_fwd_fast(stream, self.ptr(self.s_moe_gu_perm), self.ptr(self.s_moe_h_perm), tot_i, ffe_i, soft_swiglu));
                if (self.use_fp4_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp4_fwd(stream, self.ptr(self.s_moe_h_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_y_perm), self.ptr(self.s_moe_fp4_scratch), self.s_moe_fp4_scratch.bytes, e_i, tot_i, d_i, ffe_i, self.moeFp4Format(), self.moeFp4Flags(false), self.fp4Seed(si, 3, 0), self.ptr(self.step_counter_dev)));
                } else if (self.use_fp8_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp8_fwd(stream, self.ptr(self.s_moe_h_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_y_perm), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, e_i, tot_i, d_i, ffe_i));
                } else {
                    try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(self.s_moe_h_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_y_perm), e_i, tot_i, d_i, ffe_i));
                }
                try hal.check(hal.osai_moe_scatter_combine_fwd(stream, self.ptr(self.s_moe_y_perm), self.ptr(sl.topk_weights), self.ptr(sl.perm_slot_of_tk), self.ptr(self.s_oproj), bt_i, d_i, k_i));
            } else if (self.opts.mlp_act == .relu2) {
                try self.linearFwd(si, 2, bt, ff, d, self.s_xnorm, lw.w_gu, self.s_d_gu);
                if (self.opts.sub1x_bwd) {
                    const sp = self.sub1xSlotOffsets(si);
                    try hal.check(hal.osai_sub1x_relu2_fwd_rowmask(stream, self.ptr(self.s_d_gu), self.ptr(sl.gu), sp.row_mask, sp.nnz_u64, bt_i, @intCast(ff), self.opts.sub1x_alpha));
                } else {
                    try hal.check(hal.osai_sub1x_relu2_fwd(stream, self.ptr(self.s_d_gu), self.ptr(sl.gu), bt * ff));
                }
                try self.linearFwd(si, 3, bt, d, ff, sl.gu, lw.w_down, self.s_oproj);
            } else {
                try self.linearFwd(si, 2, bt, 2 * ff, d, self.s_xnorm, lw.w_gu, sl.gu);
                try hal.check(hal.osai_swiglu_fwd_fast(stream, self.ptr(sl.gu), self.ptr(self.s_ffn_act), bt_i, @intCast(ff), soft_swiglu));
                try self.linearFwd(si, 3, bt, d, ff, self.s_ffn_act, lw.w_down, self.s_oproj);
            }
            // Fused residual add + NEXT layer Attn RMSNorm (or Final RMSNorm on last layer!)
            if (si + 1 < self.schedule.len) {
                const next_sl = self.slots[si + 1];
                const next_lw = self.layers_w[self.schedule[si + 1].phys_layer];
                try hal.check(hal.osai_add_rmsnorm_fwd_fast(
                    stream,
                    self.ptr(sl.h_mid),
                    self.ptr(self.s_oproj),
                    self.ptr(next_lw.attn_norm),
                    self.ptr(next_sl.h_in),
                    self.ptr(self.s_xnorm),
                    self.ptr(next_sl.attn_rstd),
                    bt_i,
                    d_i,
                    cfg.rms_eps,
                ));
            } else {
                try hal.check(hal.osai_add_rmsnorm_fwd_fast(
                    stream,
                    self.ptr(sl.h_mid),
                    self.ptr(self.s_oproj),
                    self.ptr(self.w_final_norm),
                    self.ptr(self.h_final_in),
                    self.ptr(self.s_h_cur),
                    self.ptr(self.final_rstd),
                    bt_i,
                    d_i,
                    cfg.rms_eps,
                ));
            }
        }
    }

    /// Forward-only single-pass validation loss (zero backward GEMMs, zero optimizer updates,
    /// zero mutation of persistent delayed-scaling FP8 state).
    pub fn evalLossStep(self: *ZellerTrainer) !f32 {
        const prev_eval = self.in_eval;
        self.in_eval = true;
        defer self.in_eval = prev_eval;
        try self.recordForwardPass();
        const bt: usize = self.opts.batch * self.opts.seq;
        try hal.check(hal.osai_cce_fwd_bwd(
            hal.osai_cuda_get_stream(self.ctx),
            hal.osai_cuda_get_lt_handle(self.ctx),
            hal.osai_cuda_get_lt_workspace(self.ctx),
            hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
            self.ptr(self.s_h_cur),
            self.ptr(self.w_head),
            self.ptr(self.target_ids),
            self.ptr(self.loss_dev),
            null,
            null,
            self.ptr(self.s_logits),
            self.s_logits.bytes,
            @intCast(bt),
            @intCast(self.cfg.d_model),
            @intCast(self.cfg.vocab_size),
            self.cfg.logit_softcap,
            @intCast(self.opts.cce_chunk_tokens),
        ));
        var loss_val: f32 = 0.0;
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &loss_val, self.ptr(self.loss_dev), @sizeOf(f32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));
        return loss_val;
    }

    /// Record ONE complete training step onto the CUDA stream (capturable in a single CUDA Graph!).
    pub fn recordStepOps(self: *ZellerTrainer, run_optimizer: bool) !void {
        @setEvalBranchQuota(20000);
        const cfg = self.cfg;
        const b: c_int = @intCast(self.opts.batch);
        const t: c_int = @intCast(self.opts.seq);
        const bt: usize = self.opts.batch * self.opts.seq;
        const bt_i: c_int = @intCast(bt);
        const d: usize = cfg.d_model;
        const d_i: c_int = @intCast(d);
        const h_i: c_int = @intCast(cfg.n_heads);
        const hkv_i: c_int = @intCast(cfg.n_kv_heads);
        const dh_i: c_int = @intCast(cfg.head_dim);
        const qd: usize = cfg.qDim();
        const qkv_dim: usize = qd + 2 * cfg.kvDim();
        const ff: usize = cfg.d_ff;
        const v: usize = cfg.vocab_size;
        const soft_swiglu: c_int = if (cfg.use_soft_swiglu) 1 else 0;
        const stream = hal.osai_cuda_get_stream(self.ctx);

        // Advance on-device step counter first (so captured CUDA Graph increments t=1,2,3... cleanly!)
        if (run_optimizer and self.opts.fused_bwd_opt and self.world_size > 1) {
            return error.UnsupportedFusedOptMultiRank;
        }
        if (run_optimizer) {
            try hal.check(hal.osai_inc_u32_dev(self.ctx, self.ptr(self.step_counter_dev)));
        }

        // Zero embedding grad (and norm/head grads handled by beta=0 or memset)
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.dw_emb), self.dw_emb.bytes));
        if (!self.opts.fused_bwd_opt or !run_optimizer) {
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.grad_norm_sq_dev), self.grad_norm_sq_dev.bytes));
        }

        // Forward pass -> final RMSNorm output in `s_h_cur`
        try self.recordForwardPass();

        // === LM HEAD + CROSS-ENTROPY + BACKWARD ===
        if (self.opts.use_cce) {
            // Chunked Cut-Cross-Entropy + Logit Softcap (8x-16x less logit VRAM; dW runs before dH so s_h_cur in-place is safe!)
            try hal.check(hal.osai_cce_fwd_bwd(
                stream,
                hal.osai_cuda_get_lt_handle(self.ctx),
                hal.osai_cuda_get_lt_workspace(self.ctx),
                hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                self.ptr(self.s_h_cur),
                self.ptr(self.w_head),
                self.ptr(self.target_ids),
                self.ptr(self.loss_dev),
                self.ptr(self.s_h_cur),
                self.ptr(self.dw_head),
                self.ptr(self.s_logits),
                self.s_logits.bytes,
                bt_i,
                d_i,
                @intCast(v),
                cfg.logit_softcap,
                @intCast(self.opts.cce_chunk_tokens),
            ));
        } else {
            // Legacy full [BT, V] LM Head + Fused CE + Softcap + In-Place dLogits (NEVER NVFP4 on LM_head!)
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, @intCast(v), d_i, 1.0, self.ptr(self.s_h_cur), self.ptr(self.w_head), 0.0, self.ptr(self.s_logits)));
            try hal.check(hal.osai_fused_ce_fwd_bwd_fast(stream, self.ptr(self.s_logits), self.ptr(self.target_ids), self.ptr(self.loss_dev), bt_i, @intCast(v), cfg.logit_softcap));
            const lm_bwd_fp8 = ((self.effBwdPrec() == .fp8 or self.effBwdPrec() == .nvfp4_sr) and
                self.s_fp8_a.bytes >= bt * v and self.s_fp8_b.bytes >= @max(v * d, bt * d) and
                (d % 16 == 0 and v % 16 == 0));
            if (lm_bwd_fp8) {
                // Compute dW_head FIRST while s_h_cur holds h_norm, then overwrite s_h_cur with d_h_norm in FP8!
                try hal.check(hal.osai_fp8_linear_bwd_dw(
                    stream,
                    hal.osai_cuda_get_lt_handle(self.ctx),
                    hal.osai_cuda_get_lt_workspace(self.ctx),
                    hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                    bt_i,
                    @intCast(v),
                    d_i,
                    self.ptr(self.s_logits),
                    self.ptr(self.s_h_cur),
                    0.0,
                    self.ptr(self.dw_head),
                    self.ptr(self.s_fp8_a),
                    self.ptr(self.s_fp8_b),
                    null,
                    null,
                ));
                try hal.check(hal.osai_fp8_linear_bwd_dx(
                    stream,
                    hal.osai_cuda_get_lt_handle(self.ctx),
                    hal.osai_cuda_get_lt_workspace(self.ctx),
                    hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                    bt_i,
                    @intCast(v),
                    d_i,
                    self.ptr(self.s_logits),
                    self.ptr(self.w_head),
                    self.ptr(self.s_h_cur),
                    self.ptr(self.s_fp8_a),
                    self.ptr(self.s_fp8_b),
                    null,
                    null,
                ));
            } else {
                // Compute dW_head FIRST while s_h_cur holds h_norm, then overwrite s_h_cur with d_h_norm!
                try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, @intCast(v), d_i, bt_i, 1.0, self.ptr(self.s_logits), self.ptr(self.s_h_cur), 0.0, self.ptr(self.dw_head)));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, d_i, @intCast(v), 1.0, self.ptr(self.s_logits), self.ptr(self.w_head), 0.0, self.ptr(self.s_h_cur)));
            }
        }

        // Final RMSNorm backward (persistent low-contention grid -> writes initial dH into s_dh_a)
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_dw_norm_f32), self.s_dw_norm_f32.bytes));
        try hal.check(hal.osai_rmsnorm_bwd_fast(stream, self.ptr(self.h_final_in), self.ptr(self.w_final_norm), self.ptr(self.final_rstd), self.ptr(self.s_h_cur), self.ptr(self.s_dh_a), self.ptr(self.s_dw_norm_f32), bt_i, d_i));
        try hal.check(hal.osai_f32_to_bf16_copy(self.ctx, self.ptr(self.s_dw_norm_f32), self.ptr(self.dw_final_norm), d));

        if (run_optimizer and self.opts.fused_bwd_opt) {
            try self.applyOpt(self.w_head, self.dw_head, self.m_head, self.v_head, null, 9001);
            try self.applyOpt(self.w_final_norm, self.dw_final_norm, self.m_final_norm, self.v_final_norm, null, 9002);
        } else if (!run_optimizer and self.opts.fused_bwd_opt) {
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_final_norm), self.ptr(self.grad_norm_sq_dev), self.dw_final_norm.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_head), self.ptr(self.grad_norm_sq_dev), self.dw_head.elem_count));
        }

        // Reverse through effective layers (s_dh_a accumulates dH IN-PLACE via osai_rmsnorm_bwd_add_fast!)
        var rev_i: usize = self.schedule.len;
        while (rev_i > 0) {
            rev_i -= 1;
            const step_s = self.schedule[rev_i];
            const li = step_s.phys_layer;
            const lw = self.layers_w[li];
            const ldw = self.layers_dw[li];
            const sl = self.slots[rev_i];
            const dw_beta: f32 = if (step_s.first_bwd_visit) 0.0 else 1.0;

            // --- MLP / Sparse Top-K MoE Backward ---
            try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sl.h_mid), self.ptr(lw.mlp_norm), self.ptr(self.s_xnorm), self.ptr(sl.mlp_rstd), bt_i, d_i, cfg.rms_eps));

            if (cfg.isMoe()) {
                const e_i: c_int = @intCast(cfg.n_experts);
                const k_i: c_int = @intCast(cfg.top_k);
                const ffe_i: c_int = @intCast(cfg.d_ff_exp);
                const tot_i: c_int = @intCast(bt * cfg.top_k);
                const use_sig: c_int = if (cfg.moe_use_sigmoid) 1 else 0;

                // Recompute MoE permuted intermediates inside Scope A scratch (zero per-layer MoE activation HBM!)
                try hal.check(hal.osai_moe_gather_tokens(stream, self.ptr(self.s_xnorm), self.ptr(sl.perm_tok), self.ptr(self.s_moe_x_perm), bt_i, d_i, k_i));
                if (self.use_fp4_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp4_fwd(stream, self.ptr(self.s_moe_x_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_gu_perm), self.ptr(self.s_moe_fp4_scratch), self.s_moe_fp4_scratch.bytes, e_i, tot_i, 2 * ffe_i, d_i, self.moeFp4Format(), self.moeFp4Flags(false), self.fp4Seed(rev_i, 2, 0), self.ptr(self.step_counter_dev)));
                } else if (self.use_fp8_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp8_fwd(stream, self.ptr(self.s_moe_x_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_gu_perm), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, e_i, tot_i, 2 * ffe_i, d_i));
                } else {
                    try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(self.s_moe_x_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_gu_perm), e_i, tot_i, 2 * ffe_i, d_i));
                }
                try hal.check(hal.osai_swiglu_fwd_fast(stream, self.ptr(self.s_moe_gu_perm), self.ptr(self.s_moe_h_perm), tot_i, ffe_i, soft_swiglu));
                if (self.use_fp4_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp4_fwd(stream, self.ptr(self.s_moe_h_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_y_perm), self.ptr(self.s_moe_fp4_scratch), self.s_moe_fp4_scratch.bytes, e_i, tot_i, d_i, ffe_i, self.moeFp4Format(), self.moeFp4Flags(false), self.fp4Seed(rev_i, 3, 0), self.ptr(self.step_counter_dev)));
                } else if (self.use_fp8_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp8_fwd(stream, self.ptr(self.s_moe_h_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_y_perm), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, e_i, tot_i, d_i, ffe_i));
                } else {
                    try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(self.s_moe_h_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_y_perm), e_i, tot_i, d_i, ffe_i));
                }

                // Scatter-combine backward + router backward
                try hal.check(hal.osai_moe_scatter_combine_bwd(stream, self.ptr(self.s_dh_a), self.ptr(self.s_moe_y_perm), self.ptr(sl.topk_weights), self.ptr(sl.perm_slot_of_tk), self.ptr(self.s_moe_dy_perm), self.ptr(self.s_moe_d_topk_w), bt_i, d_i, k_i));
                try hal.check(hal.osai_moe_router_bwd(stream, self.ptr(sl.router_logits), self.ptr(sl.topk_idx), self.ptr(sl.topk_weights), self.ptr(self.s_moe_d_topk_w), self.ptr(self.s_moe_d_router_logits), bt_i, e_i, k_i, cfg.route_scale, use_sig));

                // Router linear backward -> initial s_d_xnorm + dW_router
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, d_i, e_i, 1.0, self.ptr(self.s_moe_d_router_logits), self.ptr(lw.w_router), 0.0, self.ptr(self.s_d_xnorm)));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, e_i, d_i, bt_i, 1.0, self.ptr(self.s_moe_d_router_logits), self.ptr(self.s_xnorm), dw_beta, self.ptr(ldw.w_router)));

                // Grouped W_down backward -> dH_perm (FP4/FP8 when enabled), dW_down (exact BF16)
                if (self.use_fp4_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp4_bwd_dx(stream, self.ptr(self.s_moe_dy_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_dh_perm), self.ptr(self.s_moe_fp4_scratch), self.s_moe_fp4_scratch.bytes, e_i, tot_i, d_i, ffe_i, self.moeFp4Format(), self.moeFp4Flags(true), self.fp4Seed(rev_i, 3, 1), self.ptr(self.step_counter_dev)));
                } else if (self.use_fp8_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp8_bwd_dx(stream, self.ptr(self.s_moe_dy_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_dh_perm), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, e_i, tot_i, d_i, ffe_i));
                } else {
                    try hal.check(hal.osai_moe_grouped_gemm_bwd_dx(stream, self.ptr(self.s_moe_dy_perm), self.ptr(lw.w_down), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_dh_perm), e_i, tot_i, d_i, ffe_i));
                }
                try hal.check(hal.osai_moe_grouped_gemm_bwd_dw(stream, self.ptr(self.s_moe_dy_perm), self.ptr(self.s_moe_h_perm), self.ptr(sl.expert_offsets), self.ptr(ldw.w_down), e_i, tot_i, d_i, ffe_i, dw_beta));

                // SwiGLU backward on permuted expert activations
                try hal.check(hal.osai_swiglu_bwd_fast(stream, self.ptr(self.s_moe_gu_perm), self.ptr(self.s_moe_dh_perm), self.ptr(self.s_moe_dgu_perm), tot_i, ffe_i, soft_swiglu));

                // Grouped W_gu backward -> dX_perm (FP4/FP8 when enabled), dW_gu (exact BF16)
                if (self.use_fp4_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp4_bwd_dx(stream, self.ptr(self.s_moe_dgu_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_dx_perm), self.ptr(self.s_moe_fp4_scratch), self.s_moe_fp4_scratch.bytes, e_i, tot_i, 2 * ffe_i, d_i, self.moeFp4Format(), self.moeFp4Flags(true), self.fp4Seed(rev_i, 2, 1), self.ptr(self.step_counter_dev)));
                } else if (self.use_fp8_moe) {
                    try hal.check(hal.osai_moe_grouped_gemm_fp8_bwd_dx(stream, self.ptr(self.s_moe_dgu_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_dx_perm), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, e_i, tot_i, 2 * ffe_i, d_i));
                } else {
                    try hal.check(hal.osai_moe_grouped_gemm_bwd_dx(stream, self.ptr(self.s_moe_dgu_perm), self.ptr(lw.w_gu), self.ptr(sl.expert_offsets), self.ptr(self.s_moe_dx_perm), e_i, tot_i, 2 * ffe_i, d_i));
                }
                try hal.check(hal.osai_moe_grouped_gemm_bwd_dw(stream, self.ptr(self.s_moe_dgu_perm), self.ptr(self.s_moe_x_perm), self.ptr(sl.expert_offsets), self.ptr(ldw.w_gu), e_i, tot_i, 2 * ffe_i, d_i, dw_beta));

                // Zero-host-sync DeepSeek-V3 aux-loss-free expert bias update (single-rank CUDA Graph safe).
                // When world_size > 1, updateMoeExpertBiasesDist() aggregates across visits & AllReduces
                // counts across DP ranks after the step completes so replicas never diverge.
                if (run_optimizer and self.world_size <= 1) {
                    try hal.check(hal.osai_moe_update_expert_bias(stream, self.ptr(self.moe_expert_bias[li]), self.ptr(sl.expert_counts), bt_i, e_i, k_i, 1e-3, 2.0));
                }

                // Gather backward -> s_oproj, then accumulate onto s_d_xnorm (aliasing-safe y == a!)
                try hal.check(hal.osai_moe_gather_bwd(stream, self.ptr(self.s_moe_dx_perm), self.ptr(sl.perm_slot_of_tk), self.ptr(self.s_oproj), bt_i, d_i, k_i));
                try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.s_d_xnorm), self.ptr(self.s_oproj), self.ptr(self.s_d_xnorm), bt * d));
            } else if (self.opts.mlp_act == .relu2) {
                if (self.opts.sub1x_bwd) {
                    const sp = self.sub1xSlotOffsets(rev_i);
                    const is_dense: c_int = if (step_s.phys_layer == 0) 1 else 0;
                    const use_sparse = (step_s.phys_layer > 0 and self.sub1x_use_sparse[rev_i]);
                    try hal.check(hal.osai_sub1x_select_mode(
                        stream,
                        sp.nnz_u64,
                        @intCast(bt * ff),
                        is_dense,
                        0.012,
                        0.025,
                        hal.OSAI_SUB1X_MODE_DENSE_NVFP4,
                        sp.mode_i32,
                        if (self.sub1x_stats_dev.bytes > 0) self.ptr(self.sub1x_stats_dev) else null,
                    ));
                    try hal.check(hal.osai_sub1x_family_k_mlp_bwd(
                        stream,
                        hal.osai_cuda_get_lt_handle(self.ctx),
                        hal.osai_cuda_get_lt_workspace(self.ctx),
                        hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
                        self.ptr(self.s_xnorm),
                        self.ptr(lw.w_gu),
                        self.ptr(lw.w_down),
                        self.ptr(sl.gu),
                        self.ptr(self.s_dh_a),
                        if (use_sparse) sp.row_mask else null,
                        if (use_sparse) sp.col_mask else null,
                        if (use_sparse) sp.mode_i32 else null,
                        self.ptr(self.s_d_xnorm),
                        self.ptr(ldw.w_gu),
                        self.ptr(ldw.w_down),
                        self.ptr(self.s_sub1x_scratch),
                        self.s_sub1x_scratch.bytes,
                        bt_i,
                        d_i,
                        @intCast(ff),
                        dw_beta,
                        self.fp4Seed(rev_i, 2, 1),
                        self.ptr(self.step_counter_dev),
                        1,
                    ));
                } else {
                    try self.linearBwdPair(rev_i, 3, bt, d, ff, self.s_dh_a, lw.w_down, sl.gu, dw_beta, self.s_d_ffn, ldw.w_down);
                    try hal.check(hal.osai_sub1x_relu2_bwd_from_h(stream, self.ptr(sl.gu), self.ptr(self.s_d_ffn), self.ptr(self.s_d_gu), bt * ff));
                    try self.linearBwdPair(rev_i, 2, bt, ff, d, self.s_d_gu, lw.w_gu, self.s_xnorm, dw_beta, self.s_d_xnorm, ldw.w_gu);
                }
            } else {
                // Recompute lightweight SwiGLU activation (zero extra saved HBM!)
                try hal.check(hal.osai_swiglu_fwd_fast(stream, self.ptr(sl.gu), self.ptr(self.s_ffn_act), bt_i, @intCast(ff), soft_swiglu));

                // d_ffn = dH @ W_down; dW_down += dH^T @ ffn_act (single-read fused dY in FP8!)
                try self.linearBwdPair(rev_i, 3, bt, d, ff, self.s_dh_a, lw.w_down, self.s_ffn_act, dw_beta, self.s_d_ffn, ldw.w_down);

                // SwiGLU backward: d_gu
                try hal.check(hal.osai_swiglu_bwd_fast(stream, self.ptr(sl.gu), self.ptr(self.s_d_ffn), self.ptr(self.s_d_gu), bt_i, @intCast(ff), soft_swiglu));

                // d_xnorm = d_gu @ W_gu; dW_gu += d_gu^T @ xnorm (single-read fused dY in FP8!)
                try self.linearBwdPair(rev_i, 2, bt, 2 * ff, d, self.s_d_gu, lw.w_gu, self.s_xnorm, dw_beta, self.s_d_xnorm, ldw.w_gu);
            }

            // Fused MLP RMSNorm backward + in-place residual gradient add directly onto s_dh_a!
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_dw_norm_f32), self.s_dw_norm_f32.bytes));
            try hal.check(hal.osai_rmsnorm_bwd_add_fast(stream, self.ptr(sl.h_mid), self.ptr(lw.mlp_norm), self.ptr(sl.mlp_rstd), self.ptr(self.s_d_xnorm), self.ptr(self.s_dh_a), self.ptr(self.s_dw_norm_f32), bt_i, d_i));
            if (step_s.first_bwd_visit) {
                try hal.check(hal.osai_f32_to_bf16_copy(self.ctx, self.ptr(self.s_dw_norm_f32), self.ptr(ldw.mlp_norm), d));
            } else {
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_dw_norm_f32), self.ptr(ldw.mlp_norm), d));
            }

            // --- Attention Backward (incoming dH_mid is already in s_dh_a!) ---
            try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sl.h_in), self.ptr(lw.attn_norm), self.ptr(self.s_xnorm), self.ptr(sl.attn_rstd), bt_i, d_i, cfg.rms_eps));

            // dO = dH_mid @ W_o; dW_o += dH_mid^T @ attn_out (single-read fused dY in FP8!)
            try self.linearBwdPair(rev_i, 1, bt, d, qd, self.s_dh_a, lw.wo, sl.attn_out, dw_beta, self.s_do, ldw.wo);

            // FlashAttention GQA backward -> dQ, dK, dV (uses precomputed D = dot(O, dO) fast path!)
            if (self.opts.use_wmma_attn) {
                try hal.check(hal.osai_flash_attn_wmma_bwd_ex(stream, self.ptr(sl.q), self.ptr(sl.k), self.ptr(sl.v), self.ptr(sl.attn_out), self.ptr(sl.lse), self.ptr(self.s_do), self.ptr(self.s_dq), self.ptr(self.s_dk), self.ptr(self.s_dv), b, t, h_i, hkv_i, dh_i, self.ptr(self.s_attn_d)));
            } else {
                try hal.check(hal.osai_flash_attn_gqa_bwd(self.ctx, self.ptr(sl.q), self.ptr(sl.k), self.ptr(sl.v), self.ptr(sl.attn_out), self.ptr(sl.lse), self.ptr(self.s_do), self.ptr(self.s_dq), self.ptr(self.s_dk), self.ptr(self.s_dv), b, t, h_i, hkv_i, dh_i));
            }

            // RoPE backward + merge -> dqkv
            try hal.check(hal.osai_qkv_merge_rope_bwd(self.ctx, self.ptr(self.s_dq), self.ptr(self.s_dk), self.ptr(self.s_dv), self.ptr(self.s_dqkv), b, t, h_i, hkv_i, dh_i, cfg.rope_theta));

            // d_xnorm = dqkv @ W_qkv; dW_qkv += dqkv^T @ xnorm (single-read fused dY in FP8!)
            try self.linearBwdPair(rev_i, 0, bt, qkv_dim, d, self.s_dqkv, lw.wqkv, self.s_xnorm, dw_beta, self.s_d_xnorm, ldw.wqkv);

            // Fused Attn RMSNorm backward + in-place residual gradient add directly onto s_dh_a!
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_dw_norm_f32), self.s_dw_norm_f32.bytes));
            try hal.check(hal.osai_rmsnorm_bwd_add_fast(stream, self.ptr(sl.h_in), self.ptr(lw.attn_norm), self.ptr(sl.attn_rstd), self.ptr(self.s_d_xnorm), self.ptr(self.s_dh_a), self.ptr(self.s_dw_norm_f32), bt_i, d_i));
            if (step_s.first_bwd_visit) {
                try hal.check(hal.osai_f32_to_bf16_copy(self.ctx, self.ptr(self.s_dw_norm_f32), self.ptr(ldw.attn_norm), d));
            } else {
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_dw_norm_f32), self.ptr(ldw.attn_norm), d));
            }

            // Accumulate per-layer grad norm BEFORE alias reuse when inspecting gradients in fused mode.
            if (!run_optimizer and self.opts.fused_bwd_opt and step_s.last_bwd_visit) {
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.attn_norm), self.ptr(self.grad_norm_sq_dev), ldw.attn_norm.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wqkv), self.ptr(self.grad_norm_sq_dev), ldw.wqkv.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wo), self.ptr(self.grad_norm_sq_dev), ldw.wo.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.mlp_norm), self.ptr(self.grad_norm_sq_dev), ldw.mlp_norm.elem_count));
                if (self.cfg.isMoe()) {
                    try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_router), self.ptr(self.grad_norm_sq_dev), ldw.w_router.elem_count));
                }
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_gu), self.ptr(self.grad_norm_sq_dev), ldw.w_gu.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_down), self.ptr(self.grad_norm_sq_dev), ldw.w_down.elem_count));
            }

            // PYTORCH-DEFYING FUSED LAYER-WISE IN-PLACE OPTIMIZER UPDATE (while W & dW are hot in L2!)
            if (run_optimizer and self.opts.fused_bwd_opt and step_s.last_bwd_visit) {
                try self.applyLayerOpt(li, null);
            }
        }

        // Embedding backward
        try hal.check(hal.osai_embed_bwd(self.ctx, self.ptr(self.input_ids), self.ptr(self.s_dh_a), self.ptr(self.dw_emb), bt_i, d_i));

        if (!run_optimizer) {
            if (self.opts.fused_bwd_opt) {
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_emb), self.ptr(self.grad_norm_sq_dev), self.dw_emb.elem_count));
                self.grad_norm_valid = true;
            }
            return;
        }

        if (self.opts.fused_bwd_opt) {
            self.grad_norm_valid = false;
            try self.applyOpt(self.w_emb, self.dw_emb, self.m_emb, self.v_emb, null, 9000);
        } else {
            // Optional Multi-GPU Data-Parallel gradient AllReduce in ONE bucketed call over contiguous grads_region!
            if (self.opts.dist_ctx) |dctx| {
                if (dist_hal.osai_dist_world_size(dctx) > 1) {
                    try hal.check(dist_hal.osai_dist_allreduce_bucketed_bf16(
                        dctx,
                        @ptrFromInt(self.slab_base + self.grads_region_offset),
                        self.grads_region_bytes / 2,
                        16 * 1024 * 1024,
                        1,
                        hal.osai_cuda_get_stream(self.ctx),
                    ));
                }
            }
            // Standard global device-side L2 grad-norm clipping (ZERO host sync inside CUDA Graph!)
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_emb), self.ptr(self.grad_norm_sq_dev), self.dw_emb.elem_count));
            for (self.layers_dw) |ldw| {
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.attn_norm), self.ptr(self.grad_norm_sq_dev), ldw.attn_norm.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wqkv), self.ptr(self.grad_norm_sq_dev), ldw.wqkv.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wo), self.ptr(self.grad_norm_sq_dev), ldw.wo.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.mlp_norm), self.ptr(self.grad_norm_sq_dev), ldw.mlp_norm.elem_count));
                if (self.cfg.isMoe()) {
                    try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_router), self.ptr(self.grad_norm_sq_dev), ldw.w_router.elem_count));
                }
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_gu), self.ptr(self.grad_norm_sq_dev), ldw.w_gu.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_down), self.ptr(self.grad_norm_sq_dev), ldw.w_down.elem_count));
            }
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_final_norm), self.ptr(self.grad_norm_sq_dev), self.dw_final_norm.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_head), self.ptr(self.grad_norm_sq_dev), self.dw_head.elem_count));
            self.grad_norm_valid = true;
            try hal.check(hal.osai_compute_clip_scale(self.ctx, self.ptr(self.grad_norm_sq_dev), self.ptr(self.clip_scale_dev), self.opts.grad_clip));

            const c_dev = self.ptr(self.clip_scale_dev);
            try self.applyOpt(self.w_emb, self.dw_emb, self.m_emb, self.v_emb, c_dev, 9000);
            for (0..self.cfg.n_layers) |li| {
                try self.applyLayerOpt(li, c_dev);
            }
            try self.applyOpt(self.w_final_norm, self.dw_final_norm, self.m_final_norm, self.v_final_norm, c_dev, 9002);
            try self.applyOpt(self.w_head, self.dw_head, self.m_head, self.v_head, c_dev, 9001);
        }
    }

    /// Aggregate per-slot MoE expert counts per physical layer, AllReduce (f32 sum) across all
    /// DP ranks, and update `moe_expert_bias[li]` once per physical layer so replicas stay exact.
    pub fn updateMoeExpertBiasesDist(self: *ZellerTrainer) !void {
        if (!self.cfg.isMoe() or self.world_size <= 1) return;
        const dctx = self.opts.dist_ctx orelse return error.MissingDistContext;
        const l = self.cfg.n_layers;
        const e = self.cfg.n_experts;
        const le = try std.math.mul(usize, l, e);
        const bt = try std.math.mul(usize, self.opts.batch, self.opts.seq);
        const stream = hal.osai_cuda_get_stream(self.ctx);

        try hal.check(hal.osai_cuda_sync(self.ctx));

        const sum_f32 = try self.allocator.alloc(f32, le);
        defer self.allocator.free(sum_f32);
        @memset(sum_f32, 0.0);
        const sum_i32 = try self.allocator.alloc(i32, le);
        defer self.allocator.free(sum_i32);
        const tmp_i32 = try self.allocator.alloc(i32, e);
        defer self.allocator.free(tmp_i32);
        const visits = try self.allocator.alloc(usize, l);
        defer self.allocator.free(visits);
        @memset(visits, 0);

        for (self.schedule, 0..) |step_s, si| {
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, tmp_i32.ptr, self.ptr(self.slots[si].expert_counts), e * @sizeOf(i32)));
            try hal.check(hal.osai_cuda_sync(self.ctx));
            const base = step_s.phys_layer * e;
            for (0..e) |ei| {
                sum_f32[base + ei] += @floatFromInt(tmp_i32[ei]);
            }
            visits[step_s.phys_layer] += 1;
        }

        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.moe_counts_f32_dev), sum_f32.ptr, le * @sizeOf(f32)));
        try hal.check(dist_hal.osai_dist_allreduce_f32(
            dctx,
            @ptrCast(@alignCast(self.ptr(self.moe_counts_f32_dev))),
            le,
            0,
            stream,
        ));
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, sum_f32.ptr, self.ptr(self.moe_counts_f32_dev), le * @sizeOf(f32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));

        for (0..le) |idx| {
            sum_i32[idx] = @intFromFloat(@round(sum_f32[idx]));
        }
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.moe_counts_i32_dev), sum_i32.ptr, le * @sizeOf(i32)));

        const e_i: c_int = @intCast(e);
        const k_i: c_int = @intCast(self.cfg.top_k);
        for (0..l) |li| {
            if (visits[li] == 0) continue;
            const bt_global = try std.math.mul(usize, try std.math.mul(usize, bt, self.world_size), visits[li]);
            const bt_global_i = std.math.cast(c_int, bt_global) orelse return error.ExtentOverflow;
            const cnt_ptr: *anyopaque = @ptrFromInt(self.slab_base + self.moe_counts_i32_dev.offset + li * e * @sizeOf(i32));
            try hal.check(hal.osai_moe_update_expert_bias(stream, self.ptr(self.moe_expert_bias[li]), cnt_ptr, bt_global_i, e_i, k_i, 1e-3, 2.0));
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    pub fn captureGraph(self: *ZellerTrainer) !void {
        _ = try self.captureGraphEx(false);
    }

    /// Capture the full-step CUDA Graph. When `preserve_state` is true (or optimizer is AdamW),
    /// graph capture performs zero net optimizer updates and leaves weights, optimizer state,
    /// step counter, MoE expert biases, and already-bootstrapped FP8 scales unchanged.
    /// Returns `true` iff capture executed a live optimizer step (fresh NorMuon with `!preserve_state`).
    pub fn captureGraphEx(self: *ZellerTrainer, preserve_state: bool) !bool {
        const need_opt_warmup = (self.opts.optimizer == .normuon);
        const save_fp8 = (self.fp8_states.bytes > 0 and self.fp8_bootstrapped);
        const save_model_opt = (need_opt_warmup and preserve_state);

        var fp8_snap: ?[]u8 = null;
        defer if (fp8_snap) |s| self.allocator.free(s);
        var w_snap: ?[]u8 = null;
        defer if (w_snap) |s| self.allocator.free(s);
        var opt_snap: ?[]u8 = null;
        defer if (opt_snap) |s| self.allocator.free(s);
        var bias_snap: ?[]u8 = null;
        defer if (bias_snap) |s| self.allocator.free(s);
        var step_snap: u32 = 0;

        if (save_fp8 or save_model_opt) {
            try hal.check(hal.osai_cuda_sync(self.ctx));
        }
        if (save_fp8) {
            const buf = try self.allocator.alloc(u8, self.fp8_states.bytes);
            fp8_snap = buf;
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, buf.ptr, self.ptr(self.fp8_states), buf.len));
        }
        if (save_model_opt) {
            const wb = try self.allocator.alloc(u8, self.weights_region_bytes);
            w_snap = wb;
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, wb.ptr, @ptrFromInt(self.slab_base + self.weights_region_offset), wb.len));
            const ob = try self.allocator.alloc(u8, self.opt_region_bytes);
            opt_snap = ob;
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ob.ptr, @ptrFromInt(self.slab_base + self.opt_region_offset), ob.len));
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &step_snap, self.ptr(self.step_counter_dev), @sizeOf(u32)));
            if (self.moe_expert_bias.len > 0) {
                const row_b = self.cfg.n_experts * @sizeOf(f32);
                const bb = try self.allocator.alloc(u8, self.moe_expert_bias.len * row_b);
                bias_snap = bb;
                for (self.moe_expert_bias, 0..) |bsl, li| {
                    try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, bb.ptr + li * row_b, self.ptr(bsl), row_b));
                }
            }
        }
        if (save_fp8 or save_model_opt) {
            try hal.check(hal.osai_cuda_sync(self.ctx));
        }

        // Warm up cuBLASLt heuristics (& bootstrap FP8 delayed-scaling states on fresh FP8 runs).
        hal.osai_fp8_set_skip_bootstrap(if (self.fp8_bootstrapped) 1 else 0);
        try self.recordStepOps(need_opt_warmup);
        try hal.check(hal.osai_cuda_sync(self.ctx));
        if (need_opt_warmup and !preserve_state and self.cfg.isMoe() and self.world_size > 1) {
            try self.updateMoeExpertBiasesDist();
        }

        if (fp8_snap) |buf| {
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.fp8_states), buf.ptr, buf.len));
        }
        if (w_snap) |wb| {
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, @ptrFromInt(self.slab_base + self.weights_region_offset), wb.ptr, wb.len));
        }
        if (opt_snap) |ob| {
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, @ptrFromInt(self.slab_base + self.opt_region_offset), ob.ptr, ob.len));
        }
        if (save_model_opt) {
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.step_counter_dev), &step_snap, @sizeOf(u32)));
        }
        if (bias_snap) |bb| {
            const row_b = self.cfg.n_experts * @sizeOf(f32);
            for (self.moe_expert_bias, 0..) |bsl, li| {
                try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(bsl), bb.ptr + li * row_b, row_b));
            }
        }
        if (save_fp8 or save_model_opt) {
            try hal.check(hal.osai_cuda_sync(self.ctx));
        }

        // All OsaiFp8State structs are now bootstrapped -> skip no-op bootstrap launches inside Graph!
        if (self.opts.precision == .fp8) {
            hal.osai_fp8_set_skip_bootstrap(1);
            self.fp8_bootstrapped = true;
        }
        try hal.check(hal.osai_cuda_graph_begin(self.ctx));
        try self.recordStepOps(true);
        try hal.check(hal.osai_cuda_graph_end(self.ctx));
        self.graph_captured = true;
        return need_opt_warmup and !preserve_state;
    }

    pub fn runStep(self: *ZellerTrainer) !void {
        if (self.opts.use_cuda_graph and self.graph_captured) {
            try hal.check(hal.osai_cuda_graph_launch(self.ctx));
        } else if (self.opts.use_cuda_graph and self.cooldown_rearm_graph) {
            // First step after precision cooldown switch: warm BF16 cuBLASLt heuristics eagerly once,
            // then capture on the following step with zero phantom weight updates.
            try self.recordStepOps(true);
            try hal.check(hal.osai_cuda_sync(self.ctx));
            self.cooldown_rearm_graph = false;
            try hal.check(hal.osai_cuda_graph_begin(self.ctx));
            try self.recordStepOps(true);
            try hal.check(hal.osai_cuda_graph_end(self.ctx));
            self.graph_captured = true;
        } else {
            try self.recordStepOps(true);
        }
        if (self.cfg.isMoe() and self.world_size > 1) {
            try self.updateMoeExpertBiasesDist();
        }
    }

    pub fn readStepReport(self: *ZellerTrainer) !StepReport {
        try hal.check(hal.osai_bf16_l2_checksum(self.ctx, self.ptr(self.layers_w[0].wqkv), self.layers_w[0].wqkv.elem_count, self.ptr(self.checksum_dev)));
        var loss_val: f32 = 0.0;
        var gn_sq: f32 = 0.0;
        var w_cs: f32 = 0.0;
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &loss_val, self.ptr(self.loss_dev), @sizeOf(f32)));
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &gn_sq, self.ptr(self.grad_norm_sq_dev), @sizeOf(f32)));
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &w_cs, self.ptr(self.checksum_dev), @sizeOf(f32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));
        return .{
            .loss = loss_val,
            .grad_norm = @sqrt(@max(gn_sq, 0.0)),
            .w_checksum_sq = w_cs,
        };
    }

    pub fn readGradNormOnly(self: *ZellerTrainer) !f32 {
        if (self.opts.fused_bwd_opt) {
            if (!self.grad_norm_valid) return error.GradNormUnavailableWithFusedOpt;
            var gn_sq: f32 = 0.0;
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &gn_sq, self.ptr(self.grad_norm_sq_dev), @sizeOf(f32)));
            try hal.check(hal.osai_cuda_sync(self.ctx));
            return @sqrt(@max(gn_sq, 0.0));
        }
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.grad_norm_sq_dev), self.grad_norm_sq_dev.bytes));
        try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_emb), self.ptr(self.grad_norm_sq_dev), self.dw_emb.elem_count));
        for (self.layers_dw) |ldw| {
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.attn_norm), self.ptr(self.grad_norm_sq_dev), ldw.attn_norm.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wqkv), self.ptr(self.grad_norm_sq_dev), ldw.wqkv.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wo), self.ptr(self.grad_norm_sq_dev), ldw.wo.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.mlp_norm), self.ptr(self.grad_norm_sq_dev), ldw.mlp_norm.elem_count));
            if (self.cfg.isMoe()) {
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_router), self.ptr(self.grad_norm_sq_dev), ldw.w_router.elem_count));
            }
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_gu), self.ptr(self.grad_norm_sq_dev), ldw.w_gu.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_down), self.ptr(self.grad_norm_sq_dev), ldw.w_down.elem_count));
        }
        try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_final_norm), self.ptr(self.grad_norm_sq_dev), self.dw_final_norm.elem_count));
        try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_head), self.ptr(self.grad_norm_sq_dev), self.dw_head.elem_count));
        var gn_sq: f32 = 0.0;
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &gn_sq, self.ptr(self.grad_norm_sq_dev), @sizeOf(f32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));
        return @sqrt(@max(gn_sq, 0.0));
    }
};
