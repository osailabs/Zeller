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
const st = @import("../core/safetensors.zig");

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
    w_gu: SlabSlice, // [2*FF, D]
    w_down: SlabSlice, // [D, FF]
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
    gu: SlabSlice, // [BT, 2*FF]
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

pub const TrainOptions = struct {
    batch: usize = 8,
    seq: usize = 1024,
    precision: Precision = .bf16,
    fp4_rht: bool = false,
    fp4_sr: bool = false,
    fp4_sr_all: bool = false,
    fp4_2d_weights: bool = false,
    fp4_emulate: bool = false,
    optimizer: OptimizerKind = .adamw,
    use_wmma_attn: bool = true,
    use_cuda_graph: bool = true,
    fused_bwd_opt: bool = false,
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
    s_muon_x: SlabSlice,
    s_muon_a: SlabSlice,
    s_muon_b: SlabSlice,

    graph_captured: bool = false,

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

    fn reserveLayerWeights(p: *SlabPlanner, cfg: ModelConfig) LayerWeights {
        const d = cfg.d_model;
        const qd = cfg.qDim();
        const qkv_dim = qd + 2 * cfg.kvDim();
        const ff = cfg.d_ff;
        return .{
            .attn_norm = p.reserveElems(u16, d),
            .wqkv = p.reserveElems(u16, qkv_dim * d),
            .wo = p.reserveElems(u16, d * qd),
            .mlp_norm = p.reserveElems(u16, d),
            .w_gu = p.reserveElems(u16, (2 * ff) * d),
            .w_down = p.reserveElems(u16, d * ff),
        };
    }

    pub fn init(allocator: std.mem.Allocator, cfg: ModelConfig, opts: TrainOptions) !ZellerTrainer {
        const schedule = try buildSchedule(allocator, cfg);
        errdefer allocator.free(schedule);

        const b = opts.batch;
        const t = opts.seq;
        const bt = b * t;
        const d = cfg.d_model;
        const v = cfg.vocab_size;
        const h = cfg.n_heads;
        const hkv = cfg.n_kv_heads;
        const dh = cfg.head_dim;
        const qd = cfg.qDim();
        const kvd = cfg.kvDim();
        const qkv_dim = qd + 2 * kvd;
        const ff = cfg.d_ff;

        var p = SlabPlanner{};

        // 1. Weights
        const w_start = p.totalBytes();
        const w_emb = p.reserveElems(u16, v * d);
        const layers_w = try allocator.alloc(LayerWeights, cfg.n_layers);
        errdefer allocator.free(layers_w);
        for (0..cfg.n_layers) |li| {
            layers_w[li] = reserveLayerWeights(&p, cfg);
        }
        const w_final_norm = p.reserveElems(u16, d);
        const w_head = p.reserveElems(u16, v * d);
        const weights_bytes = p.totalBytes() - w_start;

        // 2. Gradients (standard full-L grads OR PyTorch-defying 1-layer shared dW scratchpad!)
        const g_start = p.totalBytes();
        const dw_emb = p.reserveElems(u16, v * d);
        const layers_dw = try allocator.alloc(LayerWeights, cfg.n_layers);
        errdefer allocator.free(layers_dw);
        const shared_layer_dw = reserveLayerWeights(&p, cfg);
        for (0..cfg.n_layers) |li| {
            const is_looped_core = (cfg.n_passes > 1 and li >= cfg.core_start and li < cfg.core_end);
            if (opts.fused_bwd_opt and !is_looped_core) {
                // Non-looped layers share ONE single-layer dW slab -> Lx gradient VRAM reduction!
                layers_dw[li] = shared_layer_dw;
            } else {
                layers_dw[li] = reserveLayerWeights(&p, cfg);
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
            layers_m[li] = reserveLayerWeights(&p, cfg);
            if (opts.optimizer == .normuon) {
                // PolarExpress NorMuon needs ONLY 1 momentum buffer (m) for 2D matrices — ZERO v state!
                layers_v[li] = .{
                    .attn_norm = p.reserveElems(u16, d),
                    .wqkv = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
                    .wo = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
                    .mlp_norm = p.reserveElems(u16, d),
                    .w_gu = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
                    .w_down = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
                };
            } else {
                layers_v[li] = reserveLayerWeights(&p, cfg);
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
                .gu = p.reserveElems(u16, bt * 2 * ff),
            };
        }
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
        // 4 dense linears (wqkv, wo, w_gu, w_down) x 6 operand roles (fwd/dx/dw x A/B) x 4 f32 (16 B) per slot
        const fp8_states = if (opts.precision == .fp8)
            p.reserveElems(f32, schedule.len * 4 * 6 * 4)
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
        const s_d_gu = sp.allocElems(u16, bt * 2 * ff);
        // 3-GEMM FP8 quantization scratch:
        //   s_fp8_a: X [M,K], dY [M,N], dY^T [N,M] -> bt * max(d, qkv_dim, 2*ff)
        //   s_fp8_b: W [N,K], W^T [K,N], X^T [K,M] -> max(qkv_dim*d, 2*ff*d, bt * max(d, qd, ff))
        const max_a_fp8 = bt * @max(@max(d, qkv_dim), 2 * ff);
        const max_b_fp8 = @max(@max(qkv_dim * d, (2 * ff) * d), bt * @max(@max(d, qd), ff));
        const s_fp8_a = if (opts.precision == .fp8) sp.allocElems(u8, max_a_fp8) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const s_fp8_b = if (opts.precision == .fp8) sp.allocElems(u8, max_b_fp8) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const s_fp8_c = if (opts.precision == .fp8) sp.allocElems(u8, max_a_fp8) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        // FP4 single scratch slab (BlockFP4 / MXFP4 / NVFP4, covers both Blackwell native & Hopper emulated paths; aliases under s_logits!)
        const fp4_bytes: usize = if (opts.precision.isFp4())
            hal.osai_fp4_scratch_bytes(
                @intCast(bt),
                @intCast(@max(qkv_dim, 2 * ff)),
                @intCast(@max(@max(d, qd), ff)),
                fp4FormatOf(opts.precision),
            )
        else
            0;
        const s_fp4_scratch = if (fp4_bytes > 0) sp.allocElems(u8, fp4_bytes) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        sp.endScope(mark_a);

        // Scope B: Head Logits [BT, V] — ALIASES directly over Scope A! Zero extra VRAM if <= Scope A!
        const mark_b = sp.beginScope();
        const s_logits = sp.allocElems(u16, bt * v);
        sp.endScope(mark_b);

        // Scope C: PolarExpress NorMuon Newton-Schulz scratch — ALIASES directly over Scope A & B!
        // Sized to largest 2D matrix across (wqkv, wo, w_gu, w_down): max(rows*cols) and max(min(rows,cols)^2).
        const mark_c = sp.beginScope();
        const max_2d_elems = @max(@max(qkv_dim * d, d * qd), @max((2 * ff) * d, d * ff));
        const max_s = @max(@max(@min(qkv_dim, d), @min(d, qd)), @max(@min(2 * ff, d), @min(d, ff)));
        const s_muon_x = if (opts.optimizer == .normuon) sp.allocElems(u16, max_2d_elems) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const s_muon_a = if (opts.optimizer == .normuon) sp.allocElems(u16, max_s * max_s) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const s_muon_b = if (opts.optimizer == .normuon) sp.allocElems(u16, max_s * max_s) else SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        sp.endScope(mark_c);

        const total_slab_bytes = p.totalBytes() + sp.high_water;
        const slab_raw = hal.osai_cuda_malloc(total_slab_bytes) orelse return error.CudaOutOfMemory;
        errdefer hal.osai_cuda_free(slab_raw);
        const slab_base = @intFromPtr(slab_raw);

        const ctx = hal.osai_cuda_init(0, lt_workspace.ptrAt(slab_base), lt_workspace.bytes) orelse return error.CudaInitFailed;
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
            .s_muon_x = s_muon_x,
            .s_muon_a = s_muon_a,
            .s_muon_b = s_muon_b,
        };

        try self.initRandomWeights();
        return self;
    }

    pub fn deinit(self: *ZellerTrainer) void {
        hal.osai_cuda_destroy(self.ctx);
        hal.osai_cuda_free(self.slab_raw);
        self.allocator.free(self.slots);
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

    fn uploadNamed(self: *ZellerTrainer, view: st.SafetensorsView, name: []const u8, dst: SlabSlice) !void {
        const raw = view.getBytes(name) orelse return error.MissingSafetensorsKey;
        if (raw.len != dst.bytes) return error.TensorByteLengthMismatch;
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(dst), raw.ptr, raw.len));
    }

    /// Load exact PyTorch weights + input/target token IDs from a `.safetensors` dump for parity audit.
    pub fn loadParitySafetensors(self: *ZellerTrainer, path: []const u8) !void {
        var view = try st.SafetensorsView.openFile(self.allocator, path);
        defer view.deinit();

        try self.uploadNamed(view, "w_emb", self.w_emb);
        try self.uploadNamed(view, "w_final_norm", self.w_final_norm);
        try self.uploadNamed(view, "w_head", self.w_head);
        try self.uploadNamed(view, "input_ids", self.input_ids);
        try self.uploadNamed(view, "target_ids", self.target_ids);

        var key_buf: [128]u8 = undefined;
        for (self.layers_w, 0..) |lw, li| {
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.attn_norm", .{li}), lw.attn_norm);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.wqkv", .{li}), lw.wqkv);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.wo", .{li}), lw.wo);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp_norm", .{li}), lw.mlp_norm);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_gu", .{li}), lw.w_gu);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_down", .{li}), lw.w_down);
        }
        if (self.fp8_states.bytes > 0) {
            hal.osai_fp8_set_skip_bootstrap(0);
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.fp8_states), self.fp8_states.bytes));
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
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

    inline fn fp8StatePtr(self: *const ZellerTrainer, slot_idx: usize, lin_idx: usize, role_idx: usize) ?*anyopaque {
        if (self.opts.precision != .fp8) return null;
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

    /// Fused backward pair: computes BOTH `dX = dY @ W` and `dW = dY^T @ X + beta * dW` while reading `dY` ONCE in FP8!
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
        if (self.opts.precision == .fp8) {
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
        try hal.check(hal.osai_normuon_step(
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

        // 1D norms always use Stochastic-BF16 Cautious AdamW
        try self.applyOpt(lw.attn_norm, ldw.attn_norm, lm.attn_norm, lv.attn_norm, clip_dev, base_salt + 1);
        try self.applyOpt(lw.mlp_norm, ldw.mlp_norm, lm.mlp_norm, lv.mlp_norm, clip_dev, base_salt + 4);

        if (self.opts.optimizer == .normuon) {
            try self.applyNorMuon2D(lw.wqkv, ldw.wqkv, lm.wqkv, qkv_dim, d, clip_dev, base_salt + 2);
            try self.applyNorMuon2D(lw.wo, ldw.wo, lm.wo, d, qd, clip_dev, base_salt + 3);
            try self.applyNorMuon2D(lw.w_gu, ldw.w_gu, lm.w_gu, 2 * ff, d, clip_dev, base_salt + 5);
            try self.applyNorMuon2D(lw.w_down, ldw.w_down, lm.w_down, d, ff, clip_dev, base_salt + 6);
        } else {
            try self.applyOpt(lw.wqkv, ldw.wqkv, lm.wqkv, lv.wqkv, clip_dev, base_salt + 2);
            try self.applyOpt(lw.wo, ldw.wo, lm.wo, lv.wo, clip_dev, base_salt + 3);
            try self.applyOpt(lw.w_gu, ldw.w_gu, lm.w_gu, lv.w_gu, clip_dev, base_salt + 5);
            try self.applyOpt(lw.w_down, ldw.w_down, lm.w_down, lv.w_down, clip_dev, base_salt + 6);
        }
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
        if (run_optimizer) {
            try hal.check(hal.osai_inc_u32_dev(self.ctx, self.ptr(self.step_counter_dev)));
        }

        // Zero embedding grad (and norm/head grads handled by beta=0 or memset)
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.dw_emb), self.dw_emb.bytes));
        if (!self.opts.fused_bwd_opt) {
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.grad_norm_sq_dev), self.grad_norm_sq_dev.bytes));
        }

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

            // MLP sub-block (s_xnorm already holds rmsnorm(sl.h_mid, lw.mlp_norm)!)
            try self.linearFwd(si, 2, bt, 2 * ff, d, self.s_xnorm, lw.w_gu, sl.gu);
            try hal.check(hal.osai_swiglu_fwd_fast(stream, self.ptr(sl.gu), self.ptr(self.s_ffn_act), bt_i, @intCast(ff), soft_swiglu));
            try self.linearFwd(si, 3, bt, d, ff, self.s_ffn_act, lw.w_down, self.s_oproj);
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

        // LM Head (BF16 for exact 32K-65K vocab precision) -> Persistent L2-hot Fused CE + Softcap + In-Place dLogits!
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, @intCast(v), d_i, 1.0, self.ptr(self.s_h_cur), self.ptr(self.w_head), 0.0, self.ptr(self.s_logits)));
        try hal.check(hal.osai_fused_ce_fwd_bwd_fast(stream, self.ptr(self.s_logits), self.ptr(self.target_ids), self.ptr(self.loss_dev), bt_i, @intCast(v), cfg.logit_softcap));

        // === BACKWARD PASS ===
        // LM Head backward: compute dW_head FIRST while s_h_cur holds h_norm, then overwrite s_h_cur with d_h_norm!
        try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, @intCast(v), d_i, bt_i, 1.0, self.ptr(self.s_logits), self.ptr(self.s_h_cur), 0.0, self.ptr(self.dw_head)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, d_i, @intCast(v), 1.0, self.ptr(self.s_logits), self.ptr(self.w_head), 0.0, self.ptr(self.s_h_cur)));

        // Final RMSNorm backward (persistent low-contention grid -> writes initial dH into s_dh_a)
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_dw_norm_f32), self.s_dw_norm_f32.bytes));
        try hal.check(hal.osai_rmsnorm_bwd_fast(stream, self.ptr(self.h_final_in), self.ptr(self.w_final_norm), self.ptr(self.final_rstd), self.ptr(self.s_h_cur), self.ptr(self.s_dh_a), self.ptr(self.s_dw_norm_f32), bt_i, d_i));
        try hal.check(hal.osai_f32_to_bf16_copy(self.ctx, self.ptr(self.s_dw_norm_f32), self.ptr(self.dw_final_norm), d));

        if (run_optimizer and self.opts.fused_bwd_opt) {
            try self.applyOpt(self.w_head, self.dw_head, self.m_head, self.v_head, null, 9001);
            try self.applyOpt(self.w_final_norm, self.dw_final_norm, self.m_final_norm, self.v_final_norm, null, 9002);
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

            // --- MLP Backward ---
            // Recompute lightweight SwiGLU activation & mlp_norm output (zero extra saved HBM!)
            try hal.check(hal.osai_swiglu_fwd_fast(stream, self.ptr(sl.gu), self.ptr(self.s_ffn_act), bt_i, @intCast(ff), soft_swiglu));
            try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sl.h_mid), self.ptr(lw.mlp_norm), self.ptr(self.s_xnorm), self.ptr(sl.mlp_rstd), bt_i, d_i, cfg.rms_eps));

            // d_ffn = dH @ W_down; dW_down += dH^T @ ffn_act (single-read fused dY in FP8!)
            try self.linearBwdPair(rev_i, 3, bt, d, ff, self.s_dh_a, lw.w_down, self.s_ffn_act, dw_beta, self.s_d_ffn, ldw.w_down);

            // SwiGLU backward: d_gu
            try hal.check(hal.osai_swiglu_bwd_fast(stream, self.ptr(sl.gu), self.ptr(self.s_d_ffn), self.ptr(self.s_d_gu), bt_i, @intCast(ff), soft_swiglu));

            // d_xnorm = d_gu @ W_gu; dW_gu += d_gu^T @ xnorm (single-read fused dY in FP8!)
            try self.linearBwdPair(rev_i, 2, bt, 2 * ff, d, self.s_d_gu, lw.w_gu, self.s_xnorm, dw_beta, self.s_d_xnorm, ldw.w_gu);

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

            // PYTORCH-DEFYING FUSED LAYER-WISE IN-PLACE OPTIMIZER UPDATE (while W & dW are hot in L2!)
            if (run_optimizer and self.opts.fused_bwd_opt and step_s.last_bwd_visit) {
                try self.applyLayerOpt(li, null);
            }
        }

        // Embedding backward
        try hal.check(hal.osai_embed_bwd(self.ctx, self.ptr(self.input_ids), self.ptr(self.s_dh_a), self.ptr(self.dw_emb), bt_i, d_i));

        if (!run_optimizer) return;

        if (self.opts.fused_bwd_opt) {
            try self.applyOpt(self.w_emb, self.dw_emb, self.m_emb, self.v_emb, null, 9000);
        } else {
            // Standard global device-side L2 grad-norm clipping (ZERO host sync inside CUDA Graph!)
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_emb), self.ptr(self.grad_norm_sq_dev), self.dw_emb.elem_count));
            for (self.layers_dw) |ldw| {
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.attn_norm), self.ptr(self.grad_norm_sq_dev), ldw.attn_norm.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wqkv), self.ptr(self.grad_norm_sq_dev), ldw.wqkv.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wo), self.ptr(self.grad_norm_sq_dev), ldw.wo.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.mlp_norm), self.ptr(self.grad_norm_sq_dev), ldw.mlp_norm.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_gu), self.ptr(self.grad_norm_sq_dev), ldw.w_gu.elem_count));
                try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.w_down), self.ptr(self.grad_norm_sq_dev), ldw.w_down.elem_count));
            }
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_final_norm), self.ptr(self.grad_norm_sq_dev), self.dw_final_norm.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_head), self.ptr(self.grad_norm_sq_dev), self.dw_head.elem_count));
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

    pub fn captureGraph(self: *ZellerTrainer) !void {
        // Warm up cuBLASLt heuristics & FP8 delayed-scaling states once eagerly before graph capture
        hal.osai_fp8_set_skip_bootstrap(0);
        try self.recordStepOps(true);
        try hal.check(hal.osai_cuda_sync(self.ctx));

        // All OsaiFp8State structs are now bootstrapped -> skip 576 no-op bootstrap launches inside Graph!
        if (self.opts.precision == .fp8) {
            hal.osai_fp8_set_skip_bootstrap(1);
        }
        try hal.check(hal.osai_cuda_graph_begin(self.ctx));
        try self.recordStepOps(true);
        try hal.check(hal.osai_cuda_graph_end(self.ctx));
        self.graph_captured = true;
    }

    pub fn runStep(self: *ZellerTrainer) !void {
        if (self.opts.use_cuda_graph and self.graph_captured) {
            try hal.check(hal.osai_cuda_graph_launch(self.ctx));
        } else {
            try self.recordStepOps(true);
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
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.grad_norm_sq_dev), self.grad_norm_sq_dev.bytes));
        try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(self.dw_emb), self.ptr(self.grad_norm_sq_dev), self.dw_emb.elem_count));
        for (self.layers_dw) |ldw| {
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.attn_norm), self.ptr(self.grad_norm_sq_dev), ldw.attn_norm.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wqkv), self.ptr(self.grad_norm_sq_dev), ldw.wqkv.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.wo), self.ptr(self.grad_norm_sq_dev), ldw.wo.elem_count));
            try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(ldw.mlp_norm), self.ptr(self.grad_norm_sq_dev), ldw.mlp_norm.elem_count));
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
