//! Zeller Static-Slab Zero-Python Inference Engine (`ZellerInferEngine`).
//!
//! Features:
//! 1. Single contiguous 256-byte TMA-aligned `cudaMalloc` slab via `SlabPlanner` + `ScratchPlanner`.
//! 2. Exact forward parity with `src/model/transformer.zig` for Dense, Looped (`L_eff`), and
//!    Sparse Top-K MoE `ModelConfig`s (RMSNorm, half-split RoPE, SoftSwiGLU, logit softcap 30.0).
//! 3. Per-effective-layer contiguous KV caches `[L_eff][B, Hkv, max_seq, Dh]` BF16.
//! 4. Prefill via `osai_kv_cache_append_rope` + `osai_flash_attn_wmma_fwd`.
//! 5. Autoregressive Decode via `osai_kv_cache_append_rope` + Split-K `osai_flash_decode_gqa` +
//!    fused `osai_sample_top_p_k` + `osai_infer_advance_pos`, with optional CUDA Graph capture.
//! 6. Zero-copy `mmap` `.safetensors` checkpoint loader AND deterministic random init.

const std = @import("std");
const arena = @import("../core/arena.zig");
const cfg_mod = @import("../core/config.zig");
const st = @import("../core/safetensors.zig");
const hal = @import("../hal/cuda.zig");
const infer_hal = @import("../hal/infer.zig");
const infer_fast = @import("../hal/infer_fast.zig");

extern fn osai_kv_cache_gather_bf16(
    stream: ?*anyopaque,
    K_cache_bf16: *const anyopaque,
    V_cache_bf16: *const anyopaque,
    K_out_bf16: *anyopaque,
    V_out_bf16: *anyopaque,
    B: c_int,
    Hkv: c_int,
    T: c_int,
    max_seq: c_int,
    Dh: c_int,
) callconv(.C) c_int;

extern fn osai_kv_cache_dequant_fp8_to_bf16(
    stream: ?*anyopaque,
    K_cache_fp8: *const anyopaque,
    K_scales_f32: *const f32,
    V_cache_fp8: *const anyopaque,
    V_scales_f32: *const f32,
    K_out_bf16: *anyopaque,
    V_out_bf16: *anyopaque,
    B: c_int,
    Hkv: c_int,
    T: c_int,
    max_seq: c_int,
    Dh: c_int,
) callconv(.C) c_int;

extern fn osai_flash_attn_gqa_fp8_fwd(
    stream: ?*anyopaque,
    Q_bf16: *const anyopaque,
    K_cache_fp8: *const anyopaque,
    K_scales_f32: *const f32,
    V_cache_fp8: *const anyopaque,
    V_scales_f32: *const f32,
    O_bthd_bf16: *anyopaque,
    lse_out: ?*f32,
    B: c_int,
    T: c_int,
    max_seq: c_int,
    H: c_int,
    Hkv: c_int,
    Dh: c_int,
    window_size: c_int,
) callconv(.C) c_int;

/// Above this prompt length, WMMA Tensor Core prefill pulls clearly ahead of FP32 scalar FlashAttn.
/// At or below this length, FP32-softmax causal prefill matches FlashDecoding FP32 accumulation
/// at equal or lower latency (avoiding BF16 P-rounding drift and MoE near-tie router flips).
const WMMA_PREFILL_MIN_SEQ: usize = 193;

const SlabSlice = arena.SlabSlice;
const SlabPlanner = arena.SlabPlanner;
const ScratchPlanner = arena.ScratchPlanner;
const ModelConfig = cfg_mod.ModelConfig;

pub const InferLayerWeights = struct {
    attn_norm: SlabSlice, // [D]
    wqkv: SlabSlice, // [qDim + 2*kvDim, D]
    wo: SlabSlice, // [D, qDim]
    mlp_norm: SlabSlice, // [D]
    w_router: SlabSlice, // [E, D] when isMoe(), else empty
    w_gu: SlabSlice, // [2*FF, D] dense OR [E, 2*FF_exp, D] MoE
    w_down: SlabSlice, // [D, FF] dense OR [E, D, FF_exp] MoE
    // Optional W8A16 FP8 row-wise quantized decode weights (allocated only when opts.weight_fp8)
    wqkv_fp8: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
    wqkv_scl: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
    wo_fp8: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
    wo_scl: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
    w_gu_fp8: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
    w_gu_scl: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
    w_down_fp8: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
    w_down_scl: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 },
};

pub const KvCacheSlot = struct {
    k_cache: SlabSlice, // [B, Hkv, max_seq, Dh] BF16 or FP8 u8
    v_cache: SlabSlice, // [B, Hkv, max_seq, Dh] BF16 or FP8 u8
    k_scales: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 }, // [B, Hkv, max_seq] F32 when kv_fp8
    v_scales: SlabSlice = .{ .offset = 0, .bytes = 0, .elem_count = 0 }, // [B, Hkv, max_seq] F32 when kv_fp8
};

pub const InferScheduleStep = struct {
    phys_layer: usize,
    pass_idx: usize,
    slot_idx: usize,
};

pub const InferOptions = struct {
    batch: usize = 1,
    max_seq: usize = 2048,
    num_splits: usize = 0, // 0 => auto heuristic targeting 48-132 SMs
    window_size: i32 = 0, // <= 0 => full causal attention
    use_cuda_graph: bool = false,
    kv_fp8: bool = false, // 50% smaller FP8 E4M3FN KV cache + FlashDecoding FP8
    weight_fp8: bool = false, // W8A16 FP8 row-wise bandwidth-saturating decode GEMV (B <= 16)
    temperature: f32 = 0.0, // <= 0 => greedy argmax
    top_k: i32 = 64,
    top_p: f32 = 1.0,
    rng_seed: u64 = 42,
    stop_token_ids: []const u32 = &.{},
    init_seed: u64 = 42,
    device_id: c_int = 0,
    use_wmma_attn: bool = true,
};

pub const InferMemoryStats = struct {
    total_slab_bytes: usize,
    weights_bytes: usize,
    kv_cache_bytes: usize,
    state_bytes: usize,
    scratch_high_water_bytes: usize,
    scratch_naive_bytes: usize,
    scratch_savings_pct: f64,
};

pub const GenerateReport = struct {
    /// Row-major [max_new_tokens][batch] generated token IDs (owned by caller if using returned slices).
    tokens: []u32,
    /// Row-major [max_new_tokens][batch] exact log P(tok | logits, temp) (or unscaled if temp==0).
    logprobs: []f32,
    prompt_len: usize,
    new_tokens: usize,
    prefill_ms: f64,
    prefill_tok_per_s: f64,
    decode_ms: f64,
    decode_tok_per_s: f64,
    effective_hbm_gbs: f64,
};

pub const ZellerInferEngine = struct {
    allocator: std.mem.Allocator,
    cfg: ModelConfig,
    opts: InferOptions,
    effective_splits: usize,
    ctx: *hal.OsaiCudaCtx,
    slab_raw: *anyopaque,
    slab_base: usize,
    mem_stats: InferMemoryStats,

    schedule: []InferScheduleStep,

    // Persistent weights (exact same schema as ZellerTrainer in transformer.zig)
    w_emb: SlabSlice,
    layers_w: []InferLayerWeights,
    moe_expert_bias: []SlabSlice, // [n_layers] of [E] f32 when isMoe()
    w_final_norm: SlabSlice,
    w_head: SlabSlice,
    w_head_fp8: SlabSlice,
    w_head_scl: SlabSlice,

    // Per-effective-layer KV caches: [L_eff][B, Hkv, max_seq, Dh] BF16
    kv_caches: []KvCacheSlot,

    // Persistent device runtime state
    prompt_ids_dev: SlabSlice, // [B * max_seq] u32
    tok_dev: SlabSlice, // [B] u32 (decode input & sampled output token)
    logp_dev: SlabSlice, // [B] f32 (sampled token exact logprob)
    pos_dev: SlabSlice, // [B] i32 (next write position per sequence)
    kv_len_dev: SlabSlice, // [B] i32 (total valid KV len during decode step = pos + 1)
    last_logits_dev: SlabSlice, // [B * V] BF16 (last-token logits for parity/inspection)
    lt_workspace: SlabSlice, // 32 MiB cuBLASLt workspace

    // Liveness-aliased Scope A: Prefill scratch (BT_max = B * max_seq)
    s_pre_h0: SlabSlice,
    s_pre_h1: SlabSlice,
    s_pre_xnorm: SlabSlice,
    s_pre_rstd: SlabSlice,
    s_pre_qkv: SlabSlice,
    s_pre_q: SlabSlice,
    s_pre_k: SlabSlice,
    s_pre_v: SlabSlice,
    s_pre_attn_out: SlabSlice,
    s_pre_lse: SlabSlice,
    s_pre_oproj: SlabSlice,
    s_pre_gu: SlabSlice,
    s_pre_ffn_act: SlabSlice,
    s_pre_router_logits: SlabSlice,
    s_pre_topk_idx: SlabSlice,
    s_pre_topk_w: SlabSlice,
    s_pre_exp_counts: SlabSlice,
    s_pre_exp_offsets: SlabSlice,
    s_pre_perm_tok: SlabSlice,
    s_pre_perm_slot: SlabSlice,
    s_pre_moe_x: SlabSlice,
    s_pre_moe_gu: SlabSlice,
    s_pre_moe_h: SlabSlice,
    s_pre_moe_y: SlabSlice,

    // Liveness-aliased Scope B: Single-token Decode scratch (BT = B, S_new = 1)
    s_dec_h0: SlabSlice,
    s_dec_h1: SlabSlice,
    s_dec_xnorm: SlabSlice,
    s_dec_rstd: SlabSlice,
    s_dec_qkv: SlabSlice,
    s_dec_q: SlabSlice,
    s_dec_attn_out: SlabSlice,
    s_dec_attn_scratch: SlabSlice,
    s_dec_oproj: SlabSlice,
    s_dec_gu: SlabSlice,
    s_dec_ffn_act: SlabSlice,
    s_dec_router_logits: SlabSlice,
    s_dec_topk_idx: SlabSlice,
    s_dec_topk_w: SlabSlice,
    s_dec_exp_counts: SlabSlice,
    s_dec_exp_offsets: SlabSlice,
    s_dec_perm_tok: SlabSlice,
    s_dec_perm_slot: SlabSlice,
    s_dec_moe_x: SlabSlice,
    s_dec_moe_gu: SlabSlice,
    s_dec_moe_h: SlabSlice,
    s_dec_moe_y: SlabSlice,

    decode_graph_captured: bool = false,

    fn buildSchedule(allocator: std.mem.Allocator, cfg: ModelConfig) ![]InferScheduleStep {
        const l_eff = cfg.effectiveLayers();
        var list = try allocator.alloc(InferScheduleStep, l_eff);
        var idx: usize = 0;
        if (cfg.n_passes <= 1 or cfg.core_end <= cfg.core_start) {
            for (0..cfg.n_layers) |li| {
                list[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx };
                idx += 1;
            }
        } else {
            for (0..cfg.core_start) |li| {
                list[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx };
                idx += 1;
            }
            for (0..cfg.n_passes) |p| {
                for (cfg.core_start..cfg.core_end) |li| {
                    list[idx] = .{ .phys_layer = li, .pass_idx = p, .slot_idx = idx };
                    idx += 1;
                }
            }
            for (cfg.core_end..cfg.n_layers) |li| {
                list[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx };
                idx += 1;
            }
        }
        return list;
    }

    fn reserveLayerWeights(p: *SlabPlanner, cfg: ModelConfig, weight_fp8: bool) InferLayerWeights {
        const d = cfg.d_model;
        const qd = cfg.qDim();
        const qkv_dim = qd + 2 * cfg.kvDim();
        const empty = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const wqkv_fp8 = if (weight_fp8) p.reserveElems(u8, qkv_dim * d) else empty;
        const wqkv_scl = if (weight_fp8) p.reserveElems(f32, qkv_dim) else empty;
        const wo_fp8 = if (weight_fp8) p.reserveElems(u8, d * qd) else empty;
        const wo_scl = if (weight_fp8) p.reserveElems(f32, d) else empty;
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
                .wqkv_fp8 = wqkv_fp8,
                .wqkv_scl = wqkv_scl,
                .wo_fp8 = wo_fp8,
                .wo_scl = wo_scl,
            };
        }
        const ff = cfg.d_ff;
        return .{
            .attn_norm = p.reserveElems(u16, d),
            .wqkv = p.reserveElems(u16, qkv_dim * d),
            .wo = p.reserveElems(u16, d * qd),
            .mlp_norm = p.reserveElems(u16, d),
            .w_router = empty,
            .w_gu = p.reserveElems(u16, (2 * ff) * d),
            .w_down = p.reserveElems(u16, d * ff),
            .wqkv_fp8 = wqkv_fp8,
            .wqkv_scl = wqkv_scl,
            .wo_fp8 = wo_fp8,
            .wo_scl = wo_scl,
            .w_gu_fp8 = if (weight_fp8) p.reserveElems(u8, (2 * ff) * d) else empty,
            .w_gu_scl = if (weight_fp8) p.reserveElems(f32, 2 * ff) else empty,
            .w_down_fp8 = if (weight_fp8) p.reserveElems(u8, d * ff) else empty,
            .w_down_scl = if (weight_fp8) p.reserveElems(f32, d) else empty,
        };
    }

    pub fn init(allocator: std.mem.Allocator, cfg: ModelConfig, opts: InferOptions) !ZellerInferEngine {
        if (opts.batch == 0 or opts.max_seq == 0) return error.InvalidInferShape;
        if (cfg.head_dim != 64 and cfg.head_dim != 128) return error.UnsupportedHeadDim;
        if (cfg.n_kv_heads == 0 or (cfg.n_heads % cfg.n_kv_heads) != 0) return error.InvalidGqaConfig;

        const schedule = try buildSchedule(allocator, cfg);
        errdefer allocator.free(schedule);

        const b = opts.batch;
        const max_s = opts.max_seq;
        const bt_max = b * max_s;
        const d = cfg.d_model;
        const v = cfg.vocab_size;
        const h = cfg.n_heads;
        const hkv = cfg.n_kv_heads;
        const dh = cfg.head_dim;
        const qd = cfg.qDim();
        const kvd = cfg.kvDim();
        const qkv_dim = qd + 2 * kvd;
        const ff = cfg.d_ff;
        const empty = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
        const eff_splits = if (opts.num_splits == 0)
            infer_hal.recommendedSplits(b, hkv, max_s)
        else
            opts.num_splits;

        var p = SlabPlanner{};

        // 1. Model Weights
        const w_start = p.totalBytes();
        const w_emb = p.reserveElems(u16, v * d);
        const layers_w = try allocator.alloc(InferLayerWeights, cfg.n_layers);
        errdefer allocator.free(layers_w);
        for (0..cfg.n_layers) |li| {
            layers_w[li] = reserveLayerWeights(&p, cfg, opts.weight_fp8);
        }
        const moe_expert_bias = try allocator.alloc(SlabSlice, if (cfg.isMoe()) cfg.n_layers else 0);
        errdefer allocator.free(moe_expert_bias);
        for (0..moe_expert_bias.len) |li| {
            moe_expert_bias[li] = p.reserveElems(f32, cfg.n_experts);
        }
        const w_final_norm = p.reserveElems(u16, d);
        const w_head = p.reserveElems(u16, v * d);
        const w_head_fp8 = if (opts.weight_fp8) p.reserveElems(u8, v * d) else empty;
        const w_head_scl = if (opts.weight_fp8) p.reserveElems(f32, v) else empty;
        const weights_bytes = p.totalBytes() - w_start;

        // 2. Per-effective-layer KV caches: [L_eff][B, Hkv, max_seq, Dh] BF16 or FP8 E4M3FN (+ FP32 scales)
        const kv_start = p.totalBytes();
        const kv_caches = try allocator.alloc(KvCacheSlot, schedule.len);
        errdefer allocator.free(kv_caches);
        const kv_elems_per_layer = b * hkv * max_s * dh;
        const kv_scale_elems = b * hkv * max_s;
        for (0..schedule.len) |si| {
            if (opts.kv_fp8) {
                kv_caches[si] = .{
                    .k_cache = p.reserveElems(u8, kv_elems_per_layer),
                    .v_cache = p.reserveElems(u8, kv_elems_per_layer),
                    .k_scales = p.reserveElems(f32, kv_scale_elems),
                    .v_scales = p.reserveElems(f32, kv_scale_elems),
                };
            } else {
                kv_caches[si] = .{
                    .k_cache = p.reserveElems(u16, kv_elems_per_layer),
                    .v_cache = p.reserveElems(u16, kv_elems_per_layer),
                };
            }
        }
        const kv_cache_bytes = p.totalBytes() - kv_start;

        // 3. Persistent runtime state + last-token logits + cuBLASLt workspace
        const st_start = p.totalBytes();
        const prompt_ids_dev = p.reserveElems(u32, bt_max);
        const tok_dev = p.reserveElems(u32, b);
        const logp_dev = p.reserveElems(f32, b);
        const pos_dev = p.reserveElems(i32, b);
        const kv_len_dev = p.reserveElems(i32, b);
        const last_logits_dev = p.reserveElems(u16, b * v);
        const lt_workspace = p.reserveBytes(32 * 1024 * 1024);
        const state_bytes = p.totalBytes() - st_start;

        // 4. Liveness-aliased scratchpad planner
        var sp = ScratchPlanner{ .base_offset = p.totalBytes() };

        // Scope A: Prefill scratch (BT_max = B * max_seq)
        const mark_pre = sp.beginScope();
        const s_pre_h0 = sp.allocElems(u16, bt_max * d);
        const s_pre_h1 = sp.allocElems(u16, bt_max * d);
        const s_pre_xnorm = sp.allocElems(u16, bt_max * d);
        const s_pre_rstd = sp.allocElems(f32, bt_max);
        const s_pre_oproj = sp.allocElems(u16, bt_max * d);

        const mark_pre_attn = sp.beginScope();
        const s_pre_qkv = sp.allocElems(u16, bt_max * qkv_dim);
        const s_pre_q = sp.allocElems(u16, b * h * max_s * dh);
        const s_pre_k = sp.allocElems(u16, kv_elems_per_layer);
        const s_pre_v = sp.allocElems(u16, kv_elems_per_layer);
        const s_pre_attn_out = sp.allocElems(u16, bt_max * qd);
        const s_pre_lse = sp.allocElems(f32, b * h * max_s);
        sp.endScope(mark_pre_attn);

        const mark_pre_mlp = sp.beginScope();
        const s_pre_gu = if (cfg.isMoe()) empty else sp.allocElems(u16, bt_max * 2 * ff);
        const s_pre_ffn_act = if (cfg.isMoe()) empty else sp.allocElems(u16, bt_max * ff);
        const pre_moe_tot = if (cfg.isMoe()) bt_max * cfg.top_k else 0;
        const s_pre_router_logits = if (cfg.isMoe()) sp.allocElems(u16, bt_max * cfg.n_experts) else empty;
        const s_pre_topk_idx = if (cfg.isMoe()) sp.allocElems(i32, pre_moe_tot) else empty;
        const s_pre_topk_w = if (cfg.isMoe()) sp.allocElems(f32, pre_moe_tot) else empty;
        const s_pre_exp_counts = if (cfg.isMoe()) sp.allocElems(i32, cfg.n_experts) else empty;
        const s_pre_exp_offsets = if (cfg.isMoe()) sp.allocElems(i32, cfg.n_experts + 1) else empty;
        const s_pre_perm_tok = if (cfg.isMoe()) sp.allocElems(i32, pre_moe_tot) else empty;
        const s_pre_perm_slot = if (cfg.isMoe()) sp.allocElems(i32, pre_moe_tot) else empty;
        const s_pre_moe_x = if (cfg.isMoe()) sp.allocElems(u16, pre_moe_tot * d) else empty;
        const s_pre_moe_gu = if (cfg.isMoe()) sp.allocElems(u16, pre_moe_tot * 2 * cfg.d_ff_exp) else empty;
        const s_pre_moe_h = if (cfg.isMoe()) sp.allocElems(u16, pre_moe_tot * cfg.d_ff_exp) else empty;
        const s_pre_moe_y = if (cfg.isMoe()) sp.allocElems(u16, pre_moe_tot * d) else empty;
        sp.endScope(mark_pre_mlp);
        sp.endScope(mark_pre);

        // Scope B: Decode scratch (BT = B, S_new = 1) — aliases cleanly over Scope A!
        const mark_dec = sp.beginScope();
        const s_dec_h0 = sp.allocElems(u16, b * d);
        const s_dec_h1 = sp.allocElems(u16, b * d);
        const s_dec_xnorm = sp.allocElems(u16, b * d);
        const s_dec_rstd = sp.allocElems(f32, b);
        const s_dec_oproj = sp.allocElems(u16, b * d);

        const mark_dec_attn = sp.beginScope();
        const s_dec_qkv = sp.allocElems(u16, b * qkv_dim);
        const s_dec_q = sp.allocElems(u16, b * h * dh);
        const s_dec_attn_out = sp.allocElems(u16, b * qd);
        const dec_attn_bytes = if (opts.kv_fp8)
            infer_fast.expectedDecodeFp8ScratchBytes(b, h, dh, eff_splits)
        else
            infer_hal.expectedDecodeScratchBytes(b, h, dh, eff_splits);
        const s_dec_attn_scratch = if (dec_attn_bytes > 0) sp.allocBytes(dec_attn_bytes) else empty;
        sp.endScope(mark_dec_attn);

        const mark_dec_mlp = sp.beginScope();
        const s_dec_gu = if (cfg.isMoe()) empty else sp.allocElems(u16, b * 2 * ff);
        const s_dec_ffn_act = if (cfg.isMoe()) empty else sp.allocElems(u16, b * ff);
        const dec_moe_tot = if (cfg.isMoe()) b * cfg.top_k else 0;
        const s_dec_router_logits = if (cfg.isMoe()) sp.allocElems(u16, b * cfg.n_experts) else empty;
        const s_dec_topk_idx = if (cfg.isMoe()) sp.allocElems(i32, dec_moe_tot) else empty;
        const s_dec_topk_w = if (cfg.isMoe()) sp.allocElems(f32, dec_moe_tot) else empty;
        const s_dec_exp_counts = if (cfg.isMoe()) sp.allocElems(i32, cfg.n_experts) else empty;
        const s_dec_exp_offsets = if (cfg.isMoe()) sp.allocElems(i32, cfg.n_experts + 1) else empty;
        const s_dec_perm_tok = if (cfg.isMoe()) sp.allocElems(i32, dec_moe_tot) else empty;
        const s_dec_perm_slot = if (cfg.isMoe()) sp.allocElems(i32, dec_moe_tot) else empty;
        const s_dec_moe_x = if (cfg.isMoe()) sp.allocElems(u16, dec_moe_tot * d) else empty;
        const s_dec_moe_gu = if (cfg.isMoe()) sp.allocElems(u16, dec_moe_tot * 2 * cfg.d_ff_exp) else empty;
        const s_dec_moe_h = if (cfg.isMoe()) sp.allocElems(u16, dec_moe_tot * cfg.d_ff_exp) else empty;
        const s_dec_moe_y = if (cfg.isMoe()) sp.allocElems(u16, dec_moe_tot * d) else empty;
        sp.endScope(mark_dec_mlp);
        sp.endScope(mark_dec);

        const total_slab_bytes = p.totalBytes() + sp.high_water;
        try hal.check(hal.osai_cuda_set_device(opts.device_id));
        const slab_raw = hal.osai_cuda_malloc(total_slab_bytes) orelse return error.CudaOutOfMemory;
        errdefer hal.osai_cuda_free(slab_raw);
        const slab_base = @intFromPtr(slab_raw);

        const ctx = hal.osai_cuda_init(opts.device_id, lt_workspace.ptrAt(slab_base), lt_workspace.bytes) orelse return error.CudaInitFailed;
        errdefer hal.osai_cuda_destroy(ctx);

        try hal.check(hal.osai_cuda_memset_zero(ctx, slab_raw, total_slab_bytes));

        var self = ZellerInferEngine{
            .allocator = allocator,
            .cfg = cfg,
            .opts = opts,
            .effective_splits = eff_splits,
            .ctx = ctx,
            .slab_raw = slab_raw,
            .slab_base = slab_base,
            .mem_stats = .{
                .total_slab_bytes = total_slab_bytes,
                .weights_bytes = weights_bytes,
                .kv_cache_bytes = kv_cache_bytes,
                .state_bytes = state_bytes,
                .scratch_high_water_bytes = sp.high_water,
                .scratch_naive_bytes = sp.naive_sum,
                .scratch_savings_pct = sp.savingsPct(),
            },
            .schedule = schedule,
            .w_emb = w_emb,
            .layers_w = layers_w,
            .moe_expert_bias = moe_expert_bias,
            .w_final_norm = w_final_norm,
            .w_head = w_head,
            .w_head_fp8 = w_head_fp8,
            .w_head_scl = w_head_scl,
            .kv_caches = kv_caches,
            .prompt_ids_dev = prompt_ids_dev,
            .tok_dev = tok_dev,
            .logp_dev = logp_dev,
            .pos_dev = pos_dev,
            .kv_len_dev = kv_len_dev,
            .last_logits_dev = last_logits_dev,
            .lt_workspace = lt_workspace,
            .s_pre_h0 = s_pre_h0,
            .s_pre_h1 = s_pre_h1,
            .s_pre_xnorm = s_pre_xnorm,
            .s_pre_rstd = s_pre_rstd,
            .s_pre_qkv = s_pre_qkv,
            .s_pre_q = s_pre_q,
            .s_pre_k = s_pre_k,
            .s_pre_v = s_pre_v,
            .s_pre_attn_out = s_pre_attn_out,
            .s_pre_lse = s_pre_lse,
            .s_pre_oproj = s_pre_oproj,
            .s_pre_gu = s_pre_gu,
            .s_pre_ffn_act = s_pre_ffn_act,
            .s_pre_router_logits = s_pre_router_logits,
            .s_pre_topk_idx = s_pre_topk_idx,
            .s_pre_topk_w = s_pre_topk_w,
            .s_pre_exp_counts = s_pre_exp_counts,
            .s_pre_exp_offsets = s_pre_exp_offsets,
            .s_pre_perm_tok = s_pre_perm_tok,
            .s_pre_perm_slot = s_pre_perm_slot,
            .s_pre_moe_x = s_pre_moe_x,
            .s_pre_moe_gu = s_pre_moe_gu,
            .s_pre_moe_h = s_pre_moe_h,
            .s_pre_moe_y = s_pre_moe_y,
            .s_dec_h0 = s_dec_h0,
            .s_dec_h1 = s_dec_h1,
            .s_dec_xnorm = s_dec_xnorm,
            .s_dec_rstd = s_dec_rstd,
            .s_dec_qkv = s_dec_qkv,
            .s_dec_q = s_dec_q,
            .s_dec_attn_out = s_dec_attn_out,
            .s_dec_attn_scratch = s_dec_attn_scratch,
            .s_dec_oproj = s_dec_oproj,
            .s_dec_gu = s_dec_gu,
            .s_dec_ffn_act = s_dec_ffn_act,
            .s_dec_router_logits = s_dec_router_logits,
            .s_dec_topk_idx = s_dec_topk_idx,
            .s_dec_topk_w = s_dec_topk_w,
            .s_dec_exp_counts = s_dec_exp_counts,
            .s_dec_exp_offsets = s_dec_exp_offsets,
            .s_dec_perm_tok = s_dec_perm_tok,
            .s_dec_perm_slot = s_dec_perm_slot,
            .s_dec_moe_x = s_dec_moe_x,
            .s_dec_moe_gu = s_dec_moe_gu,
            .s_dec_moe_h = s_dec_moe_h,
            .s_dec_moe_y = s_dec_moe_y,
        };

        try self.initRandomWeights();
        return self;
    }

    pub fn deinit(self: *ZellerInferEngine) void {
        hal.osai_cuda_destroy(self.ctx);
        hal.osai_cuda_free(self.slab_raw);
        self.allocator.free(self.kv_caches);
        self.allocator.free(self.moe_expert_bias);
        self.allocator.free(self.layers_w);
        self.allocator.free(self.schedule);
    }

    inline fn ptr(self: *const ZellerInferEngine, sl: SlabSlice) *anyopaque {
        return sl.ptrAt(self.slab_base);
    }

    /// Deterministic random BF16 weight init matching `ZellerTrainer` for standalone benchmarking.
    pub fn initRandomWeights(self: *ZellerInferEngine) !void {
        const d_f: f32 = @floatFromInt(self.cfg.d_model);
        const std_w: f32 = 1.0 / @sqrt(d_f);
        const std_out: f32 = std_w / @sqrt(@as(f32, @floatFromInt(2 * self.cfg.effectiveLayers())));
        var seed = self.opts.init_seed;

        try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(self.w_emb), self.w_emb.elem_count, std_w, seed));
        seed += 1;
        for (self.layers_w, 0..) |lw, li| {
            try hal.check(hal.osai_init_bf16_const(self.ctx, self.ptr(lw.attn_norm), lw.attn_norm.elem_count, 1.0));
            try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.wqkv), lw.wqkv.elem_count, std_w, seed));
            seed += 1;
            try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.wo), lw.wo.elem_count, std_out, seed));
            seed += 1;
            try hal.check(hal.osai_init_bf16_const(self.ctx, self.ptr(lw.mlp_norm), lw.mlp_norm.elem_count, 1.0));
            if (self.cfg.isMoe()) {
                try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.w_router), lw.w_router.elem_count, std_w * 0.5, seed));
                seed += 1;
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.moe_expert_bias[li]), self.moe_expert_bias[li].bytes));
            }
            try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.w_gu), lw.w_gu.elem_count, std_w, seed));
            seed += 1;
            try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(lw.w_down), lw.w_down.elem_count, std_out, seed));
            seed += 1;
        }
        try hal.check(hal.osai_init_bf16_const(self.ctx, self.ptr(self.w_final_norm), self.w_final_norm.elem_count, 1.0));
        try hal.check(hal.osai_init_bf16_normal(self.ctx, self.ptr(self.w_head), self.w_head.elem_count, std_w, seed));
        if (self.opts.weight_fp8) {
            try self.quantizeWeightsFp8();
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    pub fn quantizeWeightsFp8(self: *ZellerInferEngine) !void {
        if (!self.opts.weight_fp8) return;
        const stream = hal.osai_cuda_get_stream(self.ctx);
        const cfg = self.cfg;
        const d_i: c_int = @intCast(cfg.d_model);
        const qd_i: c_int = @intCast(cfg.qDim());
        const qkv_dim_i: c_int = @intCast(cfg.qDim() + 2 * cfg.kvDim());
        const ff_i: c_int = @intCast(cfg.d_ff);
        const v_i: c_int = @intCast(cfg.vocab_size);
        for (self.layers_w) |lw| {
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.wqkv), self.ptr(lw.wqkv_fp8), @ptrCast(@alignCast(self.ptr(lw.wqkv_scl))), qkv_dim_i, d_i));
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.wo), self.ptr(lw.wo_fp8), @ptrCast(@alignCast(self.ptr(lw.wo_scl))), d_i, qd_i));
            if (!cfg.isMoe()) {
                try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.w_gu), self.ptr(lw.w_gu_fp8), @ptrCast(@alignCast(self.ptr(lw.w_gu_scl))), 2 * ff_i, d_i));
                try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.w_down), self.ptr(lw.w_down_fp8), @ptrCast(@alignCast(self.ptr(lw.w_down_scl))), d_i, ff_i));
            }
        }
        try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(self.w_head), self.ptr(self.w_head_fp8), @ptrCast(@alignCast(self.ptr(self.w_head_scl))), v_i, d_i));
    }

    inline fn decodeLinear(self: *const ZellerInferEngine, m_i: c_int, n_i: c_int, k_i: c_int, x_sl: SlabSlice, w_bf16: SlabSlice, w_fp8: SlabSlice, w_scl: SlabSlice, y_sl: SlabSlice) !void {
        if (self.opts.weight_fp8 and m_i <= 4 and w_fp8.bytes > 0) {
            try infer_fast.check(infer_fast.osai_gemv_w8a16_fp8(
                hal.osai_cuda_get_stream(self.ctx),
                self.ptr(x_sl),
                self.ptr(w_fp8),
                @ptrCast(@alignCast(self.ptr(w_scl))),
                self.ptr(y_sl),
                m_i,
                n_i,
                k_i,
            ));
        } else {
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, m_i, n_i, k_i, 1.0, self.ptr(x_sl), self.ptr(w_bf16), 0.0, self.ptr(y_sl)));
        }
    }

    fn uploadNamed(self: *ZellerInferEngine, view: st.SafetensorsView, name: []const u8, dst: SlabSlice) !void {
        const raw = view.getBytes(name) orelse return error.MissingSafetensorsKey;
        if (raw.len != dst.bytes) return error.TensorByteLengthMismatch;
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(dst), raw.ptr, raw.len));
    }

    /// Load model weights from a Zeller `.safetensors` checkpoint (exact same schema as `transformer.zig`).
    pub fn loadCheckpointSafetensors(self: *ZellerInferEngine, path: []const u8) !void {
        var view = try st.SafetensorsView.openFile(self.allocator, path);
        defer view.deinit();

        try self.uploadNamed(view, "w_emb", self.w_emb);
        try self.uploadNamed(view, "w_final_norm", self.w_final_norm);
        try self.uploadNamed(view, "w_head", self.w_head);

        var key_buf: [128]u8 = undefined;
        for (self.layers_w, 0..) |lw, li| {
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.attn_norm", .{li}), lw.attn_norm);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.wqkv", .{li}), lw.wqkv);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.wo", .{li}), lw.wo);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp_norm", .{li}), lw.mlp_norm);
            if (self.cfg.isMoe()) {
                try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_router", .{li}), lw.w_router);
                const bias_key = try std.fmt.bufPrint(&key_buf, "layers.{d}.expert_bias", .{li});
                if (view.getBytes(bias_key)) |raw_b| {
                    if (raw_b.len != self.moe_expert_bias[li].bytes) return error.TensorByteLengthMismatch;
                    try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.moe_expert_bias[li]), raw_b.ptr, raw_b.len));
                } else {
                    try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.moe_expert_bias[li]), self.moe_expert_bias[li].bytes));
                }
            }
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_gu", .{li}), lw.w_gu);
            try self.uploadNamed(view, try std.fmt.bufPrint(&key_buf, "layers.{d}.w_down", .{li}), lw.w_down);
        }
        if (self.opts.weight_fp8) {
            try self.quantizeWeightsFp8();
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    fn setUniformPos(self: *ZellerInferEngine, pos_val: i32, kv_len_val: i32) !void {
        const b = self.opts.batch;
        const pos_host = try self.allocator.alloc(i32, b);
        defer self.allocator.free(pos_host);
        const kv_host = try self.allocator.alloc(i32, b);
        defer self.allocator.free(kv_host);
        @memset(pos_host, pos_val);
        @memset(kv_host, kv_len_val);
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.pos_dev), pos_host.ptr, b * @sizeOf(i32)));
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.kv_len_dev), kv_host.ptr, b * @sizeOf(i32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    fn recordMlpBlock(
        self: *ZellerInferEngine,
        phys_layer: usize,
        bt: usize,
        x_norm: SlabSlice,
        oproj: SlabSlice,
        gu: SlabSlice,
        ffn_act: SlabSlice,
        router_logits: SlabSlice,
        topk_idx: SlabSlice,
        topk_w: SlabSlice,
        exp_counts: SlabSlice,
        exp_offsets: SlabSlice,
        perm_tok: SlabSlice,
        perm_slot: SlabSlice,
        moe_x: SlabSlice,
        moe_gu: SlabSlice,
        moe_h: SlabSlice,
        moe_y: SlabSlice,
    ) !void {
        const cfg = self.cfg;
        const lw = self.layers_w[phys_layer];
        const bt_i: c_int = @intCast(bt);
        const d_i: c_int = @intCast(cfg.d_model);
        const soft_swiglu: c_int = if (cfg.use_soft_swiglu) 1 else 0;
        const stream = hal.osai_cuda_get_stream(self.ctx);

        if (cfg.isMoe()) {
            const e_i: c_int = @intCast(cfg.n_experts);
            const k_i: c_int = @intCast(cfg.top_k);
            const ffe_i: c_int = @intCast(cfg.d_ff_exp);
            const tot_i: c_int = @intCast(bt * cfg.top_k);
            const use_sig: c_int = if (cfg.moe_use_sigmoid) 1 else 0;
            const exp_bias_ptr = self.ptr(self.moe_expert_bias[phys_layer]);

            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, e_i, d_i, 1.0, self.ptr(x_norm), self.ptr(lw.w_router), 0.0, self.ptr(router_logits)));
            try hal.check(hal.osai_moe_router_topk_fwd(stream, self.ptr(router_logits), exp_bias_ptr, self.ptr(topk_idx), self.ptr(topk_w), self.ptr(exp_counts), self.ptr(exp_offsets), self.ptr(perm_tok), self.ptr(perm_slot), bt_i, e_i, k_i, cfg.route_scale, use_sig));
            try hal.check(hal.osai_moe_gather_tokens(stream, self.ptr(x_norm), self.ptr(perm_tok), self.ptr(moe_x), bt_i, d_i, k_i));
            try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(moe_x), self.ptr(lw.w_gu), self.ptr(exp_offsets), self.ptr(moe_gu), e_i, tot_i, 2 * ffe_i, d_i));
            try hal.check(hal.osai_swiglu_fwd_fast(stream, self.ptr(moe_gu), self.ptr(moe_h), tot_i, ffe_i, soft_swiglu));
            try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(moe_h), self.ptr(lw.w_down), self.ptr(exp_offsets), self.ptr(moe_y), e_i, tot_i, d_i, ffe_i));
            try hal.check(hal.osai_moe_scatter_combine_fwd(stream, self.ptr(moe_y), self.ptr(topk_w), self.ptr(perm_slot), self.ptr(oproj), bt_i, d_i, k_i));
        } else {
            const ff_i: c_int = @intCast(cfg.d_ff);
            try self.decodeLinear(bt_i, 2 * ff_i, d_i, x_norm, lw.w_gu, lw.w_gu_fp8, lw.w_gu_scl, gu);
            try hal.check(hal.osai_swiglu_fwd_fast(stream, self.ptr(gu), self.ptr(ffn_act), bt_i, ff_i, soft_swiglu));
            try self.decodeLinear(bt_i, d_i, ff_i, ffn_act, lw.w_down, lw.w_down_fp8, lw.w_down_scl, oproj);
        }
    }

    /// Run full causal prefill on `prompt_tokens` (`[B, prompt_len]` u32 row-major), populating
    /// all `L_eff` KV caches at `[0 .. prompt_len-1]`, computing last-token logits in
    /// `last_logits_dev`, and sampling the first output token + exact logprob.
    pub fn prefill(
        self: *ZellerInferEngine,
        prompt_tokens: []const u32,
        prompt_len: usize,
        out_tok: ?[]u32,
        out_logp: ?[]f32,
    ) !void {
        const cfg = self.cfg;
        const b = self.opts.batch;
        const max_s = self.opts.max_seq;
        if (prompt_len == 0 or prompt_len > max_s) return error.InvalidPromptLength;
        if (prompt_tokens.len != b * prompt_len) return error.InvalidPromptLength;
        if (out_tok) |ot| {
            if (ot.len < b) return error.OutputBufferTooSmall;
        }
        if (out_logp) |ol| {
            if (ol.len < b) return error.OutputBufferTooSmall;
        }

        const bt = b * prompt_len;
        const b_i: c_int = @intCast(b);
        const t_i: c_int = @intCast(prompt_len);
        const bt_i: c_int = @intCast(bt);
        const d = cfg.d_model;
        const d_i: c_int = @intCast(d);
        const h_i: c_int = @intCast(cfg.n_heads);
        const hkv_i: c_int = @intCast(cfg.n_kv_heads);
        const dh_i: c_int = @intCast(cfg.head_dim);
        const max_s_i: c_int = @intCast(max_s);
        const qd = cfg.qDim();
        const qd_i: c_int = @intCast(qd);
        const qkv_dim_i: c_int = @intCast(qd + 2 * cfg.kvDim());
        const v = cfg.vocab_size;
        const v_i: c_int = @intCast(v);
        const stream = hal.osai_cuda_get_stream(self.ctx);

        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.prompt_ids_dev), prompt_tokens.ptr, bt * @sizeOf(u32)));
        try hal.check(hal.osai_embed_fwd(self.ctx, self.ptr(self.prompt_ids_dev), self.ptr(self.w_emb), self.ptr(self.s_pre_h0), bt_i, d_i));
        try hal.check(hal.osai_rmsnorm_fwd_fast(
            stream,
            self.ptr(self.s_pre_h0),
            self.ptr(self.layers_w[self.schedule[0].phys_layer].attn_norm),
            self.ptr(self.s_pre_xnorm),
            self.ptr(self.s_pre_rstd),
            bt_i,
            d_i,
            cfg.rms_eps,
        ));

        for (self.schedule, 0..) |step_s, si| {
            const lw = self.layers_w[step_s.phys_layer];
            const kvc = self.kv_caches[si];

            // Attention sub-block
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, qkv_dim_i, d_i, 1.0, self.ptr(self.s_pre_xnorm), self.ptr(lw.wqkv), 0.0, self.ptr(self.s_pre_qkv)));
            const use_wmma_here = self.opts.use_wmma_attn and prompt_len >= WMMA_PREFILL_MIN_SEQ;
            if (self.opts.kv_fp8) {
                try infer_fast.check(infer_fast.osai_kv_cache_append_rope_fp8(
                    stream,
                    self.ptr(self.s_pre_qkv),
                    self.ptr(self.s_pre_q),
                    self.ptr(kvc.k_cache),
                    @ptrCast(@alignCast(self.ptr(kvc.k_scales))),
                    self.ptr(kvc.v_cache),
                    @ptrCast(@alignCast(self.ptr(kvc.v_scales))),
                    null,
                    0,
                    b_i,
                    t_i,
                    h_i,
                    hkv_i,
                    dh_i,
                    max_s_i,
                    cfg.rope_theta,
                    0,
                ));
                if (use_wmma_here) {
                    // Long prompt WMMA path: dequantize the EXACT FP8 KV entries just written
                    // into the cache so prefill and decode attend to identical quantized values.
                    try infer_hal.check(osai_kv_cache_dequant_fp8_to_bf16(
                        stream,
                        self.ptr(kvc.k_cache),
                        @ptrCast(@alignCast(self.ptr(kvc.k_scales))),
                        self.ptr(kvc.v_cache),
                        @ptrCast(@alignCast(self.ptr(kvc.v_scales))),
                        self.ptr(self.s_pre_k),
                        self.ptr(self.s_pre_v),
                        b_i,
                        hkv_i,
                        t_i,
                        max_s_i,
                        dh_i,
                    ));
                    try hal.check(hal.osai_flash_attn_wmma_fwd(stream, self.ptr(self.s_pre_q), self.ptr(self.s_pre_k), self.ptr(self.s_pre_v), self.ptr(self.s_pre_attn_out), self.ptr(self.s_pre_lse), b_i, t_i, h_i, hkv_i, dh_i));
                } else {
                    // Direct FP32-dequant causal FlashAttention over FP8 cache (zero BF16 round-trip).
                    try infer_hal.check(osai_flash_attn_gqa_fp8_fwd(
                        stream,
                        self.ptr(self.s_pre_q),
                        self.ptr(kvc.k_cache),
                        @ptrCast(@alignCast(self.ptr(kvc.k_scales))),
                        self.ptr(kvc.v_cache),
                        @ptrCast(@alignCast(self.ptr(kvc.v_scales))),
                        self.ptr(self.s_pre_attn_out),
                        @ptrCast(@alignCast(self.ptr(self.s_pre_lse))),
                        b_i,
                        t_i,
                        max_s_i,
                        h_i,
                        hkv_i,
                        dh_i,
                        self.opts.window_size,
                    ));
                }
            } else {
                try infer_hal.check(infer_hal.osai_kv_cache_append_rope(
                    stream,
                    self.ptr(self.s_pre_qkv),
                    self.ptr(self.s_pre_q),
                    self.ptr(kvc.k_cache),
                    self.ptr(kvc.v_cache),
                    null,
                    0,
                    b_i,
                    t_i,
                    h_i,
                    hkv_i,
                    dh_i,
                    max_s_i,
                    cfg.rope_theta,
                    0,
                ));
                // Contiguous [B, Hkv, T, Dh] pointers for causal prefill attention.
                // Gather directly from the cache (do NOT overwrite Q with non-Cody-Waite RoPE).
                var k_attn_ptr = self.ptr(kvc.k_cache);
                var v_attn_ptr = self.ptr(kvc.v_cache);
                if (prompt_len != max_s) {
                    try infer_hal.check(osai_kv_cache_gather_bf16(
                        stream,
                        self.ptr(kvc.k_cache),
                        self.ptr(kvc.v_cache),
                        self.ptr(self.s_pre_k),
                        self.ptr(self.s_pre_v),
                        b_i,
                        hkv_i,
                        t_i,
                        max_s_i,
                        dh_i,
                    ));
                    k_attn_ptr = self.ptr(self.s_pre_k);
                    v_attn_ptr = self.ptr(self.s_pre_v);
                }

                if (use_wmma_here) {
                    try hal.check(hal.osai_flash_attn_wmma_fwd(stream, self.ptr(self.s_pre_q), k_attn_ptr, v_attn_ptr, self.ptr(self.s_pre_attn_out), self.ptr(self.s_pre_lse), b_i, t_i, h_i, hkv_i, dh_i));
                } else {
                    try hal.check(hal.osai_flash_attn_gqa_fwd(self.ctx, self.ptr(self.s_pre_q), k_attn_ptr, v_attn_ptr, self.ptr(self.s_pre_attn_out), self.ptr(self.s_pre_lse), b_i, t_i, h_i, hkv_i, dh_i));
                }
            }
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, d_i, qd_i, 1.0, self.ptr(self.s_pre_attn_out), self.ptr(lw.wo), 0.0, self.ptr(self.s_pre_oproj)));
            try hal.check(hal.osai_add_rmsnorm_fwd_fast(
                stream,
                self.ptr(self.s_pre_h0),
                self.ptr(self.s_pre_oproj),
                self.ptr(lw.mlp_norm),
                self.ptr(self.s_pre_h1),
                self.ptr(self.s_pre_xnorm),
                self.ptr(self.s_pre_rstd),
                bt_i,
                d_i,
                cfg.rms_eps,
            ));

            // MLP / Sparse Top-K MoE sub-block
            try self.recordMlpBlock(
                step_s.phys_layer,
                bt,
                self.s_pre_xnorm,
                self.s_pre_oproj,
                self.s_pre_gu,
                self.s_pre_ffn_act,
                self.s_pre_router_logits,
                self.s_pre_topk_idx,
                self.s_pre_topk_w,
                self.s_pre_exp_counts,
                self.s_pre_exp_offsets,
                self.s_pre_perm_tok,
                self.s_pre_perm_slot,
                self.s_pre_moe_x,
                self.s_pre_moe_gu,
                self.s_pre_moe_h,
                self.s_pre_moe_y,
            );

            // Residual add + next layer Attn RMSNorm (or final RMSNorm after last layer)
            const next_norm = if (si + 1 < self.schedule.len)
                self.layers_w[self.schedule[si + 1].phys_layer].attn_norm
            else
                self.w_final_norm;
            try hal.check(hal.osai_add_rmsnorm_fwd_fast(
                stream,
                self.ptr(self.s_pre_h1),
                self.ptr(self.s_pre_oproj),
                self.ptr(next_norm),
                self.ptr(self.s_pre_h0),
                self.ptr(self.s_pre_xnorm),
                self.ptr(self.s_pre_rstd),
                bt_i,
                d_i,
                cfg.rms_eps,
            ));
        }

        // LM head on last prompt token per sequence -> last_logits_dev [B, V]
        const xnorm_base = self.s_pre_xnorm.addrAt(self.slab_base);
        const logits_base = self.last_logits_dev.addrAt(self.slab_base);
        for (0..b) |bi| {
            const src_row: *const anyopaque = @ptrFromInt(xnorm_base + (bi * prompt_len + (prompt_len - 1)) * d * @sizeOf(u16));
            const dst_row: *anyopaque = @ptrFromInt(logits_base + bi * v * @sizeOf(u16));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, 1, v_i, d_i, 1.0, src_row, self.ptr(self.w_head), 0.0, dst_row));
        }

        // Sample first token + exact logprob
        try infer_hal.check(infer_hal.osai_sample_top_p_k(
            stream,
            self.ptr(self.last_logits_dev),
            @ptrCast(@alignCast(self.ptr(self.tok_dev))),
            @ptrCast(@alignCast(self.ptr(self.logp_dev))),
            b_i,
            v_i,
            cfg.logit_softcap,
            self.opts.temperature,
            self.opts.top_k,
            self.opts.top_p,
            self.opts.rng_seed,
            0,
        ));

        try self.setUniformPos(@intCast(prompt_len), @intCast(prompt_len + 1));

        if (out_tok) |ot| {
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ot.ptr, self.ptr(self.tok_dev), b * @sizeOf(u32)));
        }
        if (out_logp) |ol| {
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ol.ptr, self.ptr(self.logp_dev), b * @sizeOf(f32)));
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    /// Record one autoregressive decode forward pass (`S_new = 1`) onto the CUDA stream.
    /// 100% zero host sync, zero runtime malloc, CUDA-Graph capturable!
    fn recordDecodeForwardOps(self: *ZellerInferEngine) !void {
        const cfg = self.cfg;
        const b = self.opts.batch;
        const b_i: c_int = @intCast(b);
        const d_i: c_int = @intCast(cfg.d_model);
        const h_i: c_int = @intCast(cfg.n_heads);
        const hkv_i: c_int = @intCast(cfg.n_kv_heads);
        const dh_i: c_int = @intCast(cfg.head_dim);
        const max_s_i: c_int = @intCast(self.opts.max_seq);
        const qd = cfg.qDim();
        const qd_i: c_int = @intCast(qd);
        const qkv_dim_i: c_int = @intCast(qd + 2 * cfg.kvDim());
        const v_i: c_int = @intCast(cfg.vocab_size);
        const splits_i: c_int = @intCast(self.effective_splits);
        const stream = hal.osai_cuda_get_stream(self.ctx);
        const pos_ptr: *const i32 = @ptrCast(@alignCast(self.ptr(self.pos_dev)));
        const kv_len_ptr: *const i32 = @ptrCast(@alignCast(self.ptr(self.kv_len_dev)));
        const attn_scratch_ptr: ?*f32 = if (self.s_dec_attn_scratch.bytes > 0)
            @ptrCast(@alignCast(self.ptr(self.s_dec_attn_scratch)))
        else
            null;

        try hal.check(hal.osai_embed_fwd(self.ctx, self.ptr(self.tok_dev), self.ptr(self.w_emb), self.ptr(self.s_dec_h0), b_i, d_i));
        try hal.check(hal.osai_rmsnorm_fwd_fast(
            stream,
            self.ptr(self.s_dec_h0),
            self.ptr(self.layers_w[self.schedule[0].phys_layer].attn_norm),
            self.ptr(self.s_dec_xnorm),
            self.ptr(self.s_dec_rstd),
            b_i,
            d_i,
            cfg.rms_eps,
        ));

        for (self.schedule, 0..) |step_s, si| {
            const lw = self.layers_w[step_s.phys_layer];
            const kvc = self.kv_caches[si];

            try self.decodeLinear(b_i, qkv_dim_i, d_i, self.s_dec_xnorm, lw.wqkv, lw.wqkv_fp8, lw.wqkv_scl, self.s_dec_qkv);
            if (self.opts.kv_fp8) {
                try infer_fast.check(infer_fast.osai_kv_cache_append_rope_fp8(
                    stream,
                    self.ptr(self.s_dec_qkv),
                    self.ptr(self.s_dec_q),
                    self.ptr(kvc.k_cache),
                    @ptrCast(@alignCast(self.ptr(kvc.k_scales))),
                    self.ptr(kvc.v_cache),
                    @ptrCast(@alignCast(self.ptr(kvc.v_scales))),
                    pos_ptr,
                    0,
                    b_i,
                    1,
                    h_i,
                    hkv_i,
                    dh_i,
                    max_s_i,
                    cfg.rope_theta,
                    0,
                ));
                try infer_fast.check(infer_fast.osai_flash_decode_gqa_fp8(
                    stream,
                    self.ptr(self.s_dec_q),
                    self.ptr(kvc.k_cache),
                    @ptrCast(@alignCast(self.ptr(kvc.k_scales))),
                    self.ptr(kvc.v_cache),
                    @ptrCast(@alignCast(self.ptr(kvc.v_scales))),
                    kv_len_ptr,
                    0,
                    self.ptr(self.s_dec_attn_out),
                    attn_scratch_ptr,
                    self.s_dec_attn_scratch.bytes,
                    b_i,
                    h_i,
                    hkv_i,
                    dh_i,
                    max_s_i,
                    self.opts.window_size,
                    splits_i,
                ));
            } else {
                try infer_hal.check(infer_hal.osai_kv_cache_append_rope(
                    stream,
                    self.ptr(self.s_dec_qkv),
                    self.ptr(self.s_dec_q),
                    self.ptr(kvc.k_cache),
                    self.ptr(kvc.v_cache),
                    pos_ptr,
                    0,
                    b_i,
                    1,
                    h_i,
                    hkv_i,
                    dh_i,
                    max_s_i,
                    cfg.rope_theta,
                    0,
                ));
                try infer_hal.check(infer_hal.osai_flash_decode_gqa(
                    stream,
                    self.ptr(self.s_dec_q),
                    self.ptr(kvc.k_cache),
                    self.ptr(kvc.v_cache),
                    kv_len_ptr,
                    0,
                    self.ptr(self.s_dec_attn_out),
                    attn_scratch_ptr,
                    self.s_dec_attn_scratch.bytes,
                    b_i,
                    h_i,
                    hkv_i,
                    dh_i,
                    max_s_i,
                    self.opts.window_size,
                    splits_i,
                ));
            }
            try self.decodeLinear(b_i, d_i, qd_i, self.s_dec_attn_out, lw.wo, lw.wo_fp8, lw.wo_scl, self.s_dec_oproj);
            try hal.check(hal.osai_add_rmsnorm_fwd_fast(
                stream,
                self.ptr(self.s_dec_h0),
                self.ptr(self.s_dec_oproj),
                self.ptr(lw.mlp_norm),
                self.ptr(self.s_dec_h1),
                self.ptr(self.s_dec_xnorm),
                self.ptr(self.s_dec_rstd),
                b_i,
                d_i,
                cfg.rms_eps,
            ));

            try self.recordMlpBlock(
                step_s.phys_layer,
                b,
                self.s_dec_xnorm,
                self.s_dec_oproj,
                self.s_dec_gu,
                self.s_dec_ffn_act,
                self.s_dec_router_logits,
                self.s_dec_topk_idx,
                self.s_dec_topk_w,
                self.s_dec_exp_counts,
                self.s_dec_exp_offsets,
                self.s_dec_perm_tok,
                self.s_dec_perm_slot,
                self.s_dec_moe_x,
                self.s_dec_moe_gu,
                self.s_dec_moe_h,
                self.s_dec_moe_y,
            );

            const next_norm = if (si + 1 < self.schedule.len)
                self.layers_w[self.schedule[si + 1].phys_layer].attn_norm
            else
                self.w_final_norm;
            try hal.check(hal.osai_add_rmsnorm_fwd_fast(
                stream,
                self.ptr(self.s_dec_h1),
                self.ptr(self.s_dec_oproj),
                self.ptr(next_norm),
                self.ptr(self.s_dec_h0),
                self.ptr(self.s_dec_xnorm),
                self.ptr(self.s_dec_rstd),
                b_i,
                d_i,
                cfg.rms_eps,
            ));
        }

        try self.decodeLinear(b_i, v_i, d_i, self.s_dec_xnorm, self.w_head, self.w_head_fp8, self.w_head_scl, self.last_logits_dev);
    }

    fn recordDecodeSampleAndAdvance(self: *ZellerInferEngine, step_idx: u32, advance_pos: bool) !void {
        const b_i: c_int = @intCast(self.opts.batch);
        const v_i: c_int = @intCast(self.cfg.vocab_size);
        const stream = hal.osai_cuda_get_stream(self.ctx);
        try infer_hal.check(infer_hal.osai_sample_top_p_k(
            stream,
            self.ptr(self.last_logits_dev),
            @ptrCast(@alignCast(self.ptr(self.tok_dev))),
            @ptrCast(@alignCast(self.ptr(self.logp_dev))),
            b_i,
            v_i,
            self.cfg.logit_softcap,
            self.opts.temperature,
            self.opts.top_k,
            self.opts.top_p,
            self.opts.rng_seed,
            step_idx,
        ));
        if (advance_pos) {
            try infer_hal.check(infer_hal.osai_infer_advance_pos(
                stream,
                @ptrCast(@alignCast(self.ptr(self.pos_dev))),
                @ptrCast(@alignCast(self.ptr(self.kv_len_dev))),
                b_i,
            ));
        }
    }

    /// Capture the full autoregressive transformer forward + LM-head pass into a static CUDA Graph.
    /// Sampling (`osai_sample_top_p_k`) and `advance_pos` run right after graph launch so dynamic
    /// per-request temperature/top_p/top_k/seed and per-step Philox `step_idx` work with ZERO re-capture!
    pub fn captureDecodeGraph(self: *ZellerInferEngine) !void {
        // Warm up cuBLASLt plan cache once eagerly before capture
        try self.setUniformPos(0, 1);
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.tok_dev), self.tok_dev.bytes));
        try self.recordDecodeForwardOps();
        try hal.check(hal.osai_cuda_sync(self.ctx));

        try hal.check(hal.osai_cuda_graph_begin(self.ctx));
        try self.recordDecodeForwardOps();
        try hal.check(hal.osai_cuda_graph_end(self.ctx));
        self.decode_graph_captured = true;
    }

    /// Execute 1 autoregressive decode token (`S_new = 1`) across all `B` sequences.
    /// If `input_tokens` is null, consumes the previous sampled token directly on device (zero H2D).
    /// If `pos_override` is non-null, resets `pos_dev = pos` and `kv_len_dev = pos + 1` first.
    pub fn decodeStep(
        self: *ZellerInferEngine,
        input_tokens: ?[]const u32,
        pos_override: ?usize,
        step_idx: u32,
        out_tok: ?[]u32,
        out_logp: ?[]f32,
    ) !void {
        const b = self.opts.batch;
        if (input_tokens) |it| {
            if (it.len != b) return error.InvalidTokenBatch;
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.tok_dev), it.ptr, b * @sizeOf(u32)));
        }
        if (pos_override) |po| {
            if (po >= self.opts.max_seq) return error.PositionOutOfRange;
            try self.setUniformPos(@intCast(po), @intCast(po + 1));
        }

        if (self.opts.use_cuda_graph and self.decode_graph_captured) {
            try hal.check(hal.osai_cuda_graph_launch(self.ctx));
        } else {
            try self.recordDecodeForwardOps();
        }
        try self.recordDecodeSampleAndAdvance(step_idx, true);

        if (out_tok) |ot| {
            if (ot.len < b) return error.OutputBufferTooSmall;
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ot.ptr, self.ptr(self.tok_dev), b * @sizeOf(u32)));
        }
        if (out_logp) |ol| {
            if (ol.len < b) return error.OutputBufferTooSmall;
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ol.ptr, self.ptr(self.logp_dev), b * @sizeOf(f32)));
        }
        if (out_tok != null or out_logp != null) {
            try hal.check(hal.osai_cuda_sync(self.ctx));
        }
    }

    /// Full prefill + `max_new_tokens` autoregressive decode loop with precise GPU event timing.
    pub fn generate(
        self: *ZellerInferEngine,
        prompt_tokens: []const u32,
        prompt_len: usize,
        max_new_tokens: usize,
    ) !GenerateReport {
        const b = self.opts.batch;
        if (prompt_len == 0 or prompt_len + max_new_tokens > self.opts.max_seq) {
            return error.SequenceExceedsMaxSeq;
        }
        if (self.opts.use_cuda_graph and !self.decode_graph_captured) {
            try self.captureDecodeGraph();
        }

        const total_out = max_new_tokens * b;
        const tokens = try self.allocator.alloc(u32, total_out);
        errdefer self.allocator.free(tokens);
        const logprobs = try self.allocator.alloc(f32, total_out);
        errdefer self.allocator.free(logprobs);

        if (max_new_tokens == 0) {
            try hal.check(hal.osai_cuda_timer_start(self.ctx));
            try self.prefill(prompt_tokens, prompt_len, null, null);
            const pre_ms: f64 = @floatCast(hal.osai_cuda_timer_stop_ms(self.ctx));
            const pre_tps = (@as(f64, @floatFromInt(b * prompt_len))) / @max(pre_ms / 1e3, 1e-9);
            return .{
                .tokens = tokens,
                .logprobs = logprobs,
                .prompt_len = prompt_len,
                .new_tokens = 0,
                .prefill_ms = pre_ms,
                .prefill_tok_per_s = pre_tps,
                .decode_ms = 0.0,
                .decode_tok_per_s = 0.0,
                .effective_hbm_gbs = 0.0,
            };
        }

        // Timed prefill producing token 0
        try hal.check(hal.osai_cuda_timer_start(self.ctx));
        try self.prefill(prompt_tokens, prompt_len, tokens[0..b], logprobs[0..b]);
        const pre_ms: f64 = @floatCast(hal.osai_cuda_timer_stop_ms(self.ctx));

        var lane_done: ?[]bool = null;
        defer if (lane_done) |ld| self.allocator.free(ld);
        var active_lanes: usize = b;
        if (self.opts.stop_token_ids.len > 0) {
            lane_done = try self.allocator.alloc(bool, b);
            @memset(lane_done.?, false);
            for (0..b) |bi| {
                for (self.opts.stop_token_ids) |sid| {
                    if (tokens[bi] == sid) {
                        lane_done.?[bi] = true;
                        active_lanes -= 1;
                        break;
                    }
                }
            }
        }

        // Timed decode loop producing tokens 1..max_new_tokens-1 (with all-lanes EOS early stop!)
        var dec_ms: f64 = 0.0;
        var produced_steps: usize = 1;
        if (max_new_tokens > 1 and active_lanes > 0) {
            try hal.check(hal.osai_cuda_timer_start(self.ctx));
            for (1..max_new_tokens) |step| {
                const dst = step * b;
                try self.decodeStep(null, null, @intCast(step), tokens[dst .. dst + b], logprobs[dst .. dst + b]);
                produced_steps = step + 1;
                if (lane_done) |ld| {
                    for (0..b) |bi| {
                        if (!ld[bi]) {
                            for (self.opts.stop_token_ids) |sid| {
                                if (tokens[dst + bi] == sid) {
                                    ld[bi] = true;
                                    active_lanes -= 1;
                                    break;
                                }
                            }
                        }
                    }
                    if (active_lanes == 0) break;
                }
            }
            dec_ms = @floatCast(hal.osai_cuda_timer_stop_ms(self.ctx));
        }
        const dec_steps = produced_steps - 1;

        const pre_tps = (@as(f64, @floatFromInt(b * prompt_len))) / @max(pre_ms / 1e3, 1e-9);
        const dec_tps = if (dec_steps > 0)
            (@as(f64, @floatFromInt(b * dec_steps))) / @max(dec_ms / 1e3, 1e-9)
        else
            0.0;

        // Effective HBM bandwidth estimate for decode: active weights + per-layer KV cache reads per step
        var eff_gbs: f64 = 0.0;
        if (dec_steps > 0) {
            const w_elem_bytes: f64 = if (self.opts.weight_fp8 and b <= 4 and !self.cfg.isMoe()) 1.0 else 2.0;
            const kv_elem_bytes: f64 = if (self.opts.kv_fp8) 1.0 else 2.0;
            const act_w_elems: u64 = @min(self.cfg.activeNonEmbedParams(), self.cfg.totalParams()) + @as(u64, @intCast(b * self.cfg.d_model));
            const act_w_bytes: f64 = @as(f64, @floatFromInt(act_w_elems)) * w_elem_bytes;
            const avg_kv_len: f64 = @as(f64, @floatFromInt(prompt_len)) + 0.5 * @as(f64, @floatFromInt(dec_steps));
            const kv_bytes_per_step: f64 = 2.0 *
                @as(f64, @floatFromInt(self.schedule.len)) *
                @as(f64, @floatFromInt(b)) *
                @as(f64, @floatFromInt(self.cfg.n_kv_heads)) *
                avg_kv_len *
                @as(f64, @floatFromInt(self.cfg.head_dim)) *
                kv_elem_bytes;
            const total_bytes = @as(f64, @floatFromInt(dec_steps)) * (act_w_bytes + kv_bytes_per_step);
            eff_gbs = (total_bytes / 1e9) / @max(dec_ms / 1e3, 1e-9);
        }

        return .{
            .tokens = tokens,
            .logprobs = logprobs,
            .prompt_len = prompt_len,
            .new_tokens = produced_steps,
            .prefill_ms = pre_ms,
            .prefill_tok_per_s = pre_tps,
            .decode_ms = dec_ms,
            .decode_tok_per_s = dec_tps,
            .effective_hbm_gbs = eff_gbs,
        };
    }

    inline fn bf16BitsToF32(bits: u16) f32 {
        return @bitCast(@as(u32, bits) << 16);
    }

    /// Compare final logits between:
    ///   (a) full causal prefill of length P, and
    ///   (b) causal prefill of length P-1 + 1 cached decodeStep of token P-1.
    /// Enforces finite checks and per-lane diagnostics alongside cosine similarity gates.
    pub fn verifyPrefillDecodeParity(self: *ZellerInferEngine, prompt_tokens: []const u32, prompt_len: usize) !f64 {
        const b = self.opts.batch;
        const v = self.cfg.vocab_size;
        if (prompt_len < 2 or prompt_len > self.opts.max_seq) return error.InvalidPromptLength;
        if (prompt_tokens.len != b * prompt_len) return error.InvalidPromptLength;

        const logits_full_bf16 = try self.allocator.alloc(u16, b * v);
        defer self.allocator.free(logits_full_bf16);
        const logits_dec_bf16 = try self.allocator.alloc(u16, b * v);
        defer self.allocator.free(logits_dec_bf16);

        // (a) Full prefill of length P
        try self.prefill(prompt_tokens, prompt_len, null, null);
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, logits_full_bf16.ptr, self.ptr(self.last_logits_dev), b * v * @sizeOf(u16)));
        try hal.check(hal.osai_cuda_sync(self.ctx));

        // (b) Split prompt into prefix [B, P-1] and last token [B]
        const prefix_len = prompt_len - 1;
        const prefix_toks = try self.allocator.alloc(u32, b * prefix_len);
        defer self.allocator.free(prefix_toks);
        const last_toks = try self.allocator.alloc(u32, b);
        defer self.allocator.free(last_toks);
        for (0..b) |bi| {
            const src_row = prompt_tokens[bi * prompt_len .. (bi + 1) * prompt_len];
            @memcpy(prefix_toks[bi * prefix_len .. (bi + 1) * prefix_len], src_row[0..prefix_len]);
            last_toks[bi] = src_row[prefix_len];
        }

        try self.prefill(prefix_toks, prefix_len, null, null);
        // Run decodeStep eagerly so last_logits_dev is guaranteed fresh and graph capture is optional
        const saved_graph = self.opts.use_cuda_graph;
        self.opts.use_cuda_graph = false;
        defer self.opts.use_cuda_graph = saved_graph;
        try self.decodeStep(last_toks, prefix_len, 1, null, null);
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, logits_dec_bf16.ptr, self.ptr(self.last_logits_dev), b * v * @sizeOf(u16)));
        try hal.check(hal.osai_cuda_sync(self.ctx));

        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        var max_abs: f64 = 0.0;
        var non_finite_count: usize = 0;
        var min_lane_cos: f64 = 1.0;
        var worst_lane: usize = 0;
        var worst_lane_max_abs: f64 = 0.0;
        var lane_top1_mismatches: usize = 0;

        for (0..b) |bi| {
            var ldot: f64 = 0.0;
            var lna: f64 = 0.0;
            var lnb: f64 = 0.0;
            var lmax: f64 = 0.0;
            var top_a: f64 = -std.math.inf(f64);
            var top_b: f64 = -std.math.inf(f64);
            var arg_a: usize = 0;
            var arg_b: usize = 0;
            const row_off = bi * v;
            for (0..v) |vi| {
                const af: f64 = @floatCast(bf16BitsToF32(logits_full_bf16[row_off + vi]));
                const bf: f64 = @floatCast(bf16BitsToF32(logits_dec_bf16[row_off + vi]));
                if (!std.math.isFinite(af) or !std.math.isFinite(bf)) {
                    non_finite_count += 1;
                    continue;
                }
                ldot += af * bf;
                lna += af * af;
                lnb += bf * bf;
                const diff = @abs(af - bf);
                if (diff > lmax) lmax = diff;
                if (af > top_a) {
                    top_a = af;
                    arg_a = vi;
                }
                if (bf > top_b) {
                    top_b = bf;
                    arg_b = vi;
                }
            }
            if (arg_a != arg_b) lane_top1_mismatches += 1;
            const ldenom = @sqrt(lna) * @sqrt(lnb);
            const lcos = if (ldenom > 0.0) ldot / ldenom else std.math.nan(f64);
            if (!std.math.isFinite(lcos) or lcos < min_lane_cos or bi == 0) {
                if (bi == 0 or !std.math.isFinite(lcos) or (std.math.isFinite(min_lane_cos) and lcos < min_lane_cos)) {
                    min_lane_cos = lcos;
                    worst_lane = bi;
                    worst_lane_max_abs = lmax;
                }
            }
            dot += ldot;
            na += lna;
            nb += lnb;
            max_abs = @max(max_abs, lmax);
        }

        const denom = @sqrt(na) * @sqrt(nb);
        const cos = if (denom > 0.0) dot / denom else std.math.nan(f64);
        // 4-8 layer dense BF16 achieves >= 0.9999; 16-32 layer BF16 GEMM-vs-GEMV / sparse MoE
        // achieves ~0.9992-0.9996; FP8 KV achieves ~0.994+; W8A16 FP8 weights across 24L achieve ~0.97-0.99.
        const min_cos: f64 = if (self.opts.weight_fp8)
            0.95
        else if (self.opts.kv_fp8)
            0.990
        else if (self.cfg.isMoe() or self.schedule.len >= 12)
            0.9985
        else
            0.9999;
        const ok = (non_finite_count == 0) and
            std.math.isFinite(cos) and
            std.math.isFinite(min_lane_cos) and
            (cos >= min_cos);
        if (!ok) {
            std.debug.print(
                "[ZellerInfer] Prefill-Decode parity mismatch: preset={s} B={d} P={d} cos={d:.8} (min={d:.4}) max_abs={d:.6} worst_lane={d} lane_cos={d:.8} lane_max_abs={d:.6} non_finite={d} top1_mismatch_lanes={d} norm_full={d:.4} norm_dec={d:.4}\n",
                .{ self.cfg.name, b, prompt_len, cos, min_cos, max_abs, worst_lane, min_lane_cos, worst_lane_max_abs, non_finite_count, lane_top1_mismatches, @sqrt(na), @sqrt(nb) },
            );
            return error.PrefillDecodeParityFailed;
        }
        return cos;
    }

    /// Live self-verification test of `osai_spec_verify_reject`:
    /// Generates `k_draft` greedy tokens, collects `[B, k_draft + 1, V]` target logits across
    /// positions `prompt_len-1 .. prompt_len + k_draft - 1`, and invokes `osai_spec_verify_reject`.
    /// Self-drafting greedy tokens must achieve exact `k_draft + 1` acceptance across all `B` lanes!
    pub fn verifySpeculativeSelfAccept(self: *ZellerInferEngine, prompt_tokens: []const u32, prompt_len: usize, k_draft: usize) !usize {
        const b = self.opts.batch;
        const v = self.cfg.vocab_size;
        if (k_draft == 0 or prompt_len + k_draft >= self.opts.max_seq) return error.InvalidSpecDraft;

        const saved_temp = self.opts.temperature;
        const saved_graph = self.opts.use_cuda_graph;
        self.opts.temperature = 0.0;
        self.opts.use_cuda_graph = false;
        defer {
            self.opts.temperature = saved_temp;
            self.opts.use_cuda_graph = saved_graph;
        }

        const n_pos = k_draft + 1;
        const host_draft = try self.allocator.alloc(u32, b * k_draft);
        defer self.allocator.free(host_draft);
        const host_logits = try self.allocator.alloc(u16, b * n_pos * v);
        defer self.allocator.free(host_logits);
        const step_tok = try self.allocator.alloc(u32, b);
        defer self.allocator.free(step_tok);
        const step_logits = try self.allocator.alloc(u16, b * v);
        defer self.allocator.free(step_logits);

        try self.prefill(prompt_tokens, prompt_len, step_tok, null);
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, step_logits.ptr, self.ptr(self.last_logits_dev), b * v * 2));
        try hal.check(hal.osai_cuda_sync(self.ctx));
        for (0..b) |bi| {
            host_draft[bi * k_draft + 0] = step_tok[bi];
            @memcpy(host_logits[(bi * n_pos + 0) * v ..][0..v], step_logits[bi * v ..][0..v]);
        }

        for (1..n_pos) |k_i| {
            try self.decodeStep(null, null, @intCast(k_i), step_tok, null);
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, step_logits.ptr, self.ptr(self.last_logits_dev), b * v * 2));
            try hal.check(hal.osai_cuda_sync(self.ctx));
            for (0..b) |bi| {
                if (k_i < k_draft) host_draft[bi * k_draft + k_i] = step_tok[bi];
                @memcpy(host_logits[(bi * n_pos + k_i) * v ..][0..v], step_logits[bi * v ..][0..v]);
            }
        }

        // Small temporary device buffers for one-shot verification harness
        const d_draft = hal.osai_cuda_malloc(b * k_draft * @sizeOf(u32)) orelse return error.CudaOutOfMemory;
        defer hal.osai_cuda_free(d_draft);
        const d_logits = hal.osai_cuda_malloc(b * n_pos * v * @sizeOf(u16)) orelse return error.CudaOutOfMemory;
        defer hal.osai_cuda_free(d_logits);
        const d_out_tok = hal.osai_cuda_malloc(b * n_pos * @sizeOf(u32)) orelse return error.CudaOutOfMemory;
        defer hal.osai_cuda_free(d_out_tok);
        const d_out_n = hal.osai_cuda_malloc(b * @sizeOf(i32)) orelse return error.CudaOutOfMemory;
        defer hal.osai_cuda_free(d_out_n);

        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, d_draft, host_draft.ptr, host_draft.len * @sizeOf(u32)));
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, d_logits, host_logits.ptr, host_logits.len * @sizeOf(u16)));
        try infer_fast.check(infer_fast.osai_spec_verify_reject(
            hal.osai_cuda_get_stream(self.ctx),
            @ptrCast(@alignCast(d_draft)),
            null,
            d_logits,
            @ptrCast(@alignCast(d_out_tok)),
            @ptrCast(@alignCast(d_out_n)),
            @intCast(b),
            @intCast(k_draft),
            @intCast(v),
            self.cfg.logit_softcap,
            0.0,
            42,
            0,
        ));
        const host_n = try self.allocator.alloc(i32, b);
        defer self.allocator.free(host_n);
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, host_n.ptr, d_out_n, b * @sizeOf(i32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));

        var min_acc: usize = n_pos;
        for (host_n) |n_acc| {
            if (n_acc != @as(i32, @intCast(n_pos))) return error.SpecVerifyMismatch;
            min_acc = @min(min_acc, @as(usize, @intCast(n_acc)));
        }
        return min_acc;
    }
};
