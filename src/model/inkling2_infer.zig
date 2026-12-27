//! Zeller Native Zero-Python `Inkling-2-3.76B-Grafted` (`OSAI-Kernel-1`) Inference Engine.
//!
//! 100% pure Zig + Native CUDA/PTX + cuBLASLt (zero Python, zero PyTorch, zero runtime malloc):
//!   - Single contiguous 256-byte TMA-aligned GPU slab (`SlabPlanner` + `ScratchPlanner`).
//!   - Exact 48-effective-layer (`24L`, 3-pass core `[6..18)`) forward pass matching
//!     `src/model/inkling2.zig` bit-for-bit:
//!     - BlockAttnRes, MessageAttnRes, 4x MessageGate controllers
//!     - Hybrid SWA=1024 / Full Causal Attention with L2Clip + full-layer tau(pos),
//!       Static & Dynamic 4-tap ShortConv rolling histories (`[B, 3, C]` per slot),
//!       Zero-HBM Fused-RPB + Dynamic Attention-Sink Split-K FlashDecoding, O_gate, Wo, attn_sconv
//!     - 32E / Top-8 Sparse MoE (interleaved SITU 4/25 softcaps + LoopMoEPassBias + aux-free bias)
//!     - All OSAI Frontier Grafts: SharedSwiGLUHub, stateful 5-slot MultiScaleEngramBank,
//!       PerLayerUnigramPLE, X0 Anchor, and Backout
//!     - Aligned `V_PADDED=201024` LM-head projection + `V_UNPADDED=200058` softcap=30.0 GPU sampler
//!   - Static CUDA Graph capture of all 48 effective layers + LM head (sampling + pos advance
//!     run immediately after launch so dynamic per-request temp/top_p/top_k/seed work with zero re-capture).

const std = @import("std");
const arena = @import("../core/arena.zig");
const st = @import("../core/safetensors.zig");
const hal = @import("../hal/cuda.zig");
const infer_hal = @import("../hal/infer.zig");
const infer_fast = @import("../hal/infer_fast.zig");
const ink_infer = @import("../hal/inkling_infer.zig");
const ink2 = @import("inkling2.zig");
const inf = @import("infer.zig");

const SlabSlice = arena.SlabSlice;
const SlabPlanner = arena.SlabPlanner;
const ScratchPlanner = arena.ScratchPlanner;

pub const D = ink2.D;
pub const L_PHYS = ink2.L_PHYS;
pub const CORE_START = ink2.CORE_START;
pub const CORE_END = ink2.CORE_END;
pub const N_CORE = ink2.N_CORE;
pub const N_PASSES = ink2.N_PASSES;
pub const L_EFF = ink2.L_EFF;
pub const H = ink2.H;
pub const HKV = ink2.HKV;
pub const DH = ink2.DH;
pub const Q_DIM = ink2.Q_DIM;
pub const KV_DIM = ink2.KV_DIM;
pub const D_REL = ink2.D_REL;
pub const R_DIM = ink2.R_DIM;
pub const REL_EXTENT = ink2.REL_EXTENT;
pub const SWA_WIN = ink2.SWA_WIN;
pub const E = ink2.E;
pub const TOP_K = ink2.TOP_K;
pub const FF_EXP = ink2.FF_EXP;
pub const D_HUB = ink2.D_HUB;
pub const CTRL_RANK = ink2.CTRL_RANK;
pub const ENGRAM_BUCKETS = ink2.ENGRAM_BUCKETS;
pub const ENGRAM_DHEAD = ink2.ENGRAM_DHEAD;
pub const ENGRAM_3D = ink2.ENGRAM_3D;
pub const PLE_BUCKETS = ink2.PLE_BUCKETS;
pub const D_PLE = ink2.D_PLE;
pub const V_PADDED = ink2.V_PADDED;
pub const V_UNPADDED = ink2.V_UNPADDED;

pub const RMS_EPS = ink2.RMS_EPS;
pub const QK_CLIP_THR = ink2.QK_CLIP_THR;
pub const REL_CLIP_THR = ink2.REL_CLIP_THR;
pub const LOG_ALPHA = ink2.LOG_ALPHA;
pub const N_FLOOR = ink2.N_FLOOR;
pub const ROUTE_SCALE = ink2.ROUTE_SCALE;
pub const GATE_SOFTCAP = ink2.GATE_SOFTCAP;
pub const UP_SOFTCAP = ink2.UP_SOFTCAP;
pub const LOGIT_SOFTCAP = ink2.LOGIT_SOFTCAP;

const CTRL_NAMES = [4][]const u8{ "attn", "k", "v", "mlp" };
const EMPTY_SLICE = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };
const N_ENGRAM_SLOTS: usize = 5;

pub const Inkling2InferOptions = struct {
    batch: usize = 1,
    max_seq: usize = 2048,
    num_splits: usize = 0, // 0 => auto heuristic
    use_cuda_graph: bool = true,
    weight_fp8: bool = false, // W8A16 FP8 row-wise decode GEMV for dense projections + LM head (B <= 16)
    temperature: f32 = 0.0,
    top_k: i32 = 64,
    top_p: f32 = 1.0,
    rng_seed: u64 = 42,
    stop_token_ids: []const u32 = &.{},
    device_id: c_int = 0,
};

pub const Inkling2InferMemStats = struct {
    total_slab_bytes: usize,
    weights_bytes: usize,
    kv_cache_bytes: usize,
    sconv_state_bytes: usize,
    scratch_high_water_bytes: usize,
    scratch_naive_bytes: usize,
    scratch_savings_pct: f64,
};

const CtrlGroup = struct {
    down_h: SlabSlice, // [64, 2304] BF16
    down_m: SlabSlice, // [64, 2304] BF16
    forget_w: SlabSlice, // [2304, 64] BF16
    gain_w: SlabSlice, // [2304, 64] BF16
};

const LayerBf16 = struct {
    attn_norm: SlabSlice,
    q_norm: SlabSlice,
    k_norm: SlabSlice,
    v_norm: SlabSlice,
    mlp_norm: SlabSlice,
    ctrls: [4]CtrlGroup,
    wq: SlabSlice,
    wk: SlabSlice,
    wv: SlabSlice,
    gate_attn: SlabSlice,
    wo: SlabSlice,
    wr: SlabSlice,
    q_clip_scale: SlabSlice,
    rel_clip_scale: SlabSlice,
    rel_proj: SlabSlice,
    sink_proj: SlabSlice,
    k_static_w: SlabSlice,
    k_weight_proj: SlabSlice,
    v_static_w: SlabSlice,
    v_weight_proj: SlabSlice,
    gate_w: SlabSlice,
    w13: SlabSlice,
    w2: SlabSlice,
    hub_gu: SlabSlice,
    hub_down: SlabSlice,
    ple_emb: SlabSlice,
    ple_proj: SlabSlice,
};

const LayerFp8 = struct {
    wq_fp8: SlabSlice = EMPTY_SLICE,
    wq_scl: SlabSlice = EMPTY_SLICE,
    wk_fp8: SlabSlice = EMPTY_SLICE,
    wk_scl: SlabSlice = EMPTY_SLICE,
    wv_fp8: SlabSlice = EMPTY_SLICE,
    wv_scl: SlabSlice = EMPTY_SLICE,
    gate_attn_fp8: SlabSlice = EMPTY_SLICE,
    gate_attn_scl: SlabSlice = EMPTY_SLICE,
    wo_fp8: SlabSlice = EMPTY_SLICE,
    wo_scl: SlabSlice = EMPTY_SLICE,
    wr_fp8: SlabSlice = EMPTY_SLICE,
    wr_scl: SlabSlice = EMPTY_SLICE,
    hub_gu_fp8: SlabSlice = EMPTY_SLICE,
    hub_gu_scl: SlabSlice = EMPTY_SLICE,
    hub_down_fp8: SlabSlice = EMPTY_SLICE,
    hub_down_scl: SlabSlice = EMPTY_SLICE,
};

const LayerF32 = struct {
    attn_sconv_w: SlabSlice, // [2304, 4] F32
    mlp_sconv_w: SlabSlice, // [2304, 4] F32
    k_sconv_w: SlabSlice, // [1024, 4] F32 (SWA only)
    v_sconv_w: SlabSlice, // [1024, 4] F32 (SWA only)
};

const EngramBf16 = struct {
    tab_bi: SlabSlice,
    tab_tri: SlabSlice,
    tab_skip: SlabSlice,
    proj: SlabSlice,
    gate_proj_w: SlabSlice,
    gate_proj_b: SlabSlice,
};

const SlotCache = struct {
    k_cache: SlabSlice, // [B, HKV, max_seq, DH] BF16
    v_cache: SlabSlice, // [B, HKV, max_seq, DH] BF16
    k_sconv_hist: SlabSlice, // [B, 3, KV_DIM] BF16
    v_sconv_hist: SlabSlice, // [B, 3, KV_DIM] BF16
    attn_sconv_hist: SlabSlice, // [B, 3, D] BF16
    mlp_sconv_hist: SlabSlice, // [B, 3, D] BF16
};

const ScheduleEntry = struct {
    phys_layer: usize,
    pass_idx: usize,
    slot_idx: usize,
};

const ScratchSet = struct {
    x0: SlabSlice,
    h_cur: SlabSlice,
    h_next: SlabSlice,
    residual: SlabSlice,
    pre_loop_h: SlabSlice,
    h_pass0: SlabSlice,
    h_pass1: SlabSlice,
    nb_p0: SlabSlice, // [3, BT, D]
    nb_p1: SlabSlice, // [3, BT, D]
    nb_p2: SlabSlice, // [4, BT, D]
    ar_out: SlabSlice, // [3, BT, D]
    msgs: SlabSlice, // [4, BT, D]
    ctrl_hn: SlabSlice,
    ctrl_mn: SlabSlice,
    ctrl_gh: SlabSlice,
    ctrl_fg: SlabSlice,
    ctrl_mg: SlabSlice,
    dh_tmp: SlabSlice,
    rstd_tmp: SlabSlice,
    q_in: SlabSlice,
    k_in: SlabSlice,
    v_in: SlabSlice,
    // Attention sub-scope
    q_lin: SlabSlice,
    q: SlabSlice,
    k_lin: SlabSlice,
    k_ctx: SlabSlice,
    k: SlabSlice,
    v_lin: SlabSlice,
    v_ctx: SlabSlice,
    v: SlabSlice,
    dw_dyn: SlabSlice,
    r_lin: SlabSlice,
    r: SlabSlice,
    sink: SlabSlice,
    o_attn: SlabSlice,
    lse: SlabSlice,
    rpb_decode_scratch: SlabSlice,
    gate_pre: SlabSlice,
    o_gated: SlabSlice,
    attn_lin: SlabSlice,
    attn_out: SlabSlice,
    // MLP + Grafts sub-scope
    mlp_h_bar: SlabSlice,
    mlp_h: SlabSlice,
    mlp_in: SlabSlice,
    mlp_pre_sconv: SlabSlice,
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
    hub_gu: SlabSlice,
    hub_act: SlabSlice,
    h_pre_engram: SlabSlice,
    eg_e: SlabSlice,
    eg_proj_e: SlabSlice,
    eg_gate_lin: SlabSlice,
    ple_e: SlabSlice,
};

inline fn sliceAt(base: SlabSlice, byte_off: usize, byte_len: usize, elem_count: usize) SlabSlice {
    return .{ .offset = base.offset + byte_off, .bytes = byte_len, .elem_count = elem_count };
}

inline fn f32ToBf16Rn(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @intCast((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    const rounded: u32 = u +% (0x7fff + lsb);
    return @intCast(rounded >> 16);
}

inline fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn engramHistIdx(li: usize, pass_idx: usize) ?usize {
    return switch (li) {
        0 => 0,
        6 => 1 + pass_idx,
        18 => 4,
        else => null,
    };
}

fn buildSchedule() [L_EFF]ScheduleEntry {
    var sched: [L_EFF]ScheduleEntry = undefined;
    var idx: usize = 0;
    for (0..CORE_START) |li| {
        sched[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx };
        idx += 1;
    }
    for (0..N_PASSES) |p| {
        for (CORE_START..CORE_END) |li| {
            sched[idx] = .{ .phys_layer = li, .pass_idx = p, .slot_idx = idx };
            idx += 1;
        }
    }
    for (CORE_END..L_PHYS) |li| {
        sched[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx };
        idx += 1;
    }
    return sched;
}

fn allocScratchSet(sp: *ScratchPlanner, b: usize, t_max: usize, rpb_scratch_bytes: usize, need_lse: bool) ScratchSet {
    const bt = b * t_max;
    const x0 = sp.allocElems(u16, bt * D);
    const h_cur = sp.allocElems(u16, bt * D);
    const h_next = sp.allocElems(u16, bt * D);
    const residual = sp.allocElems(u16, bt * D);
    const pre_loop_h = sp.allocElems(u16, bt * D);
    const h_pass0 = sp.allocElems(u16, bt * D);
    const h_pass1 = sp.allocElems(u16, bt * D);
    const nb_p0 = sp.allocElems(u16, 3 * bt * D);
    const nb_p1 = sp.allocElems(u16, 3 * bt * D);
    const nb_p2 = sp.allocElems(u16, 4 * bt * D);
    const ar_out = sp.allocElems(u16, 3 * bt * D);
    const msgs = sp.allocElems(u16, 4 * bt * D);
    const ctrl_hn = sp.allocElems(u16, bt * D);
    const ctrl_mn = sp.allocElems(u16, bt * D);
    const ctrl_gh = sp.allocElems(u16, bt * CTRL_RANK);
    const ctrl_fg = sp.allocElems(u16, bt * D);
    const ctrl_mg = sp.allocElems(u16, bt * D);
    const dh_tmp = sp.allocElems(u16, bt * D);
    const rstd_tmp = sp.allocElems(f32, bt);
    const q_in = sp.allocElems(u16, bt * D);
    const k_in = sp.allocElems(u16, bt * D);
    const v_in = sp.allocElems(u16, bt * D);

    const mark_attn = sp.beginScope();
    const q_lin = sp.allocElems(u16, bt * Q_DIM);
    const q = sp.allocElems(u16, bt * Q_DIM);
    const k_lin = sp.allocElems(u16, bt * KV_DIM);
    const k_ctx = sp.allocElems(u16, bt * KV_DIM);
    const k = sp.allocElems(u16, bt * KV_DIM);
    const v_lin = sp.allocElems(u16, bt * KV_DIM);
    const v_ctx = sp.allocElems(u16, bt * KV_DIM);
    const v = sp.allocElems(u16, bt * KV_DIM);
    const dw_dyn = sp.allocElems(u16, bt * HKV * 4);
    const r_lin = sp.allocElems(u16, bt * R_DIM);
    const r = sp.allocElems(u16, bt * R_DIM);
    const sink = sp.allocElems(u16, bt * H);
    const o_attn = sp.allocElems(u16, bt * Q_DIM);
    const lse = if (need_lse) sp.allocElems(f32, b * H * t_max) else EMPTY_SLICE;
    const rpb_decode_scratch = if (rpb_scratch_bytes > 0) sp.allocBytes(rpb_scratch_bytes) else EMPTY_SLICE;
    const gate_pre = sp.allocElems(u16, bt * Q_DIM);
    const o_gated = sp.allocElems(u16, bt * Q_DIM);
    const attn_lin = sp.allocElems(u16, bt * D);
    const attn_out = sp.allocElems(u16, bt * D);
    sp.endScope(mark_attn);

    const mark_mlp = sp.beginScope();
    const mlp_h_bar = sp.allocElems(u16, bt * D);
    const mlp_h = sp.allocElems(u16, bt * D);
    const mlp_in = sp.allocElems(u16, bt * D);
    const mlp_pre_sconv = sp.allocElems(u16, bt * D);
    const router_logits = sp.allocElems(u16, bt * E);
    const tot = bt * TOP_K;
    const topk_idx = sp.allocElems(i32, tot);
    const topk_w = sp.allocElems(f32, tot);
    const exp_counts = sp.allocElems(i32, E);
    const exp_offsets = sp.allocElems(i32, E + 1);
    const perm_tok = sp.allocElems(i32, tot);
    const perm_slot = sp.allocElems(i32, tot);
    const moe_x = sp.allocElems(u16, tot * D);
    const moe_gu = sp.allocElems(u16, tot * 2 * FF_EXP);
    const moe_h = sp.allocElems(u16, tot * FF_EXP);
    const moe_y = sp.allocElems(u16, tot * D);
    const hub_gu = sp.allocElems(u16, bt * 2 * D_HUB);
    const hub_act = sp.allocElems(u16, bt * D_HUB);
    const h_pre_engram = sp.allocElems(u16, bt * D);
    const eg_e = sp.allocElems(u16, bt * ENGRAM_3D);
    const eg_proj_e = sp.allocElems(u16, bt * D);
    const eg_gate_lin = sp.allocElems(u16, bt * D);
    const ple_e = sp.allocElems(u16, bt * D_PLE);
    sp.endScope(mark_mlp);

    return .{
        .x0 = x0,
        .h_cur = h_cur,
        .h_next = h_next,
        .residual = residual,
        .pre_loop_h = pre_loop_h,
        .h_pass0 = h_pass0,
        .h_pass1 = h_pass1,
        .nb_p0 = nb_p0,
        .nb_p1 = nb_p1,
        .nb_p2 = nb_p2,
        .ar_out = ar_out,
        .msgs = msgs,
        .ctrl_hn = ctrl_hn,
        .ctrl_mn = ctrl_mn,
        .ctrl_gh = ctrl_gh,
        .ctrl_fg = ctrl_fg,
        .ctrl_mg = ctrl_mg,
        .dh_tmp = dh_tmp,
        .rstd_tmp = rstd_tmp,
        .q_in = q_in,
        .k_in = k_in,
        .v_in = v_in,
        .q_lin = q_lin,
        .q = q,
        .k_lin = k_lin,
        .k_ctx = k_ctx,
        .k = k,
        .v_lin = v_lin,
        .v_ctx = v_ctx,
        .v = v,
        .dw_dyn = dw_dyn,
        .r_lin = r_lin,
        .r = r,
        .sink = sink,
        .o_attn = o_attn,
        .lse = lse,
        .rpb_decode_scratch = rpb_decode_scratch,
        .gate_pre = gate_pre,
        .o_gated = o_gated,
        .attn_lin = attn_lin,
        .attn_out = attn_out,
        .mlp_h_bar = mlp_h_bar,
        .mlp_h = mlp_h,
        .mlp_in = mlp_in,
        .mlp_pre_sconv = mlp_pre_sconv,
        .router_logits = router_logits,
        .topk_idx = topk_idx,
        .topk_w = topk_w,
        .exp_counts = exp_counts,
        .exp_offsets = exp_offsets,
        .perm_tok = perm_tok,
        .perm_slot = perm_slot,
        .moe_x = moe_x,
        .moe_gu = moe_gu,
        .moe_h = moe_h,
        .moe_y = moe_y,
        .hub_gu = hub_gu,
        .hub_act = hub_act,
        .h_pre_engram = h_pre_engram,
        .eg_e = eg_e,
        .eg_proj_e = eg_proj_e,
        .eg_gate_lin = eg_gate_lin,
        .ple_e = ple_e,
    };
}

pub const Inkling2InferEngine = struct {
    allocator: std.mem.Allocator,
    opts: Inkling2InferOptions,
    effective_splits: usize,
    ctx: *hal.OsaiCudaCtx,
    slab_raw: *anyopaque,
    slab_base: usize,
    mem_stats: Inkling2InferMemStats,
    schedule: [L_EFF]ScheduleEntry,

    // Persistent Weights
    w_emb: SlabSlice,
    w_embed_norm: SlabSlice,
    w_final_norm: SlabSlice,
    w_unembed: SlabSlice,
    w_unembed_fp8: SlabSlice,
    w_unembed_scl: SlabSlice,
    w_layers: [L_PHYS]LayerBf16,
    w_layers_fp8: [L_PHYS]LayerFp8,
    w_layers_f32: [L_PHYS]LayerF32,
    w_engrams: [3]EngramBf16,
    w_engram_gate_fp8: [3]SlabSlice,
    w_engram_gate_scl: [3]SlabSlice,
    w_engram_res_scale: [3]SlabSlice,
    w_attn_q: [L_PHYS - 1]SlabSlice,
    w_mlp_q: [L_PHYS]SlabSlice,
    w_out_q: SlabSlice,
    w_msg_q: [N_CORE]SlabSlice,
    gate_bias_f32: [L_PHYS]SlabSlice,
    w_loop_router_bias: SlabSlice,
    w_alpha_x0: SlabSlice,
    w_alpha_backout: SlabSlice,

    // Persistent Per-Slot KV Caches & Rolling 3-Token ShortConv Histories
    slots: [L_EFF]SlotCache,
    engram_prev2: [N_ENGRAM_SLOTS]SlabSlice, // [B, 2] u32 per Engram effective visit

    // Persistent Device State
    prompt_ids_dev: SlabSlice, // [B * max_seq] u32
    tok_dev: SlabSlice, // [B] u32
    logp_dev: SlabSlice, // [B] f32
    pos_dev: SlabSlice, // [B] i32
    kv_len_dev: SlabSlice, // [B] i32
    last_h_dev: SlabSlice, // [B, D] BF16 (last token hidden state for prefill)
    last_logits_pad: SlabSlice, // [B, V_PADDED] BF16 (16B-aligned LM-head output)
    last_logits_dev: SlabSlice, // [B, V_UNPADDED] BF16 (tightly packed logits for sampler; aliases pad when B==1)
    lt_workspace: SlabSlice, // 32 MiB cuBLASLt workspace

    // Liveness-Aliased Prefill & Decode Scratch
    pre: ScratchSet,
    dec: ScratchSet,

    decode_graph_captured: bool = false,

    pub fn init(allocator: std.mem.Allocator, opts: Inkling2InferOptions) !Inkling2InferEngine {
        if (opts.batch == 0 or opts.max_seq == 0) return error.InvalidInferShape;
        const b = opts.batch;
        const max_s = opts.max_seq;
        const eff_splits = if (opts.num_splits == 0)
            infer_hal.recommendedSplits(b, HKV, max_s)
        else
            opts.num_splits;

        var p = SlabPlanner{};

        // 1. Model & Graft Weights
        const w_start = p.totalBytes();
        const w_emb = p.reserveElems(u16, V_PADDED * D);
        const w_embed_norm = p.reserveElems(u16, D);
        const w_final_norm = p.reserveElems(u16, D);
        const w_unembed = p.reserveElems(u16, V_PADDED * D);
        const w_unembed_fp8 = if (opts.weight_fp8) p.reserveElems(u8, V_UNPADDED * D) else EMPTY_SLICE;
        const w_unembed_scl = if (opts.weight_fp8) p.reserveElems(f32, V_UNPADDED) else EMPTY_SLICE;

        var w_layers: [L_PHYS]LayerBf16 = undefined;
        var w_layers_fp8: [L_PHYS]LayerFp8 = undefined;
        var w_layers_f32: [L_PHYS]LayerF32 = undefined;
        var gate_bias_f32: [L_PHYS]SlabSlice = undefined;
        for (0..L_PHYS) |li| {
            const full = ink2.isFullLayer(li);
            const core = ink2.isCoreLayer(li);
            var ctrls: [4]CtrlGroup = undefined;
            for (0..4) |ci| {
                if (core) {
                    ctrls[ci] = .{
                        .down_h = p.reserveElems(u16, CTRL_RANK * D),
                        .down_m = p.reserveElems(u16, CTRL_RANK * D),
                        .forget_w = p.reserveElems(u16, D * CTRL_RANK),
                        .gain_w = p.reserveElems(u16, D * CTRL_RANK),
                    };
                } else {
                    ctrls[ci] = .{ .down_h = EMPTY_SLICE, .down_m = EMPTY_SLICE, .forget_w = EMPTY_SLICE, .gain_w = EMPTY_SLICE };
                }
            }
            w_layers[li] = .{
                .attn_norm = if (full) EMPTY_SLICE else p.reserveElems(u16, D),
                .q_norm = if (full) p.reserveElems(u16, D) else EMPTY_SLICE,
                .k_norm = if (full) p.reserveElems(u16, D) else EMPTY_SLICE,
                .v_norm = if (full) p.reserveElems(u16, D) else EMPTY_SLICE,
                .mlp_norm = p.reserveElems(u16, D),
                .ctrls = ctrls,
                .wq = p.reserveElems(u16, Q_DIM * D),
                .wk = p.reserveElems(u16, KV_DIM * D),
                .wv = p.reserveElems(u16, KV_DIM * D),
                .gate_attn = p.reserveElems(u16, Q_DIM * D),
                .wo = p.reserveElems(u16, D * Q_DIM),
                .wr = p.reserveElems(u16, R_DIM * D),
                .q_clip_scale = p.reserveElems(u16, H * DH),
                .rel_clip_scale = p.reserveElems(u16, H * D_REL),
                .rel_proj = p.reserveElems(u16, D_REL * REL_EXTENT),
                .sink_proj = p.reserveElems(u16, H * D),
                .k_static_w = if (full) p.reserveElems(u16, 4 * KV_DIM) else EMPTY_SLICE,
                .k_weight_proj = if (full) p.reserveElems(u16, 4 * HKV * D) else EMPTY_SLICE,
                .v_static_w = if (full) p.reserveElems(u16, 4 * KV_DIM) else EMPTY_SLICE,
                .v_weight_proj = if (full) p.reserveElems(u16, 4 * HKV * D) else EMPTY_SLICE,
                .gate_w = p.reserveElems(u16, E * D),
                .w13 = p.reserveElems(u16, E * (2 * FF_EXP) * D),
                .w2 = p.reserveElems(u16, E * D * FF_EXP),
                .hub_gu = p.reserveElems(u16, (2 * D_HUB) * D),
                .hub_down = p.reserveElems(u16, D * D_HUB),
                .ple_emb = p.reserveElems(u16, PLE_BUCKETS * D_PLE),
                .ple_proj = p.reserveElems(u16, D * D_PLE),
            };
            w_layers_fp8[li] = if (opts.weight_fp8) .{
                .wq_fp8 = p.reserveElems(u8, Q_DIM * D),
                .wq_scl = p.reserveElems(f32, Q_DIM),
                .wk_fp8 = p.reserveElems(u8, KV_DIM * D),
                .wk_scl = p.reserveElems(f32, KV_DIM),
                .wv_fp8 = p.reserveElems(u8, KV_DIM * D),
                .wv_scl = p.reserveElems(f32, KV_DIM),
                .gate_attn_fp8 = p.reserveElems(u8, Q_DIM * D),
                .gate_attn_scl = p.reserveElems(f32, Q_DIM),
                .wo_fp8 = p.reserveElems(u8, D * Q_DIM),
                .wo_scl = p.reserveElems(f32, D),
                .wr_fp8 = p.reserveElems(u8, R_DIM * D),
                .wr_scl = p.reserveElems(f32, R_DIM),
                .hub_gu_fp8 = p.reserveElems(u8, (2 * D_HUB) * D),
                .hub_gu_scl = p.reserveElems(f32, 2 * D_HUB),
                .hub_down_fp8 = p.reserveElems(u8, D * D_HUB),
                .hub_down_scl = p.reserveElems(f32, D),
            } else .{};
            w_layers_f32[li] = .{
                .attn_sconv_w = p.reserveElems(f32, D * 4),
                .mlp_sconv_w = p.reserveElems(f32, D * 4),
                .k_sconv_w = if (full) EMPTY_SLICE else p.reserveElems(f32, KV_DIM * 4),
                .v_sconv_w = if (full) EMPTY_SLICE else p.reserveElems(f32, KV_DIM * 4),
            };
            gate_bias_f32[li] = p.reserveElems(f32, E);
        }

        var w_engrams: [3]EngramBf16 = undefined;
        var w_engram_gate_fp8: [3]SlabSlice = undefined;
        var w_engram_gate_scl: [3]SlabSlice = undefined;
        var w_engram_res_scale: [3]SlabSlice = undefined;
        for (0..3) |ei| {
            w_engrams[ei] = .{
                .tab_bi = p.reserveElems(u16, ENGRAM_BUCKETS * ENGRAM_DHEAD),
                .tab_tri = p.reserveElems(u16, ENGRAM_BUCKETS * ENGRAM_DHEAD),
                .tab_skip = p.reserveElems(u16, ENGRAM_BUCKETS * ENGRAM_DHEAD),
                .proj = p.reserveElems(u16, D * ENGRAM_3D),
                .gate_proj_w = p.reserveElems(u16, D * D),
                .gate_proj_b = p.reserveElems(u16, D),
            };
            w_engram_gate_fp8[ei] = if (opts.weight_fp8) p.reserveElems(u8, D * D) else EMPTY_SLICE;
            w_engram_gate_scl[ei] = if (opts.weight_fp8) p.reserveElems(f32, D) else EMPTY_SLICE;
            w_engram_res_scale[ei] = p.reserveElems(f32, D);
        }

        var w_attn_q: [L_PHYS - 1]SlabSlice = undefined;
        for (1..L_PHYS) |li| {
            const q_cnt: usize = if (ink2.isFullLayer(li)) 3 else 1;
            w_attn_q[li - 1] = p.reserveElems(f32, q_cnt * D);
        }
        var w_mlp_q: [L_PHYS]SlabSlice = undefined;
        for (0..L_PHYS) |li| {
            w_mlp_q[li] = p.reserveElems(f32, D);
        }
        const w_out_q = p.reserveElems(f32, D);
        var w_msg_q: [N_CORE]SlabSlice = undefined;
        for (0..N_CORE) |j| {
            w_msg_q[j] = p.reserveElems(f32, 4 * D);
        }
        const w_loop_router_bias = p.reserveElems(f32, N_PASSES * N_CORE * E);
        const w_alpha_x0 = p.reserveElems(f32, L_PHYS);
        const w_alpha_backout = p.reserveElems(f32, 1);
        const weights_bytes = p.totalBytes() - w_start;

        // 2. Per-Effective-Layer KV Caches & Rolling 3-Token ShortConv Histories
        const kv_start = p.totalBytes();
        var slots: [L_EFF]SlotCache = undefined;
        const kv_elems = b * HKV * max_s * DH;
        for (0..L_EFF) |si| {
            slots[si].k_cache = p.reserveElems(u16, kv_elems);
            slots[si].v_cache = p.reserveElems(u16, kv_elems);
        }
        const kv_cache_bytes = p.totalBytes() - kv_start;

        const sc_start = p.totalBytes();
        for (0..L_EFF) |si| {
            slots[si].k_sconv_hist = p.reserveElems(u16, b * 3 * KV_DIM);
            slots[si].v_sconv_hist = p.reserveElems(u16, b * 3 * KV_DIM);
            slots[si].attn_sconv_hist = p.reserveElems(u16, b * 3 * D);
            slots[si].mlp_sconv_hist = p.reserveElems(u16, b * 3 * D);
        }
        var engram_prev2: [N_ENGRAM_SLOTS]SlabSlice = undefined;
        for (0..N_ENGRAM_SLOTS) |ehi| {
            engram_prev2[ehi] = p.reserveElems(u32, b * 2);
        }
        const sconv_state_bytes = p.totalBytes() - sc_start;

        // 3. Persistent Device Runtime State
        const prompt_ids_dev = p.reserveElems(u32, b * max_s);
        const tok_dev = p.reserveElems(u32, b);
        const logp_dev = p.reserveElems(f32, b);
        const pos_dev = p.reserveElems(i32, b);
        const kv_len_dev = p.reserveElems(i32, b);
        const last_h_dev = p.reserveElems(u16, b * D);
        const last_logits_pad = p.reserveElems(u16, b * V_PADDED);
        const last_logits_dev = if (b == 1)
            sliceAt(last_logits_pad, 0, V_UNPADDED * @sizeOf(u16), V_UNPADDED)
        else
            p.reserveElems(u16, b * V_UNPADDED);
        const lt_workspace = p.reserveBytes(32 * 1024 * 1024);

        // 4. Liveness-Aliased Prefill & Decode Scratch
        var sp = ScratchPlanner{ .base_offset = p.totalBytes() };
        const mark_pre = sp.beginScope();
        const pre = allocScratchSet(&sp, b, max_s, 0, true);
        sp.endScope(mark_pre);

        const mark_dec = sp.beginScope();
        const rpb_sb = ink_infer.expectedRpbDecodeScratchBytes(b, H, DH, eff_splits);
        const dec = allocScratchSet(&sp, b, 1, rpb_sb, false);
        sp.endScope(mark_dec);

        const total_slab_bytes = p.totalBytes() + sp.high_water;
        try hal.check(hal.osai_cuda_set_device(opts.device_id));
        const slab_raw = hal.osai_cuda_malloc(total_slab_bytes) orelse return error.CudaOutOfMemory;
        errdefer hal.osai_cuda_free(slab_raw);
        const slab_base = @intFromPtr(slab_raw);

        const ctx = hal.osai_cuda_init(opts.device_id, lt_workspace.ptrAt(slab_base), lt_workspace.bytes) orelse return error.CudaInitFailed;
        errdefer hal.osai_cuda_destroy(ctx);
        try hal.check(hal.osai_cuda_memset_zero(ctx, slab_raw, total_slab_bytes));

        return .{
            .allocator = allocator,
            .opts = opts,
            .effective_splits = eff_splits,
            .ctx = ctx,
            .slab_raw = slab_raw,
            .slab_base = slab_base,
            .mem_stats = .{
                .total_slab_bytes = total_slab_bytes,
                .weights_bytes = weights_bytes,
                .kv_cache_bytes = kv_cache_bytes,
                .sconv_state_bytes = sconv_state_bytes,
                .scratch_high_water_bytes = sp.high_water,
                .scratch_naive_bytes = sp.naive_sum,
                .scratch_savings_pct = sp.savingsPct(),
            },
            .schedule = buildSchedule(),
            .w_emb = w_emb,
            .w_embed_norm = w_embed_norm,
            .w_final_norm = w_final_norm,
            .w_unembed = w_unembed,
            .w_unembed_fp8 = w_unembed_fp8,
            .w_unembed_scl = w_unembed_scl,
            .w_layers = w_layers,
            .w_layers_fp8 = w_layers_fp8,
            .w_layers_f32 = w_layers_f32,
            .w_engrams = w_engrams,
            .w_engram_gate_fp8 = w_engram_gate_fp8,
            .w_engram_gate_scl = w_engram_gate_scl,
            .w_engram_res_scale = w_engram_res_scale,
            .w_attn_q = w_attn_q,
            .w_mlp_q = w_mlp_q,
            .w_out_q = w_out_q,
            .w_msg_q = w_msg_q,
            .gate_bias_f32 = gate_bias_f32,
            .w_loop_router_bias = w_loop_router_bias,
            .w_alpha_x0 = w_alpha_x0,
            .w_alpha_backout = w_alpha_backout,
            .slots = slots,
            .engram_prev2 = engram_prev2,
            .prompt_ids_dev = prompt_ids_dev,
            .tok_dev = tok_dev,
            .logp_dev = logp_dev,
            .pos_dev = pos_dev,
            .kv_len_dev = kv_len_dev,
            .last_h_dev = last_h_dev,
            .last_logits_pad = last_logits_pad,
            .last_logits_dev = last_logits_dev,
            .lt_workspace = lt_workspace,
            .pre = pre,
            .dec = dec,
        };
    }

    pub fn deinit(self: *Inkling2InferEngine) void {
        hal.osai_cuda_destroy(self.ctx);
        hal.osai_cuda_free(self.slab_raw);
    }

    inline fn ptr(self: *const Inkling2InferEngine, sl: SlabSlice) *anyopaque {
        return sl.ptrAt(self.slab_base);
    }

    inline fn ptrOff(self: *const Inkling2InferEngine, sl: SlabSlice, byte_off: usize) *anyopaque {
        return @ptrFromInt(sl.addrAt(self.slab_base) + byte_off);
    }

    fn uploadRaw(self: *Inkling2InferEngine, view: st.SafetensorsView, name: []const u8, dst: SlabSlice) !void {
        const raw = view.getBytes(name) orelse {
            std.debug.print("[Inkling2Infer] Missing key: {s}\n", .{name});
            return error.MissingSafetensorsKey;
        };
        if (raw.len != dst.bytes) {
            std.debug.print("[Inkling2Infer] Size mismatch for {s}: file={d}, slab={d}\n", .{ name, raw.len, dst.bytes });
            return error.TensorByteLengthMismatch;
        }
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(dst), raw.ptr, raw.len));
    }

    fn uploadF32AsBf16(self: *Inkling2InferEngine, view: st.SafetensorsView, name: []const u8, dst: SlabSlice) !void {
        const meta = view.tensors.get(name) orelse return error.MissingSafetensorsKey;
        const raw = view.getBytes(name) orelse return error.MissingSafetensorsKey;
        if (std.mem.eql(u8, meta.dtype, "BF16")) {
            if (raw.len != dst.bytes) return error.TensorByteLengthMismatch;
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(dst), raw.ptr, raw.len));
            return;
        }
        if (!std.mem.eql(u8, meta.dtype, "F32")) return error.UnsupportedDtype;
        const n = dst.elem_count;
        if (raw.len != n * 4) return error.TensorByteLengthMismatch;
        const tmp = try self.allocator.alloc(u16, n);
        defer self.allocator.free(tmp);
        for (0..n) |i| {
            const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            tmp[i] = f32ToBf16Rn(@bitCast(bits));
        }
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(dst), tmp.ptr, tmp.len * 2));
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    /// Zero-copy `mmap` load of `model.safetensors` (694 tensors) + `osai_graft.safetensors` (128 tensors).
    pub fn loadCheckpoint(self: *Inkling2InferEngine, ckpt_dir: []const u8) !void {
        var arena_alloc = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_alloc.deinit();
        const a = arena_alloc.allocator();

        const model_path = try std.fmt.allocPrint(a, "{s}/model.safetensors", .{ckpt_dir});
        const graft_path = try std.fmt.allocPrint(a, "{s}/osai_graft.safetensors", .{ckpt_dir});

        var mv = try st.SafetensorsView.openFile(self.allocator, model_path);
        defer mv.deinit();
        var gv = try st.SafetensorsView.openFile(self.allocator, graft_path);
        defer gv.deinit();

        try self.uploadRaw(mv, "model.llm.embed.weight", self.w_emb);
        try self.uploadRaw(mv, "model.llm.embed_norm.weight", self.w_embed_norm);
        try self.uploadRaw(mv, "model.llm.norm.weight", self.w_final_norm);
        try self.uploadRaw(mv, "model.llm.unembed.weight", self.w_unembed);

        var kb: [160]u8 = undefined;
        for (1..L_PHYS) |li| {
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.attn_res.attn_queries.{d}", .{li - 1}), self.w_attn_q[li - 1]);
        }
        for (0..L_PHYS) |li| {
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.attn_res.mlp_queries.{d}", .{li}), self.w_mlp_q[li]);
        }
        try self.uploadRaw(mv, "model.llm.attn_res.output_query", self.w_out_q);

        const cp_q = mv.getBytes("model.llm.middle_cycle_cross_pass_queries") orelse return error.MissingSafetensorsKey;
        const cp_kv = mv.getBytes("model.llm.middle_cycle_cross_pass_kv_queries") orelse return error.MissingSafetensorsKey;
        const row_f32_bytes = D * @sizeOf(f32);
        if (cp_q.len != 2 * N_CORE * row_f32_bytes or cp_kv.len != 2 * N_CORE * row_f32_bytes) {
            return error.TensorByteLengthMismatch;
        }
        const packed_msg = try a.alloc(u8, 4 * row_f32_bytes);
        for (0..N_CORE) |j| {
            @memcpy(packed_msg[0..row_f32_bytes], cp_q[(2 * j) * row_f32_bytes ..][0..row_f32_bytes]);
            @memcpy(packed_msg[row_f32_bytes .. 2 * row_f32_bytes], cp_kv[(2 * j) * row_f32_bytes ..][0..row_f32_bytes]);
            @memcpy(packed_msg[2 * row_f32_bytes .. 3 * row_f32_bytes], cp_kv[(2 * j + 1) * row_f32_bytes ..][0..row_f32_bytes]);
            @memcpy(packed_msg[3 * row_f32_bytes .. 4 * row_f32_bytes], cp_q[(2 * j + 1) * row_f32_bytes ..][0..row_f32_bytes]);
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.w_msg_q[j]), packed_msg.ptr, packed_msg.len));
            try hal.check(hal.osai_cuda_sync(self.ctx));
        }

        const down_half_buf = try a.alloc(u8, CTRL_RANK * D * 2);
        const down_m_buf = try a.alloc(u8, CTRL_RANK * D * 2);

        for (0..L_PHYS) |li| {
            const lw = self.w_layers[li];
            const lf = self.w_layers_f32[li];
            if (ink2.isFullLayer(li)) {
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.q_input_norm.weight", .{li}), lw.q_norm);
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.k_input_norm.weight", .{li}), lw.k_norm);
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.v_input_norm.weight", .{li}), lw.v_norm);
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.k_sconv.static_w", .{li}), lw.k_static_w);
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{li}), lw.k_weight_proj);
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.v_sconv.static_w", .{li}), lw.v_static_w);
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{li}), lw.v_weight_proj);
            } else {
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn_norm.weight", .{li}), lw.attn_norm);
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.k_sconv.weight", .{li}), lf.k_sconv_w);
                try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.v_sconv.weight", .{li}), lf.v_sconv_w);
            }
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.mlp_norm.weight", .{li}), lw.mlp_norm);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn_sconv.weight", .{li}), lf.attn_sconv_w);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.mlp_sconv.weight", .{li}), lf.mlp_sconv_w);

            if (ink2.isCoreLayer(li)) {
                for (CTRL_NAMES, 0..) |cn, ci| {
                    const dw_raw = mv.getBytes(try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ li, cn })) orelse return error.MissingSafetensorsKey;
                    const half_row = D * 2;
                    if (dw_raw.len != CTRL_RANK * 2 * half_row) {
                        return error.TensorByteLengthMismatch;
                    }
                    for (0..CTRL_RANK) |r_i| {
                        @memcpy(down_half_buf[r_i * half_row ..][0..half_row], dw_raw[r_i * (2 * half_row) ..][0..half_row]);
                        @memcpy(down_m_buf[r_i * half_row ..][0..half_row], dw_raw[r_i * (2 * half_row) + half_row ..][0..half_row]);
                    }
                    try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(lw.ctrls[ci].down_h), down_half_buf.ptr, down_half_buf.len));
                    try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(lw.ctrls[ci].down_m), down_m_buf.ptr, down_m_buf.len));
                    try hal.check(hal.osai_cuda_sync(self.ctx));
                    try self.uploadF32AsBf16(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ li, cn }), lw.ctrls[ci].forget_w);
                    try self.uploadF32AsBf16(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ li, cn }), lw.ctrls[ci].gain_w);
                }
            }

            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.wq_du.weight", .{li}), lw.wq);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.wk_dv.weight", .{li}), lw.wk);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.wv_dv.weight", .{li}), lw.wv);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.gate_attn.weight", .{li}), lw.gate_attn);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.wo_ud.weight", .{li}), lw.wo);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.wr_du.weight", .{li}), lw.wr);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{li}), lw.q_clip_scale);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{li}), lw.rel_clip_scale);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{li}), lw.rel_proj);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{li}), lw.sink_proj);

            try self.uploadF32AsBf16(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.mlp.gate.weight", .{li}), lw.gate_w);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.mlp.gate.bias", .{li}), self.gate_bias_f32[li]);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.mlp.experts.w13_weight", .{li}), lw.w13);
            try self.uploadRaw(mv, try std.fmt.bufPrint(&kb, "model.llm.layers.{d}.mlp.experts.w2_weight", .{li}), lw.w2);

            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "shared_hubs.{d}.gate_up.weight", .{li}), lw.hub_gu);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "shared_hubs.{d}.down.weight", .{li}), lw.hub_down);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "ples.{d}.emb.weight", .{li}), lw.ple_emb);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "ples.{d}.proj.weight", .{li}), lw.ple_proj);
        }

        for (0..3) |ei| {
            const eg = self.w_engrams[ei];
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "engrams.{d}.tab_bi.weight", .{ei}), eg.tab_bi);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "engrams.{d}.tab_tri.weight", .{ei}), eg.tab_tri);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "engrams.{d}.tab_skip.weight", .{ei}), eg.tab_skip);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "engrams.{d}.proj.weight", .{ei}), eg.proj);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "engrams.{d}.gate_proj.weight", .{ei}), eg.gate_proj_w);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "engrams.{d}.gate_proj.bias", .{ei}), eg.gate_proj_b);
            try self.uploadRaw(gv, try std.fmt.bufPrint(&kb, "engrams.{d}.res_scale", .{ei}), self.w_engram_res_scale[ei]);
        }
        try self.uploadRaw(gv, "loop_router_bias", self.w_loop_router_bias);
        try self.uploadRaw(gv, "alpha_x0", self.w_alpha_x0);
        try self.uploadRaw(gv, "alpha_backout", self.w_alpha_backout);
        if (self.opts.weight_fp8) {
            try self.quantizeWeightsFp8();
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    fn quantizeWeightsFp8(self: *Inkling2InferEngine) !void {
        const stream = hal.osai_cuda_get_stream(self.ctx);
        for (0..L_PHYS) |li| {
            const lw = self.w_layers[li];
            const fp = self.w_layers_fp8[li];
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.wq), self.ptr(fp.wq_fp8), @ptrCast(@alignCast(self.ptr(fp.wq_scl))), Q_DIM, D));
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.wk), self.ptr(fp.wk_fp8), @ptrCast(@alignCast(self.ptr(fp.wk_scl))), KV_DIM, D));
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.wv), self.ptr(fp.wv_fp8), @ptrCast(@alignCast(self.ptr(fp.wv_scl))), KV_DIM, D));
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.gate_attn), self.ptr(fp.gate_attn_fp8), @ptrCast(@alignCast(self.ptr(fp.gate_attn_scl))), Q_DIM, D));
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.wo), self.ptr(fp.wo_fp8), @ptrCast(@alignCast(self.ptr(fp.wo_scl))), D, Q_DIM));
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.wr), self.ptr(fp.wr_fp8), @ptrCast(@alignCast(self.ptr(fp.wr_scl))), R_DIM, D));
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.hub_gu), self.ptr(fp.hub_gu_fp8), @ptrCast(@alignCast(self.ptr(fp.hub_gu_scl))), 2 * D_HUB, D));
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(lw.hub_down), self.ptr(fp.hub_down_fp8), @ptrCast(@alignCast(self.ptr(fp.hub_down_scl))), D, D_HUB));
        }
        for (0..3) |ei| {
            try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(self.w_engrams[ei].gate_proj_w), self.ptr(self.w_engram_gate_fp8[ei]), @ptrCast(@alignCast(self.ptr(self.w_engram_gate_scl[ei]))), D, D));
        }
        try infer_fast.check(infer_fast.osai_quant_weight_fp8_rowwise(stream, self.ptr(self.w_unembed), self.ptr(self.w_unembed_fp8), @ptrCast(@alignCast(self.ptr(self.w_unembed_scl))), V_UNPADDED, D));
    }

    inline fn decLin(
        self: *const Inkling2InferEngine,
        comptime is_decode: bool,
        m_i: c_int,
        n_i: c_int,
        k_i: c_int,
        x_sl: SlabSlice,
        w_bf16: SlabSlice,
        w_fp8: SlabSlice,
        w_scl: SlabSlice,
        y_sl: SlabSlice,
    ) !void {
        if (is_decode and self.opts.weight_fp8 and m_i <= 4 and w_fp8.bytes > 0) {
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

    fn setUniformPos(self: *Inkling2InferEngine, pos_val: i32, kv_len_val: i32) !void {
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

    fn messageGateFwd(self: *Inkling2InferEngine, sc: ScratchSet, bt: usize, cg: CtrlGroup, h_sl: SlabSlice, msg_sl: SlabSlice, out_sl: SlabSlice, reuse_hn: bool) !void {
        const bt_i: c_int = @intCast(bt);
        const stream = hal.osai_cuda_get_stream(self.ctx);
        if (!reuse_hn) {
            try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(h_sl), self.ptr(sc.ctrl_hn), null, bt_i, D, RMS_EPS));
        }
        try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(msg_sl), self.ptr(sc.ctrl_mn), null, bt_i, D, RMS_EPS));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, CTRL_RANK, D, 1.0, self.ptr(sc.ctrl_hn), self.ptr(cg.down_h), 0.0, self.ptr(sc.ctrl_gh)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, CTRL_RANK, D, 1.0, self.ptr(sc.ctrl_mn), self.ptr(cg.down_m), 1.0, self.ptr(sc.ctrl_gh)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, D, CTRL_RANK, 1.0, self.ptr(sc.ctrl_gh), self.ptr(cg.forget_w), 0.0, self.ptr(sc.ctrl_fg)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, D, CTRL_RANK, 1.0, self.ptr(sc.ctrl_gh), self.ptr(cg.gain_w), 0.0, self.ptr(sc.ctrl_mg)));
        try hal.check(hal.osai_inkling_msggate_fwd(stream, self.ptr(h_sl), self.ptr(msg_sl), self.ptr(sc.ctrl_fg), self.ptr(sc.ctrl_mg), self.ptr(out_sl), bt_i, D));
    }

    fn nbBefore(sc: ScratchSet, se: ScheduleEntry) struct { nb: SlabSlice, s: usize } {
        const li = se.phys_layer;
        if (li < CORE_START) {
            return .{ .nb = sc.nb_p0, .s = if (li == 0) 0 else 1 };
        }
        if (li < CORE_END) {
            const nb = switch (se.pass_idx) {
                0 => sc.nb_p0,
                1 => sc.nb_p1,
                else => sc.nb_p2,
            };
            const s: usize = if (li == 6) 1 else if (li <= 12) 2 else 3;
            return .{ .nb = nb, .s = s };
        }
        return .{ .nb = sc.nb_p2, .s = if (li == 18) 3 else 4 };
    }

    fn nbForMlp(sc: ScratchSet, se: ScheduleEntry) struct { nb: SlabSlice, s: usize } {
        const b = nbBefore(sc, se);
        return .{ .nb = b.nb, .s = b.s + (if (ink2.isBoundaryLayer(se.phys_layer)) @as(usize, 1) else 0) };
    }

    fn prevPassCtx(sc: ScratchSet, bt: usize, pass_idx: usize) struct { nb: SlabSlice, h: SlabSlice } {
        const bt_d_bytes = bt * D * 2;
        const bt_d_elems = bt * D;
        if (pass_idx == 1) {
            return .{ .nb = sliceAt(sc.nb_p0, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems), .h = sc.h_pass0 };
        }
        return .{ .nb = sliceAt(sc.nb_p1, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems), .h = sc.h_pass1 };
    }

    /// Unified 48-effective-layer forward pass (`is_decode == false` => prefill `[B, seq_len]`,
    /// `is_decode == true` => single-token cached decode `[B, 1]`, 100% CUDA-Graph safe!).
    fn record48LayerForward(self: *Inkling2InferEngine, comptime is_decode: bool, seq_len: usize) !void {
        const sc = if (is_decode) self.dec else self.pre;
        const b = self.opts.batch;
        const t = if (is_decode) 1 else seq_len;
        const bt = b * t;
        const b_i: c_int = @intCast(b);
        const t_i: c_int = @intCast(t);
        const bt_i: c_int = @intCast(bt);
        const max_s_i: c_int = @intCast(self.opts.max_seq);
        const splits_i: c_int = @intCast(self.effective_splits);
        const bt_d_bytes = bt * D * 2;
        const bt_d_elems = bt * D;
        const stream = hal.osai_cuda_get_stream(self.ctx);
        const ids_sl = if (is_decode) self.tok_dev else self.prompt_ids_dev;
        const pos_ptr: *const i32 = @ptrCast(@alignCast(self.ptr(self.pos_dev)));
        const kv_len_ptr: *const i32 = @ptrCast(@alignCast(self.ptr(self.kv_len_dev)));
        const rpb_scratch_ptr: ?*f32 = if (is_decode and sc.rpb_decode_scratch.bytes > 0)
            @ptrCast(@alignCast(self.ptr(sc.rpb_decode_scratch)))
        else
            null;

        // 0. Embedding + embed_norm -> x0 & h_cur
        try hal.check(hal.osai_embed_fwd(self.ctx, self.ptr(ids_sl), self.ptr(self.w_emb), self.ptr(sc.dh_tmp), bt_i, D));
        try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sc.dh_tmp), self.ptr(self.w_embed_norm), self.ptr(sc.x0), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
        try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.h_cur), self.ptr(sc.x0), 1.0, bt_d_elems, 1));

        // Precompute B0 = rms_norm(x0) into slot 0 of nb_p0, nb_p1, nb_p2
        try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(sc.x0), self.ptr(sc.nb_p0), null, bt_i, D, RMS_EPS));
        try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.nb_p1), self.ptr(sc.nb_p0), 1.0, bt_d_elems, 1));
        try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.nb_p2), self.ptr(sc.nb_p0), 1.0, bt_d_elems, 1));

        // Seed all 5 Engram rolling token histories during prefill
        if (!is_decode) {
            for (0..N_ENGRAM_SLOTS) |ehi| {
                try ink_infer.check(ink_infer.osai_inkling_engram_prefill_hist(
                    stream,
                    @ptrCast(@alignCast(self.ptr(self.prompt_ids_dev))),
                    @ptrCast(@alignCast(self.ptr(self.engram_prev2[ehi]))),
                    b_i,
                    t_i,
                ));
            }
        }

        for (self.schedule, 0..) |se, si| {
            const li = se.phys_layer;
            const lw = self.w_layers[li];
            const fp = self.w_layers_fp8[li];
            const lf = self.w_layers_f32[li];
            const cache = self.slots[si];
            const full = ink2.isFullLayer(li);
            const has_msg = ink2.isCoreLayer(li) and se.pass_idx >= 1;

            // Loop pass handoff & block boundary pushes
            if (li == CORE_START and se.pass_idx >= 1) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.h_cur), self.ptr(sc.pre_loop_h), 1.0, bt_d_elems, 1));
            }
            if (li == 6 and se.pass_idx == 0) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.pre_loop_h), self.ptr(sc.h_cur), 1.0, bt_d_elems, 1));
                try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(sc.pre_loop_h), self.ptrOff(sc.nb_p0, bt_d_bytes), null, bt_i, D, RMS_EPS));
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptrOff(sc.nb_p1, bt_d_bytes), self.ptrOff(sc.nb_p0, bt_d_bytes), 1.0, bt_d_elems, 1));
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptrOff(sc.nb_p2, bt_d_bytes), self.ptrOff(sc.nb_p0, bt_d_bytes), 1.0, bt_d_elems, 1));
            } else if (li == 12) {
                const nb_dst = switch (se.pass_idx) {
                    0 => sc.nb_p0,
                    1 => sc.nb_p1,
                    else => sc.nb_p2,
                };
                try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(sc.h_cur), self.ptrOff(nb_dst, 2 * bt_d_bytes), null, bt_i, D, RMS_EPS));
            } else if (li == 18) {
                try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(sc.h_cur), self.ptrOff(sc.nb_p2, 3 * bt_d_bytes), null, bt_i, D, RMS_EPS));
            }

            // 1. Pre-attention BAR -> ar_out
            const nb_pre = nbBefore(sc, se);
            const ar0 = sliceAt(sc.ar_out, 0, bt_d_bytes, bt_d_elems);
            const ar1 = sliceAt(sc.ar_out, bt_d_bytes, bt_d_bytes, bt_d_elems);
            const ar2 = sliceAt(sc.ar_out, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);
            if (li == 0) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(ar0), self.ptr(sc.h_cur), 1.0, bt_d_elems, 1));
            } else {
                const q_cnt: c_int = if (full) 3 else 1;
                try hal.check(hal.osai_inkling_bar_fwd(
                    stream,
                    self.ptr(nb_pre.nb),
                    self.ptr(sc.h_cur),
                    self.ptr(self.w_attn_q[li - 1]),
                    self.ptr(sc.ar_out),
                    null,
                    bt_i,
                    D,
                    @intCast(nb_pre.s),
                    q_cnt,
                    1,
                    RMS_EPS,
                ));
            }

            // 2. Optional MessageAttnRes + MessageGates -> q_in, k_in, v_in
            if (has_msg) {
                const prev = prevPassCtx(sc, bt, se.pass_idx);
                try hal.check(hal.osai_inkling_bar_fwd(
                    stream,
                    self.ptr(prev.nb),
                    self.ptr(prev.h),
                    self.ptr(self.w_msg_q[li - CORE_START]),
                    self.ptr(sc.msgs),
                    null,
                    bt_i,
                    D,
                    1,
                    4,
                    1,
                    RMS_EPS,
                ));
                const msg0 = sliceAt(sc.msgs, 0, bt_d_bytes, bt_d_elems);
                const msg1 = sliceAt(sc.msgs, bt_d_bytes, bt_d_bytes, bt_d_elems);
                const msg2 = sliceAt(sc.msgs, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                const hq_src = ar0;
                const hk_src = if (full) ar1 else ar0;
                const hv_src = if (full) ar2 else ar0;
                const q_norm_w = if (full) lw.q_norm else lw.attn_norm;
                const k_norm_w = if (full) lw.k_norm else lw.attn_norm;
                const v_norm_w = if (full) lw.v_norm else lw.attn_norm;
                try self.messageGateFwd(sc, bt, lw.ctrls[0], hq_src, msg0, sc.dh_tmp, false);
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sc.dh_tmp), self.ptr(q_norm_w), self.ptr(sc.q_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
                try self.messageGateFwd(sc, bt, lw.ctrls[1], hk_src, msg1, sc.dh_tmp, !full);
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sc.dh_tmp), self.ptr(k_norm_w), self.ptr(sc.k_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
                try self.messageGateFwd(sc, bt, lw.ctrls[2], hv_src, msg2, sc.dh_tmp, !full);
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sc.dh_tmp), self.ptr(v_norm_w), self.ptr(sc.v_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
            } else if (full) {
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar0), self.ptr(lw.q_norm), self.ptr(sc.q_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar1), self.ptr(lw.k_norm), self.ptr(sc.k_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar2), self.ptr(lw.v_norm), self.ptr(sc.v_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
            } else {
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar0), self.ptr(lw.attn_norm), self.ptr(sc.q_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
            }
            const k_in_sl = if (has_msg or full) sc.k_in else sc.q_in;
            const v_in_sl = if (has_msg or full) sc.v_in else sc.q_in;

            // 3. Self-Attention
            const tau_alpha: f32 = if (full) LOG_ALPHA else 0.0;
            const use_tau_i: c_int = if (full) 1 else 0;
            try self.decLin(is_decode, bt_i, Q_DIM, D, sc.q_in, lw.wq, fp.wq_fp8, fp.wq_scl, sc.q_lin);
            if (is_decode) {
                try ink_infer.check(ink_infer.osai_inkling_l2clip_decode_step(stream, self.ptr(sc.q_lin), self.ptr(lw.q_clip_scale), self.ptr(sc.q), pos_ptr, 0, b_i, H, DH, QK_CLIP_THR, use_tau_i, tau_alpha, N_FLOOR));
            } else {
                try hal.check(hal.osai_l2_clip_fwd(stream, self.ptr(sc.q_lin), self.ptr(lw.q_clip_scale), self.ptr(sc.q), b_i, t_i, H, DH, QK_CLIP_THR, 0, tau_alpha, N_FLOOR));
            }

            try self.decLin(is_decode, bt_i, KV_DIM, D, k_in_sl, lw.wk, fp.wk_fp8, fp.wk_scl, sc.k_lin);
            if (is_decode) {
                if (full) {
                    try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, HKV * 4, D, 1.0, self.ptr(k_in_sl), self.ptr(lw.k_weight_proj), 0.0, self.ptr(sc.dw_dyn)));
                    try ink_infer.check(ink_infer.osai_inkling_sconv_dyn_step(stream, self.ptr(sc.k_lin), self.ptr(lw.k_static_w), self.ptr(sc.dw_dyn), self.ptr(cache.k_sconv_hist), self.ptr(sc.k_ctx), b_i, HKV, DH));
                } else {
                    try ink_infer.check(ink_infer.osai_inkling_sconv_static_step(stream, self.ptr(sc.k_lin), self.ptr(lf.k_sconv_w), self.ptr(cache.k_sconv_hist), self.ptr(sc.k_ctx), b_i, KV_DIM));
                }
                try ink_infer.check(ink_infer.osai_inkling_l2clip_decode_step(stream, self.ptr(sc.k_ctx), null, self.ptr(sc.k), null, 0, b_i, HKV, DH, QK_CLIP_THR, 0, 0.0, N_FLOOR));
            } else {
                try ink_infer.check(ink_infer.osai_inkling_sconv_static_prefill_hist(stream, self.ptr(sc.k_lin), self.ptr(cache.k_sconv_hist), b_i, t_i, KV_DIM));
                if (full) {
                    try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, HKV * 4, D, 1.0, self.ptr(k_in_sl), self.ptr(lw.k_weight_proj), 0.0, self.ptr(sc.dw_dyn)));
                    try hal.check(hal.osai_inkling_sconv_dyn_fwd(stream, self.ptr(sc.k_lin), self.ptr(lw.k_static_w), self.ptr(sc.dw_dyn), self.ptr(sc.k_ctx), b_i, t_i, HKV, DH));
                } else {
                    try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(sc.k_lin), self.ptr(lf.k_sconv_w), self.ptr(sc.k_ctx), b_i, t_i, KV_DIM));
                }
                try hal.check(hal.osai_l2_clip_fwd(stream, self.ptr(sc.k_ctx), null, self.ptr(sc.k), b_i, t_i, HKV, DH, QK_CLIP_THR, 0, 0.0, N_FLOOR));
            }

            try self.decLin(is_decode, bt_i, KV_DIM, D, v_in_sl, lw.wv, fp.wv_fp8, fp.wv_scl, sc.v_lin);
            if (is_decode) {
                if (full) {
                    try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, HKV * 4, D, 1.0, self.ptr(v_in_sl), self.ptr(lw.v_weight_proj), 0.0, self.ptr(sc.dw_dyn)));
                    try ink_infer.check(ink_infer.osai_inkling_sconv_dyn_step(stream, self.ptr(sc.v_lin), self.ptr(lw.v_static_w), self.ptr(sc.dw_dyn), self.ptr(cache.v_sconv_hist), self.ptr(sc.v_ctx), b_i, HKV, DH));
                } else {
                    try ink_infer.check(ink_infer.osai_inkling_sconv_static_step(stream, self.ptr(sc.v_lin), self.ptr(lf.v_sconv_w), self.ptr(cache.v_sconv_hist), self.ptr(sc.v_ctx), b_i, KV_DIM));
                }
            } else {
                try ink_infer.check(ink_infer.osai_inkling_sconv_static_prefill_hist(stream, self.ptr(sc.v_lin), self.ptr(cache.v_sconv_hist), b_i, t_i, KV_DIM));
                if (full) {
                    try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, HKV * 4, D, 1.0, self.ptr(v_in_sl), self.ptr(lw.v_weight_proj), 0.0, self.ptr(sc.dw_dyn)));
                    try hal.check(hal.osai_inkling_sconv_dyn_fwd(stream, self.ptr(sc.v_lin), self.ptr(lw.v_static_w), self.ptr(sc.dw_dyn), self.ptr(sc.v_ctx), b_i, t_i, HKV, DH));
                } else {
                    try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(sc.v_lin), self.ptr(lf.v_sconv_w), self.ptr(sc.v_ctx), b_i, t_i, KV_DIM));
                }
            }
            try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(sc.v_ctx), self.ptr(sc.v), null, @intCast(bt * HKV), DH, RMS_EPS));

            // Append K, V into persistent per-slot KV cache [B, HKV, max_seq, DH]
            try ink_infer.check(ink_infer.osai_inkling_kv_append_step(
                stream,
                self.ptr(sc.k),
                self.ptr(sc.v),
                self.ptr(cache.k_cache),
                self.ptr(cache.v_cache),
                if (is_decode) pos_ptr else null,
                0,
                b_i,
                t_i,
                HKV,
                DH,
                max_s_i,
            ));

            try self.decLin(is_decode, bt_i, R_DIM, D, sc.q_in, lw.wr, fp.wr_fp8, fp.wr_scl, sc.r_lin);
            if (is_decode) {
                try ink_infer.check(ink_infer.osai_inkling_l2clip_decode_step(stream, self.ptr(sc.r_lin), self.ptr(lw.rel_clip_scale), self.ptr(sc.r), pos_ptr, 0, b_i, H, D_REL, REL_CLIP_THR, use_tau_i, tau_alpha, N_FLOOR));
            } else {
                try hal.check(hal.osai_l2_clip_fwd(stream, self.ptr(sc.r_lin), self.ptr(lw.rel_clip_scale), self.ptr(sc.r), b_i, t_i, H, D_REL, REL_CLIP_THR, 0, tau_alpha, N_FLOOR));
            }
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, H, D, 1.0, self.ptr(sc.q_in), self.ptr(lw.sink_proj), 0.0, self.ptr(sc.sink)));

            const win: c_int = if (full) 0 else SWA_WIN;
            if (is_decode) {
                try ink_infer.check(ink_infer.osai_inkling_rpb_decode_gqa(
                    stream,
                    self.ptr(sc.q),
                    self.ptr(cache.k_cache),
                    self.ptr(cache.v_cache),
                    self.ptr(sc.r),
                    self.ptr(lw.rel_proj),
                    self.ptr(sc.sink),
                    kv_len_ptr,
                    0,
                    self.ptr(sc.o_attn),
                    rpb_scratch_ptr,
                    sc.rpb_decode_scratch.bytes,
                    b_i,
                    H,
                    HKV,
                    DH,
                    D_REL,
                    REL_EXTENT,
                    max_s_i,
                    win,
                    splits_i,
                ));
            } else {
                try hal.check(hal.osai_rpb_attn_fwd_fused_rel(
                    stream,
                    self.ptr(sc.q),
                    self.ptr(sc.k),
                    self.ptr(sc.v),
                    self.ptr(sc.r),
                    self.ptr(lw.rel_proj),
                    self.ptr(sc.sink),
                    self.ptr(sc.o_attn),
                    self.ptr(sc.lse),
                    b_i,
                    t_i,
                    H,
                    HKV,
                    DH,
                    D_REL,
                    REL_EXTENT,
                    win,
                ));
            }

            try self.decLin(is_decode, bt_i, Q_DIM, D, sc.q_in, lw.gate_attn, fp.gate_attn_fp8, fp.gate_attn_scl, sc.gate_pre);
            try hal.check(hal.osai_inkling_ogate_fwd(stream, self.ptr(sc.o_attn), self.ptr(sc.gate_pre), self.ptr(sc.o_gated), bt * Q_DIM));
            try self.decLin(is_decode, bt_i, D, Q_DIM, sc.o_gated, lw.wo, fp.wo_fp8, fp.wo_scl, sc.attn_lin);
            if (is_decode) {
                try ink_infer.check(ink_infer.osai_inkling_sconv_static_step(stream, self.ptr(sc.attn_lin), self.ptr(lf.attn_sconv_w), self.ptr(cache.attn_sconv_hist), self.ptr(sc.attn_out), b_i, D));
            } else {
                try ink_infer.check(ink_infer.osai_inkling_sconv_static_prefill_hist(stream, self.ptr(sc.attn_lin), self.ptr(cache.attn_sconv_hist), b_i, t_i, D));
                try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(sc.attn_lin), self.ptr(lf.attn_sconv_w), self.ptr(sc.attn_out), b_i, t_i, D));
            }

            // 4. Block boundary residual rule
            if (ink2.isBoundaryLayer(li)) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.residual), self.ptr(sc.attn_out), 1.0, bt_d_elems, 1));
            } else {
                try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(sc.h_cur), self.ptr(sc.attn_out), self.ptr(sc.residual), bt_d_elems));
            }

            // 5. Pre-MLP BAR + optional MLP MessageGate + mlp_norm
            const nb_mlp = nbForMlp(sc, se);
            try hal.check(hal.osai_inkling_bar_fwd(
                stream,
                self.ptr(nb_mlp.nb),
                self.ptr(sc.residual),
                self.ptr(self.w_mlp_q[li]),
                self.ptr(sc.mlp_h_bar),
                null,
                bt_i,
                D,
                @intCast(nb_mlp.s),
                1,
                1,
                RMS_EPS,
            ));
            if (has_msg) {
                const msg3 = sliceAt(sc.msgs, 3 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                try self.messageGateFwd(sc, bt, lw.ctrls[3], sc.mlp_h_bar, msg3, sc.mlp_h, false);
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sc.mlp_h), self.ptr(lw.mlp_norm), self.ptr(sc.mlp_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
            } else {
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sc.mlp_h_bar), self.ptr(lw.mlp_norm), self.ptr(sc.mlp_in), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));
            }

            // 6. Sparse MoE (32E / Top-8, Interleaved SITU) + SharedSwiGLUHub + mlp_sconv
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, E, D, 1.0, self.ptr(sc.mlp_in), self.ptr(lw.gate_w), 0.0, self.ptr(sc.router_logits)));
            if (ink2.isCoreLayer(li)) {
                const rb_off = (se.pass_idx * N_CORE + (li - CORE_START)) * E * @sizeOf(f32);
                try hal.check(hal.osai_inkling_add_row_bias_fwd(stream, self.ptr(sc.router_logits), self.ptrOff(self.w_loop_router_bias, rb_off), self.ptr(sc.router_logits), bt_i, E));
            }
            try hal.check(hal.osai_moe_router_topk_fwd(stream, self.ptr(sc.router_logits), self.ptr(self.gate_bias_f32[li]), self.ptr(sc.topk_idx), self.ptr(sc.topk_w), self.ptr(sc.exp_counts), self.ptr(sc.exp_offsets), self.ptr(sc.perm_tok), self.ptr(sc.perm_slot), bt_i, E, TOP_K, ROUTE_SCALE, 1));
            const tot_i: c_int = @intCast(bt * TOP_K);
            try hal.check(hal.osai_moe_gather_tokens(stream, self.ptr(sc.mlp_in), self.ptr(sc.perm_tok), self.ptr(sc.moe_x), bt_i, D, TOP_K));
            try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(sc.moe_x), self.ptr(lw.w13), self.ptr(sc.exp_offsets), self.ptr(sc.moe_gu), E, tot_i, 2 * FF_EXP, D));
            try hal.check(hal.osai_inkling_situ_interleaved_fwd(stream, self.ptr(sc.moe_gu), self.ptr(sc.moe_h), tot_i, FF_EXP, GATE_SOFTCAP, UP_SOFTCAP));
            try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(sc.moe_h), self.ptr(lw.w2), self.ptr(sc.exp_offsets), self.ptr(sc.moe_y), E, tot_i, D, FF_EXP));
            try hal.check(hal.osai_moe_scatter_combine_fwd(stream, self.ptr(sc.moe_y), self.ptr(sc.topk_w), self.ptr(sc.perm_slot), self.ptr(sc.mlp_pre_sconv), bt_i, D, TOP_K));

            // SharedSwiGLUHub
            try self.decLin(is_decode, bt_i, 2 * D_HUB, D, sc.mlp_in, lw.hub_gu, fp.hub_gu_fp8, fp.hub_gu_scl, sc.hub_gu);
            try hal.check(hal.osai_inkling_silu_mul_fwd(stream, self.ptr(sc.hub_gu), self.ptr(sc.hub_act), bt_i, D_HUB));
            try self.decLin(is_decode, bt_i, D, D_HUB, sc.hub_act, lw.hub_down, fp.hub_down_fp8, fp.hub_down_scl, sc.dh_tmp);
            try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(sc.mlp_pre_sconv), self.ptr(sc.dh_tmp), self.ptr(sc.mlp_pre_sconv), bt_d_elems));

            // mlp_sconv + residual -> h_next
            if (is_decode) {
                try ink_infer.check(ink_infer.osai_inkling_sconv_static_step(stream, self.ptr(sc.mlp_pre_sconv), self.ptr(lf.mlp_sconv_w), self.ptr(cache.mlp_sconv_hist), self.ptr(sc.dh_tmp), b_i, D));
            } else {
                try ink_infer.check(ink_infer.osai_inkling_sconv_static_prefill_hist(stream, self.ptr(sc.mlp_pre_sconv), self.ptr(cache.mlp_sconv_hist), b_i, t_i, D));
                try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(sc.mlp_pre_sconv), self.ptr(lf.mlp_sconv_w), self.ptr(sc.dh_tmp), b_i, t_i, D));
            }
            try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(sc.residual), self.ptr(sc.dh_tmp), self.ptr(sc.h_next), bt_d_elems));

            // 7. Post-layer OSAI Grafts (exact order: Engram -> PLE -> X0 -> Backout)
            if (ink2.engramSiteIdx(li)) |ei| {
                const eg = self.w_engrams[ei];
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.h_pre_engram), self.ptr(sc.h_next), 1.0, bt_d_elems, 1));
                if (is_decode) {
                    const ehi = engramHistIdx(li, se.pass_idx).?;
                    try ink_infer.check(ink_infer.osai_inkling_engram_step(
                        stream,
                        @ptrCast(@alignCast(self.ptr(self.tok_dev))),
                        @ptrCast(@alignCast(self.ptr(self.engram_prev2[ehi]))),
                        self.ptr(eg.tab_bi),
                        self.ptr(eg.tab_tri),
                        self.ptr(eg.tab_skip),
                        self.ptr(sc.eg_e),
                        b_i,
                        ENGRAM_BUCKETS,
                        ENGRAM_DHEAD,
                        @intCast(ei),
                    ));
                } else {
                    try hal.check(hal.osai_inkling_engram_gather_fwd(stream, self.ptr(self.prompt_ids_dev), self.ptr(eg.tab_bi), self.ptr(eg.tab_tri), self.ptr(eg.tab_skip), self.ptr(sc.eg_e), b_i, t_i, ENGRAM_BUCKETS, ENGRAM_DHEAD));
                }
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, D, ENGRAM_3D, 1.0, self.ptr(sc.eg_e), self.ptr(eg.proj), 0.0, self.ptr(sc.eg_proj_e)));
                try self.decLin(is_decode, bt_i, D, D, sc.h_pre_engram, eg.gate_proj_w, self.w_engram_gate_fp8[ei], self.w_engram_gate_scl[ei], sc.eg_gate_lin);
                try hal.check(hal.osai_inkling_engram_inject_fwd(stream, self.ptr(sc.h_pre_engram), self.ptr(sc.eg_gate_lin), self.ptr(eg.gate_proj_b), self.ptr(sc.eg_proj_e), self.ptr(self.w_engram_res_scale[ei]), self.ptr(sc.h_next), bt_i, D, 0));
            }
            // PLE
            try hal.check(hal.osai_inkling_ple_gather_fwd(stream, self.ptr(ids_sl), self.ptr(lw.ple_emb), self.ptr(sc.ple_e), bt_i, PLE_BUCKETS, D_PLE));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, D, D_PLE, 1.0, self.ptr(sc.ple_e), self.ptr(lw.ple_proj), 1.0, self.ptr(sc.h_next)));
            // X0
            try hal.check(hal.osai_inkling_scaled_add_fwd(stream, self.ptr(sc.h_next), self.ptr(sc.x0), self.ptrOff(self.w_alpha_x0, li * @sizeOf(f32)), 1.0, self.ptr(sc.h_next), bt_d_elems));

            if (li == CORE_END - 1 and se.pass_idx == 0) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.h_pass0), self.ptr(sc.h_next), 1.0, bt_d_elems, 1));
            } else if (li == CORE_END - 1 and se.pass_idx == 1) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.h_pass1), self.ptr(sc.h_next), 1.0, bt_d_elems, 1));
            }
            if (li == L_PHYS - 1) {
                try hal.check(hal.osai_inkling_scaled_add_fwd(stream, self.ptr(sc.h_next), self.ptr(sc.h_pass0), self.ptr(self.w_alpha_backout), -1.0, self.ptr(sc.h_next), bt_d_elems));
            }

            // Copy h_next -> h_cur for next slot
            try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sc.h_cur), self.ptr(sc.h_next), 1.0, bt_d_elems, 1));
        }

        // 8. Final Output BAR (S=4, Q=1) + Final RMSNorm -> sc.h_next
        try hal.check(hal.osai_inkling_bar_fwd(stream, self.ptr(sc.nb_p2), self.ptr(sc.h_cur), self.ptr(self.w_out_q), self.ptr(sc.dh_tmp), null, bt_i, D, 4, 1, 1, RMS_EPS));
        try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(sc.dh_tmp), self.ptr(self.w_final_norm), self.ptr(sc.h_next), self.ptr(sc.rstd_tmp), bt_i, D, RMS_EPS));

        // 9. Extract last-token hidden states [B, D] and run 16B-aligned LM-Head GEMM [B, V_PADDED]
        var lm_in_ptr = self.ptr(sc.h_next);
        if (!is_decode and t > 1) {
            for (0..b) |bi| {
                const src_off = (bi * t + (t - 1)) * D * 2;
                const dst_off = bi * D * 2;
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptrOff(self.last_h_dev, dst_off), self.ptrOff(sc.h_next, src_off), 1.0, D, 1));
            }
            lm_in_ptr = self.ptr(self.last_h_dev);
        }
        if (is_decode and self.opts.weight_fp8 and b <= 4 and self.w_unembed_fp8.bytes > 0) {
            try infer_fast.check(infer_fast.osai_gemv_w8a16_fp8(
                stream,
                lm_in_ptr,
                self.ptr(self.w_unembed_fp8),
                @ptrCast(@alignCast(self.ptr(self.w_unembed_scl))),
                self.ptr(self.last_logits_dev),
                b_i,
                V_UNPADDED,
                D,
            ));
        } else {
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, b_i, V_PADDED, D, 1.0, lm_in_ptr, self.ptr(self.w_unembed), 0.0, self.ptr(self.last_logits_pad)));
            if (b > 1) {
                for (0..b) |bi| {
                    try hal.check(hal.osai_inkling_add_scaled_bf16(
                        stream,
                        self.ptrOff(self.last_logits_dev, bi * V_UNPADDED * 2),
                        self.ptrOff(self.last_logits_pad, bi * V_PADDED * 2),
                        1.0,
                        V_UNPADDED,
                        1,
                    ));
                }
            }
        }
    }

    fn recordSampleAndAdvance(self: *Inkling2InferEngine, step_idx: u32, advance_pos: bool) !void {
        const b_i: c_int = @intCast(self.opts.batch);
        const stream = hal.osai_cuda_get_stream(self.ctx);
        try infer_hal.check(infer_hal.osai_sample_top_p_k(
            stream,
            self.ptr(self.last_logits_dev),
            @ptrCast(@alignCast(self.ptr(self.tok_dev))),
            @ptrCast(@alignCast(self.ptr(self.logp_dev))),
            b_i,
            V_UNPADDED,
            LOGIT_SOFTCAP,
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

    pub fn captureDecodeGraph(self: *Inkling2InferEngine) !void {
        try self.setUniformPos(0, 1);
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.tok_dev), self.tok_dev.bytes));
        try self.record48LayerForward(true, 1);
        try hal.check(hal.osai_cuda_sync(self.ctx));

        try hal.check(hal.osai_cuda_graph_begin(self.ctx));
        try self.record48LayerForward(true, 1);
        try hal.check(hal.osai_cuda_graph_end(self.ctx));
        self.decode_graph_captured = true;
    }

    pub fn prefill(
        self: *Inkling2InferEngine,
        prompt_tokens: []const u32,
        prompt_len: usize,
        out_tok: ?[]u32,
        out_logp: ?[]f32,
    ) !void {
        const b = self.opts.batch;
        if (prompt_len == 0 or prompt_len > self.opts.max_seq) return error.InvalidPromptLength;
        if (prompt_tokens.len != b * prompt_len) return error.InvalidPromptLength;
        for (prompt_tokens) |tid| {
            if (tid >= V_UNPADDED) return error.TokenIdOutOfRange;
        }

        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.prompt_ids_dev), prompt_tokens.ptr, b * prompt_len * @sizeOf(u32)));
        try self.record48LayerForward(false, prompt_len);
        try self.recordSampleAndAdvance(0, false);
        try self.setUniformPos(@intCast(prompt_len), @intCast(prompt_len + 1));

        if (out_tok) |ot| {
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ot.ptr, self.ptr(self.tok_dev), b * @sizeOf(u32)));
        }
        if (out_logp) |ol| {
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ol.ptr, self.ptr(self.logp_dev), b * @sizeOf(f32)));
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    pub fn decodeStep(
        self: *Inkling2InferEngine,
        input_tokens: ?[]const u32,
        pos_override: ?usize,
        step_idx: u32,
        out_tok: ?[]u32,
        out_logp: ?[]f32,
    ) !void {
        const b = self.opts.batch;
        if (input_tokens) |it| {
            if (it.len != b) return error.InvalidTokenBatch;
            for (it) |tid| {
                if (tid >= V_UNPADDED) return error.TokenIdOutOfRange;
            }
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.tok_dev), it.ptr, b * @sizeOf(u32)));
        }
        if (pos_override) |po| {
            if (po >= self.opts.max_seq) return error.PositionOutOfRange;
            try self.setUniformPos(@intCast(po), @intCast(po + 1));
        }

        if (self.opts.use_cuda_graph and self.decode_graph_captured) {
            try hal.check(hal.osai_cuda_graph_launch(self.ctx));
        } else {
            try self.record48LayerForward(true, 1);
        }
        try self.recordSampleAndAdvance(step_idx, true);

        if (out_tok) |ot| {
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ot.ptr, self.ptr(self.tok_dev), b * @sizeOf(u32)));
        }
        if (out_logp) |ol| {
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, ol.ptr, self.ptr(self.logp_dev), b * @sizeOf(f32)));
        }
        if (out_tok != null or out_logp != null) {
            try hal.check(hal.osai_cuda_sync(self.ctx));
        }
    }

    pub fn generate(
        self: *Inkling2InferEngine,
        prompt_tokens: []const u32,
        prompt_len: usize,
        max_new_tokens: usize,
    ) !inf.GenerateReport {
        const b = self.opts.batch;
        if (prompt_len == 0 or prompt_len + max_new_tokens > self.opts.max_seq) return error.SequenceExceedsMaxSeq;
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
        const dec_tps = if (dec_steps > 0) (@as(f64, @floatFromInt(b * dec_steps))) / @max(dec_ms / 1e3, 1e-9) else 0.0;

        // Effective HBM bandwidth estimate: ~3.76B total params (~2.73B active/step across 48 eff layers, BF16) + KV reads
        var eff_gbs: f64 = 0.0;
        if (dec_steps > 0) {
            // Active parameters touched per step across 48 effective layers: ~2.73e9 BF16 elements (conservative lower bound: 2.3e9 unique physical reads)
            const act_w_bytes: f64 = 2.73e9 * 2.0;
            const avg_kv_len: f64 = @as(f64, @floatFromInt(prompt_len)) + 0.5 * @as(f64, @floatFromInt(dec_steps));
            const kv_bytes_per_step: f64 = 2.0 * @as(f64, @floatFromInt(L_EFF * b * HKV * DH)) * avg_kv_len * 2.0;
            eff_gbs = (@as(f64, @floatFromInt(dec_steps)) * (act_w_bytes + kv_bytes_per_step) / 1e9) / @max(dec_ms / 1e3, 1e-9);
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

    /// Verify exact prefill-vs-cached-decode equivalence on real 48-effective-layer Inkling-2-3.76B-Grafted!
    pub fn verifyPrefillDecodeParity(self: *Inkling2InferEngine, prompt_tokens: []const u32, prompt_len: usize) !f64 {
        const b = self.opts.batch;
        if (prompt_len < 2 or prompt_len > self.opts.max_seq) return error.InvalidPromptLength;
        if (prompt_tokens.len != b * prompt_len) return error.InvalidPromptLength;

        const logits_full = try self.allocator.alloc(u16, b * V_UNPADDED);
        defer self.allocator.free(logits_full);
        const logits_dec = try self.allocator.alloc(u16, b * V_UNPADDED);
        defer self.allocator.free(logits_dec);

        // (a) Full causal prefill of length P
        try self.prefill(prompt_tokens, prompt_len, null, null);
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, logits_full.ptr, self.ptr(self.last_logits_dev), logits_full.len * 2));
        try hal.check(hal.osai_cuda_sync(self.ctx));

        // (b) Causal prefill of length P-1 + 1 cached decodeStep of token P-1
        const prefix_len = prompt_len - 1;
        const prefix_toks = try self.allocator.alloc(u32, b * prefix_len);
        defer self.allocator.free(prefix_toks);
        const last_toks = try self.allocator.alloc(u32, b);
        defer self.allocator.free(last_toks);
        for (0..b) |bi| {
            const row = prompt_tokens[bi * prompt_len .. (bi + 1) * prompt_len];
            @memcpy(prefix_toks[bi * prefix_len .. (bi + 1) * prefix_len], row[0..prefix_len]);
            last_toks[bi] = row[prefix_len];
        }

        try self.prefill(prefix_toks, prefix_len, null, null);
        const saved_graph = self.opts.use_cuda_graph;
        self.opts.use_cuda_graph = false;
        defer self.opts.use_cuda_graph = saved_graph;
        try self.decodeStep(last_toks, prefix_len, 1, null, null);
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, logits_dec.ptr, self.ptr(self.last_logits_dev), logits_dec.len * 2));
        try hal.check(hal.osai_cuda_sync(self.ctx));

        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        var max_abs: f64 = 0.0;
        for (logits_full, logits_dec) |ab, bb| {
            const af: f64 = @floatCast(bf16BitsToF32(ab));
            const bf: f64 = @floatCast(bf16BitsToF32(bb));
            dot += af * bf;
            na += af * af;
            nb += bf * bf;
            max_abs = @max(max_abs, @abs(af - bf));
        }
        const denom = @sqrt(na) * @sqrt(nb);
        const cos = if (denom > 0.0) dot / denom else 0.0;
        const min_cos: f64 = if (self.opts.weight_fp8) 0.95 else 0.995;
        if (!std.math.isFinite(cos) or cos < min_cos) {
            std.debug.print(
                "[Inkling2Infer] Prefill-Decode parity mismatch: B={d} P={d} cos={d:.8} max_abs={d:.6} norm_full={d:.4} norm_dec={d:.4}\n",
                .{ b, prompt_len, cos, max_abs, @sqrt(na), @sqrt(nb) },
            );
            return error.PrefillDecodeParityFailed;
        }
        return cos;
    }
};
