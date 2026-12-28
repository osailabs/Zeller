//! Zeller Native Zero-Python `Inkling-2-3.76B-Grafted` Trainer & Wave-2 Evaluator.
//!
//! 100% pure Zig + Native CUDA/PTX + cuBLASLt (zero Python, zero PyTorch, zero runtime malloc):
//!   - Exact `Inkling-2-3.6B-Base` 24L / 48-effective-layer 3-pass Looped Sparse MoE (32E / Top-8)
//!     with BlockAttnRes, MessageAttnRes, 4x MessageGate controllers, Hybrid SWA=1024 / Full causal
//!     PTX Flash-RPB-Sink Attention, L2Clip + Full-layer tau(pos), Static & Dynamic 4-tap ShortConv,
//!     O_gate, interleaved SITU (4/25 softcaps), and DeepSeek-V3 aux-loss-free expert bias.
//!   - All active OSAI Frontier Grafts: SharedSwiGLUHub (24L), MultiScaleEngramBank (sites 0, 6, 18),
//!     PerLayerUnigramPLE (24L), LoopMoEPassBias ([3, 12, 32]), X0 Anchor ([24]), and Backout ([1]).
//!   - Chunked Cut-Cross-Entropy + Softcap (V=200058, cap=30.0) with optional 0%-extra-FLOP
//!     Online Goldilocks Token Weighting (reporting exact unweighted NLL/BPB).
//!   - Differential LR (`lr_base`, `lr_graft`, `muon_lr`) + 8% linear warmup + 10% cosine floor,
//!     Fused PolarExpress NorMuon on 2D trunk projections + Stochastic-BF16/FP32 Cautious AdamW.
//!   - Zero-copy `mmap` load & atomic `.safetensors` export compatible with `OSAIInkling2GraftedForCausalLM`.

const std = @import("std");
const arena = @import("../core/arena.zig");
const cfg_mod = @import("../core/config.zig");
const hal = @import("../hal/cuda.zig");
const dist_hal = @import("../hal/dist.zig");
const loader_hal = @import("../hal/loader.zig");
const build_opts = @import("build_options");
const st = @import("../core/safetensors.zig");
const stw = @import("../core/safetensors_writer.zig");

const SlabSlice = arena.SlabSlice;
const SlabPlanner = arena.SlabPlanner;
const ScratchPlanner = arena.ScratchPlanner;
const Precision = cfg_mod.Precision;

pub const D: usize = 2304;
pub const L_PHYS: usize = 24;
pub const CORE_START: usize = 6;
pub const CORE_END: usize = 18;
pub const N_CORE: usize = CORE_END - CORE_START;
pub const N_PASSES: usize = 3;
pub const L_EFF: usize = L_PHYS + (N_PASSES - 1) * N_CORE; // 48
pub const H: usize = 24;
pub const HKV: usize = 8;
pub const DH: usize = 128;
pub const Q_DIM: usize = H * DH; // 3072
pub const KV_DIM: usize = HKV * DH; // 1024
pub const D_REL: usize = 16;
pub const R_DIM: usize = H * D_REL; // 384
pub const REL_EXTENT: usize = 1024;
pub const SWA_WIN: usize = 1024;
pub const E: usize = 32;
pub const TOP_K: usize = 8;
pub const FF_EXP: usize = 384;
pub const D_HUB: usize = 384;
pub const CTRL_RANK: usize = 64;
pub const ENGRAM_BUCKETS: usize = 65536;
pub const ENGRAM_DHEAD: usize = 32;
pub const ENGRAM_3D: usize = 3 * ENGRAM_DHEAD; // 96
pub const PLE_BUCKETS: usize = 16384;
pub const D_PLE: usize = 64;
pub const V_PADDED: usize = 201024;
pub const V_UNPADDED: usize = 200058;

pub const RMS_EPS: f32 = 1e-6;
pub const QK_CLIP_THR: f32 = 22.627416997969522;
pub const REL_CLIP_THR: f32 = 8.0;
pub const LOG_ALPHA: f32 = 0.1;
pub const N_FLOOR: f32 = 8192.0;
pub const ROUTE_SCALE: f32 = 8.0;
pub const GATE_SOFTCAP: f32 = 4.0;
pub const UP_SOFTCAP: f32 = 25.0;
pub const LOGIT_SOFTCAP: f32 = 30.0;

pub const ENGRAM_SITES = [3]usize{ 0, 6, 18 };
const CTRL_NAMES = [4][]const u8{ "attn", "k", "v", "mlp" };

pub inline fn isFullLayer(li: usize) bool {
    return li == 5 or li == 11 or li == 17 or li == 23;
}

pub inline fn isBoundaryLayer(li: usize) bool {
    return (li % 6) == 0;
}

pub inline fn isCoreLayer(li: usize) bool {
    return li >= CORE_START and li < CORE_END;
}

pub inline fn engramSiteIdx(li: usize) ?usize {
    return switch (li) {
        0 => 0,
        6 => 1,
        18 => 2,
        else => null,
    };
}

/// Exact forward+backward FLOPs/token for Inkling-2-3.76B-Grafted (matches `fast_inkling2.py` & ReiShI;
/// accounts for 8 full causal visits and 40 sliding-window SWA=1024 visits when `seq_len > SWA_WIN`).
pub fn exactFlopsPerToken(seq_len: usize) f64 {
    const d_f: f64 = @floatFromInt(D);
    const l_eff_f: f64 = @floatFromInt(L_EFF);
    const qd_f: f64 = @floatFromInt(Q_DIM);
    const kvd_f: f64 = @floatFromInt(KV_DIM);
    const attn_p = d_f * (qd_f * 3.0 + kvd_f * 2.0);
    const moe_p = @as(f64, @floatFromInt(TOP_K * 3 * D * FF_EXP));
    const hub_p = @as(f64, @floatFromInt(3 * D * D_HUB));
    const ple_p = @as(f64, @floatFromInt(D * D_PLE));
    const per_layer_active = attn_p + moe_p + hub_p + ple_p;
    const msg_gate_layers: f64 = @floatFromInt((N_PASSES - 1) * N_CORE);
    const msg_gate_p: f64 = @floatFromInt(4 * (2 * D * CTRL_RANK + 2 * CTRL_RANK * D));
    // Engram sites (0, 6, 18): site 0 (1 pass), site 6 (3 passes), site 18 (1 pass) = 5 effective visits
    const engram_p: f64 = @floatFromInt(5 * (ENGRAM_3D * D + D * D));
    const lm_head_p: f64 = @floatFromInt(D * V_UNPADDED);
    const active_matmul_params = l_eff_f * per_layer_active + msg_gate_layers * msg_gate_p + engram_p + lm_head_p;
    // Exact causal pairs: 8 full visits + 40 SWA visits (at T <= 1024, SWA == full!)
    const t_f: f64 = @floatFromInt(seq_len);
    const w_f: f64 = @floatFromInt(SWA_WIN);
    const full_pairs = 0.5 * t_f * (t_f + 1.0);
    const swa_pairs = if (seq_len > SWA_WIN) full_pairs - 0.5 * (t_f - w_f) * (t_f - w_f + 1.0) else full_pairs;
    const eff_pairs_per_tok = (8.0 * full_pairs + 40.0 * swa_pairs) / @max(t_f, 1.0);
    const attn_score_flops = 12.0 * qd_f * eff_pairs_per_tok;
    return 6.0 * active_matmul_params + attn_score_flops;
}

pub const TokenWeightMode = enum {
    unweighted,
    goldilocks,

    pub fn parse(s: []const u8) !TokenWeightMode {
        if (std.mem.eql(u8, s, "unweighted") or std.mem.eql(u8, s, "none")) return .unweighted;
        if (std.mem.eql(u8, s, "goldilocks")) return .goldilocks;
        return error.UnknownTokenWeightMode;
    }
};

pub const OptimizerKind = enum {
    adamw,
    normuon,
};

pub const SaveActsMode = enum {
    auto,
    minimal,
    dense,
    full,

    pub fn parse(s: []const u8) !SaveActsMode {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "minimal") or std.mem.eql(u8, s, "min")) return .minimal;
        if (std.mem.eql(u8, s, "dense")) return .dense;
        if (std.mem.eql(u8, s, "full")) return .full;
        return error.UnknownSaveActsMode;
    }
};

pub const Inkling2Options = struct {
    ckpt_dir: []const u8,
    resume_dir: ?[]const u8 = null,
    device_id: c_int = 0,
    rank: usize = 0,
    world_size: usize = 1,
    dist_ctx: ?*dist_hal.OsaiDistCtx = null,
    enable_nvml: bool = false,
    batch: usize = 8,
    grad_accum: usize = 4,
    seq: usize = 1024,
    precision: Precision = .bf16,
    optimizer: OptimizerKind = .normuon,
    cce_chunk_tokens: usize = 1024,
    lr_base: f32 = 1e-4,
    lr_graft: f32 = 1e-3,
    muon_lr: f32 = 1e-3,
    beta1: f32 = 0.9,
    beta2: f32 = 0.95,
    eps: f32 = 1e-8,
    wd: f32 = 0.01,
    grad_clip: f32 = 1.0,
    router_bias_gamma: f32 = 1e-3,
    token_weight_mode: TokenWeightMode = .unweighted,
    goldilocks_floor: f32 = 0.25,
    goldilocks_low_tau: f32 = 0.5,
    goldilocks_high_tau: f32 = 8.0,
    save_acts: SaveActsMode = .auto,
    force_fp8_moe: ?bool = null,
    use_fused_rpb: bool = true,
    use_cuda_graph: bool = true,
    save_optim: bool = false,
    save_every: usize = 0,
    use_rust_loader: bool = false,
    logp_only: bool = false,
    seed: u64 = 42,
};

pub const ZRLV_MAGIC: [4]u8 = .{ 'Z', 'R', 'L', 'V' };
pub const ZRLV_VERSION: u32 = 1;
pub const ZRLV_HEADER_BYTES: usize = 64;
pub const ZRLV_FLAG_OLD_LOGP: u32 = 1 << 0;
pub const ZRLV_FLAG_REF_LOGP: u32 = 1 << 1;

/// Self-contained little-endian RLVR / GRPO / Masked-SFT trajectory batch (`ZRLV` v1).
/// Header (64 bytes):
///   [0..4]   magic = "ZRLV"
///   [4..8]   version = 1 (u32 LE)
///   [8..12]  n_seqs (u32 LE)
///   [12..16] seq_len (u32 LE)
///   [16..20] flags (u32 LE: bit 0 = has_old_logp, bit 1 = has_ref_logp)
///   [20..28] total_active_tokens (u64 LE)
///   [28..64] reserved (36 zero bytes)
/// Body (N = n_seqs * seq_len contiguous LE arrays):
///   input_ids[N] u32, target_ids[N] u32, token_weights[N] f32,
///   [old_logp[N] f32 if flag bit 0], [ref_logp[N] f32 if flag bit 1].
pub const ZrlvDataset = struct {
    allocator: std.mem.Allocator,
    n_seqs: usize,
    seq_len: usize,
    flags: u32,
    total_active_tokens: u64,
    input_ids: []u32,
    target_ids: []u32,
    token_weights: []f32,
    old_logp: ?[]f32,
    ref_logp: ?[]f32,

    pub fn hasOldLogp(self: *const ZrlvDataset) bool {
        return (self.flags & ZRLV_FLAG_OLD_LOGP) != 0 and self.old_logp != null;
    }

    pub fn hasRefLogp(self: *const ZrlvDataset) bool {
        return (self.flags & ZRLV_FLAG_REF_LOGP) != 0 and self.ref_logp != null;
    }

    pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) !ZrlvDataset {
        if (bytes.len < ZRLV_HEADER_BYTES) return error.InvalidZrlvHeader;
        if (!std.mem.eql(u8, bytes[0..4], &ZRLV_MAGIC)) return error.InvalidZrlvMagic;
        const version = std.mem.readInt(u32, bytes[4..8], .little);
        if (version != ZRLV_VERSION) return error.UnsupportedZrlvVersion;
        const n_seqs_u32 = std.mem.readInt(u32, bytes[8..12], .little);
        const seq_len_u32 = std.mem.readInt(u32, bytes[12..16], .little);
        const flags = std.mem.readInt(u32, bytes[16..20], .little);
        const total_active = std.mem.readInt(u64, bytes[20..28], .little);
        if (n_seqs_u32 == 0 or seq_len_u32 < 2) return error.InvalidZrlvShape;
        if ((flags & ~(ZRLV_FLAG_OLD_LOGP | ZRLV_FLAG_REF_LOGP)) != 0) return error.InvalidZrlvFlags;

        const n_seqs: usize = n_seqs_u32;
        const seq_len: usize = seq_len_u32;
        const total_elems = std.math.mul(usize, n_seqs, seq_len) catch return error.ZrlvOverflow;
        const arr_bytes = std.math.mul(usize, total_elems, 4) catch return error.ZrlvOverflow;
        const n_arrays: usize = 3 + @as(usize, if ((flags & ZRLV_FLAG_OLD_LOGP) != 0) 1 else 0) +
            @as(usize, if ((flags & ZRLV_FLAG_REF_LOGP) != 0) 1 else 0);
        const body_bytes = std.math.mul(usize, arr_bytes, n_arrays) catch return error.ZrlvOverflow;
        const expected_len = std.math.add(usize, ZRLV_HEADER_BYTES, body_bytes) catch return error.ZrlvOverflow;
        if (bytes.len != expected_len) return error.InvalidZrlvLength;

        const input_ids = try allocator.alloc(u32, total_elems);
        errdefer allocator.free(input_ids);
        const target_ids = try allocator.alloc(u32, total_elems);
        errdefer allocator.free(target_ids);
        const token_weights = try allocator.alloc(f32, total_elems);
        errdefer allocator.free(token_weights);

        var off: usize = ZRLV_HEADER_BYTES;
        for (0..total_elems) |i| {
            const id = std.mem.readInt(u32, bytes[off + i * 4 ..][0..4], .little);
            if (id >= V_UNPADDED) return error.TokenIdOutOfRange;
            input_ids[i] = id;
        }
        off += arr_bytes;
        for (0..total_elems) |i| {
            target_ids[i] = std.mem.readInt(u32, bytes[off + i * 4 ..][0..4], .little);
        }
        off += arr_bytes;
        for (0..total_elems) |i| {
            const bits = std.mem.readInt(u32, bytes[off + i * 4 ..][0..4], .little);
            const v: f32 = @bitCast(bits);
            if (!std.math.isFinite(v)) return error.NonFiniteZrlvValue;
            token_weights[i] = v;
        }
        off += arr_bytes;

        var old_lp: ?[]f32 = null;
        errdefer if (old_lp) |sl| allocator.free(sl);
        if ((flags & ZRLV_FLAG_OLD_LOGP) != 0) {
            const buf = try allocator.alloc(f32, total_elems);
            old_lp = buf;
            for (0..total_elems) |i| {
                const bits = std.mem.readInt(u32, bytes[off + i * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v)) return error.NonFiniteZrlvValue;
                buf[i] = v;
            }
            off += arr_bytes;
        }

        var ref_lp: ?[]f32 = null;
        errdefer if (ref_lp) |sl| allocator.free(sl);
        if ((flags & ZRLV_FLAG_REF_LOGP) != 0) {
            const buf = try allocator.alloc(f32, total_elems);
            ref_lp = buf;
            for (0..total_elems) |i| {
                const bits = std.mem.readInt(u32, bytes[off + i * 4 ..][0..4], .little);
                const v: f32 = @bitCast(bits);
                if (!std.math.isFinite(v)) return error.NonFiniteZrlvValue;
                buf[i] = v;
            }
        }

        return .{
            .allocator = allocator,
            .n_seqs = n_seqs,
            .seq_len = seq_len,
            .flags = flags,
            .total_active_tokens = total_active,
            .input_ids = input_ids,
            .target_ids = target_ids,
            .token_weights = token_weights,
            .old_logp = old_lp,
            .ref_logp = ref_lp,
        };
    }

    pub fn loadFile(allocator: std.mem.Allocator, path: []const u8) !ZrlvDataset {
        const raw = try std.fs.cwd().readFileAlloc(allocator, path, 2 * 1024 * 1024 * 1024);
        defer allocator.free(raw);
        return parse(allocator, raw);
    }

    pub fn serialize(self: *const ZrlvDataset, allocator: std.mem.Allocator) ![]u8 {
        const total_elems = self.n_seqs * self.seq_len;
        const arr_bytes = total_elems * 4;
        const n_arrays: usize = 3 + @as(usize, if (self.old_logp != null) 1 else 0) +
            @as(usize, if (self.ref_logp != null) 1 else 0);
        const out = try allocator.alloc(u8, ZRLV_HEADER_BYTES + arr_bytes * n_arrays);
        @memset(out[0..ZRLV_HEADER_BYTES], 0);
        var eff_flags: u32 = 0;
        if (self.old_logp != null) eff_flags |= ZRLV_FLAG_OLD_LOGP;
        if (self.ref_logp != null) eff_flags |= ZRLV_FLAG_REF_LOGP;
        @memcpy(out[0..4], &ZRLV_MAGIC);
        std.mem.writeInt(u32, out[4..8], ZRLV_VERSION, .little);
        std.mem.writeInt(u32, out[8..12], @intCast(self.n_seqs), .little);
        std.mem.writeInt(u32, out[12..16], @intCast(self.seq_len), .little);
        std.mem.writeInt(u32, out[16..20], eff_flags, .little);
        std.mem.writeInt(u64, out[20..28], self.total_active_tokens, .little);

        var off: usize = ZRLV_HEADER_BYTES;
        for (self.input_ids, 0..) |v, i| std.mem.writeInt(u32, out[off + i * 4 ..][0..4], v, .little);
        off += arr_bytes;
        for (self.target_ids, 0..) |v, i| std.mem.writeInt(u32, out[off + i * 4 ..][0..4], v, .little);
        off += arr_bytes;
        for (self.token_weights, 0..) |v, i| std.mem.writeInt(u32, out[off + i * 4 ..][0..4], @bitCast(v), .little);
        off += arr_bytes;
        if (self.old_logp) |sl| {
            for (sl, 0..) |v, i| std.mem.writeInt(u32, out[off + i * 4 ..][0..4], @bitCast(v), .little);
            off += arr_bytes;
        }
        if (self.ref_logp) |sl| {
            for (sl, 0..) |v, i| std.mem.writeInt(u32, out[off + i * 4 ..][0..4], @bitCast(v), .little);
        }
        return out;
    }

    pub fn deinit(self: *ZrlvDataset) void {
        if (self.ref_logp) |sl| self.allocator.free(sl);
        if (self.old_logp) |sl| self.allocator.free(sl);
        self.allocator.free(self.token_weights);
        self.allocator.free(self.target_ids);
        self.allocator.free(self.input_ids);
    }
};

pub const RlvrOptions = struct {
    epochs: usize = 1,
    kl_beta: f32 = 0.01,
    clip_low: f32 = 0.20,
    clip_high: f32 = 0.28,
};

pub const ResumedState = struct {
    step: usize = 0,
    seq_cursor: usize = 0,
    batches_served: u64 = 0,
};

const EMPTY_SLICE = SlabSlice{ .offset = 0, .bytes = 0, .elem_count = 0 };

const CtrlGroup = struct {
    down_h: SlabSlice, // [64, 2304] BF16
    down_m: SlabSlice, // [64, 2304] BF16
    forget_w: SlabSlice, // [2304, 64] BF16 (loaded from F32, saved back to F32)
    gain_w: SlabSlice, // [2304, 64] BF16
};

const LayerBf16 = struct {
    // Norms (SWA uses attn_norm; Full uses q/k/v_norm)
    attn_norm: SlabSlice, // [2304] or empty
    q_norm: SlabSlice, // [2304] or empty
    k_norm: SlabSlice, // [2304] or empty
    v_norm: SlabSlice, // [2304] or empty
    mlp_norm: SlabSlice, // [2304]
    // Controllers (core layers 6..17 only, 4 = attn/k/v/mlp)
    ctrls: [4]CtrlGroup,
    // Attention
    wq: SlabSlice, // [3072, 2304]
    wk: SlabSlice, // [1024, 2304]
    wv: SlabSlice, // [1024, 2304]
    gate_attn: SlabSlice, // [3072, 2304]
    wo: SlabSlice, // [2304, 3072]
    wr: SlabSlice, // [384, 2304]
    q_clip_scale: SlabSlice, // [24, 128]
    rel_clip_scale: SlabSlice, // [24, 16]
    rel_proj: SlabSlice, // [16, 1024]
    sink_proj: SlabSlice, // [24, 2304]
    // Full-layer dynamic ShortConv params (empty on SWA)
    k_static_w: SlabSlice, // [4, 1024]
    k_weight_proj: SlabSlice, // [32, 2304]
    v_static_w: SlabSlice, // [4, 1024]
    v_weight_proj: SlabSlice, // [32, 2304]
    // MoE
    gate_w: SlabSlice, // [32, 2304] (loaded from F32, saved back to F32)
    w13: SlabSlice, // [32, 768, 2304] INTERLEAVED
    w2: SlabSlice, // [32, 2304, 384]
    // OSAI Grafts (per-layer)
    hub_gu: SlabSlice, // [768, 2304] CONTIGUOUS
    hub_down: SlabSlice, // [2304, 384]
    ple_emb: SlabSlice, // [16384, 64]
    ple_proj: SlabSlice, // [2304, 64]
};

const EngramBf16 = struct {
    tab_bi: SlabSlice, // [65536, 32]
    tab_tri: SlabSlice, // [65536, 32]
    tab_skip: SlabSlice, // [65536, 32]
    proj: SlabSlice, // [2304, 96]
    gate_proj_w: SlabSlice, // [2304, 2304]
    gate_proj_b: SlabSlice, // [2304]
};

const LayerF32 = struct {
    attn_sconv_w: SlabSlice, // [2304, 4] F32
    mlp_sconv_w: SlabSlice, // [2304, 4] F32
    k_sconv_w: SlabSlice, // [1024, 4] F32 (SWA only)
    v_sconv_w: SlabSlice, // [1024, 4] F32 (SWA only)
};

const ScheduleEntry = struct {
    phys_layer: usize,
    pass_idx: usize,
    slot_idx: usize,
};

const SlotActs = struct {
    h_in: SlabSlice, // [BT, 2304] BF16
    q: SlabSlice, // [BT, 3072] BF16
    k: SlabSlice, // [BT, 1024] BF16
    v: SlabSlice, // [BT, 1024] BF16
    r: SlabSlice, // [BT, 384] BF16
    sink: SlabSlice, // [BT, 24] BF16
    o_attn: SlabSlice, // [BT, 3072] BF16 (output of Flash-RPB-Sink before O_gate)
    lse: SlabSlice, // [B, 24, T] F32
    residual: SlabSlice, // [BT, 2304] BF16 (post-attn residual / boundary attn_out)
    h_pre_engram: SlabSlice, // [BT, 2304] BF16 (ONLY on sites 0, 6, 18 -> 5 slots total!)
    eg_gate_lin: SlabSlice, // [BT, 2304] BF16 (when save_dense & engram site -> zero bwd Engram gate recompute / zero FP8 scale double-advance!)
    // Compact MoE routing state
    router_logits: SlabSlice, // [BT, 32] BF16 (post-loop-bias logits)
    topk_idx: SlabSlice, // [BT, 8] i32
    topk_weights: SlabSlice, // [BT, 8] F32
    expert_counts: SlabSlice, // [32] i32
    expert_offsets: SlabSlice, // [33] i32
    perm_tok: SlabSlice, // [BT * 8] i32
    perm_slot_of_tk: SlabSlice, // [BT * 8] i32
    // Optional saved activations to eliminate backward GEMM/ShortConv recomputation (--save-acts dense|full)
    q_in: SlabSlice, // [BT, D] BF16 (when save_dense)
    k_in: SlabSlice, // [BT, D] BF16 (when save_dense and (has_msg or full))
    v_in: SlabSlice, // [BT, D] BF16 (when save_dense and (has_msg or full))
    q_lin: SlabSlice, // [BT, Q_DIM] BF16 (when save_dense)
    k_lin: SlabSlice, // [BT, KV_DIM] BF16 (when save_dense)
    k_ctx: SlabSlice, // [BT, KV_DIM] BF16 (when save_dense)
    v_lin: SlabSlice, // [BT, KV_DIM] BF16 (when save_dense)
    v_ctx: SlabSlice, // [BT, KV_DIM] BF16 (when save_dense)
    r_lin: SlabSlice, // [BT, R_DIM] BF16 (when save_dense)
    dw_dyn_k: SlabSlice, // [BT, HKV * 4] BF16 (when save_dense and full)
    dw_dyn_v: SlabSlice, // [BT, HKV * 4] BF16 (when save_dense and full)
    gate_pre: SlabSlice, // [BT, Q_DIM] BF16 (when save_dense)
    attn_lin: SlabSlice, // [BT, D] BF16 (when save_dense)
    mlp_in: SlabSlice, // [BT, D] BF16 (when save_dense)
    mlp_pre_sconv: SlabSlice, // [BT, D] BF16 (when save_dense)
    hub_gu: SlabSlice, // [BT, 2 * D_HUB] BF16 (when save_dense)
    // Optional saved MoE forward GEMM outputs (--save-acts full -> ZERO MoE recompute!)
    moe_gu_perm: SlabSlice, // [BT * TOP_K, 2 * FF_EXP] BF16 (when save_moe)
    moe_y_perm: SlabSlice, // [BT * TOP_K, D] BF16 (when save_moe)
};

pub const MAX_EVAL_DOMAINS: usize = 8;

pub const DomainEval = struct {
    name_buf: [32]u8 = std.mem.zeroes([32]u8),
    name_len: usize = 0,
    nll: f64 = 0.0,
    bpb: f64 = 0.0,
    ppl: f64 = 0.0,
    bpt: f64 = 1.0,

    pub fn nameSlice(self: *const DomainEval) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn setName(self: *DomainEval, s: []const u8) void {
        const n = @min(s.len, self.name_buf.len);
        @memcpy(self.name_buf[0..n], s[0..n]);
        self.name_len = n;
    }
};

pub const Wave2EvalReport = struct {
    mean_nll: f64,
    mean_bpb: f64,
    mean_ppl: f64,
    n_domains: usize,
    domains: [MAX_EVAL_DOMAINS]DomainEval,

    pub fn slice(self: *const Wave2EvalReport) []const DomainEval {
        return self.domains[0..self.n_domains];
    }
};

pub const StepStats = struct {
    loss: f32,
    grad_norm: f32,
    step_ms: f64,
    opt_ms: f64,
    lr_base: f32,
    lr_graft: f32,
    lr_muon: f32,
};

fn reserveCtrlBf16(p: *SlabPlanner, is_core: bool) [4]CtrlGroup {
    var out: [4]CtrlGroup = undefined;
    for (0..4) |ci| {
        if (is_core) {
            out[ci] = .{
                .down_h = p.reserveElems(u16, CTRL_RANK * D),
                .down_m = p.reserveElems(u16, CTRL_RANK * D),
                .forget_w = p.reserveElems(u16, D * CTRL_RANK),
                .gain_w = p.reserveElems(u16, D * CTRL_RANK),
            };
        } else {
            out[ci] = .{ .down_h = EMPTY_SLICE, .down_m = EMPTY_SLICE, .forget_w = EMPTY_SLICE, .gain_w = EMPTY_SLICE };
        }
    }
    return out;
}

fn reserveLayerBf16(p: *SlabPlanner, li: usize, alloc_2d_v: bool) LayerBf16 {
    const full = isFullLayer(li);
    const core = isCoreLayer(li);
    return .{
        .attn_norm = if (!full) p.reserveElems(u16, D) else EMPTY_SLICE,
        .q_norm = if (full) p.reserveElems(u16, D) else EMPTY_SLICE,
        .k_norm = if (full) p.reserveElems(u16, D) else EMPTY_SLICE,
        .v_norm = if (full) p.reserveElems(u16, D) else EMPTY_SLICE,
        .mlp_norm = p.reserveElems(u16, D),
        .ctrls = reserveCtrlBf16(p, core),
        .wq = if (alloc_2d_v) p.reserveElems(u16, Q_DIM * D) else EMPTY_SLICE,
        .wk = if (alloc_2d_v) p.reserveElems(u16, KV_DIM * D) else EMPTY_SLICE,
        .wv = if (alloc_2d_v) p.reserveElems(u16, KV_DIM * D) else EMPTY_SLICE,
        .gate_attn = if (alloc_2d_v) p.reserveElems(u16, Q_DIM * D) else EMPTY_SLICE,
        .wo = if (alloc_2d_v) p.reserveElems(u16, D * Q_DIM) else EMPTY_SLICE,
        .wr = p.reserveElems(u16, R_DIM * D),
        .q_clip_scale = p.reserveElems(u16, H * DH),
        .rel_clip_scale = p.reserveElems(u16, H * D_REL),
        .rel_proj = p.reserveElems(u16, D_REL * REL_EXTENT),
        .sink_proj = p.reserveElems(u16, H * D),
        .k_static_w = if (full) p.reserveElems(u16, 4 * KV_DIM) else EMPTY_SLICE,
        .k_weight_proj = if (full) p.reserveElems(u16, HKV * 4 * D) else EMPTY_SLICE,
        .v_static_w = if (full) p.reserveElems(u16, 4 * KV_DIM) else EMPTY_SLICE,
        .v_weight_proj = if (full) p.reserveElems(u16, HKV * 4 * D) else EMPTY_SLICE,
        .gate_w = p.reserveElems(u16, E * D),
        .w13 = p.reserveElems(u16, E * (2 * FF_EXP) * D),
        .w2 = p.reserveElems(u16, E * D * FF_EXP),
        .hub_gu = if (alloc_2d_v) p.reserveElems(u16, (2 * D_HUB) * D) else EMPTY_SLICE,
        .hub_down = if (alloc_2d_v) p.reserveElems(u16, D * D_HUB) else EMPTY_SLICE,
        .ple_emb = p.reserveElems(u16, PLE_BUCKETS * D_PLE),
        .ple_proj = p.reserveElems(u16, D * D_PLE),
    };
}

fn reserveEngramBf16(p: *SlabPlanner, alloc_2d_v: bool) EngramBf16 {
    return .{
        .tab_bi = p.reserveElems(u16, ENGRAM_BUCKETS * ENGRAM_DHEAD),
        .tab_tri = p.reserveElems(u16, ENGRAM_BUCKETS * ENGRAM_DHEAD),
        .tab_skip = p.reserveElems(u16, ENGRAM_BUCKETS * ENGRAM_DHEAD),
        .proj = p.reserveElems(u16, D * ENGRAM_3D),
        .gate_proj_w = if (alloc_2d_v) p.reserveElems(u16, D * D) else EMPTY_SLICE,
        .gate_proj_b = p.reserveElems(u16, D),
    };
}

fn reserveLayerF32(p: *SlabPlanner, li: usize) LayerF32 {
    const full = isFullLayer(li);
    return .{
        .attn_sconv_w = p.reserveElems(f32, D * 4),
        .mlp_sconv_w = p.reserveElems(f32, D * 4),
        .k_sconv_w = if (!full) p.reserveElems(f32, KV_DIM * 4) else EMPTY_SLICE,
        .v_sconv_w = if (!full) p.reserveElems(f32, KV_DIM * 4) else EMPTY_SLICE,
    };
}

inline fn f32ToBf16Rn(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) return @truncate((bits >> 16) | 0x0040); // NaN
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

inline fn bf16ToF32(b: u16) f32 {
    const bits: u32 = @as(u32, b) << 16;
    return @bitCast(bits);
}

pub const Inkling2Trainer = struct {
    allocator: std.mem.Allocator,
    opts: Inkling2Options,
    ctx: *hal.OsaiCudaCtx,
    slab_raw: *anyopaque,
    slab_base: usize,
    total_slab_bytes: usize,
    weights_bytes: usize,
    grads_bytes: usize,
    opt_bytes: usize,
    acts_bytes: usize,
    scratch_bytes: usize,
    grads_region_offset: usize,
    grads_region_bytes: usize,
    grads_bf16_offset: usize,
    grads_bf16_bytes: usize,
    grads_f32_offset: usize,
    grads_f32_bytes: usize,
    opt_region_offset: usize,
    opt_region_bytes: usize,

    schedule: [L_EFF]ScheduleEntry,

    // Persistent Weights
    w_emb: SlabSlice,
    w_embed_norm: SlabSlice,
    w_final_norm: SlabSlice,
    w_unembed: SlabSlice,
    w_layers: [L_PHYS]LayerBf16,
    w_engrams: [3]EngramBf16,
    // Persistent FP32 Weights
    w_attn_q: [L_PHYS - 1]SlabSlice, // idx = li - 1 (li in 1..23): [3, D] if Full else [D]
    w_mlp_q: [L_PHYS]SlabSlice,
    w_out_q: SlabSlice,
    w_msg_q: [N_CORE]SlabSlice, // [4, D]
    w_layers_f32: [L_PHYS]LayerF32,
    w_engram_res_scale: [3]SlabSlice, // [D]
    w_loop_router_bias: SlabSlice, // [3, 12, 32]
    w_alpha_x0: SlabSlice, // [24]
    w_alpha_backout: SlabSlice, // [1]
    // DeepSeek-V3 aux-loss-free expert biases (NOT grad-updated!)
    gate_bias_f32: [L_PHYS]SlabSlice, // [32] F32

    // Persistent Gradients (single contiguous block zeroed in 1 memset per step!)
    dw_emb: SlabSlice,
    dw_embed_norm: SlabSlice,
    dw_final_norm: SlabSlice,
    dw_unembed: SlabSlice,
    dw_layers: [L_PHYS]LayerBf16,
    dw_engrams: [3]EngramBf16,
    dw_attn_q: [L_PHYS - 1]SlabSlice,
    dw_mlp_q: [L_PHYS]SlabSlice,
    dw_out_q: SlabSlice,
    dw_msg_q: [N_CORE]SlabSlice,
    dw_layers_f32: [L_PHYS]LayerF32,
    dw_engram_res_scale: [3]SlabSlice,
    dw_loop_router_bias: SlabSlice,
    dw_alpha_x0: SlabSlice,
    dw_alpha_backout: SlabSlice,

    // Optimizer States (m + v)
    m_emb: SlabSlice,
    v_emb: SlabSlice,
    m_embed_norm: SlabSlice,
    v_embed_norm: SlabSlice,
    m_final_norm: SlabSlice,
    v_final_norm: SlabSlice,
    m_unembed: SlabSlice,
    v_unembed: SlabSlice,
    m_layers: [L_PHYS]LayerBf16,
    v_layers: [L_PHYS]LayerBf16,
    m_engrams: [3]EngramBf16,
    v_engrams: [3]EngramBf16,
    m_attn_q: [L_PHYS - 1]SlabSlice,
    v_attn_q: [L_PHYS - 1]SlabSlice,
    m_mlp_q: [L_PHYS]SlabSlice,
    v_mlp_q: [L_PHYS]SlabSlice,
    m_out_q: SlabSlice,
    v_out_q: SlabSlice,
    m_msg_q: [N_CORE]SlabSlice,
    v_msg_q: [N_CORE]SlabSlice,
    m_layers_f32: [L_PHYS]LayerF32,
    v_layers_f32: [L_PHYS]LayerF32,
    m_engram_res_scale: [3]SlabSlice,
    v_engram_res_scale: [3]SlabSlice,
    m_loop_router_bias: SlabSlice,
    v_loop_router_bias: SlabSlice,
    m_alpha_x0: SlabSlice,
    v_alpha_x0: SlabSlice,
    m_alpha_backout: SlabSlice,
    v_alpha_backout: SlabSlice,

    // Per-slot saved activations & block stacks
    slots: [L_EFF]SlotActs,
    emb_raw: SlabSlice, // [BT, D] (before embed_norm)
    x0: SlabSlice, // [BT, D] (after embed_norm)
    pre_loop_h: SlabSlice, // [BT, D]
    h_pass0: SlabSlice, // [BT, D]
    h_pass1: SlabSlice, // [BT, D]
    h_pass2: SlabSlice, // [BT, D]
    h_after_23: SlabSlice, // [BT, D]
    h_final_bar: SlabSlice, // [BT, D] (after output_query BAR)
    h_final_norm: SlabSlice, // [BT, D] (after model.llm.norm)
    // Contiguous BlockAttnRes stacks: p0=[B0,B1,B2_p0], p1=[B0,B1,B2_p1], p2=[B0,B1,B2_p2,B3]
    nb_p0: SlabSlice, // [3, BT, D]
    nb_p1: SlabSlice, // [3, BT, D]
    nb_p2: SlabSlice, // [4, BT, D]
    // Matching backward block-stack & skip gradient accumulators (zeroed per micro-batch)
    d_nb_p0: SlabSlice, // [3, BT, D]
    d_nb_p1: SlabSlice, // [3, BT, D]
    d_nb_p2: SlabSlice, // [4, BT, D]
    d_x0_accum: SlabSlice, // [BT, D]
    d_pre_loop_accum: SlabSlice, // [BT, D]
    d_prev_h_p0: SlabSlice, // [BT, D]
    d_prev_h_p1: SlabSlice, // [BT, D]

    // Inputs, Targets, Device Scalars, FP8 delayed-scaling states, cuBLASLt Workspace
    input_ids: SlabSlice, // [BT] u32
    target_ids: SlabSlice, // [BT] u32
    loss_dev: SlabSlice, // [1] f32
    grad_norm_sq_dev: SlabSlice, // [1] f32
    clip_scale_dev: SlabSlice, // [1] f32
    step_counter_dev: SlabSlice, // [1] u32
    all_slot_counts: SlabSlice, // [L_EFF * E] i32 (contiguous across all 48 slots -> 1 fast 6KB D2H per microbatch)
    phys_counts_f32_dev: SlabSlice, // [L_PHYS * E] f32 (for multi-rank AllReduce sum)
    phys_counts_i32_dev: SlabSlice, // [L_PHYS * E] i32 (for physical-layer router bias update)
    fp8_states: SlabSlice, // [L_EFF * 8 * 6 * 4] f32
    lt_workspace: SlabSlice, // 32 MiB

    // Liveness-aliased Scope A (per-layer forward/backward scratch)
    s_ar_out: SlabSlice, // [3, BT, D]
    s_msgs: SlabSlice, // [4, BT, D]
    s_d_msgs: SlabSlice, // [4, BT, D]
    s_d_ar: SlabSlice, // [3, BT, D]
    s_q_in: SlabSlice, // [BT, D]
    s_k_in: SlabSlice, // [BT, D]
    s_v_in: SlabSlice, // [BT, D]
    s_dq_in: SlabSlice, // [BT, D]
    s_dk_in: SlabSlice, // [BT, D]
    s_dv_in: SlabSlice, // [BT, D]
    s_ctrl_hn: SlabSlice, // [BT, D]
    s_ctrl_mn: SlabSlice, // [BT, D]
    s_ctrl_gh: SlabSlice, // [BT, 64]
    s_ctrl_fg: SlabSlice, // [BT, D]
    s_ctrl_mg: SlabSlice, // [BT, D]
    s_ctrl_h_pre: SlabSlice, // [3, BT, D] (stores pre-norm MessageGate output for q/k/v during bwd)
    s_q_lin: SlabSlice, // [BT, 3072]
    s_k_lin: SlabSlice, // [BT, 1024]
    s_k_ctx: SlabSlice, // [BT, 1024]
    s_v_lin: SlabSlice, // [BT, 1024]
    s_v_ctx: SlabSlice, // [BT, 1024]
    s_r_lin: SlabSlice, // [BT, 384]
    s_dw_dyn: SlabSlice, // [BT, 32]
    s_d_dw_dyn: SlabSlice, // [BT, 32]
    s_rel_logits: SlabSlice, // [BT * 24, 1024]
    s_d_rel_logits: SlabSlice, // [BT * 24, 1024]
    s_gate_pre: SlabSlice, // [BT, 3072]
    s_o_gated: SlabSlice, // [BT, 3072]
    s_attn_lin: SlabSlice, // [BT, D]
    s_attn_out: SlabSlice, // [BT, D]
    s_do: SlabSlice, // [BT, 3072]
    s_dq: SlabSlice, // [BT, 3072]
    s_dk: SlabSlice, // [BT, 1024]
    s_dv: SlabSlice, // [BT, 1024]
    s_dr: SlabSlice, // [BT, 384]
    s_d_sink: SlabSlice, // [BT, 24]
    s_attn_d: SlabSlice, // [B, 24, T] f32
    s_mlp_h_bar: SlabSlice, // [BT, D]
    s_mlp_h: SlabSlice, // [BT, D]
    s_mlp_in: SlabSlice, // [BT, D]
    s_mlp_pre_sconv: SlabSlice, // [BT, D]
    s_d_mlp_in: SlabSlice, // [BT, D]
    s_hub_gu: SlabSlice, // [BT, 768]
    s_hub_act: SlabSlice, // [BT, 384]
    s_moe_x_perm: SlabSlice, // [BT*8, D]
    s_moe_gu_perm: SlabSlice, // [BT*8, 768]
    s_moe_h_perm: SlabSlice, // [BT*8, 384]
    s_moe_y_perm: SlabSlice, // [BT*8, D]
    s_moe_dy_perm: SlabSlice, // [BT*8, D]
    s_moe_dh_perm: SlabSlice, // [BT*8, 384]
    s_moe_dgu_perm: SlabSlice, // [BT*8, 768]
    s_moe_dx_perm: SlabSlice, // [BT*8, D]
    s_moe_d_topk_w: SlabSlice, // [BT*8] f32
    s_moe_d_router_logits: SlabSlice, // [BT, 32] BF16
    s_eg_e: SlabSlice, // [BT, 96]
    s_eg_proj_e: SlabSlice, // [BT, D]
    s_eg_gate_lin: SlabSlice, // [BT, D]
    s_ple_e: SlabSlice, // [BT, 64]
    s_dh_cur: SlabSlice, // [BT, D]
    s_dh_res: SlabSlice, // [BT, D]
    s_dh_tmp: SlabSlice, // [BT, D]
    s_dh_tmp2: SlabSlice, // [BT, D]
    s_tmp_f32: SlabSlice, // [16384] f32 (for small norm/scale/bias/d_rel_proj FP32 grad reductions)
    s_drp_scratch: SlabSlice, // [64, 16, 1024] f32 partitioned d_rel_proj scratch (4 MB, kills H200 L2 atomic cliff!)
    s_bar_w_msg: SlabSlice, // [BT, 4, 2] f32 precomputed MessageAttnRes weights for HAS_WEIGHTS bar_bwd
    s_bar_w_mlp: SlabSlice, // [BT, 1, 5] f32 precomputed Pre-MLP BAR weights
    s_bar_w_attn: SlabSlice, // [BT, 3, 5] f32 precomputed Pre-Attn BAR weights
    s_fp8_a: SlabSlice, // FP8 scratch A
    s_fp8_b: SlabSlice, // FP8 scratch B
    s_fp8_c: SlabSlice, // FP8 scratch C
    s_moe_fp8_scratch: SlabSlice, // FP8 Grouped MoE scratch (when use_fp8_moe)

    // Scope B (CCE scratch + micro-batch dW_head staging when grad_accum > 1)
    s_cce_scratch: SlabSlice,
    s_dw_head_tmp: SlabSlice,

    // Scope C (NorMuon Newton-Schulz ping-pong buffers)
    s_muon_x: SlabSlice,
    s_muon_a: SlabSlice,
    s_muon_b: SlabSlice,

    // Pinned host staging for zero-stall async micro-batch copies & loss/count readback
    pin_in: [*]u32,
    pin_tgt: [*]u32,
    pin_loss: [*]f32,
    pin_slot_counts: [*]i32,
    // RLVR / GRPO / DAPO device & pinned host buffers
    rlvr_weights: SlabSlice,
    rlvr_old_logp: SlabSlice,
    rlvr_ref_logp: SlabSlice,
    rlvr_logp_out: SlabSlice,
    rlvr_stats_dev: SlabSlice,
    pin_rlvr_w: [*]f32,
    pin_rlvr_old_lp: [*]f32,
    pin_rlvr_ref_lp: [*]f32,
    pin_rlvr_lp_out: [*]f32,
    pin_rlvr_stats: [*]f32,
    save_acts_resolved: SaveActsMode,
    save_dense: bool,
    save_moe: bool,
    use_fp8_moe: bool,
    use_fused_rpb: bool,
    logp_only: bool = false,
    graph_captured: bool = false,
    step_count_host: usize = 0,
    steps_this_process: usize = 0,
    in_eval: bool = false,

    pub fn buildSchedule() [L_EFF]ScheduleEntry {
        var s: [L_EFF]ScheduleEntry = undefined;
        var idx: usize = 0;
        for (0..CORE_START) |li| {
            s[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx };
            idx += 1;
        }
        for (0..N_PASSES) |pass_i| {
            for (CORE_START..CORE_END) |li| {
                s[idx] = .{ .phys_layer = li, .pass_idx = pass_i, .slot_idx = idx };
                idx += 1;
            }
        }
        for (CORE_END..L_PHYS) |li| {
            s[idx] = .{ .phys_layer = li, .pass_idx = 0, .slot_idx = idx };
            idx += 1;
        }
        return s;
    }

    pub fn init(allocator: std.mem.Allocator, opts: Inkling2Options) !Inkling2Trainer {
        if (opts.precision != .bf16 and opts.precision != .fp8) {
            return error.UnsupportedInklingPrecision;
        }
        if (opts.batch == 0 or opts.seq < 2) {
            return error.InvalidBatchOrSeq;
        }
        const b = opts.batch;
        const t = opts.seq;
        const bt = b * t;
        const logp_only = opts.logp_only;
        const ga = if (logp_only) 1 else @max(opts.grad_accum, 1);
        const alloc_2d_v = (opts.optimizer != .normuon);

        const save_acts_resolved: SaveActsMode = if (logp_only) .minimal else switch (opts.save_acts) {
            .auto => if (b <= 16) .full else if (b <= 24) .dense else .minimal,
            else => opts.save_acts,
        };
        const save_dense = !logp_only and (save_acts_resolved == .dense or save_acts_resolved == .full);
        const save_moe = !logp_only and (save_acts_resolved == .full);
        const use_fp8_moe = if (logp_only) false else if (opts.force_fp8_moe) |f| (f and opts.precision == .fp8) else (opts.precision == .fp8);
        const use_fused_rpb = opts.use_fused_rpb;

        var p = SlabPlanner{};

        // === 1. WEIGHTS ===
        const w_start = p.totalBytes();
        const w_emb = p.reserveElems(u16, V_PADDED * D);
        const w_embed_norm = p.reserveElems(u16, D);
        const w_final_norm = p.reserveElems(u16, D);
        const w_unembed = p.reserveElems(u16, V_PADDED * D);
        var w_layers: [L_PHYS]LayerBf16 = undefined;
        for (0..L_PHYS) |li| w_layers[li] = reserveLayerBf16(&p, li, true);
        var w_engrams: [3]EngramBf16 = undefined;
        for (0..3) |ei| w_engrams[ei] = reserveEngramBf16(&p, true);

        var w_attn_q: [L_PHYS - 1]SlabSlice = undefined;
        for (1..L_PHYS) |li| w_attn_q[li - 1] = p.reserveElems(f32, if (isFullLayer(li)) 3 * D else D);
        var w_mlp_q: [L_PHYS]SlabSlice = undefined;
        for (0..L_PHYS) |li| w_mlp_q[li] = p.reserveElems(f32, D);
        const w_out_q = p.reserveElems(f32, D);
        var w_msg_q: [N_CORE]SlabSlice = undefined;
        for (0..N_CORE) |ci| w_msg_q[ci] = p.reserveElems(f32, 4 * D);
        var w_layers_f32: [L_PHYS]LayerF32 = undefined;
        for (0..L_PHYS) |li| w_layers_f32[li] = reserveLayerF32(&p, li);
        var w_engram_res_scale: [3]SlabSlice = undefined;
        for (0..3) |ei| w_engram_res_scale[ei] = p.reserveElems(f32, D);
        const w_loop_router_bias = p.reserveElems(f32, N_PASSES * N_CORE * E);
        const w_alpha_x0 = p.reserveElems(f32, L_PHYS);
        const w_alpha_backout = p.reserveElems(f32, 1);
        var gate_bias_f32: [L_PHYS]SlabSlice = undefined;
        for (0..L_PHYS) |li| gate_bias_f32[li] = p.reserveElems(f32, E);
        const weights_bytes = p.totalBytes() - w_start;

        // === 2. GRADIENTS (single contiguous region -> 1 memset per step; skipped in logp_only!) ===
        const g_start = p.totalBytes();
        const dw_emb = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, V_PADDED * D);
        const dw_embed_norm = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, D);
        const dw_final_norm = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, D);
        const dw_unembed = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, V_PADDED * D);
        var dw_layers: [L_PHYS]LayerBf16 = undefined;
        for (0..L_PHYS) |li| dw_layers[li] = if (logp_only) std.mem.zeroes(LayerBf16) else reserveLayerBf16(&p, li, true);
        var dw_engrams: [3]EngramBf16 = undefined;
        for (0..3) |ei| dw_engrams[ei] = if (logp_only) std.mem.zeroes(EngramBf16) else reserveEngramBf16(&p, true);
        const g_bf16_end = p.totalBytes();
        const grads_bf16_bytes = g_bf16_end - g_start;

        var dw_attn_q: [L_PHYS - 1]SlabSlice = undefined;
        for (1..L_PHYS) |li| dw_attn_q[li - 1] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, if (isFullLayer(li)) 3 * D else D);
        var dw_mlp_q: [L_PHYS]SlabSlice = undefined;
        for (0..L_PHYS) |li| dw_mlp_q[li] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
        const dw_out_q = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
        var dw_msg_q: [N_CORE]SlabSlice = undefined;
        for (0..N_CORE) |ci| dw_msg_q[ci] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, 4 * D);
        var dw_layers_f32: [L_PHYS]LayerF32 = undefined;
        for (0..L_PHYS) |li| dw_layers_f32[li] = if (logp_only) std.mem.zeroes(LayerF32) else reserveLayerF32(&p, li);
        var dw_engram_res_scale: [3]SlabSlice = undefined;
        for (0..3) |ei| dw_engram_res_scale[ei] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
        const dw_loop_router_bias = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, N_PASSES * N_CORE * E);
        const dw_alpha_x0 = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, L_PHYS);
        const dw_alpha_backout = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, 1);
        const grads_bytes = p.totalBytes() - g_start;
        const grads_f32_bytes = p.totalBytes() - g_bf16_end;

        // === 3. OPTIMIZER STATES (skipped in logp_only!) ===
        const o_start = p.totalBytes();
        const m_emb = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, V_PADDED * D);
        const v_emb = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, V_PADDED * D);
        const m_embed_norm = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, D);
        const v_embed_norm = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, D);
        const m_final_norm = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, D);
        const v_final_norm = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, D);
        const m_unembed = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, V_PADDED * D);
        const v_unembed = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, V_PADDED * D);
        var m_layers: [L_PHYS]LayerBf16 = undefined;
        var v_layers: [L_PHYS]LayerBf16 = undefined;
        for (0..L_PHYS) |li| {
            m_layers[li] = if (logp_only) std.mem.zeroes(LayerBf16) else reserveLayerBf16(&p, li, true);
            v_layers[li] = if (logp_only) std.mem.zeroes(LayerBf16) else reserveLayerBf16(&p, li, alloc_2d_v);
        }
        var m_engrams: [3]EngramBf16 = undefined;
        var v_engrams: [3]EngramBf16 = undefined;
        for (0..3) |ei| {
            m_engrams[ei] = if (logp_only) std.mem.zeroes(EngramBf16) else reserveEngramBf16(&p, true);
            v_engrams[ei] = if (logp_only) std.mem.zeroes(EngramBf16) else reserveEngramBf16(&p, alloc_2d_v);
        }
        var m_attn_q: [L_PHYS - 1]SlabSlice = undefined;
        var v_attn_q: [L_PHYS - 1]SlabSlice = undefined;
        for (1..L_PHYS) |li| {
            const cnt = if (isFullLayer(li)) 3 * D else D;
            m_attn_q[li - 1] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, cnt);
            v_attn_q[li - 1] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, cnt);
        }
        var m_mlp_q: [L_PHYS]SlabSlice = undefined;
        var v_mlp_q: [L_PHYS]SlabSlice = undefined;
        for (0..L_PHYS) |li| {
            m_mlp_q[li] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
            v_mlp_q[li] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
        }
        const m_out_q = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
        const v_out_q = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
        var m_msg_q: [N_CORE]SlabSlice = undefined;
        var v_msg_q: [N_CORE]SlabSlice = undefined;
        for (0..N_CORE) |ci| {
            m_msg_q[ci] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, 4 * D);
            v_msg_q[ci] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, 4 * D);
        }
        var m_layers_f32: [L_PHYS]LayerF32 = undefined;
        var v_layers_f32: [L_PHYS]LayerF32 = undefined;
        for (0..L_PHYS) |li| {
            m_layers_f32[li] = if (logp_only) std.mem.zeroes(LayerF32) else reserveLayerF32(&p, li);
            v_layers_f32[li] = if (logp_only) std.mem.zeroes(LayerF32) else reserveLayerF32(&p, li);
        }
        var m_engram_res_scale: [3]SlabSlice = undefined;
        var v_engram_res_scale: [3]SlabSlice = undefined;
        for (0..3) |ei| {
            m_engram_res_scale[ei] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
            v_engram_res_scale[ei] = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, D);
        }
        const m_loop_router_bias = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, N_PASSES * N_CORE * E);
        const v_loop_router_bias = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, N_PASSES * N_CORE * E);
        const m_alpha_x0 = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, L_PHYS);
        const v_alpha_x0 = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, L_PHYS);
        const m_alpha_backout = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, 1);
        const v_alpha_backout = if (logp_only) EMPTY_SLICE else p.reserveElems(f32, 1);
        const opt_bytes = p.totalBytes() - o_start;

        // === 4. PERSISTENT ACTIVATIONS (48 slots + block stacks) ===
        const a_start = p.totalBytes();
        const schedule = buildSchedule();
        const all_slot_counts = p.reserveElems(i32, L_EFF * E);
        var slots: [L_EFF]SlotActs = undefined;
        for (schedule, 0..) |se, si| {
            const li = se.phys_layer;
            const full = isFullLayer(li);
            const has_msg = isCoreLayer(li) and se.pass_idx >= 1;
            const sep_kv = has_msg or full;
            slots[si] = .{
                .h_in = p.reserveElems(u16, bt * D),
                .q = p.reserveElems(u16, bt * Q_DIM),
                .k = p.reserveElems(u16, bt * KV_DIM),
                .v = p.reserveElems(u16, bt * KV_DIM),
                .r = p.reserveElems(u16, bt * R_DIM),
                .sink = p.reserveElems(u16, bt * H),
                .o_attn = p.reserveElems(u16, bt * Q_DIM),
                .lse = p.reserveElems(f32, b * H * t),
                .residual = p.reserveElems(u16, bt * D),
                .h_pre_engram = if (engramSiteIdx(li) != null) p.reserveElems(u16, bt * D) else EMPTY_SLICE,
                .eg_gate_lin = if (save_dense and engramSiteIdx(li) != null) p.reserveElems(u16, bt * D) else EMPTY_SLICE,
                .router_logits = p.reserveElems(u16, bt * E),
                .topk_idx = p.reserveElems(i32, bt * TOP_K),
                .topk_weights = p.reserveElems(f32, bt * TOP_K),
                .expert_counts = sliceAt(all_slot_counts, si * E * @sizeOf(i32), E * @sizeOf(i32), E),
                .expert_offsets = p.reserveElems(i32, E + 1),
                .perm_tok = p.reserveElems(i32, bt * TOP_K),
                .perm_slot_of_tk = p.reserveElems(i32, bt * TOP_K),
                .q_in = if (save_dense) p.reserveElems(u16, bt * D) else EMPTY_SLICE,
                .k_in = if (save_dense and sep_kv) p.reserveElems(u16, bt * D) else EMPTY_SLICE,
                .v_in = if (save_dense and sep_kv) p.reserveElems(u16, bt * D) else EMPTY_SLICE,
                .q_lin = if (save_dense) p.reserveElems(u16, bt * Q_DIM) else EMPTY_SLICE,
                .k_lin = if (save_dense) p.reserveElems(u16, bt * KV_DIM) else EMPTY_SLICE,
                .k_ctx = if (save_dense) p.reserveElems(u16, bt * KV_DIM) else EMPTY_SLICE,
                .v_lin = if (save_dense) p.reserveElems(u16, bt * KV_DIM) else EMPTY_SLICE,
                .v_ctx = if (save_dense) p.reserveElems(u16, bt * KV_DIM) else EMPTY_SLICE,
                .r_lin = if (save_dense) p.reserveElems(u16, bt * R_DIM) else EMPTY_SLICE,
                .dw_dyn_k = if (save_dense and full) p.reserveElems(u16, bt * HKV * 4) else EMPTY_SLICE,
                .dw_dyn_v = if (save_dense and full) p.reserveElems(u16, bt * HKV * 4) else EMPTY_SLICE,
                .gate_pre = if (save_dense) p.reserveElems(u16, bt * Q_DIM) else EMPTY_SLICE,
                .attn_lin = if (save_dense) p.reserveElems(u16, bt * D) else EMPTY_SLICE,
                .mlp_in = if (save_dense) p.reserveElems(u16, bt * D) else EMPTY_SLICE,
                .mlp_pre_sconv = if (save_dense) p.reserveElems(u16, bt * D) else EMPTY_SLICE,
                .hub_gu = if (save_dense) p.reserveElems(u16, bt * 2 * D_HUB) else EMPTY_SLICE,
                .moe_gu_perm = if (save_moe) p.reserveElems(u16, bt * TOP_K * 2 * FF_EXP) else EMPTY_SLICE,
                .moe_y_perm = if (save_moe) p.reserveElems(u16, bt * TOP_K * D) else EMPTY_SLICE,
            };
        }
        const emb_raw = p.reserveElems(u16, bt * D);
        const x0 = p.reserveElems(u16, bt * D);
        const pre_loop_h = p.reserveElems(u16, bt * D);
        const h_pass0 = p.reserveElems(u16, bt * D);
        const h_pass1 = p.reserveElems(u16, bt * D);
        const h_pass2 = p.reserveElems(u16, bt * D);
        const h_after_23 = p.reserveElems(u16, bt * D);
        const h_final_bar = p.reserveElems(u16, bt * D);
        const h_final_norm = p.reserveElems(u16, bt * D);
        const nb_p0 = p.reserveElems(u16, 3 * bt * D);
        const nb_p1 = p.reserveElems(u16, 3 * bt * D);
        const nb_p2 = p.reserveElems(u16, 4 * bt * D);
        const d_nb_p0 = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, 3 * bt * D);
        const d_nb_p1 = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, 3 * bt * D);
        const d_nb_p2 = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, 4 * bt * D);
        const d_x0_accum = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, bt * D);
        const d_pre_loop_accum = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, bt * D);
        const d_prev_h_p0 = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, bt * D);
        const d_prev_h_p1 = if (logp_only) EMPTY_SLICE else p.reserveElems(u16, bt * D);
        const acts_bytes = p.totalBytes() - a_start;

        // === 5. INPUTS, SCALARS, FP8 STATES, CUBLASLT WORKSPACE ===
        const input_ids = p.reserveElems(u32, bt);
        const target_ids = p.reserveElems(u32, bt);
        const rlvr_weights = p.reserveElems(f32, bt);
        const rlvr_old_logp = p.reserveElems(f32, bt);
        const rlvr_ref_logp = p.reserveElems(f32, bt);
        const rlvr_logp_out = p.reserveElems(f32, bt);
        const rlvr_stats_dev = p.reserveElems(f32, 4);
        const loss_dev = p.reserveElems(f32, 1);
        const grad_norm_sq_dev = p.reserveElems(f32, 1);
        const clip_scale_dev = p.reserveElems(f32, 1);
        const step_counter_dev = p.reserveElems(u32, 1);
        const phys_counts_f32_dev = p.reserveElems(f32, L_PHYS * E);
        const phys_counts_i32_dev = p.reserveElems(i32, L_PHYS * E);
        const fp8_states = if (!logp_only and opts.precision == .fp8) p.reserveElems(f32, L_EFF * 8 * 6 * 4) else EMPTY_SLICE;
        const lt_workspace = p.reserveBytes(32 * 1024 * 1024);

        // === 6. LIVENESS-ALIASED SCRATCH ===
        var sp = ScratchPlanner{ .base_offset = p.totalBytes() };

        // Scope A: Per-layer forward & backward working buffers
        const mark_a = sp.beginScope();
        const s_ar_out = sp.allocElems(u16, 3 * bt * D);
        const s_msgs = sp.allocElems(u16, 4 * bt * D);
        const s_d_msgs = sp.allocElems(u16, 4 * bt * D);
        const s_d_ar = sp.allocElems(u16, 3 * bt * D);
        const s_q_in = sp.allocElems(u16, bt * D);
        const s_k_in = sp.allocElems(u16, bt * D);
        const s_v_in = sp.allocElems(u16, bt * D);
        const s_dq_in = sp.allocElems(u16, bt * D);
        const s_dk_in = sp.allocElems(u16, bt * D);
        const s_dv_in = sp.allocElems(u16, bt * D);
        const s_ctrl_hn = sp.allocElems(u16, bt * D);
        const s_ctrl_mn = sp.allocElems(u16, bt * D);
        const s_ctrl_gh = sp.allocElems(u16, bt * CTRL_RANK);
        const s_ctrl_fg = sp.allocElems(u16, bt * D);
        const s_ctrl_mg = sp.allocElems(u16, bt * D);
        const s_ctrl_h_pre = sp.allocElems(u16, 3 * bt * D);
        const s_q_lin = sp.allocElems(u16, bt * Q_DIM);
        const s_k_lin = sp.allocElems(u16, bt * KV_DIM);
        const s_k_ctx = sp.allocElems(u16, bt * KV_DIM);
        const s_v_lin = sp.allocElems(u16, bt * KV_DIM);
        const s_v_ctx = sp.allocElems(u16, bt * KV_DIM);
        const s_r_lin = sp.allocElems(u16, bt * R_DIM);
        const s_dw_dyn = sp.allocElems(u16, bt * HKV * 4);
        const s_d_dw_dyn = sp.allocElems(u16, bt * HKV * 4);
        const s_rel_logits = if (!use_fused_rpb) sp.allocElems(u16, bt * H * REL_EXTENT) else EMPTY_SLICE;
        const s_d_rel_logits = if (!use_fused_rpb) sp.allocElems(u16, bt * H * REL_EXTENT) else EMPTY_SLICE;
        const s_gate_pre = sp.allocElems(u16, bt * Q_DIM);
        const s_o_gated = sp.allocElems(u16, bt * Q_DIM);
        const s_attn_lin = sp.allocElems(u16, bt * D);
        const s_attn_out = sp.allocElems(u16, bt * D);
        const s_do = sp.allocElems(u16, bt * Q_DIM);
        const s_dq = sp.allocElems(u16, bt * Q_DIM);
        const s_dk = sp.allocElems(u16, bt * KV_DIM);
        const s_dv = sp.allocElems(u16, bt * KV_DIM);
        const s_dr = sp.allocElems(u16, bt * R_DIM);
        const s_d_sink = sp.allocElems(u16, bt * H);
        const s_attn_d = sp.allocElems(f32, b * H * t);
        const s_mlp_h_bar = sp.allocElems(u16, bt * D);
        const s_mlp_h = sp.allocElems(u16, bt * D);
        const s_mlp_in = sp.allocElems(u16, bt * D);
        const s_mlp_pre_sconv = sp.allocElems(u16, bt * D);
        const s_d_mlp_in = sp.allocElems(u16, bt * D);
        const s_hub_gu = sp.allocElems(u16, bt * 2 * D_HUB);
        const s_hub_act = sp.allocElems(u16, bt * D_HUB);
        const moe_tot = bt * TOP_K;
        const s_moe_x_perm = sp.allocElems(u16, moe_tot * D);
        const s_moe_gu_perm = sp.allocElems(u16, moe_tot * 2 * FF_EXP);
        const s_moe_h_perm = sp.allocElems(u16, moe_tot * FF_EXP);
        const s_moe_y_perm = sp.allocElems(u16, moe_tot * D);
        const s_moe_dy_perm = sp.allocElems(u16, moe_tot * D);
        const s_moe_dh_perm = sp.allocElems(u16, moe_tot * FF_EXP);
        const s_moe_dgu_perm = sp.allocElems(u16, moe_tot * 2 * FF_EXP);
        const s_moe_dx_perm = sp.allocElems(u16, moe_tot * D);
        const s_moe_d_topk_w = sp.allocElems(f32, moe_tot);
        const s_moe_d_router_logits = sp.allocElems(u16, bt * E);
        const s_eg_e = sp.allocElems(u16, bt * ENGRAM_3D);
        const s_eg_proj_e = sp.allocElems(u16, bt * D);
        const s_eg_gate_lin = sp.allocElems(u16, bt * D);
        const s_ple_e = sp.allocElems(u16, bt * D_PLE);
        const s_dh_cur = sp.allocElems(u16, bt * D);
        const s_dh_res = sp.allocElems(u16, bt * D);
        const s_dh_tmp = sp.allocElems(u16, bt * D);
        const s_dh_tmp2 = sp.allocElems(u16, bt * D);
        const s_tmp_f32 = sp.allocElems(f32, D_REL * REL_EXTENT); // 16384 floats = 64 KB (fits d_rel_proj_f32!)
        const drp_bytes = hal.osai_rpb_drp_scratch_bytes(D_REL, REL_EXTENT, 64);
        const s_drp_scratch = if (use_fused_rpb) sp.allocBytes(@max(drp_bytes, 256)) else EMPTY_SLICE;
        const s_bar_w_msg = sp.allocElems(f32, bt * 4 * 2);
        const s_bar_w_mlp = sp.allocElems(f32, bt * 1 * 5);
        const s_bar_w_attn = sp.allocElems(f32, bt * 3 * 5);
        const max_fp8_a = bt * Q_DIM;
        const max_fp8_b = @max(Q_DIM * D, bt * Q_DIM);
        const s_fp8_a = if (!logp_only and opts.precision == .fp8) sp.allocElems(u8, max_fp8_a) else EMPTY_SLICE;
        const s_fp8_b = if (!logp_only and opts.precision == .fp8) sp.allocElems(u8, max_fp8_b) else EMPTY_SLICE;
        const s_fp8_c = if (!logp_only and opts.precision == .fp8) sp.allocElems(u8, max_fp8_a) else EMPTY_SLICE;
        const moe_fp8_b1 = hal.osai_moe_fp8_scratch_bytes(E, @intCast(moe_tot), 2 * FF_EXP, D);
        const moe_fp8_b2 = hal.osai_moe_fp8_scratch_bytes(E, @intCast(moe_tot), D, FF_EXP);
        const moe_fp8_dw1 = hal.osai_moe_fp8_dw_scratch_bytes(E, @intCast(moe_tot), 2 * FF_EXP, D);
        const moe_fp8_dw2 = hal.osai_moe_fp8_dw_scratch_bytes(E, @intCast(moe_tot), D, FF_EXP);
        const moe_fp8_need = @max(@max(moe_fp8_b1, moe_fp8_b2), @max(moe_fp8_dw1, moe_fp8_dw2));
        const s_moe_fp8_scratch = if (use_fp8_moe) sp.allocBytes(@max(moe_fp8_need, 256)) else EMPTY_SLICE;
        sp.endScope(mark_a);

        // Scope B: Aligned Strided Cut-Cross-Entropy (V_stride = V_PADDED = 201024 -> 18x faster Hopper WGMMA!)
        const mark_b = sp.beginScope();
        const cce_bytes = hal.osai_inkling_cce_scratch_bytes_ex(@intCast(bt), @intCast(V_PADDED), @intCast(opts.cce_chunk_tokens));
        const s_cce_scratch = sp.allocBytes(@max(cce_bytes, 256));
        const s_dw_head_tmp = if (logp_only) EMPTY_SLICE else sp.allocElems(u16, V_PADDED * D);
        sp.endScope(mark_b);

        // Scope C: NorMuon Newton-Schulz ping-pong (aliases over Scope A & B!)
        const mark_c = sp.beginScope();
        const max_2d = Q_DIM * D;
        const max_s = D;
        const s_muon_x = if (!logp_only and opts.optimizer == .normuon) sp.allocElems(u16, max_2d) else EMPTY_SLICE;
        const s_muon_a = if (!logp_only and opts.optimizer == .normuon) sp.allocElems(u16, max_2d) else EMPTY_SLICE;
        const s_muon_b = if (!logp_only and opts.optimizer == .normuon) sp.allocElems(u16, max_s * max_s) else EMPTY_SLICE;
        sp.endScope(mark_c);

        const total_slab_bytes = p.totalBytes() + sp.high_water;
        try hal.check(hal.osai_cuda_set_device(opts.device_id));
        const slab_raw = hal.osai_cuda_malloc(total_slab_bytes) orelse return error.CudaOutOfMemory;
        errdefer hal.osai_cuda_free(slab_raw);
        const slab_base = @intFromPtr(slab_raw);

        const ctx = hal.osai_cuda_init(opts.device_id, lt_workspace.ptrAt(slab_base), lt_workspace.bytes) orelse return error.CudaInitFailed;
        errdefer hal.osai_cuda_destroy(ctx);
        try hal.check(hal.osai_cuda_memset_zero(ctx, slab_raw, total_slab_bytes));

        const pin_in: [*]u32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(ga * bt * @sizeOf(u32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_in));
        const pin_tgt: [*]u32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(ga * bt * @sizeOf(u32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_tgt));
        const pin_loss: [*]f32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(ga * @sizeOf(f32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_loss));
        const pin_slot_counts: [*]i32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(ga * L_EFF * E * @sizeOf(i32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_slot_counts));
        const pin_rlvr_w: [*]f32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt * @sizeOf(f32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_rlvr_w));
        const pin_rlvr_old_lp: [*]f32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt * @sizeOf(f32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_rlvr_old_lp));
        const pin_rlvr_ref_lp: [*]f32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt * @sizeOf(f32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_rlvr_ref_lp));
        const pin_rlvr_lp_out: [*]f32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(bt * @sizeOf(f32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_rlvr_lp_out));
        const pin_rlvr_stats: [*]f32 = @ptrCast(@alignCast(hal.osai_cuda_malloc_host_pinned(4 * @sizeOf(f32)) orelse return error.CudaOutOfMemory));
        errdefer hal.osai_cuda_free_host_pinned(@ptrCast(pin_rlvr_stats));

        var self = Inkling2Trainer{
            .allocator = allocator,
            .opts = opts,
            .ctx = ctx,
            .slab_raw = slab_raw,
            .slab_base = slab_base,
            .total_slab_bytes = total_slab_bytes,
            .weights_bytes = weights_bytes,
            .grads_bytes = grads_bytes,
            .opt_bytes = opt_bytes,
            .acts_bytes = acts_bytes,
            .scratch_bytes = sp.high_water,
            .grads_region_offset = g_start,
            .grads_region_bytes = grads_bytes,
            .grads_bf16_offset = g_start,
            .grads_bf16_bytes = grads_bf16_bytes,
            .grads_f32_offset = g_bf16_end,
            .grads_f32_bytes = grads_f32_bytes,
            .opt_region_offset = o_start,
            .opt_region_bytes = opt_bytes,
            .schedule = schedule,
            .w_emb = w_emb,
            .w_embed_norm = w_embed_norm,
            .w_final_norm = w_final_norm,
            .w_unembed = w_unembed,
            .w_layers = w_layers,
            .w_engrams = w_engrams,
            .w_attn_q = w_attn_q,
            .w_mlp_q = w_mlp_q,
            .w_out_q = w_out_q,
            .w_msg_q = w_msg_q,
            .w_layers_f32 = w_layers_f32,
            .w_engram_res_scale = w_engram_res_scale,
            .w_loop_router_bias = w_loop_router_bias,
            .w_alpha_x0 = w_alpha_x0,
            .w_alpha_backout = w_alpha_backout,
            .gate_bias_f32 = gate_bias_f32,
            .dw_emb = dw_emb,
            .dw_embed_norm = dw_embed_norm,
            .dw_final_norm = dw_final_norm,
            .dw_unembed = dw_unembed,
            .dw_layers = dw_layers,
            .dw_engrams = dw_engrams,
            .dw_attn_q = dw_attn_q,
            .dw_mlp_q = dw_mlp_q,
            .dw_out_q = dw_out_q,
            .dw_msg_q = dw_msg_q,
            .dw_layers_f32 = dw_layers_f32,
            .dw_engram_res_scale = dw_engram_res_scale,
            .dw_loop_router_bias = dw_loop_router_bias,
            .dw_alpha_x0 = dw_alpha_x0,
            .dw_alpha_backout = dw_alpha_backout,
            .m_emb = m_emb,
            .v_emb = v_emb,
            .m_embed_norm = m_embed_norm,
            .v_embed_norm = v_embed_norm,
            .m_final_norm = m_final_norm,
            .v_final_norm = v_final_norm,
            .m_unembed = m_unembed,
            .v_unembed = v_unembed,
            .m_layers = m_layers,
            .v_layers = v_layers,
            .m_engrams = m_engrams,
            .v_engrams = v_engrams,
            .m_attn_q = m_attn_q,
            .v_attn_q = v_attn_q,
            .m_mlp_q = m_mlp_q,
            .v_mlp_q = v_mlp_q,
            .m_out_q = m_out_q,
            .v_out_q = v_out_q,
            .m_msg_q = m_msg_q,
            .v_msg_q = v_msg_q,
            .m_layers_f32 = m_layers_f32,
            .v_layers_f32 = v_layers_f32,
            .m_engram_res_scale = m_engram_res_scale,
            .v_engram_res_scale = v_engram_res_scale,
            .m_loop_router_bias = m_loop_router_bias,
            .v_loop_router_bias = v_loop_router_bias,
            .m_alpha_x0 = m_alpha_x0,
            .v_alpha_x0 = v_alpha_x0,
            .m_alpha_backout = m_alpha_backout,
            .v_alpha_backout = v_alpha_backout,
            .slots = slots,
            .emb_raw = emb_raw,
            .x0 = x0,
            .pre_loop_h = pre_loop_h,
            .h_pass0 = h_pass0,
            .h_pass1 = h_pass1,
            .h_pass2 = h_pass2,
            .h_after_23 = h_after_23,
            .h_final_bar = h_final_bar,
            .h_final_norm = h_final_norm,
            .nb_p0 = nb_p0,
            .nb_p1 = nb_p1,
            .nb_p2 = nb_p2,
            .d_nb_p0 = d_nb_p0,
            .d_nb_p1 = d_nb_p1,
            .d_nb_p2 = d_nb_p2,
            .d_x0_accum = d_x0_accum,
            .d_pre_loop_accum = d_pre_loop_accum,
            .d_prev_h_p0 = d_prev_h_p0,
            .d_prev_h_p1 = d_prev_h_p1,
            .input_ids = input_ids,
            .target_ids = target_ids,
            .rlvr_weights = rlvr_weights,
            .rlvr_old_logp = rlvr_old_logp,
            .rlvr_ref_logp = rlvr_ref_logp,
            .rlvr_logp_out = rlvr_logp_out,
            .rlvr_stats_dev = rlvr_stats_dev,
            .loss_dev = loss_dev,
            .grad_norm_sq_dev = grad_norm_sq_dev,
            .clip_scale_dev = clip_scale_dev,
            .step_counter_dev = step_counter_dev,
            .all_slot_counts = all_slot_counts,
            .phys_counts_f32_dev = phys_counts_f32_dev,
            .phys_counts_i32_dev = phys_counts_i32_dev,
            .fp8_states = fp8_states,
            .lt_workspace = lt_workspace,
            .s_ar_out = s_ar_out,
            .s_msgs = s_msgs,
            .s_d_msgs = s_d_msgs,
            .s_d_ar = s_d_ar,
            .s_q_in = s_q_in,
            .s_k_in = s_k_in,
            .s_v_in = s_v_in,
            .s_dq_in = s_dq_in,
            .s_dk_in = s_dk_in,
            .s_dv_in = s_dv_in,
            .s_ctrl_hn = s_ctrl_hn,
            .s_ctrl_mn = s_ctrl_mn,
            .s_ctrl_gh = s_ctrl_gh,
            .s_ctrl_fg = s_ctrl_fg,
            .s_ctrl_mg = s_ctrl_mg,
            .s_ctrl_h_pre = s_ctrl_h_pre,
            .s_q_lin = s_q_lin,
            .s_k_lin = s_k_lin,
            .s_k_ctx = s_k_ctx,
            .s_v_lin = s_v_lin,
            .s_v_ctx = s_v_ctx,
            .s_r_lin = s_r_lin,
            .s_dw_dyn = s_dw_dyn,
            .s_d_dw_dyn = s_d_dw_dyn,
            .s_rel_logits = s_rel_logits,
            .s_d_rel_logits = s_d_rel_logits,
            .s_gate_pre = s_gate_pre,
            .s_o_gated = s_o_gated,
            .s_attn_lin = s_attn_lin,
            .s_attn_out = s_attn_out,
            .s_do = s_do,
            .s_dq = s_dq,
            .s_dk = s_dk,
            .s_dv = s_dv,
            .s_dr = s_dr,
            .s_d_sink = s_d_sink,
            .s_attn_d = s_attn_d,
            .s_mlp_h_bar = s_mlp_h_bar,
            .s_mlp_h = s_mlp_h,
            .s_mlp_in = s_mlp_in,
            .s_mlp_pre_sconv = s_mlp_pre_sconv,
            .s_d_mlp_in = s_d_mlp_in,
            .s_hub_gu = s_hub_gu,
            .s_hub_act = s_hub_act,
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
            .s_eg_e = s_eg_e,
            .s_eg_proj_e = s_eg_proj_e,
            .s_eg_gate_lin = s_eg_gate_lin,
            .s_ple_e = s_ple_e,
            .s_dh_cur = s_dh_cur,
            .s_dh_res = s_dh_res,
            .s_dh_tmp = s_dh_tmp,
            .s_dh_tmp2 = s_dh_tmp2,
            .s_tmp_f32 = s_tmp_f32,
            .s_drp_scratch = s_drp_scratch,
            .s_bar_w_msg = s_bar_w_msg,
            .s_bar_w_mlp = s_bar_w_mlp,
            .s_bar_w_attn = s_bar_w_attn,
            .s_fp8_a = s_fp8_a,
            .s_fp8_b = s_fp8_b,
            .s_fp8_c = s_fp8_c,
            .s_moe_fp8_scratch = s_moe_fp8_scratch,
            .s_cce_scratch = s_cce_scratch,
            .s_dw_head_tmp = s_dw_head_tmp,
            .s_muon_x = s_muon_x,
            .s_muon_a = s_muon_a,
            .s_muon_b = s_muon_b,
            .pin_in = pin_in,
            .pin_tgt = pin_tgt,
            .pin_loss = pin_loss,
            .pin_slot_counts = pin_slot_counts,
            .pin_rlvr_w = pin_rlvr_w,
            .pin_rlvr_old_lp = pin_rlvr_old_lp,
            .pin_rlvr_ref_lp = pin_rlvr_ref_lp,
            .pin_rlvr_lp_out = pin_rlvr_lp_out,
            .pin_rlvr_stats = pin_rlvr_stats,
            .save_acts_resolved = save_acts_resolved,
            .save_dense = save_dense,
            .save_moe = save_moe,
            .use_fp8_moe = use_fp8_moe,
            .use_fused_rpb = use_fused_rpb,
            .logp_only = logp_only,
            .in_eval = logp_only,
        };

        try self.loadCheckpoint(opts.resume_dir orelse opts.ckpt_dir);
        return self;
    }

    pub fn deinit(self: *Inkling2Trainer) void {
        if (self.graph_captured) {
            hal.osai_cuda_graph_destroy(self.ctx);
        }
        hal.osai_inkling_cce_plan_cache_clear();
        hal.osai_normuon_plan_cache_clear();
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_rlvr_stats));
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_rlvr_lp_out));
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_rlvr_ref_lp));
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_rlvr_old_lp));
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_rlvr_w));
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_slot_counts));
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_loss));
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_tgt));
        hal.osai_cuda_free_host_pinned(@ptrCast(self.pin_in));
        hal.osai_cuda_destroy(self.ctx);
        hal.osai_cuda_free(self.slab_raw);
    }

    inline fn ptr(self: *const Inkling2Trainer, sl: SlabSlice) *anyopaque {
        return sl.ptrAt(self.slab_base);
    }

    inline fn ptrOff(self: *const Inkling2Trainer, sl: SlabSlice, byte_off: usize) *anyopaque {
        return @ptrFromInt(self.slab_base + sl.offset + byte_off);
    }

    inline fn sliceAt(sl: SlabSlice, byte_off: usize, bytes: usize, elem_count: usize) SlabSlice {
        return .{ .offset = sl.offset + byte_off, .bytes = bytes, .elem_count = elem_count };
    }

    inline fn fp8StatePtr(self: *const Inkling2Trainer, slot_idx: usize, lin_idx: usize, role_idx: usize) ?*anyopaque {
        if (self.opts.precision != .fp8 or self.in_eval) return null;
        const idx = (slot_idx * 8 + lin_idx) * 6 + role_idx;
        return @ptrFromInt(self.slab_base + self.fp8_states.offset + idx * 16);
    }

    inline fn useFp8Dense(self: *const Inkling2Trainer) bool {
        return self.opts.precision == .fp8 and !self.in_eval;
    }

    inline fn useFp8MoEActive(self: *const Inkling2Trainer) bool {
        return self.use_fp8_moe and !self.in_eval;
    }

    fn moeFwd(self: *Inkling2Trainer, x_perm: SlabSlice, w: SlabSlice, offsets: SlabSlice, y_perm: SlabSlice, tot_i: c_int, n_out: c_int, k_in: c_int) !void {
        const stream = hal.osai_cuda_get_stream(self.ctx);
        if (self.useFp8MoEActive()) {
            try hal.check(hal.osai_moe_grouped_gemm_fp8_fwd(stream, self.ptr(x_perm), self.ptr(w), self.ptr(offsets), self.ptr(y_perm), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, E, tot_i, n_out, k_in));
        } else {
            try hal.check(hal.osai_moe_grouped_gemm_fwd(stream, self.ptr(x_perm), self.ptr(w), self.ptr(offsets), self.ptr(y_perm), E, tot_i, n_out, k_in));
        }
    }

    fn moeBwdDx(self: *Inkling2Trainer, dy_perm: SlabSlice, w: SlabSlice, offsets: SlabSlice, dx_perm: SlabSlice, tot_i: c_int, n_out: c_int, k_in: c_int) !void {
        const stream = hal.osai_cuda_get_stream(self.ctx);
        // Live H200 sm_90a bench: FP8 WGMMA crushes BF16 on w13 (K=2304 >= N=768: 1.65 vs 2.44ms),
        // while BF16 WGMMA beats FP8 on w2 (K=384 < N=2304: 1.13 vs 1.26ms due to dY quant traffic).
        if (self.useFp8MoEActive() and k_in >= n_out) {
            try hal.check(hal.osai_moe_grouped_gemm_fp8_bwd_dx(stream, self.ptr(dy_perm), self.ptr(w), self.ptr(offsets), self.ptr(dx_perm), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, E, tot_i, n_out, k_in));
        } else {
            try hal.check(hal.osai_moe_grouped_gemm_bwd_dx(stream, self.ptr(dy_perm), self.ptr(w), self.ptr(offsets), self.ptr(dx_perm), E, tot_i, n_out, k_in));
        }
    }

    fn uploadRaw(self: *Inkling2Trainer, view: st.SafetensorsView, name: []const u8, dst: SlabSlice) !void {
        const raw = view.getBytes(name) orelse {
            std.debug.print("[Inkling2] Missing safetensors key: {s}\n", .{name});
            return error.MissingSafetensorsKey;
        };
        if (raw.len != dst.bytes) {
            std.debug.print("[Inkling2] Size mismatch for {s}: file={d}, slab={d}\n", .{ name, raw.len, dst.bytes });
            return error.TensorByteLengthMismatch;
        }
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(dst), raw.ptr, raw.len));
    }

    fn uploadF32AsBf16(self: *Inkling2Trainer, view: st.SafetensorsView, name: []const u8, dst: SlabSlice) !void {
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
    pub fn loadCheckpoint(self: *Inkling2Trainer, ckpt_dir: []const u8) !void {
        var arena_alloc = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_alloc.deinit();
        const a = arena_alloc.allocator();

        const model_path = try std.fmt.allocPrint(a, "{s}/model.safetensors", .{ckpt_dir});
        const graft_path = try std.fmt.allocPrint(a, "{s}/osai_graft.safetensors", .{ckpt_dir});

        // Validate graft_config.json structural contract if present
        const gcfg_path = try std.fmt.allocPrint(a, "{s}/graft_config.json", .{ckpt_dir});
        if (std.fs.cwd().readFileAlloc(a, gcfg_path, 1024 * 1024)) |gcfg_raw| {
            const GraftCfgJson = struct {
                d_hub: usize = D_HUB,
                d_ple: usize = D_PLE,
                engram_buckets: usize = ENGRAM_BUCKETS,
                engram_d_head: usize = ENGRAM_DHEAD,
                ple_buckets: usize = PLE_BUCKETS,
                enable_engram_kv: bool = false,
                enable_engram_ple: bool = false,
                enable_copy_pointer: bool = false,
                enable_ouro_exit: bool = false,
            };
            const parsed = try std.json.parseFromSlice(GraftCfgJson, a, gcfg_raw, .{ .ignore_unknown_fields = true });
            defer parsed.deinit();
            const gc = parsed.value;
            if (gc.d_hub != D_HUB or gc.d_ple != D_PLE or gc.engram_buckets != ENGRAM_BUCKETS or
                gc.engram_d_head != ENGRAM_DHEAD or gc.ple_buckets != PLE_BUCKETS or
                gc.enable_engram_kv or gc.enable_engram_ple)
            {
                std.debug.print(
                    "[Inkling2] Unsupported graft_config.json layout (d_hub={d}, d_ple={d}, eg_buckets={d}, ple_buckets={d}, engram_kv={}, engram_ple={})\n",
                    .{ gc.d_hub, gc.d_ple, gc.engram_buckets, gc.ple_buckets, gc.enable_engram_kv, gc.enable_engram_ple },
                );
                return error.UnsupportedGraftConfig;
            }
            if ((gc.enable_copy_pointer or gc.enable_ouro_exit) and self.opts.rank == 0) {
                std.debug.print(
                    "  [Inkling2 Contract] Vocab LM-head active (copy_pointer={} / ouro_exit={} passthrough tensors preserved verbatim on export)\n",
                    .{ gc.enable_copy_pointer, gc.enable_ouro_exit },
                );
            }
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }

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

        // Pack middle_cycle_cross_pass_queries [24, D] & _kv_queries [24, D] -> msg_queries[12] of [4, D]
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
            if (isFullLayer(li)) {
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

            if (isCoreLayer(li)) {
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

            // OSAI Grafts per layer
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

        if (self.fp8_states.bytes > 0) {
            hal.osai_fp8_set_skip_bootstrap(0);
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.fp8_states), self.fp8_states.bytes));
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
    }

    // =========================================================================
    // Dense Linear Dispatch (BF16 or Hopper/Blackwell cuBLASLt WGMMA FP8)
    // =========================================================================
    fn denseFwd(self: *Inkling2Trainer, slot_idx: usize, lin_idx: usize, M: usize, N: usize, K: usize, X: SlabSlice, W: SlabSlice, Y: SlabSlice) !void {
        if (self.useFp8Dense()) {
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
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, @intCast(M), @intCast(N), @intCast(K), 1.0, self.ptr(X), self.ptr(W), 0.0, self.ptr(Y)));
        }
    }

    /// Recompute a linear forward output during backward WITHOUT advancing persistent FP8 delayed-scaling state.
    fn denseFwdRecompute(self: *Inkling2Trainer, M: usize, N: usize, K: usize, X: SlabSlice, W: SlabSlice, Y: SlabSlice) !void {
        if (self.useFp8Dense()) {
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
                null,
                null,
            ));
        } else {
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, @intCast(M), @intCast(N), @intCast(K), 1.0, self.ptr(X), self.ptr(W), 0.0, self.ptr(Y)));
        }
    }

    fn denseBwdDx(self: *Inkling2Trainer, slot_idx: usize, lin_idx: usize, M: usize, N: usize, K: usize, dY: SlabSlice, W: SlabSlice, dX: SlabSlice, accum_dx: bool) !void {
        if (self.useFp8Dense() and !accum_dx) {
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
        } else if (self.useFp8Dense() and accum_dx) {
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
                self.ptr(self.s_dh_tmp2),
                self.ptr(self.s_fp8_a),
                self.ptr(self.s_fp8_b),
                self.fp8StatePtr(slot_idx, lin_idx, 2),
                self.fp8StatePtr(slot_idx, lin_idx, 3),
            ));
            try hal.check(hal.osai_add_bf16_fast(hal.osai_cuda_get_stream(self.ctx), self.ptr(dX), self.ptr(self.s_dh_tmp2), self.ptr(dX), M * K));
        } else {
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, @intCast(M), @intCast(K), @intCast(N), 1.0, self.ptr(dY), self.ptr(W), if (accum_dx) 1.0 else 0.0, self.ptr(dX)));
        }
    }

    fn denseBwdDw(self: *Inkling2Trainer, slot_idx: usize, lin_idx: usize, M: usize, N: usize, K: usize, dY: SlabSlice, X: SlabSlice, dW: SlabSlice) !void {
        if (self.useFp8Dense()) {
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
                1.0,
                self.ptr(dW),
                self.ptr(self.s_fp8_a),
                self.ptr(self.s_fp8_b),
                self.fp8StatePtr(slot_idx, lin_idx, 4),
                self.fp8StatePtr(slot_idx, lin_idx, 5),
            ));
        } else {
            try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, @intCast(N), @intCast(K), @intCast(M), 1.0, self.ptr(dY), self.ptr(X), 1.0, self.ptr(dW)));
        }
    }

    fn denseBwdPair(self: *Inkling2Trainer, slot_idx: usize, lin_idx: usize, M: usize, N: usize, K: usize, dY: SlabSlice, W: SlabSlice, X: SlabSlice, dX: SlabSlice, dW: SlabSlice, accum_dx: bool) !void {
        if (self.useFp8Dense() and !accum_dx) {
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
                1.0,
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
            try self.denseBwdDx(slot_idx, lin_idx, M, N, K, dY, W, dX, accum_dx);
            try self.denseBwdDw(slot_idx, lin_idx, M, N, K, dY, X, dW);
        }
    }

    // =========================================================================
    // MessageGate Forward & Backward (Exact SPEC.md Sec. 3.4)
    // =========================================================================
    fn messageGateFwd(self: *Inkling2Trainer, cg: CtrlGroup, h_sl: SlabSlice, msg_sl: SlabSlice, out_sl: SlabSlice, reuse_hn: bool) !void {
        const bt: c_int = @intCast(self.opts.batch * self.opts.seq);
        const stream = hal.osai_cuda_get_stream(self.ctx);
        if (!reuse_hn) {
            try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(h_sl), self.ptr(self.s_ctrl_hn), null, bt, D, RMS_EPS));
        }
        try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(msg_sl), self.ptr(self.s_ctrl_mn), null, bt, D, RMS_EPS));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt, CTRL_RANK, D, 1.0, self.ptr(self.s_ctrl_hn), self.ptr(cg.down_h), 0.0, self.ptr(self.s_ctrl_gh)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt, CTRL_RANK, D, 1.0, self.ptr(self.s_ctrl_mn), self.ptr(cg.down_m), 1.0, self.ptr(self.s_ctrl_gh)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt, D, CTRL_RANK, 1.0, self.ptr(self.s_ctrl_gh), self.ptr(cg.forget_w), 0.0, self.ptr(self.s_ctrl_fg)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt, D, CTRL_RANK, 1.0, self.ptr(self.s_ctrl_gh), self.ptr(cg.gain_w), 0.0, self.ptr(self.s_ctrl_mg)));
        try hal.check(hal.osai_inkling_msggate_fwd(stream, self.ptr(h_sl), self.ptr(msg_sl), self.ptr(self.s_ctrl_fg), self.ptr(self.s_ctrl_mg), self.ptr(out_sl), bt, D));
    }

    /// Computes exact backward of MessageGate: outputs d_h (overwrite or +=) and d_msg (overwrite),
    /// and accumulates into `dcg.{down_h, down_m, forget_w, gain_w}`.
    /// When `recompute == false`, reuses live `s_ctrl_{hn,mn,gh,fg,mg}` produced by an immediately preceding `messageGateFwd`.
    fn messageGateBwd(
        self: *Inkling2Trainer,
        cg: CtrlGroup,
        dcg: CtrlGroup,
        h_sl: SlabSlice,
        msg_sl: SlabSlice,
        d_out_sl: SlabSlice,
        d_h_sl: SlabSlice,
        d_msg_sl: SlabSlice,
        accum_dh: bool,
        recompute: bool,
    ) !void {
        const bt_u = self.opts.batch * self.opts.seq;
        const bt: c_int = @intCast(bt_u);
        const stream = hal.osai_cuda_get_stream(self.ctx);
        if (recompute) {
            try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(h_sl), self.ptr(self.s_ctrl_hn), null, bt, D, RMS_EPS));
            try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(msg_sl), self.ptr(self.s_ctrl_mn), null, bt, D, RMS_EPS));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt, CTRL_RANK, D, 1.0, self.ptr(self.s_ctrl_hn), self.ptr(cg.down_h), 0.0, self.ptr(self.s_ctrl_gh)));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt, CTRL_RANK, D, 1.0, self.ptr(self.s_ctrl_mn), self.ptr(cg.down_m), 1.0, self.ptr(self.s_ctrl_gh)));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt, D, CTRL_RANK, 1.0, self.ptr(self.s_ctrl_gh), self.ptr(cg.forget_w), 0.0, self.ptr(self.s_ctrl_fg)));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt, D, CTRL_RANK, 1.0, self.ptr(self.s_ctrl_gh), self.ptr(cg.gain_w), 0.0, self.ptr(self.s_ctrl_mg)));
        }

        // msggate bwd: d_fg_pre -> s_ctrl_fg (safe in-place), d_mg_pre -> s_ctrl_mg (safe in-place),
        // d_h_direct -> s_dh_tmp, d_msg_direct -> d_msg_sl
        try hal.check(hal.osai_inkling_msggate_bwd(
            stream,
            self.ptr(h_sl),
            self.ptr(msg_sl),
            self.ptr(self.s_ctrl_fg),
            self.ptr(self.s_ctrl_mg),
            self.ptr(d_out_sl),
            self.ptr(self.s_dh_tmp),
            self.ptr(d_msg_sl),
            self.ptr(self.s_ctrl_fg),
            self.ptr(self.s_ctrl_mg),
            bt,
            D,
        ));
        if (accum_dh) {
            try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(d_h_sl), self.ptr(self.s_dh_tmp), self.ptr(d_h_sl), bt_u * D));
        } else {
            try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(d_h_sl), self.ptr(self.s_dh_tmp), 1.0, bt_u * D, 1));
        }

        // d_forget_w += d_fg_pre^T @ gh; d_gain_w += d_mg_pre^T @ gh
        try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, D, CTRL_RANK, bt, 1.0, self.ptr(self.s_ctrl_fg), self.ptr(self.s_ctrl_gh), 1.0, self.ptr(dcg.forget_w)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, D, CTRL_RANK, bt, 1.0, self.ptr(self.s_ctrl_mg), self.ptr(self.s_ctrl_gh), 1.0, self.ptr(dcg.gain_w)));

        // d_gh = d_fg_pre @ forget_w + d_mg_pre @ gain_w (reuse s_ctrl_gh!)
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt, CTRL_RANK, D, 1.0, self.ptr(self.s_ctrl_fg), self.ptr(cg.forget_w), 0.0, self.ptr(self.s_ctrl_gh)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt, CTRL_RANK, D, 1.0, self.ptr(self.s_ctrl_mg), self.ptr(cg.gain_w), 1.0, self.ptr(self.s_ctrl_gh)));

        // d_down_h += d_gh^T @ hn; d_down_m += d_gh^T @ mn
        try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, CTRL_RANK, D, bt, 1.0, self.ptr(self.s_ctrl_gh), self.ptr(self.s_ctrl_hn), 1.0, self.ptr(dcg.down_h)));
        try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, CTRL_RANK, D, bt, 1.0, self.ptr(self.s_ctrl_gh), self.ptr(self.s_ctrl_mn), 1.0, self.ptr(dcg.down_m)));

        // d_hn = d_gh @ down_h -> unweighted_rmsnorm_bwd += d_h_sl
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt, D, CTRL_RANK, 1.0, self.ptr(self.s_ctrl_gh), self.ptr(cg.down_h), 0.0, self.ptr(self.s_ctrl_fg)));
        try hal.check(hal.osai_inkling_unweighted_rmsnorm_bwd(stream, self.ptr(h_sl), null, self.ptr(self.s_ctrl_fg), self.ptr(d_h_sl), bt, D, RMS_EPS, 1));

        // d_mn = d_gh @ down_m -> unweighted_rmsnorm_bwd += d_msg_sl
        try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt, D, CTRL_RANK, 1.0, self.ptr(self.s_ctrl_gh), self.ptr(cg.down_m), 0.0, self.ptr(self.s_ctrl_mg)));
        try hal.check(hal.osai_inkling_unweighted_rmsnorm_bwd(stream, self.ptr(msg_sl), null, self.ptr(self.s_ctrl_mg), self.ptr(d_msg_sl), bt, D, RMS_EPS, 1));
    }

    /// Return the block stack slice & S count BEFORE layer `se` runs its pre-attention BAR.
    fn nbBefore(self: *const Inkling2Trainer, se: ScheduleEntry) struct { nb: SlabSlice, d_nb: SlabSlice, s: usize } {
        const li = se.phys_layer;
        if (li < CORE_START) {
            return .{ .nb = self.nb_p0, .d_nb = self.d_nb_p0, .s = if (li == 0) 0 else 1 };
        }
        if (li < CORE_END) {
            const nb = switch (se.pass_idx) {
                0 => self.nb_p0,
                1 => self.nb_p1,
                else => self.nb_p2,
            };
            const d_nb = switch (se.pass_idx) {
                0 => self.d_nb_p0,
                1 => self.d_nb_p1,
                else => self.d_nb_p2,
            };
            const s: usize = if (li == 6) 1 else if (li <= 12) 2 else 3;
            return .{ .nb = nb, .d_nb = d_nb, .s = s };
        }
        // Coda 18..23
        return .{ .nb = self.nb_p2, .d_nb = self.d_nb_p2, .s = if (li == 18) 3 else 4 };
    }

    /// Return the block stack slice & S count AFTER boundary push (used by Pre-MLP BAR).
    fn nbForMlp(self: *const Inkling2Trainer, se: ScheduleEntry) struct { nb: SlabSlice, d_nb: SlabSlice, s: usize } {
        const b = self.nbBefore(se);
        return .{ .nb = b.nb, .d_nb = b.d_nb, .s = b.s + (if (isBoundaryLayer(se.phys_layer)) @as(usize, 1) else 0) };
    }

    /// Return prev-pass `(normed_prev_blocks [1, BT, D], prev_h [BT, D])` for core pass 1 or 2.
    fn prevPassCtx(self: *const Inkling2Trainer, pass_idx: usize) struct { nb: SlabSlice, d_nb: SlabSlice, h: SlabSlice, d_h: SlabSlice } {
        const bt_d_bytes = self.opts.batch * self.opts.seq * D * 2;
        const bt_d_elems = self.opts.batch * self.opts.seq * D;
        if (pass_idx == 1) {
            return .{
                .nb = sliceAt(self.nb_p0, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems),
                .d_nb = sliceAt(self.d_nb_p0, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems),
                .h = self.h_pass0,
                .d_h = self.d_prev_h_p0,
            };
        }
        return .{
            .nb = sliceAt(self.nb_p1, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems),
            .d_nb = sliceAt(self.d_nb_p1, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems),
            .h = self.h_pass1,
            .d_h = self.d_prev_h_p1,
        };
    }

    // =========================================================================
    // EXACT FORWARD PASS (48 Effective Layers + All OSAI Grafts -> h_final_norm)
    // =========================================================================
    pub fn recordForwardPass(self: *Inkling2Trainer) !void {
        @setEvalBranchQuota(50000);
        const b_i: c_int = @intCast(self.opts.batch);
        const t_i: c_int = @intCast(self.opts.seq);
        const bt = self.opts.batch * self.opts.seq;
        const bt_i: c_int = @intCast(bt);
        const bt_d_bytes = bt * D * 2;
        const bt_d_elems = bt * D;
        const stream = hal.osai_cuda_get_stream(self.ctx);

        // 0. Embedding + embed_norm -> x0
        try hal.check(hal.osai_embed_fwd(self.ctx, self.ptr(self.input_ids), self.ptr(self.w_emb), self.ptr(self.emb_raw), bt_i, D));
        try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(self.emb_raw), self.ptr(self.w_embed_norm), self.ptr(self.x0), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
        try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.slots[0].h_in), self.ptr(self.x0), 1.0, bt_d_elems, 1));

        // Precompute B0 = rms_norm(x0) directly into slot 0 of nb_p0, nb_p1, nb_p2!
        try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(self.x0), self.ptr(self.nb_p0), null, bt_i, D, RMS_EPS));
        try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.nb_p1), self.ptr(self.nb_p0), 1.0, bt_d_elems, 1));
        try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.nb_p2), self.ptr(self.nb_p0), 1.0, bt_d_elems, 1));

        for (self.schedule, 0..) |se, si| {
            const li = se.phys_layer;
            const lw = self.w_layers[li];
            const lf = self.w_layers_f32[li];
            const sl = self.slots[si];
            const full = isFullLayer(li);
            const has_msg = isCoreLayer(li) and se.pass_idx >= 1;

            // Loop pass handoff: reset h_in to pre_loop_h at start of pass 1 and pass 2
            if (li == CORE_START and se.pass_idx >= 1) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sl.h_in), self.ptr(self.pre_loop_h), 1.0, bt_d_elems, 1));
            }
            // Boundary push at li == 6 (B1 = rms_norm(pre_loop_h)), li == 12 (B2_p{p}), li == 18 (B3)
            if (li == 6 and se.pass_idx == 0) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.pre_loop_h), self.ptr(sl.h_in), 1.0, bt_d_elems, 1));
                try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(self.pre_loop_h), self.ptrOff(self.nb_p0, bt_d_bytes), null, bt_i, D, RMS_EPS));
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptrOff(self.nb_p1, bt_d_bytes), self.ptrOff(self.nb_p0, bt_d_bytes), 1.0, bt_d_elems, 1));
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptrOff(self.nb_p2, bt_d_bytes), self.ptrOff(self.nb_p0, bt_d_bytes), 1.0, bt_d_elems, 1));
            } else if (li == 12) {
                const nb_dst = switch (se.pass_idx) {
                    0 => self.nb_p0,
                    1 => self.nb_p1,
                    else => self.nb_p2,
                };
                try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(sl.h_in), self.ptrOff(nb_dst, 2 * bt_d_bytes), null, bt_i, D, RMS_EPS));
            } else if (li == 18) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.h_pass2), self.ptr(sl.h_in), 1.0, bt_d_elems, 1));
                try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(sl.h_in), self.ptrOff(self.nb_p2, 3 * bt_d_bytes), null, bt_i, D, RMS_EPS));
            }

            // 1. Pre-attention BAR -> s_ar_out ([1 or 3, BT, D])
            const nb_pre = self.nbBefore(se);
            const ar0 = sliceAt(self.s_ar_out, 0, bt_d_bytes, bt_d_elems);
            const ar1 = sliceAt(self.s_ar_out, bt_d_bytes, bt_d_bytes, bt_d_elems);
            const ar2 = sliceAt(self.s_ar_out, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);
            if (li == 0) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(ar0), self.ptr(sl.h_in), 1.0, bt_d_elems, 1));
            } else {
                const q_cnt: c_int = if (full) 3 else 1;
                try hal.check(hal.osai_inkling_bar_fwd(
                    stream,
                    self.ptr(nb_pre.nb),
                    self.ptr(sl.h_in),
                    self.ptr(self.w_attn_q[li - 1]),
                    self.ptr(self.s_ar_out),
                    null,
                    bt_i,
                    D,
                    @intCast(nb_pre.s),
                    q_cnt,
                    1,
                    RMS_EPS,
                ));
            }

            // 2. Optional MessageAttnRes + MessageGates -> q_in_dst, k_in_dst, v_in_dst
            const q_in_dst = if (self.save_dense) sl.q_in else self.s_q_in;
            const k_in_dst = if (self.save_dense and (has_msg or full)) sl.k_in else self.s_k_in;
            const v_in_dst = if (self.save_dense and (has_msg or full)) sl.v_in else self.s_v_in;
            if (has_msg) {
                const prev = self.prevPassCtx(se.pass_idx);
                try hal.check(hal.osai_inkling_bar_fwd(
                    stream,
                    self.ptr(prev.nb),
                    self.ptr(prev.h),
                    self.ptr(self.w_msg_q[li - CORE_START]),
                    self.ptr(self.s_msgs),
                    null,
                    bt_i,
                    D,
                    1,
                    4,
                    1,
                    RMS_EPS,
                ));
                const msg0 = sliceAt(self.s_msgs, 0, bt_d_bytes, bt_d_elems);
                const msg1 = sliceAt(self.s_msgs, bt_d_bytes, bt_d_bytes, bt_d_elems);
                const msg2 = sliceAt(self.s_msgs, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                const hq_src = ar0;
                const hk_src = if (full) ar1 else ar0;
                const hv_src = if (full) ar2 else ar0;
                const q_norm_w = if (full) lw.q_norm else lw.attn_norm;
                const k_norm_w = if (full) lw.k_norm else lw.attn_norm;
                const v_norm_w = if (full) lw.v_norm else lw.attn_norm;
                try self.messageGateFwd(lw.ctrls[0], hq_src, msg0, self.s_dh_tmp, false);
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(self.s_dh_tmp), self.ptr(q_norm_w), self.ptr(q_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                try self.messageGateFwd(lw.ctrls[1], hk_src, msg1, self.s_dh_tmp, !full);
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(self.s_dh_tmp), self.ptr(k_norm_w), self.ptr(k_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                try self.messageGateFwd(lw.ctrls[2], hv_src, msg2, self.s_dh_tmp, !full);
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(self.s_dh_tmp), self.ptr(v_norm_w), self.ptr(v_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
            } else {
                if (full) {
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar0), self.ptr(lw.q_norm), self.ptr(q_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar1), self.ptr(lw.k_norm), self.ptr(k_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar2), self.ptr(lw.v_norm), self.ptr(v_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                } else {
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar0), self.ptr(lw.attn_norm), self.ptr(q_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                }
            }
            const k_in_sl = if (has_msg or full) k_in_dst else q_in_dst;
            const v_in_sl = if (has_msg or full) v_in_dst else q_in_dst;

            // 3. Self-Attention (L2Clip + tau + ShortConv + FastRPB + Dynamic Sink + O_gate + Wo + attn_sconv)
            const q_lin_dst = if (self.save_dense) sl.q_lin else self.s_q_lin;
            const k_lin_dst = if (self.save_dense) sl.k_lin else self.s_k_lin;
            const k_ctx_dst = if (self.save_dense) sl.k_ctx else self.s_k_ctx;
            const v_lin_dst = if (self.save_dense) sl.v_lin else self.s_v_lin;
            const v_ctx_dst = if (self.save_dense) sl.v_ctx else self.s_v_ctx;
            const r_lin_dst = if (self.save_dense) sl.r_lin else self.s_r_lin;
            const dw_dyn_k_dst = if (self.save_dense and full) sl.dw_dyn_k else self.s_dw_dyn;
            const dw_dyn_v_dst = if (self.save_dense and full) sl.dw_dyn_v else self.s_dw_dyn;
            const gate_pre_dst = if (self.save_dense) sl.gate_pre else self.s_gate_pre;
            const attn_lin_dst = if (self.save_dense) sl.attn_lin else self.s_attn_lin;

            const tau_alpha: f32 = if (full) LOG_ALPHA else 0.0;
            try self.denseFwd(si, 0, bt, Q_DIM, D, q_in_dst, lw.wq, q_lin_dst);
            try hal.check(hal.osai_l2_clip_fwd(stream, self.ptr(q_lin_dst), self.ptr(lw.q_clip_scale), self.ptr(sl.q), b_i, t_i, H, DH, QK_CLIP_THR, 0, tau_alpha, N_FLOOR));

            try self.denseFwd(si, 1, bt, KV_DIM, D, k_in_sl, lw.wk, k_lin_dst);
            if (full) {
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, HKV * 4, D, 1.0, self.ptr(k_in_sl), self.ptr(lw.k_weight_proj), 0.0, self.ptr(dw_dyn_k_dst)));
                try hal.check(hal.osai_inkling_sconv_dyn_fwd(stream, self.ptr(k_lin_dst), self.ptr(lw.k_static_w), self.ptr(dw_dyn_k_dst), self.ptr(k_ctx_dst), b_i, t_i, HKV, DH));
            } else {
                try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(k_lin_dst), self.ptr(lf.k_sconv_w), self.ptr(k_ctx_dst), b_i, t_i, KV_DIM));
            }
            try hal.check(hal.osai_l2_clip_fwd(stream, self.ptr(k_ctx_dst), null, self.ptr(sl.k), b_i, t_i, HKV, DH, QK_CLIP_THR, 0, 0.0, N_FLOOR));

            try self.denseFwd(si, 2, bt, KV_DIM, D, v_in_sl, lw.wv, v_lin_dst);
            if (full) {
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, HKV * 4, D, 1.0, self.ptr(v_in_sl), self.ptr(lw.v_weight_proj), 0.0, self.ptr(dw_dyn_v_dst)));
                try hal.check(hal.osai_inkling_sconv_dyn_fwd(stream, self.ptr(v_lin_dst), self.ptr(lw.v_static_w), self.ptr(dw_dyn_v_dst), self.ptr(v_ctx_dst), b_i, t_i, HKV, DH));
            } else {
                try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(v_lin_dst), self.ptr(lf.v_sconv_w), self.ptr(v_ctx_dst), b_i, t_i, KV_DIM));
            }
            try hal.check(hal.osai_inkling_unweighted_rmsnorm_fwd(stream, self.ptr(v_ctx_dst), self.ptr(sl.v), null, @intCast(bt * HKV), DH, RMS_EPS));

            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, R_DIM, D, 1.0, self.ptr(q_in_dst), self.ptr(lw.wr), 0.0, self.ptr(r_lin_dst)));
            try hal.check(hal.osai_l2_clip_fwd(stream, self.ptr(r_lin_dst), self.ptr(lw.rel_clip_scale), self.ptr(sl.r), b_i, t_i, H, D_REL, REL_CLIP_THR, 0, tau_alpha, N_FLOOR));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, H, D, 1.0, self.ptr(q_in_dst), self.ptr(lw.sink_proj), 0.0, self.ptr(sl.sink)));

            const win: c_int = if (full) 0 else SWA_WIN;
            if (self.use_fused_rpb) {
                try hal.check(hal.osai_rpb_attn_fwd_fused_rel(stream, self.ptr(sl.q), self.ptr(sl.k), self.ptr(sl.v), self.ptr(sl.r), self.ptr(lw.rel_proj), self.ptr(sl.sink), self.ptr(sl.o_attn), self.ptr(sl.lse), b_i, t_i, H, HKV, DH, D_REL, REL_EXTENT, win));
            } else {
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, @intCast(bt * H), REL_EXTENT, D_REL, 1.0, self.ptr(sl.r), self.ptr(lw.rel_proj), 0.0, self.ptr(self.s_rel_logits)));
                try hal.check(hal.osai_rpb_attn_fwd(stream, self.ptr(sl.q), self.ptr(sl.k), self.ptr(sl.v), self.ptr(self.s_rel_logits), self.ptr(sl.sink), self.ptr(sl.o_attn), self.ptr(sl.lse), b_i, t_i, H, HKV, DH, REL_EXTENT, win));
            }

            try self.denseFwd(si, 3, bt, Q_DIM, D, q_in_dst, lw.gate_attn, gate_pre_dst);
            try hal.check(hal.osai_inkling_ogate_fwd(stream, self.ptr(sl.o_attn), self.ptr(gate_pre_dst), self.ptr(self.s_o_gated), bt * Q_DIM));
            try self.denseFwd(si, 4, bt, D, Q_DIM, self.s_o_gated, lw.wo, attn_lin_dst);
            try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(attn_lin_dst), self.ptr(lf.attn_sconv_w), self.ptr(self.s_attn_out), b_i, t_i, D));

            // 4. Block boundary residual rule
            if (isBoundaryLayer(li)) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sl.residual), self.ptr(self.s_attn_out), 1.0, bt_d_elems, 1));
            } else {
                try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(sl.h_in), self.ptr(self.s_attn_out), self.ptr(sl.residual), bt_d_elems));
            }

            // 5. Pre-MLP BAR + optional MLP MessageGate + mlp_norm
            const mlp_in_dst = if (self.save_dense) sl.mlp_in else self.s_mlp_in;
            const mlp_pre_sconv_dst = if (self.save_dense) sl.mlp_pre_sconv else self.s_mlp_pre_sconv;
            const hub_gu_dst = if (self.save_dense) sl.hub_gu else self.s_hub_gu;
            const moe_gu_dst = if (self.save_moe) sl.moe_gu_perm else self.s_moe_gu_perm;
            const moe_y_dst = if (self.save_moe) sl.moe_y_perm else self.s_moe_y_perm;

            const nb_mlp = self.nbForMlp(se);
            try hal.check(hal.osai_inkling_bar_fwd(
                stream,
                self.ptr(nb_mlp.nb),
                self.ptr(sl.residual),
                self.ptr(self.w_mlp_q[li]),
                self.ptr(self.s_mlp_h_bar),
                null,
                bt_i,
                D,
                @intCast(nb_mlp.s),
                1,
                1,
                RMS_EPS,
            ));
            if (has_msg) {
                const msg3 = sliceAt(self.s_msgs, 3 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                try self.messageGateFwd(lw.ctrls[3], self.s_mlp_h_bar, msg3, self.s_mlp_h, false);
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(self.s_mlp_h), self.ptr(lw.mlp_norm), self.ptr(mlp_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
            } else {
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(self.s_mlp_h_bar), self.ptr(lw.mlp_norm), self.ptr(mlp_in_dst), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
            }

            // 6. Sparse MoE (32E / Top-8, Interleaved SITU) + SharedSwiGLUHub + mlp_sconv
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, E, D, 1.0, self.ptr(mlp_in_dst), self.ptr(lw.gate_w), 0.0, self.ptr(sl.router_logits)));
            if (isCoreLayer(li)) {
                const rb_off = (se.pass_idx * N_CORE + (li - CORE_START)) * E * @sizeOf(f32);
                try hal.check(hal.osai_inkling_add_row_bias_fwd(stream, self.ptr(sl.router_logits), self.ptrOff(self.w_loop_router_bias, rb_off), self.ptr(sl.router_logits), bt_i, E));
            }
            try hal.check(hal.osai_moe_router_topk_fwd(stream, self.ptr(sl.router_logits), self.ptr(self.gate_bias_f32[li]), self.ptr(sl.topk_idx), self.ptr(sl.topk_weights), self.ptr(sl.expert_counts), self.ptr(sl.expert_offsets), self.ptr(sl.perm_tok), self.ptr(sl.perm_slot_of_tk), bt_i, E, TOP_K, ROUTE_SCALE, 1));
            const tot_i: c_int = @intCast(bt * TOP_K);
            if (self.useFp8MoEActive()) {
                // Fused Gather + FP8 Quant + Hopper WGMMA Grouped FP8 GEMM (zero X_perm_bf16 HBM round-trip!)
                try hal.check(hal.osai_moe_grouped_gemm_fp8_gather_fwd(
                    stream,
                    self.ptr(mlp_in_dst),
                    self.ptr(sl.perm_tok),
                    self.ptr(lw.w13),
                    self.ptr(sl.expert_offsets),
                    self.ptr(moe_gu_dst),
                    self.ptr(self.s_moe_fp8_scratch),
                    self.s_moe_fp8_scratch.bytes,
                    bt_i,
                    E,
                    TOP_K,
                    2 * FF_EXP,
                    D,
                ));
            } else {
                try hal.check(hal.osai_moe_gather_tokens(stream, self.ptr(mlp_in_dst), self.ptr(sl.perm_tok), self.ptr(self.s_moe_x_perm), bt_i, D, TOP_K));
                try self.moeFwd(self.s_moe_x_perm, lw.w13, sl.expert_offsets, moe_gu_dst, tot_i, 2 * FF_EXP, D);
            }
            try hal.check(hal.osai_inkling_situ_interleaved_fwd(stream, self.ptr(moe_gu_dst), self.ptr(self.s_moe_h_perm), tot_i, FF_EXP, GATE_SOFTCAP, UP_SOFTCAP));
            try self.moeFwd(self.s_moe_h_perm, lw.w2, sl.expert_offsets, moe_y_dst, tot_i, D, FF_EXP);
            try hal.check(hal.osai_moe_scatter_combine_fwd(stream, self.ptr(moe_y_dst), self.ptr(sl.topk_weights), self.ptr(sl.perm_slot_of_tk), self.ptr(mlp_pre_sconv_dst), bt_i, D, TOP_K));

            // SharedSwiGLUHub
            try self.denseFwd(si, 5, bt, 2 * D_HUB, D, mlp_in_dst, lw.hub_gu, hub_gu_dst);
            try hal.check(hal.osai_inkling_silu_mul_fwd(stream, self.ptr(hub_gu_dst), self.ptr(self.s_hub_act), bt_i, D_HUB));
            try self.denseFwd(si, 6, bt, D, D_HUB, self.s_hub_act, lw.hub_down, self.s_dh_tmp);
            try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(mlp_pre_sconv_dst), self.ptr(self.s_dh_tmp), self.ptr(mlp_pre_sconv_dst), bt_d_elems));

            // mlp_sconv + residual add -> next_h
            try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(mlp_pre_sconv_dst), self.ptr(lf.mlp_sconv_w), self.ptr(self.s_dh_tmp), b_i, t_i, D));
            const out_sl = if (si + 1 < L_EFF) self.slots[si + 1].h_in else self.h_after_23;
            try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(sl.residual), self.ptr(self.s_dh_tmp), self.ptr(out_sl), bt_d_elems));

            // 7. Post-layer OSAI Grafts (exact order: Engram -> PLE -> X0 -> Backout)
            if (engramSiteIdx(li)) |ei| {
                const eg = self.w_engrams[ei];
                const eg_gate_dst = if (self.save_dense) sl.eg_gate_lin else self.s_eg_gate_lin;
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(sl.h_pre_engram), self.ptr(out_sl), 1.0, bt_d_elems, 1));
                try hal.check(hal.osai_inkling_engram_gather_fwd(stream, self.ptr(self.input_ids), self.ptr(eg.tab_bi), self.ptr(eg.tab_tri), self.ptr(eg.tab_skip), self.ptr(self.s_eg_e), b_i, t_i, ENGRAM_BUCKETS, ENGRAM_DHEAD));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, D, ENGRAM_3D, 1.0, self.ptr(self.s_eg_e), self.ptr(eg.proj), 0.0, self.ptr(self.s_eg_proj_e)));
                try self.denseFwd(si, 7, bt, D, D, sl.h_pre_engram, eg.gate_proj_w, eg_gate_dst);
                try hal.check(hal.osai_inkling_engram_inject_fwd(stream, self.ptr(sl.h_pre_engram), self.ptr(eg_gate_dst), self.ptr(eg.gate_proj_b), self.ptr(self.s_eg_proj_e), self.ptr(self.w_engram_res_scale[ei]), self.ptr(out_sl), bt_i, D, 0));
            }
            // PLE
            try hal.check(hal.osai_inkling_ple_gather_fwd(stream, self.ptr(self.input_ids), self.ptr(lw.ple_emb), self.ptr(self.s_ple_e), bt_i, PLE_BUCKETS, D_PLE));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, D, D_PLE, 1.0, self.ptr(self.s_ple_e), self.ptr(lw.ple_proj), 1.0, self.ptr(out_sl)));
            // X0
            try hal.check(hal.osai_inkling_scaled_add_fwd(stream, self.ptr(out_sl), self.ptr(self.x0), self.ptrOff(self.w_alpha_x0, li * @sizeOf(f32)), 1.0, self.ptr(out_sl), bt_d_elems));
            // Save pass 0 / pass 1 final hidden states
            if (li == CORE_END - 1 and se.pass_idx == 0) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.h_pass0), self.ptr(out_sl), 1.0, bt_d_elems, 1));
            } else if (li == CORE_END - 1 and se.pass_idx == 1) {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.h_pass1), self.ptr(out_sl), 1.0, bt_d_elems, 1));
            }
            // Backout at final layer 23
            if (li == L_PHYS - 1) {
                try hal.check(hal.osai_inkling_scaled_add_fwd(stream, self.ptr(out_sl), self.ptr(self.h_pass0), self.ptr(self.w_alpha_backout), -1.0, self.ptr(out_sl), bt_d_elems));
            }
        }

        // 8. Final Output BAR (S=4, Q=1) + Final RMSNorm
        try hal.check(hal.osai_inkling_bar_fwd(stream, self.ptr(self.nb_p2), self.ptr(self.h_after_23), self.ptr(self.w_out_q), self.ptr(self.h_final_bar), null, bt_i, D, 4, 1, 1, RMS_EPS));
        try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(self.h_final_bar), self.ptr(self.w_final_norm), self.ptr(self.h_final_norm), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
    }

    fn zeroMicroBatchBlockGrads(self: *Inkling2Trainer) !void {
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.d_nb_p0), self.d_nb_p0.bytes));
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.d_nb_p1), self.d_nb_p1.bytes));
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.d_nb_p2), self.d_nb_p2.bytes));
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.d_x0_accum), self.d_x0_accum.bytes));
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.d_pre_loop_accum), self.d_pre_loop_accum.bytes));
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.d_prev_h_p0), self.d_prev_h_p0.bytes));
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.d_prev_h_p1), self.d_prev_h_p1.bytes));
    }

    // =========================================================================
    // EXACT REVERSE-MODE BACKWARD PASS (1 Micro-Batch, Scaled by `1 / grad_accum`)
    // =========================================================================
    fn recordBackwardMicroBatch(self: *Inkling2Trainer, grad_scale: f32) !void {
        if (self.logp_only) return error.LogpOnlyTrainer;
        const bt = self.opts.batch * self.opts.seq;
        const bt_i: c_int = @intCast(bt);
        const bt_d_elems = bt * D;
        const stream = hal.osai_cuda_get_stream(self.ctx);

        try self.zeroMicroBatchBlockGrads();

        // 1. Aligned Strided Cut-Cross-Entropy + Softcap + Optional Goldilocks Token Weighting
        //    Runs cuBLASLt GEMMs at 16B-aligned V_stride = V_PADDED (201024 -> full Hopper WGMMA!)
        //    while strictly restricting softmax/loss/grads to 0..V_UNPADDED (200058).
        const tw_mode: c_int = if (self.opts.token_weight_mode == .goldilocks) 1 else 0;
        try hal.check(hal.osai_inkling_cce_weighted_fwd_bwd_ex(
            stream,
            hal.osai_cuda_get_lt_handle(self.ctx),
            hal.osai_cuda_get_lt_workspace(self.ctx),
            hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
            self.ptr(self.h_final_norm),
            self.ptr(self.w_unembed),
            self.ptr(self.target_ids),
            self.ptr(self.loss_dev),
            self.ptr(self.h_final_norm), // in-place dH_final_norm!
            self.ptr(self.s_dw_head_tmp), // per-microbatch dW_unembed[:V_PADDED] (padded rows exact 0.0)
            self.ptr(self.s_cce_scratch),
            self.s_cce_scratch.bytes,
            bt_i,
            D,
            V_UNPADDED,
            V_PADDED,
            LOGIT_SOFTCAP,
            @intCast(self.opts.cce_chunk_tokens),
            tw_mode,
            self.opts.goldilocks_floor,
            self.opts.goldilocks_low_tau,
            self.opts.goldilocks_high_tau,
        ));

        // Scale dW_head and dH_final_norm by `grad_scale = 1 / grad_accum` so EVERY downstream gradient is exact mean!
        try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.dw_unembed), self.ptr(self.s_dw_head_tmp), grad_scale, V_UNPADDED * D, 0));
        if (grad_scale != 1.0) {
            try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.h_final_norm), self.ptr(self.h_final_norm), grad_scale, bt_d_elems, 1));
        }

        try self.recordBackwardFromFinalNorm();
    }

    /// RLVR / GRPO / DAPO + Masked-SFT backward micro-batch (weights & KL scale pre-normalized by caller).
    fn recordBackwardMicroBatchRlvr(
        self: *Inkling2Trainer,
        has_old_logp: bool,
        has_ref_logp: bool,
        clip_low: f32,
        clip_high: f32,
        kl_token_scale: f32,
    ) !void {
        if (self.logp_only) return error.LogpOnlyTrainer;
        const bt = self.opts.batch * self.opts.seq;
        const bt_i: c_int = @intCast(bt);
        const stream = hal.osai_cuda_get_stream(self.ctx);

        try self.zeroMicroBatchBlockGrads();

        try hal.check(hal.osai_inkling_cce_rlvr_fwd_bwd_ex(
            stream,
            hal.osai_cuda_get_lt_handle(self.ctx),
            hal.osai_cuda_get_lt_workspace(self.ctx),
            hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
            self.ptr(self.h_final_norm),
            self.ptr(self.w_unembed),
            self.ptr(self.target_ids),
            self.ptr(self.rlvr_weights),
            if (has_old_logp) self.ptr(self.rlvr_old_logp) else null,
            if (has_ref_logp) self.ptr(self.rlvr_ref_logp) else null,
            null,
            self.ptr(self.rlvr_stats_dev),
            self.ptr(self.h_final_norm), // in-place dH_final_norm!
            self.ptr(self.s_dw_head_tmp), // per-microbatch dW_unembed[:V_PADDED]
            self.ptr(self.s_cce_scratch),
            self.s_cce_scratch.bytes,
            bt_i,
            D,
            V_UNPADDED,
            V_PADDED,
            LOGIT_SOFTCAP,
            @intCast(self.opts.cce_chunk_tokens),
            clip_low,
            clip_high,
            kl_token_scale,
        ));

        // Caller pre-normalizes token_weights & kl_token_scale -> exact accumulate scale = 1.0!
        try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.dw_unembed), self.ptr(self.s_dw_head_tmp), 1.0, V_UNPADDED * D, 0));

        try self.recordBackwardFromFinalNorm();
    }

    fn recordBackwardFromFinalNorm(self: *Inkling2Trainer) !void {
        @setEvalBranchQuota(50000);
        const b_i: c_int = @intCast(self.opts.batch);
        const t_i: c_int = @intCast(self.opts.seq);
        const bt = self.opts.batch * self.opts.seq;
        const bt_i: c_int = @intCast(bt);
        const bt_d_bytes = bt * D * 2;
        const bt_d_elems = bt * D;
        const stream = hal.osai_cuda_get_stream(self.ctx);

        // Scope B is now dead -> safe to use Scope A for Final RMSNorm + 48-layer reverse pass!

        // 2. Final RMSNorm backward -> s_dh_res, dw_final_norm (1-pass register rstd, zero rmsnorm_fwd!)
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
        try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(self.h_final_bar), self.ptr(self.w_final_norm), null, self.ptr(self.h_final_norm), self.ptr(self.s_dh_res), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
        try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(self.dw_final_norm), D));

        // 3. Final Output BAR backward -> d_nb_p2 +=, s_dh_cur (zeroed first -> d_h_after_23), dw_out_q +=
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_dh_cur), self.s_dh_cur.bytes));
        try hal.check(hal.osai_inkling_bar_bwd(
            stream,
            self.ptr(self.nb_p2),
            self.ptr(self.h_after_23),
            self.ptr(self.w_out_q),
            null,
            self.ptr(self.s_dh_res),
            self.ptr(self.d_nb_p2),
            self.ptr(self.s_dh_cur),
            self.ptr(self.dw_out_q),
            bt_i,
            D,
            4,
            1,
            1,
            RMS_EPS,
            1,
        ));

        // 4. Reverse through all 48 effective slots (Coda 23..18 -> Core P2 17..6 -> Core P1 17..6 -> Core P0 17..6 -> Preamble 5..0)
        const tot_i: c_int = @intCast(bt * TOP_K);
        var rev_i: usize = L_EFF;
        while (rev_i > 0) {
            rev_i -= 1;
            const se = self.schedule[rev_i];
            const li = se.phys_layer;
            const lw = self.w_layers[li];
            const ldw = self.dw_layers[li];
            const lf = self.w_layers_f32[li];
            const ldf = self.dw_layers_f32[li];
            const sl = self.slots[rev_i];
            const full = isFullLayer(li);
            const has_msg = isCoreLayer(li) and se.pass_idx >= 1;
            const tau_alpha: f32 = if (full) LOG_ALPHA else 0.0;

            // --- (a) Post-layer OSAI Grafts Backward (reverse: Backout -> X0 -> PLE -> Engram) ---
            if (li == L_PHYS - 1) {
                try hal.check(hal.osai_inkling_scaled_add_bwd(
                    stream,
                    self.ptr(self.h_pass0),
                    self.ptr(self.s_dh_cur),
                    self.ptr(self.w_alpha_backout),
                    -1.0,
                    null,
                    self.ptr(self.d_prev_h_p0),
                    self.ptr(self.dw_alpha_backout),
                    bt_d_elems,
                    1,
                ));
            }
            // X0 backward
            try hal.check(hal.osai_inkling_scaled_add_bwd(
                stream,
                self.ptr(self.x0),
                self.ptr(self.s_dh_cur),
                self.ptrOff(self.w_alpha_x0, li * @sizeOf(f32)),
                1.0,
                null,
                self.ptr(self.d_x0_accum),
                self.ptrOff(self.dw_alpha_x0, li * @sizeOf(f32)),
                bt_d_elems,
                1,
            ));
            // PLE backward
            try hal.check(hal.osai_inkling_ple_gather_fwd(stream, self.ptr(self.input_ids), self.ptr(lw.ple_emb), self.ptr(self.s_ple_e), bt_i, PLE_BUCKETS, D_PLE));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, D, D_PLE, bt_i, 1.0, self.ptr(self.s_dh_cur), self.ptr(self.s_ple_e), 1.0, self.ptr(ldw.ple_proj)));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, D_PLE, D, 1.0, self.ptr(self.s_dh_cur), self.ptr(lw.ple_proj), 0.0, self.ptr(self.s_ple_e)));
            try hal.check(hal.osai_inkling_ple_gather_bwd(stream, self.ptr(self.input_ids), self.ptr(self.s_ple_e), self.ptr(ldw.ple_emb), bt_i, PLE_BUCKETS, D_PLE, 0));

            // Engram backward (sites 0, 6, 18 only)
            if (engramSiteIdx(li)) |ei| {
                const eg = self.w_engrams[ei];
                const deg = self.dw_engrams[ei];
                try hal.check(hal.osai_inkling_engram_gather_fwd(stream, self.ptr(self.input_ids), self.ptr(eg.tab_bi), self.ptr(eg.tab_tri), self.ptr(eg.tab_skip), self.ptr(self.s_eg_e), b_i, t_i, ENGRAM_BUCKETS, ENGRAM_DHEAD));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, D, ENGRAM_3D, 1.0, self.ptr(self.s_eg_e), self.ptr(eg.proj), 0.0, self.ptr(self.s_eg_proj_e)));
                const eg_gate_src = if (self.save_dense) sl.eg_gate_lin else blk: {
                    try self.denseFwdRecompute(bt, D, D, sl.h_pre_engram, eg.gate_proj_w, self.s_eg_gate_lin);
                    break :blk self.s_eg_gate_lin;
                };

                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
                // Write d_gate_lin -> s_dh_tmp, d_proj_e -> s_dh_tmp2 (zero aliasing with s_eg_proj_e!)
                try hal.check(hal.osai_inkling_engram_inject_bwd(
                    stream,
                    self.ptr(eg_gate_src),
                    self.ptr(eg.gate_proj_b),
                    self.ptr(self.s_eg_proj_e),
                    self.ptr(self.w_engram_res_scale[ei]),
                    self.ptr(self.s_dh_cur),
                    null,
                    self.ptr(self.s_dh_tmp), // d_gate_lin
                    self.ptr(self.s_tmp_f32), // d_gate_bias_f32
                    self.ptr(self.s_dh_tmp2), // d_proj_e (distinct from s_eg_proj_e!)
                    self.ptr(self.dw_engram_res_scale[ei]),
                    bt_i,
                    D,
                    0,
                ));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(deg.gate_proj_b), D));
                // d_proj += d_proj_e^T @ e; d_e = d_proj_e @ proj; scatter into tables (consumes s_dh_tmp2 first!)
                try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, D, ENGRAM_3D, bt_i, 1.0, self.ptr(self.s_dh_tmp2), self.ptr(self.s_eg_e), 1.0, self.ptr(deg.proj)));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, ENGRAM_3D, D, 1.0, self.ptr(self.s_dh_tmp2), self.ptr(eg.proj), 0.0, self.ptr(self.s_eg_e)));
                try hal.check(hal.osai_inkling_engram_gather_bwd(stream, self.ptr(self.input_ids), self.ptr(self.s_eg_e), self.ptr(deg.tab_bi), self.ptr(deg.tab_tri), self.ptr(deg.tab_skip), b_i, t_i, ENGRAM_BUCKETS, ENGRAM_DHEAD, 0));
                // d_out0 += d_gate_lin @ gate_proj_w; d_gate_proj_w += d_gate_lin^T @ h_pre_engram (s_dh_tmp2 now free!)
                try self.denseBwdPair(rev_i, 7, bt, D, D, self.s_dh_tmp, eg.gate_proj_w, sl.h_pre_engram, self.s_dh_cur, deg.gate_proj_w, true);
            }

            // Copy d_out0 into s_dh_res (initial d_residual); s_dh_cur is d_mlp_out!
            try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.s_dh_res), self.ptr(self.s_dh_cur), 1.0, bt_d_elems, 1));

            // --- (b) Recompute Messages (if pass >= 1), Pre-MLP BAR, MLP MessageGate, mlp_norm rstd ---
            const mlp_in_src = if (self.save_dense) sl.mlp_in else self.s_mlp_in;
            const mlp_pre_sconv_src = if (self.save_dense) sl.mlp_pre_sconv else self.s_mlp_pre_sconv;
            const hub_gu_src = if (self.save_dense) sl.hub_gu else self.s_hub_gu;
            const moe_gu_src = if (self.save_moe) sl.moe_gu_perm else self.s_moe_gu_perm;
            const moe_y_src = if (self.save_moe) sl.moe_y_perm else self.s_moe_y_perm;

            if (has_msg) {
                const prev = self.prevPassCtx(se.pass_idx);
                try hal.check(hal.osai_inkling_bar_fwd(
                    stream,
                    self.ptr(prev.nb),
                    self.ptr(prev.h),
                    self.ptr(self.w_msg_q[li - CORE_START]),
                    self.ptr(self.s_msgs),
                    self.ptr(self.s_bar_w_msg),
                    bt_i,
                    D,
                    1,
                    4,
                    1,
                    RMS_EPS,
                ));
            }
            const nb_mlp = self.nbForMlp(se);
            try hal.check(hal.osai_inkling_bar_fwd(
                stream,
                self.ptr(nb_mlp.nb),
                self.ptr(sl.residual),
                self.ptr(self.w_mlp_q[li]),
                self.ptr(self.s_mlp_h_bar),
                self.ptr(self.s_bar_w_mlp),
                bt_i,
                D,
                @intCast(nb_mlp.s),
                1,
                1,
                RMS_EPS,
            ));
            const mlp_norm_in = if (has_msg) blk: {
                const msg3 = sliceAt(self.s_msgs, 3 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                try self.messageGateFwd(lw.ctrls[3], self.s_mlp_h_bar, msg3, self.s_mlp_h, false);
                break :blk self.s_mlp_h;
            } else self.s_mlp_h_bar;
            if (!self.save_dense) {
                try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(mlp_norm_in), self.ptr(lw.mlp_norm), self.ptr(self.s_mlp_in), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
            }

            // Recompute only unsaved MoE & SharedSwiGLUHub intermediates in Scope A!
            // When save_moe && useFp8MoEActive, w13 bwd_dw uses fused gather+FP8 transpose-quant -> ZERO gather!
            const skip_bwd_gather = self.save_moe and self.useFp8MoEActive();
            if (!skip_bwd_gather) {
                try hal.check(hal.osai_moe_gather_tokens(stream, self.ptr(mlp_in_src), self.ptr(sl.perm_tok), self.ptr(self.s_moe_x_perm), bt_i, D, TOP_K));
            }
            if (!self.save_moe) {
                try self.moeFwd(self.s_moe_x_perm, lw.w13, sl.expert_offsets, self.s_moe_gu_perm, tot_i, 2 * FF_EXP, D);
                try hal.check(hal.osai_inkling_situ_interleaved_fwd(stream, self.ptr(self.s_moe_gu_perm), self.ptr(self.s_moe_h_perm), tot_i, FF_EXP, GATE_SOFTCAP, UP_SOFTCAP));
                try self.moeFwd(self.s_moe_h_perm, lw.w2, sl.expert_offsets, self.s_moe_y_perm, tot_i, D, FF_EXP);
            } else {
                // Zero MoE GEMM recompute: only cheap SITU activation for w2 bwd_dw!
                try hal.check(hal.osai_inkling_situ_interleaved_fwd(stream, self.ptr(moe_gu_src), self.ptr(self.s_moe_h_perm), tot_i, FF_EXP, GATE_SOFTCAP, UP_SOFTCAP));
            }
            if (!self.save_dense) {
                try hal.check(hal.osai_moe_scatter_combine_fwd(stream, self.ptr(moe_y_src), self.ptr(sl.topk_weights), self.ptr(sl.perm_slot_of_tk), self.ptr(self.s_mlp_pre_sconv), bt_i, D, TOP_K));
                try self.denseFwdRecompute(bt, 2 * D_HUB, D, mlp_in_src, lw.hub_gu, self.s_hub_gu);
                try hal.check(hal.osai_inkling_silu_mul_fwd(stream, self.ptr(self.s_hub_gu), self.ptr(self.s_hub_act), bt_i, D_HUB));
                try self.denseFwdRecompute(bt, D, D_HUB, self.s_hub_act, lw.hub_down, self.s_dh_tmp);
                try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.s_mlp_pre_sconv), self.ptr(self.s_dh_tmp), self.ptr(self.s_mlp_pre_sconv), bt_d_elems));
            } else {
                // Zero Hub GEMM recompute: only cheap silu_mul for hub_down bwd_dw!
                try hal.check(hal.osai_inkling_silu_mul_fwd(stream, self.ptr(hub_gu_src), self.ptr(self.s_hub_act), bt_i, D_HUB));
            }

            // --- (c) mlp_sconv + SharedSwiGLUHub + Sparse MoE Backward ---
            // d_mlp_pre_sconv -> s_dh_tmp (must not alias mlp_pre_sconv_src or s_dh_cur!)
            try hal.check(hal.osai_inkling_sconv_static_bwd(stream, self.ptr(mlp_pre_sconv_src), self.ptr(lf.mlp_sconv_w), self.ptr(self.s_dh_cur), self.ptr(self.s_dh_tmp), self.ptr(ldf.mlp_sconv_w), b_i, t_i, D));

            // SharedSwiGLUHub backward (write d_hub_act -> s_dh_tmp2, d_hub_gu -> s_hub_gu scratch!)
            try self.denseBwdPair(rev_i, 6, bt, D, D_HUB, self.s_dh_tmp, lw.hub_down, self.s_hub_act, self.s_dh_tmp2, ldw.hub_down, false);
            try hal.check(hal.osai_inkling_silu_mul_bwd(stream, self.ptr(hub_gu_src), self.ptr(self.s_dh_tmp2), self.ptr(self.s_hub_gu), bt_i, D_HUB));
            try self.denseBwdPair(rev_i, 5, bt, 2 * D_HUB, D, self.s_hub_gu, lw.hub_gu, mlp_in_src, self.s_d_mlp_in, ldw.hub_gu, false);

            // MoE backward
            try hal.check(hal.osai_moe_scatter_combine_bwd(stream, self.ptr(self.s_dh_tmp), self.ptr(moe_y_src), self.ptr(sl.topk_weights), self.ptr(sl.perm_slot_of_tk), self.ptr(self.s_moe_dy_perm), self.ptr(self.s_moe_d_topk_w), bt_i, D, TOP_K));
            try hal.check(hal.osai_moe_router_bwd(stream, self.ptr(sl.router_logits), self.ptr(sl.topk_idx), self.ptr(sl.topk_weights), self.ptr(self.s_moe_d_topk_w), self.ptr(self.s_moe_d_router_logits), bt_i, E, TOP_K, ROUTE_SCALE, 1));
            if (isCoreLayer(li)) {
                const rb_off = (se.pass_idx * N_CORE + (li - CORE_START)) * E * @sizeOf(f32);
                try hal.check(hal.osai_inkling_add_row_bias_bwd(stream, self.ptr(self.s_moe_d_router_logits), self.ptrOff(self.dw_loop_router_bias, rb_off), bt_i, E));
            }
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, D, E, 1.0, self.ptr(self.s_moe_d_router_logits), self.ptr(lw.gate_w), 1.0, self.ptr(self.s_d_mlp_in)));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, E, D, bt_i, 1.0, self.ptr(self.s_moe_d_router_logits), self.ptr(mlp_in_src), 1.0, self.ptr(ldw.gate_w)));

            try self.moeBwdDx(self.s_moe_dy_perm, lw.w2, sl.expert_offsets, self.s_moe_dh_perm, tot_i, D, FF_EXP);
            // Live H200 sm_90a bench: BF16 WGMMA PREFETCH=2 beats FP8 on w2 bwd_dw (0.628 vs 0.911ms, 604MB dY quant overhead),
            // while fused gather+FP8 WGMMA crushes gather+BF16 on w13 bwd_dw (1.094 vs 1.476ms, zero X_perm HBM traffic!).
            try hal.check(hal.osai_moe_grouped_gemm_bwd_dw(stream, self.ptr(self.s_moe_dy_perm), self.ptr(self.s_moe_h_perm), self.ptr(sl.expert_offsets), self.ptr(ldw.w2), E, tot_i, D, FF_EXP, 1.0));
            try hal.check(hal.osai_inkling_situ_interleaved_bwd(stream, self.ptr(moe_gu_src), self.ptr(self.s_moe_dh_perm), self.ptr(self.s_moe_dgu_perm), tot_i, FF_EXP, GATE_SOFTCAP, UP_SOFTCAP));
            try self.moeBwdDx(self.s_moe_dgu_perm, lw.w13, sl.expert_offsets, self.s_moe_dx_perm, tot_i, 2 * FF_EXP, D);
            if (skip_bwd_gather) {
                try hal.check(hal.osai_moe_grouped_gemm_fp8_gather_bwd_dw(stream, self.ptr(self.s_moe_dgu_perm), self.ptr(mlp_in_src), self.ptr(sl.perm_tok), self.ptr(sl.expert_offsets), self.ptr(ldw.w13), self.ptr(self.s_moe_fp8_scratch), self.s_moe_fp8_scratch.bytes, bt_i, E, TOP_K, 2 * FF_EXP, D, 1.0));
            } else {
                try hal.check(hal.osai_moe_grouped_gemm_bwd_dw(stream, self.ptr(self.s_moe_dgu_perm), self.ptr(self.s_moe_x_perm), self.ptr(sl.expert_offsets), self.ptr(ldw.w13), E, tot_i, 2 * FF_EXP, D, 1.0));
            }
            try hal.check(hal.osai_moe_gather_bwd(stream, self.ptr(self.s_moe_dx_perm), self.ptr(sl.perm_slot_of_tk), self.ptr(self.s_dh_tmp), bt_i, D, TOP_K));
            try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.s_d_mlp_in), self.ptr(self.s_dh_tmp), self.ptr(self.s_d_mlp_in), bt_d_elems));

            // mlp_norm backward -> d_mlp_norm_in (into s_dh_tmp), 1-pass register rstd when save_dense!
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
            try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(mlp_norm_in), self.ptr(lw.mlp_norm), if (self.save_dense) null else self.ptr(self.s_attn_d), self.ptr(self.s_d_mlp_in), self.ptr(self.s_dh_tmp), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
            try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.mlp_norm), D));

            // Optional MLP MessageGate backward (reuses live s_ctrl_* from above -> ZERO recompute!)
            const d_mlp_bar_in = if (has_msg) blk: {
                const msg3 = sliceAt(self.s_msgs, 3 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                const d_msg3 = sliceAt(self.s_d_msgs, 3 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                // Copy s_dh_tmp -> s_dh_tmp2 so messageGateBwd can safely use s_dh_tmp internally!
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.s_dh_tmp2), self.ptr(self.s_dh_tmp), 1.0, bt_d_elems, 1));
                try self.messageGateBwd(lw.ctrls[3], ldw.ctrls[3], self.s_mlp_h_bar, msg3, self.s_dh_tmp2, self.s_d_mlp_in, d_msg3, false, false);
                break :blk self.s_d_mlp_in;
            } else self.s_dh_tmp;

            // Pre-MLP BAR backward (uses precomputed s_bar_w_mlp -> HAS_WEIGHTS fast path!)
            try hal.check(hal.osai_inkling_bar_bwd(
                stream,
                self.ptr(nb_mlp.nb),
                self.ptr(sl.residual),
                self.ptr(self.w_mlp_q[li]),
                self.ptr(self.s_bar_w_mlp),
                self.ptr(d_mlp_bar_in),
                self.ptr(nb_mlp.d_nb),
                self.ptr(self.s_dh_res),
                self.ptr(self.dw_mlp_q[li]),
                bt_i,
                D,
                @intCast(nb_mlp.s),
                1,
                1,
                RMS_EPS,
                1,
            ));

            // --- (d) Self-Attention Backward (d_attn_out == s_dh_res!) ---
            const nb_pre = self.nbBefore(se);
            const ar0 = sliceAt(self.s_ar_out, 0, bt_d_bytes, bt_d_elems);
            const ar1 = sliceAt(self.s_ar_out, bt_d_bytes, bt_d_bytes, bt_d_elems);
            const ar2 = sliceAt(self.s_ar_out, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);
            const pre0 = sliceAt(self.s_ctrl_h_pre, 0, bt_d_bytes, bt_d_elems);
            const pre1 = sliceAt(self.s_ctrl_h_pre, bt_d_bytes, bt_d_bytes, bt_d_elems);
            const pre2 = sliceAt(self.s_ctrl_h_pre, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);

            // When !save_dense, recompute Pre-Attention BAR + MessageGates + Norms before attention bwd;
            // when save_dense, defer BAR + per-controller MessageGate to section (e) so each controller runs ONCE!
            if (!self.save_dense) {
                if (li == 0) {
                    try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(ar0), self.ptr(sl.h_in), 1.0, bt_d_elems, 1));
                } else {
                    const q_cnt: c_int = if (full) 3 else 1;
                    try hal.check(hal.osai_inkling_bar_fwd(
                        stream,
                        self.ptr(nb_pre.nb),
                        self.ptr(sl.h_in),
                        self.ptr(self.w_attn_q[li - 1]),
                        self.ptr(self.s_ar_out),
                        self.ptr(self.s_bar_w_attn),
                        bt_i,
                        D,
                        @intCast(nb_pre.s),
                        q_cnt,
                        1,
                        RMS_EPS,
                    ));
                }
                if (has_msg) {
                    const msg0 = sliceAt(self.s_msgs, 0, bt_d_bytes, bt_d_elems);
                    const msg1 = sliceAt(self.s_msgs, bt_d_bytes, bt_d_bytes, bt_d_elems);
                    const msg2 = sliceAt(self.s_msgs, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                    const hk_src = if (full) ar1 else ar0;
                    const hv_src = if (full) ar2 else ar0;
                    const q_norm_w = if (full) lw.q_norm else lw.attn_norm;
                    const k_norm_w = if (full) lw.k_norm else lw.attn_norm;
                    const v_norm_w = if (full) lw.v_norm else lw.attn_norm;
                    try self.messageGateFwd(lw.ctrls[0], ar0, msg0, pre0, false);
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(pre0), self.ptr(q_norm_w), self.ptr(self.s_q_in), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                    try self.messageGateFwd(lw.ctrls[1], hk_src, msg1, pre1, !full);
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(pre1), self.ptr(k_norm_w), self.ptr(self.s_k_in), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                    try self.messageGateFwd(lw.ctrls[2], hv_src, msg2, pre2, !full);
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(pre2), self.ptr(v_norm_w), self.ptr(self.s_v_in), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                } else if (full) {
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar0), self.ptr(lw.q_norm), self.ptr(self.s_q_in), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar1), self.ptr(lw.k_norm), self.ptr(self.s_k_in), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar2), self.ptr(lw.v_norm), self.ptr(self.s_v_in), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                } else {
                    try hal.check(hal.osai_rmsnorm_fwd_fast(stream, self.ptr(ar0), self.ptr(lw.attn_norm), self.ptr(self.s_q_in), self.ptr(self.s_attn_d), bt_i, D, RMS_EPS));
                }
            }
            const q_in_src = if (self.save_dense) sl.q_in else self.s_q_in;
            const k_in_sl = if (has_msg or full) (if (self.save_dense) sl.k_in else self.s_k_in) else q_in_src;
            const v_in_sl = if (has_msg or full) (if (self.save_dense) sl.v_in else self.s_v_in) else q_in_src;
            const gate_pre_src = if (self.save_dense) sl.gate_pre else self.s_gate_pre;
            const attn_lin_src = if (self.save_dense) sl.attn_lin else self.s_attn_lin;
            const q_lin_src = if (self.save_dense) sl.q_lin else self.s_q_lin;
            const k_lin_src = if (self.save_dense) sl.k_lin else self.s_k_lin;
            const k_ctx_src = if (self.save_dense) sl.k_ctx else self.s_k_ctx;
            const v_lin_src = if (self.save_dense) sl.v_lin else self.s_v_lin;
            const v_ctx_src = if (self.save_dense) sl.v_ctx else self.s_v_ctx;
            const r_lin_src = if (self.save_dense) sl.r_lin else self.s_r_lin;
            const dw_dyn_k_src = if (self.save_dense and full) sl.dw_dyn_k else self.s_dw_dyn;
            const dw_dyn_v_src = if (self.save_dense and full) sl.dw_dyn_v else self.s_dw_dyn;

            // Recompute only unsaved gate_pre / o_gated / attn_lin
            if (!self.save_dense) {
                try self.denseFwdRecompute(bt, Q_DIM, D, q_in_src, lw.gate_attn, self.s_gate_pre);
                try hal.check(hal.osai_inkling_ogate_fwd(stream, self.ptr(sl.o_attn), self.ptr(self.s_gate_pre), self.ptr(self.s_o_gated), bt * Q_DIM));
                try self.denseFwdRecompute(bt, D, Q_DIM, self.s_o_gated, lw.wo, self.s_attn_lin);
            } else {
                try hal.check(hal.osai_inkling_ogate_fwd(stream, self.ptr(sl.o_attn), self.ptr(gate_pre_src), self.ptr(self.s_o_gated), bt * Q_DIM));
            }

            // attn_sconv backward: d_attn_out (s_dh_res) -> d_attn_lin (s_attn_out)
            try hal.check(hal.osai_inkling_sconv_static_bwd(stream, self.ptr(attn_lin_src), self.ptr(lf.attn_sconv_w), self.ptr(self.s_dh_res), self.ptr(self.s_attn_out), self.ptr(ldf.attn_sconv_w), b_i, t_i, D));

            // wo backward: d_o_gated (s_do), dw.wo +=
            try self.denseBwdPair(rev_i, 4, bt, D, Q_DIM, self.s_attn_out, lw.wo, self.s_o_gated, self.s_do, ldw.wo, false);

            // ogate backward: d_o_attn (s_o_gated), d_gate_pre (s_dq)
            try hal.check(hal.osai_inkling_ogate_bwd(stream, self.ptr(sl.o_attn), self.ptr(gate_pre_src), self.ptr(self.s_do), self.ptr(self.s_o_gated), self.ptr(self.s_dq), bt * Q_DIM));

            // gate_attn backward: initial s_dq_in, dw.gate_attn +=
            try self.denseBwdPair(rev_i, 3, bt, Q_DIM, D, self.s_dq, lw.gate_attn, q_in_src, self.s_dq_in, ldw.gate_attn, false);

            // PTX Flash-RPB-Sink Backward (Zero-HBM Fused r@rel_proj + 64-part L2-contention-free d_rel_proj!)
            const win: c_int = if (full) 0 else SWA_WIN;
            if (self.use_fused_rpb) {
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D_REL * REL_EXTENT * @sizeOf(f32)));
                try hal.check(hal.osai_rpb_attn_bwd_fused_rel_ex(
                    stream,
                    self.ptr(sl.q),
                    self.ptr(sl.k),
                    self.ptr(sl.v),
                    self.ptr(sl.r),
                    self.ptr(lw.rel_proj),
                    self.ptr(sl.sink),
                    self.ptr(sl.o_attn),
                    self.ptr(sl.lse),
                    self.ptr(self.s_o_gated), // dO_attn
                    self.ptr(self.s_dq),
                    self.ptr(self.s_dk),
                    self.ptr(self.s_dv),
                    self.ptr(self.s_dr),
                    self.ptr(self.s_tmp_f32), // d_rel_proj_f32 [16, 1024]
                    self.ptr(self.s_drp_scratch), // [64, 16, 1024] partitioned scratch (zero L2 atomic stall!)
                    64,
                    self.ptr(self.s_d_sink),
                    self.ptr(self.s_attn_d), // precomputed D fast path!
                    b_i,
                    t_i,
                    H,
                    HKV,
                    DH,
                    D_REL,
                    REL_EXTENT,
                    win,
                ));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.rel_proj), D_REL * REL_EXTENT));
            } else {
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, @intCast(bt * H), REL_EXTENT, D_REL, 1.0, self.ptr(sl.r), self.ptr(lw.rel_proj), 0.0, self.ptr(self.s_rel_logits)));
                try hal.check(hal.osai_rpb_attn_bwd(
                    stream,
                    self.ptr(sl.q),
                    self.ptr(sl.k),
                    self.ptr(sl.v),
                    self.ptr(self.s_rel_logits),
                    self.ptr(sl.sink),
                    self.ptr(sl.o_attn),
                    self.ptr(sl.lse),
                    self.ptr(self.s_o_gated),
                    self.ptr(self.s_dq),
                    self.ptr(self.s_dk),
                    self.ptr(self.s_dv),
                    self.ptr(self.s_d_rel_logits),
                    self.ptr(self.s_d_sink),
                    self.ptr(self.s_attn_d),
                    b_i,
                    t_i,
                    H,
                    HKV,
                    DH,
                    REL_EXTENT,
                    win,
                ));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, @intCast(bt * H), D_REL, REL_EXTENT, 1.0, self.ptr(self.s_d_rel_logits), self.ptr(lw.rel_proj), 0.0, self.ptr(self.s_dr)));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, D_REL, REL_EXTENT, @intCast(bt * H), 1.0, self.ptr(sl.r), self.ptr(self.s_d_rel_logits), 1.0, self.ptr(ldw.rel_proj)));
            }

            // sink_proj backward -> s_dq_in +=, dw.sink_proj +=
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, D, H, 1.0, self.ptr(self.s_d_sink), self.ptr(lw.sink_proj), 1.0, self.ptr(self.s_dq_in)));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, H, D, bt_i, 1.0, self.ptr(self.s_d_sink), self.ptr(q_in_src), 1.0, self.ptr(ldw.sink_proj)));

            // r L2Clip + wr backward -> s_dq_in +=, dw.rel_clip_scale +=, dw.wr +=
            if (!self.save_dense) {
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, R_DIM, D, 1.0, self.ptr(q_in_src), self.ptr(lw.wr), 0.0, self.ptr(self.s_r_lin)));
            }
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), R_DIM * @sizeOf(f32)));
            try hal.check(hal.osai_l2_clip_bwd(stream, self.ptr(r_lin_src), self.ptr(lw.rel_clip_scale), self.ptr(self.s_dr), self.ptr(self.s_dr), self.ptr(self.s_tmp_f32), b_i, t_i, H, D_REL, REL_CLIP_THR, 0, tau_alpha, N_FLOOR));
            try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.rel_clip_scale), R_DIM));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, D, R_DIM, 1.0, self.ptr(self.s_dr), self.ptr(lw.wr), 1.0, self.ptr(self.s_dq_in)));
            try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, R_DIM, D, bt_i, 1.0, self.ptr(self.s_dr), self.ptr(q_in_src), 1.0, self.ptr(ldw.wr)));

            // q L2Clip + wq backward -> s_dq_in +=, dw.q_clip_scale +=, dw.wq +=
            if (!self.save_dense) {
                try self.denseFwdRecompute(bt, Q_DIM, D, q_in_src, lw.wq, self.s_q_lin);
            }
            try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), Q_DIM * @sizeOf(f32)));
            try hal.check(hal.osai_l2_clip_bwd(stream, self.ptr(q_lin_src), self.ptr(lw.q_clip_scale), self.ptr(self.s_dq), self.ptr(self.s_dq), self.ptr(self.s_tmp_f32), b_i, t_i, H, DH, QK_CLIP_THR, 0, tau_alpha, N_FLOOR));
            try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.q_clip_scale), Q_DIM));
            try self.denseBwdPair(rev_i, 0, bt, Q_DIM, D, self.s_dq, lw.wq, q_in_src, self.s_dq_in, ldw.wq, true);

            // k L2Clip + k_sconv + wk backward -> s_dk_in (overwrite), dw.wk +=
            if (!self.save_dense) {
                try self.denseFwdRecompute(bt, KV_DIM, D, k_in_sl, lw.wk, self.s_k_lin);
                if (full) {
                    try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, HKV * 4, D, 1.0, self.ptr(k_in_sl), self.ptr(lw.k_weight_proj), 0.0, self.ptr(self.s_dw_dyn)));
                    try hal.check(hal.osai_inkling_sconv_dyn_fwd(stream, self.ptr(self.s_k_lin), self.ptr(lw.k_static_w), self.ptr(self.s_dw_dyn), self.ptr(self.s_k_ctx), b_i, t_i, HKV, DH));
                } else {
                    try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(self.s_k_lin), self.ptr(lf.k_sconv_w), self.ptr(self.s_k_ctx), b_i, t_i, KV_DIM));
                }
            }
            try hal.check(hal.osai_l2_clip_bwd(stream, self.ptr(k_ctx_src), null, self.ptr(self.s_dk), self.ptr(self.s_dk), null, b_i, t_i, HKV, DH, QK_CLIP_THR, 0, 0.0, N_FLOOR));
            if (full) {
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), 4 * KV_DIM * @sizeOf(f32)));
                try hal.check(hal.osai_inkling_sconv_dyn_bwd(stream, self.ptr(k_lin_src), self.ptr(lw.k_static_w), self.ptr(dw_dyn_k_src), self.ptr(self.s_dk), self.ptr(self.s_k_ctx), self.ptr(self.s_tmp_f32), self.ptr(self.s_d_dw_dyn), b_i, t_i, HKV, DH));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.k_static_w), 4 * KV_DIM));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, D, HKV * 4, 1.0, self.ptr(self.s_d_dw_dyn), self.ptr(lw.k_weight_proj), 0.0, self.ptr(self.s_dk_in)));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, HKV * 4, D, bt_i, 1.0, self.ptr(self.s_d_dw_dyn), self.ptr(k_in_sl), 1.0, self.ptr(ldw.k_weight_proj)));
                try self.denseBwdPair(rev_i, 1, bt, KV_DIM, D, self.s_k_ctx, lw.wk, k_in_sl, self.s_dk_in, ldw.wk, true);
            } else {
                try hal.check(hal.osai_inkling_sconv_static_bwd(stream, self.ptr(k_lin_src), self.ptr(lf.k_sconv_w), self.ptr(self.s_dk), self.ptr(self.s_k_ctx), self.ptr(ldf.k_sconv_w), b_i, t_i, KV_DIM));
                try self.denseBwdPair(rev_i, 1, bt, KV_DIM, D, self.s_k_ctx, lw.wk, k_in_sl, self.s_dk_in, ldw.wk, false);
            }

            // v RMSNorm + v_sconv + wv backward -> s_dv_in (overwrite), dw.wv +=
            if (!self.save_dense) {
                try self.denseFwdRecompute(bt, KV_DIM, D, v_in_sl, lw.wv, self.s_v_lin);
                if (full) {
                    try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 1, bt_i, HKV * 4, D, 1.0, self.ptr(v_in_sl), self.ptr(lw.v_weight_proj), 0.0, self.ptr(self.s_dw_dyn)));
                    try hal.check(hal.osai_inkling_sconv_dyn_fwd(stream, self.ptr(self.s_v_lin), self.ptr(lw.v_static_w), self.ptr(self.s_dw_dyn), self.ptr(self.s_v_ctx), b_i, t_i, HKV, DH));
                } else {
                    try hal.check(hal.osai_inkling_sconv_static_fwd(stream, self.ptr(self.s_v_lin), self.ptr(lf.v_sconv_w), self.ptr(self.s_v_ctx), b_i, t_i, KV_DIM));
                }
            }
            try hal.check(hal.osai_inkling_unweighted_rmsnorm_bwd(stream, self.ptr(v_ctx_src), null, self.ptr(self.s_dv), self.ptr(self.s_dk), @intCast(bt * HKV), DH, RMS_EPS, 0));
            if (full) {
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), 4 * KV_DIM * @sizeOf(f32)));
                try hal.check(hal.osai_inkling_sconv_dyn_bwd(stream, self.ptr(v_lin_src), self.ptr(lw.v_static_w), self.ptr(dw_dyn_v_src), self.ptr(self.s_dk), self.ptr(self.s_v_ctx), self.ptr(self.s_tmp_f32), self.ptr(self.s_d_dw_dyn), b_i, t_i, HKV, DH));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.v_static_w), 4 * KV_DIM));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 0, 0, bt_i, D, HKV * 4, 1.0, self.ptr(self.s_d_dw_dyn), self.ptr(lw.v_weight_proj), 0.0, self.ptr(self.s_dv_in)));
                try hal.check(hal.osai_gemm_bf16(self.ctx, 1, 0, HKV * 4, D, bt_i, 1.0, self.ptr(self.s_d_dw_dyn), self.ptr(v_in_sl), 1.0, self.ptr(ldw.v_weight_proj)));
                try self.denseBwdPair(rev_i, 2, bt, KV_DIM, D, self.s_v_ctx, lw.wv, v_in_sl, self.s_dv_in, ldw.wv, true);
            } else {
                try hal.check(hal.osai_inkling_sconv_static_bwd(stream, self.ptr(v_lin_src), self.ptr(lf.v_sconv_w), self.ptr(self.s_dk), self.ptr(self.s_v_ctx), self.ptr(ldf.v_sconv_w), b_i, t_i, KV_DIM));
                try self.denseBwdPair(rev_i, 2, bt, KV_DIM, D, self.s_v_ctx, lw.wv, v_in_sl, self.s_dv_in, ldw.wv, false);
            }

            // --- (e) Pre-Attention Norm + MessageGate + MessageAttnRes + BAR Backward ---
            const d_ar0 = sliceAt(self.s_d_ar, 0, bt_d_bytes, bt_d_elems);
            const d_ar1 = sliceAt(self.s_d_ar, bt_d_bytes, bt_d_bytes, bt_d_elems);
            const d_ar2 = sliceAt(self.s_d_ar, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);

            if (self.save_dense) {
                if (li == 0) {
                    try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(ar0), self.ptr(sl.h_in), 1.0, bt_d_elems, 1));
                } else {
                    const q_cnt: c_int = if (full) 3 else 1;
                    try hal.check(hal.osai_inkling_bar_fwd(
                        stream,
                        self.ptr(nb_pre.nb),
                        self.ptr(sl.h_in),
                        self.ptr(self.w_attn_q[li - 1]),
                        self.ptr(self.s_ar_out),
                        self.ptr(self.s_bar_w_attn),
                        bt_i,
                        D,
                        @intCast(nb_pre.s),
                        q_cnt,
                        1,
                        RMS_EPS,
                    ));
                }
            }

            if (has_msg) {
                const q_norm_w = if (full) lw.q_norm else lw.attn_norm;
                const k_norm_w = if (full) lw.k_norm else lw.attn_norm;
                const v_norm_w = if (full) lw.v_norm else lw.attn_norm;
                const q_norm_dw = if (full) ldw.q_norm else ldw.attn_norm;
                const k_norm_dw = if (full) ldw.k_norm else ldw.attn_norm;
                const v_norm_dw = if (full) ldw.v_norm else ldw.attn_norm;
                const msg0 = sliceAt(self.s_msgs, 0, bt_d_bytes, bt_d_elems);
                const msg1 = sliceAt(self.s_msgs, bt_d_bytes, bt_d_bytes, bt_d_elems);
                const msg2 = sliceAt(self.s_msgs, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                const d_msg0 = sliceAt(self.s_d_msgs, 0, bt_d_bytes, bt_d_elems);
                const d_msg1 = sliceAt(self.s_d_msgs, bt_d_bytes, bt_d_bytes, bt_d_elems);
                const d_msg2 = sliceAt(self.s_d_msgs, 2 * bt_d_bytes, bt_d_bytes, bt_d_elems);
                const hk_src = if (full) ar1 else ar0;
                const hv_src = if (full) ar2 else ar0;

                // Q: messageGateFwd (if save_dense) -> 1-pass rmsnorm_bwd_ex -> messageGateBwd (ZERO double recompute!)
                if (self.save_dense) try self.messageGateFwd(lw.ctrls[0], ar0, msg0, pre0, false);
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
                try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(pre0), self.ptr(q_norm_w), null, self.ptr(self.s_dq_in), self.ptr(self.s_dh_tmp2), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(q_norm_dw), D));
                try self.messageGateBwd(lw.ctrls[0], ldw.ctrls[0], ar0, msg0, self.s_dh_tmp2, d_ar0, d_msg0, false, !self.save_dense);

                // K: messageGateFwd (if save_dense; reuses s_ctrl_hn on SWA!) -> 1-pass rmsnorm_bwd_ex -> messageGateBwd
                if (self.save_dense) try self.messageGateFwd(lw.ctrls[1], hk_src, msg1, pre1, !full);
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
                try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(pre1), self.ptr(k_norm_w), null, self.ptr(self.s_dk_in), self.ptr(self.s_dh_tmp2), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(k_norm_dw), D));
                try self.messageGateBwd(lw.ctrls[1], ldw.ctrls[1], hk_src, msg1, self.s_dh_tmp2, if (full) d_ar1 else d_ar0, d_msg1, !full, !self.save_dense);

                // V: messageGateFwd (if save_dense; reuses s_ctrl_hn on SWA!) -> 1-pass rmsnorm_bwd_ex -> messageGateBwd
                if (self.save_dense) try self.messageGateFwd(lw.ctrls[2], hv_src, msg2, pre2, !full);
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
                try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(pre2), self.ptr(v_norm_w), null, self.ptr(self.s_dv_in), self.ptr(self.s_dh_tmp2), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(v_norm_dw), D));
                try self.messageGateBwd(lw.ctrls[2], ldw.ctrls[2], hv_src, msg2, self.s_dh_tmp2, if (full) d_ar2 else d_ar0, d_msg2, !full, !self.save_dense);

                // Combined 4-query MessageAttnRes backward (uses precomputed s_bar_w_msg -> HAS_WEIGHTS fast path!)
                const prev = self.prevPassCtx(se.pass_idx);
                try hal.check(hal.osai_inkling_bar_bwd(
                    stream,
                    self.ptr(prev.nb),
                    self.ptr(prev.h),
                    self.ptr(self.w_msg_q[li - CORE_START]),
                    self.ptr(self.s_bar_w_msg),
                    self.ptr(self.s_d_msgs),
                    self.ptr(prev.d_nb),
                    self.ptr(prev.d_h),
                    self.ptr(self.dw_msg_q[li - CORE_START]),
                    bt_i,
                    D,
                    1,
                    4,
                    1,
                    RMS_EPS,
                    1,
                ));
            } else if (full) {
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
                try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(ar0), self.ptr(lw.q_norm), null, self.ptr(self.s_dq_in), self.ptr(d_ar0), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.q_norm), D));

                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
                try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(ar1), self.ptr(lw.k_norm), null, self.ptr(self.s_dk_in), self.ptr(d_ar1), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.k_norm), D));

                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
                try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(ar2), self.ptr(lw.v_norm), null, self.ptr(self.s_dv_in), self.ptr(d_ar2), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.v_norm), D));
            } else {
                // SWA without MessageGate: q_in == k_in == v_in -> sum s_dq_in + s_dk_in + s_dv_in!
                try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.s_dq_in), self.ptr(self.s_dk_in), self.ptr(self.s_dq_in), bt_d_elems));
                try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.s_dq_in), self.ptr(self.s_dv_in), self.ptr(self.s_dq_in), bt_d_elems));
                try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
                try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(ar0), self.ptr(lw.attn_norm), null, self.ptr(self.s_dq_in), self.ptr(d_ar0), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
                try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(ldw.attn_norm), D));
            }

            // Initialize incoming d_h_in into s_dh_cur (boundary layers drop residual skip and pull pushed block grad!)
            if (isBoundaryLayer(li)) {
                const pushed_d_nb = sliceAt(nb_mlp.d_nb, nb_pre.s * bt_d_bytes, bt_d_bytes, bt_d_elems);
                try hal.check(hal.osai_inkling_unweighted_rmsnorm_bwd(stream, self.ptr(sl.h_in), null, self.ptr(pushed_d_nb), self.ptr(self.s_dh_cur), bt_i, D, RMS_EPS, 0));
            } else {
                try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.s_dh_cur), self.ptr(self.s_dh_res), 1.0, bt_d_elems, 1));
            }

            // Pre-Attention BAR backward (uses precomputed s_bar_w_attn -> HAS_WEIGHTS fast path!)
            if (li == 0) {
                try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.s_dh_cur), self.ptr(d_ar0), self.ptr(self.s_dh_cur), bt_d_elems));
            } else {
                const q_cnt: c_int = if (full) 3 else 1;
                try hal.check(hal.osai_inkling_bar_bwd(
                    stream,
                    self.ptr(nb_pre.nb),
                    self.ptr(sl.h_in),
                    self.ptr(self.w_attn_q[li - 1]),
                    self.ptr(self.s_bar_w_attn),
                    self.ptr(self.s_d_ar),
                    self.ptr(nb_pre.d_nb),
                    self.ptr(self.s_dh_cur),
                    self.ptr(self.dw_attn_q[li - 1]),
                    bt_i,
                    D,
                    @intCast(nb_pre.s),
                    q_cnt,
                    1,
                    RMS_EPS,
                    1,
                ));
            }

            // --- (f) Loop Pass Boundary Handoffs in Reverse ---
            if (li == CORE_START) {
                // Accumulate this pass's d_h_in (which includes B1 grad from slot 1!) into d_pre_loop_accum
                try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.d_pre_loop_accum), self.ptr(self.s_dh_cur), self.ptr(self.d_pre_loop_accum), bt_d_elems));
                // Merge B0 block grads from Pass 2 / Pass 1 back into d_nb_p0[0]
                if (se.pass_idx == 2) {
                    try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.d_nb_p0), self.ptr(self.d_nb_p2), self.ptr(self.d_nb_p0), bt_d_elems));
                    // Start Pass 1 reverse from d_prev_h_p1 (accumulated from all 12 Pass 2 MessageAttnRes!)
                    try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.s_dh_cur), self.ptr(self.d_prev_h_p1), 1.0, bt_d_elems, 1));
                } else if (se.pass_idx == 1) {
                    try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.d_nb_p0), self.ptr(self.d_nb_p1), self.ptr(self.d_nb_p0), bt_d_elems));
                    // Start Pass 0 reverse from d_prev_h_p0 (all 12 Pass 1 MessageAttnRes + layer 23 Backout!)
                    try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.s_dh_cur), self.ptr(self.d_prev_h_p0), 1.0, bt_d_elems, 1));
                } else {
                    // Start Preamble (layer 5..0) reverse from d_pre_loop_accum (all 3 passes merged!)
                    try hal.check(hal.osai_inkling_add_scaled_bf16(stream, self.ptr(self.s_dh_cur), self.ptr(self.d_pre_loop_accum), 1.0, bt_d_elems, 1));
                }
            }
        }

        // 5. Merge all 48 X0 skip gradients into d_x0, then 1-pass embed_norm backward + embed_bwd!
        try hal.check(hal.osai_add_bf16_fast(stream, self.ptr(self.s_dh_cur), self.ptr(self.d_x0_accum), self.ptr(self.s_dh_cur), bt_d_elems));
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.s_tmp_f32), D * @sizeOf(f32)));
        try hal.check(hal.osai_rmsnorm_bwd_ex(stream, self.ptr(self.emb_raw), self.ptr(self.w_embed_norm), null, self.ptr(self.s_dh_cur), self.ptr(self.s_dh_res), self.ptr(self.s_tmp_f32), bt_i, D, RMS_EPS, 0));
        try hal.check(hal.osai_f32_to_bf16_add(self.ctx, self.ptr(self.s_tmp_f32), self.ptr(self.dw_embed_norm), D));
        try hal.check(hal.osai_embed_bwd(self.ctx, self.ptr(self.input_ids), self.ptr(self.s_dh_res), self.ptr(self.dw_emb), bt_i, D));
    }

    // =========================================================================
    // Optimizer Helpers (Global Grad Clip + Differential NorMuon / AdamW)
    // =========================================================================
    fn accumBf16Norm(self: *Inkling2Trainer, sl: SlabSlice) !void {
        if (sl.elem_count == 0) return;
        try hal.check(hal.osai_accum_grad_norm_sq(self.ctx, self.ptr(sl), self.ptr(self.grad_norm_sq_dev), sl.elem_count));
    }

    fn accumF32Norm(self: *Inkling2Trainer, sl: SlabSlice) !void {
        if (sl.elem_count == 0) return;
        try hal.check(hal.osai_inkling_accum_grad_norm_sq_f32(hal.osai_cuda_get_stream(self.ctx), self.ptr(sl), self.ptr(self.grad_norm_sq_dev), sl.elem_count));
    }

    fn adamBf16(self: *Inkling2Trainer, w: SlabSlice, dw: SlabSlice, m: SlabSlice, v: SlabSlice, lr: f32, wd: f32, salt: u32) !void {
        if (w.elem_count == 0) return;
        try hal.check(hal.osai_stochastic_bf16_adamw_fast(
            hal.osai_cuda_get_stream(self.ctx),
            self.ptr(w),
            self.ptr(dw),
            self.ptr(m),
            self.ptr(v),
            self.ptr(self.clip_scale_dev),
            self.ptr(self.step_counter_dev),
            w.elem_count,
            lr,
            self.opts.beta1,
            self.opts.beta2,
            self.opts.eps,
            wd,
            salt,
        ));
    }

    fn adamF32(self: *Inkling2Trainer, w: SlabSlice, dw: SlabSlice, m: SlabSlice, v: SlabSlice, lr: f32, wd: f32) !void {
        if (w.elem_count == 0) return;
        try hal.check(hal.osai_inkling_adamw_f32_step(
            hal.osai_cuda_get_stream(self.ctx),
            self.ptr(w),
            self.ptr(dw),
            self.ptr(m),
            self.ptr(v),
            self.ptr(self.clip_scale_dev),
            self.ptr(self.step_counter_dev),
            w.elem_count,
            lr,
            self.opts.beta1,
            self.opts.beta2,
            self.opts.eps,
            wd,
        ));
    }

    fn opt2D(self: *Inkling2Trainer, w: SlabSlice, dw: SlabSlice, m: SlabSlice, v: SlabSlice, rows: usize, cols: usize, lr_adam: f32, lr_muon: f32, salt: u32) !void {
        if (w.elem_count == 0) return;
        if (self.opts.optimizer == .normuon) {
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
                self.ptr(self.clip_scale_dev),
                self.ptr(self.step_counter_dev),
                @intCast(rows),
                @intCast(cols),
                lr_muon,
                self.opts.beta2,
                self.opts.wd,
                5,
                salt,
            ));
        } else {
            try self.adamBf16(w, dw, m, v, lr_adam, self.opts.wd, salt);
        }
    }

    fn applyOptimizerStep(self: *Inkling2Trainer, lr_mult: f32) !f32 {
        if (self.logp_only) return error.LogpOnlyTrainer;
        try hal.check(hal.osai_inc_u32_dev(self.ctx, self.ptr(self.step_counter_dev)));
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, self.ptr(self.grad_norm_sq_dev), @sizeOf(f32)));

        // 0. Multi-GPU Data-Parallel gradient synchronization in TWO contiguous AllReduce calls!
        if (self.opts.dist_ctx) |dctx| {
            if (dist_hal.osai_dist_world_size(dctx) > 1) {
                const stream = hal.osai_cuda_get_stream(self.ctx);
                try hal.check(dist_hal.osai_dist_allreduce_bucketed_bf16(
                    dctx,
                    @ptrFromInt(self.slab_base + self.grads_bf16_offset),
                    self.grads_bf16_bytes / 2,
                    16 * 1024 * 1024,
                    1,
                    stream,
                ));
                try hal.check(dist_hal.osai_dist_allreduce_f32(
                    dctx,
                    @as([*]f32, @ptrFromInt(self.slab_base + self.grads_f32_offset)),
                    self.grads_f32_bytes / 4,
                    1,
                    stream,
                ));
            }
        }

        // 1. Exact global L2 grad norm across EVERY BF16 & FP32 parameter in TWO contiguous vectorized passes!
        //    (All 256B alignment gaps inside grads_region are exact 0.0 from the per-step single memset -> bit-identical, -847 kernel launches!)
        try hal.check(hal.osai_accum_grad_norm_sq(
            self.ctx,
            @ptrFromInt(self.slab_base + self.grads_bf16_offset),
            self.ptr(self.grad_norm_sq_dev),
            self.grads_bf16_bytes / 2,
        ));
        try hal.check(hal.osai_inkling_accum_grad_norm_sq_f32(
            hal.osai_cuda_get_stream(self.ctx),
            @ptrFromInt(self.slab_base + self.grads_f32_offset),
            self.ptr(self.grad_norm_sq_dev),
            self.grads_f32_bytes / 4,
        ));

        try hal.check(hal.osai_compute_clip_scale(self.ctx, self.ptr(self.grad_norm_sq_dev), self.ptr(self.clip_scale_dev), self.opts.grad_clip));

        const lr_b = self.opts.lr_base * lr_mult;
        const lr_g = self.opts.lr_graft * lr_mult;
        const lr_m = self.opts.muon_lr * lr_mult;
        const lr_m_graft = lr_m * (self.opts.lr_graft / @max(self.opts.lr_base, 1e-8));
        const wd = self.opts.wd;

        // 2. Apply updates (embeddings/norms/1D/experts/sparse -> AdamW; 2D dense trunk/hubs -> NorMuon!)
        try self.adamBf16(self.w_emb, self.dw_emb, self.m_emb, self.v_emb, lr_b, wd, 1);
        try self.adamBf16(self.w_embed_norm, self.dw_embed_norm, self.m_embed_norm, self.v_embed_norm, lr_b, 0.0, 2);
        try self.adamBf16(self.w_final_norm, self.dw_final_norm, self.m_final_norm, self.v_final_norm, lr_b, 0.0, 3);
        try self.adamBf16(self.w_unembed, self.dw_unembed, self.m_unembed, self.v_unembed, lr_b, wd, 4);

        for (0..L_PHYS) |li| {
            const w = self.w_layers[li];
            const g = self.dw_layers[li];
            const m = self.m_layers[li];
            const v = self.v_layers[li];
            const wf = self.w_layers_f32[li];
            const gf = self.dw_layers_f32[li];
            const mf = self.m_layers_f32[li];
            const vf = self.v_layers_f32[li];
            const bs: u32 = @intCast(100 + li * 40);

            try self.adamBf16(w.attn_norm, g.attn_norm, m.attn_norm, v.attn_norm, lr_b, 0.0, bs + 0);
            try self.adamBf16(w.q_norm, g.q_norm, m.q_norm, v.q_norm, lr_b, 0.0, bs + 1);
            try self.adamBf16(w.k_norm, g.k_norm, m.k_norm, v.k_norm, lr_b, 0.0, bs + 2);
            try self.adamBf16(w.v_norm, g.v_norm, m.v_norm, v.v_norm, lr_b, 0.0, bs + 3);
            try self.adamBf16(w.mlp_norm, g.mlp_norm, m.mlp_norm, v.mlp_norm, lr_b, 0.0, bs + 4);

            for (0..4) |ci| {
                const cs = bs + 5 + @as(u32, @intCast(ci * 4));
                try self.adamBf16(w.ctrls[ci].down_h, g.ctrls[ci].down_h, m.ctrls[ci].down_h, v.ctrls[ci].down_h, lr_b, wd, cs + 0);
                try self.adamBf16(w.ctrls[ci].down_m, g.ctrls[ci].down_m, m.ctrls[ci].down_m, v.ctrls[ci].down_m, lr_b, wd, cs + 1);
                try self.adamBf16(w.ctrls[ci].forget_w, g.ctrls[ci].forget_w, m.ctrls[ci].forget_w, v.ctrls[ci].forget_w, lr_b, wd, cs + 2);
                try self.adamBf16(w.ctrls[ci].gain_w, g.ctrls[ci].gain_w, m.ctrls[ci].gain_w, v.ctrls[ci].gain_w, lr_b, wd, cs + 3);
            }

            try self.opt2D(w.wq, g.wq, m.wq, v.wq, Q_DIM, D, lr_b, lr_m, bs + 21);
            try self.opt2D(w.wk, g.wk, m.wk, v.wk, KV_DIM, D, lr_b, lr_m, bs + 22);
            try self.opt2D(w.wv, g.wv, m.wv, v.wv, KV_DIM, D, lr_b, lr_m, bs + 23);
            try self.opt2D(w.gate_attn, g.gate_attn, m.gate_attn, v.gate_attn, Q_DIM, D, lr_b, lr_m, bs + 24);
            try self.opt2D(w.wo, g.wo, m.wo, v.wo, D, Q_DIM, lr_b, lr_m, bs + 25);
            try self.adamBf16(w.wr, g.wr, m.wr, v.wr, lr_b, wd, bs + 26);
            try self.adamBf16(w.q_clip_scale, g.q_clip_scale, m.q_clip_scale, v.q_clip_scale, lr_b, 0.0, bs + 27);
            try self.adamBf16(w.rel_clip_scale, g.rel_clip_scale, m.rel_clip_scale, v.rel_clip_scale, lr_b, 0.0, bs + 28);
            try self.adamBf16(w.rel_proj, g.rel_proj, m.rel_proj, v.rel_proj, lr_b, wd, bs + 29);
            try self.adamBf16(w.sink_proj, g.sink_proj, m.sink_proj, v.sink_proj, lr_b, wd, bs + 30);
            try self.adamBf16(w.k_static_w, g.k_static_w, m.k_static_w, v.k_static_w, lr_b, 0.0, bs + 31);
            try self.adamBf16(w.k_weight_proj, g.k_weight_proj, m.k_weight_proj, v.k_weight_proj, lr_b, wd, bs + 32);
            try self.adamBf16(w.v_static_w, g.v_static_w, m.v_static_w, v.v_static_w, lr_b, 0.0, bs + 33);
            try self.adamBf16(w.v_weight_proj, g.v_weight_proj, m.v_weight_proj, v.v_weight_proj, lr_b, wd, bs + 34);

            try self.adamBf16(w.gate_w, g.gate_w, m.gate_w, v.gate_w, lr_b, wd, bs + 35);
            try self.adamBf16(w.w13, g.w13, m.w13, v.w13, lr_b, wd, bs + 36);
            try self.adamBf16(w.w2, g.w2, m.w2, v.w2, lr_b, wd, bs + 37);

            // OSAI Grafts (higher lr_graft!)
            try self.opt2D(w.hub_gu, g.hub_gu, m.hub_gu, v.hub_gu, 2 * D_HUB, D, lr_g, @min(lr_m_graft, 4e-3), bs + 38);
            try self.opt2D(w.hub_down, g.hub_down, m.hub_down, v.hub_down, D, D_HUB, lr_g, @min(lr_m_graft, 4e-3), bs + 39);
            try self.adamBf16(w.ple_emb, g.ple_emb, m.ple_emb, v.ple_emb, lr_g, wd, bs + 40);
            try self.adamBf16(w.ple_proj, g.ple_proj, m.ple_proj, v.ple_proj, lr_g, wd, bs + 41);

            try self.adamF32(wf.attn_sconv_w, gf.attn_sconv_w, mf.attn_sconv_w, vf.attn_sconv_w, lr_b, 0.0);
            try self.adamF32(wf.mlp_sconv_w, gf.mlp_sconv_w, mf.mlp_sconv_w, vf.mlp_sconv_w, lr_b, 0.0);
            try self.adamF32(wf.k_sconv_w, gf.k_sconv_w, mf.k_sconv_w, vf.k_sconv_w, lr_b, 0.0);
            try self.adamF32(wf.v_sconv_w, gf.v_sconv_w, mf.v_sconv_w, vf.v_sconv_w, lr_b, 0.0);
            if (li > 0) try self.adamF32(self.w_attn_q[li - 1], self.dw_attn_q[li - 1], self.m_attn_q[li - 1], self.v_attn_q[li - 1], lr_b, 0.0);
            try self.adamF32(self.w_mlp_q[li], self.dw_mlp_q[li], self.m_mlp_q[li], self.v_mlp_q[li], lr_b, 0.0);
        }
        try self.adamF32(self.w_out_q, self.dw_out_q, self.m_out_q, self.v_out_q, lr_b, 0.0);
        for (0..N_CORE) |ci| {
            try self.adamF32(self.w_msg_q[ci], self.dw_msg_q[ci], self.m_msg_q[ci], self.v_msg_q[ci], lr_b, 0.0);
        }
        for (0..3) |ei| {
            const w = self.w_engrams[ei];
            const g = self.dw_engrams[ei];
            const m = self.m_engrams[ei];
            const v = self.v_engrams[ei];
            const es: u32 = @intCast(5000 + ei * 10);
            try self.adamBf16(w.tab_bi, g.tab_bi, m.tab_bi, v.tab_bi, lr_g, wd, es + 0);
            try self.adamBf16(w.tab_tri, g.tab_tri, m.tab_tri, v.tab_tri, lr_g, wd, es + 1);
            try self.adamBf16(w.tab_skip, g.tab_skip, m.tab_skip, v.tab_skip, lr_g, wd, es + 2);
            try self.adamBf16(w.proj, g.proj, m.proj, v.proj, lr_g, wd, es + 3);
            try self.opt2D(w.gate_proj_w, g.gate_proj_w, m.gate_proj_w, v.gate_proj_w, D, D, lr_g, @min(lr_m_graft, 4e-3), es + 4);
            try self.adamBf16(w.gate_proj_b, g.gate_proj_b, m.gate_proj_b, v.gate_proj_b, lr_g, 0.0, es + 5);
            try self.adamF32(self.w_engram_res_scale[ei], self.dw_engram_res_scale[ei], self.m_engram_res_scale[ei], self.v_engram_res_scale[ei], lr_g, 0.0);
        }
        try self.adamF32(self.w_loop_router_bias, self.dw_loop_router_bias, self.m_loop_router_bias, self.v_loop_router_bias, lr_g, 0.0);
        try self.adamF32(self.w_alpha_x0, self.dw_alpha_x0, self.m_alpha_x0, self.v_alpha_x0, lr_g, 0.0);
        try self.adamF32(self.w_alpha_backout, self.dw_alpha_backout, self.m_alpha_backout, self.v_alpha_backout, lr_g, 0.0);

        var gn_sq: f32 = 0.0;
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &gn_sq, self.ptr(self.grad_norm_sq_dev), @sizeOf(f32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));
        return @sqrt(@max(gn_sq, 0.0));
    }

    // =========================================================================
    // Packed-Sequence Loading Helper (`seq[0..T]` -> input=seq, target=shifted with tail ignored!)
    // =========================================================================
    fn uploadPackedBatch(self: *Inkling2Trainer, raw_tokens: []const u32, seq_start: usize, n_seqs: usize, pin_slot: usize) !void {
        const b = self.opts.batch;
        const t = self.opts.seq;
        const bt = b * t;
        const base = pin_slot * bt;
        for (0..b) |bi| {
            const si = (seq_start + bi) % n_seqs;
            const src = raw_tokens[si * t .. (si + 1) * t];
            for (src) |tok_id| {
                if (tok_id >= V_UNPADDED) return error.TokenIdOutOfRange;
            }
            const dst_in = self.pin_in[base + bi * t .. base + (bi + 1) * t];
            const dst_tgt = self.pin_tgt[base + bi * t .. base + (bi + 1) * t];
            @memcpy(dst_in, src);
            @memcpy(dst_tgt[0 .. t - 1], src[1..t]);
            dst_tgt[t - 1] = 0xFFFFFFFF; // Masked to 0 loss & 0 grad in CCE (exact s[:,:-1]->s[:,1:]!)
        }
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.input_ids), @ptrCast(self.pin_in + base), bt * @sizeOf(u32)));
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.target_ids), @ptrCast(self.pin_tgt + base), bt * @sizeOf(u32)));
    }

    fn uploadRustBatch(self: *Inkling2Trainer, rust_loader: *loader_hal.ZellerLoader, pin_slot: usize) !void {
        const bt = self.opts.batch * self.opts.seq;
        const base = pin_slot * bt;
        if (loader_hal.zeller_loader_next_batch(rust_loader, self.pin_in + base, self.pin_tgt + base) != 0) {
            return error.RustLoaderBatchFailed;
        }
        const in_slice = self.pin_in[base .. base + bt];
        const tgt_slice = self.pin_tgt[base .. base + bt];
        for (in_slice, tgt_slice) |tok_in, tok_tgt| {
            if (tok_in >= V_UNPADDED) return error.TokenIdOutOfRange;
            if (tok_tgt >= V_UNPADDED and tok_tgt != 0xFFFFFFFF) return error.TokenIdOutOfRange;
        }
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.input_ids), @ptrCast(self.pin_in + base), bt * @sizeOf(u32)));
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.target_ids), @ptrCast(self.pin_tgt + base), bt * @sizeOf(u32)));
    }

    /// Accumulate exact physical-layer MoE counts across all `ga` microbatches, all loop visits,
    /// and all data-parallel ranks, then update `gate_bias_f32[li]` ONCE per physical layer!
    fn applyRouterBiasUpdates(self: *Inkling2Trainer, ga: usize) !void {
        if (self.opts.router_bias_gamma <= 0.0) return;
        try hal.check(hal.osai_cuda_sync(self.ctx));

        var phys_f32 = [_]f32{0.0} ** (L_PHYS * E);
        for (0..ga) |ga_i| {
            const mb_off = ga_i * L_EFF * E;
            for (self.schedule, 0..) |se, si| {
                const slot_off = mb_off + si * E;
                const dst_off = se.phys_layer * E;
                for (0..E) |e_i| {
                    phys_f32[dst_off + e_i] += @floatFromInt(self.pin_slot_counts[slot_off + e_i]);
                }
            }
        }

        const stream = hal.osai_cuda_get_stream(self.ctx);
        const ws: usize = @max(self.opts.world_size, 1);
        if (self.opts.dist_ctx) |dctx| {
            if (dist_hal.osai_dist_world_size(dctx) > 1) {
                try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.phys_counts_f32_dev), &phys_f32, phys_f32.len * @sizeOf(f32)));
                try hal.check(dist_hal.osai_dist_allreduce_f32(
                    dctx,
                    @as([*]f32, @ptrCast(@alignCast(self.ptr(self.phys_counts_f32_dev)))),
                    phys_f32.len,
                    0, // exact sum across ranks
                    stream,
                ));
                try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &phys_f32, self.ptr(self.phys_counts_f32_dev), phys_f32.len * @sizeOf(f32)));
                try hal.check(hal.osai_cuda_sync(self.ctx));
            }
        }

        var phys_i32 = [_]i32{0} ** (L_PHYS * E);
        for (0..L_PHYS * E) |idx| {
            phys_i32[idx] = @intFromFloat(@round(phys_f32[idx]));
        }
        try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.phys_counts_i32_dev), &phys_i32, phys_i32.len * @sizeOf(i32)));

        const bt = self.opts.batch * self.opts.seq;
        for (0..L_PHYS) |li| {
            const visits_li: usize = if (isCoreLayer(li)) N_PASSES else 1;
            const total_bt_li: c_int = @intCast(bt * ga * ws * visits_li);
            try hal.check(hal.osai_moe_update_expert_bias(
                stream,
                self.ptr(self.gate_bias_f32[li]),
                self.ptrOff(self.phys_counts_i32_dev, li * E * @sizeOf(i32)),
                total_bt_li,
                E,
                TOP_K,
                self.opts.router_bias_gamma,
                2.0,
            ));
        }
    }

    /// Forward-only exact BF16 unweighted NLL on a single packed micro-batch.
    pub fn evalMicroBatchNll(self: *Inkling2Trainer, raw_tokens: []const u32, seq_start: usize, n_seqs: usize) !f64 {
        const prev_eval = self.in_eval;
        self.in_eval = true;
        defer self.in_eval = prev_eval;

        try self.uploadPackedBatch(raw_tokens, seq_start, n_seqs, 0);
        try self.recordForwardPass();
        const bt = self.opts.batch * self.opts.seq;
        try hal.check(hal.osai_inkling_cce_weighted_fwd_bwd_ex(
            hal.osai_cuda_get_stream(self.ctx),
            hal.osai_cuda_get_lt_handle(self.ctx),
            hal.osai_cuda_get_lt_workspace(self.ctx),
            hal.osai_cuda_get_lt_workspace_bytes(self.ctx),
            self.ptr(self.h_final_norm),
            self.ptr(self.w_unembed),
            self.ptr(self.target_ids),
            self.ptr(self.loss_dev),
            null,
            null,
            self.ptr(self.s_cce_scratch),
            self.s_cce_scratch.bytes,
            @intCast(bt),
            D,
            V_UNPADDED,
            V_PADDED,
            LOGIT_SOFTCAP,
            @intCast(self.opts.cce_chunk_tokens),
            0,
            0.0,
            0.0,
            0.0,
        ));
        var loss_raw: f32 = 0.0;
        try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, &loss_raw, self.ptr(self.loss_dev), @sizeOf(f32)));
        try hal.check(hal.osai_cuda_sync(self.ctx));
        // Rescale exact valid-token mean (T-1 valid targets out of T per sequence!)
        const t_f: f64 = @floatFromInt(self.opts.seq);
        return @as(f64, loss_raw) * (t_f / (t_f - 1.0));
    }

    /// Execute ONE full gradient-accumulated training step (`batch * grad_accum * seq` tokens).
    pub fn trainStep(
        self: *Inkling2Trainer,
        train_tokens: []const u32,
        n_train_seqs: usize,
        seq_cursor: *usize,
        lr_mult: f32,
    ) !StepStats {
        if (self.logp_only) return error.LogpOnlyTrainer;
        try hal.check(hal.osai_cuda_sync(self.ctx));
        var timer = try std.time.Timer.start();

        // 1. Zero entire persistent gradient region in ONE 1.5ms memset
        try hal.check(hal.osai_cuda_memset_zero(self.ctx, @ptrFromInt(self.slab_base + self.grads_region_offset), self.grads_region_bytes));

        const ga = @max(self.opts.grad_accum, 1);
        const t_f: f64 = @floatFromInt(self.opts.seq);
        const valid_scale: f64 = t_f / (t_f - 1.0);
        // Scale gradients by (T / (T-1)) / grad_accum so exact mean over valid tokens matches PyTorch!
        const grad_scale: f32 = @floatCast(valid_scale / @as(f64, @floatFromInt(ga)));

        // First step in this process runs eagerly to warm cuBLASLt LRU caches, opt-in smem attrs, & FP8 scales;
        // Second step+ captures & replays the entire 48-layer fwd + CCE + 48-layer bwd in ONE CUDA Graph!
        const can_capture = self.opts.use_cuda_graph and (self.steps_this_process >= 1);
        for (0..ga) |ga_i| {
            try self.uploadPackedBatch(train_tokens, seq_cursor.*, n_train_seqs, ga_i);
            seq_cursor.* = (seq_cursor.* + self.opts.batch) % n_train_seqs;
            if (can_capture and !self.graph_captured) {
                try hal.check(hal.osai_cuda_graph_begin(self.ctx));
                try self.recordForwardPass();
                try self.recordBackwardMicroBatch(grad_scale);
                try hal.check(hal.osai_cuda_graph_end(self.ctx));
                self.graph_captured = true;
                try hal.check(hal.osai_cuda_graph_launch(self.ctx));
            } else if (self.graph_captured) {
                try hal.check(hal.osai_cuda_graph_launch(self.ctx));
            } else {
                try self.recordForwardPass();
                try self.recordBackwardMicroBatch(grad_scale);
            }
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, @ptrCast(self.pin_loss + ga_i), self.ptr(self.loss_dev), @sizeOf(f32)));
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, @ptrCast(self.pin_slot_counts + ga_i * L_EFF * E), self.ptr(self.all_slot_counts), L_EFF * E * @sizeOf(i32)));
        }

        // Exact physical-layer aux-loss-free expert bias update across all microbatches, loop visits & DP ranks
        try self.applyRouterBiasUpdates(ga);

        const t_opt0 = timer.read();
        const gn = try self.applyOptimizerStep(lr_mult);
        const t_end = timer.read();
        if (self.step_count_host == 0 and self.opts.precision == .fp8) {
            hal.osai_fp8_set_skip_bootstrap(1);
        }
        self.step_count_host += 1;
        self.steps_this_process += 1;

        var loss_sum: f64 = 0.0;
        for (0..ga) |ga_i| {
            loss_sum += @as(f64, self.pin_loss[ga_i]) * valid_scale;
        }

        return .{
            .loss = @floatCast(loss_sum / @as(f64, @floatFromInt(ga))),
            .grad_norm = gn,
            .step_ms = @as(f64, @floatFromInt(t_end)) / 1e6,
            .opt_ms = @as(f64, @floatFromInt(t_end - t_opt0)) / 1e6,
            .lr_base = self.opts.lr_base * lr_mult,
            .lr_graft = self.opts.lr_graft * lr_mult,
            .lr_muon = self.opts.muon_lr * lr_mult,
        };
    }

    /// Execute ONE full gradient-accumulated training step streaming from the zero-stall Rust ring-buffer loader.
    pub fn trainStepStream(
        self: *Inkling2Trainer,
        rust_loader: *loader_hal.ZellerLoader,
        lr_mult: f32,
    ) !StepStats {
        try hal.check(hal.osai_cuda_sync(self.ctx));
        var timer = try std.time.Timer.start();

        try hal.check(hal.osai_cuda_memset_zero(self.ctx, @ptrFromInt(self.slab_base + self.grads_region_offset), self.grads_region_bytes));

        const ga = @max(self.opts.grad_accum, 1);
        // Rust loader emits dense valid next-token pairs for all T positions -> valid_scale = 1.0
        const grad_scale: f32 = @floatCast(1.0 / @as(f64, @floatFromInt(ga)));

        const can_capture = self.opts.use_cuda_graph and (self.steps_this_process >= 1);
        for (0..ga) |ga_i| {
            try self.uploadRustBatch(rust_loader, ga_i);
            if (can_capture and !self.graph_captured) {
                try hal.check(hal.osai_cuda_graph_begin(self.ctx));
                try self.recordForwardPass();
                try self.recordBackwardMicroBatch(grad_scale);
                try hal.check(hal.osai_cuda_graph_end(self.ctx));
                self.graph_captured = true;
                try hal.check(hal.osai_cuda_graph_launch(self.ctx));
            } else if (self.graph_captured) {
                try hal.check(hal.osai_cuda_graph_launch(self.ctx));
            } else {
                try self.recordForwardPass();
                try self.recordBackwardMicroBatch(grad_scale);
            }
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, @ptrCast(self.pin_loss + ga_i), self.ptr(self.loss_dev), @sizeOf(f32)));
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, @ptrCast(self.pin_slot_counts + ga_i * L_EFF * E), self.ptr(self.all_slot_counts), L_EFF * E * @sizeOf(i32)));
        }

        try self.applyRouterBiasUpdates(ga);

        const t_opt0 = timer.read();
        const gn = try self.applyOptimizerStep(lr_mult);
        const t_end = timer.read();
        if (self.step_count_host == 0 and self.opts.precision == .fp8) {
            hal.osai_fp8_set_skip_bootstrap(1);
        }
        self.step_count_host += 1;
        self.steps_this_process += 1;

        var loss_sum: f64 = 0.0;
        for (0..ga) |ga_i| {
            loss_sum += @as(f64, self.pin_loss[ga_i]);
        }

        return .{
            .loss = @floatCast(loss_sum / @as(f64, @floatFromInt(ga))),
            .grad_norm = gn,
            .step_ms = @as(f64, @floatFromInt(t_end)) / 1e6,
            .opt_ms = @as(f64, @floatFromInt(t_end - t_opt0)) / 1e6,
            .lr_base = self.opts.lr_base * lr_mult,
            .lr_graft = self.opts.lr_graft * lr_mult,
            .lr_muon = self.opts.muon_lr * lr_mult,
        };
    }

    /// Evaluate exact BF16 unweighted multi-domain holdout NLL & BPB.
    /// Reads `{data_dir}/manifest.json` `"val_domains"` dynamically (up to 8 domains, sorted by name),
    /// falling back to Wave-2's 4 domains (`code`, `math`, `science`, `web`) if absent.
    pub fn evalWave2(self: *Inkling2Trainer, data_dir: []const u8) !Wave2EvalReport {
        const DomSpec = struct {
            name_buf: [32]u8 = std.mem.zeroes([32]u8),
            name_len: usize = 0,
            bpt: f64 = 3.5,
            fn nameSlice(d: *const @This()) []const u8 {
                return d.name_buf[0..d.name_len];
            }
            fn make(nm: []const u8, bpt_v: f64) @This() {
                var out: @This() = .{ .bpt = bpt_v };
                const n = @min(nm.len, out.name_buf.len);
                @memcpy(out.name_buf[0..n], nm[0..n]);
                out.name_len = n;
                return out;
            }
        };

        var specs_list = std.ArrayList(DomSpec).init(self.allocator);
        defer specs_list.deinit();

        // Try loading dynamic val_domains from {data_dir}/manifest.json (collect ALL, sort alphabetically, then cap)
        const man_path = try std.fmt.allocPrint(self.allocator, "{s}/manifest.json", .{data_dir});
        defer self.allocator.free(man_path);
        if (std.fs.cwd().readFileAlloc(self.allocator, man_path, 4 * 1024 * 1024)) |man_raw| {
            defer self.allocator.free(man_raw);
            if (std.json.parseFromSlice(std.json.Value, self.allocator, man_raw, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    if (parsed.value.object.get("val_domains")) |vd_val| {
                        if (vd_val == .object) {
                            var it = vd_val.object.iterator();
                            while (it.next()) |entry| {
                                var bpt_v: f64 = 0.0;
                                if (entry.value_ptr.* == .object) {
                                    if (entry.value_ptr.object.get("bpt")) |bv| {
                                        switch (bv) {
                                            .float => |f| bpt_v = f,
                                            .integer => |i| bpt_v = @floatFromInt(i),
                                            else => {},
                                        }
                                    }
                                }
                                if (!std.math.isFinite(bpt_v) or bpt_v <= 0.0) {
                                    return error.InvalidEvalDomainBpt;
                                }
                                try specs_list.append(DomSpec.make(entry.key_ptr.*, bpt_v));
                            }
                        }
                    }
                }
            } else |_| return error.InvalidEvalManifest;
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }

        var specs: [MAX_EVAL_DOMAINS]DomSpec = undefined;
        var n_specs: usize = 0;

        if (specs_list.items.len == 0) {
            specs[0] = DomSpec.make("code", 3.505096435546875);
            specs[1] = DomSpec.make("math", 3.0736541748046875);
            specs[2] = DomSpec.make("science", 3.44146728515625);
            specs[3] = DomSpec.make("web", 3.807952880859375);
            n_specs = 4;
        } else {
            // Sort ALL domains deterministically BEFORE taking up to MAX_EVAL_DOMAINS
            std.mem.sort(DomSpec, specs_list.items, {}, struct {
                fn lessThan(_: void, a: DomSpec, b: DomSpec) bool {
                    return std.mem.lessThan(u8, a.nameSlice(), b.nameSlice());
                }
            }.lessThan);
            n_specs = @min(specs_list.items.len, MAX_EVAL_DOMAINS);
            for (0..n_specs) |di| specs[di] = specs_list.items[di];
        }

        const ln2: f64 = @log(2.0);
        var doms: [MAX_EVAL_DOMAINS]DomainEval = [_]DomainEval{.{}} ** MAX_EVAL_DOMAINS;
        var sum_nll: f64 = 0.0;
        var sum_bpb: f64 = 0.0;

        for (0..n_specs) |di| {
            const dname = specs[di].nameSlice();
            const path = try std.fmt.allocPrint(self.allocator, "{s}/val_{s}/shard_00000.bin", .{ data_dir, dname });
            defer self.allocator.free(path);
            const raw_bytes = try std.fs.cwd().readFileAlloc(self.allocator, path, 256 * 1024 * 1024);
            defer self.allocator.free(raw_bytes);
            if (raw_bytes.len < @sizeOf(u32) or (raw_bytes.len % @sizeOf(u32)) != 0) {
                return error.InvalidEvalShard;
            }
            const n_toks = raw_bytes.len / @sizeOf(u32);
            const toks: []const u32 = @as([*]const u32, @ptrCast(@alignCast(raw_bytes.ptr)))[0..n_toks];
            const n_seqs = n_toks / self.opts.seq;
            var dom_loss_sum: f64 = 0.0;
            var n_batches: usize = 0;
            var s0: usize = 0;
            while (s0 + self.opts.batch <= n_seqs) : (s0 += self.opts.batch) {
                dom_loss_sum += try self.evalMicroBatchNll(toks, s0, n_seqs);
                n_batches += 1;
            }
            if (n_batches == 0) {
                std.debug.print("[Inkling2] Eval domain '{s}' has 0 complete batches (n_seqs={d}, batch={d}, seq={d})\n", .{ dname, n_seqs, self.opts.batch, self.opts.seq });
                return error.EmptyEvalDomain;
            }
            const nll = dom_loss_sum / @as(f64, @floatFromInt(n_batches));
            if (!std.math.isFinite(nll)) return error.NonFiniteEvalLoss;
            const bpb = nll / (ln2 * specs[di].bpt);
            doms[di].setName(dname);
            doms[di].nll = nll;
            doms[di].bpb = bpb;
            doms[di].ppl = @exp(@min(nll, 20.0));
            doms[di].bpt = specs[di].bpt;
            sum_nll += nll;
            sum_bpb += bpb;
        }
        const denom: f64 = @floatFromInt(@max(n_specs, 1));
        const mean_nll = sum_nll / denom;
        const mean_bpb = sum_bpb / denom;
        return .{
            .mean_nll = mean_nll,
            .mean_bpb = mean_bpb,
            .mean_ppl = @exp(@min(mean_nll, 20.0)),
            .n_domains = n_specs,
            .domains = doms,
        };
    }

    /// Atomically export updated `model.safetensors` & `osai_graft.safetensors` into `out_dir`.
    pub fn saveCheckpoint(self: *Inkling2Trainer, out_dir: []const u8) !void {
        try hal.check(hal.osai_cuda_sync(self.ctx));
        try std.fs.cwd().makePath(out_dir);

        var arena_alloc = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_alloc.deinit();
        const a = arena_alloc.allocator();

        // Copy metadata/config/tokenizer files verbatim from seed checkpoint dir (skip if writing in-place)
        const src_dir = self.opts.resume_dir orelse self.opts.ckpt_dir;
        if (!std.mem.eql(u8, src_dir, out_dir)) {
            const aux_files = [_][]const u8{ "config.json", "graft_config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "modeling_osai_inkling2_graft.py" };
            for (aux_files) |fn_name| {
                const src_p = try std.fmt.allocPrint(a, "{s}/{s}", .{ src_dir, fn_name });
                const dst_p = try std.fmt.allocPrint(a, "{s}/{s}", .{ out_dir, fn_name });
                std.fs.cwd().copyFile(src_p, std.fs.cwd(), dst_p, .{}) catch {};
            }
        }

        const Helper = struct {
            fn addRaw(tr: *const Inkling2Trainer, alloc: std.mem.Allocator, list: *std.ArrayList(stw.TensorSpec), name: []const u8, dtype: stw.DType, shape: []const usize, sl: SlabSlice) !void {
                const buf = try alloc.alloc(u8, sl.bytes);
                try hal.check(hal.osai_cuda_memcpy_d2h_async(tr.ctx, buf.ptr, tr.ptr(sl), sl.bytes));
                try list.append(.{ .name = name, .dtype = dtype, .shape = try alloc.dupe(usize, shape), .bytes = buf });
            }
            fn addBf16AsF32(tr: *const Inkling2Trainer, alloc: std.mem.Allocator, list: *std.ArrayList(stw.TensorSpec), name: []const u8, shape: []const usize, sl: SlabSlice) !void {
                const bf_buf = try alloc.alloc(u16, sl.elem_count);
                try hal.check(hal.osai_cuda_memcpy_d2h_async(tr.ctx, bf_buf.ptr, tr.ptr(sl), sl.bytes));
                try hal.check(hal.osai_cuda_sync(tr.ctx));
                const f32_buf = try alloc.alloc(u8, sl.elem_count * 4);
                for (0..sl.elem_count) |i| {
                    const f = bf16ToF32(bf_buf[i]);
                    std.mem.writeInt(u32, f32_buf[i * 4 ..][0..4], @bitCast(f), .little);
                }
                try list.append(.{ .name = name, .dtype = .F32, .shape = try alloc.dupe(usize, shape), .bytes = f32_buf });
            }
        };

        // 1. model.safetensors
        var m_specs = std.ArrayList(stw.TensorSpec).init(a);
        try Helper.addRaw(self, a, &m_specs, "model.llm.embed.weight", .BF16, &.{ V_PADDED, D }, self.w_emb);
        try Helper.addRaw(self, a, &m_specs, "model.llm.embed_norm.weight", .BF16, &.{D}, self.w_embed_norm);
        try Helper.addRaw(self, a, &m_specs, "model.llm.norm.weight", .BF16, &.{D}, self.w_final_norm);
        try Helper.addRaw(self, a, &m_specs, "model.llm.unembed.weight", .BF16, &.{ V_PADDED, D }, self.w_unembed);
        for (1..L_PHYS) |li| {
            const nm = try std.fmt.allocPrint(a, "model.llm.attn_res.attn_queries.{d}", .{li - 1});
            if (isFullLayer(li)) {
                try Helper.addRaw(self, a, &m_specs, nm, .F32, &.{ 3, D }, self.w_attn_q[li - 1]);
            } else {
                try Helper.addRaw(self, a, &m_specs, nm, .F32, &.{D}, self.w_attn_q[li - 1]);
            }
        }
        for (0..L_PHYS) |li| {
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.attn_res.mlp_queries.{d}", .{li}), .F32, &.{D}, self.w_mlp_q[li]);
        }
        try Helper.addRaw(self, a, &m_specs, "model.llm.attn_res.output_query", .F32, &.{D}, self.w_out_q);

        // Unpack msg_queries[12] back into middle_cycle_cross_pass_queries & _kv_queries
        const row_f32_b = D * 4;
        const cp_q_out = try a.alloc(u8, 24 * row_f32_b);
        const cp_kv_out = try a.alloc(u8, 24 * row_f32_b);
        const tmp_mq = try a.alloc(u8, 4 * row_f32_b);
        for (0..N_CORE) |j| {
            try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, tmp_mq.ptr, self.ptr(self.w_msg_q[j]), tmp_mq.len));
            try hal.check(hal.osai_cuda_sync(self.ctx));
            @memcpy(cp_q_out[(2 * j) * row_f32_b ..][0..row_f32_b], tmp_mq[0..row_f32_b]);
            @memcpy(cp_kv_out[(2 * j) * row_f32_b ..][0..row_f32_b], tmp_mq[row_f32_b .. 2 * row_f32_b]);
            @memcpy(cp_kv_out[(2 * j + 1) * row_f32_b ..][0..row_f32_b], tmp_mq[2 * row_f32_b .. 3 * row_f32_b]);
            @memcpy(cp_q_out[(2 * j + 1) * row_f32_b ..][0..row_f32_b], tmp_mq[3 * row_f32_b .. 4 * row_f32_b]);
        }
        try m_specs.append(.{ .name = "model.llm.middle_cycle_cross_pass_queries", .dtype = .F32, .shape = try a.dupe(usize, &.{ 24, D }), .bytes = cp_q_out });
        try m_specs.append(.{ .name = "model.llm.middle_cycle_cross_pass_kv_queries", .dtype = .F32, .shape = try a.dupe(usize, &.{ 24, D }), .bytes = cp_kv_out });

        for (0..L_PHYS) |li| {
            const lw = self.w_layers[li];
            const lf = self.w_layers_f32[li];
            if (isFullLayer(li)) {
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.q_input_norm.weight", .{li}), .BF16, &.{D}, lw.q_norm);
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.k_input_norm.weight", .{li}), .BF16, &.{D}, lw.k_norm);
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.v_input_norm.weight", .{li}), .BF16, &.{D}, lw.v_norm);
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.k_sconv.static_w", .{li}), .BF16, &.{ 4, KV_DIM }, lw.k_static_w);
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{li}), .BF16, &.{ HKV * 4, D }, lw.k_weight_proj);
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.v_sconv.static_w", .{li}), .BF16, &.{ 4, KV_DIM }, lw.v_static_w);
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{li}), .BF16, &.{ HKV * 4, D }, lw.v_weight_proj);
            } else {
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn_norm.weight", .{li}), .BF16, &.{D}, lw.attn_norm);
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.k_sconv.weight", .{li}), .F32, &.{ KV_DIM, 1, 4 }, lf.k_sconv_w);
                try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.v_sconv.weight", .{li}), .F32, &.{ KV_DIM, 1, 4 }, lf.v_sconv_w);
            }
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.mlp_norm.weight", .{li}), .BF16, &.{D}, lw.mlp_norm);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn_sconv.weight", .{li}), .F32, &.{ D, 1, 4 }, lf.attn_sconv_w);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.mlp_sconv.weight", .{li}), .F32, &.{ D, 1, 4 }, lf.mlp_sconv_w);
            if (isCoreLayer(li)) {
                for (CTRL_NAMES, 0..) |cn, ci| {
                    const dh_b = try a.alloc(u8, CTRL_RANK * D * 2);
                    const dm_b = try a.alloc(u8, CTRL_RANK * D * 2);
                    const full_dw = try a.alloc(u8, CTRL_RANK * 2 * D * 2);
                    try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, dh_b.ptr, self.ptr(lw.ctrls[ci].down_h), dh_b.len));
                    try hal.check(hal.osai_cuda_memcpy_d2h_async(self.ctx, dm_b.ptr, self.ptr(lw.ctrls[ci].down_m), dm_b.len));
                    try hal.check(hal.osai_cuda_sync(self.ctx));
                    const half_r = D * 2;
                    for (0..CTRL_RANK) |r_i| {
                        @memcpy(full_dw[r_i * (2 * half_r) ..][0..half_r], dh_b[r_i * half_r ..][0..half_r]);
                        @memcpy(full_dw[r_i * (2 * half_r) + half_r ..][0..half_r], dm_b[r_i * half_r ..][0..half_r]);
                    }
                    try m_specs.append(.{ .name = try std.fmt.allocPrint(a, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ li, cn }), .dtype = .BF16, .shape = try a.dupe(usize, &.{ CTRL_RANK, 2 * D }), .bytes = full_dw });
                    try Helper.addBf16AsF32(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ li, cn }), &.{ D, CTRL_RANK }, lw.ctrls[ci].forget_w);
                    try Helper.addBf16AsF32(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ li, cn }), &.{ D, CTRL_RANK }, lw.ctrls[ci].gain_w);
                }
            }
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.wq_du.weight", .{li}), .BF16, &.{ Q_DIM, D }, lw.wq);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.wk_dv.weight", .{li}), .BF16, &.{ KV_DIM, D }, lw.wk);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.wv_dv.weight", .{li}), .BF16, &.{ KV_DIM, D }, lw.wv);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.gate_attn.weight", .{li}), .BF16, &.{ Q_DIM, D }, lw.gate_attn);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.wo_ud.weight", .{li}), .BF16, &.{ D, Q_DIM }, lw.wo);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.wr_du.weight", .{li}), .BF16, &.{ R_DIM, D }, lw.wr);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{li}), .BF16, &.{ H, DH }, lw.q_clip_scale);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{li}), .BF16, &.{ H, D_REL }, lw.rel_clip_scale);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{li}), .BF16, &.{ D_REL, REL_EXTENT }, lw.rel_proj);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{li}), .BF16, &.{ H, D }, lw.sink_proj);
            try Helper.addBf16AsF32(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.mlp.gate.weight", .{li}), &.{ E, D }, lw.gate_w);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.mlp.gate.bias", .{li}), .F32, &.{E}, self.gate_bias_f32[li]);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.mlp.experts.w13_weight", .{li}), .BF16, &.{ E, 2 * FF_EXP, D }, lw.w13);
            try Helper.addRaw(self, a, &m_specs, try std.fmt.allocPrint(a, "model.llm.layers.{d}.mlp.experts.w2_weight", .{li}), .BF16, &.{ E, D, FF_EXP }, lw.w2);
        }
        try hal.check(hal.osai_cuda_sync(self.ctx));
        const m_out_p = try std.fmt.allocPrint(a, "{s}/model.safetensors", .{out_dir});
        const m_meta = [_]stw.MetaEntry{.{ .key = "engine", .value = "zeller_inkling2" }};
        try stw.writeSafetensorsFile(self.allocator, m_out_p, m_specs.items, &m_meta);

        // 2. osai_graft.safetensors (preserving untouched copy_pointer.* & ouro_exit_head.* verbatim!)
        var g_specs = std.ArrayList(stw.TensorSpec).init(a);
        for (0..L_PHYS) |li| {
            const lw = self.w_layers[li];
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "shared_hubs.{d}.gate_up.weight", .{li}), .BF16, &.{ 2 * D_HUB, D }, lw.hub_gu);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "shared_hubs.{d}.down.weight", .{li}), .BF16, &.{ D, D_HUB }, lw.hub_down);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "ples.{d}.emb.weight", .{li}), .BF16, &.{ PLE_BUCKETS, D_PLE }, lw.ple_emb);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "ples.{d}.proj.weight", .{li}), .BF16, &.{ D, D_PLE }, lw.ple_proj);
        }
        for (0..3) |ei| {
            const eg = self.w_engrams[ei];
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "engrams.{d}.tab_bi.weight", .{ei}), .BF16, &.{ ENGRAM_BUCKETS, ENGRAM_DHEAD }, eg.tab_bi);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "engrams.{d}.tab_tri.weight", .{ei}), .BF16, &.{ ENGRAM_BUCKETS, ENGRAM_DHEAD }, eg.tab_tri);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "engrams.{d}.tab_skip.weight", .{ei}), .BF16, &.{ ENGRAM_BUCKETS, ENGRAM_DHEAD }, eg.tab_skip);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "engrams.{d}.proj.weight", .{ei}), .BF16, &.{ D, ENGRAM_3D }, eg.proj);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "engrams.{d}.gate_proj.weight", .{ei}), .BF16, &.{ D, D }, eg.gate_proj_w);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "engrams.{d}.gate_proj.bias", .{ei}), .BF16, &.{D}, eg.gate_proj_b);
            try Helper.addRaw(self, a, &g_specs, try std.fmt.allocPrint(a, "engrams.{d}.res_scale", .{ei}), .F32, &.{D}, self.w_engram_res_scale[ei]);
        }
        try Helper.addRaw(self, a, &g_specs, "loop_router_bias", .F32, &.{ N_PASSES, N_CORE, E }, self.w_loop_router_bias);
        try Helper.addRaw(self, a, &g_specs, "alpha_x0", .F32, &.{L_PHYS}, self.w_alpha_x0);
        try Helper.addRaw(self, a, &g_specs, "alpha_backout", .F32, &.{1}, self.w_alpha_backout);
        try hal.check(hal.osai_cuda_sync(self.ctx));

        // Carry over untouched copy_pointer.* & ouro_exit_head.* verbatim (close src_gv BEFORE renaming g_out_p!)
        const src_g_path = try std.fmt.allocPrint(a, "{s}/osai_graft.safetensors", .{src_dir});
        {
            var src_gv = try st.SafetensorsView.openFile(self.allocator, src_g_path);
            defer src_gv.deinit();
            const passthrough_keys = [_][]const u8{
                "copy_pointer.copy_offset.bias",
                "copy_pointer.copy_offset.weight",
                "copy_pointer.k_proj.weight",
                "copy_pointer.log_slope_raw",
                "copy_pointer.q_proj.weight",
                "copy_pointer.qk_scale",
                "ouro_exit_head.bias",
                "ouro_exit_head.weight",
            };
            for (passthrough_keys) |pk| {
                if (src_gv.tensors.get(pk)) |meta| {
                    const raw = src_gv.getBytes(pk).?;
                    const dt: stw.DType = if (std.mem.eql(u8, meta.dtype, "F32")) .F32 else .BF16;
                    try g_specs.append(.{ .name = pk, .dtype = dt, .shape = try a.dupe(usize, meta.shape), .bytes = try a.dupe(u8, raw) });
                }
            }
        }
        const g_out_p = try std.fmt.allocPrint(a, "{s}/osai_graft.safetensors", .{out_dir});
        try stw.writeSafetensorsFile(self.allocator, g_out_p, g_specs.items, &m_meta);
    }

    /// Remove stale optimizer & resume metadata when doing a weights-only export so generations can never mix.
    fn clearStaleOptimFiles(self: *Inkling2Trainer, out_dir: []const u8) void {
        const opt_p = std.fmt.allocPrint(self.allocator, "{s}/optim.safetensors", .{out_dir}) catch return;
        defer self.allocator.free(opt_p);
        std.fs.cwd().deleteFile(opt_p) catch {};
        const st_p = std.fmt.allocPrint(self.allocator, "{s}/trainer_state.json", .{out_dir}) catch return;
        defer self.allocator.free(st_p);
        std.fs.cwd().deleteFile(st_p) catch {};
    }

    /// Atomically export contiguous optimizer slab + step counter + FP8 delayed scales + trainer_state.json (commit barrier).
    pub fn saveOptimState(self: *Inkling2Trainer, out_dir: []const u8, step_done: usize, seq_cursor: usize, batches_served: u64, use_stream: bool) !void {
        if (self.logp_only) return error.LogpOnlyTrainer;
        try hal.check(hal.osai_cuda_sync(self.ctx));
        try std.fs.cwd().makePath(out_dir);

        var arena_alloc = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_alloc.deinit();
        const a = arena_alloc.allocator();

        var specs = std.ArrayList(stw.TensorSpec).init(a);

        // 1. Single contiguous optimizer slab (NorMuon m + AdamW m/v moments)
        const opt_buf = try self.allocator.alloc(u8, self.opt_region_bytes);
        defer self.allocator.free(opt_buf);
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
        try hal.check(hal.osai_cuda_sync(self.ctx));

        const sc_val = std.mem.readInt(u32, sc_buf[0..4], .little);
        const opt_path = try std.fmt.allocPrint(a, "{s}/optim.safetensors", .{out_dir});
        const meta = [_]stw.MetaEntry{
            .{ .key = "engine", .value = "zeller_inkling2_optim" },
            .{ .key = "optimizer", .value = @tagName(self.opts.optimizer) },
            .{ .key = "precision", .value = @tagName(self.opts.precision) },
        };
        try stw.writeSafetensorsFile(self.allocator, opt_path, specs.items, &meta);

        // 4. Atomic trainer_state.json written LAST as generation commit barrier
        const tmp_state_p = try std.fmt.allocPrint(a, "{s}/trainer_state.json.tmp", .{out_dir});
        const dst_state_p = try std.fmt.allocPrint(a, "{s}/trainer_state.json", .{out_dir});
        {
            var f = try std.fs.cwd().createFile(tmp_state_p, .{ .truncate = true });
            errdefer {
                f.close();
                std.fs.cwd().deleteFile(tmp_state_p) catch {};
            }
            const ws = @max(self.opts.world_size, 1);
            const toks_seen = step_done * self.opts.batch * self.opts.grad_accum * self.opts.seq * ws;
            try f.writer().print(
                "{{\n" ++
                    "  \"engine\": \"zeller_inkling2\",\n" ++
                    "  \"has_optim\": true,\n" ++
                    "  \"step\": {d},\n" ++
                    "  \"step_counter\": {d},\n" ++
                    "  \"seq_cursor\": {d},\n" ++
                    "  \"batches_served\": {d},\n" ++
                    "  \"tokens_seen\": {d},\n" ++
                    "  \"batch\": {d},\n" ++
                    "  \"grad_accum\": {d},\n" ++
                    "  \"seq\": {d},\n" ++
                    "  \"world_size\": {d},\n" ++
                    "  \"use_stream\": {},\n" ++
                    "  \"precision\": \"{s}\",\n" ++
                    "  \"optimizer\": \"{s}\",\n" ++
                    "  \"opt_region_bytes\": {d}\n" ++
                    "}}\n",
                .{
                    step_done,
                    sc_val,
                    seq_cursor,
                    batches_served,
                    toks_seen,
                    self.opts.batch,
                    self.opts.grad_accum,
                    self.opts.seq,
                    ws,
                    use_stream,
                    @tagName(self.opts.precision),
                    @tagName(self.opts.optimizer),
                    self.opt_region_bytes,
                },
            );
            try f.sync();
            f.close();
        }
        try std.fs.cwd().rename(tmp_state_p, dst_state_p);
    }

    /// Restore optimizer slab, step counter, FP8 delayed scales, and cursor state from `resume_dir`
    /// with strict cross-file coherence and config checks.
    pub fn loadResumeState(self: *Inkling2Trainer, resume_dir: []const u8) !ResumedState {
        var arena_alloc = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_alloc.deinit();
        const a = arena_alloc.allocator();

        var out = ResumedState{};

        // 1. Read & validate trainer_state.json FIRST
        const state_path = try std.fmt.allocPrint(a, "{s}/trainer_state.json", .{resume_dir});
        const json_bytes = std.fs.cwd().readFileAlloc(a, state_path, 1024 * 1024) catch |err| switch (err) {
            error.FileNotFound => return error.MissingTrainerState,
            else => return err,
        };
        const JsonState = struct {
            has_optim: bool = true,
            step: usize = 0,
            step_counter: ?usize = null,
            seq_cursor: usize = 0,
            batches_served: u64 = 0,
            batch: ?usize = null,
            grad_accum: ?usize = null,
            seq: ?usize = null,
            world_size: ?usize = null,
            precision: ?[]const u8 = null,
            optimizer: ?[]const u8 = null,
            opt_region_bytes: ?usize = null,
        };
        const parsed = try std.json.parseFromSlice(JsonState, a, json_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const js = parsed.value;
        if (js.precision) |p_s| {
            if (!std.mem.eql(u8, p_s, @tagName(self.opts.precision))) return error.ResumeConfigMismatch;
        }
        if (js.optimizer) |o_s| {
            if (!std.mem.eql(u8, o_s, @tagName(self.opts.optimizer))) return error.ResumeConfigMismatch;
        }
        if (js.batch) |b_v| {
            if (b_v != self.opts.batch) return error.ResumeConfigMismatch;
        }
        if (js.grad_accum) |ga_v| {
            if (ga_v != self.opts.grad_accum) return error.ResumeConfigMismatch;
        }
        if (js.seq) |s_v| {
            if (s_v != self.opts.seq) return error.ResumeConfigMismatch;
        }
        if (js.world_size) |ws_v| {
            if (ws_v != @max(self.opts.world_size, 1)) return error.ResumeConfigMismatch;
        }
        if (js.opt_region_bytes) |ob_v| {
            if (ob_v != self.opt_region_bytes) return error.OptimizerStateMismatch;
        }

        // 2. Strictly load optim.safetensors when has_optim == true and verify step coherence
        const opt_path = try std.fmt.allocPrint(a, "{s}/optim.safetensors", .{resume_dir});
        if (js.has_optim) {
            var view = st.SafetensorsView.openFile(self.allocator, opt_path) catch |err| switch (err) {
                error.FileNotFound => return error.MissingOptimizerState,
                else => return err,
            };
            defer view.deinit();

            const opt_raw = view.getBytes("opt_slab") orelse return error.MissingSafetensorsKey;
            if (opt_raw.len != self.opt_region_bytes) return error.OptimizerStateMismatch;
            try hal.check(hal.osai_cuda_memcpy_h2d_async(
                self.ctx,
                @ptrFromInt(self.slab_base + self.opt_region_offset),
                opt_raw.ptr,
                opt_raw.len,
            ));

            const sc_raw = view.getBytes("step_counter") orelse return error.MissingSafetensorsKey;
            if (sc_raw.len != @sizeOf(u32)) return error.TensorByteLengthMismatch;
            const sc_val = std.mem.readInt(u32, sc_raw[0..4], .little);
            if (js.step_counter) |exp_sc| {
                if (sc_val != exp_sc) return error.ResumeStepMismatch;
            } else if (js.step > 0 and sc_val != js.step) {
                return error.ResumeStepMismatch;
            }
            try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.step_counter_dev), sc_raw.ptr, sc_raw.len));
            self.step_count_host = sc_val;

            if (self.fp8_states.bytes > 0) {
                const fp8_raw = view.getBytes("fp8_states") orelse return error.MissingSafetensorsKey;
                if (fp8_raw.len != self.fp8_states.bytes) return error.OptimizerStateMismatch;
                try hal.check(hal.osai_cuda_memcpy_h2d_async(self.ctx, self.ptr(self.fp8_states), fp8_raw.ptr, fp8_raw.len));
                if (self.step_count_host > 0) hal.osai_fp8_set_skip_bootstrap(1);
            }
            try hal.check(hal.osai_cuda_sync(self.ctx));
        }

        out.step = js.step;
        out.seq_cursor = js.seq_cursor;
        out.batches_served = js.batches_served;
        if (self.step_count_host == 0) self.step_count_host = out.step;
        return out;
    }
};

/// Write a JSON-escaped key with a fixed suffix (e.g. `"_nll"` or `"_bpb"`).
fn writeJsonKeySuffix(w: anytype, key: []const u8, suffix: []const u8) !void {
    try w.writeByte('"');
    for (key) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try w.print("\\u{x:0>4}", .{c});
                } else {
                    try w.writeByte(c);
                }
            },
        }
    }
    try w.writeAll(suffix);
    try w.writeByte('"');
}

/// Inspect `train_dir` to decide whether to use the zero-stall Rust streaming loader.
fn shouldStreamTrainDir(train_dir: []const u8, force_rust: bool) bool {
    if (!build_opts.enable_rust_loader) return false;
    if (force_rust) return true;
    var dir = std.fs.cwd().openDir(train_dir, .{ .iterate = true }) catch return false;
    defer dir.close();
    var bin_count: usize = 0;
    var total_bytes: u64 = 0;
    var it = dir.iterate();
    while (it.next() catch null) |entry| {
        if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".bin")) {
            bin_count += 1;
            if (dir.statFile(entry.name)) |st_info| {
                total_bytes += st_info.size;
            } else |_| {}
        }
    }
    return bin_count > 1 or total_bytes > 256 * 1024 * 1024;
}

/// Top-level CLI runner for `--inkling2-dir <ckpt_dir>` (zero Python!).
pub fn runCli(
    allocator: std.mem.Allocator,
    opts: Inkling2Options,
    data_dir: []const u8,
    steps: usize,
    eval_only: bool,
    eval_every: usize,
    log_every: usize,
    log_jsonl: ?[]const u8,
    save_ckpt_dir: ?[]const u8,
    gpu_name: []const u8,
    peak_bf16_tf: f64,
) !void {
    const stdout = std.io.getStdOut().writer();
    const is_rank0 = (opts.rank == 0);
    const fpt = exactFlopsPerToken(opts.seq);
    const local_toks_per_step = opts.batch * opts.grad_accum * opts.seq;
    const global_toks_per_step = local_toks_per_step * @max(opts.world_size, 1);

    if (is_rank0) {
        try stdout.print(
            "[Zeller Inkling-2-3.76B-Grafted] Zero-Python Native CUDA/Zig Engine | GPU={s} (dev={d}, rank={d}/{d})\n" ++
                "  ckpt={s}{s}{s}\n" ++
                "  data={s} | B={d} x ga={d} x T={d} ({d} tok/step global) | steps={d} ({d:.2}M tok)\n" ++
                "  precision={s} | opt={s} | lr_base={e:.2} lr_graft={e:.2} muon_lr={e:.2} | tok_w={s} (floor={d:.2}, low={d:.2}, high={d:.1})\n" ++
                "  exact_flops_per_tok={d:.2} GFLOPs/tok\n",
            .{
                gpu_name,
                opts.device_id,
                opts.rank,
                @max(opts.world_size, 1),
                opts.ckpt_dir,
                if (opts.resume_dir != null) " | resume=" else "",
                opts.resume_dir orelse "",
                data_dir,
                opts.batch,
                opts.grad_accum,
                opts.seq,
                global_toks_per_step,
                steps,
                @as(f64, @floatFromInt(steps * global_toks_per_step)) / 1e6,
                @tagName(opts.precision),
                @tagName(opts.optimizer),
                opts.lr_base,
                opts.lr_graft,
                opts.muon_lr,
                @tagName(opts.token_weight_mode),
                opts.goldilocks_floor,
                opts.goldilocks_low_tau,
                opts.goldilocks_high_tau,
                fpt / 1e9,
            },
        );
    }

    var trainer = try Inkling2Trainer.init(allocator, opts);
    defer trainer.deinit();

    var resumed = ResumedState{};
    if (opts.resume_dir) |rdir| {
        resumed = try trainer.loadResumeState(rdir);
        if (is_rank0) {
            try stdout.print(
                "  Resumed exact trainer & optimizer state from {s} (step={d}, seq_cursor={d}, batches_served={d})\n",
                .{ rdir, resumed.step, resumed.seq_cursor, resumed.batches_served },
            );
        }
    }

    if (is_rank0) {
        try stdout.print(
            "  Static HBM Slab: {d:.2} GB (weights={d:.2} GB, grads={d:.2} GB, opt={d:.2} GB, acts={d:.2} GB, scratch={d:.2} GB)\n" ++
                "  Engine Tuning: save_acts={s} | fp8_moe={} | fused_rpb={} | cuda_graph={} | nvml={} | cce_v_stride={d}\n",
            .{
                @as(f64, @floatFromInt(trainer.total_slab_bytes)) / 1e9,
                @as(f64, @floatFromInt(trainer.weights_bytes)) / 1e9,
                @as(f64, @floatFromInt(trainer.grads_bytes)) / 1e9,
                @as(f64, @floatFromInt(trainer.opt_bytes)) / 1e9,
                @as(f64, @floatFromInt(trainer.acts_bytes)) / 1e9,
                @as(f64, @floatFromInt(trainer.scratch_bytes)) / 1e9,
                @tagName(trainer.save_acts_resolved),
                trainer.use_fp8_moe,
                trainer.use_fused_rpb,
                opts.use_cuda_graph,
                opts.enable_nvml,
                V_PADDED,
            },
        );
    }

    var log_file: ?std.fs.File = null;
    defer if (log_file) |f| f.close();
    if (is_rank0) {
        if (log_jsonl) |lp| {
            const truncate_log = (opts.resume_dir == null);
            log_file = try std.fs.cwd().createFile(lp, .{ .truncate = truncate_log });
            if (!truncate_log) {
                try log_file.?.seekFromEnd(0);
            }
        }
    }

    // Initial exact multi-domain eval
    var ev_timer = try std.time.Timer.start();
    const ev0 = try trainer.evalWave2(data_dir);
    const ev0_s = @as(f64, @floatFromInt(ev_timer.read())) / 1e9;
    const start_step = resumed.step;
    if (is_rank0) {
        try stdout.print(
            "  [EVAL step={d:3}] mean_nll={d:.4} | mean_bpb={d:.4} (PPL {d:.2}) |",
            .{ start_step, ev0.mean_nll, ev0.mean_bpb, ev0.mean_ppl },
        );
        for (ev0.slice()) |d| {
            try stdout.print(" {s}={d:.4}", .{ d.nameSlice(), d.bpb });
        }
        try stdout.print(" | ({d:.1}s)\n", .{ev0_s});
        if (log_file) |lf| {
            const lw = lf.writer();
            try lw.print(
                "{{\"event\":\"eval\",\"step\":{d},\"tokens\":{d},\"mean_nll\":{d:.6},\"mean_bpb\":{d:.6},\"mean_ppl\":{d:.3}",
                .{ start_step, start_step * global_toks_per_step, ev0.mean_nll, ev0.mean_bpb, ev0.mean_ppl },
            );
            for (ev0.slice()) |d| {
                try lw.writeByte(',');
                try writeJsonKeySuffix(lw, d.nameSlice(), "_nll");
                try lw.print(":{d:.6},", .{d.nll});
                try writeJsonKeySuffix(lw, d.nameSlice(), "_bpb");
                try lw.print(":{d:.6}", .{d.bpb});
            }
            try lw.writeAll("}\n");
        }
    }

    if (eval_only or steps <= start_step) return;

    const train_dir = try std.fmt.allocPrint(allocator, "{s}/train", .{data_dir});
    defer allocator.free(train_dir);
    const use_stream = shouldStreamTrainDir(train_dir, opts.use_rust_loader);

    var rust_loader: ?*loader_hal.ZellerLoader = null;
    defer if (rust_loader) |rl| loader_hal.zeller_loader_destroy(rl);

    var train_raw_opt: ?[]u8 = null;
    defer if (train_raw_opt) |tr_raw| allocator.free(tr_raw);
    var train_toks: []const u32 = &.{};
    var n_train_seqs: usize = 0;

    if (use_stream) {
        const td_z = try allocator.dupeZ(u8, train_dir);
        defer allocator.free(td_z);
        const path_arr = [_][*:0]const u8{td_z.ptr};
        rust_loader = loader_hal.zeller_loader_create_sharded(
            &path_arr,
            1,
            opts.batch,
            opts.seq,
            8,
            opts.seed,
            opts.rank,
            @max(opts.world_size, 1),
            resumed.batches_served,
        ) orelse return error.RustLoaderInitFailed;
        if (is_rank0) {
            try stdout.print(
                "  Streaming multi-shard corpus via Rust ring buffer from {s} (rank={d}/{d}, start_batch={d})\n",
                .{ train_dir, opts.rank, @max(opts.world_size, 1), resumed.batches_served },
            );
        }
    } else {
        const train_path = try std.fmt.allocPrint(allocator, "{s}/train/shard_00000.bin", .{data_dir});
        defer allocator.free(train_path);
        const train_raw = try std.fs.cwd().readFileAlloc(allocator, train_path, 512 * 1024 * 1024);
        train_raw_opt = train_raw;
        const n_train_toks = train_raw.len / @sizeOf(u32);
        train_toks = @as([*]const u32, @ptrCast(@alignCast(train_raw.ptr)))[0..n_train_toks];
        n_train_seqs = n_train_toks / opts.seq;
        if (is_rank0) {
            try stdout.print("  Loaded {d} packed train sequences ({d:.2}M tokens) from {s}\n", .{ n_train_seqs, @as(f64, @floatFromInt(n_train_toks)) / 1e6, train_path });
        }
    }

    const warmup_steps: usize = @max(8, (steps * 8) / 100);
    var seq_cursor: usize = resumed.seq_cursor;
    if (!use_stream and opts.world_size > 1 and n_train_seqs > 0) {
        // Rank 0 persists the canonical rank-0 cursor; every rank applies its deterministic offset cleanly on fresh OR resumed start!
        seq_cursor = (resumed.seq_cursor + opts.rank * opts.batch * @max(opts.grad_accum, 1)) % n_train_seqs;
    }
    var steady_train_ms: f64 = 0.0;
    var steady_steps: usize = 0;
    var run_timer = try std.time.Timer.start();

    for (start_step + 1..steps + 1) |step| {
        const lr_mult: f32 = if (step <= warmup_steps)
            @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(warmup_steps))
        else blk: {
            const prog: f64 = @as(f64, @floatFromInt(step - warmup_steps)) / @as(f64, @floatFromInt(@max(steps - warmup_steps, 1)));
            break :blk @floatCast(0.10 + 0.90 * 0.5 * (1.0 + @cos(std.math.pi * prog)));
        };

        const st_rep = if (rust_loader) |rl|
            try trainer.trainStepStream(rl, lr_mult)
        else
            try trainer.trainStep(train_toks, n_train_seqs, &seq_cursor, lr_mult);
        if (!use_stream and opts.world_size > 1 and n_train_seqs > 0) {
            seq_cursor = (seq_cursor + (opts.world_size - 1) * opts.batch * @max(opts.grad_accum, 1)) % n_train_seqs;
        }
        if (step == 1 and opts.precision == .fp8) {
            hal.osai_fp8_set_skip_bootstrap(1);
        }
        if (step > start_step + 2) {
            steady_train_ms += st_rep.step_ms;
            steady_steps += 1;
        }
        const tok_seen = step * global_toks_per_step;
        const inst_tps = @as(f64, @floatFromInt(local_toks_per_step)) / @max(st_rep.step_ms / 1000.0, 1e-6);
        const avg_step_ms = if (steady_steps > 0) steady_train_ms / @as(f64, @floatFromInt(steady_steps)) else st_rep.step_ms;
        const stdy_tps = @as(f64, @floatFromInt(local_toks_per_step)) / @max(avg_step_ms / 1000.0, 1e-6);
        const mfu_pct = (stdy_tps * fpt) / (peak_bf16_tf * 1e12) * 100.0;
        const wall_m = @as(f64, @floatFromInt(run_timer.read())) / 60e9;

        var nvml: dist_hal.OsaiNvmlSample = .{};
        if (opts.enable_nvml) {
            _ = dist_hal.osai_nvml_sample(opts.device_id, &nvml);
        }

        if (is_rank0) {
            if (log_file) |lf| {
                if (nvml.valid != 0) {
                    try lf.writer().print(
                        "{{\"event\":\"step\",\"step\":{d},\"tokens\":{d},\"nll\":{d:.6},\"grad_norm\":{d:.4},\"lr_base\":{e:.3},\"step_ms\":{d:.1},\"opt_ms\":{d:.1},\"inst_tok_per_s\":{d:.1},\"steady_tok_per_s\":{d:.1},\"mfu_pct\":{d:.2},\"power_watts\":{d:.1},\"temp_c\":{d:.1},\"sm_clock_mhz\":{d},\"gpu_util_pct\":{d},\"mem_used_gb\":{d:.2}}}\n",
                        .{ step, tok_seen, st_rep.loss, st_rep.grad_norm, st_rep.lr_base, st_rep.step_ms, st_rep.opt_ms, inst_tps, stdy_tps, mfu_pct, nvml.power_watts, nvml.temp_c, nvml.sm_clock_mhz, nvml.gpu_util_pct, @as(f64, @floatFromInt(nvml.mem_used_bytes)) / 1e9 },
                    );
                } else {
                    try lf.writer().print(
                        "{{\"event\":\"step\",\"step\":{d},\"tokens\":{d},\"nll\":{d:.6},\"grad_norm\":{d:.4},\"lr_base\":{e:.3},\"step_ms\":{d:.1},\"opt_ms\":{d:.1},\"inst_tok_per_s\":{d:.1},\"steady_tok_per_s\":{d:.1},\"mfu_pct\":{d:.2}}}\n",
                        .{ step, tok_seen, st_rep.loss, st_rep.grad_norm, st_rep.lr_base, st_rep.step_ms, st_rep.opt_ms, inst_tps, stdy_tps, mfu_pct },
                    );
                }
            }

            const interval = @max(log_every, 1);
            if (step <= start_step + 5 or (step % interval == 0) or step == steps) {
                if (nvml.valid != 0) {
                    try stdout.print(
                        "  step={d:3}/{d} | +{d:5.2}M tok | nll={d:.4} | gn={d:.2} | {d:5.2}k ({d:5.2}k stdy) tok/s | MFU={d:4.1}% | step={d:5.0}ms (opt={d:4.0}ms) | {d:.0}W {d:.0}C {d}MHz | {d:.1}m\n",
                        .{ step, steps, @as(f64, @floatFromInt(tok_seen)) / 1e6, st_rep.loss, st_rep.grad_norm, inst_tps / 1e3, stdy_tps / 1e3, mfu_pct, st_rep.step_ms, st_rep.opt_ms, nvml.power_watts, nvml.temp_c, nvml.sm_clock_mhz, wall_m },
                    );
                } else {
                    try stdout.print(
                        "  step={d:3}/{d} | +{d:5.2}M tok | nll={d:.4} | gn={d:.2} | {d:5.2}k ({d:5.2}k stdy) tok/s | MFU={d:4.1}% | step={d:5.0}ms (opt={d:4.0}ms) | {d:.1}m\n",
                        .{ step, steps, @as(f64, @floatFromInt(tok_seen)) / 1e6, st_rep.loss, st_rep.grad_norm, inst_tps / 1e3, stdy_tps / 1e3, mfu_pct, st_rep.step_ms, st_rep.opt_ms, wall_m },
                    );
                }
            }
        }

        const do_eval = (eval_every > 0 and (step % eval_every == 0)) or (step == steps);
        if (do_eval) {
            ev_timer.reset();
            const ev = try trainer.evalWave2(data_dir);
            const ev_s = @as(f64, @floatFromInt(ev_timer.read())) / 1e9;
            if (is_rank0) {
                try stdout.print(
                    "  [EVAL step={d:3}] mean_nll={d:.4} (delta={d:.4}) | mean_bpb={d:.4} (delta={d:.4}, PPL {d:.2}) |",
                    .{ step, ev.mean_nll, ev.mean_nll - ev0.mean_nll, ev.mean_bpb, ev.mean_bpb - ev0.mean_bpb, ev.mean_ppl },
                );
                for (ev.slice()) |d| {
                    try stdout.print(" {s}={d:.4}", .{ d.nameSlice(), d.bpb });
                }
                try stdout.print(" | ({d:.1}s)\n", .{ev_s});
                if (log_file) |lf| {
                    const lw = lf.writer();
                    try lw.print(
                        "{{\"event\":\"eval\",\"step\":{d},\"tokens\":{d},\"mean_nll\":{d:.6},\"mean_bpb\":{d:.6},\"delta_nll\":{d:.6},\"delta_bpb\":{d:.6},\"mean_ppl\":{d:.3}",
                        .{ step, tok_seen, ev.mean_nll, ev.mean_bpb, ev.mean_nll - ev0.mean_nll, ev.mean_bpb - ev0.mean_bpb, ev.mean_ppl },
                    );
                    for (ev.slice()) |d| {
                        try lw.writeByte(',');
                        try writeJsonKeySuffix(lw, d.nameSlice(), "_nll");
                        try lw.print(":{d:.6},", .{d.nll});
                        try writeJsonKeySuffix(lw, d.nameSlice(), "_bpb");
                        try lw.print(":{d:.6}", .{d.bpb});
                    }
                    try lw.writeAll("}\n");
                }
            }
        }

        if (is_rank0 and save_ckpt_dir != null and opts.save_every > 0 and (step % opts.save_every == 0) and step < steps) {
            const sc_dir = save_ckpt_dir.?;
            var sv_timer = try std.time.Timer.start();
            var cur_batches: u64 = resumed.batches_served;
            if (rust_loader) |rl| {
                var bs: u64 = 0;
                loader_hal.zeller_loader_stats(rl, &bs, null, null);
                cur_batches += bs;
            }
            try trainer.saveCheckpoint(sc_dir);
            if (opts.save_optim) {
                try trainer.saveOptimState(sc_dir, step, seq_cursor, cur_batches, use_stream);
            } else {
                trainer.clearStaleOptimFiles(sc_dir);
            }
            const sv_s = @as(f64, @floatFromInt(sv_timer.read())) / 1e9;
            try stdout.print(
                "  [CKPT step={d:4}] Saved atomic checkpoint to {s} (save_optim={}, {d:.1}s)\n",
                .{ step, sc_dir, opts.save_optim, sv_s },
            );
        }
    }

    var total_batches_served: u64 = resumed.batches_served;
    if (rust_loader) |rl| {
        var b_served: u64 = 0;
        var stall_ns: u64 = 0;
        loader_hal.zeller_loader_stats(rl, &b_served, null, &stall_ns);
        total_batches_served += b_served;
        if (is_rank0) {
            try stdout.print(
                "  Rust Loader Stats: batches={d} | total_stall_ms={d:.3}\n",
                .{ b_served, @as(f64, @floatFromInt(stall_ns)) / 1e6 },
            );
        }
    }

    if (is_rank0) {
        if (save_ckpt_dir) |sc_dir| {
            try stdout.print("  Saving updated Inkling-2 checkpoint atomically to {s} (save_optim={}) ...\n", .{ sc_dir, opts.save_optim });
            try trainer.saveCheckpoint(sc_dir);
            if (opts.save_optim) {
                try trainer.saveOptimState(sc_dir, steps, seq_cursor, total_batches_served, use_stream);
            } else {
                trainer.clearStaleOptimFiles(sc_dir);
            }
            try stdout.print("  Saved checkpoint cleanly!\n", .{});
        }
    }
}

/// Forward-only zero-Python RLVR logprob extraction CLI (`--rlvr-logp-in <traj.zrlv> --rlvr-logp-out <logp.f32>`).
/// Allocates weights + minimal forward slab only (skips grads, optimizer states, FP8 states, and NorMuon scratch).
pub fn runRlvrLogpCli(
    allocator: std.mem.Allocator,
    opts: Inkling2Options,
    in_path: []const u8,
    out_path: []const u8,
    gpu_name: []const u8,
) !void {
    const stdout = std.io.getStdOut().writer();
    var ds = try ZrlvDataset.loadFile(allocator, in_path);
    defer ds.deinit();

    var eff_opts = opts;
    eff_opts.seq = ds.seq_len;
    eff_opts.grad_accum = 1;
    eff_opts.precision = .bf16;
    eff_opts.logp_only = true;
    eff_opts.use_cuda_graph = false;
    eff_opts.resume_dir = null;
    eff_opts.save_acts = .minimal;

    var timer = try std.time.Timer.start();
    var trainer = try Inkling2Trainer.init(allocator, eff_opts);
    defer trainer.deinit();

    const b = eff_opts.batch;
    const t = ds.seq_len;
    const bt = b * t;
    const total_elems = ds.n_seqs * t;
    const out_logp = try allocator.alloc(f32, total_elems);
    defer allocator.free(out_logp);
    @memset(out_logp, 0.0);

    var total_valid: u64 = 0;
    var nll_sum: f64 = 0.0;
    var s0: usize = 0;
    while (s0 < ds.n_seqs) : (s0 += b) {
        const valid_seqs = @min(b, ds.n_seqs - s0);
        for (0..b) |bi| {
            const dst_in = trainer.pin_in[bi * t .. (bi + 1) * t];
            const dst_tgt = trainer.pin_tgt[bi * t .. (bi + 1) * t];
            if (bi < valid_seqs) {
                const si = s0 + bi;
                @memcpy(dst_in, ds.input_ids[si * t .. (si + 1) * t]);
                @memcpy(dst_tgt, ds.target_ids[si * t .. (si + 1) * t]);
                for (dst_tgt) |tid| {
                    if (tid < V_UNPADDED) total_valid += 1;
                }
            } else {
                @memset(dst_in, 0);
                @memset(dst_tgt, 0xFFFFFFFF);
            }
        }
        try hal.check(hal.osai_cuda_memcpy_h2d_async(trainer.ctx, trainer.ptr(trainer.input_ids), @ptrCast(trainer.pin_in), bt * @sizeOf(u32)));
        try hal.check(hal.osai_cuda_memcpy_h2d_async(trainer.ctx, trainer.ptr(trainer.target_ids), @ptrCast(trainer.pin_tgt), bt * @sizeOf(u32)));
        try trainer.recordForwardPass();
        try hal.check(hal.osai_inkling_cce_rlvr_fwd_bwd_ex(
            hal.osai_cuda_get_stream(trainer.ctx),
            hal.osai_cuda_get_lt_handle(trainer.ctx),
            hal.osai_cuda_get_lt_workspace(trainer.ctx),
            hal.osai_cuda_get_lt_workspace_bytes(trainer.ctx),
            trainer.ptr(trainer.h_final_norm),
            trainer.ptr(trainer.w_unembed),
            trainer.ptr(trainer.target_ids),
            null,
            null,
            null,
            trainer.ptr(trainer.rlvr_logp_out),
            trainer.ptr(trainer.rlvr_stats_dev),
            null,
            null,
            trainer.ptr(trainer.s_cce_scratch),
            trainer.s_cce_scratch.bytes,
            @intCast(bt),
            D,
            V_UNPADDED,
            V_PADDED,
            LOGIT_SOFTCAP,
            @intCast(eff_opts.cce_chunk_tokens),
            0.20,
            0.28,
            0.0,
        ));
        try hal.check(hal.osai_cuda_memcpy_d2h_async(trainer.ctx, @ptrCast(trainer.pin_rlvr_lp_out), trainer.ptr(trainer.rlvr_logp_out), bt * @sizeOf(f32)));
        try hal.check(hal.osai_cuda_memcpy_d2h_async(trainer.ctx, @ptrCast(trainer.pin_rlvr_stats), trainer.ptr(trainer.rlvr_stats_dev), 4 * @sizeOf(f32)));
        try hal.check(hal.osai_cuda_sync(trainer.ctx));

        const copy_elems = valid_seqs * t;
        @memcpy(out_logp[s0 * t .. s0 * t + copy_elems], trainer.pin_rlvr_lp_out[0..copy_elems]);
        nll_sum += @as(f64, trainer.pin_rlvr_stats[1]);
    }

    // Atomic little-endian f32 write (.tmp + sync + rename)
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{out_path});
    defer allocator.free(tmp_path);
    {
        var f = try std.fs.cwd().createFile(tmp_path, .{ .truncate = true });
        errdefer {
            f.close();
            std.fs.cwd().deleteFile(tmp_path) catch {};
        }
        const raw_bytes = std.mem.sliceAsBytes(out_logp);
        try f.writeAll(raw_bytes);
        try f.sync();
        f.close();
    }
    try std.fs.cwd().rename(tmp_path, out_path);

    const wall_s = @as(f64, @floatFromInt(timer.read())) / 1e9;
    const mean_nll = if (total_valid > 0) nll_sum / @as(f64, @floatFromInt(total_valid)) else 0.0;
    try stdout.print(
        "{{\"event\":\"rlvr_logp\",\"gpu\":\"{s}\",\"n_seqs\":{d},\"seq_len\":{d},\"valid_tokens\":{d},\"mean_nll\":{d:.6},\"slab_gb\":{d:.2},\"wall_s\":{d:.3},\"out_path\":\"{s}\"}}\n",
        .{
            gpu_name,
            ds.n_seqs,
            ds.seq_len,
            total_valid,
            mean_nll,
            @as(f64, @floatFromInt(trainer.total_slab_bytes)) / 1e9,
            wall_s,
            out_path,
        },
    );
}

/// Zero-Python RLVR / GRPO / DAPO + Masked-SFT training CLI (`--rlvr-train <traj.zrlv>`).
pub fn runRlvrTrainCli(
    allocator: std.mem.Allocator,
    opts: Inkling2Options,
    traj_path: []const u8,
    rlvr_opts: RlvrOptions,
    log_jsonl: ?[]const u8,
    save_ckpt_dir: ?[]const u8,
    gpu_name: []const u8,
) !void {
    const stdout = std.io.getStdOut().writer();
    if (rlvr_opts.clip_low < 0.0 or rlvr_opts.clip_low >= 1.0 or rlvr_opts.clip_high < 0.0) {
        return error.InvalidClipEpsilon;
    }

    var ds = try ZrlvDataset.loadFile(allocator, traj_path);
    defer ds.deinit();

    var eff_opts = opts;
    eff_opts.seq = ds.seq_len;
    eff_opts.logp_only = false;
    eff_opts.use_cuda_graph = false;
    eff_opts.router_bias_gamma = 0.0; // keep MoE router bias fixed across short RLVR updates
    const n_mbs_total = (ds.n_seqs + eff_opts.batch - 1) / eff_opts.batch;
    if (eff_opts.grad_accum == 0) eff_opts.grad_accum = @max(n_mbs_total, 1);

    const has_old = ds.hasOldLogp();
    const has_ref = ds.hasRefLogp() and rlvr_opts.kl_beta > 0.0;

    // Count exact active tokens in case header total_active_tokens is 0
    var computed_active: u64 = 0;
    const total_elems = ds.n_seqs * ds.seq_len;
    for (0..total_elems) |i| {
        if (ds.target_ids[i] >= V_UNPADDED) continue;
        const w = ds.token_weights[i];
        const ref_active = if (has_ref) (ds.ref_logp.?[i] < 0.0) else false;
        if (w != 0.0 or ref_active) computed_active += 1;
    }
    const eff_total_active: u64 = if (ds.total_active_tokens > 0) ds.total_active_tokens else computed_active;
    const kl_token_scale: f32 = if (has_ref and eff_total_active > 0)
        rlvr_opts.kl_beta / @as(f32, @floatFromInt(eff_total_active))
    else
        0.0;

    var trainer = try Inkling2Trainer.init(allocator, eff_opts);
    defer trainer.deinit();

    if (eff_opts.resume_dir) |rdir| {
        _ = try trainer.loadResumeState(rdir);
    }

    var log_file: ?std.fs.File = null;
    defer if (log_file) |f| f.close();
    if (log_jsonl) |lp| {
        log_file = try std.fs.cwd().createFile(lp, .{ .truncate = false });
        try log_file.?.seekFromEnd(0);
    }

    const b = eff_opts.batch;
    const t = ds.seq_len;
    const bt = b * t;
    const ga = @max(eff_opts.grad_accum, 1);
    const seqs_per_step = b * ga;
    const epochs = @max(rlvr_opts.epochs, 1);

    try stdout.print(
        "[Zeller RLVR] gpu={s} | traj={s} (n_seqs={d}, seq_len={d}, active={d}, has_old={}, has_ref={}) | B={d} ga={d} epochs={d} | prec={s} opt={s} clip=[{d:.2},{d:.2}] kl_beta={d:.4} kl_tok_scale={e:.3} slab_gb={d:.2}\n",
        .{
            gpu_name,
            traj_path,
            ds.n_seqs,
            ds.seq_len,
            eff_total_active,
            has_old,
            has_ref,
            b,
            ga,
            epochs,
            @tagName(eff_opts.precision),
            @tagName(eff_opts.optimizer),
            rlvr_opts.clip_low,
            rlvr_opts.clip_high,
            rlvr_opts.kl_beta,
            kl_token_scale,
            @as(f64, @floatFromInt(trainer.total_slab_bytes)) / 1e9,
        },
    );

    var local_step: usize = 0;
    for (0..epochs) |epoch| {
        var step_s0: usize = 0;
        while (step_s0 < ds.n_seqs) : (step_s0 += seqs_per_step) {
            const step_s1 = @min(step_s0 + seqs_per_step, ds.n_seqs);
            const step_seqs = step_s1 - step_s0;

            try hal.check(hal.osai_cuda_sync(trainer.ctx));
            var st_timer = try std.time.Timer.start();
            try hal.check(hal.osai_cuda_memset_zero(trainer.ctx, @ptrFromInt(trainer.slab_base + trainer.grads_region_offset), trainer.grads_region_bytes));

            var pg_loss_sum: f64 = 0.0;
            var nll_sum: f64 = 0.0;
            var kl_sum: f64 = 0.0;
            var clip_sum: f64 = 0.0;
            var step_active_toks: u64 = 0;
            var step_pg_toks: u64 = 0;

            var mb_s0: usize = step_s0;
            while (mb_s0 < step_s1) : (mb_s0 += b) {
                const valid_seqs = @min(b, step_s1 - mb_s0);
                var mb_active_toks: u64 = 0;
                var mb_pg_toks: u64 = 0;

                for (0..b) |bi| {
                    const dst_in = trainer.pin_in[bi * t .. (bi + 1) * t];
                    const dst_tgt = trainer.pin_tgt[bi * t .. (bi + 1) * t];
                    const dst_w = trainer.pin_rlvr_w[bi * t .. (bi + 1) * t];
                    const dst_old = trainer.pin_rlvr_old_lp[bi * t .. (bi + 1) * t];
                    const dst_ref = trainer.pin_rlvr_ref_lp[bi * t .. (bi + 1) * t];
                    if (bi < valid_seqs) {
                        const si = mb_s0 + bi;
                        const src_off = si * t;
                        @memcpy(dst_in, ds.input_ids[src_off .. src_off + t]);
                        @memcpy(dst_tgt, ds.target_ids[src_off .. src_off + t]);
                        @memcpy(dst_w, ds.token_weights[src_off .. src_off + t]);
                        if (has_old) @memcpy(dst_old, ds.old_logp.?[src_off .. src_off + t]) else @memset(dst_old, 0.0);
                        if (has_ref) @memcpy(dst_ref, ds.ref_logp.?[src_off .. src_off + t]) else @memset(dst_ref, 0.0);
                        for (0..t) |ti| {
                            if (dst_tgt[ti] >= V_UNPADDED) continue;
                            const has_pg = (dst_w[ti] != 0.0);
                            const has_kl = has_ref and (has_pg or dst_ref[ti] < 0.0);
                            if (has_pg) mb_pg_toks += 1;
                            if (has_pg or has_kl) mb_active_toks += 1;
                        }
                    } else {
                        @memset(dst_in, 0);
                        @memset(dst_tgt, 0xFFFFFFFF);
                        @memset(dst_w, 0.0);
                        @memset(dst_old, 0.0);
                        @memset(dst_ref, 0.0);
                    }
                }

                if (mb_active_toks == 0) continue;

                try hal.check(hal.osai_cuda_memcpy_h2d_async(trainer.ctx, trainer.ptr(trainer.input_ids), @ptrCast(trainer.pin_in), bt * @sizeOf(u32)));
                try hal.check(hal.osai_cuda_memcpy_h2d_async(trainer.ctx, trainer.ptr(trainer.target_ids), @ptrCast(trainer.pin_tgt), bt * @sizeOf(u32)));
                try hal.check(hal.osai_cuda_memcpy_h2d_async(trainer.ctx, trainer.ptr(trainer.rlvr_weights), @ptrCast(trainer.pin_rlvr_w), bt * @sizeOf(f32)));
                if (has_old) {
                    try hal.check(hal.osai_cuda_memcpy_h2d_async(trainer.ctx, trainer.ptr(trainer.rlvr_old_logp), @ptrCast(trainer.pin_rlvr_old_lp), bt * @sizeOf(f32)));
                }
                if (has_ref) {
                    try hal.check(hal.osai_cuda_memcpy_h2d_async(trainer.ctx, trainer.ptr(trainer.rlvr_ref_logp), @ptrCast(trainer.pin_rlvr_ref_lp), bt * @sizeOf(f32)));
                }

                try trainer.recordForwardPass();
                try trainer.recordBackwardMicroBatchRlvr(has_old, has_ref, rlvr_opts.clip_low, rlvr_opts.clip_high, kl_token_scale);
                try hal.check(hal.osai_cuda_memcpy_d2h_async(trainer.ctx, @ptrCast(trainer.pin_rlvr_stats), trainer.ptr(trainer.rlvr_stats_dev), 4 * @sizeOf(f32)));
                try hal.check(hal.osai_cuda_sync(trainer.ctx));

                pg_loss_sum += @as(f64, trainer.pin_rlvr_stats[0]);
                nll_sum += @as(f64, trainer.pin_rlvr_stats[1]);
                kl_sum += @as(f64, trainer.pin_rlvr_stats[2]);
                clip_sum += @as(f64, trainer.pin_rlvr_stats[3]);
                step_active_toks += mb_active_toks;
                step_pg_toks += mb_pg_toks;
            }

            var gn: f32 = 0.0;
            if (step_active_toks > 0) {
                gn = try trainer.applyOptimizerStep(1.0);
                if (trainer.step_count_host == 0 and eff_opts.precision == .fp8) {
                    hal.osai_fp8_set_skip_bootstrap(1);
                }
                trainer.step_count_host += 1;
                trainer.steps_this_process += 1;
            }
            local_step += 1;

            const step_ms = @as(f64, @floatFromInt(st_timer.read())) / 1e6;
            const tok_per_s = @as(f64, @floatFromInt(step_seqs * t)) / @max(step_ms / 1000.0, 1e-6);
            const mean_nll = if (step_active_toks > 0) nll_sum / @as(f64, @floatFromInt(step_active_toks)) else 0.0;
            const mean_kl = if (step_active_toks > 0) kl_sum / @as(f64, @floatFromInt(step_active_toks)) else 0.0;
            const clip_frac = if (step_pg_toks > 0) clip_sum / @as(f64, @floatFromInt(step_pg_toks)) else 0.0;

            const line = try std.fmt.allocPrint(
                allocator,
                "{{\"event\":\"rlvr_step\",\"epoch\":{d},\"step\":{d},\"global_step\":{d},\"pg_loss\":{d:.6},\"mean_active_nll\":{d:.6},\"mean_kl\":{d:.6},\"clip_frac\":{d:.5},\"grad_norm\":{d:.4},\"active_tokens\":{d},\"pg_tokens\":{d},\"step_ms\":{d:.1},\"tok_per_s\":{d:.1}}}\n",
                .{ epoch + 1, local_step, trainer.step_count_host, pg_loss_sum, mean_nll, mean_kl, clip_frac, gn, step_active_toks, step_pg_toks, step_ms, tok_per_s },
            );
            defer allocator.free(line);
            try stdout.writeAll(line);
            if (log_file) |lf| try lf.writeAll(line);
        }
    }

    if (save_ckpt_dir) |sc_dir| {
        try stdout.print("  [RLVR] Saving updated checkpoint atomically to {s} (save_optim={}) ...\n", .{ sc_dir, eff_opts.save_optim });
        try trainer.saveCheckpoint(sc_dir);
        if (eff_opts.save_optim) {
            try trainer.saveOptimState(sc_dir, trainer.step_count_host, 0, 0, false);
        } else {
            trainer.clearStaleOptimFiles(sc_dir);
        }
    }
}

test "Inkling-2-3.76B-Grafted schedule, exact FLOPs, and BF16 roundtrip invariants" {
    const sched = Inkling2Trainer.buildSchedule();
    try std.testing.expectEqual(@as(usize, 48), sched.len);
    var visits = [_]usize{0} ** L_PHYS;
    for (sched, 0..) |se, idx| {
        try std.testing.expectEqual(idx, se.slot_idx);
        visits[se.phys_layer] += 1;
    }
    for (0..L_PHYS) |li| {
        const expected: usize = if (isCoreLayer(li)) N_PASSES else 1;
        try std.testing.expectEqual(expected, visits[li]);
    }
    const fpt = exactFlopsPerToken(1024);
    // Exact verified Inkling-2-3.76B-Grafted FLOPs/tok @ T=1024 is ~18.573 GFLOPs/tok
    try std.testing.expect(fpt > 18.5e9 and fpt < 18.65e9);
    // BF16 lossless roundtrip for exact representable values
    try std.testing.expectEqual(@as(f32, 1.5), bf16ToF32(f32ToBf16Rn(1.5)));
    try std.testing.expectEqual(@as(f32, -3.25), bf16ToF32(f32ToBf16Rn(-3.25)));
    try std.testing.expectEqual(TokenWeightMode.goldilocks, try TokenWeightMode.parse("goldilocks"));
    try std.testing.expectEqual(SaveActsMode.full, try SaveActsMode.parse("full"));
}

test "ZRLV v1 binary trajectory round-trip and validation" {
    const alloc = std.testing.allocator;
    const in_ids = [_]u32{ 10, 20, 30, 40, 5, 6, 7, 8 };
    const tgt_ids = [_]u32{ 0xFFFFFFFF, 30, 40, 0xFFFFFFFF, 6, 7, 0xFFFFFFFF, 0xFFFFFFFF };
    const weights = [_]f32{ 0.0, 0.25, -0.25, 0.0, 0.5, 0.5, 0.0, 0.0 };
    const old_lp = [_]f32{ 0.0, -1.2, -2.5, 0.0, -0.7, -0.9, 0.0, 0.0 };
    const ref_lp = [_]f32{ 0.0, -1.1, -2.4, 0.0, -0.8, -1.0, 0.0, 0.0 };

    const src = ZrlvDataset{
        .allocator = alloc,
        .n_seqs = 2,
        .seq_len = 4,
        .flags = ZRLV_FLAG_OLD_LOGP | ZRLV_FLAG_REF_LOGP,
        .total_active_tokens = 4,
        .input_ids = @constCast(&in_ids),
        .target_ids = @constCast(&tgt_ids),
        .token_weights = @constCast(&weights),
        .old_logp = @constCast(&old_lp),
        .ref_logp = @constCast(&ref_lp),
    };
    const raw = try src.serialize(alloc);
    defer alloc.free(raw);
    try std.testing.expectEqual(@as(usize, 64 + 5 * 8 * 4), raw.len);
    try std.testing.expectEqualStrings("ZRLV", raw[0..4]);

    var parsed = try ZrlvDataset.parse(alloc, raw);
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 2), parsed.n_seqs);
    try std.testing.expectEqual(@as(usize, 4), parsed.seq_len);
    try std.testing.expectEqual(@as(u64, 4), parsed.total_active_tokens);
    try std.testing.expect(parsed.hasOldLogp());
    try std.testing.expect(parsed.hasRefLogp());
    try std.testing.expectEqualSlices(u32, &in_ids, parsed.input_ids);
    try std.testing.expectEqualSlices(u32, &tgt_ids, parsed.target_ids);
    try std.testing.expectEqualSlices(f32, &weights, parsed.token_weights);
    try std.testing.expectEqualSlices(f32, &old_lp, parsed.old_logp.?);
    try std.testing.expectEqualSlices(f32, &ref_lp, parsed.ref_logp.?);

    // Reject truncated / bad magic / invalid flags
    try std.testing.expectError(error.InvalidZrlvLength, ZrlvDataset.parse(alloc, raw[0 .. raw.len - 4]));
    var bad = try alloc.dupe(u8, raw);
    defer alloc.free(bad);
    bad[0] = 'X';
    try std.testing.expectError(error.InvalidZrlvMagic, ZrlvDataset.parse(alloc, bad));
}

