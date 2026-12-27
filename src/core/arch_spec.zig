//! Declarative Frontier Architecture Spec & Static Roofline / HBM Dry-Run Planner.
//!
//! Pure Zig 0.14.1, zero GPU/framework dependencies (imports only `std`, `config.zig`,
//! and `arena.zig`). Parses declarative JSON architecture specifications, validates them,
//! converts cleanly to `config.ModelConfig`, and computes an exact TMA-256B-aligned static
//! memory plan (`SlabPlanner` + liveness-aliased `ScratchPlanner`) plus Roofline physics
//! before a single CUDA kernel runs.

const std = @import("std");
const config = @import("config.zig");
const arena = @import("arena.zig");

pub const Precision = config.Precision;
pub const ModelConfig = config.ModelConfig;
pub const SlabPlanner = arena.SlabPlanner;
pub const ScratchPlanner = arena.ScratchPlanner;

pub const ENGRAM_BUCKETS: usize = 65536;
pub const ENGRAM_PROJ_DIM: usize = 96; // 3 heads * 32 dim (matches inkling2.zig)
pub const PLE_BUCKETS: usize = 16384;
pub const DEFAULT_CCE_CHUNK_TOKENS: usize = 1024;
pub const CUBLAS_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

pub const AttnKind = enum {
    gqa_rope,
    rpb_sink_hybrid,

    pub fn parse(s: []const u8) !AttnKind {
        if (std.mem.eql(u8, s, "gqa_rope")) return .gqa_rope;
        if (std.mem.eql(u8, s, "rpb_sink_hybrid")) return .rpb_sink_hybrid;
        return error.UnknownAttnKind;
    }

    pub fn asStr(self: AttnKind) []const u8 {
        return switch (self) {
            .gqa_rope => "gqa_rope",
            .rpb_sink_hybrid => "rpb_sink_hybrid",
        };
    }
};

pub const OptimizerKind = enum {
    adamw,
    normuon,

    pub fn parse(s: []const u8) !OptimizerKind {
        if (std.mem.eql(u8, s, "adamw")) return .adamw;
        if (std.mem.eql(u8, s, "normuon")) return .normuon;
        return error.UnknownOptimizer;
    }

    pub fn asStr(self: OptimizerKind) []const u8 {
        return switch (self) {
            .adamw => "adamw",
            .normuon => "normuon",
        };
    }
};

pub const GpuSkuSpecs = struct {
    name: []const u8,
    vram_bytes: u64,
    hbm_bytes_per_sec: f64,
    bf16_tflops: f64,
    fp8_tflops: f64,
    fp4_tflops: f64,
    /// Practical steady-state Tensor Core MFU fraction used for predicted step time.
    compute_util: f64,
    /// Practical steady-state HBM bandwidth efficiency fraction.
    hbm_util: f64,
};

pub const GpuSku = enum {
    rtx_5070,
    rtx_pro_6000_blackwell,
    h100_sxm,
    h200_sxm,
    b200_sxm,

    pub fn parse(s: []const u8) !GpuSku {
        if (std.mem.eql(u8, s, "rtx_5070")) return .rtx_5070;
        if (std.mem.eql(u8, s, "rtx_pro_6000_blackwell")) return .rtx_pro_6000_blackwell;
        if (std.mem.eql(u8, s, "h100_sxm")) return .h100_sxm;
        if (std.mem.eql(u8, s, "h200_sxm")) return .h200_sxm;
        if (std.mem.eql(u8, s, "b200_sxm")) return .b200_sxm;
        return error.UnknownGpuSku;
    }

    pub fn specs(self: GpuSku) GpuSkuSpecs {
        return switch (self) {
            .rtx_5070 => .{
                .name = "rtx_5070",
                .vram_bytes = 12 * 1024 * 1024 * 1024,
                .hbm_bytes_per_sec = 672.0e9,
                .bf16_tflops = 123.4,
                .fp8_tflops = 246.7,
                .fp4_tflops = 493.5,
                .compute_util = 0.50,
                .hbm_util = 0.72,
            },
            .rtx_pro_6000_blackwell => .{
                .name = "rtx_pro_6000_blackwell",
                .vram_bytes = 96 * 1024 * 1024 * 1024,
                .hbm_bytes_per_sec = 1792.0e9,
                .bf16_tflops = 503.0,
                .fp8_tflops = 1006.0,
                .fp4_tflops = 2012.0,
                .compute_util = 0.55,
                .hbm_util = 0.75,
            },
            .h100_sxm => .{
                .name = "h100_sxm",
                .vram_bytes = 80 * 1024 * 1024 * 1024,
                .hbm_bytes_per_sec = 3350.0e9,
                .bf16_tflops = 989.0,
                .fp8_tflops = 1979.0,
                .fp4_tflops = 0.0, // Emulated via BF16/FP8 on Hopper
                .compute_util = 0.55,
                .hbm_util = 0.75,
            },
            .h200_sxm => .{
                .name = "h200_sxm",
                .vram_bytes = 141 * 1024 * 1024 * 1024,
                .hbm_bytes_per_sec = 4800.0e9,
                .bf16_tflops = 989.0,
                .fp8_tflops = 1979.0,
                .fp4_tflops = 0.0, // Emulated via BF16/FP8 on Hopper
                .compute_util = 0.55,
                .hbm_util = 0.78,
            },
            .b200_sxm => .{
                .name = "b200_sxm",
                .vram_bytes = 180 * 1024 * 1024 * 1024,
                .hbm_bytes_per_sec = 8000.0e9,
                .bf16_tflops = 2250.0,
                .fp8_tflops = 4500.0,
                .fp4_tflops = 9000.0,
                .compute_util = 0.55,
                .hbm_util = 0.78,
            },
        };
    }

    pub fn peakFlopsPerSec(self: GpuSku, precision: Precision) f64 {
        const s = self.specs();
        return switch (precision) {
            .bf16 => s.bf16_tflops * 1.0e12,
            .fp8 => s.fp8_tflops * 1.0e12,
            .blockfp4 => s.bf16_tflops * 1.0e12, // Reference BF16 emulation
            .mxfp4, .nvfp4 => if (s.fp4_tflops > 0.0) s.fp4_tflops * 1.0e12 else s.bf16_tflops * 1.0e12,
        };
    }
};

pub const ArchSpec = struct {
    // Core dimensions
    name: []const u8,
    d_model: usize,
    n_layers: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    ff_dim: usize,
    vocab_size: usize,
    max_seq: usize,

    // Looped trunk
    loop_start: usize = 0,
    loop_end: usize = 0,
    loop_passes: usize = 1,

    // Sparse MoE
    n_experts: usize = 0,
    moe_top_k: usize = 0,
    moe_ff_dim: usize = 0,
    shared_hub_dim: usize = 0,
    aux_free_router_bias: bool = false,
    route_scale: f32 = 1.0,
    moe_use_sigmoid: bool = true,

    // Attention & activations
    attn_kind: []const u8 = "gqa_rope",
    swa_window: usize = 0,
    d_rel: usize = 0,
    use_soft_swiglu: bool = true,
    logit_softcap: f32 = 30.0,
    rope_theta: f32 = 10000.0,

    // Frontier grafts
    block_attn_res: bool = false,
    shortconv4: bool = false,
    engram_sites: []const usize = &.{},
    ple_dim: usize = 0,
    x0_anchor: bool = false,
    backout: bool = false,

    // Training policy
    precision: []const u8 = "bf16",
    fp4_rht: bool = false,
    fp4_sr: bool = false,
    fp4_2d_weights: bool = false,
    fp4_cooldown_frac: f32 = 0.0,
    optimizer: []const u8 = "adamw",

    pub fn parseJson(allocator: std.mem.Allocator, json_bytes: []const u8) !std.json.Parsed(ArchSpec) {
        return std.json.parseFromSlice(ArchSpec, allocator, json_bytes, .{
            .ignore_unknown_fields = true,
            .allocate = .alloc_always,
        });
    }

    pub fn loadFile(allocator: std.mem.Allocator, path: []const u8) !std.json.Parsed(ArchSpec) {
        const max_bytes: usize = 4 * 1024 * 1024;
        const json_bytes = try std.fs.cwd().readFileAlloc(allocator, path, max_bytes);
        defer allocator.free(json_bytes);
        return parseJson(allocator, json_bytes);
    }

    pub fn validate(self: ArchSpec) !void {
        if (self.name.len == 0) return error.EmptyName;
        if (self.d_model == 0) return error.InvalidDModel;
        if (self.n_layers == 0) return error.InvalidNLayers;
        if (self.n_heads == 0) return error.InvalidNHeads;
        if (self.n_kv_heads == 0) return error.InvalidNKvHeads;
        if (self.n_heads % self.n_kv_heads != 0) return error.InvalidGqaHeadRatio;
        if (self.head_dim == 0) return error.InvalidHeadDim;
        if (self.vocab_size == 0) return error.InvalidVocabSize;
        if (self.max_seq == 0) return error.InvalidMaxSeq;

        if (self.loop_passes == 0) return error.InvalidLoopPasses;
        if (self.loop_start > self.loop_end) return error.InvalidLoopRange;
        if (self.loop_end > self.n_layers) return error.LoopEndExceedsLayers;
        if (self.loop_passes > 1 and self.loop_end == self.loop_start) {
            return error.EmptyLoopRange;
        }

        if (self.n_experts == 0) {
            if (self.moe_top_k != 0) return error.MoeTopKWithoutExperts;
            if (self.moe_ff_dim != 0) return error.MoeFfDimWithoutExperts;
            if (self.ff_dim == 0) return error.InvalidFfDim;
        } else {
            if (self.moe_top_k == 0) return error.InvalidMoeTopK;
            if (self.moe_top_k > self.n_experts) return error.MoeTopKExceedsExperts;
            if (self.moe_ff_dim == 0) return error.InvalidMoeFfDim;
        }

        if (!std.math.isFinite(self.route_scale) or self.route_scale <= 0.0) {
            return error.InvalidRouteScale;
        }

        const ak = try AttnKind.parse(self.attn_kind);
        if (ak == .rpb_sink_hybrid and self.d_rel == 0) {
            return error.InvalidDRel;
        }
        if (self.swa_window > self.max_seq) return error.SwaWindowExceedsMaxSeq;
        if (!std.math.isFinite(self.logit_softcap) or self.logit_softcap < 0.0) {
            return error.InvalidLogitSoftcap;
        }
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) {
            return error.InvalidRopeTheta;
        }

        for (self.engram_sites) |site| {
            if (site >= self.n_layers) return error.EngramSiteOutOfBounds;
        }

        _ = try Precision.parse(self.precision);
        _ = try OptimizerKind.parse(self.optimizer);

        if (!std.math.isFinite(self.fp4_cooldown_frac) or
            self.fp4_cooldown_frac < 0.0 or self.fp4_cooldown_frac > 1.0)
        {
            return error.InvalidFp4CooldownFrac;
        }
    }

    pub fn isMoe(self: ArchSpec) bool {
        return self.n_experts > 0 and self.moe_top_k > 0 and self.moe_ff_dim > 0;
    }
};

/// Return the first ArchSpec feature unsupported by generic `ZellerTrainer`, or `null`.
pub fn firstUnsupportedFeature(spec: ArchSpec) ?[]const u8 {
    const ak = AttnKind.parse(spec.attn_kind) catch return "attn_kind";
    if (ak != .gqa_rope) return "attn_kind != gqa_rope";
    if (spec.swa_window > 0) return "swa_window > 0";
    if (spec.d_rel > 0) return "d_rel > 0";
    if (spec.shared_hub_dim > 0) return "shared_hub_dim > 0";
    if (spec.block_attn_res) return "block_attn_res";
    if (spec.shortconv4) return "shortconv4";
    if (spec.engram_sites.len > 0) return "engram_sites";
    if (spec.ple_dim > 0) return "ple_dim > 0";
    if (spec.x0_anchor) return "x0_anchor";
    if (spec.backout) return "backout";
    if (spec.head_dim == 0 or spec.head_dim > 256 or (spec.head_dim % 2) != 0) return "head_dim (must be even and <= 256 for RoPE)";
    return null;
}

/// Validate that `spec` can be executed faithfully by generic `ZellerTrainer` without silently
/// dropping any requested architecture feature. Planning-only `--dry-run-plan` uses `validate()`.
pub fn validateExecutable(spec: ArchSpec) !void {
    try spec.validate();
    const ak = try AttnKind.parse(spec.attn_kind);
    if (ak != .gqa_rope) return error.UnsupportedAttnKind;
    if (spec.swa_window > 0) return error.UnsupportedSwaWindow;
    if (spec.d_rel > 0) return error.UnsupportedRelativePositionBias;
    if (spec.shared_hub_dim > 0) return error.UnsupportedSharedHub;
    if (spec.block_attn_res) return error.UnsupportedBlockAttnRes;
    if (spec.shortconv4) return error.UnsupportedShortConv4;
    if (spec.engram_sites.len > 0) return error.UnsupportedEngramSites;
    if (spec.ple_dim > 0) return error.UnsupportedPleDim;
    if (spec.x0_anchor) return error.UnsupportedX0Anchor;
    if (spec.backout) return error.UnsupportedBackout;
    if (spec.head_dim > 256 or (spec.head_dim % 2) != 0) return error.UnsupportedHeadDim;
}

/// Convert a declarative `ArchSpec` into Zeller's validated `config.ModelConfig`.
pub fn toModelConfig(spec: ArchSpec) !ModelConfig {
    try spec.validate();
    return .{
        .name = spec.name,
        .vocab_size = spec.vocab_size,
        .d_model = spec.d_model,
        .n_layers = spec.n_layers,
        .n_passes = spec.loop_passes,
        .core_start = spec.loop_start,
        .core_end = spec.loop_end,
        .n_heads = spec.n_heads,
        .n_kv_heads = spec.n_kv_heads,
        .head_dim = spec.head_dim,
        .d_ff = spec.ff_dim,
        .n_experts = spec.n_experts,
        .top_k = spec.moe_top_k,
        .d_ff_exp = spec.moe_ff_dim,
        .route_scale = spec.route_scale,
        .moe_use_sigmoid = spec.moe_use_sigmoid,
        .rope_theta = spec.rope_theta,
        .logit_softcap = spec.logit_softcap,
        .use_soft_swiglu = spec.use_soft_swiglu,
    };
}

pub const RooflineReport = struct {
    name: []const u8,
    gpu_sku: []const u8,
    precision: []const u8,
    optimizer: []const u8,
    batch: usize,
    seq: usize,
    tokens_per_step: usize,

    total_params: u64,
    active_non_embed_params: u64,
    effective_layers: usize,

    matmul_flops_per_tok: f64,
    attn_flops_per_tok: f64,
    total_flops_per_tok: f64,
    total_step_flops: f64,

    weights_bytes: usize,
    grads_bytes: usize,
    opt_bytes: usize,
    acts_bytes: usize,
    workspace_bytes: usize,
    scratch_bytes: usize,
    scratch_savings_pct: f64,
    total_slab_bytes: usize,
    vram_bytes: u64,
    fits_vram: bool,

    est_step_hbm_bytes: f64,
    arithmetic_intensity_flops_per_byte: f64,
    theoretical_compute_floor_ms: f64,
    theoretical_hbm_floor_ms: f64,
    roofline_bound: []const u8,
    predicted_steady_step_ms: f64,
    predicted_tok_per_s: f64,

    pub fn formatJson(self: RooflineReport, writer: anytype) !void {
        try writer.print(
            \\{{
            \\  "name": "{s}",
            \\  "gpu_sku": "{s}",
            \\  "precision": "{s}",
            \\  "optimizer": "{s}",
            \\  "batch": {d},
            \\  "seq": {d},
            \\  "tokens_per_step": {d},
            \\  "total_params": {d},
            \\  "active_non_embed_params": {d},
            \\  "effective_layers": {d},
            \\  "matmul_flops_per_tok": {d:.2},
            \\  "attn_flops_per_tok": {d:.2},
            \\  "total_flops_per_tok": {d:.2},
            \\  "weights_bytes": {d},
            \\  "grads_bytes": {d},
            \\  "opt_bytes": {d},
            \\  "acts_bytes": {d},
            \\  "cublas_workspace_bytes": {d},
            \\  "scratch_bytes": {d},
            \\  "scratch_savings_pct": {d:.2},
            \\  "total_slab_bytes": {d},
            \\  "vram_bytes": {d},
            \\  "fits_vram": {},
            \\  "arithmetic_intensity_flops_per_byte": {d:.2},
            \\  "theoretical_compute_floor_ms": {d:.4},
            \\  "theoretical_hbm_floor_ms": {d:.4},
            \\  "roofline_bound": "{s}",
            \\  "predicted_steady_step_ms": {d:.4},
            \\  "predicted_tok_per_s": {d:.1}
            \\}}
            \\
        , .{
            self.name,
            self.gpu_sku,
            self.precision,
            self.optimizer,
            self.batch,
            self.seq,
            self.tokens_per_step,
            self.total_params,
            self.active_non_embed_params,
            self.effective_layers,
            self.matmul_flops_per_tok,
            self.attn_flops_per_tok,
            self.total_flops_per_tok,
            self.weights_bytes,
            self.grads_bytes,
            self.opt_bytes,
            self.acts_bytes,
            self.workspace_bytes,
            self.scratch_bytes,
            self.scratch_savings_pct,
            self.total_slab_bytes,
            self.vram_bytes,
            self.fits_vram,
            self.arithmetic_intensity_flops_per_byte,
            self.theoretical_compute_floor_ms,
            self.theoretical_hbm_floor_ms,
            self.roofline_bound,
            self.predicted_steady_step_ms,
            self.predicted_tok_per_s,
        });
    }

    pub fn formatSummary(self: RooflineReport, writer: anytype) !void {
        const mib: f64 = 1024.0 * 1024.0;
        const gib: f64 = 1024.0 * mib;
        try writer.print(
            \\=== Zeller ArchSpec Roofline & HBM Dry-Run: {s} ===
            \\Target SKU      : {s} ({d:.1} GiB VRAM) | precision={s} | opt={s}
            \\Shape           : batch={d} seq={d} (BT={d} tok/step) | L_eff={d}
            \\Parameters      : total={d:.2}M ({d}) | active_non_embed={d:.2}M ({d})
            \\FLOPs / token   : matmul={d:.2}M | attn={d:.2}M | total={d:.2}M ({d:.3} TFLOP/step)
            \\
        , .{
            self.name,
            self.gpu_sku,
            @as(f64, @floatFromInt(self.vram_bytes)) / gib,
            self.precision,
            self.optimizer,
            self.batch,
            self.seq,
            self.tokens_per_step,
            self.effective_layers,
            @as(f64, @floatFromInt(self.total_params)) / 1.0e6,
            self.total_params,
            @as(f64, @floatFromInt(self.active_non_embed_params)) / 1.0e6,
            self.active_non_embed_params,
            self.matmul_flops_per_tok / 1.0e6,
            self.attn_flops_per_tok / 1.0e6,
            self.total_flops_per_tok / 1.0e6,
            self.total_step_flops / 1.0e12,
        });
        try writer.print(
            \\Static Slab     :
            \\  weights       : {d:8.2} MiB ({d} B)
            \\  grads         : {d:8.2} MiB ({d} B)
            \\  optimizer     : {d:8.2} MiB ({d} B)
            \\  activations   : {d:8.2} MiB ({d} B)
            \\  cuBLASLt ws   : {d:8.2} MiB ({d} B)
            \\  scratch (HW)  : {d:8.2} MiB ({d} B, aliasing saved {d:.1}%)
            \\  TOTAL SLAB    : {d:8.2} MiB ({d:.3} GiB) | fits_vram={}
            \\Roofline        :
            \\  arith intens  : {d:.2} FLOP/byte
            \\  compute floor : {d:.3} ms
            \\  HBM floor     : {d:.3} ms
            \\  bound         : {s}
            \\  pred step     : {d:.3} ms ({d:.0} tok/s)
            \\--- JSON ---
            \\
        , .{
            @as(f64, @floatFromInt(self.weights_bytes)) / mib,
            self.weights_bytes,
            @as(f64, @floatFromInt(self.grads_bytes)) / mib,
            self.grads_bytes,
            @as(f64, @floatFromInt(self.opt_bytes)) / mib,
            self.opt_bytes,
            @as(f64, @floatFromInt(self.acts_bytes)) / mib,
            self.acts_bytes,
            @as(f64, @floatFromInt(self.workspace_bytes)) / mib,
            self.workspace_bytes,
            @as(f64, @floatFromInt(self.scratch_bytes)) / mib,
            self.scratch_bytes,
            self.scratch_savings_pct,
            @as(f64, @floatFromInt(self.total_slab_bytes)) / mib,
            @as(f64, @floatFromInt(self.total_slab_bytes)) / gib,
            self.fits_vram,
            self.arithmetic_intensity_flops_per_byte,
            self.theoretical_compute_floor_ms,
            self.theoretical_hbm_floor_ms,
            self.roofline_bound,
            self.predicted_steady_step_ms,
            self.predicted_tok_per_s,
        });
        try self.formatJson(writer);
    }
};

fn checkedMul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b);
}

fn checkedMulU64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b);
}

fn checkedAddU64(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b);
}

/// Zero-GPU static Roofline & TMA-256B Slab/Scratch memory analyzer.
pub fn analyzeRoofline(spec: ArchSpec, batch: usize, seq: usize, gpu_sku: GpuSku) !RooflineReport {
    if (batch == 0) return error.InvalidBatch;
    if (seq == 0) return error.InvalidSeq;
    const mc = try toModelConfig(spec);
    if (seq > spec.max_seq) return error.SeqExceedsMaxSeq;

    const precision = try Precision.parse(spec.precision);
    const opt_kind = try OptimizerKind.parse(spec.optimizer);
    const attn_kind = try AttnKind.parse(spec.attn_kind);
    const sku = gpu_sku.specs();

    const bt = try checkedMul(batch, seq);
    const d_u64: u64 = @intCast(spec.d_model);
    const l_u64: u64 = @intCast(spec.n_layers);
    const l_eff: usize = mc.effectiveLayers();
    const l_eff_u64: u64 = @intCast(l_eff);
    const n_heads_u64: u64 = @intCast(spec.n_heads);

    // 1. Parameters (exact match with ModelConfig when frontier grafts are off).
    var extra_total: u64 = 0;
    var extra_active_per_layer: u64 = 0;
    var extra_active_global: u64 = 0;
    var adamw_only_params: u64 = 0; // Embed + head + norms + router + tables + scalars

    // Base ModelConfig AdamW-only parameters (embed, lm_head, norms, routers).
    const v_u64: u64 = @intCast(spec.vocab_size);
    adamw_only_params = try checkedAddU64(adamw_only_params, try checkedMulU64(2 * v_u64, d_u64));
    adamw_only_params = try checkedAddU64(adamw_only_params, try checkedMulU64(l_u64, 2 * d_u64));
    adamw_only_params = try checkedAddU64(adamw_only_params, d_u64);
    if (spec.isMoe()) {
        adamw_only_params = try checkedAddU64(
            adamw_only_params,
            try checkedMulU64(l_u64, try checkedMulU64(@intCast(spec.n_experts), d_u64)),
        );
    }

    if (spec.shared_hub_dim > 0) {
        const hub_p = try checkedMulU64(3 * d_u64, @intCast(spec.shared_hub_dim));
        extra_total = try checkedAddU64(extra_total, try checkedMulU64(l_u64, hub_p));
        extra_active_per_layer = try checkedAddU64(extra_active_per_layer, hub_p);
    }
    if (spec.block_attn_res) {
        const bar_p = 2 * d_u64; // w_q + w_norm per depth block
        const tot = try checkedMulU64(l_u64, bar_p);
        extra_total = try checkedAddU64(extra_total, tot);
        extra_active_per_layer = try checkedAddU64(extra_active_per_layer, bar_p);
        adamw_only_params = try checkedAddU64(adamw_only_params, tot);
    }
    if (spec.shortconv4) {
        const sc_p = 5 * d_u64; // 4 taps + bias
        const tot = try checkedMulU64(l_u64, sc_p);
        extra_total = try checkedAddU64(extra_total, tot);
        extra_active_per_layer = try checkedAddU64(extra_active_per_layer, sc_p);
        adamw_only_params = try checkedAddU64(adamw_only_params, tot);
    }
    if (spec.engram_sites.len > 0) {
        const tbl_p = @as(u64, ENGRAM_BUCKETS) * @as(u64, ENGRAM_PROJ_DIM);
        const proj_p = @as(u64, ENGRAM_PROJ_DIM) * d_u64;
        const n_sites: u64 = @intCast(spec.engram_sites.len);
        extra_total = try checkedAddU64(extra_total, try checkedMulU64(n_sites, tbl_p + proj_p));
        // Lookup tables are sparse embeddings; projection is dense active matmul.
        extra_active_global = try checkedAddU64(extra_active_global, try checkedMulU64(n_sites, proj_p));
        adamw_only_params = try checkedAddU64(adamw_only_params, try checkedMulU64(n_sites, tbl_p));
    }
    if (spec.ple_dim > 0) {
        const ple_d: u64 = @intCast(spec.ple_dim);
        const tbl_p = @as(u64, PLE_BUCKETS) * ple_d;
        const proj_p = ple_d * d_u64;
        extra_total = try checkedAddU64(extra_total, try checkedMulU64(l_u64, tbl_p + proj_p));
        extra_active_per_layer = try checkedAddU64(extra_active_per_layer, proj_p);
        adamw_only_params = try checkedAddU64(adamw_only_params, try checkedMulU64(l_u64, tbl_p));
    }
    if (spec.d_rel > 0) {
        const r_dim = try checkedMulU64(n_heads_u64, @intCast(spec.d_rel));
        const r_proj = try checkedMulU64(d_u64, r_dim);
        extra_total = try checkedAddU64(extra_total, try checkedMulU64(l_u64, r_proj));
        extra_active_per_layer = try checkedAddU64(extra_active_per_layer, r_proj);
    }
    if (spec.x0_anchor) {
        extra_total = try checkedAddU64(extra_total, l_u64);
        adamw_only_params = try checkedAddU64(adamw_only_params, l_u64);
    }
    if (spec.backout) {
        extra_total = try checkedAddU64(extra_total, 1);
        adamw_only_params = try checkedAddU64(adamw_only_params, 1);
    }
    if (spec.aux_free_router_bias and spec.isMoe()) {
        const bias_p = try checkedMulU64(l_u64, @intCast(spec.n_experts));
        extra_total = try checkedAddU64(extra_total, bias_p);
        adamw_only_params = try checkedAddU64(adamw_only_params, bias_p);
    }

    const total_params = try checkedAddU64(mc.totalParams(), extra_total);
    const active_non_embed_params = try checkedAddU64(
        mc.activeNonEmbedParams(),
        try checkedAddU64(try checkedMulU64(l_eff_u64, extra_active_per_layer), extra_active_global),
    );
    const trunk_2d_params = if (total_params > adamw_only_params) total_params - adamw_only_params else 0;

    // 2. FLOPs per token (6N + 12 * L_eff * H * d_h * S_eff).
    const matmul_flops_per_tok = 6.0 * @as(f64, @floatFromInt(active_non_embed_params));
    const seq_f: f64 = @floatFromInt(seq);
    const eff_seq: f64 = if (attn_kind == .rpb_sink_hybrid and spec.swa_window > 0 and spec.swa_window < seq)
        // Standard 3:1 hybrid SWA:Full layer cadence (matches Inkling-2).
        0.75 * @as(f64, @floatFromInt(spec.swa_window)) + 0.25 * seq_f
    else
        seq_f;
    const attn_flops_per_tok = 12.0 * @as(f64, @floatFromInt(l_eff)) * @as(f64, @floatFromInt(mc.qDim())) * eff_seq;
    const total_flops_per_tok = matmul_flops_per_tok + attn_flops_per_tok;
    const total_step_flops = total_flops_per_tok * @as(f64, @floatFromInt(bt));

    // 3. Exact TMA-256B static memory layout via SlabPlanner & ScratchPlanner.
    var persistent = SlabPlanner{};

    const total_params_sz = std.math.cast(usize, total_params) orelse return error.Overflow;
    const trunk_2d_params_sz = std.math.cast(usize, trunk_2d_params) orelse return error.Overflow;
    const adamw_only_params_sz = std.math.cast(usize, adamw_only_params) orelse return error.Overflow;

    const w_start = persistent.totalBytes();
    _ = try persistent.reserveElemsChecked(u16, total_params_sz); // BF16 weights
    const weights_bytes = persistent.totalBytes() - w_start;

    const g_start = persistent.totalBytes();
    _ = try persistent.reserveElemsChecked(u16, total_params_sz); // BF16 grads
    const grads_bytes = persistent.totalBytes() - g_start;

    const o_start = persistent.totalBytes();
    switch (opt_kind) {
        .adamw => {
            // Zeller generic trainer stores BF16 m + BF16 v moments = 4 B/param (zero FP32 master).
            _ = try persistent.reserveElemsChecked(u16, total_params_sz);
            _ = try persistent.reserveElemsChecked(u16, total_params_sz);
        },
        .normuon => {
            // Zeller generic trainer: 2D trunk uses BF16 momentum only (2 B/param);
            // remaining AdamW-only params use BF16 m + BF16 v (4 B/param).
            _ = try persistent.reserveElemsChecked(u16, trunk_2d_params_sz);
            if (adamw_only_params_sz > 0) {
                _ = try persistent.reserveElemsChecked(u16, adamw_only_params_sz);
                _ = try persistent.reserveElemsChecked(u16, adamw_only_params_sz);
            }
        },
    }
    const opt_bytes = persistent.totalBytes() - o_start;

    const a_start = persistent.totalBytes();
    const q_dim = mc.qDim();
    const kv_dim = mc.kvDim();
    for (0..l_eff) |_| {
        _ = persistent.reserveElems(u16, try checkedMul(bt, spec.d_model)); // pre-attn input
        _ = persistent.reserveElems(f32, bt); // attn_norm rstd
        _ = persistent.reserveElems(u16, try checkedMul(bt, q_dim)); // Q
        _ = persistent.reserveElems(u16, try checkedMul(bt, kv_dim)); // K
        _ = persistent.reserveElems(u16, try checkedMul(bt, kv_dim)); // V
        _ = persistent.reserveElems(u16, try checkedMul(bt, q_dim)); // O
        _ = persistent.reserveElems(f32, try checkedMul(bt, spec.n_heads)); // FA LSE
        _ = persistent.reserveElems(f32, bt); // mlp_norm rstd
        _ = persistent.reserveElems(u16, try checkedMul(bt, spec.d_model)); // mlp_in
        if (spec.isMoe()) {
            const btk = try checkedMul(bt, spec.moe_top_k);
            _ = persistent.reserveElems(i32, btk); // topk_idx
            _ = persistent.reserveElems(f32, btk); // topk_weights
            _ = persistent.reserveElems(i32, spec.n_experts + 1); // expert_offsets
            _ = persistent.reserveElems(u16, try checkedMul(btk, 2 * spec.moe_ff_dim)); // gate+up
            _ = persistent.reserveElems(u16, try checkedMul(btk, spec.moe_ff_dim)); // act
            if (spec.shared_hub_dim > 0) {
                _ = persistent.reserveElems(u16, try checkedMul(bt, 2 * spec.shared_hub_dim));
                _ = persistent.reserveElems(u16, try checkedMul(bt, spec.shared_hub_dim));
            }
        } else {
            _ = persistent.reserveElems(u16, try checkedMul(bt, 2 * spec.ff_dim)); // gate+up
            _ = persistent.reserveElems(u16, try checkedMul(bt, spec.ff_dim)); // act
        }
        if (spec.shortconv4) {
            _ = persistent.reserveElems(u16, try checkedMul(bt, spec.d_model));
        }
        if (spec.block_attn_res) {
            _ = persistent.reserveElems(u16, try checkedMul(bt, spec.d_model));
        }
        if (spec.ple_dim > 0) {
            _ = persistent.reserveElems(u16, try checkedMul(bt, spec.ple_dim));
        }
    }
    _ = persistent.reserveElems(f32, bt); // final norm rstd
    _ = persistent.reserveElems(u16, try checkedMul(bt, spec.d_model)); // final hidden
    const acts_bytes = persistent.totalBytes() - a_start;

    // Persistent 32 MiB cuBLASLt workspace (matches transformer.zig lt_workspace reservation).
    const ws_start = persistent.totalBytes();
    _ = try persistent.reserveBytesChecked(CUBLAS_WORKSPACE_BYTES);
    const workspace_bytes = persistent.totalBytes() - ws_start;

    // Scoped liveness-aliased scratchpad (non-overlapping phase scopes).
    var scratch = ScratchPlanner{ .base_offset = persistent.totalBytes() };

    // Scope 1: Attention forward/backward workspace
    {
        const m = scratch.beginScope();
        defer scratch.endScope(m);
        _ = scratch.allocElems(u16, try checkedMul(bt, q_dim)); // dQ
        _ = scratch.allocElems(u16, try checkedMul(bt, kv_dim)); // dK
        _ = scratch.allocElems(u16, try checkedMul(bt, kv_dim)); // dV
        _ = scratch.allocElems(u16, try checkedMul(bt, q_dim)); // dO
        _ = scratch.allocElems(f32, try checkedMul(bt, spec.n_heads)); // FA delta
    }

    // Scope 2: MLP / Sparse MoE permutation + quantization workspace
    {
        const m = scratch.beginScope();
        defer scratch.endScope(m);
        if (spec.isMoe()) {
            const btk = try checkedMul(bt, spec.moe_top_k);
            _ = scratch.allocElems(u16, try checkedMul(btk, spec.d_model)); // X_perm
            _ = scratch.allocElems(u16, try checkedMul(btk, 2 * spec.moe_ff_dim)); // GU_perm
            _ = scratch.allocElems(u16, try checkedMul(btk, spec.moe_ff_dim)); // H_perm
            _ = scratch.allocElems(u16, try checkedMul(btk, spec.d_model)); // Y_perm
            _ = scratch.allocElems(u16, try checkedMul(btk, spec.d_model)); // dY_perm
            _ = scratch.allocElems(u16, try checkedMul(btk, spec.d_model)); // dX_perm
            if (precision.isFp4()) {
                const max_n = @max(2 * spec.moe_ff_dim, spec.d_model);
                const max_k = @max(spec.d_model, spec.moe_ff_dim);
                const k_pad = arena.alignUp(max_k, 128);
                const bs: usize = if (precision == .nvfp4) 16 else 32;
                const sf_pad = arena.alignUp((max_k + bs - 1) / bs, 8);
                _ = scratch.allocBytes(try checkedMul(btk, k_pad / 2)); // A_fp4
                _ = scratch.allocBytes(try checkedMul(spec.n_experts, try checkedMul(max_n, k_pad / 2))); // B_fp4
                _ = scratch.allocBytes(try checkedMul(btk, sf_pad)); // sfA
                _ = scratch.allocBytes(try checkedMul(spec.n_experts, try checkedMul(max_n, sf_pad))); // sfB
            } else if (precision == .fp8) {
                const max_n = @max(2 * spec.moe_ff_dim, spec.d_model);
                const max_k = @max(spec.d_model, spec.moe_ff_dim);
                _ = scratch.allocBytes(try checkedMul(btk, max_k));
                _ = scratch.allocBytes(try checkedMul(spec.n_experts, try checkedMul(max_n, max_k)));
                _ = scratch.allocElems(f32, btk);
                _ = scratch.allocElems(f32, try checkedMul(spec.n_experts, max_n));
            }
        } else {
            _ = scratch.allocElems(u16, try checkedMul(bt, 2 * spec.ff_dim));
            _ = scratch.allocElems(u16, try checkedMul(bt, spec.ff_dim));
            _ = scratch.allocElems(u16, try checkedMul(bt, spec.d_model));
        }
    }

    // Scope 3: Chunked Cut-Cross-Entropy (CCE) logits buffer
    {
        const m = scratch.beginScope();
        defer scratch.endScope(m);
        const chunk_t = @min(bt, DEFAULT_CCE_CHUNK_TOKENS);
        _ = scratch.allocElems(u16, try checkedMul(chunk_t, spec.vocab_size));
        _ = scratch.allocElems(f32, chunk_t);
    }

    const scratch_bytes = scratch.high_water;
    const total_slab_bytes = arena.alignUp(persistent.totalBytes() + scratch_bytes, arena.TMA_ALIGN);

    // 4. First-principles Roofline HBM traffic & time estimates.
    const weight_elem_bytes: f64 = switch (precision) {
        .bf16 => 2.0,
        .fp8 => 1.0,
        .blockfp4 => 2.0,
        .mxfp4 => 0.53125, // 0.5 B/elem + 1/32 B scale
        .nvfp4 => 0.5625, // 0.5 B/elem + 1/16 B scale
    };
    const active_f: f64 = @floatFromInt(active_non_embed_params);
    const total_f: f64 = @floatFromInt(total_params);
    // Estimate one training step HBM traffic:
    // - fwd+bwd weight reads (active) + BF16 grad writes (total)
    // - optimizer read/write (weights + master + states)
    // - saved activation writes (fwd) + reads (bwd)
    const w_traffic = active_f * weight_elem_bytes * 3.0; // fwd, bwd_dx, bwd_dw
    const opt_traffic = total_f * 2.0 + @as(f64, @floatFromInt(opt_bytes)) * 2.0 + @as(f64, @floatFromInt(grads_bytes));
    const act_traffic = @as(f64, @floatFromInt(acts_bytes)) * 2.0;
    const est_step_hbm_bytes = w_traffic + opt_traffic + act_traffic;

    const peak_flops = gpu_sku.peakFlopsPerSec(precision);
    const compute_floor_ms = (total_step_flops / peak_flops) * 1000.0;
    const hbm_floor_ms = (est_step_hbm_bytes / sku.hbm_bytes_per_sec) * 1000.0;
    const ai = total_step_flops / @max(est_step_hbm_bytes, 1.0);
    const is_compute_bound = compute_floor_ms >= hbm_floor_ms;

    const pred_compute_ms = compute_floor_ms / sku.compute_util;
    const pred_hbm_ms = hbm_floor_ms / sku.hbm_util;
    const pred_step_ms = @max(pred_compute_ms, pred_hbm_ms);
    const pred_tok_s = @as(f64, @floatFromInt(bt)) / (@max(pred_step_ms, 1.0e-9) / 1000.0);

    return .{
        .name = spec.name,
        .gpu_sku = sku.name,
        .precision = spec.precision,
        .optimizer = spec.optimizer,
        .batch = batch,
        .seq = seq,
        .tokens_per_step = bt,
        .total_params = total_params,
        .active_non_embed_params = active_non_embed_params,
        .effective_layers = l_eff,
        .matmul_flops_per_tok = matmul_flops_per_tok,
        .attn_flops_per_tok = attn_flops_per_tok,
        .total_flops_per_tok = total_flops_per_tok,
        .total_step_flops = total_step_flops,
        .weights_bytes = weights_bytes,
        .grads_bytes = grads_bytes,
        .opt_bytes = opt_bytes,
        .acts_bytes = acts_bytes,
        .workspace_bytes = workspace_bytes,
        .scratch_bytes = scratch_bytes,
        .scratch_savings_pct = scratch.savingsPct(),
        .total_slab_bytes = total_slab_bytes,
        .vram_bytes = sku.vram_bytes,
        .fits_vram = total_slab_bytes <= sku.vram_bytes,
        .est_step_hbm_bytes = est_step_hbm_bytes,
        .arithmetic_intensity_flops_per_byte = ai,
        .theoretical_compute_floor_ms = compute_floor_ms,
        .theoretical_hbm_floor_ms = hbm_floor_ms,
        .roofline_bound = if (is_compute_bound) "compute" else "memory",
        .predicted_steady_step_ms = pred_step_ms,
        .predicted_tok_per_s = pred_tok_s,
    };
}

// ===========================================================================
// Unit Tests
// ===========================================================================

test "parseJson, loadFile, and toModelConfig on frontier_arch.json" {
    const parsed = try ArchSpec.loadFile(std.testing.allocator, "docs/examples/frontier_arch.json");
    defer parsed.deinit();
    const spec = parsed.value;

    try spec.validate();
    const mc = try toModelConfig(spec);
    try std.testing.expect(mc.isMoe());
    try std.testing.expectEqual(@as(usize, 26), mc.effectiveLayers());
    try std.testing.expectEqual(@as(usize, 32), mc.n_experts);
    try std.testing.expectEqual(@as(usize, 3), mc.top_k);
    try std.testing.expect(spec.block_attn_res);
    try std.testing.expect(spec.shortconv4);
    try std.testing.expect(spec.fp4_rht);
    try std.testing.expect(spec.fp4_sr);
    try std.testing.expectEqualStrings("nvfp4", spec.precision);

    const rep = try analyzeRoofline(spec, 2, 1024, .rtx_pro_6000_blackwell);
    // ~1.3B total, ~311M active non-embed
    try std.testing.expect(rep.total_params > 1_200_000_000 and rep.total_params < 1_450_000_000);
    try std.testing.expect(rep.active_non_embed_params > 290_000_000 and rep.active_non_embed_params < 330_000_000);
    try std.testing.expect(rep.fits_vram);
    try std.testing.expectEqual(@as(usize, 0), rep.total_slab_bytes % arena.TMA_ALIGN);
    try std.testing.expect(rep.scratch_savings_pct > 0.0);

    var buf = std.ArrayList(u8).init(std.testing.allocator);
    defer buf.deinit();
    try rep.formatSummary(buf.writer());
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "TOTAL SLAB") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"roofline_bound\"") != null);
}

test "validation error paths" {
    const base_json =
        \\{
        \\  "name": "valid_dense",
        \\  "d_model": 512,
        \\  "n_layers": 8,
        \\  "n_heads": 8,
        \\  "n_kv_heads": 4,
        \\  "head_dim": 64,
        \\  "ff_dim": 1536,
        \\  "vocab_size": 32000,
        \\  "max_seq": 2048
        \\}
    ;
    const parsed = try ArchSpec.parseJson(std.testing.allocator, base_json);
    defer parsed.deinit();
    try parsed.value.validate();

    var bad = parsed.value;
    bad.n_kv_heads = 3;
    try std.testing.expectError(error.InvalidGqaHeadRatio, toModelConfig(bad));

    bad = parsed.value;
    bad.loop_start = 2;
    bad.loop_end = 9;
    bad.loop_passes = 2;
    try std.testing.expectError(error.LoopEndExceedsLayers, toModelConfig(bad));

    bad = parsed.value;
    bad.loop_start = 4;
    bad.loop_end = 4;
    bad.loop_passes = 2;
    try std.testing.expectError(error.EmptyLoopRange, toModelConfig(bad));

    bad = parsed.value;
    bad.n_experts = 8;
    bad.moe_top_k = 9;
    bad.moe_ff_dim = 256;
    try std.testing.expectError(error.MoeTopKExceedsExperts, toModelConfig(bad));

    bad = parsed.value;
    bad.precision = "int3";
    try std.testing.expectError(error.UnknownPrecision, toModelConfig(bad));

    bad = parsed.value;
    bad.attn_kind = "bogus";
    try std.testing.expectError(error.UnknownAttnKind, toModelConfig(bad));

    bad = parsed.value;
    bad.attn_kind = "rpb_sink_hybrid";
    bad.d_rel = 0;
    try std.testing.expectError(error.InvalidDRel, toModelConfig(bad));

    bad = parsed.value;
    bad.optimizer = "sgd";
    try std.testing.expectError(error.UnknownOptimizer, toModelConfig(bad));

    bad = parsed.value;
    bad.fp4_cooldown_frac = 1.5;
    try std.testing.expectError(error.InvalidFp4CooldownFrac, toModelConfig(bad));

    bad = parsed.value;
    bad.engram_sites = &.{8};
    try std.testing.expectError(error.EngramSiteOutOfBounds, toModelConfig(bad));

    try std.testing.expectError(error.SeqExceedsMaxSeq, analyzeRoofline(parsed.value, 1, 4096, .rtx_5070));
}

test "analyzeRoofline exact parity on dense, looped, MoE, and Inkling-2-like specs" {
    // 1. Dense standard Transformer: exact match with ModelConfig.
    const dense_spec = ArchSpec{
        .name = "dense_test",
        .d_model = 1024,
        .n_layers = 12,
        .n_heads = 16,
        .n_kv_heads = 4,
        .head_dim = 64,
        .ff_dim = 2816,
        .vocab_size = 65536,
        .max_seq = 2048,
    };
    const dense_mc = try toModelConfig(dense_spec);
    const dense_rep = try analyzeRoofline(dense_spec, 2, 512, .h100_sxm);
    try std.testing.expectEqual(dense_mc.totalParams(), dense_rep.total_params);
    try std.testing.expectEqual(dense_mc.activeNonEmbedParams(), dense_rep.active_non_embed_params);
    try std.testing.expectEqual(@as(usize, 12), dense_rep.effective_layers);
    try std.testing.expectApproxEqRel(dense_mc.trainFlopsPerToken(512), dense_rep.total_flops_per_tok, 1e-12);

    // 2. Looped dense trunk: effective layers scale, total params unchanged.
    var looped_spec = dense_spec;
    looped_spec.name = "looped_test";
    looped_spec.loop_start = 3;
    looped_spec.loop_end = 9;
    looped_spec.loop_passes = 3;
    const looped_rep = try analyzeRoofline(looped_spec, 2, 512, .h100_sxm);
    try std.testing.expectEqual(dense_rep.total_params, looped_rep.total_params);
    try std.testing.expectEqual(@as(usize, 24), looped_rep.effective_layers);
    try std.testing.expect(looped_rep.active_non_embed_params > dense_rep.active_non_embed_params);

    // 3. Sparse MoE + NVFP4 + NorMuon vs BF16 + AdamW memory savings.
    const moe_bf16 = ArchSpec{
        .name = "moe_bf16",
        .d_model = 1024,
        .n_layers = 16,
        .n_heads = 16,
        .n_kv_heads = 4,
        .head_dim = 64,
        .ff_dim = 2816,
        .vocab_size = 65536,
        .max_seq = 4096,
        .n_experts = 32,
        .moe_top_k = 8,
        .moe_ff_dim = 512,
        .precision = "bf16",
        .optimizer = "adamw",
    };
    var moe_nvfp4 = moe_bf16;
    moe_nvfp4.name = "moe_nvfp4_muon";
    moe_nvfp4.precision = "nvfp4";
    moe_nvfp4.optimizer = "normuon";
    const r_bf16 = try analyzeRoofline(moe_bf16, 4, 1024, .b200_sxm);
    const r_nvfp4 = try analyzeRoofline(moe_nvfp4, 4, 1024, .b200_sxm);
    try std.testing.expect(r_bf16.total_params > r_bf16.active_non_embed_params);
    try std.testing.expect(r_nvfp4.opt_bytes < r_bf16.opt_bytes);
    try std.testing.expect(r_nvfp4.theoretical_compute_floor_ms < r_bf16.theoretical_compute_floor_ms);

    // 4. Inkling-2-like grafted hybrid SWA+RPB+Looped+MoE+Engram+PLE+BAR+ShortConv4 spec.
    const ink_json =
        \\{
        \\  "name": "inkling2_like_3p7b",
        \\  "d_model": 2304,
        \\  "n_layers": 24,
        \\  "n_heads": 24,
        \\  "n_kv_heads": 8,
        \\  "head_dim": 128,
        \\  "ff_dim": 2304,
        \\  "vocab_size": 201024,
        \\  "max_seq": 8192,
        \\  "loop_start": 6,
        \\  "loop_end": 18,
        \\  "loop_passes": 3,
        \\  "n_experts": 32,
        \\  "moe_top_k": 8,
        \\  "moe_ff_dim": 384,
        \\  "shared_hub_dim": 384,
        \\  "aux_free_router_bias": true,
        \\  "route_scale": 8.0,
        \\  "moe_use_sigmoid": true,
        \\  "attn_kind": "rpb_sink_hybrid",
        \\  "swa_window": 1024,
        \\  "d_rel": 16,
        \\  "use_soft_swiglu": true,
        \\  "logit_softcap": 30.0,
        \\  "rope_theta": 10000.0,
        \\  "block_attn_res": true,
        \\  "shortconv4": true,
        \\  "engram_sites": [0, 6, 18],
        \\  "ple_dim": 64,
        \\  "x0_anchor": true,
        \\  "backout": true,
        \\  "precision": "nvfp4",
        \\  "fp4_rht": true,
        \\  "fp4_sr": true,
        \\  "fp4_2d_weights": true,
        \\  "fp4_cooldown_frac": 0.1,
        \\  "optimizer": "normuon"
        \\}
    ;
    const ink_parsed = try ArchSpec.parseJson(std.testing.allocator, ink_json);
    defer ink_parsed.deinit();
    const ink_rep = try analyzeRoofline(ink_parsed.value, 2, 4096, .h200_sxm);
    try std.testing.expectEqual(@as(usize, 48), ink_rep.effective_layers);
    try std.testing.expect(ink_rep.total_params > 3_000_000_000 and ink_rep.total_params < 4_500_000_000);
    // SWA=1024 hybrid attention FLOPs must be strictly less than full-seq 4096 attention FLOPs.
    const full_attn_flops = 12.0 * 48.0 * (24.0 * 128.0) * 4096.0;
    try std.testing.expect(ink_rep.attn_flops_per_tok < full_attn_flops);
    try std.testing.expect(ink_rep.predicted_tok_per_s > 0.0);
    try std.testing.expect(ink_rep.arithmetic_intensity_flops_per_byte > 0.0);
}

test "validateExecutable rejects unsupported generic trainer features" {
    const base = ArchSpec{
        .name = "exec_dense",
        .d_model = 256,
        .n_layers = 4,
        .n_heads = 4,
        .n_kv_heads = 2,
        .head_dim = 64,
        .ff_dim = 512,
        .vocab_size = 1024,
        .max_seq = 512,
    };
    try validateExecutable(base);
    try std.testing.expect(firstUnsupportedFeature(base) == null);

    var s = base;
    s.attn_kind = "rpb_sink_hybrid";
    s.d_rel = 16;
    try std.testing.expectError(error.UnsupportedAttnKind, validateExecutable(s));

    s = base;
    s.swa_window = 32;
    try std.testing.expectError(error.UnsupportedSwaWindow, validateExecutable(s));

    s = base;
    s.d_rel = 16;
    try std.testing.expectError(error.UnsupportedRelativePositionBias, validateExecutable(s));

    s = base;
    s.shared_hub_dim = 128;
    try std.testing.expectError(error.UnsupportedSharedHub, validateExecutable(s));

    s = base;
    s.block_attn_res = true;
    try std.testing.expectError(error.UnsupportedBlockAttnRes, validateExecutable(s));

    s = base;
    s.shortconv4 = true;
    try std.testing.expectError(error.UnsupportedShortConv4, validateExecutable(s));

    s = base;
    s.engram_sites = &.{0};
    try std.testing.expectError(error.UnsupportedEngramSites, validateExecutable(s));

    s = base;
    s.ple_dim = 32;
    try std.testing.expectError(error.UnsupportedPleDim, validateExecutable(s));

    s = base;
    s.x0_anchor = true;
    try std.testing.expectError(error.UnsupportedX0Anchor, validateExecutable(s));

    s = base;
    s.backout = true;
    try std.testing.expectError(error.UnsupportedBackout, validateExecutable(s));

    s = base;
    s.head_dim = 258;
    try std.testing.expectError(error.UnsupportedHeadDim, validateExecutable(s));
    try std.testing.expect(firstUnsupportedFeature(s) != null);

    // Dry-run AdamW opt_bytes must match Zeller's 4 B/param BF16 (m, v) + 32 MiB workspace.
    const rep = try analyzeRoofline(base, 2, 64, .rtx_5070);
    try std.testing.expectEqual(CUBLAS_WORKSPACE_BYTES, rep.workspace_bytes);
    const expected_opt = 2 * arena.alignUp(@as(usize, @intCast(rep.total_params)) * 2, arena.TMA_ALIGN);
    try std.testing.expectEqual(expected_opt, rep.opt_bytes);
}
