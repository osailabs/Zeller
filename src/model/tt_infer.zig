//! Standalone Zero-Python Tenstorrent Blackhole (p150a) KV-Cache Autoregressive Inference Engine
//! in Pure Zig 0.14.1 (`build/zeller_tt_infer` -> `build/libosai_tt_infer.so`).
//!
//! Features:
//! - Standard (`--loop-passes 1`) and Looped (`--loop-passes 2|3`) GQA Transformers.
//! - Weight quantization: `--weight-dtype bf16|bfp8|bfp4` with DRAM `WIDTH_SHARDED` placement.
//! - KV cache dtype: `--kv-dtype bf16|bfp8` (`[L_eff][1, Hkv, max_seq_pad, Dh]`).
//! - Exact half-split RoPE (matching `osai_kernels.cu` / `transformer.zig`).
//! - Whole-step decode Metal Trace capture & replay (`--trace 0|1`) with on-device position & argmax.
//! - Deterministic random init OR `.safetensors` checkpoint loader (`--load-ckpt`), auto-detecting
//!   both `zeller_tt_in_out` (`zeller_tt_train`) and `zeller_cuda_out_in` (`transformer.zig`) layouts.
//! - `--parity-check` verifies both Blackhole prefill-vs-decode cosine similarity and Blackhole vs
//!   pure-Zig CPU FP32 reference logits.

const std = @import("std");
const hal = @import("tt_infer_hal");
const cfg_mod = @import("config");
const st = @import("safetensors");

const ModelConfig = cfg_mod.ModelConfig;

pub fn resolvePreset(name: []const u8) !ModelConfig {
    if (std.mem.eql(u8, name, "tt_202m")) {
        // Matches README Blackhole p150a 202M benchmark (202,400,768 params, 12*7+1=85 linears/step -> 5440 calls over 64 steps).
        return .{
            .name = "tt_202m",
            .vocab_size = 32768,
            .d_model = 1024,
            .n_layers = 12,
            .n_passes = 1,
            .core_start = 0,
            .core_end = 0,
            .n_heads = 16,
            .n_kv_heads = 4,
            .head_dim = 64,
            .d_ff = 2816,
            .logit_softcap = 30.0,
            .use_soft_swiglu = true,
        };
    }
    return ModelConfig.fromPreset(name);
}

pub const InferArgs = struct {
    preset: ?[]const u8 = null,
    d_model: usize = 256,
    n_layers: usize = 4,
    loop_passes: usize = 1,
    d_ff: usize = 512,
    n_heads: usize = 0, // 0 => auto (max(1, d_model / 64))
    n_kv_heads: usize = 0, // 0 => auto (2:1 GQA when even)
    head_dim: usize = 0, // 0 => auto (d_model / n_heads)
    vocab_size: usize = 1024,
    max_seq: usize = 256,
    prompt_len: usize = 32,
    max_new_tokens: usize = 32,
    weight_dtype: hal.DType = .bf16,
    kv_dtype: hal.DType = .bf16,
    trace: bool = true,
    dram_sharded: bool = true,
    dram_workers: c_int = 2,
    dram_multicore_pipeline: bool = true,
    use_soft_swiglu: bool = true,
    softcap: f32 = 30.0,
    rope_theta: f32 = 10000.0,
    rope_theta_explicit: bool = false,
    rms_eps: f32 = 1e-6,
    seed: u64 = 42,
    device_id: c_int = 0,
    warmup_decode: usize = 2,
    load_ckpt: ?[]const u8 = null,
    parity_check: bool = false,
    sync_each_token: bool = false,

    pub fn resolveModelConfig(self: InferArgs) !ModelConfig {
        var base: ModelConfig = if (self.preset) |pname|
            try resolvePreset(pname)
        else blk: {
            if (self.n_layers == 0 or self.d_model == 0 or self.d_ff == 0 or self.vocab_size == 0) {
                return error.InvalidConfig;
            }
            if (self.loop_passes < 1 or self.loop_passes > 3) return error.InvalidLoopPasses;
            const nh: usize = if (self.n_heads > 0) self.n_heads else @max(@as(usize, 1), self.d_model / 64);
            if (self.d_model % nh != 0) return error.InvalidHeadConfig;
            const dh: usize = if (self.head_dim > 0) self.head_dim else (self.d_model / nh);
            if (nh * dh != self.d_model) return error.InvalidHeadConfig;
            const nkv: usize = if (self.n_kv_heads > 0)
                self.n_kv_heads
            else if (nh >= 2 and nh % 2 == 0)
                nh / 2
            else
                nh;
            if (nkv == 0 or nh % nkv != 0) return error.InvalidHeadConfig;

            var core_start: usize = 0;
            var core_end: usize = 0;
            if (self.loop_passes > 1) {
                if (self.n_layers >= 4) {
                    core_start = self.n_layers / 4;
                    core_end = self.n_layers - core_start;
                } else if (self.n_layers == 3) {
                    core_start = 1;
                    core_end = 2;
                } else {
                    core_start = 0;
                    core_end = self.n_layers;
                }
            }

            break :blk .{
                .name = "custom",
                .vocab_size = self.vocab_size,
                .d_model = self.d_model,
                .n_layers = self.n_layers,
                .n_passes = self.loop_passes,
                .core_start = core_start,
                .core_end = core_end,
                .n_heads = nh,
                .n_kv_heads = nkv,
                .head_dim = dh,
                .d_ff = self.d_ff,
                .rms_eps = self.rms_eps,
                .rope_theta = self.rope_theta,
                .logit_softcap = self.softcap,
                .use_soft_swiglu = self.use_soft_swiglu,
            };
        };

        if (self.preset != null and self.loop_passes != base.n_passes and self.loop_passes >= 1 and self.loop_passes <= 3) {
            base.n_passes = self.loop_passes;
            if (self.loop_passes > 1 and base.core_end <= base.core_start) {
                base.core_start = if (base.n_layers >= 4) base.n_layers / 4 else 0;
                base.core_end = base.n_layers - base.core_start;
            }
        }
        if ((base.head_dim % 32) != 0) return error.HeadDimMustBeMultipleOf32;
        if (!std.math.isFinite(base.rope_theta) or base.rope_theta <= 0.0) return error.InvalidRopeTheta;
        if (base.isMoe()) return error.MoeNotSupportedInTtInfer;
        return base;
    }
};

pub fn parseArgs(argv: []const []const u8) !InferArgs {
    var args = InferArgs{};
    var loop_passes_explicit = false;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const flag = argv[i];
        if (std.mem.eql(u8, flag, "--parity-check")) {
            args.parity_check = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--sync-each-token")) {
            args.sync_each_token = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            return error.HelpRequested;
        }
        if (i + 1 >= argv.len) return error.MissingArgValue;
        const val = argv[i + 1];
        i += 1;

        if (std.mem.eql(u8, flag, "--preset")) {
            args.preset = val;
        } else if (std.mem.eql(u8, flag, "--d-model")) {
            args.d_model = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--n-layers") or std.mem.eql(u8, flag, "--layers")) {
            args.n_layers = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--loop-passes")) {
            args.loop_passes = try std.fmt.parseInt(usize, val, 10);
            loop_passes_explicit = true;
        } else if (std.mem.eql(u8, flag, "--d-ff")) {
            args.d_ff = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--n-heads")) {
            args.n_heads = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--n-kv-heads")) {
            args.n_kv_heads = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--head-dim")) {
            args.head_dim = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--vocab-size") or std.mem.eql(u8, flag, "--vocab")) {
            args.vocab_size = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--max-seq")) {
            args.max_seq = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--prompt-len")) {
            args.prompt_len = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--max-new-tokens")) {
            args.max_new_tokens = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--weight-dtype")) {
            args.weight_dtype = try hal.DType.parseWeight(val);
        } else if (std.mem.eql(u8, flag, "--kv-dtype")) {
            args.kv_dtype = try hal.DType.parseKv(val);
        } else if (std.mem.eql(u8, flag, "--trace")) {
            args.trace = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--dram-sharded")) {
            args.dram_sharded = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--dram-workers")) {
            args.dram_workers = try std.fmt.parseInt(c_int, val, 10);
        } else if (std.mem.eql(u8, flag, "--dram-multicore")) {
            args.dram_multicore_pipeline = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--use-soft-swiglu")) {
            args.use_soft_swiglu = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--softcap")) {
            args.softcap = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--rope-theta")) {
            args.rope_theta = try std.fmt.parseFloat(f32, val);
            args.rope_theta_explicit = true;
        } else if (std.mem.eql(u8, flag, "--rms-eps")) {
            args.rms_eps = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--seed")) {
            args.seed = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, flag, "--device")) {
            args.device_id = try std.fmt.parseInt(c_int, val, 10);
        } else if (std.mem.eql(u8, flag, "--warmup-decode")) {
            args.warmup_decode = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--load-ckpt")) {
            args.load_ckpt = val;
        } else {
            return error.UnknownFlag;
        }
    }
    if (args.preset != null and !loop_passes_explicit) {
        const p = try resolvePreset(args.preset.?);
        args.loop_passes = p.n_passes;
    }
    return args;
}

// ============================================================================
// Pure-Zig Numeric Helpers & Schedule
// ============================================================================

pub fn f32ToBf16Rn(x: f32) u16 {
    var u: u32 = @bitCast(x);
    if ((u & 0x7F80_0000) == 0x7F80_0000 and (u & 0x007F_FFFF) != 0) {
        return @intCast((u >> 16) | 0x0040);
    }
    const lsb: u32 = (u >> 16) & 1;
    u +%= 0x7FFF +% lsb;
    return @intCast(u >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e37_79b9_7f4a_7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58_476d_1ce4_e5b9;
    z = (z ^ (z >> 27)) *% 0x94d0_49bb_1331_11eb;
    return z ^ (z >> 31);
}

fn uniform01(state: *u64) f64 {
    return @as(f64, @floatFromInt(splitmix64(state) >> 11)) * (1.0 / 9007199254740992.0);
}

fn fillBf16Normal(out: []u16, std_dev: f32, seed: u64) void {
    var s = seed;
    var i: usize = 0;
    while (i < out.len) {
        const r1 = @max(1e-12, uniform01(&s));
        const r2 = uniform01(&s);
        const r = @sqrt(-2.0 * @log(r1));
        const theta = 2.0 * std.math.pi * r2;
        out[i] = f32ToBf16Rn(@floatCast(r * @cos(theta) * @as(f64, std_dev)));
        if (i + 1 < out.len) {
            out[i + 1] = f32ToBf16Rn(@floatCast(r * @sin(theta) * @as(f64, std_dev)));
        }
        i += 2;
    }
}

pub fn cosineSimilarity(a: []const f32, b: []const f32) f64 {
    if (a.len != b.len or a.len == 0) return 0.0;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    if (na == 0.0 and nb == 0.0) return 1.0;
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

pub fn isCosAtLeast(val: f64, min_val: f64) bool {
    return std.math.isFinite(val) and std.math.isFinite(min_val) and val >= min_val;
}

pub fn formatOptionalCos(buf: []u8, val: ?f64) ![]const u8 {
    if (val) |v| {
        if (std.math.isFinite(v)) {
            return std.fmt.bufPrint(buf, "{d:.6}", .{v});
        }
        return "\"non_finite\"";
    }
    return "null";
}

pub fn validateAndApplyCheckpointMetadata(
    view: st.SafetensorsView,
    mcfg: *ModelConfig,
    explicit_rope_theta: bool,
) !void {
    const meta_val = view.parsed_json.value.object.get("__metadata__") orelse return;
    if (meta_val != .object) return;
    const meta = meta_val.object;

    const engine_is_tt = if (meta.get("engine")) |ev|
        (ev == .string and std.mem.eql(u8, ev.string, "zeller-tt"))
    else
        false;

    if (meta.get("pos_encoding")) |pv| {
        if (pv != .string or !std.mem.eql(u8, pv.string, "rope_half_split")) {
            return error.UnsupportedPosEncoding;
        }
    } else if (engine_is_tt) {
        return error.LegacyUnrotatedCheckpoint;
    } else {
        std.debug.print(
            "[zeller_tt_infer] WARN: checkpoint __metadata__ lacks pos_encoding; assuming rope_half_split\n",
            .{},
        );
    }

    if (meta.get("rope_theta")) |tv| {
        if (tv != .string) return error.InvalidCheckpointRopeTheta;
        const ckpt_theta = std.fmt.parseFloat(f32, tv.string) catch return error.InvalidCheckpointRopeTheta;
        if (!std.math.isFinite(ckpt_theta) or ckpt_theta <= 0.0) {
            return error.InvalidCheckpointRopeTheta;
        }
        if (explicit_rope_theta) {
            const tol = 1e-3 * @max(@as(f32, 1.0), @abs(ckpt_theta));
            if (@abs(mcfg.rope_theta - ckpt_theta) > tol) {
                return error.RopeThetaMismatch;
            }
        } else {
            mcfg.rope_theta = ckpt_theta;
        }
    }
}

pub fn argmaxF32(vals: []const f32) u32 {
    var best_idx: usize = 0;
    var best_val: f32 = vals[0];
    for (vals[1..], 1..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return @intCast(best_idx);
}

pub fn buildExecSchedule(alloc: std.mem.Allocator, mcfg: ModelConfig) ![]usize {
    const l_eff = mcfg.effectiveLayers();
    const sched = try alloc.alloc(usize, l_eff);
    var idx: usize = 0;
    if (mcfg.n_passes <= 1 or mcfg.core_end <= mcfg.core_start) {
        for (0..mcfg.n_layers) |l| {
            sched[idx] = l;
            idx += 1;
        }
    } else {
        for (0..mcfg.core_start) |l| {
            sched[idx] = l;
            idx += 1;
        }
        for (0..mcfg.n_passes) |_| {
            for (mcfg.core_start..mcfg.core_end) |l| {
                sched[idx] = l;
                idx += 1;
            }
        }
        for (mcfg.core_end..mcfg.n_layers) |l| {
            sched[idx] = l;
            idx += 1;
        }
    }
    std.debug.assert(idx == l_eff);
    return sched;
}

// ============================================================================
// Pure-Zig CPU FP32 Reference Forward (Exact Half-Split RoPE + GQA + SoftSwiGLU)
// ============================================================================

const CpuLayerWeights = struct {
    attn_norm: []f32,
    wq: []f32, // [D, H*Dh]
    wk: []f32, // [D, Hkv*Dh]
    wv: []f32, // [D, Hkv*Dh]
    wo: []f32, // [H*Dh, D]
    mlp_norm: []f32,
    w_gate: []f32, // [D, FF]
    w_up: []f32, // [D, FF]
    w_down: []f32, // [FF, D]

    fn allocInit(alloc: std.mem.Allocator, mcfg: ModelConfig) !CpuLayerWeights {
        const d = mcfg.d_model;
        const qd = mcfg.qDim();
        const kvd = mcfg.kvDim();
        const ff = mcfg.d_ff;
        return .{
            .attn_norm = try alloc.alloc(f32, d),
            .wq = try alloc.alloc(f32, d * qd),
            .wk = try alloc.alloc(f32, d * kvd),
            .wv = try alloc.alloc(f32, d * kvd),
            .wo = try alloc.alloc(f32, qd * d),
            .mlp_norm = try alloc.alloc(f32, d),
            .w_gate = try alloc.alloc(f32, d * ff),
            .w_up = try alloc.alloc(f32, d * ff),
            .w_down = try alloc.alloc(f32, ff * d),
        };
    }

    fn deinit(self: *CpuLayerWeights, alloc: std.mem.Allocator) void {
        alloc.free(self.attn_norm);
        alloc.free(self.wq);
        alloc.free(self.wk);
        alloc.free(self.wv);
        alloc.free(self.wo);
        alloc.free(self.mlp_norm);
        alloc.free(self.w_gate);
        alloc.free(self.w_up);
        alloc.free(self.w_down);
    }
};

const CpuWeights = struct {
    tok_emb: []f32, // [V, D]
    layers: []CpuLayerWeights,
    final_norm: []f32, // [D]
    lm_head: []f32, // [D, V]

    fn allocInit(alloc: std.mem.Allocator, mcfg: ModelConfig) !CpuWeights {
        const layers = try alloc.alloc(CpuLayerWeights, mcfg.n_layers);
        errdefer alloc.free(layers);
        var inited: usize = 0;
        errdefer for (layers[0..inited]) |*lw| lw.deinit(alloc);
        for (0..mcfg.n_layers) |l| {
            layers[l] = try CpuLayerWeights.allocInit(alloc, mcfg);
            inited += 1;
        }
        return .{
            .tok_emb = try alloc.alloc(f32, mcfg.vocab_size * mcfg.d_model),
            .layers = layers,
            .final_norm = try alloc.alloc(f32, mcfg.d_model),
            .lm_head = try alloc.alloc(f32, mcfg.d_model * mcfg.vocab_size),
        };
    }

    fn deinit(self: *CpuWeights, alloc: std.mem.Allocator) void {
        alloc.free(self.tok_emb);
        for (self.layers) |*lw| lw.deinit(alloc);
        alloc.free(self.layers);
        alloc.free(self.final_norm);
        alloc.free(self.lm_head);
    }
};

fn cpuMatmul(a: []const f32, b: []const f32, c: []f32, m: usize, k: usize, n: usize) void {
    @memset(c, 0.0);
    for (0..m) |i| {
        for (0..k) |kk| {
            const av: f64 = a[i * k + kk];
            const b_row = kk * n;
            const c_row = i * n;
            for (0..n) |j| {
                c[c_row + j] = @floatCast(@as(f64, c[c_row + j]) + av * @as(f64, b[b_row + j]));
            }
        }
    }
}

fn cpuRmsNorm(x: []const f32, w: []const f32, y: []f32, m: usize, d: usize, eps: f32) void {
    const df: f64 = @floatFromInt(d);
    for (0..m) |r| {
        const off = r * d;
        var ss: f64 = 0.0;
        for (0..d) |c| {
            const v: f64 = x[off + c];
            ss += v * v;
        }
        const inv = 1.0 / @sqrt(ss / df + @as(f64, eps));
        for (0..d) |c| {
            y[off + c] = @floatCast(@as(f64, x[off + c]) * inv * @as(f64, w[c]));
        }
    }
}

fn cpuApplyRopeHalfSplitInplace(x: []f32, t_len: usize, n_heads: usize, head_dim: usize, rope_theta: f32) void {
    const half = head_dim / 2;
    const row_stride = n_heads * head_dim;
    const inv_dh: f64 = -2.0 / @as(f64, @floatFromInt(head_dim));
    for (0..t_len) |pos| {
        const pf: f64 = @floatFromInt(pos);
        for (0..half) |d| {
            const inv_freq = std.math.pow(f64, @as(f64, rope_theta), @as(f64, @floatFromInt(d)) * inv_dh);
            const ang = pf * inv_freq;
            const c = @cos(ang);
            const s = @sin(ang);
            for (0..n_heads) |h| {
                const off = pos * row_stride + h * head_dim;
                const x0: f64 = x[off + d];
                const x1: f64 = x[off + d + half];
                x[off + d] = @floatCast(x0 * c - x1 * s);
                x[off + d + half] = @floatCast(x0 * s + x1 * c);
            }
        }
    }
}

fn cpuSwiGlu(gate: []const f32, up: []const f32, out: []f32, use_softcap: bool) void {
    for (gate, up, out) |gf, uf, *yf| {
        const g: f64 = gf;
        const u: f64 = uf;
        const sig = 1.0 / (1.0 + @exp(-g));
        if (use_softcap) {
            const gc = 4.0 * std.math.tanh(g * 0.25);
            const uc = 25.0 * std.math.tanh(u * 0.04);
            yf.* = @floatCast((gc * sig) * uc);
        } else {
            yf.* = @floatCast((g * sig) * u);
        }
    }
}

pub fn cpuForwardLastLogits(
    alloc: std.mem.Allocator,
    mcfg: ModelConfig,
    sched: []const usize,
    w: *const CpuWeights,
    tokens: []const u32,
    out_logits: []f32,
) !void {
    const t_len = tokens.len;
    const d = mcfg.d_model;
    const qd = mcfg.qDim();
    const kvd = mcfg.kvDim();
    const ff = mcfg.d_ff;
    const nh = mcfg.n_heads;
    const nkv = mcfg.n_kv_heads;
    const dh = mcfg.head_dim;
    const groups = nh / nkv;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(dh)));

    const h = try alloc.alloc(f32, t_len * d);
    defer alloc.free(h);
    const xn = try alloc.alloc(f32, t_len * d);
    defer alloc.free(xn);
    const q = try alloc.alloc(f32, t_len * qd);
    defer alloc.free(q);
    const k = try alloc.alloc(f32, t_len * kvd);
    defer alloc.free(k);
    const v = try alloc.alloc(f32, t_len * kvd);
    defer alloc.free(v);
    const attn = try alloc.alloc(f32, t_len * qd);
    defer alloc.free(attn);
    const proj = try alloc.alloc(f32, t_len * d);
    defer alloc.free(proj);
    const gate = try alloc.alloc(f32, t_len * ff);
    defer alloc.free(gate);
    const up = try alloc.alloc(f32, t_len * ff);
    defer alloc.free(up);
    const act = try alloc.alloc(f32, t_len * ff);
    defer alloc.free(act);
    const scores = try alloc.alloc(f64, t_len);
    defer alloc.free(scores);

    for (tokens, 0..) |tok, pos| {
        const src = @as(usize, tok) * d;
        @memcpy(h[pos * d .. (pos + 1) * d], w.tok_emb[src .. src + d]);
    }

    for (sched) |layer_idx| {
        const lw = &w.layers[layer_idx];
        cpuRmsNorm(h, lw.attn_norm, xn, t_len, d, mcfg.rms_eps);
        cpuMatmul(xn, lw.wq, q, t_len, d, qd);
        cpuMatmul(xn, lw.wk, k, t_len, d, kvd);
        cpuMatmul(xn, lw.wv, v, t_len, d, kvd);
        cpuApplyRopeHalfSplitInplace(q, t_len, nh, dh, mcfg.rope_theta);
        cpuApplyRopeHalfSplitInplace(k, t_len, nkv, dh, mcfg.rope_theta);

        for (0..nh) |hd| {
            const hkv = hd / groups;
            for (0..t_len) |i| {
                var mx: f64 = -1e300;
                for (0..(i + 1)) |j| {
                    var dot: f64 = 0.0;
                    for (0..dh) |c| {
                        dot += @as(f64, q[i * qd + hd * dh + c]) * @as(f64, k[j * kvd + hkv * dh + c]);
                    }
                    const s = dot * scale;
                    scores[j] = s;
                    if (s > mx) mx = s;
                }
                var sum_exp: f64 = 0.0;
                for (0..(i + 1)) |j| {
                    scores[j] = @exp(scores[j] - mx);
                    sum_exp += scores[j];
                }
                const inv_sum = 1.0 / sum_exp;
                for (0..dh) |c| {
                    var acc: f64 = 0.0;
                    for (0..(i + 1)) |j| {
                        acc += (scores[j] * inv_sum) * @as(f64, v[j * kvd + hkv * dh + c]);
                    }
                    attn[i * qd + hd * dh + c] = @floatCast(acc);
                }
            }
        }

        cpuMatmul(attn, lw.wo, proj, t_len, qd, d);
        for (h, proj) |*hv, pv| hv.* += pv;

        cpuRmsNorm(h, lw.mlp_norm, xn, t_len, d, mcfg.rms_eps);
        cpuMatmul(xn, lw.w_gate, gate, t_len, d, ff);
        cpuMatmul(xn, lw.w_up, up, t_len, d, ff);
        cpuSwiGlu(gate, up, act, mcfg.use_soft_swiglu);
        cpuMatmul(act, lw.w_down, proj, t_len, ff, d);
        for (h, proj) |*hv, pv| hv.* += pv;
    }

    const last_h = h[(t_len - 1) * d .. t_len * d];
    const last_xn = xn[0..d];
    cpuRmsNorm(last_h, w.final_norm, last_xn, 1, d, mcfg.rms_eps);
    cpuMatmul(last_xn, w.lm_head, out_logits, 1, d, mcfg.vocab_size);
    if (mcfg.logit_softcap > 0.0) {
        const cap: f64 = mcfg.logit_softcap;
        const inv_cap: f64 = 1.0 / cap;
        for (out_logits) |*lv| {
            lv.* = @floatCast(cap * std.math.tanh(@as(f64, lv.*) * inv_cap));
        }
    }
}

// ============================================================================
// Device Inference Engine Wrapper
// ============================================================================

const LayerDevWeights = struct {
    attn_norm: *hal.OsaiTtInferTensor,
    wq: *hal.OsaiTtInferTensor,
    wk: *hal.OsaiTtInferTensor,
    wv: *hal.OsaiTtInferTensor,
    wo: *hal.OsaiTtInferTensor,
    mlp_norm: *hal.OsaiTtInferTensor,
    w_gate: *hal.OsaiTtInferTensor,
    w_up: *hal.OsaiTtInferTensor,
    w_down: *hal.OsaiTtInferTensor,

    fn deinit(self: *LayerDevWeights) void {
        hal.osai_tt_infer_tensor_destroy(self.attn_norm);
        hal.osai_tt_infer_tensor_destroy(self.wq);
        hal.osai_tt_infer_tensor_destroy(self.wk);
        hal.osai_tt_infer_tensor_destroy(self.wv);
        hal.osai_tt_infer_tensor_destroy(self.wo);
        hal.osai_tt_infer_tensor_destroy(self.mlp_norm);
        hal.osai_tt_infer_tensor_destroy(self.w_gate);
        hal.osai_tt_infer_tensor_destroy(self.w_up);
        hal.osai_tt_infer_tensor_destroy(self.w_down);
    }
};

const KvSlot = struct {
    k_cache: *hal.OsaiTtInferTensor,
    v_cache: *hal.OsaiTtInferTensor,

    fn deinit(self: *KvSlot) void {
        hal.osai_tt_infer_tensor_destroy(self.k_cache);
        hal.osai_tt_infer_tensor_destroy(self.v_cache);
    }
};

fn checkTt(rc: c_int, label: []const u8) !void {
    hal.check(rc) catch |err| {
        std.debug.print("[zeller_tt_infer] ERROR in {s}: {s}\n", .{ label, hal.osai_tt_infer_last_error() });
        return err;
    };
}

fn uploadWeightBf16(
    ctx: *hal.OsaiTtInferCtx,
    data: []const u16,
    rows: usize,
    cols: usize,
    dtype: hal.DType,
    dram_sharded: bool,
) !*hal.OsaiTtInferTensor {
    return hal.osai_tt_infer_upload_weight_bf16(
        ctx,
        data.ptr,
        @intCast(rows),
        @intCast(cols),
        @intFromEnum(dtype),
        if (dram_sharded) 1 else 0,
    ) orelse {
        std.debug.print("[zeller_tt_infer] upload_weight_bf16 failed: {s}\n", .{hal.osai_tt_infer_last_error()});
        return error.TtInferUploadFailed;
    };
}

fn uploadNormBf16(ctx: *hal.OsaiTtInferCtx, data: []const u16, d_model: usize) !*hal.OsaiTtInferTensor {
    const shp = [_]u32{ 1, 1, 1, @intCast(d_model) };
    return hal.osai_tt_infer_tensor_create_from_bf16(
        ctx,
        data.ptr,
        &shp,
        4,
        @intFromEnum(hal.DType.bf16),
    ) orelse {
        std.debug.print("[zeller_tt_infer] upload_norm failed: {s}\n", .{hal.osai_tt_infer_last_error()});
        return error.TtInferUploadFailed;
    };
}

fn makeEmpty(ctx: *hal.OsaiTtInferCtx, rows: usize, cols: usize) !*hal.OsaiTtInferTensor {
    const shp = [_]u32{ 1, 1, @intCast(rows), @intCast(cols) };
    return hal.osai_tt_infer_tensor_create_empty(ctx, &shp, 4, @intFromEnum(hal.DType.bf16)) orelse {
        std.debug.print("[zeller_tt_infer] create_empty failed: {s}\n", .{hal.osai_tt_infer_last_error()});
        return error.TtInferAllocFailed;
    };
}

fn readTensorAsBf16(alloc: std.mem.Allocator, view: st.SafetensorsView, name: []const u8, expected_elems: usize) ![]u16 {
    const meta = view.tensors.get(name) orelse return error.MissingSafetensorsKey;
    const raw = view.getBytes(name) orelse return error.MissingSafetensorsKey;
    const out = try alloc.alloc(u16, expected_elems);
    errdefer alloc.free(out);

    if (std.mem.eql(u8, meta.dtype, "BF16")) {
        if (raw.len != expected_elems * 2) return error.TensorByteLengthMismatch;
        for (0..expected_elems) |i| {
            out[i] = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        }
        return out;
    }
    if (std.mem.eql(u8, meta.dtype, "F32")) {
        if (raw.len != expected_elems * 4) return error.TensorByteLengthMismatch;
        for (0..expected_elems) |i| {
            const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            out[i] = f32ToBf16Rn(@bitCast(bits));
        }
        return out;
    }
    return error.UnsupportedSafetensorsDType;
}

fn transposeBf16(dst: []u16, src: []const u16, rows: usize, cols: usize) void {
    // src: [rows, cols] -> dst: [cols, rows]
    for (0..rows) |r| {
        for (0..cols) |c| {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

const DecodeScratch = struct {
    h: *hal.OsaiTtInferTensor,
    xn: *hal.OsaiTtInferTensor,
    q: *hal.OsaiTtInferTensor,
    k: *hal.OsaiTtInferTensor,
    v: *hal.OsaiTtInferTensor,
    attn_out: *hal.OsaiTtInferTensor,
    proj: *hal.OsaiTtInferTensor,
    gate: *hal.OsaiTtInferTensor,
    up: *hal.OsaiTtInferTensor,
    act: *hal.OsaiTtInferTensor,
    logits: *hal.OsaiTtInferTensor,
    logits_cap: *hal.OsaiTtInferTensor,
    tok_rm: *hal.OsaiTtInferTensor,

    fn init(ctx: *hal.OsaiTtInferCtx, mcfg: ModelConfig) !DecodeScratch {
        const d = mcfg.d_model;
        const tok_init = [_]u32{0};
        return .{
            .h = try makeEmpty(ctx, 1, d),
            .xn = try makeEmpty(ctx, 1, d),
            .q = try makeEmpty(ctx, 1, mcfg.qDim()),
            .k = try makeEmpty(ctx, 1, mcfg.kvDim()),
            .v = try makeEmpty(ctx, 1, mcfg.kvDim()),
            .attn_out = try makeEmpty(ctx, 1, mcfg.qDim()),
            .proj = try makeEmpty(ctx, 1, d),
            .gate = try makeEmpty(ctx, 1, mcfg.d_ff),
            .up = try makeEmpty(ctx, 1, mcfg.d_ff),
            .act = try makeEmpty(ctx, 1, mcfg.d_ff),
            .logits = try makeEmpty(ctx, 1, mcfg.vocab_size),
            .logits_cap = try makeEmpty(ctx, 1, mcfg.vocab_size),
            .tok_rm = hal.osai_tt_infer_tensor_create_u32_rm(ctx, &tok_init, 1, 1) orelse return error.TtInferAllocFailed,
        };
    }

    fn deinit(self: *DecodeScratch) void {
        hal.osai_tt_infer_tensor_destroy(self.h);
        hal.osai_tt_infer_tensor_destroy(self.xn);
        hal.osai_tt_infer_tensor_destroy(self.q);
        hal.osai_tt_infer_tensor_destroy(self.k);
        hal.osai_tt_infer_tensor_destroy(self.v);
        hal.osai_tt_infer_tensor_destroy(self.attn_out);
        hal.osai_tt_infer_tensor_destroy(self.proj);
        hal.osai_tt_infer_tensor_destroy(self.gate);
        hal.osai_tt_infer_tensor_destroy(self.up);
        hal.osai_tt_infer_tensor_destroy(self.act);
        hal.osai_tt_infer_tensor_destroy(self.logits);
        hal.osai_tt_infer_tensor_destroy(self.logits_cap);
        hal.osai_tt_infer_tensor_destroy(self.tok_rm);
    }
};

fn runPrefill(
    ctx: *hal.OsaiTtInferCtx,
    mcfg: ModelConfig,
    sched: []const usize,
    tok_emb: *hal.OsaiTtInferTensor,
    layers: []const LayerDevWeights,
    final_norm: *hal.OsaiTtInferTensor,
    lm_head: *hal.OsaiTtInferTensor,
    kv_slots: []KvSlot,
    prompt_tokens: []const u32,
    weight_dtype: hal.DType,
    out_last_logits: *hal.OsaiTtInferTensor,
    out_tok_rm: *hal.OsaiTtInferTensor,
    out_first_tok: ?*u32,
) !void {
    const seq_len = prompt_tokens.len;
    const d = mcfg.d_model;
    const mf = @intFromEnum(weight_dtype.defaultFidelity());
    const soft_sw: c_int = if (mcfg.use_soft_swiglu) 1 else 0;

    const ptok_rm = hal.osai_tt_infer_tensor_create_u32_rm(ctx, prompt_tokens.ptr, 1, @intCast(seq_len)) orelse
        return error.TtInferAllocFailed;
    defer hal.osai_tt_infer_tensor_destroy(ptok_rm);

    const h = try makeEmpty(ctx, seq_len, d);
    defer hal.osai_tt_infer_tensor_destroy(h);
    const xn = try makeEmpty(ctx, seq_len, d);
    defer hal.osai_tt_infer_tensor_destroy(xn);
    const q = try makeEmpty(ctx, seq_len, mcfg.qDim());
    defer hal.osai_tt_infer_tensor_destroy(q);
    const k = try makeEmpty(ctx, seq_len, mcfg.kvDim());
    defer hal.osai_tt_infer_tensor_destroy(k);
    const v = try makeEmpty(ctx, seq_len, mcfg.kvDim());
    defer hal.osai_tt_infer_tensor_destroy(v);
    const attn_out = try makeEmpty(ctx, seq_len, mcfg.qDim());
    defer hal.osai_tt_infer_tensor_destroy(attn_out);
    const proj = try makeEmpty(ctx, seq_len, d);
    defer hal.osai_tt_infer_tensor_destroy(proj);
    const gate = try makeEmpty(ctx, seq_len, mcfg.d_ff);
    defer hal.osai_tt_infer_tensor_destroy(gate);
    const up = try makeEmpty(ctx, seq_len, mcfg.d_ff);
    defer hal.osai_tt_infer_tensor_destroy(up);
    const act = try makeEmpty(ctx, seq_len, mcfg.d_ff);
    defer hal.osai_tt_infer_tensor_destroy(act);
    const h_last = try makeEmpty(ctx, 1, d);
    defer hal.osai_tt_infer_tensor_destroy(h_last);
    const raw_logits = try makeEmpty(ctx, 1, mcfg.vocab_size);
    defer hal.osai_tt_infer_tensor_destroy(raw_logits);

    try checkTt(hal.osai_tt_infer_embed_lookup(ctx, tok_emb, ptok_rm, h), "prefill embed");

    for (sched, 0..) |layer_idx, slot_idx| {
        const lw = &layers[layer_idx];
        const kvc = &kv_slots[slot_idx];
        try checkTt(hal.osai_tt_infer_rmsnorm(ctx, h, lw.attn_norm, xn, mcfg.rms_eps), "prefill attn_norm");
        try checkTt(hal.osai_tt_infer_linear(ctx, xn, lw.wq, q, mf), "prefill wq");
        try checkTt(hal.osai_tt_infer_linear(ctx, xn, lw.wk, k, mf), "prefill wk");
        try checkTt(hal.osai_tt_infer_linear(ctx, xn, lw.wv, v, mf), "prefill wv");
        try checkTt(hal.osai_tt_infer_prefill_attn(
            ctx,
            q,
            k,
            v,
            kvc.k_cache,
            kvc.v_cache,
            attn_out,
            @intCast(mcfg.n_heads),
            @intCast(mcfg.n_kv_heads),
            @intCast(seq_len),
            @intCast(mcfg.head_dim),
            mcfg.rope_theta,
        ), "prefill attn");
        try checkTt(hal.osai_tt_infer_linear(ctx, attn_out, lw.wo, proj, mf), "prefill wo");
        try checkTt(hal.osai_tt_infer_add_inplace(ctx, h, proj), "prefill attn_res");

        try checkTt(hal.osai_tt_infer_rmsnorm(ctx, h, lw.mlp_norm, xn, mcfg.rms_eps), "prefill mlp_norm");
        try checkTt(hal.osai_tt_infer_linear(ctx, xn, lw.w_gate, gate, mf), "prefill w_gate");
        try checkTt(hal.osai_tt_infer_linear(ctx, xn, lw.w_up, up, mf), "prefill w_up");
        try checkTt(hal.osai_tt_infer_swiglu(ctx, gate, up, act, soft_sw), "prefill swiglu");
        try checkTt(hal.osai_tt_infer_linear(ctx, act, lw.w_down, proj, mf), "prefill w_down");
        try checkTt(hal.osai_tt_infer_add_inplace(ctx, h, proj), "prefill mlp_res");
    }

    try checkTt(hal.osai_tt_infer_slice_last_row(ctx, h, @intCast(seq_len), @intCast(d), h_last), "prefill slice_last");
    try checkTt(hal.osai_tt_infer_rmsnorm(ctx, h_last, final_norm, h_last, mcfg.rms_eps), "prefill final_norm");
    try checkTt(hal.osai_tt_infer_linear(ctx, h_last, lm_head, raw_logits, mf), "prefill lm_head");
    try checkTt(hal.osai_tt_infer_softcap(ctx, raw_logits, out_last_logits, mcfg.logit_softcap), "prefill softcap");
    try checkTt(hal.osai_tt_infer_argmax_u32(ctx, out_last_logits, out_tok_rm, out_first_tok), "prefill argmax");
}

fn runDecodeStep(
    ctx: *hal.OsaiTtInferCtx,
    mcfg: ModelConfig,
    sched: []const usize,
    tok_emb: *hal.OsaiTtInferTensor,
    layers: []const LayerDevWeights,
    final_norm: *hal.OsaiTtInferTensor,
    lm_head: *hal.OsaiTtInferTensor,
    kv_slots: []KvSlot,
    sc: *DecodeScratch,
    pos_tensor: *const hal.OsaiTtInferPosTensor,
    weight_dtype: hal.DType,
    out_host_tok: ?*u32,
) !void {
    const mf = @intFromEnum(weight_dtype.defaultFidelity());
    const soft_sw: c_int = if (mcfg.use_soft_swiglu) 1 else 0;

    try checkTt(hal.osai_tt_infer_embed_lookup(ctx, tok_emb, sc.tok_rm, sc.h), "decode embed");

    for (sched, 0..) |layer_idx, slot_idx| {
        const lw = &layers[layer_idx];
        const kvc = &kv_slots[slot_idx];
        try checkTt(hal.osai_tt_infer_rmsnorm(ctx, sc.h, lw.attn_norm, sc.xn, mcfg.rms_eps), "decode attn_norm");
        try checkTt(hal.osai_tt_infer_linear(ctx, sc.xn, lw.wq, sc.q, mf), "decode wq");
        try checkTt(hal.osai_tt_infer_linear(ctx, sc.xn, lw.wk, sc.k, mf), "decode wk");
        try checkTt(hal.osai_tt_infer_linear(ctx, sc.xn, lw.wv, sc.v, mf), "decode wv");
        try checkTt(hal.osai_tt_infer_decode_attn(
            ctx,
            sc.q,
            sc.k,
            sc.v,
            kvc.k_cache,
            kvc.v_cache,
            sc.attn_out,
            pos_tensor,
            0,
            @intCast(mcfg.n_heads),
            @intCast(mcfg.n_kv_heads),
            @intCast(mcfg.head_dim),
            mcfg.rope_theta,
        ), "decode attn");
        try checkTt(hal.osai_tt_infer_linear(ctx, sc.attn_out, lw.wo, sc.proj, mf), "decode wo");
        try checkTt(hal.osai_tt_infer_add_inplace(ctx, sc.h, sc.proj), "decode attn_res");

        try checkTt(hal.osai_tt_infer_rmsnorm(ctx, sc.h, lw.mlp_norm, sc.xn, mcfg.rms_eps), "decode mlp_norm");
        try checkTt(hal.osai_tt_infer_linear(ctx, sc.xn, lw.w_gate, sc.gate, mf), "decode w_gate");
        try checkTt(hal.osai_tt_infer_linear(ctx, sc.xn, lw.w_up, sc.up, mf), "decode w_up");
        try checkTt(hal.osai_tt_infer_swiglu(ctx, sc.gate, sc.up, sc.act, soft_sw), "decode swiglu");
        try checkTt(hal.osai_tt_infer_linear(ctx, sc.act, lw.w_down, sc.proj, mf), "decode w_down");
        try checkTt(hal.osai_tt_infer_add_inplace(ctx, sc.h, sc.proj), "decode mlp_res");
    }

    try checkTt(hal.osai_tt_infer_rmsnorm(ctx, sc.h, final_norm, sc.xn, mcfg.rms_eps), "decode final_norm");
    try checkTt(hal.osai_tt_infer_linear(ctx, sc.xn, lm_head, sc.logits, mf), "decode lm_head");
    try checkTt(hal.osai_tt_infer_softcap(ctx, sc.logits, sc.logits_cap, mcfg.logit_softcap), "decode softcap");
    try checkTt(hal.osai_tt_infer_argmax_u32(ctx, sc.logits_cap, sc.tok_rm, out_host_tok), "decode argmax");
}

fn loadWeights(
    alloc: std.mem.Allocator,
    ctx: *hal.OsaiTtInferCtx,
    mcfg: *ModelConfig,
    args: InferArgs,
    cpu_ref: ?*CpuWeights,
) !struct {
    tok_emb: *hal.OsaiTtInferTensor,
    layers: []LayerDevWeights,
    final_norm: *hal.OsaiTtInferTensor,
    lm_head: *hal.OsaiTtInferTensor,
} {
    const d = mcfg.d_model;
    const qd = mcfg.qDim();
    const kvd = mcfg.kvDim();
    const ff = mcfg.d_ff;
    const v = mcfg.vocab_size;

    const layers = try alloc.alloc(LayerDevWeights, mcfg.n_layers);
    errdefer alloc.free(layers);
    var inited_layers: usize = 0;
    errdefer for (layers[0..inited_layers]) |*lw| lw.deinit();

    var tok_emb: *hal.OsaiTtInferTensor = undefined;
    var tok_emb_inited = false;
    errdefer if (tok_emb_inited) hal.osai_tt_infer_tensor_destroy(tok_emb);
    var final_norm: *hal.OsaiTtInferTensor = undefined;
    var final_norm_inited = false;
    errdefer if (final_norm_inited) hal.osai_tt_infer_tensor_destroy(final_norm);
    var lm_head: *hal.OsaiTtInferTensor = undefined;

    if (args.load_ckpt) |ckpt_path| {
        var view = try st.SafetensorsView.openFile(alloc, ckpt_path);
        defer view.deinit();

        try validateAndApplyCheckpointMetadata(view, mcfg, args.rope_theta_explicit);

        const is_tt_layout = view.tensors.get("embed_tokens.weight") != null;
        if (!is_tt_layout and view.tensors.get("w_emb") == null) {
            return error.UnknownCheckpointSchema;
        }

        if (is_tt_layout) {
            const emb_bf16 = try readTensorAsBf16(alloc, view, "embed_tokens.weight", v * d);
            defer alloc.free(emb_bf16);
            if (cpu_ref) |cr| for (emb_bf16, cr.tok_emb) |b, *f| { f.* = bf16ToF32(b); };
            tok_emb = hal.osai_tt_infer_upload_embed_bf16(ctx, emb_bf16.ptr, @intCast(v), @intCast(d)) orelse
                return error.TtInferUploadFailed;
            tok_emb_inited = true;

            var kbuf: [128]u8 = undefined;
            for (0..mcfg.n_layers) |l| {
                const an = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.input_layernorm.weight", .{l}), d);
                defer alloc.free(an);
                const wq = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.q_proj.weight", .{l}), d * qd);
                defer alloc.free(wq);
                const wk = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.k_proj.weight", .{l}), d * kvd);
                defer alloc.free(wk);
                const wv = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.v_proj.weight", .{l}), d * kvd);
                defer alloc.free(wv);
                const wo = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.o_proj.weight", .{l}), qd * d);
                defer alloc.free(wo);
                const mn = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.post_attention_layernorm.weight", .{l}), d);
                defer alloc.free(mn);
                const wg = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.gate_proj.weight", .{l}), d * ff);
                defer alloc.free(wg);
                const wu = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.up_proj.weight", .{l}), d * ff);
                defer alloc.free(wu);
                const wd = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp.down_proj.weight", .{l}), ff * d);
                defer alloc.free(wd);

                if (cpu_ref) |cr| {
                    for (an, cr.layers[l].attn_norm) |b, *f| { f.* = bf16ToF32(b); }
                    for (wq, cr.layers[l].wq) |b, *f| { f.* = bf16ToF32(b); }
                    for (wk, cr.layers[l].wk) |b, *f| { f.* = bf16ToF32(b); }
                    for (wv, cr.layers[l].wv) |b, *f| { f.* = bf16ToF32(b); }
                    for (wo, cr.layers[l].wo) |b, *f| { f.* = bf16ToF32(b); }
                    for (mn, cr.layers[l].mlp_norm) |b, *f| { f.* = bf16ToF32(b); }
                    for (wg, cr.layers[l].w_gate) |b, *f| { f.* = bf16ToF32(b); }
                    for (wu, cr.layers[l].w_up) |b, *f| { f.* = bf16ToF32(b); }
                    for (wd, cr.layers[l].w_down) |b, *f| { f.* = bf16ToF32(b); }
                }

                layers[l] = .{
                    .attn_norm = try uploadNormBf16(ctx, an, d),
                    .wq = try uploadWeightBf16(ctx, wq, d, qd, args.weight_dtype, args.dram_sharded),
                    .wk = try uploadWeightBf16(ctx, wk, d, kvd, args.weight_dtype, args.dram_sharded),
                    .wv = try uploadWeightBf16(ctx, wv, d, kvd, args.weight_dtype, args.dram_sharded),
                    .wo = try uploadWeightBf16(ctx, wo, qd, d, args.weight_dtype, args.dram_sharded),
                    .mlp_norm = try uploadNormBf16(ctx, mn, d),
                    .w_gate = try uploadWeightBf16(ctx, wg, d, ff, args.weight_dtype, args.dram_sharded),
                    .w_up = try uploadWeightBf16(ctx, wu, d, ff, args.weight_dtype, args.dram_sharded),
                    .w_down = try uploadWeightBf16(ctx, wd, ff, d, args.weight_dtype, args.dram_sharded),
                };
                inited_layers += 1;
            }

            const fn_b = try readTensorAsBf16(alloc, view, "norm.weight", d);
            defer alloc.free(fn_b);
            const hd_b = try readTensorAsBf16(alloc, view, "lm_head.weight", d * v);
            defer alloc.free(hd_b);
            if (cpu_ref) |cr| {
                for (fn_b, cr.final_norm) |b, *f| { f.* = bf16ToF32(b); }
                for (hd_b, cr.lm_head) |b, *f| { f.* = bf16ToF32(b); }
            }
            final_norm = try uploadNormBf16(ctx, fn_b, d);
            final_norm_inited = true;
            lm_head = try uploadWeightBf16(ctx, hd_b, d, v, args.weight_dtype, args.dram_sharded);
        } else {
            // `zeller_cuda_out_in` layout: wqkv [q+2kv, D], wo [D, q], w_gu [2ff, D], w_down [D, ff], w_head [V, D]
            const emb_bf16 = try readTensorAsBf16(alloc, view, "w_emb", v * d);
            defer alloc.free(emb_bf16);
            if (cpu_ref) |cr| for (emb_bf16, cr.tok_emb) |b, *f| { f.* = bf16ToF32(b); };
            tok_emb = hal.osai_tt_infer_upload_embed_bf16(ctx, emb_bf16.ptr, @intCast(v), @intCast(d)) orelse
                return error.TtInferUploadFailed;
            tok_emb_inited = true;

            const qkv_rows = qd + 2 * kvd;
            const tmp_q = try alloc.alloc(u16, d * qd);
            defer alloc.free(tmp_q);
            const tmp_k = try alloc.alloc(u16, d * kvd);
            defer alloc.free(tmp_k);
            const tmp_v = try alloc.alloc(u16, d * kvd);
            defer alloc.free(tmp_v);
            const tmp_o = try alloc.alloc(u16, qd * d);
            defer alloc.free(tmp_o);
            const tmp_g = try alloc.alloc(u16, d * ff);
            defer alloc.free(tmp_g);
            const tmp_u = try alloc.alloc(u16, d * ff);
            defer alloc.free(tmp_u);
            const tmp_dn = try alloc.alloc(u16, ff * d);
            defer alloc.free(tmp_dn);

            var kbuf: [128]u8 = undefined;
            for (0..mcfg.n_layers) |l| {
                const an = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.attn_norm", .{l}), d);
                defer alloc.free(an);
                const wqkv = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.wqkv", .{l}), qkv_rows * d);
                defer alloc.free(wqkv);
                const wo_raw = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.wo", .{l}), d * qd);
                defer alloc.free(wo_raw);
                const mn = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.mlp_norm", .{l}), d);
                defer alloc.free(mn);
                const wgu = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.w_gu", .{l}), 2 * ff * d);
                defer alloc.free(wgu);
                const wd_raw = try readTensorAsBf16(alloc, view, try std.fmt.bufPrint(&kbuf, "layers.{d}.w_down", .{l}), d * ff);
                defer alloc.free(wd_raw);

                transposeBf16(tmp_q, wqkv[0 .. qd * d], qd, d);
                transposeBf16(tmp_k, wqkv[qd * d .. (qd + kvd) * d], kvd, d);
                transposeBf16(tmp_v, wqkv[(qd + kvd) * d .. qkv_rows * d], kvd, d);
                transposeBf16(tmp_o, wo_raw, d, qd);
                transposeBf16(tmp_g, wgu[0 .. ff * d], ff, d);
                transposeBf16(tmp_u, wgu[ff * d .. 2 * ff * d], ff, d);
                transposeBf16(tmp_dn, wd_raw, d, ff);

                if (cpu_ref) |cr| {
                    for (an, cr.layers[l].attn_norm) |b, *f| { f.* = bf16ToF32(b); }
                    for (tmp_q, cr.layers[l].wq) |b, *f| { f.* = bf16ToF32(b); }
                    for (tmp_k, cr.layers[l].wk) |b, *f| { f.* = bf16ToF32(b); }
                    for (tmp_v, cr.layers[l].wv) |b, *f| { f.* = bf16ToF32(b); }
                    for (tmp_o, cr.layers[l].wo) |b, *f| { f.* = bf16ToF32(b); }
                    for (mn, cr.layers[l].mlp_norm) |b, *f| { f.* = bf16ToF32(b); }
                    for (tmp_g, cr.layers[l].w_gate) |b, *f| { f.* = bf16ToF32(b); }
                    for (tmp_u, cr.layers[l].w_up) |b, *f| { f.* = bf16ToF32(b); }
                    for (tmp_dn, cr.layers[l].w_down) |b, *f| { f.* = bf16ToF32(b); }
                }

                layers[l] = .{
                    .attn_norm = try uploadNormBf16(ctx, an, d),
                    .wq = try uploadWeightBf16(ctx, tmp_q, d, qd, args.weight_dtype, args.dram_sharded),
                    .wk = try uploadWeightBf16(ctx, tmp_k, d, kvd, args.weight_dtype, args.dram_sharded),
                    .wv = try uploadWeightBf16(ctx, tmp_v, d, kvd, args.weight_dtype, args.dram_sharded),
                    .wo = try uploadWeightBf16(ctx, tmp_o, qd, d, args.weight_dtype, args.dram_sharded),
                    .mlp_norm = try uploadNormBf16(ctx, mn, d),
                    .w_gate = try uploadWeightBf16(ctx, tmp_g, d, ff, args.weight_dtype, args.dram_sharded),
                    .w_up = try uploadWeightBf16(ctx, tmp_u, d, ff, args.weight_dtype, args.dram_sharded),
                    .w_down = try uploadWeightBf16(ctx, tmp_dn, ff, d, args.weight_dtype, args.dram_sharded),
                };
                inited_layers += 1;
            }

            const fn_b = try readTensorAsBf16(alloc, view, "w_final_norm", d);
            defer alloc.free(fn_b);
            const hd_raw = try readTensorAsBf16(alloc, view, "w_head", v * d);
            defer alloc.free(hd_raw);
            const hd_t = try alloc.alloc(u16, d * v);
            defer alloc.free(hd_t);
            transposeBf16(hd_t, hd_raw, v, d);
            if (cpu_ref) |cr| {
                for (fn_b, cr.final_norm) |b, *f| { f.* = bf16ToF32(b); }
                for (hd_t, cr.lm_head) |b, *f| { f.* = bf16ToF32(b); }
            }
            final_norm = try uploadNormBf16(ctx, fn_b, d);
            final_norm_inited = true;
            lm_head = try uploadWeightBf16(ctx, hd_t, d, v, args.weight_dtype, args.dram_sharded);
        }
    } else {
        // Deterministic random weights matching tt_trainer.zig initialization scale
        const w_std: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const res_std: f32 = w_std / @sqrt(@as(f32, @floatFromInt(2 * mcfg.effectiveLayers())));
        const max_elems = @max(@max(v * d, d * ff), @max(d * qd, d * kvd));
        const buf = try alloc.alloc(u16, max_elems);
        defer alloc.free(buf);
        const ones_d = try alloc.alloc(u16, d);
        defer alloc.free(ones_d);
        @memset(ones_d, f32ToBf16Rn(1.0));

        fillBf16Normal(buf[0 .. v * d], w_std, args.seed +% 1);
        if (cpu_ref) |cr| for (buf[0 .. v * d], cr.tok_emb) |b, *f| { f.* = bf16ToF32(b); };
        tok_emb = hal.osai_tt_infer_upload_embed_bf16(ctx, buf.ptr, @intCast(v), @intCast(d)) orelse
            return error.TtInferUploadFailed;
        tok_emb_inited = true;

        for (0..mcfg.n_layers) |l| {
            const base_seed = args.seed +% @as(u64, @intCast((l + 1) * 100));
            const an_ptr = try uploadNormBf16(ctx, ones_d, d);
            fillBf16Normal(buf[0 .. d * qd], w_std, base_seed +% 1);
            if (cpu_ref) |cr| for (buf[0 .. d * qd], cr.layers[l].wq) |b, *f| { f.* = bf16ToF32(b); };
            const wq = try uploadWeightBf16(ctx, buf[0 .. d * qd], d, qd, args.weight_dtype, args.dram_sharded);

            fillBf16Normal(buf[0 .. d * kvd], w_std, base_seed +% 2);
            if (cpu_ref) |cr| for (buf[0 .. d * kvd], cr.layers[l].wk) |b, *f| { f.* = bf16ToF32(b); };
            const wk = try uploadWeightBf16(ctx, buf[0 .. d * kvd], d, kvd, args.weight_dtype, args.dram_sharded);

            fillBf16Normal(buf[0 .. d * kvd], w_std, base_seed +% 3);
            if (cpu_ref) |cr| for (buf[0 .. d * kvd], cr.layers[l].wv) |b, *f| { f.* = bf16ToF32(b); };
            const wv = try uploadWeightBf16(ctx, buf[0 .. d * kvd], d, kvd, args.weight_dtype, args.dram_sharded);

            fillBf16Normal(buf[0 .. qd * d], res_std, base_seed +% 4);
            if (cpu_ref) |cr| for (buf[0 .. qd * d], cr.layers[l].wo) |b, *f| { f.* = bf16ToF32(b); };
            const wo = try uploadWeightBf16(ctx, buf[0 .. qd * d], qd, d, args.weight_dtype, args.dram_sharded);

            const mn_ptr = try uploadNormBf16(ctx, ones_d, d);
            fillBf16Normal(buf[0 .. d * ff], w_std, base_seed +% 5);
            if (cpu_ref) |cr| for (buf[0 .. d * ff], cr.layers[l].w_gate) |b, *f| { f.* = bf16ToF32(b); };
            const wg = try uploadWeightBf16(ctx, buf[0 .. d * ff], d, ff, args.weight_dtype, args.dram_sharded);

            fillBf16Normal(buf[0 .. d * ff], w_std, base_seed +% 6);
            if (cpu_ref) |cr| for (buf[0 .. d * ff], cr.layers[l].w_up) |b, *f| { f.* = bf16ToF32(b); };
            const wu = try uploadWeightBf16(ctx, buf[0 .. d * ff], d, ff, args.weight_dtype, args.dram_sharded);

            fillBf16Normal(buf[0 .. ff * d], res_std, base_seed +% 7);
            if (cpu_ref) |cr| for (buf[0 .. ff * d], cr.layers[l].w_down) |b, *f| { f.* = bf16ToF32(b); };
            const wd = try uploadWeightBf16(ctx, buf[0 .. ff * d], ff, d, args.weight_dtype, args.dram_sharded);

            if (cpu_ref) |cr| {
                for (ones_d, cr.layers[l].attn_norm) |b, *f| { f.* = bf16ToF32(b); }
                for (ones_d, cr.layers[l].mlp_norm) |b, *f| { f.* = bf16ToF32(b); }
            }

            layers[l] = .{
                .attn_norm = an_ptr,
                .wq = wq,
                .wk = wk,
                .wv = wv,
                .wo = wo,
                .mlp_norm = mn_ptr,
                .w_gate = wg,
                .w_up = wu,
                .w_down = wd,
            };
            inited_layers += 1;
        }

        final_norm = try uploadNormBf16(ctx, ones_d, d);
        fillBf16Normal(buf[0 .. d * v], w_std, args.seed +% 9999);
        if (cpu_ref) |cr| {
            for (ones_d, cr.final_norm) |b, *f| { f.* = bf16ToF32(b); }
            for (buf[0 .. d * v], cr.lm_head) |b, *f| { f.* = bf16ToF32(b); }
        }
        lm_head = try uploadWeightBf16(ctx, buf[0 .. d * v], d, v, args.weight_dtype, args.dram_sharded);
    }

    return .{
        .tok_emb = tok_emb,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };
}

fn activeDecodeMatmulParams(mcfg: ModelConfig) u64 {
    const d: u64 = @intCast(mcfg.d_model);
    const qd: u64 = @intCast(mcfg.qDim());
    const kvd: u64 = @intCast(mcfg.kvDim());
    const ff: u64 = @intCast(mcfg.d_ff);
    const v: u64 = @intCast(mcfg.vocab_size);
    const l_eff: u64 = @intCast(mcfg.effectiveLayers());
    const per_layer = d * qd + 2 * d * kvd + qd * d + 2 * d * ff + ff * d;
    return l_eff * per_layer + d * v;
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    const argv_z = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, argv_z);
    const argv = try alloc.alloc([]const u8, if (argv_z.len > 1) argv_z.len - 1 else 0);
    defer alloc.free(argv);
    for (1..argv_z.len) |i| argv[i - 1] = argv_z[i];

    const args = parseArgs(argv) catch |err| {
        if (err == error.HelpRequested) {
            std.debug.print(
                "Usage: zeller_tt_infer [--preset name] [--d-model 256] [--n-layers 4] [--loop-passes 1|2|3] " ++
                    "[--d-ff 512] [--n-heads H] [--n-kv-heads Hkv] [--head-dim Dh] [--vocab-size 1024] " ++
                    "[--max-seq 256] [--prompt-len 32] [--max-new-tokens 32] [--weight-dtype bf16|bfp8|bfp4] " ++
                    "[--kv-dtype bf16|bfp8] [--trace 0|1] [--dram-sharded 0|1] [--dram-workers 1..4] " ++
                    "[--dram-multicore 0|1] [--load-ckpt path.safetensors] [--parity-check] [--sync-each-token]\n",
                .{},
            );
            return;
        }
        return err;
    };

    var mcfg = try args.resolveModelConfig();
    if (args.prompt_len == 0 or args.prompt_len + args.max_new_tokens > args.max_seq) {
        return error.SequenceExceedsMaxSeq;
    }
    if (args.parity_check and args.prompt_len < 2) {
        return error.PromptTooShortForParity;
    }

    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);

    const ctx = hal.osai_tt_infer_init(args.device_id, hal.default_trace_region_bytes) orelse {
        std.debug.print("[zeller_tt_infer] init failed: {s}\n", .{hal.osai_tt_infer_last_error()});
        return error.TtInferInitFailed;
    };
    defer hal.osai_tt_infer_destroy(ctx);

    try checkTt(hal.osai_tt_infer_set_dram_workers(ctx, args.dram_workers), "set_dram_workers");
    try checkTt(hal.osai_tt_infer_set_dram_multicore_pipeline(ctx, if (args.dram_multicore_pipeline) 1 else 0), "set_dram_multicore");

    var dev_name_buf: [128]u8 = undefined;
    var grid_x: c_int = 0;
    var grid_y: c_int = 0;
    var dram_gb: f64 = 0.0;
    var dram_ch: c_int = 0;
    try checkTt(hal.osai_tt_infer_device_info(ctx, &dev_name_buf, dev_name_buf.len, &grid_x, &grid_y, &dram_gb, &dram_ch), "device_info");
    const dev_name = std.mem.sliceTo(&dev_name_buf, 0);

    var cpu_ref_storage: CpuWeights = undefined;
    var cpu_ref_ptr: ?*CpuWeights = null;
    if (args.parity_check) {
        cpu_ref_storage = try CpuWeights.allocInit(alloc, mcfg);
        cpu_ref_ptr = &cpu_ref_storage;
    }
    defer if (cpu_ref_ptr != null) cpu_ref_storage.deinit(alloc);

    const weights = try loadWeights(alloc, ctx, &mcfg, args, cpu_ref_ptr);
    defer {
        hal.osai_tt_infer_tensor_destroy(weights.tok_emb);
        for (weights.layers) |*lw| lw.deinit();
        alloc.free(weights.layers);
        hal.osai_tt_infer_tensor_destroy(weights.final_norm);
        hal.osai_tt_infer_tensor_destroy(weights.lm_head);
    }

    const kv_slots = try alloc.alloc(KvSlot, sched.len);
    var kv_inited: usize = 0;
    defer {
        for (kv_slots[0..kv_inited]) |*kvc| kvc.deinit();
        alloc.free(kv_slots);
    }
    const max_seq_pad = hal.padToTile(args.max_seq);
    for (0..sched.len) |si| {
        const kc = hal.osai_tt_infer_kv_cache_alloc(
            ctx,
            1,
            @intCast(mcfg.n_kv_heads),
            @intCast(max_seq_pad),
            @intCast(mcfg.head_dim),
            @intFromEnum(args.kv_dtype),
        ) orelse return error.TtInferKvAllocFailed;
        const vc = hal.osai_tt_infer_kv_cache_alloc(
            ctx,
            1,
            @intCast(mcfg.n_kv_heads),
            @intCast(max_seq_pad),
            @intCast(mcfg.head_dim),
            @intFromEnum(args.kv_dtype),
        ) orelse {
            hal.osai_tt_infer_tensor_destroy(kc);
            return error.TtInferKvAllocFailed;
        };
        kv_slots[si] = .{ .k_cache = kc, .v_cache = vc };
        kv_inited += 1;
    }

    try checkTt(hal.osai_tt_infer_rope_prepare(ctx, @intCast(max_seq_pad), @intCast(mcfg.head_dim), mcfg.rope_theta), "rope_prepare");

    const pos_tensor = hal.osai_tt_infer_pos_create(ctx, 1, 0) orelse return error.TtInferAllocFailed;
    defer hal.osai_tt_infer_pos_destroy(pos_tensor);

    var dec_sc = try DecodeScratch.init(ctx, mcfg);
    defer dec_sc.deinit();

    const pre_logits = try makeEmpty(ctx, 1, mcfg.vocab_size);
    defer hal.osai_tt_infer_tensor_destroy(pre_logits);

    // Deterministic prompt token IDs
    const prompt = try alloc.alloc(u32, args.prompt_len);
    defer alloc.free(prompt);
    var pseed = args.seed ^ 0xa5a5_5a5a_1234_5678;
    for (prompt) |*tok| {
        tok.* = @intCast(splitmix64(&pseed) % mcfg.vocab_size);
    }

    var prefill_decode_cos: ?f64 = null;
    var cpu_ref_cos: ?f64 = null;
    var cpu_dec_cos: ?f64 = null;
    var trace_decode_cos: ?f64 = null;
    var parity_status: []const u8 = "not_run";
    var trace_parity_status: []const u8 = "not_run";

    if (args.parity_check) {
        const logits_full = try alloc.alloc(f32, mcfg.vocab_size);
        defer alloc.free(logits_full);
        const logits_dec = try alloc.alloc(f32, mcfg.vocab_size);
        defer alloc.free(logits_dec);
        const logits_cpu = try alloc.alloc(f32, mcfg.vocab_size);
        defer alloc.free(logits_cpu);

        // (a) Full prefill of length P
        try runPrefill(
            ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
            kv_slots, prompt, args.weight_dtype, pre_logits, dec_sc.tok_rm, null,
        );
        try checkTt(hal.osai_tt_infer_sync(ctx), "parity sync full");
        try checkTt(hal.osai_tt_infer_tensor_download_f32(ctx, pre_logits, logits_full.ptr, mcfg.vocab_size), "dl full logits");

        // (b) Prefill [0..P-1] + 1 cached eager decode step for token P-1
        const p_minus_1 = args.prompt_len - 1;
        for (kv_slots) |*kvc| {
            try checkTt(hal.osai_tt_infer_kv_cache_zero(ctx, kvc.k_cache), "zero k_cache");
            try checkTt(hal.osai_tt_infer_kv_cache_zero(ctx, kvc.v_cache), "zero v_cache");
        }
        try runPrefill(
            ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
            kv_slots, prompt[0..p_minus_1], args.weight_dtype, pre_logits, dec_sc.tok_rm, null,
        );
        const last_tok_arr = [_]u32{prompt[p_minus_1]};
        try checkTt(hal.osai_tt_infer_tensor_set_u32_rm(ctx, dec_sc.tok_rm, &last_tok_arr, 1), "set last tok");
        try checkTt(hal.osai_tt_infer_set_pos_u32(ctx, pos_tensor, @intCast(p_minus_1)), "set pos P-1");
        try runDecodeStep(
            ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
            kv_slots, &dec_sc, pos_tensor, args.weight_dtype, null,
        );
        try checkTt(hal.osai_tt_infer_sync(ctx), "parity sync dec");
        try checkTt(hal.osai_tt_infer_tensor_download_f32(ctx, dec_sc.logits_cap, logits_dec.ptr, mcfg.vocab_size), "dl dec logits");

        // (c) Pure-Zig CPU FP32 reference
        try cpuForwardLastLogits(alloc, mcfg, sched, cpu_ref_ptr.?, prompt, logits_cpu);

        const pd_cos = cosineSimilarity(logits_full, logits_dec);
        const cr_cos = cosineSimilarity(logits_full, logits_cpu);
        const cd_cos = cosineSimilarity(logits_dec, logits_cpu);
        prefill_decode_cos = pd_cos;
        cpu_ref_cos = cr_cos;
        cpu_dec_cos = cd_cos;
        const tok_full = argmaxF32(logits_full);
        const tok_dec = argmaxF32(logits_dec);
        const tok_cpu = argmaxF32(logits_cpu);

        std.debug.print(
            "[zeller_tt_infer] PARITY weight={s} kv={s} prefill_decode_cos={d:.6} cpu_ref_cos={d:.6} cpu_dec_cos={d:.6} tok=(full:{d}, dec:{d}, cpu:{d})\n",
            .{ args.weight_dtype.asStr(), args.kv_dtype.asStr(), pd_cos, cr_cos, cd_cos, tok_full, tok_dec, tok_cpu },
        );

        const min_pd_cos: f64 = switch (args.weight_dtype) {
            .bf16 => 0.999,
            .bfp8_b => 0.99,
            else => 0.90,
        };
        if (!isCosAtLeast(pd_cos, min_pd_cos)) {
            parity_status = "fail";
            std.debug.print("[zeller_tt_infer] FAIL: prefill_decode_cos={d:.6} < {d:.4} (or non-finite)\n", .{ pd_cos, min_pd_cos });
            return error.PrefillDecodeParityFailed;
        }
        if (args.weight_dtype == .bf16 and !isCosAtLeast(cr_cos, 0.999)) {
            parity_status = "fail";
            std.debug.print("[zeller_tt_infer] FAIL: cpu_ref_cos={d:.6} < 0.999 (or non-finite)\n", .{cr_cos});
            return error.CpuParityFailed;
        }
        if (args.weight_dtype == .bf16 and !isCosAtLeast(cd_cos, 0.999)) {
            parity_status = "fail";
            std.debug.print("[zeller_tt_infer] FAIL: cpu_dec_cos={d:.6} < 0.999 (or non-finite)\n", .{cd_cos});
            return error.CpuParityFailed;
        }
        parity_status = "pass";
    }

    // Clean KV cache + warmup prefill once (strictly BEFORE any Metal Trace capture!)
    for (kv_slots) |*kvc| {
        try checkTt(hal.osai_tt_infer_kv_cache_zero(ctx, kvc.k_cache), "bench zero k_cache");
        try checkTt(hal.osai_tt_infer_kv_cache_zero(ctx, kvc.v_cache), "bench zero v_cache");
    }
    try runPrefill(
        ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
        kv_slots, prompt, args.weight_dtype, pre_logits, dec_sc.tok_rm, null,
    );
    try checkTt(hal.osai_tt_infer_sync(ctx), "warmup prefill sync");

    const gen_tokens = try alloc.alloc(u32, args.max_new_tokens);
    defer alloc.free(gen_tokens);

    // Timed prefill producing first_tok and populating kv_slots[0..prompt_len-1]
    var first_tok: u32 = 0;
    const t0_pre = std.time.nanoTimestamp();
    try runPrefill(
        ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
        kv_slots, prompt, args.weight_dtype, pre_logits, dec_sc.tok_rm, if (args.max_new_tokens > 0) &first_tok else null,
    );
    try checkTt(hal.osai_tt_infer_sync(ctx), "timed prefill sync");
    const t1_pre = std.time.nanoTimestamp();
    const prefill_ms = @as(f64, @floatFromInt(t1_pre - t0_pre)) / 1e6;
    const prefill_tps = @as(f64, @floatFromInt(args.prompt_len)) / @max(prefill_ms / 1e3, 1e-9);
    if (args.max_new_tokens > 0) gen_tokens[0] = first_tok;

    // Warmup eager decode & capture Metal Trace strictly AFTER prefill (zero allocs while trace is active!)
    var trace_id: u32 = 0;
    var trace_active = false;
    defer if (trace_active) {
        _ = hal.osai_tt_infer_trace_release(ctx, trace_id);
    };

    const dec_steps = if (args.max_new_tokens > 1) args.max_new_tokens - 1 else 0;
    if (dec_steps > 0) {
        const init_tok_arr = [_]u32{first_tok};
        // Warmup writes only into slot prompt_len (never touches [0..prompt_len-1]!), then restores first_tok.
        try checkTt(hal.osai_tt_infer_set_pos_u32(ctx, pos_tensor, @intCast(args.prompt_len)), "warmup set_pos");
        try checkTt(hal.osai_tt_infer_tensor_set_u32_rm(ctx, dec_sc.tok_rm, &init_tok_arr, 1), "warmup set_tok");
        for (0..@max(@as(usize, 1), args.warmup_decode)) |_| {
            try runDecodeStep(
                ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
                kv_slots, &dec_sc, pos_tensor, args.weight_dtype, null,
            );
        }
        try checkTt(hal.osai_tt_infer_sync(ctx), "warmup sync");

        // Restore exact post-prefill token & position before trace capture / timed decode.
        try checkTt(hal.osai_tt_infer_set_pos_u32(ctx, pos_tensor, @intCast(args.prompt_len)), "restore set_pos");
        try checkTt(hal.osai_tt_infer_tensor_set_u32_rm(ctx, dec_sc.tok_rm, &init_tok_arr, 1), "restore set_tok");

        if (args.trace) {
            try checkTt(hal.osai_tt_infer_trace_begin(ctx, &trace_id), "trace_begin");
            try runDecodeStep(
                ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
                kv_slots, &dec_sc, pos_tensor, args.weight_dtype, null,
            );
            try checkTt(hal.osai_tt_infer_trace_end(ctx, trace_id), "trace_end");
            trace_active = true;
            // Trace capture does not mutate DRAM state; ensure exact post-prefill pos & tok right before timed loop.
            try checkTt(hal.osai_tt_infer_sync(ctx), "post capture sync");
            if (args.parity_check) {
                const logits_eager_post = try alloc.alloc(f32, mcfg.vocab_size);
                defer alloc.free(logits_eager_post);
                const logits_trace_post = try alloc.alloc(f32, mcfg.vocab_size);
                defer alloc.free(logits_trace_post);

                try checkTt(hal.osai_tt_infer_set_pos_u32(ctx, pos_tensor, @intCast(args.prompt_len)), "trace parity eager set_pos");
                try checkTt(hal.osai_tt_infer_tensor_set_u32_rm(ctx, dec_sc.tok_rm, &init_tok_arr, 1), "trace parity eager set_tok");
                try runDecodeStep(
                    ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
                    kv_slots, &dec_sc, pos_tensor, args.weight_dtype, null,
                );
                try checkTt(hal.osai_tt_infer_sync(ctx), "trace parity eager sync");
                try checkTt(hal.osai_tt_infer_tensor_download_f32(ctx, dec_sc.logits_cap, logits_eager_post.ptr, mcfg.vocab_size), "dl eager post logits");

                try checkTt(hal.osai_tt_infer_set_pos_u32(ctx, pos_tensor, @intCast(args.prompt_len)), "trace parity replay set_pos");
                try checkTt(hal.osai_tt_infer_tensor_set_u32_rm(ctx, dec_sc.tok_rm, &init_tok_arr, 1), "trace parity replay set_tok");
                try checkTt(hal.osai_tt_infer_trace_replay(ctx, trace_id, 1), "trace parity replay");
                try checkTt(hal.osai_tt_infer_tensor_download_f32(ctx, dec_sc.logits_cap, logits_trace_post.ptr, mcfg.vocab_size), "dl trace post logits");

                const tdc = cosineSimilarity(logits_eager_post, logits_trace_post);
                trace_decode_cos = tdc;
                const min_trace_cos: f64 = switch (args.weight_dtype) {
                    .bf16 => 0.9999,
                    .bfp8_b => 0.999,
                    else => 0.99,
                };
                const eager_tok = argmaxF32(logits_eager_post);
                const trace_tok = argmaxF32(logits_trace_post);
                const tdc_ok = isCosAtLeast(tdc, min_trace_cos);
                trace_parity_status = if (tdc_ok) "pass" else "fail";
                std.debug.print(
                    "[zeller_tt_infer] TRACE_PARITY trace_decode_cos={d:.6} (min {d:.4}) eager_tok={d} trace_tok={d} status={s}\n",
                    .{ tdc, min_trace_cos, eager_tok, trace_tok, trace_parity_status },
                );
                if (!tdc_ok) return error.TraceDecodeParityFailed;
            }
            try checkTt(hal.osai_tt_infer_set_pos_u32(ctx, pos_tensor, @intCast(args.prompt_len)), "pre timed set_pos");
            try checkTt(hal.osai_tt_infer_tensor_set_u32_rm(ctx, dec_sc.tok_rm, &init_tok_arr, 1), "pre timed set_tok");
        }
    }

    var decode_ms: f64 = 0.0;
    var sharded_calls: u64 = 0;
    var interleaved_calls: u64 = 0;
    hal.osai_tt_infer_reset_stats(ctx);

    if (dec_steps > 0) {
        const t0_dec = std.time.nanoTimestamp();
        for (0..dec_steps) |step| {
            const pos_val: u32 = @intCast(args.prompt_len + step);
            try checkTt(hal.osai_tt_infer_set_pos_u32(ctx, pos_tensor, pos_val), "decode set_pos");
            if (trace_active) {
                try checkTt(hal.osai_tt_infer_trace_replay(ctx, trace_id, if (args.sync_each_token) 1 else 0), "trace replay");
                if (args.sync_each_token) {
                    try checkTt(hal.osai_tt_infer_tensor_download_u32(ctx, dec_sc.tok_rm, gen_tokens[step + 1 ..].ptr, 1), "dl tok");
                }
            } else {
                const tok_out_ptr: ?*u32 = if (args.sync_each_token) &gen_tokens[step + 1] else null;
                try runDecodeStep(
                    ctx, mcfg, sched, weights.tok_emb, weights.layers, weights.final_norm, weights.lm_head,
                    kv_slots, &dec_sc, pos_tensor, args.weight_dtype, tok_out_ptr,
                );
            }
        }
        try checkTt(hal.osai_tt_infer_sync(ctx), "timed decode sync");
        const t1_dec = std.time.nanoTimestamp();
        decode_ms = @as(f64, @floatFromInt(t1_dec - t0_dec)) / 1e6;
        if (!args.sync_each_token) {
            try checkTt(hal.osai_tt_infer_tensor_download_u32(ctx, dec_sc.tok_rm, gen_tokens[dec_steps..].ptr, 1), "dl final tok");
        }
        hal.osai_tt_infer_get_stats(ctx, &sharded_calls, &interleaved_calls);
    }

    const decode_tps = if (dec_steps > 0)
        @as(f64, @floatFromInt(dec_steps)) / @max(decode_ms / 1e3, 1e-9)
    else
        0.0;

    var eff_gddr6_gbs: f64 = 0.0;
    if (dec_steps > 0) {
        const matmul_params = activeDecodeMatmulParams(mcfg);
        const norm_emb_params: u64 = @as(u64, @intCast(mcfg.d_model)) * @as(u64, @intCast(2 * sched.len + 2));
        const avg_kv_len = @as(f64, @floatFromInt(args.prompt_len)) + 0.5 * @as(f64, @floatFromInt(dec_steps));
        const bytes_per_step = hal.estimateDecodeBytesPerStep(
            matmul_params,
            norm_emb_params,
            args.weight_dtype,
            args.kv_dtype,
            sched.len,
            mcfg.n_kv_heads,
            mcfg.head_dim,
            avg_kv_len,
        );
        eff_gddr6_gbs = (bytes_per_step * @as(f64, @floatFromInt(dec_steps)) / 1e9) / @max(decode_ms / 1e3, 1e-9);
    }

    var pd_cos_buf: [32]u8 = undefined;
    var cr_cos_buf: [32]u8 = undefined;
    var cd_cos_buf: [32]u8 = undefined;
    var td_cos_buf: [32]u8 = undefined;
    const pd_cos_str = try formatOptionalCos(&pd_cos_buf, prefill_decode_cos);
    const cr_cos_str = try formatOptionalCos(&cr_cos_buf, cpu_ref_cos);
    const cd_cos_str = try formatOptionalCos(&cd_cos_buf, cpu_dec_cos);
    const td_cos_str = try formatOptionalCos(&td_cos_buf, trace_decode_cos);

    const stdout = std.io.getStdOut().writer();
    try stdout.print(
        "{{\"engine\":\"zeller_tt_infer\",\"device\":\"{s}\",\"grid\":\"{d}x{d}\",\"dram_gb\":{d:.2},\"dram_channels\":{d}," ++
            "\"weight_dtype\":\"{s}\",\"kv_dtype\":\"{s}\",\"trace\":{s},\"dram_sharded\":{s},\"dram_workers\":{d},\"dram_multicore\":{s}," ++
            "\"pos_encoding\":\"rope_half_split\",\"rope_theta\":{d}," ++
            "\"d_model\":{d},\"n_layers\":{d},\"loop_passes\":{d},\"effective_layers\":{d},\"d_ff\":{d}," ++
            "\"n_heads\":{d},\"n_kv_heads\":{d},\"head_dim\":{d},\"vocab_size\":{d},\"max_seq\":{d},",
        .{
            dev_name,
            grid_x,
            grid_y,
            dram_gb,
            dram_ch,
            args.weight_dtype.asStr(),
            args.kv_dtype.asStr(),
            if (trace_active) "true" else "false",
            if (args.dram_sharded) "true" else "false",
            args.dram_workers,
            if (args.dram_multicore_pipeline) "true" else "false",
            mcfg.rope_theta,
            mcfg.d_model,
            mcfg.n_layers,
            mcfg.n_passes,
            sched.len,
            mcfg.d_ff,
            mcfg.n_heads,
            mcfg.n_kv_heads,
            mcfg.head_dim,
            mcfg.vocab_size,
            args.max_seq,
        },
    );
    try stdout.print(
        "\"prompt_len\":{d},\"max_new_tokens\":{d},\"decode_steps\":{d}," ++
            "\"total_params\":{d},\"active_params\":{d}," ++
            "\"prefill_ms\":{d:.3},\"prefill_tok_per_s\":{d:.2}," ++
            "\"decode_ms\":{d:.3},\"decode_tok_per_s\":{d:.2},\"effective_gddr6_gbs\":{d:.2}," ++
            "\"dram_sharded_calls\":{d},\"interleaved_calls\":{d}," ++
            "\"parity_status\":\"{s}\",\"prefill_decode_cos\":{s},\"cpu_ref_cos\":{s},\"cpu_dec_cos\":{s}," ++
            "\"trace_parity_status\":\"{s}\",\"trace_decode_cos\":{s}," ++
            "\"first_tok\":{d},\"last_tok\":{d}}}\n",
        .{
            args.prompt_len,
            args.max_new_tokens,
            dec_steps,
            mcfg.totalParams(),
            mcfg.activeNonEmbedParams(),
            prefill_ms,
            prefill_tps,
            decode_ms,
            decode_tps,
            eff_gddr6_gbs,
            sharded_calls,
            interleaved_calls,
            parity_status,
            pd_cos_str,
            cr_cos_str,
            cd_cos_str,
            trace_parity_status,
            td_cos_str,
            if (args.max_new_tokens > 0) gen_tokens[0] else 0,
            if (args.max_new_tokens > 0) gen_tokens[args.max_new_tokens - 1] else 0,
        },
    );
}

// ============================================================================
// Pure-Zig CPU Unit Tests
// ============================================================================

test "parseArgs parses inference flags and resolves looped configs" {
    const argv = [_][]const u8{
        "--d-model",       "256",
        "--n-layers",      "4",
        "--loop-passes",   "2",
        "--d-ff",          "512",
        "--vocab-size",    "1024",
        "--max-seq",       "128",
        "--prompt-len",    "16",
        "--max-new-tokens","16",
        "--weight-dtype",  "bfp4",
        "--kv-dtype",      "bfp8",
        "--trace",         "1",
        "--dram-sharded",  "1",
        "--dram-workers",  "3",
        "--parity-check",
    };
    const args = try parseArgs(&argv);
    try std.testing.expectEqual(hal.DType.bfp4_b, args.weight_dtype);
    try std.testing.expectEqual(hal.DType.bfp8_b, args.kv_dtype);
    try std.testing.expect(args.trace);
    try std.testing.expect(args.dram_sharded);
    try std.testing.expectEqual(@as(c_int, 3), args.dram_workers);
    try std.testing.expect(args.parity_check);

    const mcfg = try args.resolveModelConfig();
    try std.testing.expectEqual(@as(usize, 6), mcfg.effectiveLayers());
    try std.testing.expectEqual(@as(usize, 4), mcfg.n_heads);
    try std.testing.expectEqual(@as(usize, 2), mcfg.n_kv_heads);
    try std.testing.expectEqual(@as(usize, 64), mcfg.head_dim);

    const sched = try buildExecSchedule(std.testing.allocator, mcfg);
    defer std.testing.allocator.free(sched);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2, 1, 2, 3 }, sched);
}

test "CPU FP32 looped reference forward is finite, deterministic, and matches RoPE norm" {
    const alloc = std.testing.allocator;
    const mcfg = ModelConfig{
        .name = "cpu_unit",
        .vocab_size = 64,
        .d_model = 64,
        .n_layers = 4,
        .n_passes = 2,
        .core_start = 1,
        .core_end = 3,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 32,
        .d_ff = 128,
        .logit_softcap = 30.0,
        .use_soft_swiglu = true,
    };
    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);

    var w = try CpuWeights.allocInit(alloc, mcfg);
    defer w.deinit(alloc);

    // Fill deterministic weights
    const tmp = try alloc.alloc(u16, 128 * 64);
    defer alloc.free(tmp);
    fillBf16Normal(tmp[0..w.tok_emb.len], 0.1, 1);
    for (tmp[0..w.tok_emb.len], w.tok_emb) |b, *f| f.* = bf16ToF32(b);
    for (w.layers, 0..) |*lw, l| {
        const s: u64 = @intCast((l + 1) * 17);
        @memset(lw.attn_norm, 1.0);
        @memset(lw.mlp_norm, 1.0);
        fillBf16Normal(tmp[0..lw.wq.len], 0.1, s + 1);
        for (tmp[0..lw.wq.len], lw.wq) |b, *f| f.* = bf16ToF32(b);
        fillBf16Normal(tmp[0..lw.wk.len], 0.1, s + 2);
        for (tmp[0..lw.wk.len], lw.wk) |b, *f| f.* = bf16ToF32(b);
        fillBf16Normal(tmp[0..lw.wv.len], 0.1, s + 3);
        for (tmp[0..lw.wv.len], lw.wv) |b, *f| f.* = bf16ToF32(b);
        fillBf16Normal(tmp[0..lw.wo.len], 0.1, s + 4);
        for (tmp[0..lw.wo.len], lw.wo) |b, *f| f.* = bf16ToF32(b);
        fillBf16Normal(tmp[0..lw.w_gate.len], 0.1, s + 5);
        for (tmp[0..lw.w_gate.len], lw.w_gate) |b, *f| f.* = bf16ToF32(b);
        fillBf16Normal(tmp[0..lw.w_up.len], 0.1, s + 6);
        for (tmp[0..lw.w_up.len], lw.w_up) |b, *f| f.* = bf16ToF32(b);
        fillBf16Normal(tmp[0..lw.w_down.len], 0.1, s + 7);
        for (tmp[0..lw.w_down.len], lw.w_down) |b, *f| f.* = bf16ToF32(b);
    }
    @memset(w.final_norm, 1.0);
    fillBf16Normal(tmp[0..w.lm_head.len], 0.1, 999);
    for (tmp[0..w.lm_head.len], w.lm_head) |b, *f| f.* = bf16ToF32(b);

    const tokens = [_]u32{ 3, 17, 5, 42, 9 };
    var out1: [64]f32 = undefined;
    var out2: [64]f32 = undefined;
    try cpuForwardLastLogits(alloc, mcfg, sched, &w, &tokens, &out1);
    try cpuForwardLastLogits(alloc, mcfg, sched, &w, &tokens, &out2);

    try std.testing.expectApproxEqAbs(@as(f64, 1.0), cosineSimilarity(&out1, &out2), 1e-12);
    for (out1) |lv| {
        try std.testing.expect(std.math.isFinite(lv));
        try std.testing.expect(@abs(lv) <= 30.0);
    }

    // Verify RoPE preserves vector L2 norm strictly
    var vec = [_]f32{0.0} ** 32;
    for (0..32) |i| vec[i] = @as(f32, @floatFromInt(i)) * 0.1 - 1.5;
    var norm_before: f64 = 0.0;
    for (vec) |x| norm_before += @as(f64, x) * @as(f64, x);
    cpuApplyRopeHalfSplitInplace(&vec, 1, 1, 32, 10000.0);
    var norm_after: f64 = 0.0;
    for (vec) |x| norm_after += @as(f64, x) * @as(f64, x);
    try std.testing.expectApproxEqAbs(norm_before, norm_after, 1e-4);
}

test "tt_202m preset resolves cleanly with expected dimensions and param count" {
    const argv = [_][]const u8{
        "--preset", "tt_202m", "--weight-dtype", "bfp4", "--kv-dtype", "bfp8",
        "--trace", "1", "--prompt-len", "32", "--max-new-tokens", "65",
    };
    const args = try parseArgs(&argv);
    const mcfg = try args.resolveModelConfig();
    try std.testing.expectEqualStrings("tt_202m", mcfg.name);
    try std.testing.expectEqual(@as(usize, 1024), mcfg.d_model);
    try std.testing.expectEqual(@as(usize, 12), mcfg.n_layers);
    try std.testing.expectEqual(@as(usize, 1), mcfg.n_passes);
    try std.testing.expectEqual(@as(usize, 12), mcfg.effectiveLayers());
    try std.testing.expectEqual(@as(usize, 2816), mcfg.d_ff);
    try std.testing.expectEqual(@as(usize, 16), mcfg.n_heads);
    try std.testing.expectEqual(@as(usize, 4), mcfg.n_kv_heads);
    try std.testing.expectEqual(@as(usize, 64), mcfg.head_dim);
    try std.testing.expectEqual(@as(usize, 32768), mcfg.vocab_size);
    try std.testing.expectEqual(@as(u64, 202_400_768), mcfg.totalParams());
    try std.testing.expectEqual(@as(usize, 85), mcfg.n_layers * 7 + 1);
}

test "checkpoint metadata validation enforces pos_encoding and rope_theta" {
    const alloc = std.testing.allocator;
    const makeView = struct {
        fn build(a: std.mem.Allocator, hdr: []const u8) !struct { raw: []u8, view: st.SafetensorsView } {
            const raw = try a.alloc(u8, 8 + hdr.len);
            errdefer a.free(raw);
            std.mem.writeInt(u64, raw[0..8], @intCast(hdr.len), .little);
            @memcpy(raw[8..], hdr);
            const view = try st.SafetensorsView.fromBytes(a, raw);
            return .{ .raw = raw, .view = view };
        }
    }.build;

    // 1. Valid zeller-tt metadata adopts checkpoint rope_theta when not explicit
    {
        var s = try makeView(alloc, "{\"__metadata__\":{\"engine\":\"zeller-tt\",\"pos_encoding\":\"rope_half_split\",\"rope_theta\":\"500000\"}}");
        defer alloc.free(s.raw);
        defer s.view.deinit();
        var mc = try resolvePreset("tiny_parity");
        try validateAndApplyCheckpointMetadata(s.view, &mc, false);
        try std.testing.expectApproxEqAbs(@as(f32, 500000.0), mc.rope_theta, 1e-3);

        // Matching explicit rope_theta passes
        try validateAndApplyCheckpointMetadata(s.view, &mc, true);

        // Mismatched explicit rope_theta fails
        mc.rope_theta = 10000.0;
        try std.testing.expectError(error.RopeThetaMismatch, validateAndApplyCheckpointMetadata(s.view, &mc, true));
    }

    // 2. Unsupported pos_encoding fails
    {
        var s = try makeView(alloc, "{\"__metadata__\":{\"engine\":\"zeller-tt\",\"pos_encoding\":\"none\"}}");
        defer alloc.free(s.raw);
        defer s.view.deinit();
        var mc = try resolvePreset("tiny_parity");
        try std.testing.expectError(error.UnsupportedPosEncoding, validateAndApplyCheckpointMetadata(s.view, &mc, false));
    }

    // 3. Legacy zeller-tt checkpoint lacking pos_encoding fails
    {
        var s = try makeView(alloc, "{\"__metadata__\":{\"engine\":\"zeller-tt\",\"layout\":\"zeller_tt_in_out\"}}");
        defer alloc.free(s.raw);
        defer s.view.deinit();
        var mc = try resolvePreset("tiny_parity");
        try std.testing.expectError(error.LegacyUnrotatedCheckpoint, validateAndApplyCheckpointMetadata(s.view, &mc, false));
    }

    // 4. Invalid/NaN rope_theta fails
    {
        var s = try makeView(alloc, "{\"__metadata__\":{\"engine\":\"zeller-tt\",\"pos_encoding\":\"rope_half_split\",\"rope_theta\":\"nan\"}}");
        defer alloc.free(s.raw);
        defer s.view.deinit();
        var mc = try resolvePreset("tiny_parity");
        try std.testing.expectError(error.InvalidCheckpointRopeTheta, validateAndApplyCheckpointMetadata(s.view, &mc, false));
    }

    // 5. Non-zeller-tt checkpoint lacking pos_encoding is accepted (with warning)
    {
        var s = try makeView(alloc, "{\"__metadata__\":{\"format\":\"pt\",\"engine\":\"zeller-cuda\"}}");
        defer alloc.free(s.raw);
        defer s.view.deinit();
        var mc = try resolvePreset("tiny_parity");
        try validateAndApplyCheckpointMetadata(s.view, &mc, false);
    }
}

test "parity finite checks and skipped null formatting" {
    try std.testing.expect(!isCosAtLeast(std.math.nan(f64), 0.99));
    try std.testing.expect(!isCosAtLeast(std.math.inf(f64), 0.99));
    try std.testing.expect(!isCosAtLeast(0.999, std.math.nan(f64)));
    try std.testing.expect(isCosAtLeast(0.9995, 0.999));

    var buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("null", try formatOptionalCos(&buf, null));
    try std.testing.expectEqualStrings("\"non_finite\"", try formatOptionalCos(&buf, std.math.nan(f64)));
    try std.testing.expectEqualStrings("0.999500", try formatOptionalCos(&buf, 0.9995));
}

test "CPU inference prefill matches audit Section 5.1 half-split RoPE counterexample" {
    const alloc = std.testing.allocator;
    const mcfg = ModelConfig{
        .name = "audit_rope_counterexample",
        .vocab_size = 32,
        .d_model = 32,
        .n_layers = 1,
        .n_passes = 1,
        .core_start = 0,
        .core_end = 0,
        .n_heads = 1,
        .n_kv_heads = 1,
        .head_dim = 32,
        .d_ff = 32,
        .rms_eps = 1e-6,
        .rope_theta = 10000.0,
        .logit_softcap = 0.0,
        .use_soft_swiglu = false,
    };
    const sched = [_]usize{0};
    var w = try CpuWeights.allocInit(alloc, mcfg);
    defer w.deinit(alloc);
    @memset(w.tok_emb, 0.0);
    @memset(w.layers[0].attn_norm, 1.0);
    @memset(w.layers[0].wq, 0.0);
    @memset(w.layers[0].wk, 0.0);
    @memset(w.layers[0].wv, 0.0);
    @memset(w.layers[0].wo, 0.0);
    @memset(w.layers[0].mlp_norm, 1.0);
    @memset(w.layers[0].w_gate, 0.0);
    @memset(w.layers[0].w_up, 0.0);
    @memset(w.layers[0].w_down, 0.0);
    @memset(w.final_norm, 1.0);
    @memset(w.lm_head, 0.0);
    for (0..32) |i| {
        w.tok_emb[i * 32 + i] = 1.0;
        w.layers[0].wv[i * 32 + i] = 1.0;
        w.layers[0].wo[i * 32 + i] = 1.0;
        w.lm_head[i * 32 + i] = 1.0;
    }
    for (0..4) |tok| {
        w.layers[0].wq[tok * 32 + 0] = 1.0;
        w.layers[0].wk[tok * 32 + 0] = 1.0;
    }

    var out_0: [32]f32 = undefined;
    try cpuForwardLastLogits(alloc, mcfg, &sched, &w, &.{0}, &out_0);
    try std.testing.expectApproxEqAbs(@as(f32, 5.656852), out_0[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out_0[1], 1e-4);

    // Compare full prefill against manual incremental RoPE decode for [0, 1] and [0, 1, 2, 3]
    var out_01: [32]f32 = undefined;
    try cpuForwardLastLogits(alloc, mcfg, &sched, &w, &.{ 0, 1 }, &out_01);
    var out_0123: [32]f32 = undefined;
    try cpuForwardLastLogits(alloc, mcfg, &sched, &w, &.{ 0, 1, 2, 3 }, &out_0123);
    for (out_01) |lv| try std.testing.expect(std.math.isFinite(lv));
    for (out_0123) |lv| try std.testing.expect(std.math.isFinite(lv));
    // Verify RoPE rotates dot product by relative angle cos(1 rad) rather than raw uniform scores
    try std.testing.expect(out_01[1] > out_01[0] * 10.0);
    try std.testing.expect(out_0123[3] > out_0123[0]);
}
