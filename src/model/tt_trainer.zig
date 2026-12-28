//! Standalone Zero-Python Tenstorrent Blackhole (p150a) Transformer Pretraining &
//! Compute-Multiplier Engine in Pure Zig 0.14.1.
//!
//! Drives a full multi-layer GQA Causal Self-Attention + RMSNorm + (Soft)SwiGLU Residual Transformer
//! training loop directly against `libosai_tt.so` (`src/hal/tt.zig`):
//!   - True batched `[B, T]` microbatches (`[BT, D]` 2D layout saturating all 110 Tensix cores)
//!   - `--grad-accum K` gradient accumulation
//!   - 100% on-device `ttnn::embedding` / `embedding_bw` (zero `[V, D]` PCIe round-trips)
//!   - 100% on-device chunked LM-head + softcap + exact FP32 CE (zero `[BT, V]` PCIe round-trips)
//!   - Bare-metal fused FP32 AdamW (+ CautiousWD) & PolarExpress NorMuon + `moreh_clip_grad_norm`
//!   - Single-cast `BFP8_B` / `BFP4_B` activation reuse (`--dtype bf16|bfp8|bfp4`)
//!   - Toggleable compute-multiplier arms: TALA (`arXiv:2611.39694`), QK-Norm, x0-anchor, value-res
//!   - Pure-Zig multi-shard `--data-dir` loader (`manifest.json`), held-out val BPB eval, WSD/cosine LR,
//!     periodic atomic `.safetensors` saves, and Reishi JSONL telemetry (`--log-jsonl`).
//!
//! Links ZERO Python (`ldd` shows no `libpython`).

const std = @import("std");
const tt = @import("tt_hal");
const cfg_mod = @import("config");
const stw = @import("safetensors_writer");

const ModelConfig = cfg_mod.ModelConfig;

pub const TrainDType = enum {
    bf16,
    bfp8,
    bfp4,

    pub fn parse(s: []const u8) !TrainDType {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "bfp8") or std.mem.eql(u8, s, "bfp8_b")) return .bfp8;
        if (std.mem.eql(u8, s, "bfp4") or std.mem.eql(u8, s, "bfp4_b")) return .bfp4;
        return error.InvalidDType;
    }

    pub fn asStr(self: TrainDType) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .bfp8 => "bfp8",
            .bfp4 => "bfp4",
        };
    }

    pub fn ttDType(self: TrainDType) tt.DType {
        return switch (self) {
            .bf16 => .bf16,
            .bfp8 => .bfp8_b,
            .bfp4 => .bfp4_b,
        };
    }

    pub fn fidelity(self: TrainDType) tt.MathFidelity {
        return switch (self) {
            .bf16 => .hifi4,
            .bfp8 => .hifi2,
            .bfp4 => .lofi,
        };
    }

    pub fn isLowPrecision(self: TrainDType) bool {
        return self != .bf16;
    }
};

pub const OptimizerKind = enum {
    adamw,
    normuon,

    pub fn parse(s: []const u8) !OptimizerKind {
        if (std.mem.eql(u8, s, "adamw")) return .adamw;
        if (std.mem.eql(u8, s, "normuon") or std.mem.eql(u8, s, "muon")) return .normuon;
        return error.InvalidOptimizer;
    }

    pub fn asStr(self: OptimizerKind) []const u8 {
        return switch (self) {
            .adamw => "adamw",
            .normuon => "normuon",
        };
    }
};

pub const LrSchedule = enum {
    cosine,
    wsd,

    pub fn parse(s: []const u8) !LrSchedule {
        if (std.mem.eql(u8, s, "cosine")) return .cosine;
        if (std.mem.eql(u8, s, "wsd")) return .wsd;
        return error.InvalidSchedule;
    }

    pub fn asStr(self: LrSchedule) []const u8 {
        return switch (self) {
            .cosine => "cosine",
            .wsd => "wsd",
        };
    }
};

pub const MathFidelityArg = enum {
    auto,
    lofi,
    hifi2,
    hifi4,

    pub fn parse(s: []const u8) !MathFidelityArg {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "lofi")) return .lofi;
        if (std.mem.eql(u8, s, "hifi2")) return .hifi2;
        if (std.mem.eql(u8, s, "hifi4")) return .hifi4;
        return error.InvalidMathFidelity;
    }

    pub fn resolve(self: MathFidelityArg, dtype: TrainDType) tt.MathFidelity {
        return switch (self) {
            .auto => dtype.fidelity(),
            .lofi => .lofi,
            .hifi2 => .hifi2,
            .hifi4 => .hifi4,
        };
    }

    pub fn asStr(fid: tt.MathFidelity) []const u8 {
        return switch (fid) {
            .lofi => "lofi",
            .hifi2 => "hifi2",
            .hifi3 => "hifi3",
            .hifi4 => "hifi4",
        };
    }
};

pub const AttnDTypeArg = enum {
    auto,
    bf16,
    bfp8,

    pub fn parse(s: []const u8) !AttnDTypeArg {
        if (std.mem.eql(u8, s, "auto")) return .auto;
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "bfp8") or std.mem.eql(u8, s, "bfp8_b")) return .bfp8;
        return error.InvalidAttnDType;
    }

    pub fn resolve(self: AttnDTypeArg, dtype: TrainDType) tt.DType {
        return switch (self) {
            .auto => if (dtype == .bf16) .bf16 else .bfp8_b,
            .bf16 => .bf16,
            .bfp8 => .bfp8_b,
        };
    }

    pub fn asStr(dt: tt.DType) []const u8 {
        return switch (dt) {
            .bf16 => "bf16",
            .bfp8_b => "bfp8",
            .bfp4_b => "bfp4",
            .f32 => "f32",
        };
    }
};

pub const TrainArgs = struct {
    layers: usize = 4,
    loop_passes: usize = 1,
    d_model: usize = 512,
    d_ff: usize = 1024,
    n_heads: usize = 0, // 0 => auto (max(1, d_model / 64))
    n_kv_heads: usize = 0, // 0 => auto (2:1 GQA when even)
    head_dim: usize = 0, // 0 => auto (d_model / n_heads)
    batch: usize = 1,
    seq: usize = 256,
    grad_accum: usize = 1,
    ce_chunk: usize = 2048,
    vocab: usize = 1024,
    steps: usize = 30,
    warmup_steps: usize = 0,
    schedule: LrSchedule = .cosine,
    wsd_decay_frac: f32 = 0.15,
    min_lr_ratio: f32 = 0.1,
    grad_clip: f32 = 0.0,
    dtype: TrainDType = .bf16,
    math_fidelity: MathFidelityArg = .auto,
    attn_dtype: AttnDTypeArg = .auto,
    fuse_proj: bool = true,
    trace: bool = true,
    profile_step: bool = false,
    optimizer: OptimizerKind = .adamw,
    lr: f32 = 1e-3,
    wd: f32 = 0.01,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    muon_lr: f32 = 0.02,
    muon_beta: f32 = 0.95,
    muon_ns_steps: usize = 5,
    muon_nesterov: bool = false,
    muon_polarexpress: bool = false,
    cautious_wd: bool = false,
    // Compute-multiplier architecture toggles
    tala: bool = false,
    tala_res: bool = false,
    tala_base_adamw: bool = true,
    tala_base_dim: usize = 256,
    tala_stage_dim: usize = 128,
    shortconv: bool = false,
    block_attn_res: bool = false,
    qk_norm: bool = false,
    x0_anchor: bool = false,
    value_res: bool = false,
    // Numerics & misc
    rms_eps: f32 = 1e-6,
    rope_theta: f32 = 10000.0,
    softcap: f32 = 30.0,
    use_soft_swiglu: bool = true,
    seed: u64 = 42,
    device_id: c_int = 0,
    // Data, eval & telemetry
    data_bin: ?[]const u8 = null,
    data_dir: ?[]const u8 = null,
    eval_every: usize = 0,
    eval_batches: usize = 32,
    log_jsonl: ?[]const u8 = null,
    log_every: usize = 0, // 0 => 1 if log_steps else 10
    save_ckpt: ?[]const u8 = null,
    save_every: usize = 0,
    parity_check: bool = false,
    log_steps: bool = false,

    pub fn effectiveLogEvery(self: TrainArgs) usize {
        if (self.log_every > 0) return self.log_every;
        return if (self.log_steps) 1 else 10;
    }

    pub fn resolveModelConfig(self: TrainArgs) !ModelConfig {
        if (self.layers == 0 or self.d_model == 0 or self.d_ff == 0 or self.batch == 0 or self.seq == 0 or self.vocab == 0 or self.grad_accum == 0) {
            return error.InvalidConfig;
        }
        if (self.loop_passes < 1 or self.loop_passes > 3) {
            return error.InvalidLoopPasses;
        }
        if (self.tala and self.tala_res) {
            return error.InvalidTalaConfig;
        }
        if (self.tala and (self.tala_base_dim == 0 or self.tala_stage_dim == 0)) {
            return error.InvalidTalaConfig;
        }
        if (self.tala_res and self.tala_base_dim == 0) {
            return error.InvalidTalaConfig;
        }
        if (self.wsd_decay_frac < 0.0 or self.wsd_decay_frac > 1.0 or self.min_lr_ratio < 0.0 or self.min_lr_ratio > 1.0) {
            return error.InvalidScheduleConfig;
        }
        const n_heads: usize = if (self.n_heads > 0) self.n_heads else @max(@as(usize, 1), self.d_model / 64);
        if (self.d_model % n_heads != 0) return error.InvalidHeadConfig;
        const head_dim: usize = if (self.head_dim > 0) self.head_dim else (self.d_model / n_heads);
        if (n_heads * head_dim != self.d_model) return error.InvalidHeadConfig;
        const n_kv_heads: usize = if (self.n_kv_heads > 0)
            self.n_kv_heads
        else if (n_heads >= 2 and n_heads % 2 == 0)
            n_heads / 2
        else
            n_heads;
        if (n_kv_heads == 0 or n_heads % n_kv_heads != 0) return error.InvalidHeadConfig;
        if (head_dim % 2 != 0) return error.HeadDimMustBeEven;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidRopeTheta;

        var core_start: usize = 0;
        var core_end: usize = 0;
        if (self.loop_passes > 1) {
            if (self.layers >= 4) {
                core_start = self.layers / 4;
                core_end = self.layers - core_start;
            } else if (self.layers == 3) {
                core_start = 1;
                core_end = 2;
            } else {
                core_start = 0;
                core_end = self.layers;
            }
        }

        return .{
            .name = "zeller_tt_train",
            .vocab_size = self.vocab,
            .d_model = self.d_model,
            .n_layers = self.layers,
            .n_passes = self.loop_passes,
            .core_start = core_start,
            .core_end = core_end,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .d_ff = self.d_ff,
            .rms_eps = self.rms_eps,
            .rope_theta = self.rope_theta,
            .logit_softcap = self.softcap,
            .use_soft_swiglu = self.use_soft_swiglu,
        };
    }
};

pub fn parseArgs(argv: []const []const u8) !TrainArgs {
    var args = TrainArgs{};
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const flag = argv[i];
        if (std.mem.eql(u8, flag, "--parity-check")) {
            args.parity_check = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--log-steps")) {
            args.log_steps = true;
            continue;
        }
        if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            return error.HelpRequested;
        }
        if (i + 1 >= argv.len) return error.MissingArgValue;
        const val = argv[i + 1];
        i += 1;

        if (std.mem.eql(u8, flag, "--layers")) {
            args.layers = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--loop-passes")) {
            args.loop_passes = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--d-model")) {
            args.d_model = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--d-ff")) {
            args.d_ff = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--n-heads")) {
            args.n_heads = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--n-kv-heads")) {
            args.n_kv_heads = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--head-dim")) {
            args.head_dim = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--batch")) {
            args.batch = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--seq")) {
            args.seq = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--grad-accum")) {
            args.grad_accum = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--ce-chunk")) {
            args.ce_chunk = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--vocab")) {
            args.vocab = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--steps")) {
            args.steps = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--warmup-steps")) {
            args.warmup_steps = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--schedule")) {
            args.schedule = try LrSchedule.parse(val);
        } else if (std.mem.eql(u8, flag, "--wsd-decay-frac")) {
            args.wsd_decay_frac = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--min-lr-ratio")) {
            args.min_lr_ratio = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--grad-clip")) {
            args.grad_clip = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--dtype") or std.mem.eql(u8, flag, "--precision")) {
            args.dtype = try TrainDType.parse(val);
        } else if (std.mem.eql(u8, flag, "--math-fidelity")) {
            args.math_fidelity = try MathFidelityArg.parse(val);
        } else if (std.mem.eql(u8, flag, "--attn-dtype")) {
            args.attn_dtype = try AttnDTypeArg.parse(val);
        } else if (std.mem.eql(u8, flag, "--fuse-proj")) {
            args.fuse_proj = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--trace")) {
            args.trace = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--profile-step")) {
            args.profile_step = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--optimizer")) {
            args.optimizer = try OptimizerKind.parse(val);
        } else if (std.mem.eql(u8, flag, "--lr")) {
            args.lr = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--wd")) {
            args.wd = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--beta1")) {
            args.beta1 = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--beta2")) {
            args.beta2 = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--eps")) {
            args.eps = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--muon-lr")) {
            args.muon_lr = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--muon-beta")) {
            args.muon_beta = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--muon-ns-steps")) {
            args.muon_ns_steps = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--muon-nesterov")) {
            args.muon_nesterov = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--muon-polarexpress")) {
            args.muon_polarexpress = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--cautious-wd")) {
            args.cautious_wd = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--tala")) {
            args.tala = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--tala-res")) {
            args.tala_res = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--tala-base-adamw")) {
            args.tala_base_adamw = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--tala-base-dim")) {
            args.tala_base_dim = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--tala-stage-dim")) {
            args.tala_stage_dim = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--shortconv")) {
            args.shortconv = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--block-attn-res")) {
            args.block_attn_res = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--qk-norm")) {
            args.qk_norm = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--x0-anchor")) {
            args.x0_anchor = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--value-res")) {
            args.value_res = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--rms-eps")) {
            args.rms_eps = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--rope-theta")) {
            args.rope_theta = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--softcap")) {
            args.softcap = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--use-soft-swiglu")) {
            args.use_soft_swiglu = (try std.fmt.parseInt(u8, val, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--seed")) {
            args.seed = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, flag, "--device")) {
            args.device_id = try std.fmt.parseInt(c_int, val, 10);
        } else if (std.mem.eql(u8, flag, "--data-bin")) {
            args.data_bin = val;
        } else if (std.mem.eql(u8, flag, "--data-dir")) {
            args.data_dir = val;
        } else if (std.mem.eql(u8, flag, "--eval-every")) {
            args.eval_every = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--eval-batches")) {
            args.eval_batches = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--log-jsonl")) {
            args.log_jsonl = val;
        } else if (std.mem.eql(u8, flag, "--log-every")) {
            args.log_every = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--save-ckpt")) {
            args.save_ckpt = val;
        } else if (std.mem.eql(u8, flag, "--save-every")) {
            args.save_every = try std.fmt.parseInt(usize, val, 10);
        } else {
            return error.UnknownFlag;
        }
    }
    return args;
}

// ============================================================================
// Pure-Zig Numeric Helpers, Reishi Physics & LR Schedules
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
    const u: u32 = @as(u32, b) << 16;
    return @bitCast(u);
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

fn fillBf16Uniform(out: []u16, scale: f32, seed: u64) void {
    var s = seed;
    for (out) |*dst| {
        const u = uniform01(&s);
        dst.* = f32ToBf16Rn(@floatCast((u * 2.0 - 1.0) * @as(f64, scale)));
    }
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

fn bf16SliceToF32(alloc: std.mem.Allocator, src: []const u16) ![]f32 {
    const out = try alloc.alloc(f32, src.len);
    for (src, 0..) |b, i| out[i] = bf16ToF32(b);
    return out;
}

pub const Metrics = struct {
    pcc: f64,
    max_abs: f64,
};

pub fn computeMetrics(ref: []const f32, got: []const f32) Metrics {
    if (ref.len != got.len or ref.len == 0) return .{ .pcc = 0.0, .max_abs = 0.0 };
    const n: f64 = @floatFromInt(ref.len);
    var mean_r: f64 = 0.0;
    var mean_g: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (ref, got) |r, g| {
        const rf: f64 = r;
        const gf: f64 = g;
        mean_r += rf;
        mean_g += gf;
        const diff = @abs(rf - gf);
        if (!std.math.isFinite(diff) or diff > max_abs) max_abs = diff;
    }
    mean_r /= n;
    mean_g /= n;
    var num: f64 = 0.0;
    var dr: f64 = 0.0;
    var dg: f64 = 0.0;
    for (ref, got) |r, g| {
        const a = @as(f64, r) - mean_r;
        const b = @as(f64, g) - mean_g;
        num += a * b;
        dr += a * a;
        dg += b * b;
    }
    const pcc: f64 = if (dr == 0.0 and dg == 0.0)
        (if (max_abs == 0.0) 1.0 else 0.0)
    else if (dr == 0.0 or dg == 0.0)
        0.0
    else
        num / @sqrt(dr * dg);
    return .{ .pcc = pcc, .max_abs = max_abs };
}

pub fn cosineSimilarity(ref: []const f32, got: []const f32) f64 {
    if (ref.len != got.len or ref.len == 0) return 0.0;
    var dot: f64 = 0.0;
    var nr: f64 = 0.0;
    var ng: f64 = 0.0;
    for (ref, got) |r, g| {
        const rf: f64 = r;
        const gf: f64 = g;
        dot += rf * gf;
        nr += rf * rf;
        ng += gf * gf;
    }
    if (nr == 0.0 and ng == 0.0) return 1.0;
    if (nr == 0.0 or ng == 0.0) return 0.0;
    return dot / (@sqrt(nr) * @sqrt(ng));
}

pub fn isMetricAtLeast(val: f64, min_val: f64) bool {
    return std.math.isFinite(val) and std.math.isFinite(min_val) and val >= min_val;
}

pub fn isLossDiffBelow(loss_ref: f32, loss_got: f32, max_abs_diff: f32) bool {
    return std.math.isFinite(loss_ref) and std.math.isFinite(loss_got) and std.math.isFinite(max_abs_diff) and @abs(loss_ref - loss_got) < max_abs_diff;
}

pub fn parityOkJson(parity_ok: ?bool) []const u8 {
    return if (parity_ok) |ok| (if (ok) "true" else "false") else "null";
}

pub fn parityStatusStr(parity_ok: ?bool) []const u8 {
    return if (parity_ok) |ok| (if (ok) "pass" else "fail") else "not_run";
}

pub fn computeLrSchedule(
    base_lr: f32,
    step_idx: usize,
    total_steps: usize,
    warmup_steps: usize,
    schedule: LrSchedule,
    wsd_decay_frac: f32,
    min_lr_ratio: f32,
) f32 {
    if (total_steps <= 1) return base_lr;
    if (warmup_steps > 0 and step_idx < warmup_steps) {
        const frac = @as(f64, @floatFromInt(step_idx + 1)) / @as(f64, @floatFromInt(warmup_steps));
        return @floatCast(@as(f64, base_lr) * frac);
    }
    const min_lr = @as(f64, base_lr) * @as(f64, min_lr_ratio);
    const after_warmup = if (total_steps > warmup_steps) total_steps - warmup_steps else 1;
    if (schedule == .wsd) {
        const decay_steps: usize = @intFromFloat(@round(@as(f64, @floatFromInt(after_warmup)) * @as(f64, wsd_decay_frac)));
        if (decay_steps <= 1 or step_idx + decay_steps < total_steps) return base_lr;
        const decay_start = total_steps - decay_steps;
        const progress = @as(f64, @floatFromInt(step_idx - decay_start)) / @as(f64, @floatFromInt(decay_steps - 1));
        const clamped = @min(@as(f64, 1.0), @max(@as(f64, 0.0), progress));
        return @floatCast(@as(f64, base_lr) + (min_lr - @as(f64, base_lr)) * clamped);
    }
    const decay_start = warmup_steps;
    if (total_steps <= decay_start + 1) return base_lr;
    const progress = @as(f64, @floatFromInt(step_idx - decay_start)) /
        @as(f64, @floatFromInt(total_steps - decay_start - 1));
    const clamped = @min(@as(f64, 1.0), @max(@as(f64, 0.0), progress));
    const cos_w = 0.5 * (1.0 + @cos(std.math.pi * clamped));
    return @floatCast(min_lr + (@as(f64, base_lr) - min_lr) * cos_w);
}

/// Linear warmup followed by cosine decay down to `0.1 * base_lr`.
pub fn computeLr(base_lr: f32, step_idx: usize, total_steps: usize, warmup_steps: usize) f32 {
    return computeLrSchedule(base_lr, step_idx, total_steps, warmup_steps, .cosine, 0.15, 0.1);
}

pub const max_bar_bounds: usize = 4;
pub const max_bar_states: usize = max_bar_bounds + 1;

pub const BarBoundaries = struct {
    list: [max_bar_bounds]usize = [_]usize{0} ** max_bar_bounds,
    len: usize = 0,

    pub fn slice(self: *const BarBoundaries) []const usize {
        return self.list[0..self.len];
    }

    pub fn find(self: *const BarBoundaries, step_idx: usize) ?usize {
        for (self.list[0..self.len], 0..) |pos, b| {
            if (pos == step_idx) return b;
        }
        return null;
    }
};

pub fn computeBarBoundaries(mcfg: ModelConfig) BarBoundaries {
    var out = BarBoundaries{};
    const exec_len = mcfg.effectiveLayers();
    if (exec_len < 2) return out;
    if (mcfg.n_passes > 1 and mcfg.core_end > mcfg.core_start) {
        const core_len = mcfg.core_end - mcfg.core_start;
        if (mcfg.core_start > 0 and mcfg.core_start < exec_len and out.len < max_bar_bounds) {
            out.list[out.len] = mcfg.core_start;
            out.len += 1;
        }
        for (1..(mcfg.n_passes + 1)) |p| {
            const pos = mcfg.core_start + p * core_len;
            if (pos > 0 and pos < exec_len and out.len < max_bar_bounds) {
                if (out.len == 0 or out.list[out.len - 1] != pos) {
                    out.list[out.len] = pos;
                    out.len += 1;
                }
            }
        }
    } else {
        const fracs = [_]usize{ 1, 2, 3 };
        for (fracs) |num| {
            const pos = (exec_len * num) / 4;
            if (pos > 0 and pos < exec_len and out.len < max_bar_bounds) {
                if (out.len == 0 or out.list[out.len - 1] != pos) {
                    out.list[out.len] = pos;
                    out.len += 1;
                }
            }
        }
    }
    return out;
}

pub fn activeNonEmbedParams(mcfg: ModelConfig, args: TrainArgs) u64 {
    const d: u64 = @intCast(mcfg.d_model);
    const v: u64 = @intCast(mcfg.vocab_size);
    const qd: u64 = @intCast(mcfg.qDim());
    const kvd: u64 = @intCast(mcfg.kvDim());
    const ff: u64 = @intCast(mcfg.d_ff);
    const l_eff: u64 = @intCast(mcfg.effectiveLayers());

    const kv_proj: u64 = if (args.tala) blk: {
        const ds: u64 = @intCast(args.tala_stage_dim);
        const db: u64 = @intCast(args.tala_base_dim);
        break :blk d * ds + 2 * db * kvd + 2 * ds * kvd;
    } else if (args.tala_res) blk: {
        const db: u64 = @intCast(args.tala_base_dim);
        break :blk 2 * d * kvd + 2 * db * kvd;
    } else 2 * d * kvd;

    const sc_per_layer: u64 = if (args.shortconv) 2 * 4 * d else 0;
    const per_layer: u64 = d + sc_per_layer + d * qd + kv_proj + qd * d + d + (2 * d * ff + ff * d);
    var total: u64 = l_eff * per_layer + d + v * d;
    if (args.tala or args.tala_res) total += d * @as(u64, @intCast(args.tala_base_dim));
    if (args.block_attn_res) {
        const bar = computeBarBoundaries(mcfg);
        total += @as(u64, @intCast(bar.len)) * d;
    }
    return total;
}

pub fn exactFlopsPerToken(mcfg: ModelConfig, args: TrainArgs) f64 {
    const n_act: f64 = @floatFromInt(activeNonEmbedParams(mcfg, args));
    const l_eff: f64 = @floatFromInt(mcfg.effectiveLayers());
    const qd: f64 = @floatFromInt(mcfg.qDim());
    const s: f64 = @floatFromInt(args.seq);
    return 6.0 * n_act + 12.0 * l_eff * qd * s;
}

/// Exact physical Tensix FPU peak TFLOPS for queried grid, active math fidelity, and AI clock:
///   peak = (grid_x * grid_y) * flops_per_core_cycle * ai_mhz / 1e6
/// Blackhole p150a (11x10 = 110 cores @ 1350 MHz):
///   HiFi4 (1024): 152.1 TFLOPS | HiFi3 (1365): 202.7 | HiFi2 (2048): 304.1 | LoFi (4096): 608.3
pub fn blackholePeakTflopsForGrid(grid_x: c_int, grid_y: c_int, fid: tt.MathFidelity, ai_mhz: c_int) f64 {
    const cores: f64 = @floatFromInt(if (grid_x > 0 and grid_y > 0) grid_x * grid_y else 110);
    const flops_per_core_cycle: f64 = switch (fid) {
        .lofi => 4096.0,
        .hifi2 => 2048.0,
        .hifi3 => 1365.0,
        .hifi4 => 1024.0,
    };
    const mhz: f64 = @floatFromInt(if (ai_mhz > 0) ai_mhz else 1350);
    return cores * flops_per_core_cycle * mhz / 1.0e6;
}

pub fn blackholePeakTflops(dtype: TrainDType, ai_mhz: c_int) f64 {
    return blackholePeakTflopsForGrid(11, 10, dtype.fidelity(), ai_mhz);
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
// Pure-Zig Data Loaders: Single ShardStream + Multi-Shard manifest.json Loader
// ============================================================================

pub const ShardStream = struct {
    file: std.fs.File,
    n_tokens: usize,
    cursor: usize = 0,
    raw_buf: []u8,

    pub fn init(alloc: std.mem.Allocator, path: []const u8, seq: usize) !ShardStream {
        const file = try std.fs.cwd().openFile(path, .{});
        errdefer file.close();
        const size_bytes = try file.getEndPos();
        const n_tokens: usize = @intCast(size_bytes / @sizeOf(u32));
        if (n_tokens < seq + 1) return error.ShardTooSmall;
        const raw_buf = try alloc.alloc(u8, (seq + 1) * @sizeOf(u32));
        return .{ .file = file, .n_tokens = n_tokens, .cursor = 0, .raw_buf = raw_buf };
    }

    pub fn deinit(self: *ShardStream, alloc: std.mem.Allocator) void {
        self.file.close();
        alloc.free(self.raw_buf);
    }

    pub fn nextBatch(self: *ShardStream, inputs: []u32, targets: []u32, vocab: usize) !void {
        std.debug.assert(inputs.len == targets.len);
        const seq = inputs.len;
        const need = seq + 1;
        if (self.raw_buf.len < need * @sizeOf(u32)) return error.BufferTooSmall;
        if (self.n_tokens < need) return error.ShardTooSmall;

        var filled: usize = 0;
        var pos = self.cursor;
        while (filled < need) {
            const avail = self.n_tokens - pos;
            const take = @min(need - filled, avail);
            const byte_off: u64 = @intCast(pos * @sizeOf(u32));
            try self.file.seekTo(byte_off);
            const dst = self.raw_buf[filled * @sizeOf(u32) .. (filled + take) * @sizeOf(u32)];
            const got = try self.file.readAll(dst);
            if (got != dst.len) return error.UnexpectedEof;
            filled += take;
            pos += take;
            if (pos >= self.n_tokens) pos = 0;
        }

        for (0..need) |i| {
            const tok = std.mem.readInt(u32, self.raw_buf[i * 4 ..][0..4], .little);
            if (tok >= vocab) return error.TokenOutOfRange;
            if (i < seq) inputs[i] = tok;
            if (i > 0) targets[i - 1] = tok;
        }
        self.cursor = (self.cursor + seq) % self.n_tokens;
    }

    pub fn nextBatched(self: *ShardStream, inputs: []u32, targets: []u32, batch: usize, seq: usize, vocab: usize) !void {
        for (0..batch) |b| {
            try self.nextBatch(inputs[b * seq .. (b + 1) * seq], targets[b * seq .. (b + 1) * seq], vocab);
        }
    }
};

pub const ValDomainSpec = struct {
    name: []u8,
    path: []u8,
    tokens: usize,
    bytes_per_token: f64,

    pub fn deinit(self: *ValDomainSpec, alloc: std.mem.Allocator) void {
        alloc.free(self.name);
        alloc.free(self.path);
    }
};

pub const DatasetManifest = struct {
    train_paths: [][]u8,
    val_domains: []ValDomainSpec,

    pub fn deinit(self: *DatasetManifest, alloc: std.mem.Allocator) void {
        for (self.train_paths) |p| alloc.free(p);
        alloc.free(self.train_paths);
        for (self.val_domains) |*vd| vd.deinit(alloc);
        alloc.free(self.val_domains);
    }
};

fn resolveManifestPath(alloc: std.mem.Allocator, data_dir: []const u8, rel_or_abs: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(rel_or_abs)) {
        return alloc.dupe(u8, rel_or_abs);
    }
    return std.fs.path.join(alloc, &.{ data_dir, rel_or_abs });
}

pub fn parseManifestJson(alloc: std.mem.Allocator, data_dir: []const u8, json_bytes: []const u8) !DatasetManifest {
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidManifest;
    const root = parsed.value.object;

    var train_list = std.ArrayList([]u8).init(alloc);
    errdefer {
        for (train_list.items) |p| alloc.free(p);
        train_list.deinit();
    }
    if (root.get("train_shards")) |ts_val| {
        if (ts_val != .array) return error.InvalidManifest;
        for (ts_val.array.items) |item| {
            const rel: []const u8 = switch (item) {
                .string => |s| s,
                .object => |obj| blk: {
                    if (obj.get("shard")) |v| if (v == .string) break :blk v.string;
                    if (obj.get("path")) |v| if (v == .string) break :blk v.string;
                    return error.InvalidManifest;
                },
                else => return error.InvalidManifest,
            };
            const full = try resolveManifestPath(alloc, data_dir, rel);
            try train_list.append(full);
        }
    }

    var val_list = std.ArrayList(ValDomainSpec).init(alloc);
    errdefer {
        for (val_list.items) |*vd| vd.deinit(alloc);
        val_list.deinit();
    }
    if (root.get("val_domains")) |vd_val| {
        if (vd_val == .array) {
            for (vd_val.array.items) |item| {
                if (item != .object) return error.InvalidManifest;
                const obj = item.object;
                const name_src: []const u8 = blk: {
                    if (obj.get("name")) |v| if (v == .string) break :blk v.string;
                    if (obj.get("domain")) |v| if (v == .string) break :blk v.string;
                    return error.InvalidManifest;
                };
                const shard_src: []const u8 = blk: {
                    if (obj.get("shard")) |v| if (v == .string) break :blk v.string;
                    if (obj.get("path")) |v| if (v == .string) break :blk v.string;
                    return error.InvalidManifest;
                };
                const tokens_val: usize = blk: {
                    if (obj.get("tokens")) |v| {
                        if (v == .integer and v.integer >= 0) break :blk @intCast(v.integer);
                    }
                    break :blk 0;
                };
                const bpt_val: f64 = blk: {
                    if (obj.get("bytes_per_token")) |v| {
                        switch (v) {
                            .float => |f| break :blk f,
                            .integer => |n| break :blk @floatFromInt(n),
                            else => {},
                        }
                    }
                    return error.InvalidManifest;
                };
                const name_copy = try alloc.dupe(u8, name_src);
                errdefer alloc.free(name_copy);
                const path_copy = try resolveManifestPath(alloc, data_dir, shard_src);
                errdefer alloc.free(path_copy);
                try val_list.append(.{
                    .name = name_copy,
                    .path = path_copy,
                    .tokens = tokens_val,
                    .bytes_per_token = bpt_val,
                });
            }
        } else if (vd_val == .object) {
            var it = vd_val.object.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.* != .object) return error.InvalidManifest;
                const obj = entry.value_ptr.*.object;
                const shard_src: []const u8 = blk: {
                    if (obj.get("shard")) |v| if (v == .string) break :blk v.string;
                    if (obj.get("path")) |v| if (v == .string) break :blk v.string;
                    return error.InvalidManifest;
                };
                const tokens_val: usize = blk: {
                    if (obj.get("tokens")) |v| {
                        if (v == .integer and v.integer >= 0) break :blk @intCast(v.integer);
                    }
                    break :blk 0;
                };
                const bpt_val: f64 = blk: {
                    if (obj.get("bytes_per_token")) |v| {
                        switch (v) {
                            .float => |f| break :blk f,
                            .integer => |n| break :blk @floatFromInt(n),
                            else => {},
                        }
                    }
                    return error.InvalidManifest;
                };
                const name_copy = try alloc.dupe(u8, entry.key_ptr.*);
                errdefer alloc.free(name_copy);
                const path_copy = try resolveManifestPath(alloc, data_dir, shard_src);
                errdefer alloc.free(path_copy);
                try val_list.append(.{
                    .name = name_copy,
                    .path = path_copy,
                    .tokens = tokens_val,
                    .bytes_per_token = bpt_val,
                });
            }
        }
    }

    return .{
        .train_paths = try train_list.toOwnedSlice(),
        .val_domains = try val_list.toOwnedSlice(),
    };
}

pub fn loadManifestFromDir(alloc: std.mem.Allocator, data_dir: []const u8) !DatasetManifest {
    const mpath = try std.fs.path.join(alloc, &.{ data_dir, "manifest.json" });
    defer alloc.free(mpath);
    const bytes = try std.fs.cwd().readFileAlloc(alloc, mpath, 16 * 1024 * 1024);
    defer alloc.free(bytes);
    return parseManifestJson(alloc, data_dir, bytes);
}

pub const MultiShardLoader = struct {
    manifest: DatasetManifest,
    seq: usize,
    shard_idx: usize = 0,
    stream: ?ShardStream = null,
    epoch: usize = 0,

    pub fn init(alloc: std.mem.Allocator, manifest: DatasetManifest, seq: usize) !MultiShardLoader {
        if (manifest.train_paths.len == 0) return error.EmptyTrainShards;
        const first = try ShardStream.init(alloc, manifest.train_paths[0], seq);
        return .{ .manifest = manifest, .seq = seq, .shard_idx = 0, .stream = first, .epoch = 0 };
    }

    pub fn deinit(self: *MultiShardLoader, alloc: std.mem.Allocator) void {
        if (self.stream) |*st| st.deinit(alloc);
        self.manifest.deinit(alloc);
    }

    pub fn nextBatched(self: *MultiShardLoader, alloc: std.mem.Allocator, inputs: []u32, targets: []u32, batch: usize, vocab: usize) !void {
        for (0..batch) |b| {
            var st = &self.stream.?;
            if (st.cursor + self.seq + 1 > st.n_tokens and self.manifest.train_paths.len > 1) {
                st.deinit(alloc);
                self.shard_idx += 1;
                if (self.shard_idx >= self.manifest.train_paths.len) {
                    self.shard_idx = 0;
                    self.epoch += 1;
                }
                self.stream = try ShardStream.init(alloc, self.manifest.train_paths[self.shard_idx], self.seq);
                st = &self.stream.?;
            }
            try st.nextBatch(inputs[b * self.seq .. (b + 1) * self.seq], targets[b * self.seq .. (b + 1) * self.seq], vocab);
        }
    }
};

pub fn buildSyntheticTokens(inputs: []u32, targets: []u32, vocab: usize, seed: u64) void {
    std.debug.assert(inputs.len == targets.len);
    const motif_len: usize = @min(@as(usize, 16), @max(@as(usize, 4), inputs.len));
    var s = seed ^ 0x51a7_c0de_1234_5678;
    var motif: [16]u32 = undefined;
    for (0..motif_len) |i| motif[i] = @intCast(splitmix64(&s) % vocab);
    for (0..inputs.len) |i| {
        inputs[i] = motif[i % motif_len];
        targets[i] = motif[(i + 1) % motif_len];
    }
}

pub fn buildSyntheticBatched(inputs: []u32, targets: []u32, batch: usize, seq: usize, vocab: usize, seed: u64) void {
    for (0..batch) |b| {
        buildSyntheticTokens(inputs[b * seq .. (b + 1) * seq], targets[b * seq .. (b + 1) * seq], vocab, seed +% @as(u64, @intCast(b * 997)));
    }
}

// ============================================================================
// Pure-Zig CPU FP32 Reference Implementations (Finite-Diff & Live Parity)
// ============================================================================

pub fn cpuRmsNormFwd(x: []const f32, w: []const f32, y: []f32, m: usize, d: usize, eps: f32) void {
    for (0..m) |r| {
        const row = r * d;
        var ss: f64 = 0.0;
        for (0..d) |c| {
            const v: f64 = x[row + c];
            ss += v * v;
        }
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(d)) + @as(f64, eps));
        for (0..d) |c| {
            y[row + c] = @floatCast(@as(f64, x[row + c]) * inv * @as(f64, w[c]));
        }
    }
}

pub fn cpuRmsNormUnitFwd(x: []const f32, y: []f32, m: usize, d: usize, eps: f32) void {
    for (0..m) |r| {
        const row = r * d;
        var ss: f64 = 0.0;
        for (0..d) |c| {
            const v: f64 = x[row + c];
            ss += v * v;
        }
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(d)) + @as(f64, eps));
        for (0..d) |c| {
            y[row + c] = @floatCast(@as(f64, x[row + c]) * inv);
        }
    }
}

pub fn cpuRmsNormUnitBwd(x: []const f32, dy: []const f32, dx: []f32, m: usize, d: usize, eps: f32) void {
    const df: f64 = @floatFromInt(d);
    for (0..m) |r| {
        const row = r * d;
        var ss: f64 = 0.0;
        for (0..d) |c| {
            const v: f64 = x[row + c];
            ss += v * v;
        }
        const inv = 1.0 / @sqrt(ss / df + @as(f64, eps));
        var proj_sum: f64 = 0.0;
        for (0..d) |c| {
            const x_hat = @as(f64, x[row + c]) * inv;
            proj_sum += @as(f64, dy[row + c]) * x_hat;
        }
        const proj = proj_sum / df;
        for (0..d) |c| {
            const x_hat = @as(f64, x[row + c]) * inv;
            dx[row + c] = @floatCast(inv * (@as(f64, dy[row + c]) - x_hat * proj));
        }
    }
}

pub fn cpuRmsNormBwd(
    x: []const f32,
    w: []const f32,
    dy: []const f32,
    dx: []f32,
    dw: []f32,
    m: usize,
    d: usize,
    eps: f32,
) void {
    @memset(dw, 0.0);
    const df: f64 = @floatFromInt(d);
    for (0..m) |r| {
        const row = r * d;
        var ss: f64 = 0.0;
        for (0..d) |c| {
            const v: f64 = x[row + c];
            ss += v * v;
        }
        const inv = 1.0 / @sqrt(ss / df + @as(f64, eps));
        var proj_sum: f64 = 0.0;
        for (0..d) |c| {
            const x_hat = @as(f64, x[row + c]) * inv;
            const dy_v: f64 = dy[row + c];
            dw[c] += @floatCast(dy_v * x_hat);
            proj_sum += (dy_v * @as(f64, w[c])) * x_hat;
        }
        const proj = proj_sum / df;
        for (0..d) |c| {
            const x_hat = @as(f64, x[row + c]) * inv;
            dx[row + c] = @floatCast(inv * (@as(f64, dy[row + c]) * @as(f64, w[c]) - x_hat * proj));
        }
    }
}

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn cpuSwiGluFwd(gate: []const f32, up: []const f32, out: []f32, use_softcap: bool) void {
    for (gate, up, out) |g_f, u_f, *y| {
        const g: f64 = g_f;
        const u: f64 = u_f;
        const sig = sigmoidF64(g);
        if (use_softcap) {
            const gc = 4.0 * std.math.tanh(g * 0.25);
            const uc = 25.0 * std.math.tanh(u * 0.04);
            y.* = @floatCast((gc * sig) * uc);
        } else {
            y.* = @floatCast((g * sig) * u);
        }
    }
}

pub fn cpuSwiGluBwd(
    gate: []const f32,
    up: []const f32,
    dout: []const f32,
    dgate: []f32,
    dup: []f32,
    use_softcap: bool,
) void {
    for (gate, up, dout, dgate, dup) |g_f, u_f, do_f, *dg, *du| {
        const g: f64 = g_f;
        const u: f64 = u_f;
        const d_out: f64 = do_f;
        const sig = sigmoidF64(g);
        if (use_softcap) {
            const gc = 4.0 * std.math.tanh(g * 0.25);
            const uc = 25.0 * std.math.tanh(u * 0.04);
            const dgc = 1.0 - 0.0625 * gc * gc;
            const duc = 1.0 - 0.0016 * uc * uc;
            const g_act = gc * sig;
            const dg_act = dgc * sig + g_act * (1.0 - sig);
            dg.* = @floatCast(d_out * uc * dg_act);
            du.* = @floatCast(d_out * g_act * duc);
        } else {
            const silu_g = g * sig;
            const d_silu = sig * (1.0 + g * (1.0 - sig));
            dg.* = @floatCast(d_out * u * d_silu);
            du.* = @floatCast(d_out * silu_g);
        }
    }
}

pub fn cpuCeFwdBwd(
    alloc: std.mem.Allocator,
    logits: []const f32,
    targets: []const u32,
    bt: usize,
    vocab: usize,
    softcap: f32,
    dlogits: []f32,
) !f32 {
    const s_row = try alloc.alloc(f64, vocab);
    defer alloc.free(s_row);
    const use_cap = softcap > 0.0;
    const cap: f64 = softcap;
    const inv_cap: f64 = if (use_cap) (1.0 / cap) else 0.0;
    const inv_bt: f64 = 1.0 / @as(f64, @floatFromInt(bt));
    var total_loss: f64 = 0.0;

    for (0..bt) |r| {
        const base = r * vocab;
        var mx: f64 = -1e300;
        for (0..vocab) |c| {
            var v: f64 = logits[base + c];
            if (use_cap) v = cap * std.math.tanh(v * inv_cap);
            s_row[c] = v;
            if (v > mx) mx = v;
        }
        var sum_exp: f64 = 0.0;
        for (0..vocab) |c| sum_exp += @exp(s_row[c] - mx);
        const lse = mx + @log(sum_exp);
        const tgt = targets[r];
        total_loss += lse - s_row[tgt];
        for (0..vocab) |c| {
            const s = s_row[c];
            const p = @exp(s - lse);
            var g = (p - (if (c == tgt) @as(f64, 1.0) else @as(f64, 0.0))) * inv_bt;
            if (use_cap) {
                const t = s * inv_cap;
                g *= (1.0 - t * t);
            }
            dlogits[base + c] = @floatCast(g);
        }
    }
    return @floatCast(total_loss * inv_bt);
}

pub fn cpuEmbedFwd(weight: []const f32, tokens: []const u32, out: []f32, d_model: usize) void {
    for (tokens, 0..) |tok, r| {
        const src_off = @as(usize, tok) * d_model;
        const dst_off = r * d_model;
        @memcpy(out[dst_off .. dst_off + d_model], weight[src_off .. src_off + d_model]);
    }
}

pub fn cpuEmbedBwd(tokens: []const u32, dy: []const f32, dweight: []f32, d_model: usize) void {
    @memset(dweight, 0.0);
    for (tokens, 0..) |tok, r| {
        const dst_off = @as(usize, tok) * d_model;
        const src_off = r * d_model;
        for (0..d_model) |c| dweight[dst_off + c] += dy[src_off + c];
    }
}

pub fn cpuApplyRopeHalfSplitInplace(x: []f32, t_len: usize, n_heads: usize, head_dim: usize, rope_theta: f32) void {
    cpuApplyRopeHalfSplitImpl(x, 1, t_len, n_heads, head_dim, rope_theta, false);
}

pub fn cpuApplyRopeHalfSplitBwdInplace(dx: []f32, t_len: usize, n_heads: usize, head_dim: usize, rope_theta: f32) void {
    cpuApplyRopeHalfSplitImpl(dx, 1, t_len, n_heads, head_dim, rope_theta, true);
}

fn cpuApplyRopeHalfSplitImpl(
    x: []f32,
    batch: usize,
    t_len: usize,
    n_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    inverse: bool,
) void {
    const half = head_dim / 2;
    const row_stride = n_heads * head_dim;
    const inv_dh: f64 = -2.0 / @as(f64, @floatFromInt(head_dim));
    const sign: f64 = if (inverse) -1.0 else 1.0;
    for (0..batch) |b| {
        for (0..t_len) |pos| {
            const pf: f64 = @floatFromInt(pos);
            for (0..half) |d| {
                const inv_freq = std.math.pow(f64, @as(f64, rope_theta), @as(f64, @floatFromInt(d)) * inv_dh);
                const ang = pf * inv_freq;
                const c = @cos(ang);
                const s = sign * @sin(ang);
                for (0..n_heads) |h| {
                    const off = (b * t_len + pos) * row_stride + h * head_dim;
                    const x0: f64 = x[off + d];
                    const x1: f64 = x[off + d + half];
                    x[off + d] = @floatCast(x0 * c - x1 * s);
                    x[off + d + half] = @floatCast(x0 * s + x1 * c);
                }
            }
        }
    }
}

pub fn cpuGqaCausalFwd(
    alloc: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    probs: []f32,
    t_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    dh: usize,
    scale: f32,
) !void {
    try cpuGqaCausalFwdBatched(alloc, q, k, v, out, probs, 1, t_len, n_heads, n_kv_heads, dh, scale);
}

pub fn cpuGqaCausalFwdBatched(
    alloc: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    probs: []f32,
    batch: usize,
    t_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    dh: usize,
    scale: f32,
) !void {
    const q_dim = n_heads * dh;
    const kv_dim = n_kv_heads * dh;
    const groups = n_heads / n_kv_heads;
    const scores = try alloc.alloc(f64, t_len);
    defer alloc.free(scores);

    for (0..batch) |b| {
        const b_row = b * t_len;
        const p_batch = b * n_heads * t_len * t_len;
        for (0..n_heads) |h| {
            const hkv = h / groups;
            const p_head = p_batch + h * t_len * t_len;
            for (0..t_len) |i| {
                var mx: f64 = -1e300;
                for (0..(i + 1)) |j| {
                    var dot: f64 = 0.0;
                    for (0..dh) |d| {
                        dot += @as(f64, q[(b_row + i) * q_dim + h * dh + d]) * @as(f64, k[(b_row + j) * kv_dim + hkv * dh + d]);
                    }
                    const s = dot * @as(f64, scale);
                    scores[j] = s;
                    if (s > mx) mx = s;
                }
                var sum_exp: f64 = 0.0;
                for (0..(i + 1)) |j| {
                    scores[j] = @exp(scores[j] - mx);
                    sum_exp += scores[j];
                }
                const inv = 1.0 / sum_exp;
                for (0..t_len) |j| {
                    probs[p_head + i * t_len + j] = if (j <= i) @floatCast(scores[j] * inv) else 0.0;
                }
                for (0..dh) |d| {
                    var acc: f64 = 0.0;
                    for (0..(i + 1)) |j| {
                        acc += @as(f64, probs[p_head + i * t_len + j]) * @as(f64, v[(b_row + j) * kv_dim + hkv * dh + d]);
                    }
                    out[(b_row + i) * q_dim + h * dh + d] = @floatCast(acc);
                }
            }
        }
    }
}

pub fn cpuGqaCausalBwd(
    alloc: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    probs: []const f32,
    dout: []const f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    t_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    dh: usize,
    scale: f32,
) !void {
    try cpuGqaCausalBwdBatched(alloc, q, k, v, probs, dout, dq, dk, dv, 1, t_len, n_heads, n_kv_heads, dh, scale);
}

pub fn cpuGqaCausalBwdBatched(
    alloc: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    probs: []const f32,
    dout: []const f32,
    dq: []f32,
    dk: []f32,
    dv: []f32,
    batch: usize,
    t_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    dh: usize,
    scale: f32,
) !void {
    @memset(dq, 0.0);
    @memset(dk, 0.0);
    @memset(dv, 0.0);
    const q_dim = n_heads * dh;
    const kv_dim = n_kv_heads * dh;
    const groups = n_heads / n_kv_heads;
    const dp_row = try alloc.alloc(f64, t_len);
    defer alloc.free(dp_row);

    for (0..batch) |b| {
        const b_row = b * t_len;
        const p_batch = b * n_heads * t_len * t_len;
        for (0..n_heads) |h| {
            const hkv = h / groups;
            const p_head = p_batch + h * t_len * t_len;
            for (0..t_len) |i| {
                var row_dot: f64 = 0.0;
                for (0..(i + 1)) |j| {
                    var dp: f64 = 0.0;
                    for (0..dh) |d| {
                        dp += @as(f64, dout[(b_row + i) * q_dim + h * dh + d]) * @as(f64, v[(b_row + j) * kv_dim + hkv * dh + d]);
                        dv[(b_row + j) * kv_dim + hkv * dh + d] += @floatCast(@as(f64, probs[p_head + i * t_len + j]) * @as(f64, dout[(b_row + i) * q_dim + h * dh + d]));
                    }
                    dp_row[j] = dp;
                    row_dot += dp * @as(f64, probs[p_head + i * t_len + j]);
                }
                for (0..(i + 1)) |j| {
                    const ds = @as(f64, probs[p_head + i * t_len + j]) * (dp_row[j] - row_dot) * @as(f64, scale);
                    for (0..dh) |d| {
                        dq[(b_row + i) * q_dim + h * dh + d] += @floatCast(ds * @as(f64, k[(b_row + j) * kv_dim + hkv * dh + d]));
                        dk[(b_row + j) * kv_dim + hkv * dh + d] += @floatCast(ds * @as(f64, q[(b_row + i) * q_dim + h * dh + d]));
                    }
                }
            }
        }
    }
}

pub fn cpuAdamwStepEx(
    weight: []f32,
    grad: []const f32,
    m: []f32,
    v: []f32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    cautious_wd: bool,
    step: u32,
) void {
    const bc1 = 1.0 - std.math.pow(f64, @as(f64, beta1), @as(f64, @floatFromInt(step)));
    const bc2 = 1.0 - std.math.pow(f64, @as(f64, beta2), @as(f64, @floatFromInt(step)));
    const step_size = @as(f64, lr) / bc1;
    const inv_sqrt_bc2 = 1.0 / @sqrt(bc2);
    for (weight, grad, m, v) |*w, g, *mv, *vv| {
        const gf: f64 = g;
        const m_new = @as(f64, beta1) * @as(f64, mv.*) + (1.0 - @as(f64, beta1)) * gf;
        const v_new = @as(f64, beta2) * @as(f64, vv.*) + (1.0 - @as(f64, beta2)) * gf * gf;
        mv.* = @floatCast(m_new);
        vv.* = @floatCast(v_new);
        const upd = step_size * m_new / (@sqrt(v_new) * inv_sqrt_bc2 + @as(f64, eps));
        const w_old: f64 = w.*;
        if (wd != 0.0) {
            if (cautious_wd) {
                const mask: f64 = if (upd * w_old > 0.0) 1.0 else 0.0;
                w.* = @floatCast(w_old - upd - @as(f64, lr) * @as(f64, wd) * mask * w_old);
            } else {
                w.* = @floatCast(w_old * (1.0 - @as(f64, lr) * @as(f64, wd)) - upd);
            }
        } else {
            w.* = @floatCast(w_old - upd);
        }
    }
}

fn cpuMatmul(
    a: []const f32,
    b: []const f32,
    c: []f32,
    m: usize,
    k: usize,
    n: usize,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
) void {
    if (!accumulate) @memset(c, 0.0);
    for (0..m) |i| {
        for (0..k) |kk| {
            const av: f64 = if (trans_a) a[kk * m + i] else a[i * k + kk];
            for (0..n) |j| {
                const bv: f64 = if (trans_b) b[j * k + kk] else b[kk * n + j];
                const acc = @as(f64, c[i * n + j]) + av * bv;
                c[i * n + j] = @floatCast(acc);
            }
        }
    }
}

pub const polar_express_raw = [7][3]f64{
    .{ 8.28721201814563, -23.595886519098837, 17.300387312530933 },
    .{ 4.107059111542203, -2.9478499167379106, 0.5448431082926601 },
    .{ 3.9486908534822946, -2.908902115962949, 0.5518191394370137 },
    .{ 3.3184196573706015, -2.488488024314874, 0.51004894012372 },
    .{ 2.300652019954817, -1.6689039845747493, 0.4188073119525673 },
    .{ 1.891301407787398, -1.2679958271945868, 0.37680408948524835 },
    .{ 1.8750014808534479, -1.2500016453999487, 0.3750001645474248 },
};

pub fn cpuNormuonStepEx(
    alloc: std.mem.Allocator,
    weight: []f32,
    grad: []const f32,
    momentum: []f32,
    rows: usize,
    cols: usize,
    lr: f32,
    beta: f32,
    wd: f32,
    cautious_wd: bool,
    ns_steps: usize,
    nesterov: bool,
    use_polarexpress: bool,
) !void {
    const n = rows * cols;
    const u = try alloc.alloc(f32, n);
    defer alloc.free(u);
    var u_sq: f64 = 0.0;
    for (0..n) |i| {
        const m_new: f64 = @as(f64, beta) * @as(f64, momentum[i]) + (1.0 - @as(f64, beta)) * @as(f64, grad[i]);
        momentum[i] = @floatCast(m_new);
        const uv: f64 = if (nesterov) ((1.0 - @as(f64, beta)) * @as(f64, grad[i]) + @as(f64, beta) * m_new) else m_new;
        u[i] = @floatCast(uv);
        u_sq += uv * uv;
    }
    const u_norm = @sqrt(u_sq);
    const sf: f64 = 1.01;
    const inv_norm: f64 = if (u_norm > 0.0)
        (if (use_polarexpress) (1.0 / ((u_norm + 1e-7) * sf)) else (1.0 / (u_norm + 1e-7)))
    else
        0.0;

    const do_trans = rows > cols;
    const s_dim = if (do_trans) cols else rows;
    const l_dim = if (do_trans) rows else cols;
    const x = try alloc.alloc(f32, n);
    defer alloc.free(x);
    if (do_trans) {
        for (0..rows) |r| {
            for (0..cols) |c| {
                x[c * rows + r] = @floatCast(@as(f64, u[r * cols + c]) * inv_norm);
            }
        }
    } else {
        for (0..n) |i| x[i] = @floatCast(@as(f64, u[i]) * inv_norm);
    }

    const a = try alloc.alloc(f32, s_dim * s_dim);
    defer alloc.free(a);
    const a2 = try alloc.alloc(f32, s_dim * s_dim);
    defer alloc.free(a2);
    const b = try alloc.alloc(f32, s_dim * s_dim);
    defer alloc.free(b);
    const bx = try alloc.alloc(f32, n);
    defer alloc.free(bx);

    const sf3: f64 = sf * sf * sf;
    const sf5: f64 = sf3 * sf * sf;
    if (u_norm > 0.0) {
        for (0..ns_steps) |it| {
            var kA: f64 = 3.4445;
            var kB: f64 = -4.7750;
            var kC: f64 = 2.0315;
            if (use_polarexpress) {
                const idx = @min(it, 6);
                kA = polar_express_raw[idx][0];
                kB = polar_express_raw[idx][1];
                kC = polar_express_raw[idx][2];
                if (it + 1 < ns_steps) {
                    kA /= sf;
                    kB /= sf3;
                    kC /= sf5;
                }
            }
            cpuMatmul(x, x, a, s_dim, l_dim, s_dim, false, true, false);
            cpuMatmul(a, a, a2, s_dim, s_dim, s_dim, false, false, false);
            for (0..(s_dim * s_dim)) |i| b[i] = @floatCast(kB * @as(f64, a[i]) + kC * @as(f64, a2[i]));
            cpuMatmul(b, x, bx, s_dim, s_dim, l_dim, false, false, false);
            for (0..n) |i| x[i] = @floatCast(kA * @as(f64, x[i]) + @as(f64, bx[i]));
        }
    }

    const x_rc = try alloc.alloc(f32, n);
    defer alloc.free(x_rc);
    if (do_trans) {
        for (0..rows) |r| {
            for (0..cols) |c| x_rc[r * cols + c] = x[c * rows + r];
        }
    } else {
        @memcpy(x_rc, x);
    }

    var frob_sq: f64 = 0.0;
    for (x_rc) |xv| frob_sq += @as(f64, xv) * @as(f64, xv);
    const target_rms = @sqrt(frob_sq / @as(f64, @floatFromInt(n)));
    const aspect_scale = @sqrt(@max(@as(f64, 1.0), @as(f64, @floatFromInt(rows)) / @as(f64, @floatFromInt(cols))));

    for (0..rows) |r| {
        var row_sq: f64 = 0.0;
        for (0..cols) |c| {
            const xv: f64 = x_rc[r * cols + c];
            row_sq += xv * xv;
        }
        const row_rms = @sqrt(row_sq / @as(f64, @floatFromInt(cols)) + 1e-12);
        const rscale = (target_rms / row_rms) * aspect_scale;
        for (0..cols) |c| {
            const idx = r * cols + c;
            const upd = @as(f64, x_rc[idx]) * rscale;
            const w_old: f64 = weight[idx];
            if (wd != 0.0) {
                if (cautious_wd) {
                    const mask: f64 = if (upd * w_old > 0.0) 1.0 else 0.0;
                    weight[idx] = @floatCast(w_old - @as(f64, lr) * (upd + @as(f64, wd) * mask * w_old));
                } else {
                    weight[idx] = @floatCast(w_old * (1.0 - @as(f64, lr) * @as(f64, wd)) - @as(f64, lr) * upd);
                }
            } else {
                weight[idx] = @floatCast(w_old - @as(f64, lr) * upd);
            }
        }
    }
}

pub fn cpuNormuonStep(
    alloc: std.mem.Allocator,
    weight: []f32,
    grad: []const f32,
    momentum: []f32,
    rows: usize,
    cols: usize,
    lr: f32,
    beta: f32,
    wd: f32,
    cautious_wd: bool,
    ns_steps: usize,
    nesterov: bool,
) !void {
    return cpuNormuonStepEx(alloc, weight, grad, momentum, rows, cols, lr, beta, wd, cautious_wd, ns_steps, nesterov, false);
}

pub fn cpuShortConv4FwdBatched(
    x: []const f32,
    w: []const f32,
    out: []f32,
    batch: usize,
    t_len: usize,
    d: usize,
) void {
    for (0..batch) |b| {
        const b_off = b * t_len;
        for (0..t_len) |t| {
            const row = (b_off + t) * d;
            for (0..d) |c| {
                var acc: f64 = x[row + c];
                inline for (0..4) |k| {
                    if (t >= k) {
                        acc += @as(f64, w[k * d + c]) * @as(f64, x[(b_off + t - k) * d + c]);
                    }
                }
                out[row + c] = @floatCast(acc);
            }
        }
    }
}

pub fn cpuShortConv4BwdBatched(
    x: []const f32,
    w: []const f32,
    dy: []const f32,
    dx: []f32,
    dw: []f32,
    batch: usize,
    t_len: usize,
    d: usize,
    accumulate_dw: bool,
) void {
    if (!accumulate_dw) @memset(dw, 0.0);
    for (0..batch) |b| {
        const b_off = b * t_len;
        for (0..t_len) |t| {
            const row = (b_off + t) * d;
            for (0..d) |c| {
                const dy_v: f64 = dy[row + c];
                var dx_acc: f64 = dy_v;
                inline for (0..4) |k| {
                    if (t >= k) {
                        dw[k * d + c] = @floatCast(@as(f64, dw[k * d + c]) + dy_v * @as(f64, x[(b_off + t - k) * d + c]));
                    }
                    if (t + k < t_len) {
                        dx_acc += @as(f64, w[k * d + c]) * @as(f64, dy[(b_off + t + k) * d + c]);
                    }
                }
                dx[row + c] = @floatCast(dx_acc);
            }
        }
    }
}

pub fn cpuBlockAttnResFwd(
    alloc: std.mem.Allocator,
    states: []const []const f32,
    w_q: []const f32,
    out: []f32,
    alphas: []f32,
    bt: usize,
    d: usize,
    rms_eps: f32,
) !void {
    const k = states.len;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
    const df: f64 = @floatFromInt(d);
    const logits = try alloc.alloc(f64, k);
    defer alloc.free(logits);
    const exps = try alloc.alloc(f64, k);
    defer alloc.free(exps);

    for (0..bt) |r| {
        const row = r * d;
        var mx: f64 = -1e300;
        for (0..k) |j| {
            const st = states[j];
            var ss: f64 = 0.0;
            for (0..d) |c| {
                const v: f64 = st[row + c];
                ss += v * v;
            }
            const inv = 1.0 / @sqrt(ss / df + @as(f64, rms_eps));
            var dot: f64 = 0.0;
            for (0..d) |c| dot += (@as(f64, st[row + c]) * inv) * @as(f64, w_q[c]);
            const lg = dot * scale;
            logits[j] = lg;
            if (lg > mx) mx = lg;
        }
        var sum_exp: f64 = 0.0;
        for (0..k) |j| {
            exps[j] = @exp(logits[j] - mx);
            sum_exp += exps[j];
        }
        const inv_s = 1.0 / sum_exp;
        for (0..k) |j| alphas[r * k + j] = @floatCast(exps[j] * inv_s);
        for (0..d) |c| {
            var acc: f64 = 0.0;
            for (0..k) |j| acc += @as(f64, alphas[r * k + j]) * @as(f64, states[j][row + c]);
            out[row + c] = @floatCast(acc);
        }
    }
}

pub fn cpuBlockAttnResBwd(
    alloc: std.mem.Allocator,
    states: []const []const f32,
    w_q: []const f32,
    alphas: []const f32,
    dout: []const f32,
    dstates_acc: []const []f32,
    dw_q: []f32,
    bt: usize,
    d: usize,
    rms_eps: f32,
) !void {
    const k = states.len;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
    const df: f64 = @floatFromInt(d);
    const da = try alloc.alloc(f64, k);
    defer alloc.free(da);
    const invs = try alloc.alloc(f64, k);
    defer alloc.free(invs);

    for (0..bt) |r| {
        const row = r * d;
        var row_dot: f64 = 0.0;
        for (0..k) |j| {
            const st = states[j];
            var ss: f64 = 0.0;
            var daj: f64 = 0.0;
            for (0..d) |c| {
                const v: f64 = st[row + c];
                ss += v * v;
                daj += @as(f64, dout[row + c]) * v;
            }
            invs[j] = 1.0 / @sqrt(ss / df + @as(f64, rms_eps));
            da[j] = daj;
            row_dot += @as(f64, alphas[r * k + j]) * daj;
        }
        for (0..k) |j| {
            const aj: f64 = alphas[r * k + j];
            const dlg = aj * (da[j] - row_dot) * scale;
            const st = states[j];
            const inv = invs[j];
            var proj_sum: f64 = 0.0;
            for (0..d) |c| {
                const kn = @as(f64, st[row + c]) * inv;
                dw_q[c] = @floatCast(@as(f64, dw_q[c]) + dlg * kn);
                const dkn = dlg * @as(f64, w_q[c]);
                proj_sum += dkn * kn;
            }
            const proj = proj_sum / df;
            for (0..d) |c| {
                const kn = @as(f64, st[row + c]) * inv;
                const dkn = dlg * @as(f64, w_q[c]);
                const dv_kn = inv * (dkn - kn * proj);
                dstates_acc[j][row + c] = @floatCast(@as(f64, dstates_acc[j][row + c]) + aj * @as(f64, dout[row + c]) + dv_kn);
            }
        }
    }
}

// ============================================================================
// Pure-Zig CPU FP32 Transformer Reference (with TALA, QK-Norm, x0-anchor, value-res)
// ============================================================================

const ExtraOpts = struct {
    tala: bool = false,
    tala_res: bool = false,
    tala_base_adamw: bool = true,
    tala_base_dim: usize = 0,
    tala_stage_dim: usize = 0,
    shortconv: bool = false,
    block_attn_res: bool = false,
    qk_norm: bool = false,
    x0_anchor: bool = false,
    value_res: bool = false,

    pub inline fn hasTalaBase(self: ExtraOpts) bool {
        return self.tala or self.tala_res;
    }

    pub inline fn hasFullKv(self: ExtraOpts) bool {
        return !self.tala;
    }
};

const CpuLayerBufs = struct {
    attn_norm: []f32,
    sc_attn_w: []f32,
    wq: []f32,
    wk: []f32,
    wv: []f32,
    // Optional TALA / TALA-res params (w_kb/w_vb allocated for both; w_stage/w_ks/w_vs only for tala=true)
    w_stage: []f32,
    w_kb: []f32,
    w_ks: []f32,
    w_vb: []f32,
    w_vs: []f32,
    wo: []f32,
    mlp_norm: []f32,
    sc_mlp_w: []f32,
    w_gate: []f32,
    w_up: []f32,
    w_down: []f32,

    fn allocInit(alloc: std.mem.Allocator, d: usize, q_dim: usize, kv_dim: usize, ff: usize, ex: ExtraOpts) !CpuLayerBufs {
        return .{
            .attn_norm = try alloc.alloc(f32, d),
            .sc_attn_w = try alloc.alloc(f32, if (ex.shortconv) 4 * d else 0),
            .wq = try alloc.alloc(f32, d * q_dim),
            .wk = try alloc.alloc(f32, if (ex.hasFullKv()) d * kv_dim else 0),
            .wv = try alloc.alloc(f32, if (ex.hasFullKv()) d * kv_dim else 0),
            .w_stage = try alloc.alloc(f32, if (ex.tala) d * ex.tala_stage_dim else 0),
            .w_kb = try alloc.alloc(f32, if (ex.hasTalaBase()) ex.tala_base_dim * kv_dim else 0),
            .w_ks = try alloc.alloc(f32, if (ex.tala) ex.tala_stage_dim * kv_dim else 0),
            .w_vb = try alloc.alloc(f32, if (ex.hasTalaBase()) ex.tala_base_dim * kv_dim else 0),
            .w_vs = try alloc.alloc(f32, if (ex.tala) ex.tala_stage_dim * kv_dim else 0),
            .wo = try alloc.alloc(f32, q_dim * d),
            .mlp_norm = try alloc.alloc(f32, d),
            .sc_mlp_w = try alloc.alloc(f32, if (ex.shortconv) 4 * d else 0),
            .w_gate = try alloc.alloc(f32, d * ff),
            .w_up = try alloc.alloc(f32, d * ff),
            .w_down = try alloc.alloc(f32, ff * d),
        };
    }

    fn zero(self: *CpuLayerBufs) void {
        @memset(self.attn_norm, 0.0);
        @memset(self.sc_attn_w, 0.0);
        @memset(self.wq, 0.0);
        @memset(self.wk, 0.0);
        @memset(self.wv, 0.0);
        @memset(self.w_stage, 0.0);
        @memset(self.w_kb, 0.0);
        @memset(self.w_ks, 0.0);
        @memset(self.w_vb, 0.0);
        @memset(self.w_vs, 0.0);
        @memset(self.wo, 0.0);
        @memset(self.mlp_norm, 0.0);
        @memset(self.sc_mlp_w, 0.0);
        @memset(self.w_gate, 0.0);
        @memset(self.w_up, 0.0);
        @memset(self.w_down, 0.0);
    }

    fn deinit(self: *CpuLayerBufs, alloc: std.mem.Allocator) void {
        alloc.free(self.attn_norm);
        alloc.free(self.sc_attn_w);
        alloc.free(self.wq);
        alloc.free(self.wk);
        alloc.free(self.wv);
        alloc.free(self.w_stage);
        alloc.free(self.w_kb);
        alloc.free(self.w_ks);
        alloc.free(self.w_vb);
        alloc.free(self.w_vs);
        alloc.free(self.wo);
        alloc.free(self.mlp_norm);
        alloc.free(self.sc_mlp_w);
        alloc.free(self.w_gate);
        alloc.free(self.w_up);
        alloc.free(self.w_down);
    }
};

const CpuLayerActs = struct {
    layer_in: []f32,
    bar_in: []f32,
    bar_alphas: []f32,
    attn_in: []f32,
    xn1_raw: []f32,
    xn1: []f32,
    c_stage: []f32,
    q_pre: []f32,
    k_pre: []f32,
    q: []f32,
    k: []f32,
    v_raw: []f32,
    v: []f32,
    attn_out: []f32,
    probs: []f32,
    o_proj: []f32,
    h: []f32,
    xn2_raw: []f32,
    xn2: []f32,
    gate: []f32,
    up: []f32,
    act: []f32,
    down: []f32,
    layer_out: []f32,

    fn allocInit(alloc: std.mem.Allocator, batch: usize, t_len: usize, d: usize, q_dim: usize, kv_dim: usize, ff: usize, n_heads: usize, ex: ExtraOpts, bar_k: usize) !CpuLayerActs {
        const bt = batch * t_len;
        return .{
            .layer_in = try alloc.alloc(f32, bt * d),
            .bar_in = try alloc.alloc(f32, if (bar_k > 0) bt * d else 0),
            .bar_alphas = try alloc.alloc(f32, if (bar_k > 0) bt * bar_k else 0),
            .attn_in = try alloc.alloc(f32, if (ex.x0_anchor) bt * d else 0),
            .xn1_raw = try alloc.alloc(f32, if (ex.shortconv) bt * d else 0),
            .xn1 = try alloc.alloc(f32, bt * d),
            .c_stage = try alloc.alloc(f32, if (ex.tala) bt * ex.tala_stage_dim else 0),
            .q_pre = try alloc.alloc(f32, if (ex.qk_norm) bt * q_dim else 0),
            .k_pre = try alloc.alloc(f32, if (ex.qk_norm) bt * kv_dim else 0),
            .q = try alloc.alloc(f32, bt * q_dim),
            .k = try alloc.alloc(f32, bt * kv_dim),
            .v_raw = try alloc.alloc(f32, if (ex.value_res) bt * kv_dim else 0),
            .v = try alloc.alloc(f32, bt * kv_dim),
            .attn_out = try alloc.alloc(f32, bt * q_dim),
            .probs = try alloc.alloc(f32, batch * n_heads * t_len * t_len),
            .o_proj = try alloc.alloc(f32, bt * d),
            .h = try alloc.alloc(f32, bt * d),
            .xn2_raw = try alloc.alloc(f32, if (ex.shortconv) bt * d else 0),
            .xn2 = try alloc.alloc(f32, bt * d),
            .gate = try alloc.alloc(f32, bt * ff),
            .up = try alloc.alloc(f32, bt * ff),
            .act = try alloc.alloc(f32, bt * ff),
            .down = try alloc.alloc(f32, bt * d),
            .layer_out = try alloc.alloc(f32, bt * d),
        };
    }

    fn deinit(self: *CpuLayerActs, alloc: std.mem.Allocator) void {
        alloc.free(self.layer_in);
        alloc.free(self.bar_in);
        alloc.free(self.bar_alphas);
        alloc.free(self.attn_in);
        alloc.free(self.xn1_raw);
        alloc.free(self.xn1);
        alloc.free(self.c_stage);
        alloc.free(self.q_pre);
        alloc.free(self.k_pre);
        alloc.free(self.q);
        alloc.free(self.k);
        alloc.free(self.v_raw);
        alloc.free(self.v);
        alloc.free(self.attn_out);
        alloc.free(self.probs);
        alloc.free(self.o_proj);
        alloc.free(self.h);
        alloc.free(self.xn2_raw);
        alloc.free(self.xn2);
        alloc.free(self.gate);
        alloc.free(self.up);
        alloc.free(self.act);
        alloc.free(self.down);
        alloc.free(self.layer_out);
    }
};

const CpuModelState = struct {
    tok_emb: []f32,
    tala_w_base: []f32,
    bar_w_q: [][]f32,
    layers: []CpuLayerBufs,
    alpha_x0: []f32,
    val_lam: []f32,
    final_norm: []f32,
    lm_head: []f32,

    fn allocInit(alloc: std.mem.Allocator, mcfg: ModelConfig, ex: ExtraOpts) !CpuModelState {
        const d = mcfg.d_model;
        const v = mcfg.vocab_size;
        const q_dim = mcfg.qDim();
        const kv_dim = mcfg.kvDim();
        const exec_len = mcfg.effectiveLayers();
        const bar_bounds = computeBarBoundaries(mcfg);
        const n_bar: usize = if (ex.block_attn_res) bar_bounds.len else 0;
        const tok_emb = try alloc.alloc(f32, v * d);
        errdefer alloc.free(tok_emb);
        const tala_w_base = try alloc.alloc(f32, if (ex.hasTalaBase()) d * ex.tala_base_dim else 0);
        errdefer alloc.free(tala_w_base);
        const bar_w_q = try alloc.alloc([]f32, n_bar);
        errdefer alloc.free(bar_w_q);
        var bar_inited: usize = 0;
        errdefer for (bar_w_q[0..bar_inited]) |bp| alloc.free(bp);
        for (0..n_bar) |bi| {
            bar_w_q[bi] = try alloc.alloc(f32, d);
            bar_inited += 1;
        }
        const layers = try alloc.alloc(CpuLayerBufs, mcfg.n_layers);
        errdefer alloc.free(layers);
        var inited: usize = 0;
        errdefer for (layers[0..inited]) |*lp| lp.deinit(alloc);
        for (0..mcfg.n_layers) |l| {
            layers[l] = try CpuLayerBufs.allocInit(alloc, d, q_dim, kv_dim, mcfg.d_ff, ex);
            inited += 1;
        }
        const alpha_x0 = try alloc.alloc(f32, if (ex.x0_anchor) exec_len else 0);
        errdefer alloc.free(alpha_x0);
        const val_lam = try alloc.alloc(f32, if (ex.value_res) exec_len else 0);
        errdefer alloc.free(val_lam);
        const final_norm = try alloc.alloc(f32, d);
        errdefer alloc.free(final_norm);
        const lm_head = try alloc.alloc(f32, d * v);
        return .{
            .tok_emb = tok_emb,
            .tala_w_base = tala_w_base,
            .bar_w_q = bar_w_q,
            .layers = layers,
            .alpha_x0 = alpha_x0,
            .val_lam = val_lam,
            .final_norm = final_norm,
            .lm_head = lm_head,
        };
    }

    fn zero(self: *CpuModelState) void {
        @memset(self.tok_emb, 0.0);
        @memset(self.tala_w_base, 0.0);
        for (self.bar_w_q) |bp| @memset(bp, 0.0);
        for (self.layers) |*lp| lp.zero();
        @memset(self.alpha_x0, 0.0);
        @memset(self.val_lam, 0.0);
        @memset(self.final_norm, 0.0);
        @memset(self.lm_head, 0.0);
    }

    fn deinit(self: *CpuModelState, alloc: std.mem.Allocator) void {
        alloc.free(self.tok_emb);
        alloc.free(self.tala_w_base);
        for (self.bar_w_q) |bp| alloc.free(bp);
        alloc.free(self.bar_w_q);
        for (self.layers) |*lp| lp.deinit(alloc);
        alloc.free(self.layers);
        alloc.free(self.alpha_x0);
        alloc.free(self.val_lam);
        alloc.free(self.final_norm);
        alloc.free(self.lm_head);
    }
};

fn cpuForwardIntoActs(
    alloc: std.mem.Allocator,
    mcfg: ModelConfig,
    exec_sched: []const usize,
    weights: *const CpuModelState,
    inputs: []const u32,
    batch: usize,
    t_len: usize,
    ex: ExtraOpts,
    acts: []CpuLayerActs,
    x0_norm: []f32,
    c_base: []f32,
    x_final: []f32,
    logits: []f32,
) !void {
    const bt = batch * t_len;
    const d = mcfg.d_model;
    const ff = mcfg.d_ff;
    const v = mcfg.vocab_size;
    const q_dim = mcfg.qDim();
    const kv_dim = mcfg.kvDim();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(mcfg.head_dim)));
    const exec_len = exec_sched.len;
    const bar_bounds = computeBarBoundaries(mcfg);

    const tmp_kv = if (ex.hasTalaBase()) try alloc.alloc(f32, bt * kv_dim) else try alloc.alloc(f32, 0);
    defer alloc.free(tmp_kv);

    cpuEmbedFwd(weights.tok_emb, inputs, acts[0].layer_in, d);
    const x0 = acts[0].layer_in;
    if (ex.hasTalaBase()) {
        cpuRmsNormUnitFwd(x0, x0_norm, bt, d, mcfg.rms_eps);
        cpuMatmul(x0_norm, weights.tala_w_base, c_base, bt, d, ex.tala_base_dim, false, false, false);
    }

    var bar_states: [max_bar_states][]const f32 = undefined;
    bar_states[0] = x0;
    var bar_count: usize = 1;

    for (exec_sched, 0..) |l, s| {
        const lp = &weights.layers[l];
        const la = &acts[s];
        const next_in = if (s + 1 < exec_len) acts[s + 1].layer_in else la.layer_out;

        const base_in: []f32 = if (ex.block_attn_res) blk: {
            if (bar_bounds.find(s)) |bi| {
                bar_states[bar_count] = la.layer_in;
                bar_count += 1;
                try cpuBlockAttnResFwd(alloc, bar_states[0..bar_count], weights.bar_w_q[bi], la.bar_in, la.bar_alphas, bt, d, mcfg.rms_eps);
                break :blk la.bar_in;
            }
            break :blk la.layer_in;
        } else la.layer_in;

        const attn_in: []f32 = if (ex.x0_anchor and s > 0) blk: {
            const a = weights.alpha_x0[s];
            for (0..(bt * d)) |i| la.attn_in[i] = (1.0 - a) * base_in[i] + a * x0[i];
            break :blk la.attn_in;
        } else base_in;

        if (ex.shortconv) {
            cpuRmsNormFwd(attn_in, lp.attn_norm, la.xn1_raw, bt, d, mcfg.rms_eps);
            cpuShortConv4FwdBatched(la.xn1_raw, lp.sc_attn_w, la.xn1, batch, t_len, d);
        } else {
            cpuRmsNormFwd(attn_in, lp.attn_norm, la.xn1, bt, d, mcfg.rms_eps);
        }
        const q_dst = if (ex.qk_norm) la.q_pre else la.q;
        const k_dst = if (ex.qk_norm) la.k_pre else la.k;
        const v_dst = if (ex.value_res and s > 0) la.v_raw else la.v;

        cpuMatmul(la.xn1, lp.wq, q_dst, bt, d, q_dim, false, false, false);
        if (ex.tala) {
            cpuMatmul(la.xn1, lp.w_stage, la.c_stage, bt, d, ex.tala_stage_dim, false, false, false);
            cpuMatmul(c_base, lp.w_kb, k_dst, bt, ex.tala_base_dim, kv_dim, false, false, false);
            cpuMatmul(la.c_stage, lp.w_ks, tmp_kv, bt, ex.tala_stage_dim, kv_dim, false, false, false);
            for (0..(bt * kv_dim)) |i| k_dst[i] += tmp_kv[i];

            cpuMatmul(c_base, lp.w_vb, v_dst, bt, ex.tala_base_dim, kv_dim, false, false, false);
            cpuMatmul(la.c_stage, lp.w_vs, tmp_kv, bt, ex.tala_stage_dim, kv_dim, false, false, false);
            for (0..(bt * kv_dim)) |i| v_dst[i] += tmp_kv[i];
        } else if (ex.tala_res) {
            cpuMatmul(la.xn1, lp.wk, k_dst, bt, d, kv_dim, false, false, false);
            cpuMatmul(c_base, lp.w_kb, tmp_kv, bt, ex.tala_base_dim, kv_dim, false, false, false);
            for (0..(bt * kv_dim)) |i| k_dst[i] += tmp_kv[i];

            cpuMatmul(la.xn1, lp.wv, v_dst, bt, d, kv_dim, false, false, false);
            cpuMatmul(c_base, lp.w_vb, tmp_kv, bt, ex.tala_base_dim, kv_dim, false, false, false);
            for (0..(bt * kv_dim)) |i| v_dst[i] += tmp_kv[i];
        } else {
            cpuMatmul(la.xn1, lp.wk, k_dst, bt, d, kv_dim, false, false, false);
            cpuMatmul(la.xn1, lp.wv, v_dst, bt, d, kv_dim, false, false, false);
        }

        if (ex.qk_norm) {
            cpuRmsNormUnitFwd(la.q_pre, la.q, bt * mcfg.n_heads, mcfg.head_dim, mcfg.rms_eps);
            cpuRmsNormUnitFwd(la.k_pre, la.k, bt * mcfg.n_kv_heads, mcfg.head_dim, mcfg.rms_eps);
        }
        cpuApplyRopeHalfSplitImpl(la.q, batch, t_len, mcfg.n_heads, mcfg.head_dim, mcfg.rope_theta, false);
        cpuApplyRopeHalfSplitImpl(la.k, batch, t_len, mcfg.n_kv_heads, mcfg.head_dim, mcfg.rope_theta, false);

        if (ex.value_res and s > 0) {
            const lam = weights.val_lam[s];
            const v0 = acts[0].v;
            for (0..(bt * kv_dim)) |i| la.v[i] = (1.0 - lam) * la.v_raw[i] + lam * v0[i];
        }

        try cpuGqaCausalFwdBatched(alloc, la.q, la.k, la.v, la.attn_out, la.probs, batch, t_len, mcfg.n_heads, mcfg.n_kv_heads, mcfg.head_dim, scale);
        cpuMatmul(la.attn_out, lp.wo, la.o_proj, bt, q_dim, d, false, false, false);
        for (0..(bt * d)) |i| la.h[i] = attn_in[i] + la.o_proj[i];

        if (ex.shortconv) {
            cpuRmsNormFwd(la.h, lp.mlp_norm, la.xn2_raw, bt, d, mcfg.rms_eps);
            cpuShortConv4FwdBatched(la.xn2_raw, lp.sc_mlp_w, la.xn2, batch, t_len, d);
        } else {
            cpuRmsNormFwd(la.h, lp.mlp_norm, la.xn2, bt, d, mcfg.rms_eps);
        }
        cpuMatmul(la.xn2, lp.w_gate, la.gate, bt, d, ff, false, false, false);
        cpuMatmul(la.xn2, lp.w_up, la.up, bt, d, ff, false, false, false);
        cpuSwiGluFwd(la.gate, la.up, la.act, mcfg.use_soft_swiglu);
        cpuMatmul(la.act, lp.w_down, la.down, bt, ff, d, false, false, false);
        for (0..(bt * d)) |i| next_in[i] = la.h[i] + la.down[i];
    }
    const last_out = acts[exec_len - 1].layer_out;
    cpuRmsNormFwd(last_out, weights.final_norm, x_final, bt, d, mcfg.rms_eps);
    cpuMatmul(x_final, weights.lm_head, logits, bt, d, v, false, false, false);
}

pub fn cpuLoopedTransformerForwardLogits(
    alloc: std.mem.Allocator,
    mcfg: ModelConfig,
    exec_sched: []const usize,
    weights: *const CpuModelState,
    inputs: []const u32,
    out_last_logits: []f32,
) !void {
    const t_len = inputs.len;
    const d = mcfg.d_model;
    const ff = mcfg.d_ff;
    const v = mcfg.vocab_size;
    const q_dim = mcfg.qDim();
    const kv_dim = mcfg.kvDim();
    const exec_len = exec_sched.len;
    const ex = ExtraOpts{};

    const acts = try alloc.alloc(CpuLayerActs, exec_len);
    var inited: usize = 0;
    defer {
        for (acts[0..inited]) |*la| la.deinit(alloc);
        alloc.free(acts);
    }
    for (0..exec_len) |s| {
        acts[s] = try CpuLayerActs.allocInit(alloc, 1, t_len, d, q_dim, kv_dim, ff, mcfg.n_heads, ex, 0);
        inited += 1;
    }
    const x_final = try alloc.alloc(f32, t_len * d);
    defer alloc.free(x_final);
    const logits = try alloc.alloc(f32, t_len * v);
    defer alloc.free(logits);

    try cpuForwardIntoActs(alloc, mcfg, exec_sched, weights, inputs, 1, t_len, ex, acts, &.{}, &.{}, x_final, logits);
    const last_row = logits[(t_len - 1) * v .. t_len * v];
    if (mcfg.logit_softcap > 0.0) {
        const cap: f64 = mcfg.logit_softcap;
        const inv_cap: f64 = 1.0 / cap;
        for (last_row, out_last_logits) |lv, *ov| ov.* = @floatCast(cap * std.math.tanh(@as(f64, lv) * inv_cap));
    } else {
        @memcpy(out_last_logits, last_row);
    }
}

fn cpuLoopedTransformerFwdBwdBatched(
    alloc: std.mem.Allocator,
    mcfg: ModelConfig,
    exec_sched: []const usize,
    weights: *const CpuModelState,
    inputs: []const u32,
    targets: []const u32,
    batch: usize,
    t_len: usize,
    ex: ExtraOpts,
    grads_opt: ?*CpuModelState,
) !f32 {
    const bt = batch * t_len;
    const d = mcfg.d_model;
    const ff = mcfg.d_ff;
    const v = mcfg.vocab_size;
    const q_dim = mcfg.qDim();
    const kv_dim = mcfg.kvDim();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(mcfg.head_dim)));
    const exec_len = exec_sched.len;
    const bar_bounds = computeBarBoundaries(mcfg);

    const acts = try alloc.alloc(CpuLayerActs, exec_len);
    var inited: usize = 0;
    defer {
        for (acts[0..inited]) |*la| la.deinit(alloc);
        alloc.free(acts);
    }
    for (0..exec_len) |s| {
        const bar_k: usize = if (ex.block_attn_res) (if (bar_bounds.find(s)) |bi| (bi + 2) else 0) else 0;
        acts[s] = try CpuLayerActs.allocInit(alloc, batch, t_len, d, q_dim, kv_dim, ff, mcfg.n_heads, ex, bar_k);
        inited += 1;
    }

    const x0_norm = try alloc.alloc(f32, if (ex.hasTalaBase()) bt * d else 0);
    defer alloc.free(x0_norm);
    const c_base = try alloc.alloc(f32, if (ex.hasTalaBase()) bt * ex.tala_base_dim else 0);
    defer alloc.free(c_base);
    const x_final = try alloc.alloc(f32, bt * d);
    defer alloc.free(x_final);
    const logits = try alloc.alloc(f32, bt * v);
    defer alloc.free(logits);
    const dlogits = try alloc.alloc(f32, bt * v);
    defer alloc.free(dlogits);

    try cpuForwardIntoActs(alloc, mcfg, exec_sched, weights, inputs, batch, t_len, ex, acts, x0_norm, c_base, x_final, logits);
    const last_out = acts[exec_len - 1].layer_out;
    const loss = try cpuCeFwdBwd(alloc, logits, targets, bt, v, mcfg.logit_softcap, dlogits);

    if (grads_opt) |grads| {
        grads.zero();
        const dx_final = try alloc.alloc(f32, bt * d);
        defer alloc.free(dx_final);
        const dx = try alloc.alloc(f32, bt * d);
        defer alloc.free(dx);
        const d_act = try alloc.alloc(f32, bt * ff);
        defer alloc.free(d_act);
        const d_gate = try alloc.alloc(f32, bt * ff);
        defer alloc.free(d_gate);
        const d_up = try alloc.alloc(f32, bt * ff);
        defer alloc.free(d_up);
        const d_xn2 = try alloc.alloc(f32, bt * d);
        defer alloc.free(d_xn2);
        const d_xn2_raw = try alloc.alloc(f32, if (ex.shortconv) bt * d else 0);
        defer alloc.free(d_xn2_raw);
        const d_xn2_tmp = try alloc.alloc(f32, bt * d);
        defer alloc.free(d_xn2_tmp);
        const d_h_mlp = try alloc.alloc(f32, bt * d);
        defer alloc.free(d_h_mlp);
        const d_h = try alloc.alloc(f32, bt * d);
        defer alloc.free(d_h);
        const d_attn_out = try alloc.alloc(f32, bt * q_dim);
        defer alloc.free(d_attn_out);
        const dq = try alloc.alloc(f32, bt * q_dim);
        defer alloc.free(dq);
        const dk = try alloc.alloc(f32, bt * kv_dim);
        defer alloc.free(dk);
        const dv = try alloc.alloc(f32, bt * kv_dim);
        defer alloc.free(dv);
        const dq_pre = try alloc.alloc(f32, if (ex.qk_norm) bt * q_dim else 0);
        defer alloc.free(dq_pre);
        const dk_pre = try alloc.alloc(f32, if (ex.qk_norm) bt * kv_dim else 0);
        defer alloc.free(dk_pre);
        const d_c_base = try alloc.alloc(f32, if (ex.hasTalaBase()) bt * ex.tala_base_dim else 0);
        defer alloc.free(d_c_base);
        @memset(d_c_base, 0.0);
        const d_c_stage = try alloc.alloc(f32, if (ex.tala) bt * ex.tala_stage_dim else 0);
        defer alloc.free(d_c_stage);
        const d_x0_norm = try alloc.alloc(f32, if (ex.hasTalaBase()) bt * d else 0);
        defer alloc.free(d_x0_norm);
        const d_x0_tala = try alloc.alloc(f32, if (ex.hasTalaBase()) bt * d else 0);
        defer alloc.free(d_x0_tala);
        const d_x0_anc = try alloc.alloc(f32, if (ex.x0_anchor) bt * d else 0);
        defer alloc.free(d_x0_anc);
        @memset(d_x0_anc, 0.0);
        const d_v0_acc = try alloc.alloc(f32, if (ex.value_res) bt * kv_dim else 0);
        defer alloc.free(d_v0_acc);
        @memset(d_v0_acc, 0.0);
        const d_xn1 = try alloc.alloc(f32, bt * d);
        defer alloc.free(d_xn1);
        const d_xn1_raw = try alloc.alloc(f32, if (ex.shortconv) bt * d else 0);
        defer alloc.free(d_xn1_raw);
        const d_xn1_tmp = try alloc.alloc(f32, bt * d);
        defer alloc.free(d_xn1_tmp);
        const d_in_attn = try alloc.alloc(f32, bt * d);
        defer alloc.free(d_in_attn);
        const dw_tmp = try alloc.alloc(f32, d);
        defer alloc.free(dw_tmp);

        const n_bar_states: usize = if (ex.block_attn_res) (bar_bounds.len + 1) else 0;
        var bar_states_fwd: [max_bar_states][]const f32 = undefined;
        var bar_d_states: [max_bar_states][]f32 = undefined;
        var bar_d_inited: usize = 0;
        defer for (bar_d_states[0..bar_d_inited]) |bs| alloc.free(bs);
        if (ex.block_attn_res) {
            bar_states_fwd[0] = acts[0].layer_in;
            for (bar_bounds.slice(), 0..) |pos, bi| {
                bar_states_fwd[bi + 1] = acts[pos].layer_in;
            }
            for (0..n_bar_states) |si| {
                bar_d_states[si] = try alloc.alloc(f32, bt * d);
                @memset(bar_d_states[si], 0.0);
                bar_d_inited += 1;
            }
        }

        const x0 = acts[0].layer_in;

        cpuMatmul(x_final, dlogits, grads.lm_head, d, bt, v, true, false, false);
        cpuMatmul(dlogits, weights.lm_head, dx_final, bt, v, d, false, true, false);
        cpuRmsNormBwd(last_out, weights.final_norm, dx_final, dx, grads.final_norm, bt, d, mcfg.rms_eps);

        var rev = exec_len;
        while (rev > 0) {
            rev -= 1;
            const l = exec_sched[rev];
            const lp = &weights.layers[l];
            const lg = &grads.layers[l];
            const la = &acts[rev];
            const bar_b_opt: ?usize = if (ex.block_attn_res) bar_bounds.find(rev) else null;
            const base_in = if (bar_b_opt != null) la.bar_in else la.layer_in;
            const attn_in = if (ex.x0_anchor and rev > 0) la.attn_in else base_in;

            cpuMatmul(la.act, dx, lg.w_down, ff, bt, d, true, false, true);
            cpuMatmul(dx, lp.w_down, d_act, bt, d, ff, false, true, false);
            cpuSwiGluBwd(la.gate, la.up, d_act, d_gate, d_up, mcfg.use_soft_swiglu);
            cpuMatmul(la.xn2, d_gate, lg.w_gate, d, bt, ff, true, false, true);
            cpuMatmul(la.xn2, d_up, lg.w_up, d, bt, ff, true, false, true);
            cpuMatmul(d_gate, lp.w_gate, d_xn2, bt, ff, d, false, true, false);
            cpuMatmul(d_up, lp.w_up, d_xn2_tmp, bt, ff, d, false, true, false);
            for (0..(bt * d)) |i| d_xn2[i] += d_xn2_tmp[i];
            const d_xn2_norm: []const f32 = if (ex.shortconv) blk: {
                cpuShortConv4BwdBatched(la.xn2_raw, lp.sc_mlp_w, d_xn2, d_xn2_raw, lg.sc_mlp_w, batch, t_len, d, true);
                break :blk d_xn2_raw;
            } else d_xn2;
            cpuRmsNormBwd(la.h, lp.mlp_norm, d_xn2_norm, d_h_mlp, dw_tmp, bt, d, mcfg.rms_eps);
            for (0..d) |i| lg.mlp_norm[i] += dw_tmp[i];
            for (0..(bt * d)) |i| d_h[i] = dx[i] + d_h_mlp[i];

            cpuMatmul(la.attn_out, d_h, lg.wo, q_dim, bt, d, true, false, true);
            cpuMatmul(d_h, lp.wo, d_attn_out, bt, d, q_dim, false, true, false);
            try cpuGqaCausalBwdBatched(alloc, la.q, la.k, la.v, la.probs, d_attn_out, dq, dk, dv, batch, t_len, mcfg.n_heads, mcfg.n_kv_heads, mcfg.head_dim, scale);

            if (ex.value_res) {
                if (rev > 0) {
                    const lam = weights.val_lam[rev];
                    var dlam: f64 = 0.0;
                    for (0..(bt * kv_dim)) |i| {
                        dlam += @as(f64, dv[i]) * (@as(f64, acts[0].v[i]) - @as(f64, la.v_raw[i]));
                        d_v0_acc[i] += lam * dv[i];
                        dv[i] *= (1.0 - lam);
                    }
                    grads.val_lam[rev] += @floatCast(dlam);
                } else {
                    for (0..(bt * kv_dim)) |i| dv[i] += d_v0_acc[i];
                }
            }

            cpuApplyRopeHalfSplitImpl(dq, batch, t_len, mcfg.n_heads, mcfg.head_dim, mcfg.rope_theta, true);
            cpuApplyRopeHalfSplitImpl(dk, batch, t_len, mcfg.n_kv_heads, mcfg.head_dim, mcfg.rope_theta, true);

            const dq_use = if (ex.qk_norm) dq_pre else dq;
            const dk_use = if (ex.qk_norm) dk_pre else dk;
            if (ex.qk_norm) {
                cpuRmsNormUnitBwd(la.q_pre, dq, dq_pre, bt * mcfg.n_heads, mcfg.head_dim, mcfg.rms_eps);
                cpuRmsNormUnitBwd(la.k_pre, dk, dk_pre, bt * mcfg.n_kv_heads, mcfg.head_dim, mcfg.rms_eps);
            }

            cpuMatmul(la.xn1, dq_use, lg.wq, d, bt, q_dim, true, false, true);
            cpuMatmul(dq_use, lp.wq, d_xn1, bt, q_dim, d, false, true, false);
            if (ex.tala) {
                cpuMatmul(c_base, dk_use, lg.w_kb, ex.tala_base_dim, bt, kv_dim, true, false, true);
                cpuMatmul(c_base, dv, lg.w_vb, ex.tala_base_dim, bt, kv_dim, true, false, true);
                cpuMatmul(la.c_stage, dk_use, lg.w_ks, ex.tala_stage_dim, bt, kv_dim, true, false, true);
                cpuMatmul(la.c_stage, dv, lg.w_vs, ex.tala_stage_dim, bt, kv_dim, true, false, true);

                cpuMatmul(dk_use, lp.w_kb, d_c_base, bt, kv_dim, ex.tala_base_dim, false, true, true);
                cpuMatmul(dv, lp.w_vb, d_c_base, bt, kv_dim, ex.tala_base_dim, false, true, true);

                cpuMatmul(dk_use, lp.w_ks, d_c_stage, bt, kv_dim, ex.tala_stage_dim, false, true, false);
                cpuMatmul(dv, lp.w_vs, d_c_stage, bt, kv_dim, ex.tala_stage_dim, false, true, true);

                cpuMatmul(la.xn1, d_c_stage, lg.w_stage, d, bt, ex.tala_stage_dim, true, false, true);
                cpuMatmul(d_c_stage, lp.w_stage, d_xn1_tmp, bt, ex.tala_stage_dim, d, false, true, false);
                for (0..(bt * d)) |i| d_xn1[i] += d_xn1_tmp[i];
            } else if (ex.tala_res) {
                cpuMatmul(la.xn1, dk_use, lg.wk, d, bt, kv_dim, true, false, true);
                cpuMatmul(la.xn1, dv, lg.wv, d, bt, kv_dim, true, false, true);
                cpuMatmul(dk_use, lp.wk, d_xn1_tmp, bt, kv_dim, d, false, true, false);
                for (0..(bt * d)) |i| d_xn1[i] += d_xn1_tmp[i];
                cpuMatmul(dv, lp.wv, d_xn1_tmp, bt, kv_dim, d, false, true, false);
                for (0..(bt * d)) |i| d_xn1[i] += d_xn1_tmp[i];

                cpuMatmul(c_base, dk_use, lg.w_kb, ex.tala_base_dim, bt, kv_dim, true, false, true);
                cpuMatmul(c_base, dv, lg.w_vb, ex.tala_base_dim, bt, kv_dim, true, false, true);
                cpuMatmul(dk_use, lp.w_kb, d_c_base, bt, kv_dim, ex.tala_base_dim, false, true, true);
                cpuMatmul(dv, lp.w_vb, d_c_base, bt, kv_dim, ex.tala_base_dim, false, true, true);
            } else {
                cpuMatmul(la.xn1, dk_use, lg.wk, d, bt, kv_dim, true, false, true);
                cpuMatmul(la.xn1, dv, lg.wv, d, bt, kv_dim, true, false, true);
                cpuMatmul(dk_use, lp.wk, d_xn1_tmp, bt, kv_dim, d, false, true, false);
                for (0..(bt * d)) |i| d_xn1[i] += d_xn1_tmp[i];
                cpuMatmul(dv, lp.wv, d_xn1_tmp, bt, kv_dim, d, false, true, false);
                for (0..(bt * d)) |i| d_xn1[i] += d_xn1_tmp[i];
            }

            const d_xn1_norm: []const f32 = if (ex.shortconv) blk: {
                cpuShortConv4BwdBatched(la.xn1_raw, lp.sc_attn_w, d_xn1, d_xn1_raw, lg.sc_attn_w, batch, t_len, d, true);
                break :blk d_xn1_raw;
            } else d_xn1;
            cpuRmsNormBwd(attn_in, lp.attn_norm, d_xn1_norm, d_in_attn, dw_tmp, bt, d, mcfg.rms_eps);
            for (0..d) |i| lg.attn_norm[i] += dw_tmp[i];
            for (0..(bt * d)) |i| dx[i] = d_h[i] + d_in_attn[i];

            if (ex.x0_anchor and rev > 0) {
                const a = weights.alpha_x0[rev];
                var da: f64 = 0.0;
                for (0..(bt * d)) |i| {
                    da += @as(f64, dx[i]) * (@as(f64, x0[i]) - @as(f64, base_in[i]));
                    d_x0_anc[i] += a * dx[i];
                    dx[i] *= (1.0 - a);
                }
                grads.alpha_x0[rev] += @floatCast(da);
            }
            if (bar_b_opt) |bi| {
                const k_s = bi + 2;
                try cpuBlockAttnResBwd(
                    alloc,
                    bar_states_fwd[0..k_s],
                    weights.bar_w_q[bi],
                    la.bar_alphas,
                    dx,
                    bar_d_states[0..k_s],
                    grads.bar_w_q[bi],
                    bt,
                    d,
                    mcfg.rms_eps,
                );
                @memcpy(dx, bar_d_states[bi + 1]);
            }
        }

        if (ex.block_attn_res) {
            for (0..(bt * d)) |i| dx[i] += bar_d_states[0][i];
        }
        if (ex.x0_anchor) {
            for (0..(bt * d)) |i| dx[i] += d_x0_anc[i];
        }
        if (ex.hasTalaBase()) {
            cpuMatmul(x0_norm, d_c_base, grads.tala_w_base, d, bt, ex.tala_base_dim, true, false, false);
            cpuMatmul(d_c_base, weights.tala_w_base, d_x0_norm, bt, ex.tala_base_dim, d, false, true, false);
            cpuRmsNormUnitBwd(x0, d_x0_norm, d_x0_tala, bt, d, mcfg.rms_eps);
            for (0..(bt * d)) |i| dx[i] += d_x0_tala[i];
        }
        cpuEmbedBwd(inputs, dx, grads.tok_emb, d);
    }
    return loss;
}

// ============================================================================
// Device Tensor & Parameter Wrappers
// ============================================================================

fn checkTt(rc: c_int, what: []const u8) !void {
    tt.check(rc) catch |err| {
        std.debug.print("[zeller_tt_train] FAIL {s}: rc={d} err={s}\n", .{ what, rc, tt.osai_tt_last_error() });
        return err;
    };
}

fn createEmpty(ctx: *tt.OsaiTtCtx, shape: []const u32, dtype: tt.DType) !*tt.OsaiTtTensor {
    const ptr = tt.osai_tt_tensor_create_empty(ctx, shape.ptr, @intCast(shape.len), @intFromEnum(dtype), @intFromEnum(tt.MemLayout.dram_interleaved));
    if (ptr == null) {
        std.debug.print("[zeller_tt_train] FAIL create_empty: {s}\n", .{tt.osai_tt_last_error()});
        return error.TtOutOfMemory;
    }
    return ptr.?;
}

fn createFromBf16(ctx: *tt.OsaiTtCtx, data: []const u16, shape: []const u32, dtype: tt.DType) !*tt.OsaiTtTensor {
    const ptr = tt.osai_tt_tensor_create_from_bf16(ctx, data.ptr, shape.ptr, @intCast(shape.len), @intFromEnum(dtype), @intFromEnum(tt.MemLayout.dram_interleaved));
    if (ptr == null) {
        std.debug.print("[zeller_tt_train] FAIL create_from_bf16: {s}\n", .{tt.osai_tt_last_error()});
        return error.TtOutOfMemory;
    }
    return ptr.?;
}

fn createZero(ctx: *tt.OsaiTtCtx, shape: []const u32, dtype: tt.DType) !*tt.OsaiTtTensor {
    const t = try createEmpty(ctx, shape, dtype);
    errdefer tt.osai_tt_tensor_destroy(t);
    try checkTt(tt.osai_tt_zero(ctx, t), "osai_tt_zero");
    return t;
}

const Param = struct {
    name: []u8,
    shape: [2]usize,
    rank: usize,
    elems: usize,
    master: *tt.OsaiTtTensor,
    exec: *tt.OsaiTtTensor,
    grad: *tt.OsaiTtTensor,
    m: *tt.OsaiTtTensor,
    v: ?*tt.OsaiTtTensor,
    exec_dtype: tt.DType,
    use_normuon: bool,
    no_wd: bool = false,

    fn init(
        alloc: std.mem.Allocator,
        ctx: *tt.OsaiTtCtx,
        name: []const u8,
        shape_u32: []const u32,
        init_bf16: []const u16,
        exec_dtype: tt.DType,
        use_normuon: bool,
    ) !Param {
        const name_copy = try alloc.dupe(u8, name);
        errdefer alloc.free(name_copy);

        var shp = [2]usize{ 1, 1 };
        var elems: usize = 1;
        for (shape_u32, 0..) |d, i| {
            shp[i] = d;
            elems *= d;
        }
        const master = try createFromBf16(ctx, init_bf16, shape_u32, .f32);
        errdefer tt.osai_tt_tensor_destroy(master);
        const exec = try createFromBf16(ctx, init_bf16, shape_u32, exec_dtype);
        errdefer tt.osai_tt_tensor_destroy(exec);
        const grad = try createEmpty(ctx, shape_u32, .bf16);
        errdefer tt.osai_tt_tensor_destroy(grad);
        const m = try createZero(ctx, shape_u32, .f32);
        errdefer tt.osai_tt_tensor_destroy(m);
        const v: ?*tt.OsaiTtTensor = if (!use_normuon) try createZero(ctx, shape_u32, .f32) else null;
        errdefer if (v) |pv| tt.osai_tt_tensor_destroy(pv);

        return .{
            .name = name_copy,
            .shape = shp,
            .rank = shape_u32.len,
            .elems = elems,
            .master = master,
            .exec = exec,
            .grad = grad,
            .m = m,
            .v = v,
            .exec_dtype = exec_dtype,
            .use_normuon = use_normuon,
            .no_wd = false,
        };
    }

    fn deinit(self: *Param, alloc: std.mem.Allocator) void {
        tt.osai_tt_tensor_destroy(self.master);
        tt.osai_tt_tensor_destroy(self.exec);
        tt.osai_tt_tensor_destroy(self.grad);
        tt.osai_tt_tensor_destroy(self.m);
        if (self.v) |pv| tt.osai_tt_tensor_destroy(pv);
        alloc.free(self.name);
    }

    fn stepOptimizer(self: *Param, ctx: *tt.OsaiTtCtx, args: TrainArgs, adam_lr: f32, muon_lr: f32, step_1based: u32) !void {
        const eff_wd: f32 = if (self.no_wd) 0.0 else args.wd;
        if (self.use_normuon) {
            try checkTt(
                tt.osai_tt_normuon_step_ex(
                    ctx,
                    self.master,
                    self.grad,
                    self.m,
                    muon_lr,
                    args.muon_beta,
                    eff_wd,
                    @intFromBool(args.cautious_wd),
                    @intCast(args.muon_ns_steps),
                    @intFromBool(args.muon_nesterov),
                    @intFromBool(args.muon_polarexpress),
                ),
                "osai_tt_normuon_step_ex",
            );
        } else {
            try checkTt(
                tt.osai_tt_adamw_step_cast_ex(
                    ctx,
                    self.master,
                    self.grad,
                    self.m,
                    self.v.?,
                    self.exec,
                    adam_lr,
                    args.beta1,
                    args.beta2,
                    args.eps,
                    eff_wd,
                    @intFromBool(args.cautious_wd),
                    step_1based,
                ),
                "osai_tt_adamw_step_cast_ex",
            );
            return;
        }
        try checkTt(tt.osai_tt_cast(ctx, self.master, self.exec), "osai_tt_cast(master->exec)");
    }
};

const StepProfile = struct {
    embed_fwd_ms: f64 = 0,
    norm1_fwd_ms: f64 = 0,
    qkv_fwd_ms: f64 = 0,
    attn_fwd_ms: f64 = 0,
    o_fwd_ms: f64 = 0,
    norm2_fwd_ms: f64 = 0,
    gu_fwd_ms: f64 = 0,
    swiglu_fwd_ms: f64 = 0,
    down_fwd_ms: f64 = 0,
    lm_head_ms: f64 = 0,
    mlp_dw_dx_ms: f64 = 0,
    swiglu_bwd_ms: f64 = 0,
    gu_bwd_ms: f64 = 0,
    norm2_bwd_ms: f64 = 0,
    o_bwd_ms: f64 = 0,
    attn_bwd_ms: f64 = 0,
    qkv_bwd_ms: f64 = 0,
    norm1_bwd_ms: f64 = 0,
    embed_bwd_ms: f64 = 0,
    cast_ms: f64 = 0,
    clip_ms: f64 = 0,
    opt_ms: f64 = 0,
    opt_cast_ms: f64 = 0,

    fn mark(ctx: *tt.OsaiTtCtx, prev: *std.time.Instant, acc: *f64) !void {
        try checkTt(tt.osai_tt_sync(ctx), "prof sync");
        const now = try std.time.Instant.now();
        acc.* += @as(f64, @floatFromInt(now.since(prev.*))) / 1.0e6;
        prev.* = now;
    }

    fn print(self: StepProfile) void {
        const fwd_tot = self.embed_fwd_ms + self.norm1_fwd_ms + self.qkv_fwd_ms + self.attn_fwd_ms + self.o_fwd_ms +
            self.norm2_fwd_ms + self.gu_fwd_ms + self.swiglu_fwd_ms + self.down_fwd_ms;
        const bwd_tot = self.mlp_dw_dx_ms + self.swiglu_bwd_ms + self.gu_bwd_ms + self.norm2_bwd_ms +
            self.o_bwd_ms + self.attn_bwd_ms + self.qkv_bwd_ms + self.norm1_bwd_ms + self.embed_bwd_ms;
        const tot = fwd_tot + self.lm_head_ms + bwd_tot + self.cast_ms + self.clip_ms + self.opt_ms + self.opt_cast_ms;
        std.debug.print(
            "[PROFILE synced ms] total={d:.2}ms | FWD={d:.2}ms (emb={d:.2} n1={d:.2} qkv={d:.2} attn={d:.2} o={d:.2} n2={d:.2} gu={d:.2} sw={d:.2} dn={d:.2}) " ++
                "| LM={d:.2}ms | BWD={d:.2}ms (dn={d:.2} sw={d:.2} gu={d:.2} n2={d:.2} o={d:.2} attn={d:.2} qkv={d:.2} n1={d:.2} emb={d:.2}) " ++
                "| CAST={d:.2}ms | CLIP={d:.2}ms | OPT={d:.2}ms | OPT_CAST={d:.2}ms\n",
            .{
                tot, fwd_tot, self.embed_fwd_ms, self.norm1_fwd_ms, self.qkv_fwd_ms, self.attn_fwd_ms, self.o_fwd_ms,
                self.norm2_fwd_ms, self.gu_fwd_ms, self.swiglu_fwd_ms, self.down_fwd_ms,
                self.lm_head_ms,
                bwd_tot, self.mlp_dw_dx_ms, self.swiglu_bwd_ms, self.gu_bwd_ms, self.norm2_bwd_ms,
                self.o_bwd_ms, self.attn_bwd_ms, self.qkv_bwd_ms, self.norm1_bwd_ms, self.embed_bwd_ms,
                self.cast_ms, self.clip_ms, self.opt_ms, self.opt_cast_ms,
            },
        );
    }
};

const FuseCfg = struct {
    fuse_qkv: bool = false,
    fuse_gu: bool = false,
    attn_dt: tt.DType = .bf16,
    lp_act_dt: tt.DType = .bf16,
    xn_dt: tt.DType = .bf16,
    fid: tt.MathFidelity = .hifi2,
    attn_fid: tt.MathFidelity = .hifi2,
    lm_fid: tt.MathFidelity = .hifi2,
};

const LayerParams = struct {
    attn_norm: Param,
    sc_attn_w: ?Param,
    w_qkv: ?Param,
    wq: ?Param,
    wk: ?Param,
    wv: ?Param,
    w_stage: ?Param,
    w_kb: ?Param,
    w_ks: ?Param,
    w_vb: ?Param,
    w_vs: ?Param,
    wo: Param,
    mlp_norm: Param,
    sc_mlp_w: ?Param,
    w_gu: ?Param,
    w_gate: ?Param,
    w_up: ?Param,
    w_down: Param,

    fn deinit(self: *LayerParams, alloc: std.mem.Allocator) void {
        self.attn_norm.deinit(alloc);
        if (self.sc_attn_w) |*p| p.deinit(alloc);
        if (self.w_qkv) |*p| p.deinit(alloc);
        if (self.wq) |*p| p.deinit(alloc);
        if (self.wk) |*p| p.deinit(alloc);
        if (self.wv) |*p| p.deinit(alloc);
        if (self.w_stage) |*p| p.deinit(alloc);
        if (self.w_kb) |*p| p.deinit(alloc);
        if (self.w_ks) |*p| p.deinit(alloc);
        if (self.w_vb) |*p| p.deinit(alloc);
        if (self.w_vs) |*p| p.deinit(alloc);
        self.wo.deinit(alloc);
        self.mlp_norm.deinit(alloc);
        if (self.sc_mlp_w) |*p| p.deinit(alloc);
        if (self.w_gu) |*p| p.deinit(alloc);
        if (self.w_gate) |*p| p.deinit(alloc);
        if (self.w_up) |*p| p.deinit(alloc);
        self.w_down.deinit(alloc);
    }
};

const LayerActs = struct {
    layer_in: *tt.OsaiTtTensor,
    bar_in: ?*tt.OsaiTtTensor,
    bar_alphas: ?*tt.OsaiTtTensor,
    attn_in: ?*tt.OsaiTtTensor,
    xn1_raw: ?*tt.OsaiTtTensor,
    xn1: *tt.OsaiTtTensor,
    c_stage: ?*tt.OsaiTtTensor,
    q_pre: ?*tt.OsaiTtTensor,
    k_pre: ?*tt.OsaiTtTensor,
    q: *tt.OsaiTtTensor,
    k: *tt.OsaiTtTensor,
    v_raw: ?*tt.OsaiTtTensor,
    v: *tt.OsaiTtTensor,
    attn_out: *tt.OsaiTtTensor,
    probs: *tt.OsaiTtTensor,
    o_proj: *tt.OsaiTtTensor,
    h: *tt.OsaiTtTensor,
    xn2_raw: ?*tt.OsaiTtTensor,
    xn2: *tt.OsaiTtTensor,
    gu: ?*tt.OsaiTtTensor,
    gate: ?*tt.OsaiTtTensor,
    up: ?*tt.OsaiTtTensor,
    act: *tt.OsaiTtTensor,
    down: *tt.OsaiTtTensor,
    layer_out: *tt.OsaiTtTensor,

    fn init(ctx: *tt.OsaiTtCtx, batch: u32, t_len: u32, d: u32, q_dim: u32, kv_dim: u32, ff: u32, h: u32, hkv: u32, dh: u32, ex: ExtraOpts, step_idx: usize, bar_k: usize, use_fused_gqa_rope: bool, fc: FuseCfg) !LayerActs {
        const bt: u32 = batch * t_len;
        const sd = [_]u32{ bt, d };
        const sq = [_]u32{ bt, q_dim };
        const skv = [_]u32{ bt, kv_dim };
        const sq4 = [_]u32{ batch, h, t_len, dh };
        const sk4 = [_]u32{ batch, hkv, t_len, dh };
        const sff = [_]u32{ bt, ff };
        const s2ff = [_]u32{ bt, 2 * ff };
        const sp = [_]u32{ batch, h, t_len, t_len };
        const ss = [_]u32{ bt, @intCast(ex.tala_stage_dim) };
        const sba = [_]u32{ bt, @intCast(@max(bar_k, 1)) };
        const qkv_act_dt: tt.DType = if (use_fused_gqa_rope and !ex.qk_norm) fc.attn_dt else .bf16;
        const ao_dt: tt.DType = if (fc.fuse_qkv) fc.lp_act_dt else .bf16;
        const gu_dt: tt.DType = if (fc.fuse_gu) fc.lp_act_dt else .bf16;
        return .{
            .layer_in = try createEmpty(ctx, &sd, .bf16),
            .bar_in = if (bar_k > 0) try createEmpty(ctx, &sd, .bf16) else null,
            .bar_alphas = if (bar_k > 0) try createEmpty(ctx, &sba, .f32) else null,
            .attn_in = if (ex.x0_anchor and step_idx > 0) try createEmpty(ctx, &sd, .bf16) else null,
            .xn1_raw = if (ex.shortconv) try createEmpty(ctx, &sd, .bf16) else null,
            .xn1 = try createEmpty(ctx, &sd, fc.xn_dt),
            .c_stage = if (ex.tala) try createEmpty(ctx, &ss, .bf16) else null,
            .q_pre = if (ex.qk_norm) try createEmpty(ctx, &sq, .bf16) else null,
            .k_pre = if (ex.qk_norm) try createEmpty(ctx, &skv, .bf16) else null,
            .q = if (use_fused_gqa_rope) try createEmpty(ctx, &sq4, qkv_act_dt) else try createEmpty(ctx, &sq, .bf16),
            .k = if (use_fused_gqa_rope) try createEmpty(ctx, &sk4, qkv_act_dt) else try createEmpty(ctx, &skv, .bf16),
            .v_raw = if (ex.value_res and step_idx > 0) try createEmpty(ctx, &skv, .bf16) else null,
            .v = if (fc.fuse_qkv) try createEmpty(ctx, &sk4, qkv_act_dt) else try createEmpty(ctx, &skv, .bf16),
            .attn_out = try createEmpty(ctx, &sq, ao_dt),
            .probs = try createEmpty(ctx, &sp, qkv_act_dt),
            .o_proj = try createEmpty(ctx, &sd, .bf16),
            .h = try createEmpty(ctx, &sd, .bf16),
            .xn2_raw = if (ex.shortconv) try createEmpty(ctx, &sd, .bf16) else null,
            .xn2 = try createEmpty(ctx, &sd, fc.xn_dt),
            .gu = if (fc.fuse_gu) try createEmpty(ctx, &s2ff, gu_dt) else null,
            .gate = if (!fc.fuse_gu) try createEmpty(ctx, &sff, .bf16) else null,
            .up = if (!fc.fuse_gu) try createEmpty(ctx, &sff, .bf16) else null,
            .act = try createEmpty(ctx, &sff, gu_dt),
            .down = try createEmpty(ctx, &sd, .bf16),
            .layer_out = try createEmpty(ctx, &sd, .bf16),
        };
    }

    fn deinit(self: *LayerActs) void {
        tt.osai_tt_tensor_destroy(self.layer_in);
        if (self.bar_in) |p| tt.osai_tt_tensor_destroy(p);
        if (self.bar_alphas) |p| tt.osai_tt_tensor_destroy(p);
        if (self.attn_in) |p| tt.osai_tt_tensor_destroy(p);
        if (self.xn1_raw) |p| tt.osai_tt_tensor_destroy(p);
        tt.osai_tt_tensor_destroy(self.xn1);
        if (self.c_stage) |p| tt.osai_tt_tensor_destroy(p);
        if (self.q_pre) |p| tt.osai_tt_tensor_destroy(p);
        if (self.k_pre) |p| tt.osai_tt_tensor_destroy(p);
        tt.osai_tt_tensor_destroy(self.q);
        tt.osai_tt_tensor_destroy(self.k);
        if (self.v_raw) |p| tt.osai_tt_tensor_destroy(p);
        tt.osai_tt_tensor_destroy(self.v);
        tt.osai_tt_tensor_destroy(self.attn_out);
        tt.osai_tt_tensor_destroy(self.probs);
        tt.osai_tt_tensor_destroy(self.o_proj);
        tt.osai_tt_tensor_destroy(self.h);
        if (self.xn2_raw) |p| tt.osai_tt_tensor_destroy(p);
        tt.osai_tt_tensor_destroy(self.xn2);
        if (self.gu) |p| tt.osai_tt_tensor_destroy(p);
        if (self.gate) |p| tt.osai_tt_tensor_destroy(p);
        if (self.up) |p| tt.osai_tt_tensor_destroy(p);
        tt.osai_tt_tensor_destroy(self.act);
        tt.osai_tt_tensor_destroy(self.down);
        tt.osai_tt_tensor_destroy(self.layer_out);
    }
};

inline fn castMaybe(ctx: *tt.OsaiTtCtx, src: *const tt.OsaiTtTensor, dst_opt: ?*tt.OsaiTtTensor) !*const tt.OsaiTtTensor {
    if (dst_opt) |dst| {
        if (tt.osai_tt_tensor_dtype(src) == tt.osai_tt_tensor_dtype(dst)) return src;
        try checkTt(tt.osai_tt_cast(ctx, src, dst), "osai_tt_cast");
        return dst;
    }
    return src;
}

inline fn matmulPrecast(
    ctx: *tt.OsaiTtCtx,
    a: *const tt.OsaiTtTensor,
    b: *const tt.OsaiTtTensor,
    out: *tt.OsaiTtTensor,
    transpose_a: bool,
    transpose_b: bool,
    fidelity: tt.MathFidelity,
) !void {
    try checkTt(
        tt.osai_tt_matmul(ctx, a, b, out, @intFromBool(transpose_a), @intFromBool(transpose_b), @intFromEnum(fidelity)),
        "osai_tt_matmul",
    );
}

const TrainScratch = struct {
    x_final: *tt.OsaiTtTensor,
    dx_final: *tt.OsaiTtTensor,
    dx: *tt.OsaiTtTensor,
    d_act: *tt.OsaiTtTensor,
    d_gate: *tt.OsaiTtTensor,
    d_up: *tt.OsaiTtTensor,
    d_xn2: *tt.OsaiTtTensor,
    d_xn2_tmp: *tt.OsaiTtTensor,
    d_h_mlp: *tt.OsaiTtTensor,
    d_h: *tt.OsaiTtTensor,
    d_attn_out: *tt.OsaiTtTensor,
    dq: *tt.OsaiTtTensor,
    dk: *tt.OsaiTtTensor,
    dv: *tt.OsaiTtTensor,
    dq_pre: ?*tt.OsaiTtTensor,
    dk_pre: ?*tt.OsaiTtTensor,
    d_xn1: *tt.OsaiTtTensor,
    d_xn1_tmp: *tt.OsaiTtTensor,
    d_in_attn: *tt.OsaiTtTensor,
    // Optional TALA buffers
    tala_x0_norm: ?*tt.OsaiTtTensor,
    tala_c_base: ?*tt.OsaiTtTensor,
    tala_dc_base: ?*tt.OsaiTtTensor,
    tala_dc_base_tmp: ?*tt.OsaiTtTensor,
    tala_dc_stage: ?*tt.OsaiTtTensor,
    tala_dc_stage_tmp: ?*tt.OsaiTtTensor,
    tala_kv_tmp: ?*tt.OsaiTtTensor,
    tala_dx0_norm: ?*tt.OsaiTtTensor,
    tala_dx0: ?*tt.OsaiTtTensor,
    // Optional highway accumulators
    d_x0_anc: ?*tt.OsaiTtTensor,
    d_v0_acc: ?*tt.OsaiTtTensor,
    // Optional ShortConv4 / BlockAttnRes scratchpads
    d_xn1_sc: ?*tt.OsaiTtTensor,
    d_xn2_sc: ?*tt.OsaiTtTensor,
    g_sc: ?*tt.OsaiTtTensor,
    bar_d_states: [max_bar_states]?*tt.OsaiTtTensor,
    bar_d_tmp: [max_bar_states]?*tt.OsaiTtTensor,
    g_bar_q: ?*tt.OsaiTtTensor,
    // Optional fused QKV / GU buffers
    qkv_buf: ?*tt.OsaiTtTensor,
    d_qkv: ?*tt.OsaiTtTensor,
    d_gu: ?*tt.OsaiTtTensor,
    // Optional BFP8_B / BFP4_B execution cast scratchpads (reused across QKV / gate+up!)
    c_td_a: ?*tt.OsaiTtTensor,
    c_td_b: ?*tt.OsaiTtTensor,
    c_tq: ?*tt.OsaiTtTensor,
    c_tkv: ?*tt.OsaiTtTensor,
    c_tqkv: ?*tt.OsaiTtTensor,
    c_tff_a: ?*tt.OsaiTtTensor,
    c_tff_b: ?*tt.OsaiTtTensor,
    c_t2ff: ?*tt.OsaiTtTensor,
    c_tb: ?*tt.OsaiTtTensor,
    c_ts: ?*tt.OsaiTtTensor,
    // Optional gradient accumulation scratchpads (looped layers &/or grad_accum > 1)
    g_d: ?*tt.OsaiTtTensor,
    g_dq: ?*tt.OsaiTtTensor,
    g_dkv: ?*tt.OsaiTtTensor,
    g_dqkv: ?*tt.OsaiTtTensor,
    g_qd: ?*tt.OsaiTtTensor,
    g_dff: ?*tt.OsaiTtTensor,
    g_d2ff: ?*tt.OsaiTtTensor,
    g_ffd: ?*tt.OsaiTtTensor,
    g_dbase: ?*tt.OsaiTtTensor,
    g_dstage: ?*tt.OsaiTtTensor,
    g_bkv: ?*tt.OsaiTtTensor,
    g_skv: ?*tt.OsaiTtTensor,
    g_dv: ?*tt.OsaiTtTensor,
    g_vd: ?*tt.OsaiTtTensor,

    fn init(ctx: *tt.OsaiTtCtx, mcfg: ModelConfig, batch: usize, seq: usize, dtype: TrainDType, ex: ExtraOpts, need_accum: bool, need_ga: bool, fc: FuseCfg) !TrainScratch {
        const bt: u32 = @intCast(batch * seq);
        const d: u32 = @intCast(mcfg.d_model);
        const ff: u32 = @intCast(mcfg.d_ff);
        const v: u32 = @intCast(mcfg.vocab_size);
        const q_dim: u32 = @intCast(mcfg.qDim());
        const kv_dim: u32 = @intCast(mcfg.kvDim());
        const qkv_dim: u32 = q_dim + 2 * kv_dim;
        const db: u32 = @intCast(ex.tala_base_dim);
        const ds: u32 = @intCast(ex.tala_stage_dim);
        const has_tb = ex.hasTalaBase();
        const bar_bounds = computeBarBoundaries(mcfg);
        const n_bar_states: usize = if (ex.block_attn_res) (bar_bounds.len + 1) else 0;

        const s_td = [_]u32{ bt, d };
        const s_tq = [_]u32{ bt, q_dim };
        const s_tkv = [_]u32{ bt, kv_dim };
        const s_tqkv = [_]u32{ bt, qkv_dim };
        const s_tff = [_]u32{ bt, ff };
        const s_t2ff = [_]u32{ bt, 2 * ff };
        const s_tb = [_]u32{ bt, db };
        const s_ts = [_]u32{ bt, ds };
        const s_d = [_]u32{d};
        const s_4d = [_]u32{ 4, d };
        const s_dq = [_]u32{ d, q_dim };
        const s_dkv = [_]u32{ d, kv_dim };
        const s_dqkv = [_]u32{ d, qkv_dim };
        const s_qd = [_]u32{ q_dim, d };
        const s_dff = [_]u32{ d, ff };
        const s_d2ff = [_]u32{ d, 2 * ff };
        const s_ffd = [_]u32{ ff, d };
        const s_dbase = [_]u32{ d, db };
        const s_dstage = [_]u32{ d, ds };
        const s_bkv = [_]u32{ db, kv_dim };
        const s_skv = [_]u32{ ds, kv_dim };
        const s_dv = [_]u32{ d, v };
        const s_vd = [_]u32{ v, d };
        const is_lp = dtype.isLowPrecision();
        const cast_dt = dtype.ttDType();
        const d_act_dt: tt.DType = if (fc.fuse_gu) fc.lp_act_dt else .bf16;
        const d_ao_dt: tt.DType = if (fc.fuse_qkv) fc.attn_dt else .bf16;

        var bar_ds = [_]?*tt.OsaiTtTensor{null} ** max_bar_states;
        var bar_dt = [_]?*tt.OsaiTtTensor{null} ** max_bar_states;
        for (0..n_bar_states) |si| {
            bar_ds[si] = try createEmpty(ctx, &s_td, .bf16);
            bar_dt[si] = try createEmpty(ctx, &s_td, .bf16);
        }

        return .{
            .x_final = try createEmpty(ctx, &s_td, fc.xn_dt),
            .dx_final = try createEmpty(ctx, &s_td, .bf16),
            .dx = try createEmpty(ctx, &s_td, .bf16),
            .d_act = try createEmpty(ctx, &s_tff, d_act_dt),
            .d_gate = try createEmpty(ctx, &s_tff, .bf16),
            .d_up = try createEmpty(ctx, &s_tff, .bf16),
            .d_xn2 = try createEmpty(ctx, &s_td, .bf16),
            .d_xn2_tmp = try createEmpty(ctx, &s_td, .bf16),
            .d_h_mlp = try createEmpty(ctx, &s_td, .bf16),
            .d_h = try createEmpty(ctx, &s_td, .bf16),
            .d_attn_out = try createEmpty(ctx, &s_tq, d_ao_dt),
            .dq = try createEmpty(ctx, &s_tq, .bf16),
            .dk = try createEmpty(ctx, &s_tkv, .bf16),
            .dv = try createEmpty(ctx, &s_tkv, .bf16),
            .dq_pre = if (ex.qk_norm) try createEmpty(ctx, &s_tq, .bf16) else null,
            .dk_pre = if (ex.qk_norm) try createEmpty(ctx, &s_tkv, .bf16) else null,
            .d_xn1 = try createEmpty(ctx, &s_td, .bf16),
            .d_xn1_tmp = try createEmpty(ctx, &s_td, .bf16),
            .d_in_attn = try createEmpty(ctx, &s_td, .bf16),
            .tala_x0_norm = if (has_tb) try createEmpty(ctx, &s_td, .bf16) else null,
            .tala_c_base = if (has_tb) try createEmpty(ctx, &s_tb, .bf16) else null,
            .tala_dc_base = if (has_tb) try createEmpty(ctx, &s_tb, .bf16) else null,
            .tala_dc_base_tmp = if (has_tb) try createEmpty(ctx, &s_tb, .bf16) else null,
            .tala_dc_stage = if (ex.tala) try createEmpty(ctx, &s_ts, .bf16) else null,
            .tala_dc_stage_tmp = if (ex.tala) try createEmpty(ctx, &s_ts, .bf16) else null,
            .tala_kv_tmp = if (has_tb) try createEmpty(ctx, &s_tkv, .bf16) else null,
            .tala_dx0_norm = if (has_tb) try createEmpty(ctx, &s_td, .bf16) else null,
            .tala_dx0 = if (has_tb) try createEmpty(ctx, &s_td, .bf16) else null,
            .d_x0_anc = if (ex.x0_anchor) try createEmpty(ctx, &s_td, .bf16) else null,
            .d_v0_acc = if (ex.value_res) try createEmpty(ctx, &s_tkv, .bf16) else null,
            .d_xn1_sc = if (ex.shortconv) try createEmpty(ctx, &s_td, .bf16) else null,
            .d_xn2_sc = if (ex.shortconv) try createEmpty(ctx, &s_td, .bf16) else null,
            .g_sc = if (need_accum and ex.shortconv) try createEmpty(ctx, &s_4d, .bf16) else null,
            .bar_d_states = bar_ds,
            .bar_d_tmp = bar_dt,
            .g_bar_q = if (need_ga and ex.block_attn_res) try createEmpty(ctx, &s_d, .bf16) else null,
            .qkv_buf = if (fc.fuse_qkv) try createEmpty(ctx, &s_tqkv, fc.lp_act_dt) else null,
            .d_qkv = if (fc.fuse_qkv) try createEmpty(ctx, &s_tqkv, fc.lp_act_dt) else null,
            .d_gu = if (fc.fuse_gu) try createEmpty(ctx, &s_t2ff, fc.lp_act_dt) else null,
            .c_td_a = if (is_lp) try createEmpty(ctx, &s_td, cast_dt) else null,
            .c_td_b = if (is_lp) try createEmpty(ctx, &s_td, cast_dt) else null,
            .c_tq = if (is_lp) try createEmpty(ctx, &s_tq, cast_dt) else null,
            .c_tkv = if (is_lp) try createEmpty(ctx, &s_tkv, cast_dt) else null,
            .c_tqkv = if (is_lp and fc.fuse_qkv and fc.lp_act_dt != cast_dt) try createEmpty(ctx, &s_tqkv, cast_dt) else null,
            .c_tff_a = if (is_lp) try createEmpty(ctx, &s_tff, cast_dt) else null,
            .c_tff_b = if (is_lp) try createEmpty(ctx, &s_tff, cast_dt) else null,
            .c_t2ff = if (is_lp and fc.fuse_gu and fc.lp_act_dt != cast_dt) try createEmpty(ctx, &s_t2ff, cast_dt) else null,
            .c_tb = if (is_lp and has_tb) try createEmpty(ctx, &s_tb, cast_dt) else null,
            .c_ts = if (is_lp and ex.tala) try createEmpty(ctx, &s_ts, cast_dt) else null,
            .g_d = if (need_accum) try createEmpty(ctx, &s_d, .bf16) else null,
            .g_dq = if (need_accum) try createEmpty(ctx, &s_dq, .bf16) else null,
            .g_dkv = if (need_accum and ex.hasFullKv() and !fc.fuse_qkv) try createEmpty(ctx, &s_dkv, .bf16) else null,
            .g_dqkv = if (need_accum and fc.fuse_qkv) try createEmpty(ctx, &s_dqkv, .bf16) else null,
            .g_qd = if (need_accum) try createEmpty(ctx, &s_qd, .bf16) else null,
            .g_dff = if (need_accum and !fc.fuse_gu) try createEmpty(ctx, &s_dff, .bf16) else null,
            .g_d2ff = if (need_accum and fc.fuse_gu) try createEmpty(ctx, &s_d2ff, .bf16) else null,
            .g_ffd = if (need_accum) try createEmpty(ctx, &s_ffd, .bf16) else null,
            .g_dbase = if (need_ga and has_tb) try createEmpty(ctx, &s_dbase, .bf16) else null,
            .g_dstage = if (need_accum and ex.tala) try createEmpty(ctx, &s_dstage, .bf16) else null,
            .g_bkv = if (need_accum and has_tb) try createEmpty(ctx, &s_bkv, .bf16) else null,
            .g_skv = if (need_accum and ex.tala) try createEmpty(ctx, &s_skv, .bf16) else null,
            .g_dv = if (need_ga) try createEmpty(ctx, &s_dv, .bf16) else null,
            .g_vd = if (need_ga) try createEmpty(ctx, &s_vd, .bf16) else null,
        };
    }

    fn deinit(self: *TrainScratch) void {
        tt.osai_tt_tensor_destroy(self.x_final);
        tt.osai_tt_tensor_destroy(self.dx_final);
        tt.osai_tt_tensor_destroy(self.dx);
        tt.osai_tt_tensor_destroy(self.d_act);
        tt.osai_tt_tensor_destroy(self.d_gate);
        tt.osai_tt_tensor_destroy(self.d_up);
        tt.osai_tt_tensor_destroy(self.d_xn2);
        tt.osai_tt_tensor_destroy(self.d_xn2_tmp);
        tt.osai_tt_tensor_destroy(self.d_h_mlp);
        tt.osai_tt_tensor_destroy(self.d_h);
        tt.osai_tt_tensor_destroy(self.d_attn_out);
        tt.osai_tt_tensor_destroy(self.dq);
        tt.osai_tt_tensor_destroy(self.dk);
        tt.osai_tt_tensor_destroy(self.dv);
        if (self.dq_pre) |p| tt.osai_tt_tensor_destroy(p);
        if (self.dk_pre) |p| tt.osai_tt_tensor_destroy(p);
        tt.osai_tt_tensor_destroy(self.d_xn1);
        tt.osai_tt_tensor_destroy(self.d_xn1_tmp);
        tt.osai_tt_tensor_destroy(self.d_in_attn);
        if (self.tala_x0_norm) |p| tt.osai_tt_tensor_destroy(p);
        if (self.tala_c_base) |p| tt.osai_tt_tensor_destroy(p);
        if (self.tala_dc_base) |p| tt.osai_tt_tensor_destroy(p);
        if (self.tala_dc_base_tmp) |p| tt.osai_tt_tensor_destroy(p);
        if (self.tala_dc_stage) |p| tt.osai_tt_tensor_destroy(p);
        if (self.tala_dc_stage_tmp) |p| tt.osai_tt_tensor_destroy(p);
        if (self.tala_kv_tmp) |p| tt.osai_tt_tensor_destroy(p);
        if (self.tala_dx0_norm) |p| tt.osai_tt_tensor_destroy(p);
        if (self.tala_dx0) |p| tt.osai_tt_tensor_destroy(p);
        if (self.d_x0_anc) |p| tt.osai_tt_tensor_destroy(p);
        if (self.d_v0_acc) |p| tt.osai_tt_tensor_destroy(p);
        if (self.d_xn1_sc) |p| tt.osai_tt_tensor_destroy(p);
        if (self.d_xn2_sc) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_sc) |p| tt.osai_tt_tensor_destroy(p);
        for (self.bar_d_states) |opt| if (opt) |p| tt.osai_tt_tensor_destroy(p);
        for (self.bar_d_tmp) |opt| if (opt) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_bar_q) |p| tt.osai_tt_tensor_destroy(p);
        if (self.qkv_buf) |p| tt.osai_tt_tensor_destroy(p);
        if (self.d_qkv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.d_gu) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_td_a) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_td_b) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tq) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tkv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tqkv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tff_a) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tff_b) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_t2ff) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tb) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_ts) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_d) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dq) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dkv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dqkv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_qd) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dff) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_d2ff) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_ffd) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dbase) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dstage) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_bkv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_skv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_vd) |p| tt.osai_tt_tensor_destroy(p);
    }
};

fn runForwardOnly(
    ctx: *tt.OsaiTtCtx,
    mcfg: ModelConfig,
    exec_sched: []const usize,
    tok_emb: *const Param,
    tala_w_base: ?*const Param,
    bar_w_q: []const Param,
    layers: []const LayerParams,
    final_norm: *const Param,
    alpha_x0: []const f32,
    val_lam: []const f32,
    acts: []LayerActs,
    sc: *TrainScratch,
    input_tokens: []const u32,
    dev_inp_2d: ?*const tt.OsaiTtTensor,
    batch: usize,
    seq: usize,
    fc: FuseCfg,
    ex: ExtraOpts,
    prof: ?*StepProfile,
) !void {
    const bt: c_int = @intCast(batch * seq);
    const b_c: c_int = @intCast(batch);
    const t_c: c_int = @intCast(seq);
    const d: c_int = @intCast(mcfg.d_model);
    const h: c_int = @intCast(mcfg.n_heads);
    const hkv: c_int = @intCast(mcfg.n_kv_heads);
    const dh: c_int = @intCast(mcfg.head_dim);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(mcfg.head_dim)));
    const soft_flag: c_int = @intFromBool(mcfg.use_soft_swiglu);
    const fid = fc.fid;
    const exec_len = exec_sched.len;
    const has_tb = ex.hasTalaBase();
    const use_fused_gqa_rope = (mcfg.head_dim % 32 == 0);
    const bar_bounds = computeBarBoundaries(mcfg);

    var p_t: std.time.Instant = if (prof != null) try std.time.Instant.now() else undefined;

    if (dev_inp_2d) |id2| {
        try checkTt(tt.osai_tt_embed_fwd_dev(ctx, tok_emb.exec, id2, bt, d, acts[0].layer_in), "embed_fwd_dev");
    } else {
        try checkTt(tt.osai_tt_embed_fwd_fast(ctx, tok_emb.exec, input_tokens.ptr, bt, d, acts[0].layer_in), "embed_fwd_fast");
    }
    if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.embed_fwd_ms);

    const x0 = acts[0].layer_in;
    var c_base_cast: ?*const tt.OsaiTtTensor = null;
    if (has_tb) {
        try checkTt(tt.osai_tt_qk_norm_fwd(ctx, x0, sc.tala_x0_norm.?, 1, d, mcfg.rms_eps), "tala_x0_norm_fwd");
        const x0n_c = try castMaybe(ctx, sc.tala_x0_norm.?, sc.c_td_a);
        try matmulPrecast(ctx, x0n_c, tala_w_base.?.exec, sc.tala_c_base.?, false, false, fid);
        c_base_cast = try castMaybe(ctx, sc.tala_c_base.?, sc.c_tb);
    }

    var bar_states: [max_bar_states]*const tt.OsaiTtTensor = undefined;
    bar_states[0] = x0;
    var bar_count: usize = 1;

    for (exec_sched, 0..) |l, s| {
        const lp = &layers[l];
        const la = &acts[s];
        const next_in: *tt.OsaiTtTensor = if (s + 1 < exec_len) acts[s + 1].layer_in else la.layer_out;

        const base_in: *tt.OsaiTtTensor = if (ex.block_attn_res) blk: {
            if (bar_bounds.find(s)) |bi| {
                bar_states[bar_count] = la.layer_in;
                bar_count += 1;
                try checkTt(
                    tt.osai_tt_block_attn_res_fwd(
                        ctx,
                        &bar_states,
                        @intCast(bar_count),
                        bar_w_q[bi].exec,
                        la.bar_in.?,
                        la.bar_alphas.?,
                        mcfg.rms_eps,
                    ),
                    "block_attn_res_fwd",
                );
                break :blk la.bar_in.?;
            }
            break :blk la.layer_in;
        } else la.layer_in;

        const attn_in: *tt.OsaiTtTensor = if (ex.x0_anchor and s > 0) blk: {
            const a = alpha_x0[s];
            try checkTt(tt.osai_tt_axpby(ctx, 1.0 - a, base_in, a, x0, la.attn_in.?), "x0_anchor_fwd");
            break :blk la.attn_in.?;
        } else base_in;

        if (ex.shortconv) {
            try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, attn_in, lp.attn_norm.exec, la.xn1_raw.?, mcfg.rms_eps), "rmsnorm1_fwd");
            try checkTt(tt.osai_tt_shortconv4_fwd_batched(ctx, la.xn1_raw.?, lp.sc_attn_w.?.exec, la.xn1, b_c, t_c, d), "shortconv1_fwd");
        } else {
            try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, attn_in, lp.attn_norm.exec, la.xn1, mcfg.rms_eps), "rmsnorm1_fwd");
        }
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.norm1_fwd_ms);

        const xn1_c = try castMaybe(ctx, la.xn1, sc.c_td_a);
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);

        if (fc.fuse_qkv) {
            try matmulPrecast(ctx, xn1_c, lp.w_qkv.?.exec, sc.qkv_buf.?, false, false, fid);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.qkv_fwd_ms);
            try checkTt(
                tt.osai_tt_gqa_qkv_rope_causal_fwd_train_batched_ex(
                    ctx,
                    sc.qkv_buf.?,
                    la.q,
                    la.k,
                    la.v,
                    la.attn_out,
                    la.probs,
                    b_c,
                    t_c,
                    h,
                    hkv,
                    dh,
                    @intFromBool(ex.qk_norm),
                    mcfg.rms_eps,
                    mcfg.rope_theta,
                    attn_scale,
                    @intFromEnum(fc.attn_dt),
                    @intFromEnum(fc.attn_fid),
                ),
                "gqa_qkv_rope_fwd_batched_ex",
            );
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.attn_fwd_ms);
        } else {
            const q_dst = if (ex.qk_norm) la.q_pre.? else if (use_fused_gqa_rope) sc.d_attn_out else la.q;
            const k_dst = if (ex.qk_norm) la.k_pre.? else if (use_fused_gqa_rope) sc.dk else la.k;
            const v_dst = if (ex.value_res and s > 0) la.v_raw.? else la.v;

            try matmulPrecast(ctx, xn1_c, lp.wq.?.exec, q_dst, false, false, fid);
            if (ex.tala) {
                try matmulPrecast(ctx, xn1_c, lp.w_stage.?.exec, la.c_stage.?, false, false, fid);
                const cs_c = try castMaybe(ctx, la.c_stage.?, sc.c_ts);
                const cb_c = c_base_cast.?;
                try matmulPrecast(ctx, cb_c, lp.w_kb.?.exec, k_dst, false, false, fid);
                try matmulPrecast(ctx, cs_c, lp.w_ks.?.exec, sc.tala_kv_tmp.?, false, false, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, k_dst, sc.tala_kv_tmp.?), "tala_k_add");

                try matmulPrecast(ctx, cb_c, lp.w_vb.?.exec, v_dst, false, false, fid);
                try matmulPrecast(ctx, cs_c, lp.w_vs.?.exec, sc.tala_kv_tmp.?, false, false, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, v_dst, sc.tala_kv_tmp.?), "tala_v_add");
            } else if (ex.tala_res) {
                const cb_c = c_base_cast.?;
                try matmulPrecast(ctx, xn1_c, lp.wk.?.exec, k_dst, false, false, fid);
                try matmulPrecast(ctx, cb_c, lp.w_kb.?.exec, sc.tala_kv_tmp.?, false, false, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, k_dst, sc.tala_kv_tmp.?), "tala_res_k_add");

                try matmulPrecast(ctx, xn1_c, lp.wv.?.exec, v_dst, false, false, fid);
                try matmulPrecast(ctx, cb_c, lp.w_vb.?.exec, sc.tala_kv_tmp.?, false, false, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, v_dst, sc.tala_kv_tmp.?), "tala_res_v_add");
            } else {
                try matmulPrecast(ctx, xn1_c, lp.wk.?.exec, k_dst, false, false, fid);
                try matmulPrecast(ctx, xn1_c, lp.wv.?.exec, v_dst, false, false, fid);
            }
            if (ex.value_res and s > 0) {
                const lam = val_lam[s];
                try checkTt(tt.osai_tt_axpby(ctx, 1.0 - lam, la.v_raw.?, lam, acts[0].v, la.v), "value_res_fwd");
            }
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.qkv_fwd_ms);

            if (use_fused_gqa_rope) {
                try checkTt(
                    tt.osai_tt_gqa_rope_causal_fwd_train_batched_ex(
                        ctx,
                        q_dst,
                        k_dst,
                        la.v,
                        la.q,
                        la.k,
                        la.attn_out,
                        la.probs,
                        b_c,
                        t_c,
                        h,
                        hkv,
                        dh,
                        @intFromBool(ex.qk_norm),
                        mcfg.rms_eps,
                        mcfg.rope_theta,
                        attn_scale,
                        @intFromEnum(fc.attn_dt),
                        @intFromEnum(fc.attn_fid),
                    ),
                    "gqa_rope_fwd_batched_ex",
                );
            } else {
                if (ex.qk_norm) {
                    try checkTt(tt.osai_tt_qk_norm_fwd(ctx, la.q_pre.?, la.q, h, dh, mcfg.rms_eps), "q_norm_fwd");
                    try checkTt(tt.osai_tt_qk_norm_fwd(ctx, la.k_pre.?, la.k, hkv, dh, mcfg.rms_eps), "k_norm_fwd");
                }
                try checkTt(tt.osai_tt_rope_half_split_fwd_batched(ctx, la.q, la.q, b_c, t_c, h, dh, mcfg.rope_theta), "rope_q_fwd");
                try checkTt(tt.osai_tt_rope_half_split_fwd_batched(ctx, la.k, la.k, b_c, t_c, hkv, dh, mcfg.rope_theta), "rope_k_fwd");
                try checkTt(
                    tt.osai_tt_gqa_causal_fwd_train_batched(ctx, la.q, la.k, la.v, la.attn_out, la.probs, b_c, t_c, h, hkv, dh, attn_scale),
                    "gqa_fwd_batched",
                );
            }
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.attn_fwd_ms);
        }

        const ao_c = try castMaybe(ctx, la.attn_out, sc.c_tq);
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);
        try matmulPrecast(ctx, ao_c, lp.wo.exec, la.o_proj, false, false, fid);
        try checkTt(tt.osai_tt_add(ctx, attn_in, la.o_proj, la.h), "res1_add");
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.o_fwd_ms);

        if (ex.shortconv) {
            try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, la.h, lp.mlp_norm.exec, la.xn2_raw.?, mcfg.rms_eps), "rmsnorm2_fwd");
            try checkTt(tt.osai_tt_shortconv4_fwd_batched(ctx, la.xn2_raw.?, lp.sc_mlp_w.?.exec, la.xn2, b_c, t_c, d), "shortconv2_fwd");
        } else {
            try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, la.h, lp.mlp_norm.exec, la.xn2, mcfg.rms_eps), "rmsnorm2_fwd");
        }
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.norm2_fwd_ms);

        const xn2_c = try castMaybe(ctx, la.xn2, sc.c_td_a);
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);

        if (fc.fuse_gu) {
            try matmulPrecast(ctx, xn2_c, lp.w_gu.?.exec, la.gu.?, false, false, fid);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.gu_fwd_ms);
            try checkTt(tt.osai_tt_metal_swiglu_fwd_fused_gu(ctx, la.gu.?, la.act, soft_flag), "swiglu_fwd_fused_gu");
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.swiglu_fwd_ms);
        } else {
            try matmulPrecast(ctx, xn2_c, lp.w_gate.?.exec, la.gate.?, false, false, fid);
            try matmulPrecast(ctx, xn2_c, lp.w_up.?.exec, la.up.?, false, false, fid);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.gu_fwd_ms);
            if (mcfg.use_soft_swiglu) {
                try checkTt(tt.osai_tt_swiglu_fwd(ctx, la.gate.?, la.up.?, la.act, soft_flag), "soft_swiglu_fwd");
            } else {
                try checkTt(tt.osai_tt_metal_silu_mul_bf16(ctx, la.gate.?, la.up.?, la.act), "metal_silu_mul_fwd");
            }
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.swiglu_fwd_ms);
        }

        const act_c = try castMaybe(ctx, la.act, sc.c_tff_a);
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);
        try matmulPrecast(ctx, act_c, lp.w_down.exec, la.down, false, false, fid);
        try checkTt(tt.osai_tt_add(ctx, la.h, la.down, next_in), "res2_add");
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.down_fwd_ms);
    }

    const last_out = acts[exec_len - 1].layer_out;
    try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, last_out, final_norm.exec, sc.x_final, mcfg.rms_eps), "final_norm_fwd");
    if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.norm2_fwd_ms);
}

fn runTrainMicrobatchFwdBwd(
    ctx: *tt.OsaiTtCtx,
    mcfg: ModelConfig,
    exec_sched: []const usize,
    tok_emb: *Param,
    tala_w_base: ?*Param,
    bar_w_q: []Param,
    layers: []LayerParams,
    final_norm: *Param,
    lm_head: *Param,
    alpha_x0: []const f32,
    d_alpha_x0: []f32,
    val_lam: []const f32,
    d_val_lam: []f32,
    acts: []LayerActs,
    sc: *TrainScratch,
    grad_written: []bool,
    input_tokens: []const u32,
    target_tokens: []const u32,
    dev_inp_2d: ?*const tt.OsaiTtTensor,
    dev_inp_4d: ?*const tt.OsaiTtTensor,
    dev_tgt: ?*const tt.OsaiTtTensor,
    dev_loss: ?*tt.OsaiTtTensor,
    batch: usize,
    seq: usize,
    ce_chunk: usize,
    fc: FuseCfg,
    ex: ExtraOpts,
    loss_scale: f32,
    accum_outer: bool,
    prof: ?*StepProfile,
) !f32 {
    const bt: c_int = @intCast(batch * seq);
    const b_c: c_int = @intCast(batch);
    const t_c: c_int = @intCast(seq);
    const d: c_int = @intCast(mcfg.d_model);
    const v: c_int = @intCast(mcfg.vocab_size);
    const h: c_int = @intCast(mcfg.n_heads);
    const hkv: c_int = @intCast(mcfg.n_kv_heads);
    const dh: c_int = @intCast(mcfg.head_dim);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(mcfg.head_dim)));
    const soft_flag: c_int = @intFromBool(mcfg.use_soft_swiglu);
    const fid = fc.fid;
    const lm_fid = fc.lm_fid;
    const exec_len = exec_sched.len;
    const has_tb = ex.hasTalaBase();
    const use_fused_gqa_rope = (mcfg.head_dim % 32 == 0);
    const bar_bounds = computeBarBoundaries(mcfg);
    const n_bar_states: usize = if (ex.block_attn_res) (bar_bounds.len + 1) else 0;

    try runForwardOnly(ctx, mcfg, exec_sched, tok_emb, tala_w_base, bar_w_q, layers, final_norm, alpha_x0, val_lam, acts, sc, input_tokens, dev_inp_2d, batch, seq, fc, ex, prof);

    var p_t: std.time.Instant = if (prof != null) try std.time.Instant.now() else undefined;

    var loss: f32 = 0.0;
    const lm_dw_dst = if (accum_outer) sc.g_dv.? else lm_head.grad;
    if (dev_tgt != null and dev_loss != null) {
        try checkTt(
            tt.osai_tt_lm_head_ce_chunked_fwd_bwd_dev(
                ctx,
                sc.x_final,
                lm_head.exec,
                dev_tgt.?,
                bt,
                d,
                v,
                @intCast(ce_chunk),
                mcfg.logit_softcap,
                @intFromEnum(lm_fid),
                sc.dx_final,
                lm_dw_dst,
                dev_loss.?,
            ),
            "lm_head_ce_chunked_fwd_bwd_dev",
        );
    } else {
        try checkTt(
            tt.osai_tt_lm_head_ce_chunked_fwd_bwd(
                ctx,
                sc.x_final,
                lm_head.exec,
                target_tokens.ptr,
                bt,
                d,
                v,
                @intCast(ce_chunk),
                mcfg.logit_softcap,
                @intFromEnum(lm_fid),
                sc.dx_final,
                lm_dw_dst,
                &loss,
            ),
            "lm_head_ce_chunked_fwd_bwd",
        );
        if (std.math.isNan(loss) or std.math.isInf(loss)) return error.LossDiverged;
    }
    if (loss_scale != 1.0) {
        try checkTt(tt.osai_tt_scale_inplace(ctx, sc.dx_final, loss_scale), "scale dx_final");
        try checkTt(tt.osai_tt_scale_inplace(ctx, lm_dw_dst, loss_scale), "scale lm_head grad");
    }
    if (accum_outer) try checkTt(tt.osai_tt_add_inplace(ctx, lm_head.grad, lm_dw_dst), "accum lm_head grad");
    if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.lm_head_ms);

    const last_out = acts[exec_len - 1].layer_out;
    const fn_dst = if (accum_outer) sc.g_d.? else final_norm.grad;
    try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, last_out, final_norm.exec, sc.dx_final, sc.dx, fn_dst, mcfg.rms_eps), "final_norm_bwd");
    if (accum_outer) try checkTt(tt.osai_tt_add_inplace(ctx, final_norm.grad, fn_dst), "accum final_norm grad");
    if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.norm2_bwd_ms);

    const x0 = acts[0].layer_in;
    if (has_tb) try checkTt(tt.osai_tt_zero(ctx, sc.tala_dc_base.?), "zero tala_dc_base");
    if (ex.x0_anchor) try checkTt(tt.osai_tt_zero(ctx, sc.d_x0_anc.?), "zero d_x0_anc");
    if (ex.value_res) try checkTt(tt.osai_tt_zero(ctx, sc.d_v0_acc.?), "zero d_v0_acc");
    var bar_states_fwd: [max_bar_states]*const tt.OsaiTtTensor = undefined;
    var bar_d_tmp_ptrs: [max_bar_states]*tt.OsaiTtTensor = undefined;
    if (ex.block_attn_res) {
        bar_states_fwd[0] = acts[0].layer_in;
        for (bar_bounds.slice(), 0..) |pos, bi| {
            bar_states_fwd[bi + 1] = acts[pos].layer_in;
        }
        for (0..n_bar_states) |si| {
            try checkTt(tt.osai_tt_zero(ctx, sc.bar_d_states[si].?), "zero bar_d_state");
            bar_d_tmp_ptrs[si] = sc.bar_d_tmp[si].?;
        }
    }

    const c_base_cast: ?*const tt.OsaiTtTensor = if (has_tb) try castMaybe(ctx, sc.tala_c_base.?, sc.c_tb) else null;

    var rev = exec_len;
    while (rev > 0) {
        rev -= 1;
        const l = exec_sched[rev];
        const lp = &layers[l];
        const la = &acts[rev];
        const accum = grad_written[l];
        const bar_b_opt: ?usize = if (ex.block_attn_res) bar_bounds.find(rev) else null;
        const base_in = if (bar_b_opt != null) la.bar_in.? else la.layer_in;
        const attn_in = if (ex.x0_anchor and rev > 0) la.attn_in.? else base_in;

        const dx_c = try castMaybe(ctx, sc.dx, sc.c_td_a);
        const act_c = try castMaybe(ctx, la.act, sc.c_tff_a);
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);
        const w_down_dst = if (accum) sc.g_ffd.? else lp.w_down.grad;
        try matmulPrecast(ctx, act_c, dx_c, w_down_dst, true, false, fid);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_down.grad, w_down_dst), "accum w_down");
        try matmulPrecast(ctx, dx_c, lp.w_down.exec, sc.d_act, false, true, fid);
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.mlp_dw_dx_ms);

        if (fc.fuse_gu) {
            try checkTt(tt.osai_tt_metal_swiglu_bwd_fused_gu(ctx, la.gu.?, sc.d_act, sc.d_gu.?, soft_flag), "swiglu_bwd_fused_gu");
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.swiglu_bwd_ms);
            const xn2_c = try castMaybe(ctx, la.xn2, sc.c_td_a);
            const dgu_c = try castMaybe(ctx, sc.d_gu.?, sc.c_t2ff);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);
            const w_gu_dst = if (accum) sc.g_d2ff.? else lp.w_gu.?.grad;
            try matmulPrecast(ctx, xn2_c, dgu_c, w_gu_dst, true, false, fid);
            if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_gu.?.grad, w_gu_dst), "accum w_gu");
            try matmulPrecast(ctx, dgu_c, lp.w_gu.?.exec, sc.d_xn2, false, true, fid);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.gu_bwd_ms);
        } else {
            try checkTt(tt.osai_tt_swiglu_bwd(ctx, la.gate.?, la.up.?, sc.d_act, sc.d_gate, sc.d_up, soft_flag), "swiglu_bwd");
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.swiglu_bwd_ms);
            const xn2_c = try castMaybe(ctx, la.xn2, sc.c_td_a);
            const dg_c = try castMaybe(ctx, sc.d_gate, sc.c_tff_a);
            const du_c = try castMaybe(ctx, sc.d_up, sc.c_tff_b);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);
            const w_gate_dst = if (accum) sc.g_dff.? else lp.w_gate.?.grad;
            try matmulPrecast(ctx, xn2_c, dg_c, w_gate_dst, true, false, fid);
            if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_gate.?.grad, w_gate_dst), "accum w_gate");
            const w_up_dst = if (accum) sc.g_dff.? else lp.w_up.?.grad;
            try matmulPrecast(ctx, xn2_c, du_c, w_up_dst, true, false, fid);
            if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_up.?.grad, w_up_dst), "accum w_up");
            try matmulPrecast(ctx, dg_c, lp.w_gate.?.exec, sc.d_xn2, false, true, fid);
            try matmulPrecast(ctx, du_c, lp.w_up.?.exec, sc.d_xn2_tmp, false, true, fid);
            try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn2, sc.d_xn2_tmp), "dxn2_add");
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.gu_bwd_ms);
        }

        const d_xn2_norm: *tt.OsaiTtTensor = if (ex.shortconv) blk: {
            const sc2_dst = if (accum) sc.g_sc.? else lp.sc_mlp_w.?.grad;
            try checkTt(tt.osai_tt_shortconv4_bwd_batched(ctx, la.xn2_raw.?, lp.sc_mlp_w.?.exec, sc.d_xn2, sc.d_xn2_sc.?, sc2_dst, b_c, t_c, d), "shortconv2_bwd");
            if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.sc_mlp_w.?.grad, sc2_dst), "accum sc_mlp");
            break :blk sc.d_xn2_sc.?;
        } else sc.d_xn2;

        const mn_dst = if (accum) sc.g_d.? else lp.mlp_norm.grad;
        try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, la.h, lp.mlp_norm.exec, d_xn2_norm, sc.d_h_mlp, mn_dst, mcfg.rms_eps), "rmsnorm2_bwd");
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.mlp_norm.grad, mn_dst), "accum mlp_norm");
        try checkTt(tt.osai_tt_add(ctx, sc.dx, sc.d_h_mlp, sc.d_h), "dh_add");
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.norm2_bwd_ms);

        // Attention backward
        const dh_c = try castMaybe(ctx, sc.d_h, sc.c_td_a);
        const ao_c = try castMaybe(ctx, la.attn_out, sc.c_tq);
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);
        const wo_dst = if (accum) sc.g_qd.? else lp.wo.grad;
        try matmulPrecast(ctx, ao_c, dh_c, wo_dst, true, false, fid);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wo.grad, wo_dst), "accum wo");
        try matmulPrecast(ctx, dh_c, lp.wo.exec, sc.d_attn_out, false, true, fid);
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.o_bwd_ms);

        if (fc.fuse_qkv) {
            try checkTt(
                tt.osai_tt_gqa_qkv_rope_causal_bwd_batched_ex(
                    ctx,
                    la.q,
                    la.k,
                    la.v,
                    la.q_pre,
                    la.k_pre,
                    la.probs,
                    sc.d_attn_out,
                    sc.d_qkv.?,
                    b_c,
                    t_c,
                    h,
                    hkv,
                    dh,
                    @intFromBool(ex.qk_norm),
                    mcfg.rms_eps,
                    mcfg.rope_theta,
                    attn_scale,
                    @intFromEnum(fc.attn_dt),
                    @intFromEnum(fc.attn_fid),
                ),
                "gqa_qkv_rope_bwd_batched_ex",
            );
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.attn_bwd_ms);
            const xn1_c = try castMaybe(ctx, la.xn1, sc.c_td_a);
            const dqkv_c = try castMaybe(ctx, sc.d_qkv.?, sc.c_tqkv);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);
            const wqkv_dst = if (accum) sc.g_dqkv.? else lp.w_qkv.?.grad;
            try matmulPrecast(ctx, xn1_c, dqkv_c, wqkv_dst, true, false, fid);
            if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_qkv.?.grad, wqkv_dst), "accum w_qkv");
            try matmulPrecast(ctx, dqkv_c, lp.w_qkv.?.exec, sc.d_xn1, false, true, fid);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.qkv_bwd_ms);
        } else {
            var dq_use: *tt.OsaiTtTensor = sc.dq;
            var dk_use: *tt.OsaiTtTensor = sc.dk;
            if (use_fused_gqa_rope) {
                try checkTt(
                    tt.osai_tt_gqa_rope_causal_bwd_batched_ex(
                        ctx,
                        la.q,
                        la.k,
                        la.q_pre,
                        la.k_pre,
                        la.v,
                        la.probs,
                        sc.d_attn_out,
                        sc.dq,
                        sc.dk,
                        sc.dv,
                        b_c,
                        t_c,
                        h,
                        hkv,
                        dh,
                        @intFromBool(ex.qk_norm),
                        mcfg.rms_eps,
                        mcfg.rope_theta,
                        attn_scale,
                        @intFromEnum(fc.attn_dt),
                        @intFromEnum(fc.attn_fid),
                    ),
                    "gqa_rope_bwd_batched_ex",
                );
                if (ex.value_res) {
                    if (rev > 0) {
                        const lam = val_lam[rev];
                        var d_v0: f32 = 0.0;
                        var d_vr: f32 = 0.0;
                        try checkTt(tt.osai_tt_dot_f32(ctx, sc.dv, acts[0].v, &d_v0), "vres_dot_v0");
                        try checkTt(tt.osai_tt_dot_f32(ctx, sc.dv, la.v_raw.?, &d_vr), "vres_dot_vr");
                        d_val_lam[rev] += (d_v0 - d_vr);
                        try checkTt(tt.osai_tt_axpby(ctx, 1.0, sc.d_v0_acc.?, lam, sc.dv, sc.d_v0_acc.?), "vres_acc_v0");
                        try checkTt(tt.osai_tt_scale_inplace(ctx, sc.dv, 1.0 - lam), "vres_scale_dv");
                    } else {
                        try checkTt(tt.osai_tt_add_inplace(ctx, sc.dv, sc.d_v0_acc.?), "vres_add_v0");
                    }
                }
            } else {
                try checkTt(
                    tt.osai_tt_gqa_causal_bwd_batched(ctx, la.q, la.k, la.v, la.probs, sc.d_attn_out, sc.dq, sc.dk, sc.dv, b_c, t_c, h, hkv, dh, attn_scale),
                    "gqa_bwd_batched",
                );
                if (ex.value_res) {
                    if (rev > 0) {
                        const lam = val_lam[rev];
                        var d_v0: f32 = 0.0;
                        var d_vr: f32 = 0.0;
                        try checkTt(tt.osai_tt_dot_f32(ctx, sc.dv, acts[0].v, &d_v0), "vres_dot_v0");
                        try checkTt(tt.osai_tt_dot_f32(ctx, sc.dv, la.v_raw.?, &d_vr), "vres_dot_vr");
                        d_val_lam[rev] += (d_v0 - d_vr);
                        try checkTt(tt.osai_tt_axpby(ctx, 1.0, sc.d_v0_acc.?, lam, sc.dv, sc.d_v0_acc.?), "vres_acc_v0");
                        try checkTt(tt.osai_tt_scale_inplace(ctx, sc.dv, 1.0 - lam), "vres_scale_dv");
                    } else {
                        try checkTt(tt.osai_tt_add_inplace(ctx, sc.dv, sc.d_v0_acc.?), "vres_add_v0");
                    }
                }
                try checkTt(tt.osai_tt_rope_half_split_bwd_batched(ctx, sc.dq, sc.dq, b_c, t_c, h, dh, mcfg.rope_theta), "rope_q_bwd");
                try checkTt(tt.osai_tt_rope_half_split_bwd_batched(ctx, sc.dk, sc.dk, b_c, t_c, hkv, dh, mcfg.rope_theta), "rope_k_bwd");
                if (ex.qk_norm) {
                    try checkTt(tt.osai_tt_qk_norm_bwd(ctx, la.q_pre.?, sc.dq, sc.dq_pre.?, h, dh, mcfg.rms_eps), "q_norm_bwd");
                    try checkTt(tt.osai_tt_qk_norm_bwd(ctx, la.k_pre.?, sc.dk, sc.dk_pre.?, hkv, dh, mcfg.rms_eps), "k_norm_bwd");
                    dq_use = sc.dq_pre.?;
                    dk_use = sc.dk_pre.?;
                }
            }
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.attn_bwd_ms);

            const xn1_c = try castMaybe(ctx, la.xn1, sc.c_td_a);
            const dq_c = try castMaybe(ctx, dq_use, sc.c_tq);
            const dk_c = try castMaybe(ctx, dk_use, sc.c_tkv);
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.cast_ms);
            const wq_dst = if (accum) sc.g_dq.? else lp.wq.?.grad;
            try matmulPrecast(ctx, xn1_c, dq_c, wq_dst, true, false, fid);
            if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wq.?.grad, wq_dst), "accum wq");
            try matmulPrecast(ctx, dq_c, lp.wq.?.exec, sc.d_xn1, false, true, fid);

            if (ex.tala) {
                const cb_c = c_base_cast.?;
                const cs_c = try castMaybe(ctx, la.c_stage.?, sc.c_ts);
                const wkb_dst = if (accum) sc.g_bkv.? else lp.w_kb.?.grad;
                try matmulPrecast(ctx, cb_c, dk_c, wkb_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_kb.?.grad, wkb_dst), "accum w_kb");
                const wks_dst = if (accum) sc.g_skv.? else lp.w_ks.?.grad;
                try matmulPrecast(ctx, cs_c, dk_c, wks_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_ks.?.grad, wks_dst), "accum w_ks");
                try matmulPrecast(ctx, dk_c, lp.w_kb.?.exec, sc.tala_dc_base_tmp.?, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.tala_dc_base.?, sc.tala_dc_base_tmp.?), "tala_acc_dcb_k");
                try matmulPrecast(ctx, dk_c, lp.w_ks.?.exec, sc.tala_dc_stage.?, false, true, fid);

                const dv_c = try castMaybe(ctx, sc.dv, sc.c_tkv);
                const wvb_dst = if (accum) sc.g_bkv.? else lp.w_vb.?.grad;
                try matmulPrecast(ctx, cb_c, dv_c, wvb_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_vb.?.grad, wvb_dst), "accum w_vb");
                const wvs_dst = if (accum) sc.g_skv.? else lp.w_vs.?.grad;
                try matmulPrecast(ctx, cs_c, dv_c, wvs_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_vs.?.grad, wvs_dst), "accum w_vs");
                try matmulPrecast(ctx, dv_c, lp.w_vb.?.exec, sc.tala_dc_base_tmp.?, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.tala_dc_base.?, sc.tala_dc_base_tmp.?), "tala_acc_dcb_v");
                try matmulPrecast(ctx, dv_c, lp.w_vs.?.exec, sc.tala_dc_stage_tmp.?, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.tala_dc_stage.?, sc.tala_dc_stage_tmp.?), "tala_acc_dcs_v");

                const dcs_c = try castMaybe(ctx, sc.tala_dc_stage.?, sc.c_ts);
                const ws_dst = if (accum) sc.g_dstage.? else lp.w_stage.?.grad;
                try matmulPrecast(ctx, xn1_c, dcs_c, ws_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_stage.?.grad, ws_dst), "accum w_stage");
                try matmulPrecast(ctx, dcs_c, lp.w_stage.?.exec, sc.d_xn1_tmp, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn1, sc.d_xn1_tmp), "dxn1_add_tala");
            } else if (ex.tala_res) {
                const cb_c = c_base_cast.?;
                const wk_dst = if (accum) sc.g_dkv.? else lp.wk.?.grad;
                try matmulPrecast(ctx, xn1_c, dk_c, wk_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wk.?.grad, wk_dst), "accum wk");
                try matmulPrecast(ctx, dk_c, lp.wk.?.exec, sc.d_xn1_tmp, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn1, sc.d_xn1_tmp), "dxn1_add_k");
                const wkb_dst = if (accum) sc.g_bkv.? else lp.w_kb.?.grad;
                try matmulPrecast(ctx, cb_c, dk_c, wkb_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_kb.?.grad, wkb_dst), "accum w_kb");
                try matmulPrecast(ctx, dk_c, lp.w_kb.?.exec, sc.tala_dc_base_tmp.?, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.tala_dc_base.?, sc.tala_dc_base_tmp.?), "tala_res_acc_dcb_k");

                const dv_c = try castMaybe(ctx, sc.dv, sc.c_tkv);
                const wv_dst = if (accum) sc.g_dkv.? else lp.wv.?.grad;
                try matmulPrecast(ctx, xn1_c, dv_c, wv_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wv.?.grad, wv_dst), "accum wv");
                try matmulPrecast(ctx, dv_c, lp.wv.?.exec, sc.d_xn1_tmp, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn1, sc.d_xn1_tmp), "dxn1_add_v");
                const wvb_dst = if (accum) sc.g_bkv.? else lp.w_vb.?.grad;
                try matmulPrecast(ctx, cb_c, dv_c, wvb_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_vb.?.grad, wvb_dst), "accum w_vb");
                try matmulPrecast(ctx, dv_c, lp.w_vb.?.exec, sc.tala_dc_base_tmp.?, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.tala_dc_base.?, sc.tala_dc_base_tmp.?), "tala_res_acc_dcb_v");
            } else {
                const wk_dst = if (accum) sc.g_dkv.? else lp.wk.?.grad;
                try matmulPrecast(ctx, xn1_c, dk_c, wk_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wk.?.grad, wk_dst), "accum wk");
                try matmulPrecast(ctx, dk_c, lp.wk.?.exec, sc.d_xn1_tmp, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn1, sc.d_xn1_tmp), "dxn1_add_k");

                const dv_c = try castMaybe(ctx, sc.dv, sc.c_tkv);
                const wv_dst = if (accum) sc.g_dkv.? else lp.wv.?.grad;
                try matmulPrecast(ctx, xn1_c, dv_c, wv_dst, true, false, fid);
                if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wv.?.grad, wv_dst), "accum wv");
                try matmulPrecast(ctx, dv_c, lp.wv.?.exec, sc.d_xn1_tmp, false, true, fid);
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn1, sc.d_xn1_tmp), "dxn1_add_v");
            }
            if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.qkv_bwd_ms);
        }

        const d_xn1_norm: *tt.OsaiTtTensor = if (ex.shortconv) blk: {
            const sc1_dst = if (accum) sc.g_sc.? else lp.sc_attn_w.?.grad;
            try checkTt(tt.osai_tt_shortconv4_bwd_batched(ctx, la.xn1_raw.?, lp.sc_attn_w.?.exec, sc.d_xn1, sc.d_xn1_sc.?, sc1_dst, b_c, t_c, d), "shortconv1_bwd");
            if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.sc_attn_w.?.grad, sc1_dst), "accum sc_attn");
            break :blk sc.d_xn1_sc.?;
        } else sc.d_xn1;

        const an_dst = if (accum) sc.g_d.? else lp.attn_norm.grad;
        try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, attn_in, lp.attn_norm.exec, d_xn1_norm, sc.d_in_attn, an_dst, mcfg.rms_eps), "rmsnorm1_bwd");
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.attn_norm.grad, an_dst), "accum attn_norm");
        try checkTt(tt.osai_tt_add(ctx, sc.d_h, sc.d_in_attn, sc.dx), "dx_add");
        if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.norm1_bwd_ms);

        if (ex.x0_anchor and rev > 0) {
            const a = alpha_x0[rev];
            var d_x0: f32 = 0.0;
            var d_li: f32 = 0.0;
            try checkTt(tt.osai_tt_dot_f32(ctx, sc.dx, x0, &d_x0), "x0_dot_x0");
            try checkTt(tt.osai_tt_dot_f32(ctx, sc.dx, base_in, &d_li), "x0_dot_li");
            d_alpha_x0[rev] += (d_x0 - d_li);
            try checkTt(tt.osai_tt_axpby(ctx, 1.0, sc.d_x0_anc.?, a, sc.dx, sc.d_x0_anc.?), "x0_acc");
            try checkTt(tt.osai_tt_scale_inplace(ctx, sc.dx, 1.0 - a), "x0_scale_dx");
        }
        if (bar_b_opt) |bi| {
            const k_s = bi + 2;
            const bq_dst = if (accum_outer) sc.g_bar_q.? else bar_w_q[bi].grad;
            try checkTt(
                tt.osai_tt_block_attn_res_bwd(
                    ctx,
                    &bar_states_fwd,
                    @intCast(k_s),
                    bar_w_q[bi].exec,
                    la.bar_alphas.?,
                    sc.dx,
                    &bar_d_tmp_ptrs,
                    bq_dst,
                    mcfg.rms_eps,
                ),
                "block_attn_res_bwd",
            );
            if (accum_outer) try checkTt(tt.osai_tt_add_inplace(ctx, bar_w_q[bi].grad, bq_dst), "accum bar_w_q");
            for (0..k_s) |si| {
                try checkTt(tt.osai_tt_add_inplace(ctx, sc.bar_d_states[si].?, sc.bar_d_tmp[si].?), "accum bar_d_state");
            }
            try checkTt(tt.osai_tt_cast(ctx, sc.bar_d_states[bi + 1].?, sc.dx), "bar_copy_dx");
        }
        grad_written[l] = true;
    }

    if (ex.block_attn_res) {
        try checkTt(tt.osai_tt_add_inplace(ctx, sc.dx, sc.bar_d_states[0].?), "bar_add_dx0");
    }
    if (ex.x0_anchor) {
        try checkTt(tt.osai_tt_add_inplace(ctx, sc.dx, sc.d_x0_anc.?), "x0_add_to_dx");
    }
    if (has_tb) {
        const cb_grad_c = try castMaybe(ctx, sc.tala_dc_base.?, sc.c_tb);
        const x0n_c = try castMaybe(ctx, sc.tala_x0_norm.?, sc.c_td_a);
        const wb_dst = if (accum_outer) sc.g_dbase.? else tala_w_base.?.grad;
        try matmulPrecast(ctx, x0n_c, cb_grad_c, wb_dst, true, false, fid);
        if (accum_outer) try checkTt(tt.osai_tt_add_inplace(ctx, tala_w_base.?.grad, wb_dst), "accum tala_w_base");
        try matmulPrecast(ctx, cb_grad_c, tala_w_base.?.exec, sc.tala_dx0_norm.?, false, true, fid);
        try checkTt(tt.osai_tt_qk_norm_bwd(ctx, x0, sc.tala_dx0_norm.?, sc.tala_dx0.?, 1, d, mcfg.rms_eps), "tala_x0_norm_bwd");
        try checkTt(tt.osai_tt_add_inplace(ctx, sc.dx, sc.tala_dx0.?), "tala_add_dx0");
    }
    const emb_dst = if (accum_outer) sc.g_vd.? else tok_emb.grad;
    if (dev_inp_4d) |id4| {
        try checkTt(tt.osai_tt_embed_bwd_dev(ctx, id4, bt, v, d, sc.dx, emb_dst), "embed_bwd_dev");
    } else {
        try checkTt(tt.osai_tt_embed_bwd_fast(ctx, input_tokens.ptr, bt, v, d, sc.dx, emb_dst), "embed_bwd_fast");
    }
    if (accum_outer) try checkTt(tt.osai_tt_add_inplace(ctx, tok_emb.grad, emb_dst), "accum tok_emb grad");
    if (prof) |p| try StepProfile.mark(ctx, &p_t, &p.embed_bwd_ms);
    return loss;
}

fn clipGradsMulti(
    ctx: *tt.OsaiTtCtx,
    all_params: []const *Param,
    d_alpha: []f32,
    d_lam: []f32,
    max_norm: f32,
) !f32 {
    if (max_norm <= 0.0) return 0.0;
    // Fast fused moreh_clip_grad_norm for device tensors (when no host scalar params, else combine exact L2 norm)
    if (d_alpha.len == 0 and d_lam.len == 0) {
        var grads_buf: [512]*tt.OsaiTtTensor = undefined;
        if (all_params.len <= grads_buf.len) {
            for (all_params, 0..) |p, idx| grads_buf[idx] = p.grad;
            var norm: f32 = 0.0;
            try checkTt(tt.osai_tt_clip_grad_norm_multi(ctx, &grads_buf, all_params.len, max_norm, &norm), "clip_grad_norm_multi");
            if (std.math.isNan(norm) or std.math.isInf(norm)) return error.GradNormInvalid;
            return norm;
        }
    }
    var sum_sq: f64 = 0.0;
    for (all_params) |p| {
        var part: f32 = 0.0;
        try checkTt(tt.osai_tt_sum_sq_f32(ctx, p.grad, &part), "sum_sq_f32");
        sum_sq += @as(f64, part);
    }
    for (d_alpha) |g| sum_sq += @as(f64, g) * @as(f64, g);
    for (d_lam) |g| sum_sq += @as(f64, g) * @as(f64, g);
    const norm: f32 = @floatCast(@sqrt(sum_sq));
    if (std.math.isNan(norm) or std.math.isInf(norm)) return error.GradNormInvalid;
    if (norm > max_norm) {
        const scale: f32 = max_norm / (norm + 1e-6);
        for (all_params) |p| try checkTt(tt.osai_tt_scale_inplace(ctx, p.grad, scale), "scale_inplace");
        for (d_alpha) |*g| g.* *= scale;
        for (d_lam) |*g| g.* *= scale;
    }
    return norm;
}

// ============================================================================
// Live Blackhole p150a Parity Suite (--parity-check)
// ============================================================================

fn reportParity(label: []const u8, m: Metrics, min_pcc: f64, failures: *usize) void {
    const ok = isMetricAtLeast(m.pcc, min_pcc) and std.math.isFinite(m.max_abs);
    std.debug.print("  [{s}] {s:<44} PCC={d:.6} (min {d:.4})  MaxAbs={d:.6}\n", .{
        if (ok) "PASS" else "FAIL", label, m.pcc, min_pcc, m.max_abs,
    });
    if (!ok) failures.* += 1;
}

const ParityCfg = struct {
    fuse_proj: bool = false,
    math_fidelity: MathFidelityArg = .auto,
    attn_dtype: AttnDTypeArg = .auto,
    head_dim: usize = 32,
    n_heads: usize = 2,
    n_kv_heads: usize = 1,
    d_model: usize = 64,
    d_ff: usize = 128,
};

fn buildFuseCfg(args: TrainArgs, mcfg: ModelConfig, ex: ExtraOpts) FuseCfg {
    const fid = args.math_fidelity.resolve(args.dtype);
    const use_fused_gqa_rope = (mcfg.head_dim % 32 == 0);
    const attn_dt: tt.DType = if (use_fused_gqa_rope and !ex.qk_norm) args.attn_dtype.resolve(args.dtype) else .bf16;
    const attn_fid: tt.MathFidelity = fid;
    const lp_act_dt: tt.DType = if (args.dtype == .bf16) .bf16 else .bfp8_b;
    const xn_dt: tt.DType = if (!ex.shortconv and args.dtype == .bfp8 and (mcfg.d_model % 32 == 0) and (mcfg.d_model / 32 <= 128)) .bfp8_b else .bf16;
    const lm_fid: tt.MathFidelity = if (args.dtype == .bfp4) .hifi4 else fid;
    const qkv_dim = mcfg.qDim() + 2 * mcfg.kvDim();
    const fuse_qkv = args.fuse_proj and !ex.tala and !ex.tala_res and !ex.value_res and !ex.qk_norm and
        use_fused_gqa_rope and (mcfg.head_dim % 64 == 0) and (qkv_dim % 32 == 0) and (mcfg.d_model % 32 == 0);
    const fuse_gu = args.fuse_proj and (mcfg.d_ff % 32 == 0) and (mcfg.d_model % 32 == 0);
    return .{
        .fuse_qkv = fuse_qkv,
        .fuse_gu = fuse_gu,
        .attn_dt = attn_dt,
        .lp_act_dt = lp_act_dt,
        .xn_dt = xn_dt,
        .fid = fid,
        .attn_fid = attn_fid,
        .lm_fid = lm_fid,
    };
}

fn packColsBf16(alloc: std.mem.Allocator, rows: usize, parts: []const struct { data: []const u16, cols: usize }) ![]u16 {
    var total_cols: usize = 0;
    for (parts) |p| total_cols += p.cols;
    const out = try alloc.alloc(u16, rows * total_cols);
    for (0..rows) |r| {
        var col_off: usize = 0;
        for (parts) |p| {
            @memcpy(out[r * total_cols + col_off .. r * total_cols + col_off + p.cols], p.data[r * p.cols .. (r + 1) * p.cols]);
            col_off += p.cols;
        }
    }
    return out;
}

fn extractColSliceF32(alloc: std.mem.Allocator, src: []const f32, rows: usize, src_cols: usize, col_start: usize, col_len: usize) ![]f32 {
    const out = try alloc.alloc(f32, rows * col_len);
    for (0..rows) |r| {
        @memcpy(out[r * col_len .. (r + 1) * col_len], src[r * src_cols + col_start .. r * src_cols + col_start + col_len]);
    }
    return out;
}

fn runEndToEndParityCase(
    alloc: std.mem.Allocator,
    ctx: *tt.OsaiTtCtx,
    label: []const u8,
    batch: usize,
    seq: usize,
    loop_passes: usize,
    dtype: TrainDType,
    ex: ExtraOpts,
    pc: ParityCfg,
    require_min_cos: f64,
    failures: *usize,
) !void {
    const p_args = TrainArgs{
        .layers = 4,
        .loop_passes = loop_passes,
        .d_model = pc.d_model,
        .d_ff = pc.d_ff,
        .n_heads = pc.n_heads,
        .n_kv_heads = pc.n_kv_heads,
        .head_dim = pc.head_dim,
        .batch = batch,
        .seq = seq,
        .vocab = 64,
        .dtype = dtype,
        .math_fidelity = pc.math_fidelity,
        .attn_dtype = pc.attn_dtype,
        .fuse_proj = pc.fuse_proj,
        .tala = ex.tala,
        .tala_res = ex.tala_res,
        .tala_base_adamw = ex.tala_base_adamw,
        .tala_base_dim = if (ex.tala_base_dim > 0) ex.tala_base_dim else 32,
        .tala_stage_dim = if (ex.tala_stage_dim > 0) ex.tala_stage_dim else 32,
        .shortconv = ex.shortconv,
        .block_attn_res = ex.block_attn_res,
        .qk_norm = ex.qk_norm,
        .x0_anchor = ex.x0_anchor,
        .value_res = ex.value_res,
        .softcap = 30.0,
        .use_soft_swiglu = true,
        .rms_eps = 1e-6,
        .seed = 777,
    };
    const eff_ex = ExtraOpts{
        .tala = p_args.tala,
        .tala_res = p_args.tala_res,
        .tala_base_adamw = p_args.tala_base_adamw,
        .tala_base_dim = p_args.tala_base_dim,
        .tala_stage_dim = p_args.tala_stage_dim,
        .shortconv = p_args.shortconv,
        .block_attn_res = p_args.block_attn_res,
        .qk_norm = p_args.qk_norm,
        .x0_anchor = p_args.x0_anchor,
        .value_res = p_args.value_res,
    };
    const mcfg = try p_args.resolveModelConfig();
    const fc = buildFuseCfg(p_args, mcfg, eff_ex);
    const exec_sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(exec_sched);
    const exec_len = exec_sched.len;
    const d: u32 = @intCast(mcfg.d_model);
    const ff: u32 = @intCast(mcfg.d_ff);
    const v: u32 = @intCast(mcfg.vocab_size);
    const h: u32 = @intCast(mcfg.n_heads);
    const hkv: u32 = @intCast(mcfg.n_kv_heads);
    const dh: u32 = @intCast(mcfg.head_dim);
    const q_dim: u32 = @intCast(mcfg.qDim());
    const kv_dim: u32 = @intCast(mcfg.kvDim());
    const qkv_dim: u32 = q_dim + 2 * kv_dim;
    const db: u32 = @intCast(eff_ex.tala_base_dim);
    const ds: u32 = @intCast(eff_ex.tala_stage_dim);
    const exec_dt: tt.DType = dtype.ttDType();
    const use_fused_gqa_rope = (mcfg.head_dim % 32 == 0);
    const bar_bounds = computeBarBoundaries(mcfg);
    const n_bar: usize = if (eff_ex.block_attn_res) bar_bounds.len else 0;

    var cpu_w = try CpuModelState.allocInit(alloc, mcfg, eff_ex);
    defer cpu_w.deinit(alloc);
    var cpu_g = try CpuModelState.allocInit(alloc, mcfg, eff_ex);
    defer cpu_g.deinit(alloc);

    const max_len = @max(@max(@as(usize, v) * d, @as(usize, d) * 2 * ff), @max(@as(usize, d) * qkv_dim, @max(@as(usize, d) * d, 4 * @as(usize, d))));
    const init_bf16 = try alloc.alloc(u16, max_len);
    defer alloc.free(init_bf16);
    const ones_d = try alloc.alloc(u16, d);
    defer alloc.free(ones_d);
    for (ones_d) |*o| o.* = f32ToBf16Rn(1.0);

    const fillPair = struct {
        fn run(dst_f32: []f32, tmp_bf16: []u16, std_dev: f32, seed: u64) void {
            const slice = tmp_bf16[0..dst_f32.len];
            fillBf16Normal(slice, std_dev, seed);
            for (slice, dst_f32) |b, *f| f.* = bf16ToF32(b);
        }
    }.run;

    const w_std: f32 = 0.08;
    const res_std: f32 = w_std / @sqrt(@as(f32, @floatFromInt(2 * exec_len)));
    const s_vd = [_]u32{ v, d };
    const s_dv = [_]u32{ d, v };
    const s_d = [_]u32{d};
    const s_4d = [_]u32{ 4, d };
    const s_dq = [_]u32{ d, q_dim };
    const s_dkv = [_]u32{ d, kv_dim };
    const s_dqkv = [_]u32{ d, qkv_dim };
    const s_qd = [_]u32{ q_dim, d };
    const s_dff = [_]u32{ d, ff };
    const s_d2ff = [_]u32{ d, 2 * ff };
    const s_ffd = [_]u32{ ff, d };
    const s_dbase = [_]u32{ d, db };
    const s_dstage = [_]u32{ d, ds };
    const s_bkv = [_]u32{ db, kv_dim };
    const s_skv = [_]u32{ ds, kv_dim };

    fillPair(cpu_w.tok_emb, init_bf16, w_std, 7001);
    var tok_emb = try Param.init(alloc, ctx, "embed_tokens.weight", &s_vd, init_bf16[0 .. @as(usize, v) * d], .bf16, false);
    defer tok_emb.deinit(alloc);

    var tala_w_base_opt: ?Param = null;
    defer if (tala_w_base_opt) |*p| p.deinit(alloc);
    if (eff_ex.hasTalaBase()) {
        fillPair(cpu_w.tala_w_base, init_bf16, w_std, 7050);
        tala_w_base_opt = try Param.init(alloc, ctx, "tala.w_base", &s_dbase, init_bf16[0 .. @as(usize, d) * db], exec_dt, false);
    }

    const bar_w_q = try alloc.alloc(Param, n_bar);
    var bar_inited: usize = 0;
    defer {
        for (bar_w_q[0..bar_inited]) |*bp| bp.deinit(alloc);
        alloc.free(bar_w_q);
    }
    for (0..n_bar) |bi| {
        fillPair(cpu_w.bar_w_q[bi], init_bf16, 0.2, 7080 +% @as(u64, @intCast(bi)));
        bar_w_q[bi] = try Param.init(alloc, ctx, "bar_w_q", &s_d, init_bf16[0..d], .bf16, false);
        bar_w_q[bi].no_wd = true;
        bar_inited += 1;
    }

    const layers = try alloc.alloc(LayerParams, mcfg.n_layers);
    var l_inited: usize = 0;
    defer {
        for (layers[0..l_inited]) |*lp| lp.deinit(alloc);
        alloc.free(layers);
    }
    for (0..mcfg.n_layers) |l| {
        const bs = 7100 +% @as(u64, @intCast(l * 50));
        var lp: LayerParams = undefined;
        lp.sc_attn_w = null;
        lp.sc_mlp_w = null;
        lp.w_qkv = null;
        lp.wq = null;
        lp.wk = null;
        lp.wv = null;
        lp.w_stage = null;
        lp.w_kb = null;
        lp.w_ks = null;
        lp.w_vb = null;
        lp.w_vs = null;
        lp.w_gu = null;
        lp.w_gate = null;
        lp.w_up = null;
        for (ones_d, cpu_w.layers[l].attn_norm) |b, *f| f.* = bf16ToF32(b);
        lp.attn_norm = try Param.init(alloc, ctx, "an", &s_d, ones_d, .bf16, false);
        if (eff_ex.shortconv) {
            fillPair(cpu_w.layers[l].sc_attn_w, init_bf16, 0.15, bs +% 21);
            lp.sc_attn_w = try Param.init(alloc, ctx, "sc_attn", &s_4d, init_bf16[0 .. 4 * @as(usize, d)], .bf16, false);
            lp.sc_attn_w.?.no_wd = true;
        }
        if (fc.fuse_qkv) {
            const q_tmp = try alloc.alloc(u16, @as(usize, d) * q_dim);
            defer alloc.free(q_tmp);
            const k_tmp = try alloc.alloc(u16, @as(usize, d) * kv_dim);
            defer alloc.free(k_tmp);
            const v_tmp = try alloc.alloc(u16, @as(usize, d) * kv_dim);
            defer alloc.free(v_tmp);
            fillPair(cpu_w.layers[l].wq, q_tmp, w_std, bs +% 1);
            fillPair(cpu_w.layers[l].wk, k_tmp, w_std, bs +% 2);
            fillPair(cpu_w.layers[l].wv, v_tmp, w_std, bs +% 3);
            const packed_qkv = try packColsBf16(alloc, d, &.{
                .{ .data = q_tmp, .cols = q_dim },
                .{ .data = k_tmp, .cols = kv_dim },
                .{ .data = v_tmp, .cols = kv_dim },
            });
            defer alloc.free(packed_qkv);
            lp.w_qkv = try Param.init(alloc, ctx, "wqkv", &s_dqkv, packed_qkv, exec_dt, false);
        } else {
            fillPair(cpu_w.layers[l].wq, init_bf16, w_std, bs +% 1);
            lp.wq = try Param.init(alloc, ctx, "wq", &s_dq, init_bf16[0 .. @as(usize, d) * q_dim], exec_dt, false);
            if (eff_ex.tala) {
                fillPair(cpu_w.layers[l].w_stage, init_bf16, w_std, bs +% 11);
                lp.w_stage = try Param.init(alloc, ctx, "ws", &s_dstage, init_bf16[0 .. @as(usize, d) * ds], exec_dt, false);
                fillPair(cpu_w.layers[l].w_kb, init_bf16, w_std, bs +% 12);
                lp.w_kb = try Param.init(alloc, ctx, "wkb", &s_bkv, init_bf16[0 .. @as(usize, db) * kv_dim], exec_dt, false);
                fillPair(cpu_w.layers[l].w_ks, init_bf16, w_std, bs +% 13);
                lp.w_ks = try Param.init(alloc, ctx, "wks", &s_skv, init_bf16[0 .. @as(usize, ds) * kv_dim], exec_dt, false);
                fillPair(cpu_w.layers[l].w_vb, init_bf16, w_std, bs +% 14);
                lp.w_vb = try Param.init(alloc, ctx, "wvb", &s_bkv, init_bf16[0 .. @as(usize, db) * kv_dim], exec_dt, false);
                fillPair(cpu_w.layers[l].w_vs, init_bf16, w_std, bs +% 15);
                lp.w_vs = try Param.init(alloc, ctx, "wvs", &s_skv, init_bf16[0 .. @as(usize, ds) * kv_dim], exec_dt, false);
            } else if (eff_ex.tala_res) {
                fillPair(cpu_w.layers[l].wk, init_bf16, w_std, bs +% 2);
                lp.wk = try Param.init(alloc, ctx, "wk", &s_dkv, init_bf16[0 .. @as(usize, d) * kv_dim], exec_dt, false);
                fillPair(cpu_w.layers[l].wv, init_bf16, w_std, bs +% 3);
                lp.wv = try Param.init(alloc, ctx, "wv", &s_dkv, init_bf16[0 .. @as(usize, d) * kv_dim], exec_dt, false);
                fillPair(cpu_w.layers[l].w_kb, init_bf16, w_std, bs +% 12);
                lp.w_kb = try Param.init(alloc, ctx, "wkb", &s_bkv, init_bf16[0 .. @as(usize, db) * kv_dim], exec_dt, false);
                fillPair(cpu_w.layers[l].w_vb, init_bf16, w_std, bs +% 14);
                lp.w_vb = try Param.init(alloc, ctx, "wvb", &s_bkv, init_bf16[0 .. @as(usize, db) * kv_dim], exec_dt, false);
            } else {
                fillPair(cpu_w.layers[l].wk, init_bf16, w_std, bs +% 2);
                lp.wk = try Param.init(alloc, ctx, "wk", &s_dkv, init_bf16[0 .. @as(usize, d) * kv_dim], exec_dt, false);
                fillPair(cpu_w.layers[l].wv, init_bf16, w_std, bs +% 3);
                lp.wv = try Param.init(alloc, ctx, "wv", &s_dkv, init_bf16[0 .. @as(usize, d) * kv_dim], exec_dt, false);
            }
        }
        fillPair(cpu_w.layers[l].wo, init_bf16, res_std, bs +% 4);
        lp.wo = try Param.init(alloc, ctx, "wo", &s_qd, init_bf16[0 .. @as(usize, q_dim) * d], exec_dt, false);
        for (ones_d, cpu_w.layers[l].mlp_norm) |b, *f| f.* = bf16ToF32(b);
        lp.mlp_norm = try Param.init(alloc, ctx, "mn", &s_d, ones_d, .bf16, false);
        if (eff_ex.shortconv) {
            fillPair(cpu_w.layers[l].sc_mlp_w, init_bf16, 0.15, bs +% 22);
            lp.sc_mlp_w = try Param.init(alloc, ctx, "sc_mlp", &s_4d, init_bf16[0 .. 4 * @as(usize, d)], .bf16, false);
            lp.sc_mlp_w.?.no_wd = true;
        }
        if (fc.fuse_gu) {
            const g_tmp = try alloc.alloc(u16, @as(usize, d) * ff);
            defer alloc.free(g_tmp);
            const u_tmp = try alloc.alloc(u16, @as(usize, d) * ff);
            defer alloc.free(u_tmp);
            fillPair(cpu_w.layers[l].w_gate, g_tmp, w_std, bs +% 5);
            fillPair(cpu_w.layers[l].w_up, u_tmp, w_std, bs +% 6);
            const packed_gu = try packColsBf16(alloc, d, &.{
                .{ .data = g_tmp, .cols = ff },
                .{ .data = u_tmp, .cols = ff },
            });
            defer alloc.free(packed_gu);
            lp.w_gu = try Param.init(alloc, ctx, "wgu", &s_d2ff, packed_gu, exec_dt, false);
        } else {
            fillPair(cpu_w.layers[l].w_gate, init_bf16, w_std, bs +% 5);
            lp.w_gate = try Param.init(alloc, ctx, "wg", &s_dff, init_bf16[0 .. @as(usize, d) * ff], exec_dt, false);
            fillPair(cpu_w.layers[l].w_up, init_bf16, w_std, bs +% 6);
            lp.w_up = try Param.init(alloc, ctx, "wu", &s_dff, init_bf16[0 .. @as(usize, d) * ff], exec_dt, false);
        }
        fillPair(cpu_w.layers[l].w_down, init_bf16, res_std, bs +% 7);
        lp.w_down = try Param.init(alloc, ctx, "wd", &s_ffd, init_bf16[0 .. @as(usize, ff) * d], exec_dt, false);
        layers[l] = lp;
        l_inited += 1;
    }

    for (ones_d, cpu_w.final_norm) |b, *f| f.* = bf16ToF32(b);
    var final_norm = try Param.init(alloc, ctx, "norm.weight", &s_d, ones_d, .bf16, false);
    defer final_norm.deinit(alloc);
    fillPair(cpu_w.lm_head, init_bf16, w_std, 7999);
    const lm_dt: tt.DType = if (dtype == .bfp4) .bf16 else exec_dt;
    var lm_head = try Param.init(alloc, ctx, "lm_head.weight", &s_dv, init_bf16[0 .. @as(usize, d) * v], lm_dt, false);
    defer lm_head.deinit(alloc);

    const alpha_x0 = try alloc.alloc(f32, if (eff_ex.x0_anchor) exec_len else 0);
    defer alloc.free(alpha_x0);
    const d_alpha_x0 = try alloc.alloc(f32, if (eff_ex.x0_anchor) exec_len else 0);
    defer alloc.free(d_alpha_x0);
    @memset(alpha_x0, 0.05);
    @memset(d_alpha_x0, 0.0);
    if (eff_ex.x0_anchor) @memset(cpu_w.alpha_x0, 0.05);

    const val_lam = try alloc.alloc(f32, if (eff_ex.value_res) exec_len else 0);
    defer alloc.free(val_lam);
    const d_val_lam = try alloc.alloc(f32, if (eff_ex.value_res) exec_len else 0);
    defer alloc.free(d_val_lam);
    @memset(val_lam, 0.15);
    @memset(d_val_lam, 0.0);
    if (eff_ex.value_res) @memset(cpu_w.val_lam, 0.15);

    const acts = try alloc.alloc(LayerActs, exec_len);
    var a_inited: usize = 0;
    defer {
        for (acts[0..a_inited]) |*la| la.deinit();
        alloc.free(acts);
    }
    for (0..exec_len) |s| {
        const bar_k: usize = if (eff_ex.block_attn_res) (if (bar_bounds.find(s)) |bi| bi + 2 else 0) else 0;
        acts[s] = try LayerActs.init(ctx, @intCast(batch), @intCast(seq), d, q_dim, kv_dim, ff, h, hkv, dh, eff_ex, s, bar_k, use_fused_gqa_rope, fc);
        a_inited += 1;
    }
    var scratch = try TrainScratch.init(ctx, mcfg, batch, seq, dtype, eff_ex, exec_len > mcfg.n_layers, false, fc);
    defer scratch.deinit();
    const grad_written = try alloc.alloc(bool, mcfg.n_layers);
    defer alloc.free(grad_written);
    @memset(grad_written, false);

    const inp = try alloc.alloc(u32, batch * seq);
    defer alloc.free(inp);
    const tgt = try alloc.alloc(u32, batch * seq);
    defer alloc.free(tgt);
    buildSyntheticBatched(inp, tgt, batch, seq, p_args.vocab, p_args.seed);

    const loss_ref = try cpuLoopedTransformerFwdBwdBatched(alloc, mcfg, exec_sched, &cpu_w, inp, tgt, batch, seq, eff_ex, &cpu_g);
    const twb_ptr: ?*Param = if (tala_w_base_opt != null) &tala_w_base_opt.? else null;
    const loss_got = try runTrainMicrobatchFwdBwd(
        ctx, mcfg, exec_sched, &tok_emb, twb_ptr, bar_w_q, layers, &final_norm, &lm_head,
        alpha_x0, d_alpha_x0, val_lam, d_val_lam, acts, &scratch, grad_written,
        inp, tgt, null, null, null, null, batch, seq, 32, fc, eff_ex, 1.0, false, null,
    );
    try checkTt(tt.osai_tt_sync(ctx), "sync parity");

    var min_cos: f64 = 1.0;
    var min_name: []const u8 = "none";
    const checkParam = struct {
        fn run(a: std.mem.Allocator, c: *tt.OsaiTtCtx, t: *const tt.OsaiTtTensor, ref: []const f32, nm: []const u8, out_min: *f64, out_name: *[]const u8) !void {
            const raw = try a.alloc(u16, ref.len);
            defer a.free(raw);
            try checkTt(tt.osai_tt_tensor_download_bf16(c, t, raw.ptr, ref.len), "dl parity grad");
            const got = try bf16SliceToF32(a, raw);
            defer a.free(got);
            const cs = cosineSimilarity(ref, got);
            if (!std.math.isFinite(cs) or cs < out_min.*) {
                out_min.* = cs;
                out_name.* = nm;
            }
        }
    }.run;

    try checkParam(alloc, ctx, tok_emb.grad, cpu_g.tok_emb, "embed_tokens", &min_cos, &min_name);
    if (eff_ex.hasTalaBase()) try checkParam(alloc, ctx, tala_w_base_opt.?.grad, cpu_g.tala_w_base, "tala.w_base", &min_cos, &min_name);
    for (0..n_bar) |bi| {
        try checkParam(alloc, ctx, bar_w_q[bi].grad, cpu_g.bar_w_q[bi], "bar_w_q", &min_cos, &min_name);
    }
    for (0..mcfg.n_layers) |l| {
        const lp = &layers[l];
        const cg = &cpu_g.layers[l];
        try checkParam(alloc, ctx, lp.attn_norm.grad, cg.attn_norm, "attn_norm", &min_cos, &min_name);
        if (eff_ex.shortconv) try checkParam(alloc, ctx, lp.sc_attn_w.?.grad, cg.sc_attn_w, "sc_attn_w", &min_cos, &min_name);
        if (fc.fuse_qkv) {
            const raw = try alloc.alloc(u16, @as(usize, d) * qkv_dim);
            defer alloc.free(raw);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, lp.w_qkv.?.grad, raw.ptr, raw.len), "dl parity w_qkv");
            const got = try bf16SliceToF32(alloc, raw);
            defer alloc.free(got);
            const gq = try extractColSliceF32(alloc, got, d, qkv_dim, 0, q_dim);
            defer alloc.free(gq);
            const gk = try extractColSliceF32(alloc, got, d, qkv_dim, q_dim, kv_dim);
            defer alloc.free(gk);
            const gv = try extractColSliceF32(alloc, got, d, qkv_dim, q_dim + kv_dim, kv_dim);
            defer alloc.free(gv);
            const csq = cosineSimilarity(cg.wq, gq);
            if (!std.math.isFinite(csq) or csq < min_cos) { min_cos = csq; min_name = "w_qkv.q"; }
            const csk = cosineSimilarity(cg.wk, gk);
            if (!std.math.isFinite(csk) or csk < min_cos) { min_cos = csk; min_name = "w_qkv.k"; }
            const csv = cosineSimilarity(cg.wv, gv);
            if (!std.math.isFinite(csv) or csv < min_cos) { min_cos = csv; min_name = "w_qkv.v"; }
        } else {
            try checkParam(alloc, ctx, lp.wq.?.grad, cg.wq, "wq", &min_cos, &min_name);
            if (eff_ex.tala) {
                try checkParam(alloc, ctx, lp.w_stage.?.grad, cg.w_stage, "w_stage", &min_cos, &min_name);
                try checkParam(alloc, ctx, lp.w_kb.?.grad, cg.w_kb, "w_kb", &min_cos, &min_name);
                try checkParam(alloc, ctx, lp.w_ks.?.grad, cg.w_ks, "w_ks", &min_cos, &min_name);
                try checkParam(alloc, ctx, lp.w_vb.?.grad, cg.w_vb, "w_vb", &min_cos, &min_name);
                try checkParam(alloc, ctx, lp.w_vs.?.grad, cg.w_vs, "w_vs", &min_cos, &min_name);
            } else if (eff_ex.tala_res) {
                try checkParam(alloc, ctx, lp.wk.?.grad, cg.wk, "wk", &min_cos, &min_name);
                try checkParam(alloc, ctx, lp.wv.?.grad, cg.wv, "wv", &min_cos, &min_name);
                try checkParam(alloc, ctx, lp.w_kb.?.grad, cg.w_kb, "w_kb", &min_cos, &min_name);
                try checkParam(alloc, ctx, lp.w_vb.?.grad, cg.w_vb, "w_vb", &min_cos, &min_name);
            } else {
                try checkParam(alloc, ctx, lp.wk.?.grad, cg.wk, "wk", &min_cos, &min_name);
                try checkParam(alloc, ctx, lp.wv.?.grad, cg.wv, "wv", &min_cos, &min_name);
            }
        }
        try checkParam(alloc, ctx, lp.wo.grad, cg.wo, "wo", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.mlp_norm.grad, cg.mlp_norm, "mlp_norm", &min_cos, &min_name);
        if (eff_ex.shortconv) try checkParam(alloc, ctx, lp.sc_mlp_w.?.grad, cg.sc_mlp_w, "sc_mlp_w", &min_cos, &min_name);
        if (fc.fuse_gu) {
            const raw = try alloc.alloc(u16, @as(usize, d) * 2 * ff);
            defer alloc.free(raw);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, lp.w_gu.?.grad, raw.ptr, raw.len), "dl parity w_gu");
            const got = try bf16SliceToF32(alloc, raw);
            defer alloc.free(got);
            const gg = try extractColSliceF32(alloc, got, d, 2 * ff, 0, ff);
            defer alloc.free(gg);
            const gu = try extractColSliceF32(alloc, got, d, 2 * ff, ff, ff);
            defer alloc.free(gu);
            const csg = cosineSimilarity(cg.w_gate, gg);
            if (!std.math.isFinite(csg) or csg < min_cos) { min_cos = csg; min_name = "w_gu.gate"; }
            const csu = cosineSimilarity(cg.w_up, gu);
            if (!std.math.isFinite(csu) or csu < min_cos) { min_cos = csu; min_name = "w_gu.up"; }
        } else {
            try checkParam(alloc, ctx, lp.w_gate.?.grad, cg.w_gate, "w_gate", &min_cos, &min_name);
            try checkParam(alloc, ctx, lp.w_up.?.grad, cg.w_up, "w_up", &min_cos, &min_name);
        }
        try checkParam(alloc, ctx, lp.w_down.grad, cg.w_down, "w_down", &min_cos, &min_name);
    }
    try checkParam(alloc, ctx, final_norm.grad, cpu_g.final_norm, "final_norm", &min_cos, &min_name);
    try checkParam(alloc, ctx, lm_head.grad, cpu_g.lm_head, "lm_head", &min_cos, &min_name);
    if (eff_ex.x0_anchor) {
        const cs = cosineSimilarity(cpu_g.alpha_x0, d_alpha_x0);
        if (!std.math.isFinite(cs) or cs < min_cos) {
            min_cos = cs;
            min_name = "alpha_x0";
        }
    }
    if (eff_ex.value_res) {
        const cs = cosineSimilarity(cpu_g.val_lam, d_val_lam);
        if (!std.math.isFinite(cs) or cs < min_cos) {
            min_cos = cs;
            min_name = "value_res";
        }
    }

    const loss_abs = @abs(loss_ref - loss_got);
    const max_loss_diff: f32 = if (dtype == .bf16) 0.02 else if (dtype == .bfp4) 0.25 else 0.1;
    const cos_ok = if (dtype == .bfp4) std.math.isFinite(min_cos) else isMetricAtLeast(min_cos, require_min_cos);
    const ok = cos_ok and isLossDiffBelow(loss_ref, loss_got, max_loss_diff);
    std.debug.print("  [{s}] {s:<38} loss={d:.5} (ref {d:.5}, abs {d:.5})  min_cos={d:.6} (min {d:.4}, worst={s})\n", .{
        if (ok) "PASS" else "FAIL", label, loss_got, loss_ref, loss_abs, min_cos, require_min_cos, min_name,
    });
    if (!ok) failures.* += 1;
}

fn runLiveParityChecks(alloc: std.mem.Allocator, ctx: *tt.OsaiTtCtx, loop_passes: usize, dtype: TrainDType) !bool {
    var failures: usize = 0;
    std.debug.print("\n--- [Parity] Live Blackhole p150a Upgrade Verification Suite ---\n", .{});

    // 1. On-device embed_fwd_fast / embed_bwd_fast
    {
        const bt: usize = 128;
        const vocab: usize = 1024;
        const d: usize = 256;
        const sw = [_]u32{ @intCast(vocab), @intCast(d) };
        const sy = [_]u32{ @intCast(bt), @intCast(d) };
        const hw = try alloc.alloc(u16, vocab * d);
        defer alloc.free(hw);
        const hdy = try alloc.alloc(u16, bt * d);
        defer alloc.free(hdy);
        fillBf16Uniform(hw, 0.5, 401);
        fillBf16Uniform(hdy, 0.5, 402);
        const toks = try alloc.alloc(u32, bt);
        defer alloc.free(toks);
        var prng: u64 = 403;
        for (toks) |*t| t.* = @intCast(splitmix64(&prng) % vocab);
        const wf = try bf16SliceToF32(alloc, hw);
        defer alloc.free(wf);
        const dyf = try bf16SliceToF32(alloc, hdy);
        defer alloc.free(dyf);
        const y_ref = try alloc.alloc(f32, bt * d);
        defer alloc.free(y_ref);
        const dw_ref = try alloc.alloc(f32, vocab * d);
        defer alloc.free(dw_ref);
        cpuEmbedFwd(wf, toks, y_ref, d);
        cpuEmbedBwd(toks, dyf, dw_ref, d);

        const w_t = try createFromBf16(ctx, hw, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(w_t);
        const y_t = try createEmpty(ctx, &sy, .bf16);
        defer tt.osai_tt_tensor_destroy(y_t);
        const dy_t = try createFromBf16(ctx, hdy, &sy, .bf16);
        defer tt.osai_tt_tensor_destroy(dy_t);
        const dw_t = try createEmpty(ctx, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(dw_t);

        try checkTt(tt.osai_tt_embed_fwd_fast(ctx, w_t, toks.ptr, @intCast(bt), @intCast(d), y_t), "embed_fwd_fast");
        try checkTt(tt.osai_tt_embed_bwd_fast(ctx, toks.ptr, @intCast(bt), @intCast(vocab), @intCast(d), dy_t, dw_t), "embed_bwd_fast");
        try checkTt(tt.osai_tt_sync(ctx), "sync embed_fast");
        const hy = try alloc.alloc(u16, bt * d);
        defer alloc.free(hy);
        const hdw = try alloc.alloc(u16, vocab * d);
        defer alloc.free(hdw);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, y_t, hy.ptr, hy.len), "dl embed y");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dw_t, hdw.ptr, hdw.len), "dl embed dw");
        const y_got = try bf16SliceToF32(alloc, hy);
        defer alloc.free(y_got);
        const dw_got = try bf16SliceToF32(alloc, hdw);
        defer alloc.free(dw_got);
        reportParity("embed_fwd_fast (1024x256, BT=128)", computeMetrics(y_ref, y_got), 0.9999, &failures);
        reportParity("embed_bwd_fast (1024x256, BT=128)", computeMetrics(dw_ref, dw_got), 0.999, &failures);
    }

    // 2. On-device chunked LM-head + softcap + CE (softcap=30, BT=128, D=128, V=512, chunk=64)
    {
        const bt: usize = 128;
        const d: usize = 128;
        const vocab: usize = 512;
        const sx = [_]u32{ @intCast(bt), @intCast(d) };
        const sw = [_]u32{ @intCast(d), @intCast(vocab) };
        const hx = try alloc.alloc(u16, bt * d);
        defer alloc.free(hx);
        const hw = try alloc.alloc(u16, d * vocab);
        defer alloc.free(hw);
        fillBf16Uniform(hx, 0.5, 501);
        fillBf16Uniform(hw, 0.5, 502);
        const tgts = try alloc.alloc(u32, bt);
        defer alloc.free(tgts);
        var prng: u64 = 503;
        for (tgts) |*t| t.* = @intCast(splitmix64(&prng) % vocab);

        const xf = try bf16SliceToF32(alloc, hx);
        defer alloc.free(xf);
        const wf = try bf16SliceToF32(alloc, hw);
        defer alloc.free(wf);
        const zf = try alloc.alloc(f32, bt * vocab);
        defer alloc.free(zf);
        const dzf = try alloc.alloc(f32, bt * vocab);
        defer alloc.free(dzf);
        const dx_ref = try alloc.alloc(f32, bt * d);
        defer alloc.free(dx_ref);
        const dw_ref = try alloc.alloc(f32, d * vocab);
        defer alloc.free(dw_ref);
        cpuMatmul(xf, wf, zf, bt, d, vocab, false, false, false);
        const loss_ref = try cpuCeFwdBwd(alloc, zf, tgts, bt, vocab, 30.0, dzf);
        cpuMatmul(dzf, wf, dx_ref, bt, vocab, d, false, true, false);
        cpuMatmul(xf, dzf, dw_ref, d, bt, vocab, true, false, false);

        const xt = try createFromBf16(ctx, hx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(xt);
        const wt = try createFromBf16(ctx, hw, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(wt);
        const dxt = try createEmpty(ctx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(dxt);
        const dwt = try createEmpty(ctx, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(dwt);
        var loss_got: f32 = 0.0;
        try checkTt(
            tt.osai_tt_lm_head_ce_chunked_fwd_bwd(ctx, xt, wt, tgts.ptr, @intCast(bt), @intCast(d), @intCast(vocab), 64, 30.0, @intFromEnum(tt.MathFidelity.hifi4), dxt, dwt, &loss_got),
            "lm_head_ce_chunked_fwd_bwd",
        );
        var loss_eval: f32 = 0.0;
        try checkTt(
            tt.osai_tt_lm_head_ce_chunked_fwd_bwd(ctx, xt, wt, tgts.ptr, @intCast(bt), @intCast(d), @intCast(vocab), 64, 30.0, @intFromEnum(tt.MathFidelity.hifi4), null, null, &loss_eval),
            "lm_head_ce_chunked_eval",
        );
        try checkTt(tt.osai_tt_sync(ctx), "sync chunked ce");
        const loss_ok = isLossDiffBelow(loss_ref, loss_got, 2e-3) and isLossDiffBelow(loss_got, loss_eval, 1e-4);
        std.debug.print("  [{s}] {s:<44} ref={d:.6} got={d:.6} eval={d:.6} abs={d:.6}\n", .{
            if (loss_ok) "PASS" else "FAIL", "lm_head_ce_chunked loss (softcap=30)", loss_ref, loss_got, loss_eval, @abs(loss_ref - loss_got),
        });
        if (!loss_ok) failures += 1;

        const hdx = try alloc.alloc(u16, bt * d);
        defer alloc.free(hdx);
        const hdw = try alloc.alloc(u16, d * vocab);
        defer alloc.free(hdw);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dxt, hdx.ptr, hdx.len), "dl ce dx");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dwt, hdw.ptr, hdw.len), "dl ce dw");
        const dx_got = try bf16SliceToF32(alloc, hdx);
        defer alloc.free(dx_got);
        const dw_got = try bf16SliceToF32(alloc, hdw);
        defer alloc.free(dw_got);
        reportParity("lm_head_ce_chunked dX_final", computeMetrics(dx_ref, dx_got), 0.999, &failures);
        reportParity("lm_head_ce_chunked dW_head", computeMetrics(dw_ref, dw_got), 0.999, &failures);
    }

    // 3. Bare-metal fused FP32 AdamW (cautious_wd=0 & 1) and PolarExpress NorMuon (cautious_wd=0 & 1, square + tall)
    {
        inline for ([_][2]usize{ .{ 64, 128 }, .{ 128, 64 } }) |dims| {
            const rows = dims[0];
            const cols = dims[1];
            const n = rows * cols;
            const s = [_]u32{ @intCast(rows), @intCast(cols) };
            const hw = try alloc.alloc(u16, n);
            defer alloc.free(hw);
            const hg = try alloc.alloc(u16, n);
            defer alloc.free(hg);
            const hm = try alloc.alloc(u16, n);
            defer alloc.free(hm);
            fillBf16Uniform(hw, 0.2, 610 + rows);
            fillBf16Uniform(hg, 0.5, 620 + rows);
            fillBf16Uniform(hm, 0.1, 630 + rows);
            const wf = try bf16SliceToF32(alloc, hw);
            defer alloc.free(wf);
            const gf = try bf16SliceToF32(alloc, hg);
            defer alloc.free(gf);
            const mf = try bf16SliceToF32(alloc, hm);
            defer alloc.free(mf);
            const w_ref = try alloc.alloc(f32, n);
            defer alloc.free(w_ref);
            const m_ref = try alloc.alloc(f32, n);
            defer alloc.free(m_ref);
            @memcpy(w_ref, wf);
            @memcpy(m_ref, mf);

            try cpuNormuonStep(alloc, w_ref, gf, m_ref, rows, cols, 0.02, 0.95, 0.05, true, 5, false);

            const wt = try createFromBf16(ctx, hw, &s, .f32);
            defer tt.osai_tt_tensor_destroy(wt);
            const gt = try createFromBf16(ctx, hg, &s, .bf16);
            defer tt.osai_tt_tensor_destroy(gt);
            const mt = try createFromBf16(ctx, hm, &s, .f32);
            defer tt.osai_tt_tensor_destroy(mt);
            try checkTt(tt.osai_tt_normuon_step(ctx, wt, gt, mt, 0.02, 0.95, 0.05, 1, 5, 0), "normuon_step");
            try checkTt(tt.osai_tt_sync(ctx), "sync normuon");
            const out_w_bf16 = try alloc.alloc(u16, n);
            defer alloc.free(out_w_bf16);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, wt, out_w_bf16.ptr, n), "dl normuon w");
            const w_got = try bf16SliceToF32(alloc, out_w_bf16);
            defer alloc.free(w_got);
            const lbl = if (rows < cols) "normuon_step+CWD (64x128 wide)" else "normuon_step+CWD (128x64 tall)";
            reportParity(lbl, computeMetrics(w_ref, w_got), 0.999, &failures);
        }

        // Bare-metal fused AdamW (cautious_wd=0 and 1)
        const n: usize = 64 * 64;
        const s = [_]u32{ 64, 64 };
        const hw = try alloc.alloc(u16, n);
        defer alloc.free(hw);
        const hg = try alloc.alloc(u16, n);
        defer alloc.free(hg);
        const hm = try alloc.alloc(u16, n);
        defer alloc.free(hm);
        const hv = try alloc.alloc(u16, n);
        defer alloc.free(hv);
        fillBf16Uniform(hw, 0.5, 651);
        fillBf16Uniform(hg, 0.3, 652);
        fillBf16Uniform(hm, 0.1, 653);
        fillBf16Uniform(hv, 0.05, 654);
        for (hv) |*x| x.* = f32ToBf16Rn(@abs(bf16ToF32(x.*)) + 0.01);
        inline for ([_]bool{ false, true }) |cwd| {
            const wf = try bf16SliceToF32(alloc, hw);
            defer alloc.free(wf);
            const gf = try bf16SliceToF32(alloc, hg);
            defer alloc.free(gf);
            const mf = try bf16SliceToF32(alloc, hm);
            defer alloc.free(mf);
            const vf = try bf16SliceToF32(alloc, hv);
            defer alloc.free(vf);
            cpuAdamwStepEx(wf, gf, mf, vf, 5e-3, 0.9, 0.999, 1e-8, 0.05, cwd, 3);
            const wt = try createFromBf16(ctx, hw, &s, .f32);
            defer tt.osai_tt_tensor_destroy(wt);
            const gt = try createFromBf16(ctx, hg, &s, .bf16);
            defer tt.osai_tt_tensor_destroy(gt);
            const mt = try createFromBf16(ctx, hm, &s, .f32);
            defer tt.osai_tt_tensor_destroy(mt);
            const vt = try createFromBf16(ctx, hv, &s, .f32);
            defer tt.osai_tt_tensor_destroy(vt);
            try checkTt(tt.osai_tt_adamw_step_ex(ctx, wt, gt, mt, vt, 5e-3, 0.9, 0.999, 1e-8, 0.05, @intFromBool(cwd), 3), "adamw_step_ex");
            try checkTt(tt.osai_tt_sync(ctx), "sync adamw_ex");
            const out_w = try alloc.alloc(u16, n);
            defer alloc.free(out_w);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, wt, out_w.ptr, n), "dl adamw w");
            const w_got = try bf16SliceToF32(alloc, out_w);
            defer alloc.free(w_got);
            reportParity(if (cwd) "fused_adamw_f32 (cautious_wd=1)" else "fused_adamw_f32 (cautious_wd=0)", computeMetrics(wf, w_got), 0.9999, &failures);
        }
        // Fused AdamW + master->exec cast (BFP8_B & BFP4_B) + bare-metal RMSNorm->BFP8_B
        inline for ([_]struct { dt: tt.DType, name: []const u8, min_pcc: f64 }{
            .{ .dt = .bf16, .name = "adamw_step_cast_ex (bf16)", .min_pcc = 0.9999 },
            .{ .dt = .bfp8_b, .name = "adamw_step_cast_ex (bfp8_b)", .min_pcc = 0.999 },
            .{ .dt = .bfp4_b, .name = "adamw_step_cast_ex (bfp4_b)", .min_pcc = 0.97 },
        }) |ec| {
            const wf = try bf16SliceToF32(alloc, hw);
            defer alloc.free(wf);
            const gf = try bf16SliceToF32(alloc, hg);
            defer alloc.free(gf);
            const mf = try bf16SliceToF32(alloc, hm);
            defer alloc.free(mf);
            const vf = try bf16SliceToF32(alloc, hv);
            defer alloc.free(vf);
            cpuAdamwStepEx(wf, gf, mf, vf, 5e-3, 0.9, 0.999, 1e-8, 0.05, true, 3);
            const wt = try createFromBf16(ctx, hw, &s, .f32);
            defer tt.osai_tt_tensor_destroy(wt);
            const gt = try createFromBf16(ctx, hg, &s, .bf16);
            defer tt.osai_tt_tensor_destroy(gt);
            const mt = try createFromBf16(ctx, hm, &s, .f32);
            defer tt.osai_tt_tensor_destroy(mt);
            const vt = try createFromBf16(ctx, hv, &s, .f32);
            defer tt.osai_tt_tensor_destroy(vt);
            const et = try createEmpty(ctx, &s, ec.dt);
            defer tt.osai_tt_tensor_destroy(et);
            try checkTt(tt.osai_tt_adamw_step_cast_ex(ctx, wt, gt, mt, vt, et, 5e-3, 0.9, 0.999, 1e-8, 0.05, 1, 3), "adamw_step_cast_ex");
            try checkTt(tt.osai_tt_sync(ctx), "sync adamw_cast_ex");
            const out_e = try alloc.alloc(u16, n);
            defer alloc.free(out_e);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, et, out_e.ptr, n), "dl adamw exec");
            const e_got = try bf16SliceToF32(alloc, out_e);
            defer alloc.free(e_got);
            reportParity(ec.name, computeMetrics(wf, e_got), ec.min_pcc, &failures);
        }
        {
            const rs_shape = [_]u32{ 64, 128 };
            const rs_n: usize = 64 * 128;
            const x_bf = try alloc.alloc(u16, rs_n);
            defer alloc.free(x_bf);
            const g_bf = try alloc.alloc(u16, 128);
            defer alloc.free(g_bf);
            fillBf16Uniform(x_bf, 1.0, 711);
            fillBf16Uniform(g_bf, 0.5, 712);
            for (g_bf) |*x| x.* = f32ToBf16Rn(bf16ToF32(x.*) + 1.0);
            const xf = try bf16SliceToF32(alloc, x_bf);
            defer alloc.free(xf);
            const gf = try bf16SliceToF32(alloc, g_bf);
            defer alloc.free(gf);
            const y_ref = try alloc.alloc(f32, rs_n);
            defer alloc.free(y_ref);
            cpuRmsNormFwd(xf, gf, y_ref, 64, 128, 1e-5);
            const xt = try createFromBf16(ctx, x_bf, &rs_shape, .bf16);
            defer tt.osai_tt_tensor_destroy(xt);
            const gw_shape = [_]u32{128};
            const gwt = try createFromBf16(ctx, g_bf, &gw_shape, .bf16);
            defer tt.osai_tt_tensor_destroy(gwt);
            const yt = try createEmpty(ctx, &rs_shape, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(yt);
            try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, xt, gwt, yt, 1e-5), "metal_rmsnorm_bfp8");
            try checkTt(tt.osai_tt_sync(ctx), "sync rmsnorm_bfp8");
            const out_y = try alloc.alloc(u16, rs_n);
            defer alloc.free(out_y);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, yt, out_y.ptr, rs_n), "dl rmsnorm_bfp8");
            const y_got = try bf16SliceToF32(alloc, out_y);
            defer alloc.free(y_got);
            reportParity("metal_rmsnorm_bfp8_out", computeMetrics(y_ref, y_got), 0.999, &failures);
        }
    }

    // 4. Batched (B=2, T=64) Looped-2 BF16 & BFP8 baseline (+ BFP4 if requested)
    const check_passes: usize = if (loop_passes >= 2) loop_passes else 2;
    try runEndToEndParityCase(alloc, ctx, "batched(2x64) looped-2 bf16 base", 2, 64, check_passes, .bf16, .{}, .{}, 0.999, &failures);
    try runEndToEndParityCase(alloc, ctx, "batched(2x64) looped-2 bfp8 base", 2, 64, check_passes, .bfp8, .{}, .{}, 0.95, &failures);
    if (dtype == .bfp4) {
        try runEndToEndParityCase(alloc, ctx, "batched(2x64) looped-2 bfp4 base", 2, 64, check_passes, .bfp4, .{}, .{}, 0.0, &failures);
    }

    // 4b. Multi-tensor clip_grad_norm_multi (moreh_clip_grad_norm)
    {
        const s = [_]u32{ 32, 32 };
        const n: usize = 32 * 32;
        const h1 = try alloc.alloc(u16, n);
        defer alloc.free(h1);
        const h2 = try alloc.alloc(u16, n);
        defer alloc.free(h2);
        fillBf16Uniform(h1, 0.5, 811);
        fillBf16Uniform(h2, 0.5, 812);
        const f1 = try bf16SliceToF32(alloc, h1);
        defer alloc.free(f1);
        const f2 = try bf16SliceToF32(alloc, h2);
        defer alloc.free(f2);
        var sq_ref: f64 = 0.0;
        for (f1) |x| sq_ref += @as(f64, x) * @as(f64, x);
        for (f2) |x| sq_ref += @as(f64, x) * @as(f64, x);
        const norm_ref: f32 = @floatCast(@sqrt(sq_ref));
        const max_norm: f32 = 1.0;
        const cscale: f64 = if (norm_ref > max_norm) @as(f64, max_norm) / (@as(f64, norm_ref) + 1e-6) else 1.0;
        for (f1) |*x| x.* = @floatCast(@as(f64, x.*) * cscale);

        const g1 = try createFromBf16(ctx, h1, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(g1);
        const g2 = try createFromBf16(ctx, h2, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(g2);
        const gs = [_]*tt.OsaiTtTensor{ g1, g2 };
        var norm_got: f32 = 0.0;
        try checkTt(tt.osai_tt_clip_grad_norm_multi(ctx, &gs, gs.len, max_norm, &norm_got), "clip_grad_norm_multi");
        try checkTt(tt.osai_tt_sync(ctx), "sync clip");
        const norm_ok = isLossDiffBelow(norm_ref, norm_got, 0.15);
        std.debug.print("  [{s}] {s:<44} ref={d:.5} got={d:.5}\n", .{
            if (norm_ok) "PASS" else "FAIL", "clip_grad_norm_multi norm", norm_ref, norm_got,
        });
        if (!norm_ok) failures += 1;
        const out1 = try alloc.alloc(u16, n);
        defer alloc.free(out1);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, g1, out1.ptr, n), "dl clipped g1");
        const g1_got = try bf16SliceToF32(alloc, out1);
        defer alloc.free(g1_got);
        reportParity("clip_grad_norm_multi scaled g1", computeMetrics(f1, g1_got), 0.999, &failures);
    }

    // 5. TALA Looped-2 BF16 end-to-end backward parity
    try runEndToEndParityCase(alloc, ctx, "batched(2x32) looped-2 bf16 TALA", 2, 32, check_passes, .bf16, .{ .tala = true, .tala_base_dim = 32, .tala_stage_dim = 32 }, .{}, 0.999, &failures);

    // 6. Zero-FLOP stack (QK-Norm + x0-anchor + value-res) Looped-2 BF16 end-to-end parity
    try runEndToEndParityCase(alloc, ctx, "batched(2x32) looped-2 bf16 0-FLOP", 2, 32, check_passes, .bf16, .{ .qk_norm = true, .x0_anchor = true, .value_res = true }, .{}, 0.999, &failures);

    // 7. Bare-metal fused tt-metalium rmsnorm_bwd (single-row/core 512x512 & multi-row 4096x512, mt=128 > 110)
    {
        inline for ([_][2]usize{ .{ 512, 512 }, .{ 4096, 512 } }) |dims| {
            const m = dims[0];
            const d = dims[1];
            const sx = [_]u32{ @intCast(m), @intCast(d) };
            const sw = [_]u32{ @intCast(d) };
            const hx = try alloc.alloc(u16, m * d);
            defer alloc.free(hx);
            const hdy = try alloc.alloc(u16, m * d);
            defer alloc.free(hdy);
            const hw = try alloc.alloc(u16, d);
            defer alloc.free(hw);
            fillBf16Normal(hx, 0.5, 901 + m);
            fillBf16Normal(hdy, 0.4, 902 + m);
            fillBf16Normal(hw, 0.3, 903 + m);
            for (hw) |*wv| wv.* = f32ToBf16Rn(bf16ToF32(wv.*) + 1.0);

            const xf = try bf16SliceToF32(alloc, hx);
            defer alloc.free(xf);
            const dyf = try bf16SliceToF32(alloc, hdy);
            defer alloc.free(dyf);
            const wf = try bf16SliceToF32(alloc, hw);
            defer alloc.free(wf);
            const dx_ref = try alloc.alloc(f32, m * d);
            defer alloc.free(dx_ref);
            const dw_ref = try alloc.alloc(f32, d);
            defer alloc.free(dw_ref);
            @memset(dw_ref, 0.0);
            const eps: f32 = 1e-6;
            const df: f64 = @floatFromInt(d);
            for (0..m) |r| {
                const row = r * d;
                var ss: f64 = 0.0;
                for (0..d) |c| {
                    const xv: f64 = xf[row + c];
                    ss += xv * xv;
                }
                const inv: f64 = 1.0 / @sqrt(ss / df + @as(f64, eps));
                var proj_sum: f64 = 0.0;
                for (0..d) |c| {
                    const xh = @as(f64, xf[row + c]) * inv;
                    const dyv: f64 = dyf[row + c];
                    dw_ref[c] = @floatCast(@as(f64, dw_ref[c]) + dyv * xh);
                    proj_sum += (dyv * @as(f64, wf[c])) * xh;
                }
                const proj = proj_sum / df;
                for (0..d) |c| {
                    const xh = @as(f64, xf[row + c]) * inv;
                    dx_ref[row + c] = @floatCast(inv * (@as(f64, dyf[row + c]) * @as(f64, wf[c]) - xh * proj));
                }
            }

            const xt = try createFromBf16(ctx, hx, &sx, .bf16);
            defer tt.osai_tt_tensor_destroy(xt);
            const wt = try createFromBf16(ctx, hw, &sw, .bf16);
            defer tt.osai_tt_tensor_destroy(wt);
            const dyt = try createFromBf16(ctx, hdy, &sx, .bf16);
            defer tt.osai_tt_tensor_destroy(dyt);
            const dxt = try createEmpty(ctx, &sx, .bf16);
            defer tt.osai_tt_tensor_destroy(dxt);
            const dwt = try createEmpty(ctx, &sw, .bf16);
            defer tt.osai_tt_tensor_destroy(dwt);
            try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, xt, wt, dyt, dxt, dwt, eps), "metal rmsnorm_bwd");
            try checkTt(tt.osai_tt_sync(ctx), "sync rmsnorm_bwd");

            const hdx = try alloc.alloc(u16, m * d);
            defer alloc.free(hdx);
            const hdw = try alloc.alloc(u16, d);
            defer alloc.free(hdw);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dxt, hdx.ptr, hdx.len), "dl rmsnorm dx");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dwt, hdw.ptr, hdw.len), "dl rmsnorm dw");
            const dx_got = try bf16SliceToF32(alloc, hdx);
            defer alloc.free(dx_got);
            const dw_got = try bf16SliceToF32(alloc, hdw);
            defer alloc.free(dw_got);
            const lbl_dx = if (m == 512) "metal rmsnorm_bwd dX (512x512)" else "metal rmsnorm_bwd dX (4096x512 multi)";
            const lbl_dw = if (m == 512) "metal rmsnorm_bwd dW (512x512)" else "metal rmsnorm_bwd dW (4096x512 multi)";
            reportParity(lbl_dx, computeMetrics(dx_ref, dx_got), 0.999, &failures);
            reportParity(lbl_dw, computeMetrics(dw_ref, dw_got), 0.999, &failures);
        }
    }

    // 8. Exact 5-step PolarExpress minimax NorMuon (use_polarexpress=1, wide 64x128 & tall 128x64)
    {
        inline for ([_][2]usize{ .{ 64, 128 }, .{ 128, 64 } }) |dims| {
            const rows = dims[0];
            const cols = dims[1];
            const n = rows * cols;
            const s = [_]u32{ @intCast(rows), @intCast(cols) };
            const hw = try alloc.alloc(u16, n);
            defer alloc.free(hw);
            const hg = try alloc.alloc(u16, n);
            defer alloc.free(hg);
            const hm = try alloc.alloc(u16, n);
            defer alloc.free(hm);
            fillBf16Uniform(hw, 0.2, 1610 + rows);
            fillBf16Uniform(hg, 0.5, 1620 + rows);
            fillBf16Uniform(hm, 0.1, 1630 + rows);
            const wf = try bf16SliceToF32(alloc, hw);
            defer alloc.free(wf);
            const gf = try bf16SliceToF32(alloc, hg);
            defer alloc.free(gf);
            const mf = try bf16SliceToF32(alloc, hm);
            defer alloc.free(mf);
            const w_ref = try alloc.alloc(f32, n);
            defer alloc.free(w_ref);
            const m_ref = try alloc.alloc(f32, n);
            defer alloc.free(m_ref);
            @memcpy(w_ref, wf);
            @memcpy(m_ref, mf);

            try cpuNormuonStepEx(alloc, w_ref, gf, m_ref, rows, cols, 0.02, 0.95, 0.05, true, 5, false, true);

            const wt = try createFromBf16(ctx, hw, &s, .f32);
            defer tt.osai_tt_tensor_destroy(wt);
            const gt = try createFromBf16(ctx, hg, &s, .bf16);
            defer tt.osai_tt_tensor_destroy(gt);
            const mt = try createFromBf16(ctx, hm, &s, .f32);
            defer tt.osai_tt_tensor_destroy(mt);
            try checkTt(tt.osai_tt_normuon_step_ex(ctx, wt, gt, mt, 0.02, 0.95, 0.05, 1, 5, 0, 1), "normuon_step_ex PE");
            try checkTt(tt.osai_tt_sync(ctx), "sync normuon PE");
            const out_w_bf16 = try alloc.alloc(u16, n);
            defer alloc.free(out_w_bf16);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, wt, out_w_bf16.ptr, n), "dl normuon PE w");
            const w_got = try bf16SliceToF32(alloc, out_w_bf16);
            defer alloc.free(w_got);
            const lbl = if (rows < cols) "normuon_polarexpress+CWD (64x128 wide)" else "normuon_polarexpress+CWD (128x64 tall)";
            reportParity(lbl, computeMetrics(w_ref, w_got), 0.999, &failures);
        }
    }

    // 9. Fused 4D [B, H, T, Dh] QK-RMSNorm (0 & 1) + Cached Exact RoPE + Causal GQA
    {
        const b: usize = 2;
        const t_len: usize = 64;
        const bt: usize = b * t_len;
        const h: usize = 4;
        const hkv: usize = 2;
        const dh: usize = 64;
        const q_dim: usize = h * dh;
        const kv_dim: usize = hkv * dh;
        const sq2 = [_]u32{ @intCast(bt), @intCast(q_dim) };
        const sk2 = [_]u32{ @intCast(bt), @intCast(kv_dim) };
        const sq4 = [_]u32{ @intCast(b), @intCast(h), @intCast(t_len), @intCast(dh) };
        const sk4 = [_]u32{ @intCast(b), @intCast(hkv), @intCast(t_len), @intCast(dh) };
        const sp = [_]u32{ @intCast(b), @intCast(h), @intCast(t_len), @intCast(t_len) };
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        const theta: f32 = 10000.0;
        const eps: f32 = 1e-6;

        const hq = try alloc.alloc(u16, bt * q_dim);
        defer alloc.free(hq);
        const hk = try alloc.alloc(u16, bt * kv_dim);
        defer alloc.free(hk);
        const hv = try alloc.alloc(u16, bt * kv_dim);
        defer alloc.free(hv);
        const hdo = try alloc.alloc(u16, bt * q_dim);
        defer alloc.free(hdo);
        fillBf16Normal(hq, 0.4, 1701);
        fillBf16Normal(hk, 0.4, 1702);
        fillBf16Normal(hv, 0.4, 1703);
        fillBf16Normal(hdo, 0.4, 1704);

        const q_in_f = try bf16SliceToF32(alloc, hq);
        defer alloc.free(q_in_f);
        const k_in_f = try bf16SliceToF32(alloc, hk);
        defer alloc.free(k_in_f);
        const v_in_f = try bf16SliceToF32(alloc, hv);
        defer alloc.free(v_in_f);
        const do_f = try bf16SliceToF32(alloc, hdo);
        defer alloc.free(do_f);

        inline for ([_]bool{ false, true }) |do_qkn| {
            const q_n = try alloc.alloc(f32, bt * q_dim);
            defer alloc.free(q_n);
            const k_n = try alloc.alloc(f32, bt * kv_dim);
            defer alloc.free(k_n);
            const q_r = try alloc.alloc(f32, bt * q_dim);
            defer alloc.free(q_r);
            const k_r = try alloc.alloc(f32, bt * kv_dim);
            defer alloc.free(k_r);
            const o_ref = try alloc.alloc(f32, bt * q_dim);
            defer alloc.free(o_ref);
            const p_ref = try alloc.alloc(f32, b * h * t_len * t_len);
            defer alloc.free(p_ref);
            const dq_ref = try alloc.alloc(f32, bt * q_dim);
            defer alloc.free(dq_ref);
            const dk_ref = try alloc.alloc(f32, bt * kv_dim);
            defer alloc.free(dk_ref);
            const dv_ref = try alloc.alloc(f32, bt * kv_dim);
            defer alloc.free(dv_ref);
            const dq_pre_ref = try alloc.alloc(f32, bt * q_dim);
            defer alloc.free(dq_pre_ref);
            const dk_pre_ref = try alloc.alloc(f32, bt * kv_dim);
            defer alloc.free(dk_pre_ref);

            if (do_qkn) {
                cpuRmsNormUnitFwd(q_in_f, q_n, bt * h, dh, eps);
                cpuRmsNormUnitFwd(k_in_f, k_n, bt * hkv, dh, eps);
            } else {
                @memcpy(q_n, q_in_f);
                @memcpy(k_n, k_in_f);
            }
            @memcpy(q_r, q_n);
            @memcpy(k_r, k_n);
            cpuApplyRopeHalfSplitImpl(q_r, b, t_len, h, dh, theta, false);
            cpuApplyRopeHalfSplitImpl(k_r, b, t_len, hkv, dh, theta, false);
            try cpuGqaCausalFwdBatched(alloc, q_r, k_r, v_in_f, o_ref, p_ref, b, t_len, h, hkv, dh, attn_scale);
            try cpuGqaCausalBwdBatched(alloc, q_r, k_r, v_in_f, p_ref, do_f, dq_ref, dk_ref, dv_ref, b, t_len, h, hkv, dh, attn_scale);
            cpuApplyRopeHalfSplitImpl(dq_ref, b, t_len, h, dh, theta, true);
            cpuApplyRopeHalfSplitImpl(dk_ref, b, t_len, hkv, dh, theta, true);
            const final_dq_ref = if (do_qkn) blk: {
                cpuRmsNormUnitBwd(q_in_f, dq_ref, dq_pre_ref, bt * h, dh, eps);
                break :blk dq_pre_ref;
            } else dq_ref;
            const final_dk_ref = if (do_qkn) blk: {
                cpuRmsNormUnitBwd(k_in_f, dk_ref, dk_pre_ref, bt * hkv, dh, eps);
                break :blk dk_pre_ref;
            } else dk_ref;

            const qt = try createFromBf16(ctx, hq, &sq2, .bf16);
            defer tt.osai_tt_tensor_destroy(qt);
            const kt = try createFromBf16(ctx, hk, &sk2, .bf16);
            defer tt.osai_tt_tensor_destroy(kt);
            const vt = try createFromBf16(ctx, hv, &sk2, .bf16);
            defer tt.osai_tt_tensor_destroy(vt);
            const dot = try createFromBf16(ctx, hdo, &sq2, .bf16);
            defer tt.osai_tt_tensor_destroy(dot);
            const q4t = try createEmpty(ctx, &sq4, .bf16);
            defer tt.osai_tt_tensor_destroy(q4t);
            const k4t = try createEmpty(ctx, &sk4, .bf16);
            defer tt.osai_tt_tensor_destroy(k4t);
            const ot = try createEmpty(ctx, &sq2, .bf16);
            defer tt.osai_tt_tensor_destroy(ot);
            const pt = try createEmpty(ctx, &sp, .bf16);
            defer tt.osai_tt_tensor_destroy(pt);
            const dqt = try createEmpty(ctx, &sq2, .bf16);
            defer tt.osai_tt_tensor_destroy(dqt);
            const dkt = try createEmpty(ctx, &sk2, .bf16);
            defer tt.osai_tt_tensor_destroy(dkt);
            const dvt = try createEmpty(ctx, &sk2, .bf16);
            defer tt.osai_tt_tensor_destroy(dvt);

            try checkTt(
                tt.osai_tt_gqa_rope_causal_fwd_train_batched(ctx, qt, kt, vt, q4t, k4t, ot, pt, @intCast(b), @intCast(t_len), @intCast(h), @intCast(hkv), @intCast(dh), @intFromBool(do_qkn), eps, theta, attn_scale),
                "gqa_rope_fwd",
            );
            try checkTt(
                tt.osai_tt_gqa_rope_causal_bwd_batched(ctx, q4t, k4t, if (do_qkn) qt else null, if (do_qkn) kt else null, vt, pt, dot, dqt, dkt, dvt, @intCast(b), @intCast(t_len), @intCast(h), @intCast(hkv), @intCast(dh), @intFromBool(do_qkn), eps, theta, attn_scale),
                "gqa_rope_bwd",
            );
            try checkTt(tt.osai_tt_sync(ctx), "sync gqa_rope");

            const ho = try alloc.alloc(u16, bt * q_dim);
            defer alloc.free(ho);
            const hp = try alloc.alloc(u16, b * h * t_len * t_len);
            defer alloc.free(hp);
            const hdq = try alloc.alloc(u16, bt * q_dim);
            defer alloc.free(hdq);
            const hdk = try alloc.alloc(u16, bt * kv_dim);
            defer alloc.free(hdk);
            const hdv = try alloc.alloc(u16, bt * kv_dim);
            defer alloc.free(hdv);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ot, ho.ptr, ho.len), "dl gqa_rope o");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, pt, hp.ptr, hp.len), "dl gqa_rope p");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dqt, hdq.ptr, hdq.len), "dl gqa_rope dq");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dkt, hdk.ptr, hdk.len), "dl gqa_rope dk");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dvt, hdv.ptr, hdv.len), "dl gqa_rope dv");
            const o_got = try bf16SliceToF32(alloc, ho);
            defer alloc.free(o_got);
            const p_got = try bf16SliceToF32(alloc, hp);
            defer alloc.free(p_got);
            const dq_got = try bf16SliceToF32(alloc, hdq);
            defer alloc.free(dq_got);
            const dk_got = try bf16SliceToF32(alloc, hdk);
            defer alloc.free(dk_got);
            const dv_got = try bf16SliceToF32(alloc, hdv);
            defer alloc.free(dv_got);
            const tag = if (do_qkn) "qkn=1" else "qkn=0";
            reportParity("gqa_rope_fwd out (" ++ tag ++ ")", computeMetrics(o_ref, o_got), 0.999, &failures);
            reportParity("gqa_rope_fwd probs (" ++ tag ++ ")", computeMetrics(p_ref, p_got), 0.999, &failures);
            reportParity("gqa_rope_bwd dq (" ++ tag ++ ")", computeMetrics(final_dq_ref, dq_got), 0.999, &failures);
            reportParity("gqa_rope_bwd dk (" ++ tag ++ ")", computeMetrics(final_dk_ref, dk_got), 0.999, &failures);
            reportParity("gqa_rope_bwd dv (" ++ tag ++ ")", computeMetrics(dv_ref, dv_got), 0.999, &failures);
        }
    }

    // 10. ShortConv4 (B=2, T=32, D=64) fwd/bwd + strict zero cross-batch leakage
    {
        const b: usize = 2;
        const t_len: usize = 32;
        const d: usize = 64;
        const bt: usize = b * t_len;
        const sx = [_]u32{ @intCast(bt), @intCast(d) };
        const sw = [_]u32{ 4, @intCast(d) };
        const hx = try alloc.alloc(u16, bt * d);
        defer alloc.free(hx);
        const hx_pert = try alloc.alloc(u16, bt * d);
        defer alloc.free(hx_pert);
        const hw = try alloc.alloc(u16, 4 * d);
        defer alloc.free(hw);
        const hdy = try alloc.alloc(u16, bt * d);
        defer alloc.free(hdy);
        fillBf16Normal(hx, 0.5, 1801);
        @memcpy(hx_pert, hx);
        for (0..(t_len * d)) |i| hx_pert[i] = f32ToBf16Rn(bf16ToF32(hx_pert[i]) + 2.0);
        fillBf16Normal(hw, 0.2, 1802);
        fillBf16Normal(hdy, 0.4, 1803);

        const xf = try bf16SliceToF32(alloc, hx);
        defer alloc.free(xf);
        const wf = try bf16SliceToF32(alloc, hw);
        defer alloc.free(wf);
        const dyf = try bf16SliceToF32(alloc, hdy);
        defer alloc.free(dyf);
        const y_ref = try alloc.alloc(f32, bt * d);
        defer alloc.free(y_ref);
        const dx_ref = try alloc.alloc(f32, bt * d);
        defer alloc.free(dx_ref);
        const dw_ref = try alloc.alloc(f32, 4 * d);
        defer alloc.free(dw_ref);
        cpuShortConv4FwdBatched(xf, wf, y_ref, b, t_len, d);
        cpuShortConv4BwdBatched(xf, wf, dyf, dx_ref, dw_ref, b, t_len, d, false);

        const xt = try createFromBf16(ctx, hx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(xt);
        const xpt = try createFromBf16(ctx, hx_pert, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(xpt);
        const wt = try createFromBf16(ctx, hw, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(wt);
        const dyt = try createFromBf16(ctx, hdy, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(dyt);
        const yt = try createEmpty(ctx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(yt);
        const ypt = try createEmpty(ctx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(ypt);
        const dxt = try createEmpty(ctx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(dxt);
        const dwt = try createEmpty(ctx, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(dwt);
        try checkTt(tt.osai_tt_shortconv4_fwd_batched(ctx, xt, wt, yt, @intCast(b), @intCast(t_len), @intCast(d)), "shortconv4_fwd");
        try checkTt(tt.osai_tt_shortconv4_fwd_batched(ctx, xpt, wt, ypt, @intCast(b), @intCast(t_len), @intCast(d)), "shortconv4_fwd_pert");
        try checkTt(tt.osai_tt_shortconv4_bwd_batched(ctx, xt, wt, dyt, dxt, dwt, @intCast(b), @intCast(t_len), @intCast(d)), "shortconv4_bwd");
        try checkTt(tt.osai_tt_sync(ctx), "sync shortconv4");

        const hy = try alloc.alloc(u16, bt * d);
        defer alloc.free(hy);
        const hyp = try alloc.alloc(u16, bt * d);
        defer alloc.free(hyp);
        const hdx = try alloc.alloc(u16, bt * d);
        defer alloc.free(hdx);
        const hdw = try alloc.alloc(u16, 4 * d);
        defer alloc.free(hdw);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, yt, hy.ptr, hy.len), "dl sc y");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ypt, hyp.ptr, hyp.len), "dl sc yp");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dxt, hdx.ptr, hdx.len), "dl sc dx");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dwt, hdw.ptr, hdw.len), "dl sc dw");
        const y_got = try bf16SliceToF32(alloc, hy);
        defer alloc.free(y_got);
        const yp_got = try bf16SliceToF32(alloc, hyp);
        defer alloc.free(yp_got);
        const dx_got = try bf16SliceToF32(alloc, hdx);
        defer alloc.free(dx_got);
        const dw_got = try bf16SliceToF32(alloc, hdw);
        defer alloc.free(dw_got);
        reportParity("shortconv4_fwd y (2x32x64)", computeMetrics(y_ref, y_got), 0.999, &failures);
        reportParity("shortconv4_bwd dX (2x32x64)", computeMetrics(dx_ref, dx_got), 0.999, &failures);
        reportParity("shortconv4_bwd dW (4x64)", computeMetrics(dw_ref, dw_got), 0.999, &failures);
        const b1_leak = computeMetrics(y_got[t_len * d ..], yp_got[t_len * d ..]);
        const leak_ok = b1_leak.max_abs == 0.0;
        std.debug.print("  [{s}] {s:<44} batch1 MaxAbs={d:.6}\n", .{
            if (leak_ok) "PASS" else "FAIL", "shortconv4 zero cross-batch leak", b1_leak.max_abs,
        });
        if (!leak_ok) failures += 1;
    }

    // 11. BlockAttnRes (BT=64, D=64, K=4) fwd/bwd
    {
        const bt: usize = 64;
        const d: usize = 64;
        const k: usize = 4;
        const eps: f32 = 1e-6;
        const sx = [_]u32{ @intCast(bt), @intCast(d) };
        const sq = [_]u32{ @intCast(d) };
        const sa = [_]u32{ @intCast(bt), @intCast(k) };

        var hs: [k][]u16 = undefined;
        var fs: [k][]f32 = undefined;
        var ds_ref: [k][]f32 = undefined;
        var ts: [k]*tt.OsaiTtTensor = undefined;
        var dts: [k]*tt.OsaiTtTensor = undefined;
        for (0..k) |j| {
            hs[j] = try alloc.alloc(u16, bt * d);
            fillBf16Normal(hs[j], 0.5, 1900 + j);
            fs[j] = try bf16SliceToF32(alloc, hs[j]);
            ds_ref[j] = try alloc.alloc(f32, bt * d);
            @memset(ds_ref[j], 0.0);
            ts[j] = try createFromBf16(ctx, hs[j], &sx, .bf16);
            dts[j] = try createEmpty(ctx, &sx, .bf16);
        }
        defer for (0..k) |j| {
            alloc.free(hs[j]);
            alloc.free(fs[j]);
            alloc.free(ds_ref[j]);
            tt.osai_tt_tensor_destroy(ts[j]);
            tt.osai_tt_tensor_destroy(dts[j]);
        };
        const hwq = try alloc.alloc(u16, d);
        defer alloc.free(hwq);
        const hdo = try alloc.alloc(u16, bt * d);
        defer alloc.free(hdo);
        fillBf16Normal(hwq, 0.3, 1950);
        fillBf16Normal(hdo, 0.4, 1951);
        const wq_f = try bf16SliceToF32(alloc, hwq);
        defer alloc.free(wq_f);
        const do_f = try bf16SliceToF32(alloc, hdo);
        defer alloc.free(do_f);
        const o_ref = try alloc.alloc(f32, bt * d);
        defer alloc.free(o_ref);
        const a_ref = try alloc.alloc(f32, bt * k);
        defer alloc.free(a_ref);
        const dwq_ref = try alloc.alloc(f32, d);
        defer alloc.free(dwq_ref);
        @memset(dwq_ref, 0.0);
        var fs_const: [k][]const f32 = undefined;
        for (0..k) |j| fs_const[j] = fs[j];
        try cpuBlockAttnResFwd(alloc, &fs_const, wq_f, o_ref, a_ref, bt, d, eps);
        try cpuBlockAttnResBwd(alloc, &fs_const, wq_f, a_ref, do_f, &ds_ref, dwq_ref, bt, d, eps);

        const wqt = try createFromBf16(ctx, hwq, &sq, .bf16);
        defer tt.osai_tt_tensor_destroy(wqt);
        const dot = try createFromBf16(ctx, hdo, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(dot);
        const ot = try createEmpty(ctx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(ot);
        const at = try createEmpty(ctx, &sa, .f32);
        defer tt.osai_tt_tensor_destroy(at);
        const dwqt = try createEmpty(ctx, &sq, .bf16);
        defer tt.osai_tt_tensor_destroy(dwqt);
        var ts_const: [k]*const tt.OsaiTtTensor = undefined;
        for (0..k) |j| ts_const[j] = ts[j];
        try checkTt(tt.osai_tt_block_attn_res_fwd(ctx, &ts_const, @intCast(k), wqt, ot, at, eps), "bar_fwd");
        try checkTt(tt.osai_tt_block_attn_res_bwd(ctx, &ts_const, @intCast(k), wqt, at, dot, &dts, dwqt, eps), "bar_bwd");
        try checkTt(tt.osai_tt_sync(ctx), "sync bar");

        const ho = try alloc.alloc(u16, bt * d);
        defer alloc.free(ho);
        const ha = try alloc.alloc(u16, bt * k);
        defer alloc.free(ha);
        const hdwq = try alloc.alloc(u16, d);
        defer alloc.free(hdwq);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ot, ho.ptr, ho.len), "dl bar o");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, at, ha.ptr, ha.len), "dl bar a");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dwqt, hdwq.ptr, hdwq.len), "dl bar dwq");
        const o_got = try bf16SliceToF32(alloc, ho);
        defer alloc.free(o_got);
        const a_got = try bf16SliceToF32(alloc, ha);
        defer alloc.free(a_got);
        const dwq_got = try bf16SliceToF32(alloc, hdwq);
        defer alloc.free(dwq_got);
        reportParity("block_attn_res_fwd out (64x64, K=4)", computeMetrics(o_ref, o_got), 0.999, &failures);
        reportParity("block_attn_res_fwd alphas (64x4)", computeMetrics(a_ref, a_got), 0.999, &failures);
        reportParity("block_attn_res_bwd dw_q (64)", computeMetrics(dwq_ref, dwq_got), 0.999, &failures);
        for (0..k) |j| {
            const hds = try alloc.alloc(u16, bt * d);
            defer alloc.free(hds);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dts[j], hds.ptr, hds.len), "dl bar dstate");
            const ds_got = try bf16SliceToF32(alloc, hds);
            defer alloc.free(ds_got);
            reportParity("block_attn_res_bwd dstate", computeMetrics(ds_ref[j], ds_got), 0.999, &failures);
        }
    }

    // 12. v3 End-to-End Looped-2 BF16 parity: ShortConv4, Full-Rank TALA-Res, BlockAttnRes, and Combined Stack
    try runEndToEndParityCase(alloc, ctx, "batched(2x32) looped-2 bf16 ShortConv4", 2, 32, check_passes, .bf16, .{ .shortconv = true }, .{}, 0.999, &failures);
    try runEndToEndParityCase(alloc, ctx, "batched(2x32) looped-2 bf16 TALA-Res", 2, 32, check_passes, .bf16, .{ .tala_res = true, .tala_base_dim = 32 }, .{}, 0.999, &failures);
    try runEndToEndParityCase(alloc, ctx, "batched(2x32) looped-2 bf16 BlockAR", 2, 32, check_passes, .bf16, .{ .block_attn_res = true }, .{}, 0.999, &failures);
    try runEndToEndParityCase(
        alloc, ctx, "batched(2x32) looped-2 bf16 v3-combo", 2, 32, check_passes, .bf16,
        .{ .tala_res = true, .tala_base_dim = 32, .shortconv = true, .block_attn_res = true, .qk_norm = true, .x0_anchor = true, .value_res = true },
        .{}, 0.999, &failures,
    );

    // 13. v4 2D-Multicast Matmul (NN / NT / TN) parity vs CPU and vs default nullopt
    {
        const m: usize = 256;
        const k: usize = 128;
        const n: usize = 192;
        inline for ([_]struct { ta: bool, tb: bool, dt: TrainDType, fid: tt.MathFidelity, min_pcc: f64, tag: []const u8 }{
            .{ .ta = false, .tb = false, .dt = .bf16, .fid = .hifi4, .min_pcc = 0.9999, .tag = "2d_mcast NN bf16 HiFi4" },
            .{ .ta = false, .tb = true, .dt = .bf16, .fid = .hifi4, .min_pcc = 0.9999, .tag = "2d_mcast NT bf16 HiFi4" },
            .{ .ta = true, .tb = false, .dt = .bf16, .fid = .hifi4, .min_pcc = 0.9999, .tag = "2d_mcast TN bf16 HiFi4" },
            .{ .ta = false, .tb = false, .dt = .bfp8, .fid = .hifi2, .min_pcc = 0.998, .tag = "2d_mcast NN bfp8 HiFi2" },
            .{ .ta = true, .tb = false, .dt = .bfp8, .fid = .hifi2, .min_pcc = 0.998, .tag = "2d_mcast TN bfp8 HiFi2" },
            .{ .ta = false, .tb = false, .dt = .bfp8, .fid = .lofi, .min_pcc = 0.995, .tag = "2d_mcast NN bfp8 LoFi" },
            .{ .ta = true, .tb = false, .dt = .bfp8, .fid = .lofi, .min_pcc = 0.995, .tag = "2d_mcast TN bfp8 LoFi" },
        }) |tc| {
            const ar: usize = if (tc.ta) k else m;
            const ac: usize = if (tc.ta) m else k;
            const br: usize = if (tc.tb) n else k;
            const bc: usize = if (tc.tb) k else n;
            const sa = [_]u32{ @intCast(ar), @intCast(ac) };
            const sb = [_]u32{ @intCast(br), @intCast(bc) };
            const sc_s = [_]u32{ @intCast(m), @intCast(n) };
            const ha = try alloc.alloc(u16, ar * ac);
            defer alloc.free(ha);
            const hb = try alloc.alloc(u16, br * bc);
            defer alloc.free(hb);
            fillBf16Normal(ha, 0.3, 2101);
            fillBf16Normal(hb, 0.3, 2102);
            const af = try bf16SliceToF32(alloc, ha);
            defer alloc.free(af);
            const bf = try bf16SliceToF32(alloc, hb);
            defer alloc.free(bf);
            const cf = try alloc.alloc(f32, m * n);
            defer alloc.free(cf);
            cpuMatmul(af, bf, cf, m, k, n, tc.ta, tc.tb, false);

            const at = try createFromBf16(ctx, ha, &sa, tc.dt.ttDType());
            defer tt.osai_tt_tensor_destroy(at);
            const bt_t = try createFromBf16(ctx, hb, &sb, tc.dt.ttDType());
            defer tt.osai_tt_tensor_destroy(bt_t);
            const ct = try createEmpty(ctx, &sc_s, .bf16);
            defer tt.osai_tt_tensor_destroy(ct);
            try checkTt(tt.osai_tt_matmul_ex(ctx, at, bt_t, ct, @intFromBool(tc.ta), @intFromBool(tc.tb), @intFromEnum(tc.fid), 1), "matmul_ex 2d");
            try checkTt(tt.osai_tt_sync(ctx), "sync matmul_ex");
            const hc = try alloc.alloc(u16, m * n);
            defer alloc.free(hc);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ct, hc.ptr, hc.len), "dl matmul_ex");
            const cg = try bf16SliceToF32(alloc, hc);
            defer alloc.free(cg);
            reportParity(tc.tag, computeMetrics(cf, cg), tc.min_pcc, &failures);
        }
    }

    // 14. v4 Bare-metal Fused-GU SwiGLU (std + softcap, BF16 + BFP8_B, >4 tiles/core across 110 cores)
    {
        const bt: usize = 512;
        const ff: usize = 1024;
        const s_gu = [_]u32{ @intCast(bt), @intCast(2 * ff) };
        const s_ff = [_]u32{ @intCast(bt), @intCast(ff) };
        const hg = try alloc.alloc(u16, bt * ff);
        defer alloc.free(hg);
        const hu = try alloc.alloc(u16, bt * ff);
        defer alloc.free(hu);
        const hdo = try alloc.alloc(u16, bt * ff);
        defer alloc.free(hdo);
        fillBf16Normal(hg, 1.5, 2201);
        fillBf16Normal(hu, 1.2, 2202);
        fillBf16Normal(hdo, 0.5, 2203);
        const hgu = try packColsBf16(alloc, bt, &.{ .{ .data = hg, .cols = ff }, .{ .data = hu, .cols = ff } });
        defer alloc.free(hgu);
        const gf = try bf16SliceToF32(alloc, hg);
        defer alloc.free(gf);
        const uf = try bf16SliceToF32(alloc, hu);
        defer alloc.free(uf);
        const dof = try bf16SliceToF32(alloc, hdo);
        defer alloc.free(dof);
        inline for ([_]bool{ false, true }) |sc_flag| {
            const out_ref = try alloc.alloc(f32, bt * ff);
            defer alloc.free(out_ref);
            const dg_ref = try alloc.alloc(f32, bt * ff);
            defer alloc.free(dg_ref);
            const du_ref = try alloc.alloc(f32, bt * ff);
            defer alloc.free(du_ref);
            cpuSwiGluFwd(gf, uf, out_ref, sc_flag);
            cpuSwiGluBwd(gf, uf, dof, dg_ref, du_ref, sc_flag);
            inline for ([_]tt.DType{ .bf16, .bfp8_b }) |dt_k| {
                const gut = try createFromBf16(ctx, hgu, &s_gu, dt_k);
                defer tt.osai_tt_tensor_destroy(gut);
                const dot = try createFromBf16(ctx, hdo, &s_ff, dt_k);
                defer tt.osai_tt_tensor_destroy(dot);
                const ot = try createEmpty(ctx, &s_ff, dt_k);
                defer tt.osai_tt_tensor_destroy(ot);
                const dgut = try createEmpty(ctx, &s_gu, dt_k);
                defer tt.osai_tt_tensor_destroy(dgut);
                try checkTt(tt.osai_tt_metal_swiglu_fwd_fused_gu(ctx, gut, ot, @intFromBool(sc_flag)), "swiglu_fwd_fused_gu");
                try checkTt(tt.osai_tt_metal_swiglu_bwd_fused_gu(ctx, gut, dot, dgut, @intFromBool(sc_flag)), "swiglu_bwd_fused_gu");
                try checkTt(tt.osai_tt_sync(ctx), "sync swiglu_fused_gu");
                const ho = try alloc.alloc(u16, bt * ff);
                defer alloc.free(ho);
                const hdgu = try alloc.alloc(u16, bt * 2 * ff);
                defer alloc.free(hdgu);
                try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ot, ho.ptr, ho.len), "dl swiglu_gu o");
                try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dgut, hdgu.ptr, hdgu.len), "dl swiglu_gu dgu");
                const og = try bf16SliceToF32(alloc, ho);
                defer alloc.free(og);
                const dgug = try bf16SliceToF32(alloc, hdgu);
                defer alloc.free(dgug);
                const dgg = try extractColSliceF32(alloc, dgug, bt, 2 * ff, 0, ff);
                defer alloc.free(dgg);
                const dug = try extractColSliceF32(alloc, dgug, bt, 2 * ff, ff, ff);
                defer alloc.free(dug);
                const min_p: f64 = if (dt_k == .bf16) 0.999 else 0.995;
                const dtag = if (dt_k == .bf16) "bf16" else "bfp8";
                const ctag = if (sc_flag) "soft" else "std";
                reportParity("swiglu_fwd_fused_gu (" ++ ctag ++ "," ++ dtag ++ ")", computeMetrics(out_ref, og), min_p, &failures);
                reportParity("swiglu_bwd_fused_gu dg (" ++ ctag ++ "," ++ dtag ++ ")", computeMetrics(dg_ref, dgg), min_p, &failures);
                reportParity("swiglu_bwd_fused_gu du (" ++ ctag ++ "," ++ dtag ++ ")", computeMetrics(du_ref, dug), min_p, &failures);
            }
        }
    }

    // 15. v4 Bare-metal 4D RoPE, Causal Scale Softmax (incl. all-negative rows), and Softmax Bwd Scale
    {
        const b: usize = 2;
        const h: usize = 4;
        const t_len: usize = 64;
        const dh: usize = 64;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
        const sx = [_]u32{ @intCast(b), @intCast(h), @intCast(t_len), @intCast(dh) };
        const ss = [_]u32{ @intCast(b), @intCast(h), @intCast(t_len), @intCast(t_len) };

        const hx = try alloc.alloc(u16, b * h * t_len * dh);
        defer alloc.free(hx);
        fillBf16Normal(hx, 0.5, 2301);
        const xf = try bf16SliceToF32(alloc, hx);
        defer alloc.free(xf);
        const rf_bhtd = try alloc.alloc(f32, xf.len);
        defer alloc.free(rf_bhtd);
        const rb_bhtd = try alloc.alloc(f32, xf.len);
        defer alloc.free(rb_bhtd);
        // cpuApplyRopeHalfSplitImpl operates on [B, T, H, Dh], transpose around it
        const xf_bthd = try alloc.alloc(f32, xf.len);
        defer alloc.free(xf_bthd);
        for (0..b) |bi| for (0..h) |hi| for (0..t_len) |ti| for (0..dh) |di| {
            xf_bthd[((bi * t_len + ti) * h + hi) * dh + di] = xf[((bi * h + hi) * t_len + ti) * dh + di];
        };
        const rf_bthd = try alloc.dupe(f32, xf_bthd);
        defer alloc.free(rf_bthd);
        const rb_bthd = try alloc.dupe(f32, xf_bthd);
        defer alloc.free(rb_bthd);
        cpuApplyRopeHalfSplitImpl(rf_bthd, b, t_len, h, dh, 10000.0, false);
        cpuApplyRopeHalfSplitImpl(rb_bthd, b, t_len, h, dh, 10000.0, true);
        for (0..b) |bi| for (0..h) |hi| for (0..t_len) |ti| for (0..dh) |di| {
            rf_bhtd[((bi * h + hi) * t_len + ti) * dh + di] = rf_bthd[((bi * t_len + ti) * h + hi) * dh + di];
            rb_bhtd[((bi * h + hi) * t_len + ti) * dh + di] = rb_bthd[((bi * t_len + ti) * h + hi) * dh + di];
        };

        inline for ([_]tt.DType{ .bf16, .bfp8_b }) |dt_k| {
            const xt = try createFromBf16(ctx, hx, &sx, dt_k);
            defer tt.osai_tt_tensor_destroy(xt);
            const ot_f = try createEmpty(ctx, &sx, dt_k);
            defer tt.osai_tt_tensor_destroy(ot_f);
            const ot_b = try createEmpty(ctx, &sx, dt_k);
            defer tt.osai_tt_tensor_destroy(ot_b);
            try checkTt(tt.osai_tt_metal_rope_half_split_4d(ctx, xt, ot_f, 10000.0, 0), "metal rope4d fwd");
            try checkTt(tt.osai_tt_metal_rope_half_split_4d(ctx, xt, ot_b, 10000.0, 1), "metal rope4d bwd");
            try checkTt(tt.osai_tt_sync(ctx), "sync rope4d");
            const hof = try alloc.alloc(u16, xf.len);
            defer alloc.free(hof);
            const hob = try alloc.alloc(u16, xf.len);
            defer alloc.free(hob);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ot_f, hof.ptr, hof.len), "dl rope4d fwd");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ot_b, hob.ptr, hob.len), "dl rope4d bwd");
            const ogf = try bf16SliceToF32(alloc, hof);
            defer alloc.free(ogf);
            const ogb = try bf16SliceToF32(alloc, hob);
            defer alloc.free(ogb);
            const dtag = if (dt_k == .bf16) "bf16" else "bfp8";
            const min_p: f64 = if (dt_k == .bf16) 0.9999 else 0.998;
            reportParity("metal_rope_half_split_4d fwd (" ++ dtag ++ ")", computeMetrics(rf_bhtd, ogf), min_p, &failures);
            reportParity("metal_rope_half_split_4d bwd (" ++ dtag ++ ")", computeMetrics(rb_bhtd, ogb), min_p, &failures);
        }

        // Causal scale softmax with EXPLICIT ALL-NEGATIVE scores (catches reduce_tile<MAX> init bugs!) + softmax_bwd_scale
        const hs = try alloc.alloc(u16, b * h * t_len * t_len);
        defer alloc.free(hs);
        const hdp = try alloc.alloc(u16, b * h * t_len * t_len);
        defer alloc.free(hdp);
        var rng_s: u64 = 2401;
        for (hs) |*val| val.* = f32ToBf16Rn(@floatCast(-12.0 + uniform01(&rng_s) * 10.0)); // ALL STRICTLY NEGATIVE in [-12, -2]!
        fillBf16Normal(hdp, 0.5, 2402);
        const sf = try bf16SliceToF32(alloc, hs);
        defer alloc.free(sf);
        const dpf = try bf16SliceToF32(alloc, hdp);
        defer alloc.free(dpf);
        const p_ref = try alloc.alloc(f32, sf.len);
        defer alloc.free(p_ref);
        const ds_ref = try alloc.alloc(f32, sf.len);
        defer alloc.free(ds_ref);
        for (0..(b * h)) |bh| {
            for (0..t_len) |r| {
                const row = (bh * t_len + r) * t_len;
                var mx: f64 = -1.0e30;
                for (0..(r + 1)) |c| {
                    const v = @as(f64, sf[row + c]) * @as(f64, attn_scale);
                    if (v > mx) mx = v;
                }
                var sum_e: f64 = 0.0;
                for (0..t_len) |c| {
                    if (c <= r) {
                        const e = @exp(@as(f64, sf[row + c]) * @as(f64, attn_scale) - mx);
                        p_ref[row + c] = @floatCast(e);
                        sum_e += e;
                    } else {
                        p_ref[row + c] = 0.0;
                    }
                }
                var rdot: f64 = 0.0;
                for (0..(r + 1)) |c| {
                    const pv = @as(f64, p_ref[row + c]) / sum_e;
                    p_ref[row + c] = @floatCast(pv);
                    rdot += pv * @as(f64, dpf[row + c]);
                }
                for (0..t_len) |c| {
                    ds_ref[row + c] = if (c <= r) @floatCast(@as(f64, p_ref[row + c]) * (@as(f64, dpf[row + c]) - rdot) * @as(f64, attn_scale)) else 0.0;
                }
            }
        }
        inline for ([_]tt.DType{ .bf16, .bfp8_b }) |dt_k| {
            const st = try createFromBf16(ctx, hs, &ss, dt_k);
            defer tt.osai_tt_tensor_destroy(st);
            const pt = try createEmpty(ctx, &ss, dt_k);
            defer tt.osai_tt_tensor_destroy(pt);
            const dpt = try createFromBf16(ctx, hdp, &ss, dt_k);
            defer tt.osai_tt_tensor_destroy(dpt);
            const dst = try createEmpty(ctx, &ss, dt_k);
            defer tt.osai_tt_tensor_destroy(dst);
            try checkTt(tt.osai_tt_metal_causal_scale_softmax(ctx, st, pt, attn_scale), "metal causal_softmax");
            try checkTt(tt.osai_tt_metal_softmax_bwd_scale(ctx, pt, dpt, dst, attn_scale), "metal softmax_bwd_scale");
            try checkTt(tt.osai_tt_sync(ctx), "sync metal softmax");
            const hp = try alloc.alloc(u16, sf.len);
            defer alloc.free(hp);
            const hds = try alloc.alloc(u16, sf.len);
            defer alloc.free(hds);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, pt, hp.ptr, hp.len), "dl metal probs");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dst, hds.ptr, hds.len), "dl metal ds");
            const pg = try bf16SliceToF32(alloc, hp);
            defer alloc.free(pg);
            const dsg = try bf16SliceToF32(alloc, hds);
            defer alloc.free(dsg);
            const dtag = if (dt_k == .bf16) "bf16" else "bfp8";
            const min_p: f64 = if (dt_k == .bf16) 0.999 else 0.995;
            reportParity("causal_softmax all-neg (" ++ dtag ++ ")", computeMetrics(p_ref, pg), min_p, &failures);
            reportParity("softmax_bwd_scale (" ++ dtag ++ ")", computeMetrics(ds_ref, dsg), min_p, &failures);
        }
        // Multi-row-per-core (>110 cores) CB-wrap regression test (T=512, B=4, H=8 -> 512 rows, ~5 rows/core!)
        {
            const mb: usize = 4;
            const mh: usize = 8;
            const mhkv: usize = 4;
            const mt: usize = 512;
            const mbt: usize = mb * mt;
            const mq: usize = mh * dh;
            const mkv: usize = mhkv * dh;
            const mqkv: usize = mq + 2 * mkv;
            const sm_shp = [_]u32{ @intCast(mb), @intCast(mh), @intCast(mt), @intCast(mt) };
            const qkv_shp = [_]u32{ @intCast(mbt), @intCast(mqkv) };
            const o_shp = [_]u32{ @intCast(mbt), @intCast(mq) };
            const q4_shp = [_]u32{ @intCast(mb), @intCast(mh), @intCast(mt), @intCast(dh) };
            const k4_shp = [_]u32{ @intCast(mb), @intCast(mhkv), @intCast(mt), @intCast(dh) };
            const hs_m = try alloc.alloc(u16, mb * mh * mt * mt);
            defer alloc.free(hs_m);
            fillBf16Normal(hs_m, 0.5, 2501);
            const hqkv_m = try alloc.alloc(u16, mbt * mqkv);
            defer alloc.free(hqkv_m);
            fillBf16Normal(hqkv_m, 0.5, 2502);
            const hdo_m = try alloc.alloc(u16, mbt * mq);
            defer alloc.free(hdo_m);
            fillBf16Normal(hdo_m, 0.5, 2503);
            const st_m = try createFromBf16(ctx, hs_m, &sm_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(st_m);
            const pt_m = try createEmpty(ctx, &sm_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(pt_m);
            const dst_m = try createEmpty(ctx, &sm_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(dst_m);
            try checkTt(tt.osai_tt_metal_causal_scale_softmax(ctx, st_m, pt_m, attn_scale), "sm_multi bfp8");
            try checkTt(tt.osai_tt_metal_softmax_bwd_scale(ctx, pt_m, st_m, dst_m, attn_scale), "ds_multi bfp8");
            const t_qkv = try createFromBf16(ctx, hqkv_m, &qkv_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(t_qkv);
            const t_do = try createFromBf16(ctx, hdo_m, &o_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(t_do);
            const t_q4 = try createEmpty(ctx, &q4_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(t_q4);
            const t_k4 = try createEmpty(ctx, &k4_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(t_k4);
            const t_v4 = try createEmpty(ctx, &k4_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(t_v4);
            const t_o = try createEmpty(ctx, &o_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(t_o);
            const t_p = try createEmpty(ctx, &sm_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(t_p);
            const t_dqkv = try createEmpty(ctx, &qkv_shp, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(t_dqkv);
            try checkTt(tt.osai_tt_gqa_qkv_rope_causal_fwd_train_batched_ex(ctx, t_qkv, t_q4, t_k4, t_v4, t_o, t_p, @intCast(mb), @intCast(mt), @intCast(mh), @intCast(mhkv), @intCast(dh), 0, 1e-6, 10000.0, attn_scale, @intFromEnum(tt.DType.bfp8_b), @intFromEnum(tt.MathFidelity.hifi2)), "qkv_multi_fwd");
            try checkTt(tt.osai_tt_gqa_qkv_rope_causal_bwd_batched_ex(ctx, t_q4, t_k4, t_v4, null, null, t_p, t_do, t_dqkv, @intCast(mb), @intCast(mt), @intCast(mh), @intCast(mhkv), @intCast(dh), 0, 1e-6, 10000.0, attn_scale, @intFromEnum(tt.DType.bfp8_b), @intFromEnum(tt.MathFidelity.hifi2)), "qkv_multi_bwd");
            try checkTt(tt.osai_tt_sync(ctx), "sync attn_multi");
            const checkFinite = struct {
                fn run(c: *tt.OsaiTtCtx, a: std.mem.Allocator, ten: *const tt.OsaiTtTensor, len: usize, label: []const u8, fails: *usize) !void {
                    const buf = try a.alloc(u16, len);
                    defer a.free(buf);
                    try checkTt(tt.osai_tt_tensor_download_bf16(c, ten, buf.ptr, len), label);
                    var bad: usize = 0;
                    for (buf) |u| {
                        const fv = bf16ToF32(u);
                        if (!std.math.isFinite(fv)) bad += 1;
                    }
                    if (bad == 0) {
                        std.debug.print("  [PASS] {s:<44} bad=0/{d}\n", .{ label, len });
                    } else {
                        std.debug.print("  [FAIL] {s:<44} bad={d}/{d}\n", .{ label, bad, len });
                        fails.* += 1;
                    }
                }
            }.run;
            try checkFinite(ctx, alloc, pt_m, mb * mh * mt * mt, "multi_row causal_softmax (4x8x512 bfp8)", &failures);
            try checkFinite(ctx, alloc, dst_m, mb * mh * mt * mt, "multi_row softmax_bwd_scale (4x8x512 bfp8)", &failures);
            try checkFinite(ctx, alloc, t_q4, mb * mh * mt * dh, "multi_row qkv_pack_rope_fwd q4 (4x8x512)", &failures);
            try checkFinite(ctx, alloc, t_dqkv, mbt * mqkv, "multi_row qkv_pack_rope_bwd dqkv (4x8x512)", &failures);
        }
    }

    // 16. v4 Fused W_qkv + W_gu + bare-metal attention End-to-End Parity (Dh=64)
    try runEndToEndParityCase(alloc, ctx, "fused(2x64,Dh=64) bf16 HiFi4", 2, 64, check_passes, .bf16, .{}, .{ .fuse_proj = true, .math_fidelity = .hifi4, .attn_dtype = .bf16, .d_model = 128, .d_ff = 256, .n_heads = 2, .n_kv_heads = 1, .head_dim = 64 }, 0.999, &failures);
    try runEndToEndParityCase(alloc, ctx, "fused(2x64,Dh=64) bfp8 HiFi2", 2, 64, check_passes, .bfp8, .{}, .{ .fuse_proj = true, .math_fidelity = .hifi2, .attn_dtype = .bfp8, .d_model = 128, .d_ff = 256, .n_heads = 2, .n_kv_heads = 1, .head_dim = 64 }, 0.95, &failures);
    try runEndToEndParityCase(alloc, ctx, "fused(2x64,Dh=64) bfp8 LoFi", 2, 64, check_passes, .bfp8, .{}, .{ .fuse_proj = true, .math_fidelity = .lofi, .attn_dtype = .bfp8, .d_model = 128, .d_ff = 256, .n_heads = 2, .n_kv_heads = 1, .head_dim = 64 }, 0.90, &failures);

    // 17. v4 Metal Trace (--trace 1) vs Eager (--trace 0) exact parity across 2 replays with different token batches
    {
        const b: usize = 2;
        const seq: usize = 64;
        const bt: usize = b * seq;
        const p_args = TrainArgs{
            .layers = 4, .loop_passes = check_passes, .d_model = 128, .d_ff = 256,
            .n_heads = 2, .n_kv_heads = 1, .head_dim = 64, .batch = b, .seq = seq, .vocab = 64,
            .dtype = .bf16, .math_fidelity = .hifi4, .attn_dtype = .bf16, .fuse_proj = true,
            .softcap = 30.0, .use_soft_swiglu = true, .rms_eps = 1e-6, .seed = 909,
        };
        const ex = ExtraOpts{};
        const mcfg = try p_args.resolveModelConfig();
        const fc = buildFuseCfg(p_args, mcfg, ex);
        const exec_sched = try buildExecSchedule(alloc, mcfg);
        defer alloc.free(exec_sched);
        const exec_len = exec_sched.len;
        const d: u32 = @intCast(mcfg.d_model);
        const ff: u32 = @intCast(mcfg.d_ff);
        const v: u32 = @intCast(mcfg.vocab_size);
        const h: u32 = @intCast(mcfg.n_heads);
        const hkv: u32 = @intCast(mcfg.n_kv_heads);
        const dh: u32 = @intCast(mcfg.head_dim);
        const q_dim: u32 = @intCast(mcfg.qDim());
        const kv_dim: u32 = @intCast(mcfg.kvDim());
        const qkv_dim: u32 = q_dim + 2 * kv_dim;
        const s_vd = [_]u32{ v, d };
        const s_dv = [_]u32{ d, v };
        const s_d = [_]u32{d};
        const s_dqkv = [_]u32{ d, qkv_dim };
        const s_qd = [_]u32{ q_dim, d };
        const s_d2ff = [_]u32{ d, 2 * ff };
        const s_ffd = [_]u32{ ff, d };
        const w_std: f32 = 0.05;
        const res_std: f32 = w_std / @sqrt(@as(f32, @floatFromInt(2 * exec_len)));
        const init_bf16 = try alloc.alloc(u16, @as(usize, d) * 2 * ff);
        defer alloc.free(init_bf16);
        const ones_d = try alloc.alloc(u16, d);
        defer alloc.free(ones_d);
        for (ones_d) |*o| o.* = f32ToBf16Rn(1.0);

        fillBf16Normal(init_bf16[0 .. @as(usize, v) * d], w_std, 9001);
        var tok_emb = try Param.init(alloc, ctx, "emb", &s_vd, init_bf16[0 .. @as(usize, v) * d], .bf16, false);
        defer tok_emb.deinit(alloc);
        const layers = try alloc.alloc(LayerParams, mcfg.n_layers);
        var l_inited: usize = 0;
        defer {
            for (layers[0..l_inited]) |*lp| lp.deinit(alloc);
            alloc.free(layers);
        }
        for (0..mcfg.n_layers) |l| {
            const bs: u64 = 9100 + l * 20;
            var lp: LayerParams = .{
                .attn_norm = try Param.init(alloc, ctx, "an", &s_d, ones_d, .bf16, false),
                .sc_attn_w = null, .w_qkv = null, .wq = null, .wk = null, .wv = null,
                .w_stage = null, .w_kb = null, .w_ks = null, .w_vb = null, .w_vs = null,
                .wo = undefined, .mlp_norm = undefined, .sc_mlp_w = null,
                .w_gu = null, .w_gate = null, .w_up = null, .w_down = undefined,
            };
            fillBf16Normal(init_bf16[0 .. @as(usize, d) * qkv_dim], w_std, bs + 1);
            lp.w_qkv = try Param.init(alloc, ctx, "wqkv", &s_dqkv, init_bf16[0 .. @as(usize, d) * qkv_dim], .bf16, false);
            fillBf16Normal(init_bf16[0 .. @as(usize, q_dim) * d], res_std, bs + 2);
            lp.wo = try Param.init(alloc, ctx, "wo", &s_qd, init_bf16[0 .. @as(usize, q_dim) * d], .bf16, false);
            lp.mlp_norm = try Param.init(alloc, ctx, "mn", &s_d, ones_d, .bf16, false);
            fillBf16Normal(init_bf16[0 .. @as(usize, d) * 2 * ff], w_std, bs + 3);
            lp.w_gu = try Param.init(alloc, ctx, "wgu", &s_d2ff, init_bf16[0 .. @as(usize, d) * 2 * ff], .bf16, false);
            fillBf16Normal(init_bf16[0 .. @as(usize, ff) * d], res_std, bs + 4);
            lp.w_down = try Param.init(alloc, ctx, "wd", &s_ffd, init_bf16[0 .. @as(usize, ff) * d], .bf16, false);
            layers[l] = lp;
            l_inited += 1;
        }
        var final_norm = try Param.init(alloc, ctx, "fn", &s_d, ones_d, .bf16, false);
        defer final_norm.deinit(alloc);
        fillBf16Normal(init_bf16[0 .. @as(usize, d) * v], w_std, 9999);
        var lm_head = try Param.init(alloc, ctx, "lm", &s_dv, init_bf16[0 .. @as(usize, d) * v], .bf16, false);
        defer lm_head.deinit(alloc);
        const acts = try alloc.alloc(LayerActs, exec_len);
        var a_inited: usize = 0;
        defer {
            for (acts[0..a_inited]) |*la| la.deinit();
            alloc.free(acts);
        }
        for (0..exec_len) |s| {
            acts[s] = try LayerActs.init(ctx, @intCast(b), @intCast(seq), d, q_dim, kv_dim, ff, h, hkv, dh, ex, s, 0, true, fc);
            a_inited += 1;
        }
        var sc_tr = try TrainScratch.init(ctx, mcfg, b, seq, .bf16, ex, exec_len > mcfg.n_layers, false, fc);
        defer sc_tr.deinit();
        const gw = try alloc.alloc(bool, mcfg.n_layers);
        defer alloc.free(gw);
        const empty_bar = [_]Param{};
        const empty_f32 = [_]f32{};

        const s_i2 = [_]u32{ 1, @intCast(bt) };
        const s_i4 = [_]u32{ 1, 1, 1, @intCast(bt) };
        const s_tg = [_]u32{ @intCast((bt + 31) / 32), 32 };
        const s_ls = [_]u32{ 1, 1 };
        const inp_2d = tt.osai_tt_tensor_create_u32_rm(ctx, &s_i2, 2) orelse return error.TtOutOfMemory;
        defer tt.osai_tt_tensor_destroy(inp_2d);
        const inp_4d = tt.osai_tt_tensor_create_u32_rm(ctx, &s_i4, 4) orelse return error.TtOutOfMemory;
        defer tt.osai_tt_tensor_destroy(inp_4d);
        const tgt_d = tt.osai_tt_tensor_create_u32_rm(ctx, &s_tg, 2) orelse return error.TtOutOfMemory;
        defer tt.osai_tt_tensor_destroy(tgt_d);
        const loss_d = tt.osai_tt_tensor_create_f32_rm(ctx, &s_ls, 2) orelse return error.TtOutOfMemory;
        defer tt.osai_tt_tensor_destroy(loss_d);

        const inp1 = try alloc.alloc(u32, bt);
        defer alloc.free(inp1);
        const tgt1 = try alloc.alloc(u32, bt);
        defer alloc.free(tgt1);
        const inp2 = try alloc.alloc(u32, bt);
        defer alloc.free(inp2);
        const tgt2 = try alloc.alloc(u32, bt);
        defer alloc.free(tgt2);
        buildSyntheticBatched(inp1, tgt1, b, seq, 64, 3001);
        buildSyntheticBatched(inp2, tgt2, b, seq, 64, 3002);

        // Eager reference on batch1 and batch2
        @memset(gw, false);
        const loss_e1 = try runTrainMicrobatchFwdBwd(ctx, mcfg, exec_sched, &tok_emb, null, @constCast(&empty_bar), layers, &final_norm, &lm_head, &empty_f32, @constCast(&empty_f32), &empty_f32, @constCast(&empty_f32), acts, &sc_tr, gw, inp1, tgt1, null, null, null, null, b, seq, 64, fc, ex, 1.0, false, null);
        @memset(gw, false);
        const loss_e2 = try runTrainMicrobatchFwdBwd(ctx, mcfg, exec_sched, &tok_emb, null, @constCast(&empty_bar), layers, &final_norm, &lm_head, &empty_f32, @constCast(&empty_f32), &empty_f32, @constCast(&empty_f32), acts, &sc_tr, gw, inp2, tgt2, null, null, null, null, b, seq, 64, fc, ex, 1.0, false, null);
        try checkTt(tt.osai_tt_sync(ctx), "sync eager ref");
        const eg_qkv = try alloc.alloc(u16, @as(usize, d) * qkv_dim);
        defer alloc.free(eg_qkv);
        const eg_gu = try alloc.alloc(u16, @as(usize, d) * 2 * ff);
        defer alloc.free(eg_gu);
        const eg_emb = try alloc.alloc(u16, @as(usize, v) * d);
        defer alloc.free(eg_emb);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, layers[0].w_qkv.?.grad, eg_qkv.ptr, eg_qkv.len), "dl eager qkv");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, layers[1].w_gu.?.grad, eg_gu.ptr, eg_gu.len), "dl eager gu");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, tok_emb.grad, eg_emb.ptr, eg_emb.len), "dl eager emb");

        // Warmup dev path on batch1
        try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, inp_2d, inp1.ptr, bt), "up inp2d w");
        try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, inp_4d, inp1.ptr, bt), "up inp4d w");
        try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, tgt_d, tgt1.ptr, bt), "up tgt w");
        @memset(gw, false);
        _ = try runTrainMicrobatchFwdBwd(ctx, mcfg, exec_sched, &tok_emb, null, @constCast(&empty_bar), layers, &final_norm, &lm_head, &empty_f32, @constCast(&empty_f32), &empty_f32, @constCast(&empty_f32), acts, &sc_tr, gw, inp1, tgt1, inp_2d, inp_4d, tgt_d, loss_d, b, seq, 64, fc, ex, 1.0, false, null);
        try checkTt(tt.osai_tt_sync(ctx), "sync trace warmup");

        // Capture trace
        var tid: u32 = 0;
        try checkTt(tt.osai_tt_trace_begin(ctx, &tid), "trace_begin");
        @memset(gw, false);
        _ = try runTrainMicrobatchFwdBwd(ctx, mcfg, exec_sched, &tok_emb, null, @constCast(&empty_bar), layers, &final_norm, &lm_head, &empty_f32, @constCast(&empty_f32), &empty_f32, @constCast(&empty_f32), acts, &sc_tr, gw, inp1, tgt1, inp_2d, inp_4d, tgt_d, loss_d, b, seq, 64, fc, ex, 1.0, false, null);
        try checkTt(tt.osai_tt_trace_end(ctx, tid), "trace_end");
        defer _ = tt.osai_tt_trace_release(ctx, tid);

        // Replay 1 (batch1)
        try checkTt(tt.osai_tt_trace_replay(ctx, tid, 0), "trace_replay 1");
        var loss_t1_buf = [_]f32{0.0};
        try checkTt(tt.osai_tt_tensor_download_f32(ctx, loss_d, &loss_t1_buf, 1), "dl loss t1");
        const loss_t1 = loss_t1_buf[0];

        // Replay 2 (batch2 — DIFFERENT tokens!)
        try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, inp_2d, inp2.ptr, bt), "up inp2d 2");
        try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, inp_4d, inp2.ptr, bt), "up inp4d 2");
        try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, tgt_d, tgt2.ptr, bt), "up tgt 2");
        try checkTt(tt.osai_tt_trace_replay(ctx, tid, 0), "trace_replay 2");
        var loss_t2_buf = [_]f32{0.0};
        try checkTt(tt.osai_tt_tensor_download_f32(ctx, loss_d, &loss_t2_buf, 1), "dl loss t2");
        const loss_t2 = loss_t2_buf[0];

        const tg_qkv = try alloc.alloc(u16, eg_qkv.len);
        defer alloc.free(tg_qkv);
        const tg_gu = try alloc.alloc(u16, eg_gu.len);
        defer alloc.free(tg_gu);
        const tg_emb = try alloc.alloc(u16, eg_emb.len);
        defer alloc.free(tg_emb);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, layers[0].w_qkv.?.grad, tg_qkv.ptr, tg_qkv.len), "dl trace qkv");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, layers[1].w_gu.?.grad, tg_gu.ptr, tg_gu.len), "dl trace gu");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, tok_emb.grad, tg_emb.ptr, tg_emb.len), "dl trace emb");

        const l_ok = isLossDiffBelow(loss_e1, loss_t1, 1e-4) and isLossDiffBelow(loss_e2, loss_t2, 1e-4);
        std.debug.print("  [{s}] {s:<44} e1={d:.6}/t1={d:.6} e2={d:.6}/t2={d:.6}\n", .{
            if (l_ok) "PASS" else "FAIL", "metal_trace vs eager loss (2 batches)", loss_e1, loss_t1, loss_e2, loss_t2,
        });
        if (!l_ok) failures += 1;

        const eqf = try bf16SliceToF32(alloc, eg_qkv); defer alloc.free(eqf);
        const tqf = try bf16SliceToF32(alloc, tg_qkv); defer alloc.free(tqf);
        const egf = try bf16SliceToF32(alloc, eg_gu); defer alloc.free(egf);
        const tgf = try bf16SliceToF32(alloc, tg_gu); defer alloc.free(tgf);
        const eef = try bf16SliceToF32(alloc, eg_emb); defer alloc.free(eef);
        const tef = try bf16SliceToF32(alloc, tg_emb); defer alloc.free(tef);
        reportParity("metal_trace vs eager w_qkv.grad (b2)", computeMetrics(eqf, tqf), 0.9999, &failures);
        reportParity("metal_trace vs eager w_gu.grad (b2)", computeMetrics(egf, tgf), 0.9999, &failures);
        reportParity("metal_trace vs eager tok_emb.grad (b2)", computeMetrics(eef, tef), 0.9999, &failures);
    }

    // 18. v4 Bare-metal L1-resident BFP8_B Fused LM-Head + Softcap + CE (V=32000, vt=1000!)
    {
        const bt: usize = 64;
        const d: usize = 128;
        const vocab: usize = 32000;
        const s_xd = [_]u32{ @intCast(bt), @intCast(d) };
        const s_dv = [_]u32{ @intCast(d), @intCast(vocab) };
        const s_tg = [_]u32{ @intCast((bt + 31) / 32), 32 };
        const s_ls = [_]u32{ 1, 1 };

        const hx = try alloc.alloc(u16, bt * d);
        defer alloc.free(hx);
        const hw = try alloc.alloc(u16, d * vocab);
        defer alloc.free(hw);
        fillBf16Normal(hx, 0.35, 3101);
        fillBf16Normal(hw, 0.15, 3102);

        const tgts = try alloc.alloc(u32, bt);
        defer alloc.free(tgts);
        var rng_t: u64 = 3103;
        for (tgts, 0..) |*t, i| {
            // Include duplicate targets within same row-tile & edge tiles (0, 31999)
            t.* = switch (i) {
                0 => 0,
                1 => 0,
                2 => 31999,
                3 => 31999,
                else => @intCast(splitmix64(&rng_t) % vocab),
            };
        }

        const xf = try bf16SliceToF32(alloc, hx);
        defer alloc.free(xf);
        const wf = try bf16SliceToF32(alloc, hw);
        defer alloc.free(wf);
        const zf = try alloc.alloc(f32, bt * vocab);
        defer alloc.free(zf);
        const dzf = try alloc.alloc(f32, bt * vocab);
        defer alloc.free(dzf);
        const dx_ref = try alloc.alloc(f32, bt * d);
        defer alloc.free(dx_ref);
        const dw_ref = try alloc.alloc(f32, d * vocab);
        defer alloc.free(dw_ref);
        cpuMatmul(xf, wf, zf, bt, d, vocab, false, false, false);

        inline for ([_]f32{ 0.0, 30.0 }) |sc_val| {
            const loss_ref = try cpuCeFwdBwd(alloc, zf, tgts, bt, vocab, sc_val, dzf);
            cpuMatmul(dzf, wf, dx_ref, bt, vocab, d, false, true, false);
            cpuMatmul(xf, dzf, dw_ref, d, bt, vocab, true, false, false);

            const xt = try createFromBf16(ctx, hx, &s_xd, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(xt);
            const wt = try createFromBf16(ctx, hw, &s_dv, .bfp8_b);
            defer tt.osai_tt_tensor_destroy(wt);
            const dxt = try createEmpty(ctx, &s_xd, .bf16);
            defer tt.osai_tt_tensor_destroy(dxt);
            const dwt = try createEmpty(ctx, &s_dv, .bf16);
            defer tt.osai_tt_tensor_destroy(dwt);
            const tgt_d = tt.osai_tt_tensor_create_u32_rm(ctx, &s_tg, 2) orelse return error.TtOutOfMemory;
            defer tt.osai_tt_tensor_destroy(tgt_d);
            try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, tgt_d, tgts.ptr, bt), "up tgt lm_ce");
            const loss_d = tt.osai_tt_tensor_create_f32_rm(ctx, &s_ls, 2) orelse return error.TtOutOfMemory;
            defer tt.osai_tt_tensor_destroy(loss_d);

            try checkTt(tt.osai_tt_lm_head_ce_chunked_fwd_bwd_dev(
                ctx, xt, wt, tgt_d, @intCast(bt), @intCast(d), @intCast(vocab), @intCast(bt), sc_val, @intFromEnum(tt.MathFidelity.hifi2),
                dxt, dwt, loss_d,
            ), "metal lm_ce_fused bfp8");
            try checkTt(tt.osai_tt_sync(ctx), "sync metal lm_ce_fused");

            var loss_buf = [_]f32{0.0};
            try checkTt(tt.osai_tt_tensor_download_f32(ctx, loss_d, &loss_buf, 1), "dl loss lm_ce_fused");
            const hdx = try alloc.alloc(u16, bt * d);
            defer alloc.free(hdx);
            const hdw = try alloc.alloc(u16, d * vocab);
            defer alloc.free(hdw);
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dxt, hdx.ptr, hdx.len), "dl dx lm_ce_fused");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dwt, hdw.ptr, hdw.len), "dl dw lm_ce_fused");
            const dxg = try bf16SliceToF32(alloc, hdx);
            defer alloc.free(dxg);
            const dwg = try bf16SliceToF32(alloc, hdw);
            defer alloc.free(dwg);

            const l_diff = @abs(loss_ref - loss_buf[0]);
            const l_ok = std.math.isFinite(loss_buf[0]) and l_diff < 0.05;
            const ctag = if (sc_val > 0.0) "sc=30" else "sc=0";
            std.debug.print("  [{s}] {s:<44} ref={d:.6} got={d:.6} diff={d:.6}\n", .{
                if (l_ok) "PASS" else "FAIL", "metal_lm_ce_fused bfp8 loss (" ++ ctag ++ ")", loss_ref, loss_buf[0], l_diff,
            });
            if (!l_ok) failures += 1;
            reportParity("metal_lm_ce_fused bfp8 dX (" ++ ctag ++ ")", computeMetrics(dx_ref, dxg), 0.99, &failures);
            reportParity("metal_lm_ce_fused bfp8 dW (" ++ ctag ++ ")", computeMetrics(dw_ref, dwg), 0.99, &failures);
        }
    }

    std.debug.print("--- [Parity] Complete: {d} failures ---\n\n", .{failures});
    return failures == 0;
}

// ============================================================================
// Val BPB Eval & Checkpoint Export & JSONL Logging
// ============================================================================

fn evaluateValidation(
    alloc: std.mem.Allocator,
    ctx: *tt.OsaiTtCtx,
    manifest: *const DatasetManifest,
    mcfg: ModelConfig,
    exec_sched: []const usize,
    tok_emb: *const Param,
    tala_w_base: ?*const Param,
    bar_w_q: []const Param,
    layers: []const LayerParams,
    final_norm: *const Param,
    lm_head: *const Param,
    alpha_x0: []const f32,
    val_lam: []const f32,
    acts: []LayerActs,
    sc: *TrainScratch,
    args: TrainArgs,
    fc: FuseCfg,
    ex: ExtraOpts,
    step_num: usize,
) !struct { mean_bpb: f64, mean_nll: f64, domain_json: []u8 } {
    const bt: usize = args.batch * args.seq;
    const inp = try alloc.alloc(u32, bt);
    defer alloc.free(inp);
    const tgt = try alloc.alloc(u32, bt);
    defer alloc.free(tgt);
    const lm_fid: tt.MathFidelity = fc.lm_fid;

    var dom_json = std.ArrayList(u8).init(alloc);
    errdefer dom_json.deinit();
    try dom_json.append('{');

    var bpb_sum: f64 = 0.0;
    var nll_sum: f64 = 0.0;
    var dom_count: usize = 0;

    std.debug.print("[EVAL step={d}]", .{step_num});
    for (manifest.val_domains, 0..) |vd, di| {
        var stream = ShardStream.init(alloc, vd.path, args.seq) catch |err| {
            std.debug.print(" | {s}=ERR({})", .{ vd.name, err });
            continue;
        };
        defer stream.deinit(alloc);
        const max_batches: usize = if (args.eval_batches == 0)
            @max(@as(usize, 1), (stream.n_tokens - 1) / bt)
        else
            args.eval_batches;

        var loss_acc: f64 = 0.0;
        var b_done: usize = 0;
        while (b_done < max_batches) : (b_done += 1) {
            try stream.nextBatched(inp, tgt, args.batch, args.seq, args.vocab);
            try runForwardOnly(ctx, mcfg, exec_sched, tok_emb, tala_w_base, bar_w_q, layers, final_norm, alpha_x0, val_lam, acts, sc, inp, null, args.batch, args.seq, fc, ex, null);
            var loss: f32 = 0.0;
            try checkTt(
                tt.osai_tt_lm_head_ce_chunked_fwd_bwd(
                    ctx, sc.x_final, lm_head.exec, tgt.ptr,
                    @intCast(bt), @intCast(mcfg.d_model), @intCast(mcfg.vocab_size),
                    @intCast(args.ce_chunk), mcfg.logit_softcap, @intFromEnum(lm_fid),
                    null, null, &loss,
                ),
                "eval lm_head_ce_chunked",
            );
            loss_acc += @as(f64, loss);
        }
        const dom_nll = loss_acc / @as(f64, @floatFromInt(b_done));
        const dom_bpb = dom_nll / (std.math.ln2 * vd.bytes_per_token);
        bpb_sum += dom_bpb;
        nll_sum += dom_nll;
        dom_count += 1;
        if (di > 0) try dom_json.append(',');
        try dom_json.writer().print("\"{s}\":{d:.6}", .{ vd.name, dom_bpb });
    }
    try dom_json.append('}');

    const mean_bpb: f64 = if (dom_count > 0) bpb_sum / @as(f64, @floatFromInt(dom_count)) else 0.0;
    const mean_nll: f64 = if (dom_count > 0) nll_sum / @as(f64, @floatFromInt(dom_count)) else 0.0;
    const ppl = @exp(@min(mean_nll, 50.0));
    std.debug.print(" mean_bpb={d:.5} (PPL {d:.2}) | domains={s}\n", .{ mean_bpb, ppl, dom_json.items });
    return .{ .mean_bpb = mean_bpb, .mean_nll = mean_nll, .domain_json = try dom_json.toOwnedSlice() };
}

fn splitColsBf16(alloc: std.mem.Allocator, src: []const u16, rows: usize, src_cols: usize, col_start: usize, col_len: usize) ![]u16 {
    const out = try alloc.alloc(u16, rows * col_len);
    for (0..rows) |r| {
        @memcpy(out[r * col_len .. (r + 1) * col_len], src[r * src_cols + col_start .. r * src_cols + col_start + col_len]);
    }
    return out;
}

fn saveCheckpoint(
    alloc: std.mem.Allocator,
    ctx: *tt.OsaiTtCtx,
    ckpt_path: []const u8,
    all_params: []const *Param,
    alpha_x0: []const f32,
    val_lam: []const f32,
    mcfg: ModelConfig,
    args: TrainArgs,
    loss_start: f32,
    loss_end: f32,
) !void {
    const q_dim = mcfg.qDim();
    const kv_dim = mcfg.kvDim();
    const ff = mcfg.d_ff;
    const qkv_suffix = ".self_attn.qkv_proj.weight";
    const gu_suffix = ".mlp.gu_proj.weight";

    var specs_list = std.ArrayList(stw.TensorSpec).init(alloc);
    defer specs_list.deinit();
    var owned_bufs = std.ArrayList([]u16).init(alloc);
    defer {
        for (owned_bufs.items) |b| alloc.free(b);
        owned_bufs.deinit();
    }
    var owned_names = std.ArrayList([]u8).init(alloc);
    defer {
        for (owned_names.items) |nm| alloc.free(nm);
        owned_names.deinit();
    }
    var shapes_list = std.ArrayList([2]usize).init(alloc);
    defer shapes_list.deinit();
    // Reserve upper bound so shapes_list.items pointers remain stable across appends
    var extra_slots: usize = alpha_x0.len + val_lam.len;
    for (all_params) |p| {
        if (std.mem.endsWith(u8, p.name, qkv_suffix)) {
            extra_slots += 3;
        } else if (std.mem.endsWith(u8, p.name, gu_suffix)) {
            extra_slots += 2;
        } else {
            extra_slots += 1;
        }
    }
    try shapes_list.ensureTotalCapacity(extra_slots);
    try specs_list.ensureTotalCapacity(extra_slots);

    for (all_params) |p| {
        const buf = try alloc.alloc(u16, p.elems);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, p.master, buf.ptr, p.elems), "dl ckpt param");
        try owned_bufs.append(buf);

        if (std.mem.endsWith(u8, p.name, qkv_suffix) and p.rank == 2 and p.shape[1] == q_dim + 2 * kv_dim) {
            const prefix = p.name[0 .. p.name.len - "qkv_proj.weight".len];
            const rows = p.shape[0];
            const cols = p.shape[1];
            const splits = [_]struct { suf: []const u8, off: usize, len: usize }{
                .{ .suf = "q_proj.weight", .off = 0, .len = q_dim },
                .{ .suf = "k_proj.weight", .off = q_dim, .len = kv_dim },
                .{ .suf = "v_proj.weight", .off = q_dim + kv_dim, .len = kv_dim },
            };
            for (splits) |sp| {
                const sub = try splitColsBf16(alloc, buf, rows, cols, sp.off, sp.len);
                try owned_bufs.append(sub);
                const nm = try std.fmt.allocPrint(alloc, "{s}{s}", .{ prefix, sp.suf });
                try owned_names.append(nm);
                shapes_list.appendAssumeCapacity(.{ rows, sp.len });
                const shp_ptr = &shapes_list.items[shapes_list.items.len - 1];
                specs_list.appendAssumeCapacity(.{ .name = nm, .dtype = .BF16, .shape = shp_ptr[0..2], .bytes = std.mem.sliceAsBytes(sub) });
            }
        } else if (std.mem.endsWith(u8, p.name, gu_suffix) and p.rank == 2 and p.shape[1] == 2 * ff) {
            const prefix = p.name[0 .. p.name.len - "gu_proj.weight".len];
            const rows = p.shape[0];
            const cols = p.shape[1];
            const splits = [_]struct { suf: []const u8, off: usize, len: usize }{
                .{ .suf = "gate_proj.weight", .off = 0, .len = ff },
                .{ .suf = "up_proj.weight", .off = ff, .len = ff },
            };
            for (splits) |sp| {
                const sub = try splitColsBf16(alloc, buf, rows, cols, sp.off, sp.len);
                try owned_bufs.append(sub);
                const nm = try std.fmt.allocPrint(alloc, "{s}{s}", .{ prefix, sp.suf });
                try owned_names.append(nm);
                shapes_list.appendAssumeCapacity(.{ rows, sp.len });
                const shp_ptr = &shapes_list.items[shapes_list.items.len - 1];
                specs_list.appendAssumeCapacity(.{ .name = nm, .dtype = .BF16, .shape = shp_ptr[0..2], .bytes = std.mem.sliceAsBytes(sub) });
            }
        } else {
            shapes_list.appendAssumeCapacity(p.shape);
            const shp_ptr = &shapes_list.items[shapes_list.items.len - 1];
            specs_list.appendAssumeCapacity(.{ .name = p.name, .dtype = .BF16, .shape = shp_ptr[0..p.rank], .bytes = std.mem.sliceAsBytes(buf) });
        }
    }

    const n_extra = alpha_x0.len + val_lam.len;
    const scalar_bf16 = try alloc.alloc(u16, n_extra);
    defer alloc.free(scalar_bf16);
    var si: usize = 0;
    for (alpha_x0, 0..) |av, s| {
        const nm = try std.fmt.allocPrint(alloc, "x0_anchor.{d}", .{s});
        try owned_names.append(nm);
        scalar_bf16[si] = f32ToBf16Rn(av);
        shapes_list.appendAssumeCapacity(.{ 1, 1 });
        const shp_ptr = &shapes_list.items[shapes_list.items.len - 1];
        specs_list.appendAssumeCapacity(.{ .name = nm, .dtype = .BF16, .shape = shp_ptr[0..1], .bytes = std.mem.sliceAsBytes(scalar_bf16[si .. si + 1]) });
        si += 1;
    }
    for (val_lam, 0..) |lv, s| {
        const nm = try std.fmt.allocPrint(alloc, "value_res.{d}", .{s});
        try owned_names.append(nm);
        scalar_bf16[si] = f32ToBf16Rn(lv);
        shapes_list.appendAssumeCapacity(.{ 1, 1 });
        const shp_ptr = &shapes_list.items[shapes_list.items.len - 1];
        specs_list.appendAssumeCapacity(.{ .name = nm, .dtype = .BF16, .shape = shp_ptr[0..1], .bytes = std.mem.sliceAsBytes(scalar_bf16[si .. si + 1]) });
        si += 1;
    }
    const specs = specs_list.items;

    const s_layers = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.n_layers});
    defer alloc.free(s_layers);
    const s_passes = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.n_passes});
    defer alloc.free(s_passes);
    const s_leff = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.effectiveLayers()});
    defer alloc.free(s_leff);
    const s_dmodel = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.d_model});
    defer alloc.free(s_dmodel);
    const s_dff = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.d_ff});
    defer alloc.free(s_dff);
    const s_vocab = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.vocab_size});
    defer alloc.free(s_vocab);
    const s_lstart = try std.fmt.allocPrint(alloc, "{d:.6}", .{loss_start});
    defer alloc.free(s_lstart);
    const s_lend = try std.fmt.allocPrint(alloc, "{d:.6}", .{loss_end});
    defer alloc.free(s_lend);

    const meta = [_]stw.MetaEntry{
        .{ .key = "format", .value = "pt" },
        .{ .key = "engine", .value = "zeller-tt" },
        .{ .key = "dtype", .value = args.dtype.asStr() },
        .{ .key = "optimizer", .value = args.optimizer.asStr() },
        .{ .key = "layers", .value = s_layers },
        .{ .key = "loop_passes", .value = s_passes },
        .{ .key = "effective_layers", .value = s_leff },
        .{ .key = "d_model", .value = s_dmodel },
        .{ .key = "d_ff", .value = s_dff },
        .{ .key = "vocab_size", .value = s_vocab },
        .{ .key = "tala", .value = if (args.tala) "1" else "0" },
        .{ .key = "tala_res", .value = if (args.tala_res) "1" else "0" },
        .{ .key = "muon_polarexpress", .value = if (args.muon_polarexpress) "1" else "0" },
        .{ .key = "shortconv", .value = if (args.shortconv) "1" else "0" },
        .{ .key = "block_attn_res", .value = if (args.block_attn_res) "1" else "0" },
        .{ .key = "qk_norm", .value = if (args.qk_norm) "1" else "0" },
        .{ .key = "x0_anchor", .value = if (args.x0_anchor) "1" else "0" },
        .{ .key = "value_res", .value = if (args.value_res) "1" else "0" },
        .{ .key = "loss_start", .value = s_lstart },
        .{ .key = "loss_end", .value = s_lend },
    };
    try stw.writeSafetensorsFile(alloc, ckpt_path, specs, &meta);
}

fn appendJsonl(path: []const u8, line: []const u8) !void {
    const file = std.fs.cwd().createFile(path, .{ .truncate = false, .read = false }) catch return error.LogWriteFailed;
    defer file.close();
    try file.seekFromEnd(0);
    try file.writeAll(line);
}

// ============================================================================
// Main Entrypoint
// ============================================================================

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
                "Usage: zeller_tt_train [--layers 4] [--loop-passes 1|2|3] [--d-model 512] [--d-ff 1024] " ++
                    "[--batch 1] [--seq 256] [--grad-accum 1] [--ce-chunk 512] [--vocab 1024] [--steps 30] " ++
                    "[--dtype bf16|bfp8|bfp4] [--math-fidelity auto|lofi|hifi2|hifi4] [--attn-dtype auto|bf16|bfp8] " ++
                    "[--fuse-proj 0|1] [--trace 0|1] [--profile-step 0|1] [--grad-clip F] " ++
                    "[--optimizer adamw|normuon] [--muon-lr 0.02] [--muon-polarexpress 0|1] [--cautious-wd 0|1] " ++
                    "[--tala 0|1] [--tala-res 0|1] [--tala-base-dim 256] [--tala-base-adamw 0|1] " ++
                    "[--shortconv 0|1] [--block-attn-res 0|1] [--qk-norm 0|1] [--x0-anchor 0|1] [--value-res 0|1] " ++
                    "[--schedule cosine|wsd] [--data-dir dir] [--eval-every N] [--log-jsonl path] " ++
                    "[--save-ckpt path] [--save-every N] [--parity-check] [--log-steps]\n",
                .{},
            );
            return;
        }
        return err;
    };

    const mcfg = try args.resolveModelConfig();
    const exec_sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(exec_sched);
    const exec_len = exec_sched.len;

    const ex = ExtraOpts{
        .tala = args.tala,
        .tala_res = args.tala_res,
        .tala_base_adamw = args.tala_base_adamw,
        .tala_base_dim = args.tala_base_dim,
        .tala_stage_dim = args.tala_stage_dim,
        .shortconv = args.shortconv,
        .block_attn_res = args.block_attn_res,
        .qk_norm = args.qk_norm,
        .x0_anchor = args.x0_anchor,
        .value_res = args.value_res,
    };

    const d: u32 = @intCast(mcfg.d_model);
    const ff: u32 = @intCast(mcfg.d_ff);
    const v: u32 = @intCast(mcfg.vocab_size);
    const h: u32 = @intCast(mcfg.n_heads);
    const hkv: u32 = @intCast(mcfg.n_kv_heads);
    const dh: u32 = @intCast(mcfg.head_dim);
    const q_dim: u32 = @intCast(mcfg.qDim());
    const kv_dim: u32 = @intCast(mcfg.kvDim());
    const qkv_dim: u32 = q_dim + 2 * kv_dim;
    const db: u32 = @intCast(ex.tala_base_dim);
    const ds: u32 = @intCast(ex.tala_stage_dim);
    const exec_dt: tt.DType = args.dtype.ttDType();
    const lm_dt: tt.DType = if (args.dtype == .bfp4) .bf16 else exec_dt;
    const use_muon_2d = (args.optimizer == .normuon);
    const use_fused_gqa_rope = (mcfg.head_dim % 32 == 0);
    const fc = buildFuseCfg(args, mcfg, ex);
    const bt: usize = args.batch * args.seq;
    const use_trace = args.trace and !args.profile_step and !ex.x0_anchor and !ex.value_res and !ex.block_attn_res and
        (bt % 32 == 0) and (mcfg.d_model % 32 == 0) and ((args.ce_chunk == 0) or (args.ce_chunk % 32 == 0));
    const bar_bounds = computeBarBoundaries(mcfg);
    const n_bar: usize = if (ex.block_attn_res) bar_bounds.len else 0;

    const ctx = tt.osai_tt_init(args.device_id, tt.default_l1_small_bytes, tt.default_trace_region_bytes) orelse {
        std.debug.print("[zeller_tt_train] FATAL: osai_tt_init failed: {s}\n", .{tt.osai_tt_last_error()});
        return error.TtDeviceError;
    };
    defer tt.osai_tt_destroy(ctx);

    var name_buf: [128]u8 = undefined;
    @memset(&name_buf, 0);
    var grid_x: c_int = 0;
    var grid_y: c_int = 0;
    var dram_gb: f64 = 0.0;
    var n_dram_ch: c_int = 0;
    var ai_mhz: c_int = 0;
    try checkTt(tt.osai_tt_device_info(ctx, &name_buf, name_buf.len, &grid_x, &grid_y, &dram_gb, &n_dram_ch), "device_info");
    try checkTt(tt.osai_tt_ai_clock_mhz(ctx, &ai_mhz), "ai_clock_mhz");
    const dev_name = std.mem.sliceTo(&name_buf, 0);
    std.debug.print("[zeller_tt_train] Device: {s} | Grid: {d}x{d} ({d} Tensix) | DRAM: {d:.2} GiB ({d} ch) | AI Clock: {d} MHz\n", .{ dev_name, grid_x, grid_y, grid_x * grid_y, dram_gb, n_dram_ch, ai_mhz });

    var parity_ok: ?bool = null;
    if (args.parity_check) {
        const ok = try runLiveParityChecks(alloc, ctx, args.loop_passes, args.dtype);
        parity_ok = ok;
        if (!ok) return error.ParityCheckFailed;
    }

    if (args.steps == 0) {
        const stdout = std.io.getStdOut().writer();
        try stdout.print(
            "{{\"engine\":\"zeller-tt\",\"device\":\"{s}\",\"grid\":\"{d}x{d}\",\"tensix_cores\":{d},\"dram_gb\":{d:.2},\"ai_clock_mhz\":{d},\"dtype\":\"{s}\",\"math_fidelity\":\"{s}\",\"attn_dtype\":\"{s}\",\"fuse_proj\":{d},\"trace\":{d},\"optimizer\":\"{s}\",\"steps\":0,\"parity_ok\":{s},\"parity_status\":\"{s}\"}}\n",
            .{ dev_name, grid_x, grid_y, grid_x * grid_y, dram_gb, ai_mhz, args.dtype.asStr(), MathFidelityArg.asStr(fc.fid), if (fc.attn_dt == .bfp8_b) "bfp8" else "bf16", @intFromBool(fc.fuse_qkv or fc.fuse_gu), @intFromBool(use_trace), args.optimizer.asStr(), parityOkJson(parity_ok), parityStatusStr(parity_ok) },
        );
        return;
    }

    // Parameter init
    const max_init_len = @max(
        @max(@as(usize, v) * d, @as(usize, d) * 2 * ff),
        @max(@as(usize, d) * qkv_dim, @max(@as(usize, d) * db, @max(@as(usize, db) * kv_dim, 4 * @as(usize, d)))),
    );
    const init_buf = try alloc.alloc(u16, max_init_len);
    defer alloc.free(init_buf);
    const ones_d = try alloc.alloc(u16, d);
    defer alloc.free(ones_d);
    for (ones_d) |*o| o.* = f32ToBf16Rn(1.0);
    const zeros_d = try alloc.alloc(u16, d);
    defer alloc.free(zeros_d);
    @memset(zeros_d, 0);
    const zeros_4d = try alloc.alloc(u16, 4 * @as(usize, d));
    defer alloc.free(zeros_4d);
    @memset(zeros_4d, 0);

    const w_std: f32 = 0.02;
    const tala_res_std: f32 = 0.005;
    const res_std: f32 = w_std / @sqrt(@as(f32, @floatFromInt(2 * exec_len)));
    const s_vd = [_]u32{ v, d };
    const s_dv = [_]u32{ d, v };
    const s_d = [_]u32{d};
    const s_4d = [_]u32{ 4, d };
    const s_dq = [_]u32{ d, q_dim };
    const s_dkv = [_]u32{ d, kv_dim };
    const s_dqkv = [_]u32{ d, qkv_dim };
    const s_qd = [_]u32{ q_dim, d };
    const s_dff = [_]u32{ d, ff };
    const s_d2ff = [_]u32{ d, 2 * ff };
    const s_ffd = [_]u32{ ff, d };
    const s_dbase = [_]u32{ d, db };
    const s_dstage = [_]u32{ d, ds };
    const s_bkv = [_]u32{ db, kv_dim };
    const s_skv = [_]u32{ ds, kv_dim };

    fillBf16Normal(init_buf[0 .. @as(usize, v) * d], w_std, args.seed +% 1);
    var tok_emb = try Param.init(alloc, ctx, "embed_tokens.weight", &s_vd, init_buf[0 .. @as(usize, v) * d], .bf16, false);
    defer tok_emb.deinit(alloc);

    var tala_w_base_opt: ?Param = null;
    defer if (tala_w_base_opt) |*p| p.deinit(alloc);
    if (ex.hasTalaBase()) {
        const twb_muon = use_muon_2d and !(ex.tala_res and args.tala_base_adamw);
        fillBf16Normal(init_buf[0 .. @as(usize, d) * db], w_std, args.seed +% 55);
        tala_w_base_opt = try Param.init(alloc, ctx, "tala.w_base.weight", &s_dbase, init_buf[0 .. @as(usize, d) * db], exec_dt, twb_muon);
    }

    const bar_w_q = try alloc.alloc(Param, n_bar);
    var n_bar_inited: usize = 0;
    defer {
        for (bar_w_q[0..n_bar_inited]) |*bp| bp.deinit(alloc);
        alloc.free(bar_w_q);
    }
    for (0..n_bar) |bi| {
        const n_bq = try std.fmt.allocPrint(alloc, "block_attn_res.{d}.query", .{bi});
        defer alloc.free(n_bq);
        bar_w_q[bi] = try Param.init(alloc, ctx, n_bq, &s_d, zeros_d, .bf16, false);
        bar_w_q[bi].no_wd = true;
        n_bar_inited += 1;
    }

    const layers = try alloc.alloc(LayerParams, args.layers);
    var n_layers_inited: usize = 0;
    defer {
        for (layers[0..n_layers_inited]) |*lp| lp.deinit(alloc);
        alloc.free(layers);
    }
    for (0..args.layers) |l| {
        const bs = args.seed +% @as(u64, @intCast((l + 1) * 100));
        var lp: LayerParams = undefined;
        lp.sc_attn_w = null;
        lp.sc_mlp_w = null;
        lp.w_qkv = null;
        lp.wq = null;
        lp.wk = null;
        lp.wv = null;
        lp.w_stage = null;
        lp.w_kb = null;
        lp.w_ks = null;
        lp.w_vb = null;
        lp.w_vs = null;
        lp.w_gu = null;
        lp.w_gate = null;
        lp.w_up = null;

        const n_an = try std.fmt.allocPrint(alloc, "layers.{d}.input_layernorm.weight", .{l});
        defer alloc.free(n_an);
        lp.attn_norm = try Param.init(alloc, ctx, n_an, &s_d, ones_d, .bf16, false);

        if (ex.shortconv) {
            const n_sc1 = try std.fmt.allocPrint(alloc, "layers.{d}.shortconv_attn.weight", .{l});
            defer alloc.free(n_sc1);
            lp.sc_attn_w = try Param.init(alloc, ctx, n_sc1, &s_4d, zeros_4d, .bf16, false);
            lp.sc_attn_w.?.no_wd = true;
        }

        if (fc.fuse_qkv) {
            const n_wqkv = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.qkv_proj.weight", .{l});
            defer alloc.free(n_wqkv);
            fillBf16Normal(init_buf[0 .. @as(usize, d) * qkv_dim], w_std, bs +% 1);
            lp.w_qkv = try Param.init(alloc, ctx, n_wqkv, &s_dqkv, init_buf[0 .. @as(usize, d) * qkv_dim], exec_dt, use_muon_2d);
        } else {
            const n_wq = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.q_proj.weight", .{l});
            defer alloc.free(n_wq);
            fillBf16Normal(init_buf[0 .. @as(usize, d) * q_dim], w_std, bs +% 1);
            lp.wq = try Param.init(alloc, ctx, n_wq, &s_dq, init_buf[0 .. @as(usize, d) * q_dim], exec_dt, use_muon_2d);

            if (ex.tala) {
                const n_ws = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.tala_stage.weight", .{l});
                defer alloc.free(n_ws);
                fillBf16Normal(init_buf[0 .. @as(usize, d) * ds], w_std, bs +% 11);
                lp.w_stage = try Param.init(alloc, ctx, n_ws, &s_dstage, init_buf[0 .. @as(usize, d) * ds], exec_dt, use_muon_2d);
                const n_kb = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.tala_kb.weight", .{l});
                defer alloc.free(n_kb);
                fillBf16Normal(init_buf[0 .. @as(usize, db) * kv_dim], w_std, bs +% 12);
                lp.w_kb = try Param.init(alloc, ctx, n_kb, &s_bkv, init_buf[0 .. @as(usize, db) * kv_dim], exec_dt, use_muon_2d);
                const n_ks = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.tala_ks.weight", .{l});
                defer alloc.free(n_ks);
                fillBf16Normal(init_buf[0 .. @as(usize, ds) * kv_dim], w_std, bs +% 13);
                lp.w_ks = try Param.init(alloc, ctx, n_ks, &s_skv, init_buf[0 .. @as(usize, ds) * kv_dim], exec_dt, use_muon_2d);
                const n_vb = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.tala_vb.weight", .{l});
                defer alloc.free(n_vb);
                fillBf16Normal(init_buf[0 .. @as(usize, db) * kv_dim], w_std, bs +% 14);
                lp.w_vb = try Param.init(alloc, ctx, n_vb, &s_bkv, init_buf[0 .. @as(usize, db) * kv_dim], exec_dt, use_muon_2d);
                const n_vs = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.tala_vs.weight", .{l});
                defer alloc.free(n_vs);
                fillBf16Normal(init_buf[0 .. @as(usize, ds) * kv_dim], w_std, bs +% 15);
                lp.w_vs = try Param.init(alloc, ctx, n_vs, &s_skv, init_buf[0 .. @as(usize, ds) * kv_dim], exec_dt, use_muon_2d);
            } else if (ex.tala_res) {
                const n_wk = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.k_proj.weight", .{l});
                defer alloc.free(n_wk);
                fillBf16Normal(init_buf[0 .. @as(usize, d) * kv_dim], w_std, bs +% 2);
                lp.wk = try Param.init(alloc, ctx, n_wk, &s_dkv, init_buf[0 .. @as(usize, d) * kv_dim], exec_dt, use_muon_2d);
                const n_wv = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.v_proj.weight", .{l});
                defer alloc.free(n_wv);
                fillBf16Normal(init_buf[0 .. @as(usize, d) * kv_dim], w_std, bs +% 3);
                lp.wv = try Param.init(alloc, ctx, n_wv, &s_dkv, init_buf[0 .. @as(usize, d) * kv_dim], exec_dt, use_muon_2d);
                const n_kb = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.tala_kb.weight", .{l});
                defer alloc.free(n_kb);
                fillBf16Normal(init_buf[0 .. @as(usize, db) * kv_dim], tala_res_std, bs +% 12);
                lp.w_kb = try Param.init(alloc, ctx, n_kb, &s_bkv, init_buf[0 .. @as(usize, db) * kv_dim], exec_dt, use_muon_2d);
                const n_vb = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.tala_vb.weight", .{l});
                defer alloc.free(n_vb);
                fillBf16Normal(init_buf[0 .. @as(usize, db) * kv_dim], tala_res_std, bs +% 14);
                lp.w_vb = try Param.init(alloc, ctx, n_vb, &s_bkv, init_buf[0 .. @as(usize, db) * kv_dim], exec_dt, use_muon_2d);
            } else {
                const n_wk = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.k_proj.weight", .{l});
                defer alloc.free(n_wk);
                fillBf16Normal(init_buf[0 .. @as(usize, d) * kv_dim], w_std, bs +% 2);
                lp.wk = try Param.init(alloc, ctx, n_wk, &s_dkv, init_buf[0 .. @as(usize, d) * kv_dim], exec_dt, use_muon_2d);
                const n_wv = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.v_proj.weight", .{l});
                defer alloc.free(n_wv);
                fillBf16Normal(init_buf[0 .. @as(usize, d) * kv_dim], w_std, bs +% 3);
                lp.wv = try Param.init(alloc, ctx, n_wv, &s_dkv, init_buf[0 .. @as(usize, d) * kv_dim], exec_dt, use_muon_2d);
            }
        }

        const n_wo = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.o_proj.weight", .{l});
        defer alloc.free(n_wo);
        fillBf16Normal(init_buf[0 .. @as(usize, q_dim) * d], res_std, bs +% 4);
        lp.wo = try Param.init(alloc, ctx, n_wo, &s_qd, init_buf[0 .. @as(usize, q_dim) * d], exec_dt, use_muon_2d);

        const n_mn = try std.fmt.allocPrint(alloc, "layers.{d}.post_attention_layernorm.weight", .{l});
        defer alloc.free(n_mn);
        lp.mlp_norm = try Param.init(alloc, ctx, n_mn, &s_d, ones_d, .bf16, false);

        if (ex.shortconv) {
            const n_sc2 = try std.fmt.allocPrint(alloc, "layers.{d}.shortconv_mlp.weight", .{l});
            defer alloc.free(n_sc2);
            lp.sc_mlp_w = try Param.init(alloc, ctx, n_sc2, &s_4d, zeros_4d, .bf16, false);
            lp.sc_mlp_w.?.no_wd = true;
        }

        if (fc.fuse_gu) {
            const n_wgu = try std.fmt.allocPrint(alloc, "layers.{d}.mlp.gu_proj.weight", .{l});
            defer alloc.free(n_wgu);
            fillBf16Normal(init_buf[0 .. @as(usize, d) * 2 * ff], w_std, bs +% 5);
            lp.w_gu = try Param.init(alloc, ctx, n_wgu, &s_d2ff, init_buf[0 .. @as(usize, d) * 2 * ff], exec_dt, use_muon_2d);
        } else {
            const n_wg = try std.fmt.allocPrint(alloc, "layers.{d}.mlp.gate_proj.weight", .{l});
            defer alloc.free(n_wg);
            fillBf16Normal(init_buf[0 .. @as(usize, d) * ff], w_std, bs +% 5);
            lp.w_gate = try Param.init(alloc, ctx, n_wg, &s_dff, init_buf[0 .. @as(usize, d) * ff], exec_dt, use_muon_2d);

            const n_wu = try std.fmt.allocPrint(alloc, "layers.{d}.mlp.up_proj.weight", .{l});
            defer alloc.free(n_wu);
            fillBf16Normal(init_buf[0 .. @as(usize, d) * ff], w_std, bs +% 6);
            lp.w_up = try Param.init(alloc, ctx, n_wu, &s_dff, init_buf[0 .. @as(usize, d) * ff], exec_dt, use_muon_2d);
        }

        const n_wd = try std.fmt.allocPrint(alloc, "layers.{d}.mlp.down_proj.weight", .{l});
        defer alloc.free(n_wd);
        fillBf16Normal(init_buf[0 .. @as(usize, ff) * d], res_std, bs +% 7);
        lp.w_down = try Param.init(alloc, ctx, n_wd, &s_ffd, init_buf[0 .. @as(usize, ff) * d], exec_dt, use_muon_2d);

        layers[l] = lp;
        n_layers_inited += 1;
    }

    var final_norm = try Param.init(alloc, ctx, "norm.weight", &s_d, ones_d, .bf16, false);
    defer final_norm.deinit(alloc);
    fillBf16Normal(init_buf[0 .. @as(usize, d) * v], w_std, args.seed +% 9999);
    var lm_head = try Param.init(alloc, ctx, "lm_head.weight", &s_dv, init_buf[0 .. @as(usize, d) * v], lm_dt, false);
    defer lm_head.deinit(alloc);

    var param_list = std.ArrayList(*Param).init(alloc);
    defer param_list.deinit();
    try param_list.append(&tok_emb);
    if (tala_w_base_opt != null) try param_list.append(&tala_w_base_opt.?);
    for (bar_w_q) |*bp| try param_list.append(bp);
    for (layers) |*lp| {
        try param_list.append(&lp.attn_norm);
        if (lp.sc_attn_w != null) try param_list.append(&lp.sc_attn_w.?);
        if (fc.fuse_qkv) {
            try param_list.append(&lp.w_qkv.?);
        } else {
            try param_list.append(&lp.wq.?);
            if (ex.tala) {
                try param_list.append(&lp.w_stage.?);
                try param_list.append(&lp.w_kb.?);
                try param_list.append(&lp.w_ks.?);
                try param_list.append(&lp.w_vb.?);
                try param_list.append(&lp.w_vs.?);
            } else if (ex.tala_res) {
                try param_list.append(&lp.wk.?);
                try param_list.append(&lp.wv.?);
                try param_list.append(&lp.w_kb.?);
                try param_list.append(&lp.w_vb.?);
            } else {
                try param_list.append(&lp.wk.?);
                try param_list.append(&lp.wv.?);
            }
        }
        try param_list.append(&lp.wo);
        try param_list.append(&lp.mlp_norm);
        if (lp.sc_mlp_w != null) try param_list.append(&lp.sc_mlp_w.?);
        if (fc.fuse_gu) {
            try param_list.append(&lp.w_gu.?);
        } else {
            try param_list.append(&lp.w_gate.?);
            try param_list.append(&lp.w_up.?);
        }
        try param_list.append(&lp.w_down);
    }
    try param_list.append(&final_norm);
    try param_list.append(&lm_head);
    const all_params = param_list.items;

    var param_elems: u64 = 0;
    for (all_params) |p| param_elems += p.elems;

    // Host F32 highway scalars
    const alpha_x0 = try alloc.alloc(f32, if (ex.x0_anchor) exec_len else 0);
    defer alloc.free(alpha_x0);
    const d_alpha_x0 = try alloc.alloc(f32, if (ex.x0_anchor) exec_len else 0);
    defer alloc.free(d_alpha_x0);
    const m_alpha_x0 = try alloc.alloc(f32, if (ex.x0_anchor) exec_len else 0);
    defer alloc.free(m_alpha_x0);
    const v_alpha_x0 = try alloc.alloc(f32, if (ex.x0_anchor) exec_len else 0);
    defer alloc.free(v_alpha_x0);
    @memset(alpha_x0, 0.05);
    @memset(m_alpha_x0, 0.0);
    @memset(v_alpha_x0, 0.0);

    const val_lam = try alloc.alloc(f32, if (ex.value_res) exec_len else 0);
    defer alloc.free(val_lam);
    const d_val_lam = try alloc.alloc(f32, if (ex.value_res) exec_len else 0);
    defer alloc.free(d_val_lam);
    const m_val_lam = try alloc.alloc(f32, if (ex.value_res) exec_len else 0);
    defer alloc.free(m_val_lam);
    const v_val_lam = try alloc.alloc(f32, if (ex.value_res) exec_len else 0);
    defer alloc.free(v_val_lam);
    @memset(val_lam, 0.15);
    @memset(m_val_lam, 0.0);
    @memset(v_val_lam, 0.0);

    const acts = try alloc.alloc(LayerActs, exec_len);
    var n_acts_inited: usize = 0;
    defer {
        for (acts[0..n_acts_inited]) |*la| la.deinit();
        alloc.free(acts);
    }
    for (0..exec_len) |s| {
        const bar_k: usize = if (ex.block_attn_res) (if (bar_bounds.find(s)) |bi| bi + 2 else 0) else 0;
        acts[s] = try LayerActs.init(ctx, @intCast(args.batch), @intCast(args.seq), d, q_dim, kv_dim, ff, h, hkv, dh, ex, s, bar_k, use_fused_gqa_rope, fc);
        n_acts_inited += 1;
    }

    const need_ga = (args.grad_accum > 1);
    const need_accum = (exec_len > args.layers) or need_ga;
    var scratch = try TrainScratch.init(ctx, mcfg, args.batch, args.seq, args.dtype, ex, need_accum, need_ga, fc);
    defer scratch.deinit();
    const grad_written = try alloc.alloc(bool, args.layers);
    defer alloc.free(grad_written);

    // Optional device-resident token/loss buffers for full microbatch Metal Trace
    var dev_inp_2d: ?*tt.OsaiTtTensor = null;
    var dev_inp_4d: ?*tt.OsaiTtTensor = null;
    var dev_tgt: ?*tt.OsaiTtTensor = null;
    var dev_loss: ?*tt.OsaiTtTensor = null;
    defer {
        if (dev_inp_2d) |p| tt.osai_tt_tensor_destroy(p);
        if (dev_inp_4d) |p| tt.osai_tt_tensor_destroy(p);
        if (dev_tgt) |p| tt.osai_tt_tensor_destroy(p);
        if (dev_loss) |p| tt.osai_tt_tensor_destroy(p);
    }
    if (use_trace) {
        const s_i2 = [_]u32{ 1, @intCast(bt) };
        const s_i4 = [_]u32{ 1, 1, 1, @intCast(bt) };
        const s_tg = [_]u32{ @intCast((bt + 31) / 32), 32 };
        const s_ls = [_]u32{ 1, 1 };
        dev_inp_2d = tt.osai_tt_tensor_create_u32_rm(ctx, &s_i2, 2) orelse return error.TtOutOfMemory;
        dev_inp_4d = tt.osai_tt_tensor_create_u32_rm(ctx, &s_i4, 4) orelse return error.TtOutOfMemory;
        dev_tgt = tt.osai_tt_tensor_create_u32_rm(ctx, &s_tg, 2) orelse return error.TtOutOfMemory;
        dev_loss = tt.osai_tt_tensor_create_f32_rm(ctx, &s_ls, 2) orelse return error.TtOutOfMemory;
    }
    var trace_id: u32 = 0;
    var trace_captured = false;
    defer if (trace_captured) {
        _ = tt.osai_tt_trace_release(ctx, trace_id);
    };

    // Data loaders
    const input_tokens = try alloc.alloc(u32, bt);
    defer alloc.free(input_tokens);
    const target_tokens = try alloc.alloc(u32, bt);
    defer alloc.free(target_tokens);

    var multi_opt: ?MultiShardLoader = null;
    defer if (multi_opt) |*ml| ml.deinit(alloc);
    var shard_opt: ?ShardStream = null;
    defer if (shard_opt) |*sh| sh.deinit(alloc);
    if (args.data_dir) |dd| {
        const man = try loadManifestFromDir(alloc, dd);
        multi_opt = try MultiShardLoader.init(alloc, man, args.seq);
    } else if (args.data_bin) |p| {
        shard_opt = try ShardStream.init(alloc, p, args.seq);
    } else {
        buildSyntheticBatched(input_tokens, target_tokens, args.batch, args.seq, args.vocab, args.seed);
    }

    const act_ne = activeNonEmbedParams(mcfg, args);
    const flops_per_tok = exactFlopsPerToken(mcfg, args);
    const tokens_per_step: usize = bt * args.grad_accum;
    const direct_flops = flops_per_tok * @as(f64, @floatFromInt(tokens_per_step));
    const peak_tflops = blackholePeakTflopsForGrid(grid_x, grid_y, fc.fid, ai_mhz);

    std.debug.print(
        "[zeller_tt_train] L={d} (passes={d}, L_eff={d}) D={d} FF={d} H={d} Hkv={d} Dh={d} B={d} T={d} GA={d} BT={d} V={d} " ++
            "params={d} active_ne={d} flops/tok={e:.3} ",
        .{
            mcfg.n_layers, mcfg.n_passes, exec_len, mcfg.d_model, mcfg.d_ff, mcfg.n_heads, mcfg.n_kv_heads, mcfg.head_dim,
            args.batch, args.seq, args.grad_accum, bt, mcfg.vocab_size, param_elems, act_ne, flops_per_tok,
        },
    );
    std.debug.print(
        "dtype={s} fid={s} attn_dt={s} fuse_qkv={d} fuse_gu={d} trace={d} peak_tf={d:.1} " ++
            "opt={s} pe={d} cwd={d} tala={d} tres={d} sc={d} bar={d} qkn={d} x0={d} vres={d} clip={d:.2} steps={d}\n",
        .{
            args.dtype.asStr(), MathFidelityArg.asStr(fc.fid), if (fc.attn_dt == .bfp8_b) "bfp8" else "bf16",
            @intFromBool(fc.fuse_qkv), @intFromBool(fc.fuse_gu), @intFromBool(use_trace), peak_tflops,
            args.optimizer.asStr(), @intFromBool(args.muon_polarexpress), @intFromBool(args.cautious_wd),
            @intFromBool(args.tala), @intFromBool(args.tala_res), @intFromBool(args.shortconv), @intFromBool(args.block_attn_res),
            @intFromBool(args.qk_norm), @intFromBool(args.x0_anchor), @intFromBool(args.value_res), args.grad_clip, args.steps,
        },
    );

    const twb_const: ?*const Param = if (tala_w_base_opt != null) &tala_w_base_opt.? else null;
    const twb_mut: ?*Param = if (tala_w_base_opt != null) &tala_w_base_opt.? else null;
    const log_every = args.effectiveLogEvery();

    // Step-0 held-out val BPB eval
    if (args.eval_every > 0 and multi_opt != null) {
        const ev = try evaluateValidation(alloc, ctx, &multi_opt.?.manifest, mcfg, exec_sched, &tok_emb, twb_const, bar_w_q, layers, &final_norm, &lm_head, alpha_x0, val_lam, acts, &scratch, args, fc, ex, 0);
        defer alloc.free(ev.domain_json);
        if (args.log_jsonl) |lp| {
            const line = try std.fmt.allocPrint(alloc, "{{\"step\":0,\"tokens_seen\":0,\"val_bpb\":{d:.6},\"val_nll\":{d:.6},\"domain_bpb\":{s},\"active_non_embed_params\":{d},\"exact_flops_per_tok\":{e:.3}}}\n", .{ ev.mean_bpb, ev.mean_nll, ev.domain_json, act_ne, flops_per_tok });
            defer alloc.free(line);
            try appendJsonl(lp, line);
        }
    }

    var loss_start: f32 = 0.0;
    var loss_end: f32 = 0.0;
    var loss_min: f32 = std.math.inf(f32);
    var lr_final: f32 = args.lr;
    var grad_norm_last: f32 = 0.0;
    var grad_norm_max: f32 = 0.0;
    var total_ns: u64 = 0;
    var steady_ns: u64 = 0;
    var steady_steps: usize = 0;
    var tokens_seen: u64 = 0;
    var last_eval_step: usize = 0;

    for (0..args.steps) |step_idx| {
        const adam_lr = computeLrSchedule(args.lr, step_idx, args.steps, args.warmup_steps, args.schedule, args.wsd_decay_frac, args.min_lr_ratio);
        const muon_lr = computeLrSchedule(args.muon_lr, step_idx, args.steps, args.warmup_steps, args.schedule, args.wsd_decay_frac, args.min_lr_ratio);
        lr_final = adam_lr;
        const loss_scale: f32 = 1.0 / @as(f32, @floatFromInt(args.grad_accum));

        var step_prof = StepProfile{};
        const do_prof = args.profile_step and step_idx == (if (args.steps > 1) @as(usize, 1) else 0);
        const prof_ptr: ?*StepProfile = if (do_prof) &step_prof else null;

        @memset(grad_written, use_trace and need_ga);
        @memset(d_alpha_x0, 0.0);
        @memset(d_val_lam, 0.0);

        const t0 = try std.time.Instant.now();
        if (use_trace and need_ga) {
            for (all_params) |p| try checkTt(tt.osai_tt_zero(ctx, p.grad), "zero grad pre-trace-ga");
        }

        var step_loss_acc: f64 = 0.0;
        for (0..args.grad_accum) |ga_i| {
            if (multi_opt) |*ml| {
                try ml.nextBatched(alloc, input_tokens, target_tokens, args.batch, args.vocab);
            } else if (shard_opt) |*sh| {
                try sh.nextBatched(input_tokens, target_tokens, args.batch, args.seq, args.vocab);
            }
            if (use_trace) {
                try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, dev_inp_2d.?, input_tokens.ptr, bt), "up dev_inp_2d");
                try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, dev_inp_4d.?, input_tokens.ptr, bt), "up dev_inp_4d");
                try checkTt(tt.osai_tt_tensor_upload_u32_rm(ctx, dev_tgt.?, target_tokens.ptr, bt), "up dev_tgt");
                var ml_buf = [_]f32{0.0};
                if (step_idx == 0) {
                    _ = try runTrainMicrobatchFwdBwd(
                        ctx, mcfg, exec_sched, &tok_emb, twb_mut, bar_w_q, layers, &final_norm, &lm_head,
                        alpha_x0, d_alpha_x0, val_lam, d_val_lam, acts, &scratch, grad_written,
                        input_tokens, target_tokens, dev_inp_2d, dev_inp_4d, dev_tgt, dev_loss,
                        args.batch, args.seq, args.ce_chunk, fc, ex, loss_scale, need_ga, null,
                    );
                    try checkTt(tt.osai_tt_tensor_download_f32(ctx, dev_loss.?, &ml_buf, 1), "dl dev_loss warmup");
                } else {
                    if (!trace_captured) {
                        try checkTt(tt.osai_tt_trace_begin(ctx, &trace_id), "trace_begin");
                        _ = try runTrainMicrobatchFwdBwd(
                            ctx, mcfg, exec_sched, &tok_emb, twb_mut, bar_w_q, layers, &final_norm, &lm_head,
                            alpha_x0, d_alpha_x0, val_lam, d_val_lam, acts, &scratch, grad_written,
                            input_tokens, target_tokens, dev_inp_2d, dev_inp_4d, dev_tgt, dev_loss,
                            args.batch, args.seq, args.ce_chunk, fc, ex, loss_scale, need_ga, null,
                        );
                        try checkTt(tt.osai_tt_trace_end(ctx, trace_id), "trace_end");
                        trace_captured = true;
                    }
                    try checkTt(tt.osai_tt_trace_replay(ctx, trace_id, 0), "trace_replay");
                    try checkTt(tt.osai_tt_tensor_download_f32(ctx, dev_loss.?, &ml_buf, 1), "dl dev_loss");
                }
                const ml = ml_buf[0];
                if (std.math.isNan(ml) or std.math.isInf(ml)) return error.LossDiverged;
                step_loss_acc += @as(f64, ml);
            } else {
                const ml = try runTrainMicrobatchFwdBwd(
                    ctx, mcfg, exec_sched, &tok_emb, twb_mut, bar_w_q, layers, &final_norm, &lm_head,
                    alpha_x0, d_alpha_x0, val_lam, d_val_lam, acts, &scratch, grad_written,
                    input_tokens, target_tokens, null, null, null, null,
                    args.batch, args.seq, args.ce_chunk, fc, ex, loss_scale, ga_i > 0, prof_ptr,
                );
                step_loss_acc += @as(f64, ml);
            }
        }
        const loss: f32 = @floatCast(step_loss_acc / @as(f64, @floatFromInt(args.grad_accum)));
        if (step_idx == 0) loss_start = loss;
        loss_end = loss;
        if (loss < loss_min) loss_min = loss;

        var pt_post: std.time.Instant = if (do_prof) try std.time.Instant.now() else undefined;
        const gnorm = try clipGradsMulti(ctx, all_params, d_alpha_x0, d_val_lam, args.grad_clip);
        if (do_prof) try StepProfile.mark(ctx, &pt_post, &step_prof.clip_ms);
        grad_norm_last = gnorm;
        if (gnorm > grad_norm_max) grad_norm_max = gnorm;

        const step_1based: u32 = @intCast(step_idx + 1);
        for (all_params) |p| {
            if (do_prof) {
                const eff_wd: f32 = if (p.no_wd) 0.0 else args.wd;
                if (p.use_normuon) {
                    try checkTt(tt.osai_tt_normuon_step_ex(ctx, p.master, p.grad, p.m, muon_lr, args.muon_beta, eff_wd, @intFromBool(args.cautious_wd), @intCast(args.muon_ns_steps), @intFromBool(args.muon_nesterov), @intFromBool(args.muon_polarexpress)), "prof normuon");
                    try StepProfile.mark(ctx, &pt_post, &step_prof.opt_ms);
                    try checkTt(tt.osai_tt_cast(ctx, p.master, p.exec), "prof opt cast");
                    try StepProfile.mark(ctx, &pt_post, &step_prof.opt_cast_ms);
                } else {
                    try checkTt(tt.osai_tt_adamw_step_cast_ex(ctx, p.master, p.grad, p.m, p.v.?, p.exec, adam_lr, args.beta1, args.beta2, args.eps, eff_wd, @intFromBool(args.cautious_wd), step_1based), "prof adamw_cast");
                    try StepProfile.mark(ctx, &pt_post, &step_prof.opt_ms);
                }
            } else {
                try p.stepOptimizer(ctx, args, adam_lr, muon_lr, step_1based);
            }
        }
        if (ex.x0_anchor) cpuAdamwStepEx(alpha_x0, d_alpha_x0, m_alpha_x0, v_alpha_x0, adam_lr, args.beta1, args.beta2, args.eps, 0.0, false, step_1based);
        if (ex.value_res) cpuAdamwStepEx(val_lam, d_val_lam, m_val_lam, v_val_lam, adam_lr, args.beta1, args.beta2, args.eps, 0.0, false, step_1based);
        try checkTt(tt.osai_tt_sync(ctx), "sync step");
        if (do_prof) step_prof.print();

        const t1 = try std.time.Instant.now();
        const dt_ns = t1.since(t0);
        total_ns += dt_ns;
        const is_steady = if (use_trace)
            (step_idx >= 2 or (args.steps <= 2 and step_idx + 1 == args.steps))
        else
            (step_idx > 0 or args.steps == 1);
        if (is_steady) {
            steady_ns += dt_ns;
            steady_steps += 1;
        }
        tokens_seen += @intCast(tokens_per_step);
        const dt_ms: f64 = @as(f64, @floatFromInt(dt_ns)) / 1.0e6;
        const step_tps: f64 = if (dt_ms > 0.0) @as(f64, @floatFromInt(tokens_per_step)) / (dt_ms * 1.0e-3) else 0.0;
        const step_tflops: f64 = if (dt_ms > 0.0) direct_flops / (dt_ms * 1.0e-3) / 1.0e12 else 0.0;
        const step_mfu: f64 = if (peak_tflops > 0.0) (step_tflops / peak_tflops) * 100.0 else 0.0;

        const do_log = (step_1based == 1) or (step_1based % log_every == 0) or (step_1based == args.steps);
        if (args.log_steps or do_log) {
            std.debug.print(
                "{{\"step\":{d},\"tokens_seen\":{d},\"train_loss\":{d:.6},\"lr\":{d:.6},\"grad_norm\":{d:.4},\"step_ms\":{d:.2},\"tok_per_s\":{d:.1},\"achieved_tflops\":{d:.2},\"mfu_pct\":{d:.2}}}\n",
                .{ step_1based, tokens_seen, loss, adam_lr, gnorm, dt_ms, step_tps, step_tflops, step_mfu },
            );
            if (args.log_jsonl) |lp| {
                const line = try std.fmt.allocPrint(alloc, "{{\"step\":{d},\"tokens_seen\":{d},\"train_loss\":{d:.6},\"lr\":{d:.6},\"grad_norm\":{d:.4},\"step_ms\":{d:.2},\"tok_per_s\":{d:.1},\"active_non_embed_params\":{d},\"exact_flops_per_tok\":{e:.3},\"direct_flops\":{e:.3},\"achieved_tflops\":{d:.2},\"mfu_pct\":{d:.2},\"val_bpb\":null,\"val_nll\":null,\"domain_bpb\":null}}\n", .{ step_1based, tokens_seen, loss, adam_lr, gnorm, dt_ms, step_tps, act_ne, flops_per_tok, direct_flops, step_tflops, step_mfu });
                defer alloc.free(line);
                try appendJsonl(lp, line);
            }
        }

        if (args.eval_every > 0 and multi_opt != null and (step_1based % args.eval_every == 0)) {
            last_eval_step = step_1based;
            const ev = try evaluateValidation(alloc, ctx, &multi_opt.?.manifest, mcfg, exec_sched, &tok_emb, twb_const, bar_w_q, layers, &final_norm, &lm_head, alpha_x0, val_lam, acts, &scratch, args, fc, ex, step_1based);
            defer alloc.free(ev.domain_json);
            if (args.log_jsonl) |lp| {
                const line = try std.fmt.allocPrint(alloc, "{{\"step\":{d},\"tokens_seen\":{d},\"train_loss\":{d:.6},\"lr\":{d:.6},\"grad_norm\":{d:.4},\"step_ms\":{d:.2},\"tok_per_s\":{d:.1},\"active_non_embed_params\":{d},\"exact_flops_per_tok\":{e:.3},\"direct_flops\":{e:.3},\"achieved_tflops\":{d:.2},\"mfu_pct\":{d:.2},\"val_bpb\":{d:.6},\"val_nll\":{d:.6},\"domain_bpb\":{s}}}\n", .{ step_1based, tokens_seen, loss, adam_lr, gnorm, dt_ms, step_tps, act_ne, flops_per_tok, direct_flops, step_tflops, step_mfu, ev.mean_bpb, ev.mean_nll, ev.domain_json });
                defer alloc.free(line);
                try appendJsonl(lp, line);
            }
        }

        if (args.save_every > 0 and args.save_ckpt != null and (step_1based % args.save_every == 0) and step_1based < args.steps) {
            try saveCheckpoint(alloc, ctx, args.save_ckpt.?, all_params, alpha_x0, val_lam, mcfg, args, loss_start, loss_end);
        }
    }

    if (args.eval_every > 0 and multi_opt != null and last_eval_step != args.steps) {
        const ev = try evaluateValidation(alloc, ctx, &multi_opt.?.manifest, mcfg, exec_sched, &tok_emb, twb_const, bar_w_q, layers, &final_norm, &lm_head, alpha_x0, val_lam, acts, &scratch, args, fc, ex, args.steps);
        defer alloc.free(ev.domain_json);
        if (args.log_jsonl) |lp| {
            const line = try std.fmt.allocPrint(alloc, "{{\"step\":{d},\"tokens_seen\":{d},\"val_bpb\":{d:.6},\"val_nll\":{d:.6},\"domain_bpb\":{s}}}\n", .{ args.steps, tokens_seen, ev.mean_bpb, ev.mean_nll, ev.domain_json });
            defer alloc.free(line);
            try appendJsonl(lp, line);
        }
    }

    const total_ms: f64 = @as(f64, @floatFromInt(total_ns)) / 1.0e6;
    const step_ms: f64 = if (steady_steps > 0) (@as(f64, @floatFromInt(steady_ns)) / @as(f64, @floatFromInt(steady_steps))) / 1.0e6 else 0.0;
    const tok_per_s: f64 = if (step_ms > 0.0) @as(f64, @floatFromInt(tokens_per_step)) / (step_ms * 1.0e-3) else 0.0;
    const achieved_tflops: f64 = if (step_ms > 0.0) direct_flops / (step_ms * 1.0e-3) / 1.0e12 else 0.0;
    const mfu_pct: f64 = if (peak_tflops > 0.0) (achieved_tflops / peak_tflops) * 100.0 else 0.0;

    var ckpt_saved = false;
    if (args.save_ckpt) |path| {
        try saveCheckpoint(alloc, ctx, path, all_params, alpha_x0, val_lam, mcfg, args, loss_start, loss_end);
        ckpt_saved = true;
    }

    const stdout = std.io.getStdOut().writer();
    try stdout.print(
        "{{\"engine\":\"zeller-tt\",\"device\":\"{s}\",\"grid\":\"{d}x{d}\",\"tensix_cores\":{d}," ++
            "\"dram_gb\":{d:.2},\"ai_clock_mhz\":{d},\"precision\":\"{s}\",\"dtype\":\"{s}\"," ++
            "\"math_fidelity\":\"{s}\",\"attn_dtype\":\"{s}\",\"fuse_proj\":{d},\"trace\":{d}," ++
            "\"optimizer\":\"{s}\",\"muon_polarexpress\":{d},\"cautious_wd\":{d},\"tala\":{d},\"tala_res\":{d},\"shortconv\":{d},\"block_attn_res\":{d},\"qk_norm\":{d},\"x0_anchor\":{d},\"value_res\":{d}," ++
            "\"layers\":{d},\"loop_passes\":{d},\"effective_layers\":{d},\"d_model\":{d},\"d_ff\":{d},",
        .{
            dev_name, grid_x, grid_y, grid_x * grid_y, dram_gb, ai_mhz, args.dtype.asStr(), args.dtype.asStr(),
            MathFidelityArg.asStr(fc.fid), if (fc.attn_dt == .bfp8_b) "bfp8" else "bf16",
            @intFromBool(fc.fuse_qkv or fc.fuse_gu), @intFromBool(use_trace),
            args.optimizer.asStr(), @intFromBool(args.muon_polarexpress), @intFromBool(args.cautious_wd), @intFromBool(args.tala),
            @intFromBool(args.tala_res), @intFromBool(args.shortconv), @intFromBool(args.block_attn_res),
            @intFromBool(args.qk_norm), @intFromBool(args.x0_anchor), @intFromBool(args.value_res),
            mcfg.n_layers, mcfg.n_passes, exec_len, mcfg.d_model, mcfg.d_ff,
        },
    );
    try stdout.print(
        "\"batch\":{d},\"seq\":{d},\"grad_accum\":{d},\"vocab\":{d},\"params\":{d},\"active_non_embed_params\":{d}," ++
            "\"exact_flops_per_tok\":{e:.3},\"direct_flops\":{e:.3},\"peak_tflops\":{d:.1}," ++
            "\"steps\":{d},\"tokens_seen\":{d},\"step_ms\":{d:.2},\"tok_per_s\":{d:.1},\"achieved_tflops\":{d:.2},\"mfu_pct\":{d:.2}," ++
            "\"total_ms\":{d:.1},\"loss_start\":{d:.6},\"loss_end\":{d:.6},\"loss_min\":{d:.6}," ++
            "\"lr\":{d:.6},\"lr_final\":{d:.6},\"grad_norm_last\":{d:.4},\"grad_norm_max\":{d:.4}," ++
            "\"parity_ok\":{s},\"parity_status\":\"{s}\",\"ckpt_saved\":{}}}\n",
        .{
            args.batch, args.seq, args.grad_accum, mcfg.vocab_size, param_elems, act_ne,
            flops_per_tok, direct_flops, peak_tflops,
            args.steps, tokens_seen, step_ms, tok_per_s, achieved_tflops, mfu_pct,
            total_ms, loss_start, loss_end, loss_min, args.lr, lr_final, grad_norm_last, grad_norm_max,
            parityOkJson(parity_ok), parityStatusStr(parity_ok), ckpt_saved,
        },
    );
}

// ============================================================================
// Pure-Zig CPU Unit Tests (zero GPU / zero libosai_tt.so required)
// ============================================================================

test "BF16 roundtrip and new CLI flags" {
    const argv = [_][]const u8{
        "--layers", "8", "--loop-passes", "3", "--d-model", "512", "--d-ff", "1408",
        "--batch", "8", "--seq", "512", "--grad-accum", "2", "--ce-chunk", "512", "--vocab", "32000",
        "--dtype", "bfp4", "--optimizer", "normuon", "--muon-lr", "0.02", "--muon-beta", "0.95",
        "--muon-ns-steps", "5", "--cautious-wd", "1",
        "--tala", "1", "--tala-base-dim", "256", "--tala-stage-dim", "128",
        "--qk-norm", "1", "--x0-anchor", "1", "--value-res", "1",
        "--schedule", "wsd", "--wsd-decay-frac", "0.15", "--min-lr-ratio", "0.1",
        "--eval-every", "50", "--eval-batches", "16", "--log-every", "5", "--save-every", "100",
    };
    const p = try parseArgs(&argv);
    try std.testing.expectEqual(@as(usize, 8), p.batch);
    try std.testing.expectEqual(@as(usize, 512), p.seq);
    try std.testing.expectEqual(@as(usize, 2), p.grad_accum);
    try std.testing.expectEqual(TrainDType.bfp4, p.dtype);
    try std.testing.expectEqual(tt.DType.bfp4_b, p.dtype.ttDType());
    try std.testing.expectEqual(tt.MathFidelity.lofi, p.dtype.fidelity());
    try std.testing.expectEqual(OptimizerKind.normuon, p.optimizer);
    try std.testing.expect(p.cautious_wd and p.tala and p.qk_norm and p.x0_anchor and p.value_res);
    try std.testing.expectEqual(LrSchedule.wsd, p.schedule);
    try std.testing.expectEqual(@as(usize, 5), p.effectiveLogEvery());
    try std.testing.expectApproxEqRel(@as(f32, 0.02), computeLrSchedule(0.02, 5, 100, 2, .wsd, 0.15, 0.1), 1e-5);
    try std.testing.expectApproxEqRel(@as(f32, 0.002), computeLrSchedule(0.02, 99, 100, 2, .wsd, 0.15, 0.1), 1e-5);
}

test "CPU finite-difference parity: TALA Looped-2" {
    const alloc = std.testing.allocator;
    const ex = ExtraOpts{ .tala = true, .tala_base_dim = 6, .tala_stage_dim = 4 };
    const args = TrainArgs{ .layers = 4, .loop_passes = 2, .d_model = 8, .d_ff = 12, .n_heads = 2, .n_kv_heads = 1, .head_dim = 4, .batch = 2, .seq = 4, .vocab = 8, .tala = true, .tala_base_dim = 6, .tala_stage_dim = 4, .rms_eps = 1e-5 };
    const mcfg = try args.resolveModelConfig();
    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);
    var w = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer w.deinit(alloc);
    var g = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer g.deinit(alloc);
    var s: u64 = 4242;
    const fill = struct {
        fn run(dst: []f32, sc: f32, st: *u64) void {
            for (dst) |*x| x.* = @floatCast((uniform01(st) * 2.0 - 1.0) * @as(f64, sc));
        }
    }.run;
    fill(w.tok_emb, 0.25, &s);
    fill(w.tala_w_base, 0.25, &s);
    for (w.layers) |*lp| {
        fill(lp.attn_norm, 0.2, &s);
        for (lp.attn_norm) |*x| x.* += 1.0;
        fill(lp.wq, 0.25, &s);
        fill(lp.w_stage, 0.25, &s);
        fill(lp.w_kb, 0.25, &s);
        fill(lp.w_ks, 0.25, &s);
        fill(lp.w_vb, 0.25, &s);
        fill(lp.w_vs, 0.25, &s);
        fill(lp.wo, 0.2, &s);
        fill(lp.mlp_norm, 0.2, &s);
        for (lp.mlp_norm) |*x| x.* += 1.0;
        fill(lp.w_gate, 0.25, &s);
        fill(lp.w_up, 0.25, &s);
        fill(lp.w_down, 0.2, &s);
    }
    fill(w.final_norm, 0.2, &s);
    for (w.final_norm) |*x| x.* += 1.0;
    fill(w.lm_head, 0.25, &s);

    const inp = [_]u32{ 1, 3, 2, 1, 4, 0, 2, 5 };
    const tgt = [_]u32{ 3, 2, 1, 5, 0, 2, 5, 1 };
    _ = try cpuLoopedTransformerFwdBwdBatched(alloc, mcfg, sched, &w, &inp, &tgt, 2, 4, ex, &g);

    const h: f32 = 1e-3;
    const chk = struct {
        fn run(a: std.mem.Allocator, mc: ModelConfig, sc: []const usize, wt: *CpuModelState, in_t: []const u32, tg_t: []const u32, e: ExtraOpts, param: []f32, grad: []const f32, idx: usize, eps: f32) !void {
            const orig = param[idx];
            param[idx] = orig + eps;
            const lp = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig - eps;
            const lm = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try std.testing.expectApproxEqAbs(fd, grad[idx], 3e-3);
        }
    }.run;
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.tok_emb, g.tok_emb, 1 * 8 + 2, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.tala_w_base, g.tala_w_base, 7, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].w_stage, g.layers[1].w_stage, 5, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].w_kb, g.layers[1].w_kb, 3, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].w_ks, g.layers[1].w_ks, 4, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[2].w_vb, g.layers[2].w_vb, 2, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[2].w_vs, g.layers[2].w_vs, 6, h);
}

test "CPU finite-difference parity: QK-Norm + x0-anchor + value-res Looped-2" {
    const alloc = std.testing.allocator;
    const ex = ExtraOpts{ .qk_norm = true, .x0_anchor = true, .value_res = true };
    const args = TrainArgs{ .layers = 4, .loop_passes = 2, .d_model = 8, .d_ff = 12, .n_heads = 2, .n_kv_heads = 1, .head_dim = 4, .batch = 2, .seq = 4, .vocab = 8, .qk_norm = true, .x0_anchor = true, .value_res = true, .rms_eps = 1e-5 };
    const mcfg = try args.resolveModelConfig();
    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);
    var w = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer w.deinit(alloc);
    var g = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer g.deinit(alloc);
    var s: u64 = 9876;
    const fill = struct {
        fn run(dst: []f32, sc: f32, st: *u64) void {
            for (dst) |*x| x.* = @floatCast((uniform01(st) * 2.0 - 1.0) * @as(f64, sc));
        }
    }.run;
    fill(w.tok_emb, 0.3, &s);
    for (w.layers) |*lp| {
        fill(lp.attn_norm, 0.2, &s);
        for (lp.attn_norm) |*x| x.* += 1.0;
        fill(lp.wq, 0.3, &s);
        fill(lp.wk, 0.3, &s);
        fill(lp.wv, 0.3, &s);
        fill(lp.wo, 0.25, &s);
        fill(lp.mlp_norm, 0.2, &s);
        for (lp.mlp_norm) |*x| x.* += 1.0;
        fill(lp.w_gate, 0.25, &s);
        fill(lp.w_up, 0.25, &s);
        fill(lp.w_down, 0.25, &s);
    }
    @memset(w.alpha_x0, 0.05);
    @memset(w.val_lam, 0.15);
    fill(w.final_norm, 0.2, &s);
    for (w.final_norm) |*x| x.* += 1.0;
    fill(w.lm_head, 0.3, &s);

    const inp = [_]u32{ 1, 3, 2, 1, 4, 0, 2, 5 };
    const tgt = [_]u32{ 3, 2, 1, 5, 0, 2, 5, 1 };
    _ = try cpuLoopedTransformerFwdBwdBatched(alloc, mcfg, sched, &w, &inp, &tgt, 2, 4, ex, &g);

    const h: f32 = 1e-3;
    const chk = struct {
        fn run(a: std.mem.Allocator, mc: ModelConfig, sc: []const usize, wt: *CpuModelState, in_t: []const u32, tg_t: []const u32, e: ExtraOpts, param: []f32, grad: []const f32, idx: usize, eps: f32) !void {
            const orig = param[idx];
            param[idx] = orig + eps;
            const lp = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig - eps;
            const lm = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try std.testing.expectApproxEqAbs(fd, grad[idx], 3e-3);
        }
    }.run;
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.tok_emb, g.tok_emb, 1 * 8 + 3, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[0].wv, g.layers[0].wv, 4, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].wq, g.layers[1].wq, 5, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[2].wk, g.layers[2].wk, 6, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.alpha_x0, g.alpha_x0, 2, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.alpha_x0, g.alpha_x0, 5, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.val_lam, g.val_lam, 1, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.val_lam, g.val_lam, 4, h);
}

test "CPU PolarExpress NorMuon, CautiousWD AdamW, and manifest JSON parsing" {
    const alloc = std.testing.allocator;
    // CautiousWD AdamW: when upd * w <= 0, WD must NOT fire
    var w = [_]f32{ 1.0, -1.0 };
    const grad = [_]f32{ 0.5, 0.5 }; // upd > 0 => w[0]*upd > 0 (decay!), w[1]*upd < 0 (no decay!)
    var m = [_]f32{ 0.0, 0.0 };
    var v = [_]f32{ 0.0, 0.0 };
    cpuAdamwStepEx(&w, &grad, &m, &v, 0.01, 0.9, 0.999, 1e-8, 1.0, true, 1);
    try std.testing.expect(w[0] < 0.985); // decayed AND stepped
    try std.testing.expectApproxEqAbs(@as(f32, -1.01), w[1], 1e-3); // stepped only, NO decay!

    // PolarExpress NorMuon runs cleanly on both wide & tall matrices and matches aspect scaling
    var mw = [_]f32{ 0.1, -0.2, 0.3, -0.1, 0.2, 0.05 };
    const mg = [_]f32{ 0.4, -0.1, 0.2, 0.3, -0.5, 0.1 };
    var mm = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    try cpuNormuonStep(alloc, &mw, &mg, &mm, 3, 2, 0.02, 0.95, 0.01, true, 5, false);
    for (mw) |xv| try std.testing.expect(std.math.isFinite(xv));

    // Manifest JSON parser (both array and object val_domains)
    const sample_json =
        \\{
        \\  "train_shards": ["train/shard_000.bin", "train/shard_001.bin"],
        \\  "val_domains": [
        \\    {"name": "code", "shard": "val/code.bin", "tokens": 65536, "bytes_per_token": 3.4},
        \\    {"name": "math", "shard": "val/math.bin", "tokens": 65536, "bytes_per_token": 2.8}
        \\  ]
        \\}
    ;
    var man = try parseManifestJson(alloc, "/data/tok", sample_json);
    defer man.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 2), man.train_paths.len);
    try std.testing.expectEqual(@as(usize, 2), man.val_domains.len);
    try std.testing.expectEqualStrings("code", man.val_domains[0].name);
    try std.testing.expectApproxEqRel(@as(f64, 3.4), man.val_domains[0].bytes_per_token, 1e-6);
}

test "v3 CLI flags, mutual exclusion, and param/FLOP accounting" {
    const argv = [_][]const u8{
        "--layers", "4", "--loop-passes", "2", "--d-model", "64", "--d-ff", "128",
        "--n-heads", "2", "--n-kv-heads", "1", "--head-dim", "32", "--batch", "2", "--seq", "16", "--vocab", "64",
        "--optimizer", "normuon", "--muon-polarexpress", "1", "--cautious-wd", "1",
        "--tala-res", "1", "--tala-base-dim", "16", "--tala-base-adamw", "1",
        "--shortconv", "1", "--block-attn-res", "1",
    };
    const p = try parseArgs(&argv);
    try std.testing.expect(p.muon_polarexpress and p.tala_res and p.tala_base_adamw and p.shortconv and p.block_attn_res and !p.tala);
    const mc = try p.resolveModelConfig();
    var p_base = p;
    p_base.tala_res = false;
    p_base.shortconv = false;
    p_base.block_attn_res = false;
    const ne_base = activeNonEmbedParams(mc, p_base);
    const ne_v3 = activeNonEmbedParams(mc, p);
    const bar_len = computeBarBoundaries(mc).len;
    const exec_len = mc.effectiveLayers();
    const expected_delta: u64 =
        @as(u64, 64 * 16) +
        @as(u64, exec_len) * (2 * 16 * 32 + 2 * 4 * 64) +
        @as(u64, bar_len) * 64;
    try std.testing.expectEqual(ne_base + expected_delta, ne_v3);
    try std.testing.expectApproxEqRel(
        exactFlopsPerToken(mc, p_base) + 6.0 * @as(f64, @floatFromInt(expected_delta)),
        exactFlopsPerToken(mc, p),
        1e-9,
    );

    // Defaults remain 0 (except tala_base_adamw = true) for EXP-0102 backward compatibility
    const def_args = try parseArgs(&[_][]const u8{});
    try std.testing.expect(!def_args.muon_polarexpress and !def_args.shortconv and !def_args.tala_res and !def_args.block_attn_res and def_args.tala_base_adamw);

    // Mutual exclusion: --tala 1 and --tala-res 1 must fail
    var bad = p;
    bad.tala = true;
    try std.testing.expectError(error.InvalidTalaConfig, bad.resolveModelConfig());
    var bad2 = p;
    bad2.tala_base_dim = 0;
    try std.testing.expectError(error.InvalidTalaConfig, bad2.resolveModelConfig());
}

test "CPU exact 5-step PolarExpress minimax NorMuon (wide and tall)" {
    const alloc = std.testing.allocator;
    inline for ([_][2]usize{ .{ 8, 12 }, .{ 12, 8 } }) |dims| {
        const rows = dims[0];
        const cols = dims[1];
        const n = rows * cols;
        const w0 = try alloc.alloc(f32, n);
        defer alloc.free(w0);
        const w_pe = try alloc.alloc(f32, n);
        defer alloc.free(w_pe);
        const w_ns = try alloc.alloc(f32, n);
        defer alloc.free(w_ns);
        const g = try alloc.alloc(f32, n);
        defer alloc.free(g);
        const m_pe = try alloc.alloc(f32, n);
        defer alloc.free(m_pe);
        const m_ns = try alloc.alloc(f32, n);
        defer alloc.free(m_ns);
        var st: u64 = 31337 + rows;
        for (0..n) |i| {
            w0[i] = @floatCast((uniform01(&st) * 2.0 - 1.0) * 0.2);
            g[i] = @floatCast((uniform01(&st) * 2.0 - 1.0) * 0.5);
            // Inject ill-conditioning via small exponential scale along row index
            if ((i / cols) > 2) g[i] *= 0.05;
        }
        @memcpy(w_pe, w0);
        @memcpy(w_ns, w0);
        @memset(m_pe, 0.0);
        @memset(m_ns, 0.0);

        try cpuNormuonStepEx(alloc, w_pe, g, m_pe, rows, cols, 0.05, 0.95, 0.02, true, 5, true, true);
        try cpuNormuonStepEx(alloc, w_ns, g, m_ns, rows, cols, 0.05, 0.95, 0.02, true, 5, true, false);
        var diff_sq: f64 = 0.0;
        for (0..n) |i| {
            try std.testing.expect(std.math.isFinite(w_pe[i]));
            try std.testing.expect(std.math.isFinite(w_ns[i]));
            const d = @as(f64, w_pe[i]) - @as(f64, w_ns[i]);
            diff_sq += d * d;
        }
        // Minimax schedule must produce a distinct update from constant NS-5
        try std.testing.expect(@sqrt(diff_sq) > 1e-3);
        const cs = cosineSimilarity(w_pe, w_ns);
        try std.testing.expect(std.math.isFinite(cs) and cs < 0.99999);
    }
}

test "CPU ShortConv4 finite-difference, strict batch-boundary and future-token causality" {
    const alloc = std.testing.allocator;
    const b: usize = 2;
    const t_len: usize = 8;
    const d: usize = 6;
    const bt: usize = b * t_len;
    const x = try alloc.alloc(f32, bt * d);
    defer alloc.free(x);
    const x_pert = try alloc.alloc(f32, bt * d);
    defer alloc.free(x_pert);
    const w = try alloc.alloc(f32, 4 * d);
    defer alloc.free(w);
    const dy = try alloc.alloc(f32, bt * d);
    defer alloc.free(dy);
    const y = try alloc.alloc(f32, bt * d);
    defer alloc.free(y);
    const y_pert = try alloc.alloc(f32, bt * d);
    defer alloc.free(y_pert);
    const dx = try alloc.alloc(f32, bt * d);
    defer alloc.free(dx);
    const dw = try alloc.alloc(f32, 4 * d);
    defer alloc.free(dw);
    var st: u64 = 5511;
    for (x) |*v| v.* = @floatCast((uniform01(&st) * 2.0 - 1.0) * 0.6);
    for (w) |*v| v.* = @floatCast((uniform01(&st) * 2.0 - 1.0) * 0.3);
    for (dy) |*v| v.* = @floatCast((uniform01(&st) * 2.0 - 1.0) * 0.5);

    cpuShortConv4FwdBatched(x, w, y, b, t_len, d);
    cpuShortConv4BwdBatched(x, w, dy, dx, dw, b, t_len, d, false);

    // 1. Strict zero cross-batch leakage: perturb ALL tokens of batch 0, batch 1 must be bit-exact unchanged!
    @memcpy(x_pert, x);
    for (0..(t_len * d)) |i| x_pert[i] += 3.7;
    cpuShortConv4FwdBatched(x_pert, w, y_pert, b, t_len, d);
    for ((t_len * d)..(bt * d)) |i| {
        try std.testing.expectEqual(y[i], y_pert[i]);
    }

    // 2. Strict zero future-token leakage: perturb token t=4 in batch 1, tokens t=0..3 in batch 1 must be unchanged!
    @memcpy(x_pert, x);
    for (0..d) |c| x_pert[(t_len + 4) * d + c] -= 5.2;
    cpuShortConv4FwdBatched(x_pert, w, y_pert, b, t_len, d);
    for (0..4) |t| {
        for (0..d) |c| {
            const idx = (t_len + t) * d + c;
            try std.testing.expectEqual(y[idx], y_pert[idx]);
        }
    }

    // 3. Zero-weight Step-0 identity check
    const w_zero = try alloc.alloc(f32, 4 * d);
    defer alloc.free(w_zero);
    @memset(w_zero, 0.0);
    cpuShortConv4FwdBatched(x, w_zero, y_pert, b, t_len, d);
    for (0..(bt * d)) |i| try std.testing.expectEqual(x[i], y_pert[i]);

    // 4. Exact finite-difference check across ALL x and ALL w!
    const eps: f32 = 1e-3;
    const obj = struct {
        fn eval(x_in: []const f32, w_in: []const f32, dy_in: []const f32, y_buf: []f32, bs: usize, tl: usize, dm: usize) f64 {
            cpuShortConv4FwdBatched(x_in, w_in, y_buf, bs, tl, dm);
            var s: f64 = 0.0;
            for (y_buf, dy_in) |yv, dv| s += @as(f64, yv) * @as(f64, dv);
            return s;
        }
    }.eval;
    for (0..(bt * d)) |i| {
        const orig = x[i];
        x[i] = orig + eps;
        const lp = obj(x, w, dy, y_pert, b, t_len, d);
        x[i] = orig - eps;
        const lm = obj(x, w, dy, y_pert, b, t_len, d);
        x[i] = orig;
        const fd: f32 = @floatCast((lp - lm) / (2.0 * @as(f64, eps)));
        try std.testing.expectApproxEqAbs(fd, dx[i], 2e-3);
    }
    for (0..(4 * d)) |i| {
        const orig = w[i];
        w[i] = orig + eps;
        const lp = obj(x, w, dy, y_pert, b, t_len, d);
        w[i] = orig - eps;
        const lm = obj(x, w, dy, y_pert, b, t_len, d);
        w[i] = orig;
        const fd: f32 = @floatCast((lp - lm) / (2.0 * @as(f64, eps)));
        try std.testing.expectApproxEqAbs(fd, dw[i], 2e-3);
    }
}

test "CPU finite-difference parity: Full-Rank Additive TALA-Res Looped-2" {
    const alloc = std.testing.allocator;
    const ex = ExtraOpts{ .tala_res = true, .tala_base_dim = 6 };
    const args = TrainArgs{ .layers = 4, .loop_passes = 2, .d_model = 8, .d_ff = 12, .n_heads = 2, .n_kv_heads = 1, .head_dim = 4, .batch = 2, .seq = 4, .vocab = 8, .tala_res = true, .tala_base_dim = 6, .rms_eps = 1e-5 };
    const mcfg = try args.resolveModelConfig();
    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);
    var w = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer w.deinit(alloc);
    var g = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer g.deinit(alloc);
    var s: u64 = 6161;
    const fill = struct {
        fn run(dst: []f32, sc: f32, st: *u64) void {
            for (dst) |*x| x.* = @floatCast((uniform01(st) * 2.0 - 1.0) * @as(f64, sc));
        }
    }.run;
    fill(w.tok_emb, 0.25, &s);
    fill(w.tala_w_base, 0.25, &s);
    for (w.layers) |*lp| {
        fill(lp.attn_norm, 0.2, &s);
        for (lp.attn_norm) |*x| x.* += 1.0;
        fill(lp.wq, 0.25, &s);
        fill(lp.wk, 0.25, &s);
        fill(lp.wv, 0.25, &s);
        fill(lp.w_kb, 0.2, &s);
        fill(lp.w_vb, 0.2, &s);
        fill(lp.wo, 0.2, &s);
        fill(lp.mlp_norm, 0.2, &s);
        for (lp.mlp_norm) |*x| x.* += 1.0;
        fill(lp.w_gate, 0.25, &s);
        fill(lp.w_up, 0.25, &s);
        fill(lp.w_down, 0.2, &s);
    }
    fill(w.final_norm, 0.2, &s);
    for (w.final_norm) |*x| x.* += 1.0;
    fill(w.lm_head, 0.25, &s);

    const inp = [_]u32{ 1, 3, 2, 1, 4, 0, 2, 5 };
    const tgt = [_]u32{ 3, 2, 1, 5, 0, 2, 5, 1 };
    _ = try cpuLoopedTransformerFwdBwdBatched(alloc, mcfg, sched, &w, &inp, &tgt, 2, 4, ex, &g);

    const h: f32 = 1e-3;
    const chk = struct {
        fn run(a: std.mem.Allocator, mc: ModelConfig, sc: []const usize, wt: *CpuModelState, in_t: []const u32, tg_t: []const u32, e: ExtraOpts, param: []f32, grad: []const f32, idx: usize, eps: f32) !void {
            const orig = param[idx];
            param[idx] = orig + eps;
            const lp = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig - eps;
            const lm = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try std.testing.expectApproxEqAbs(fd, grad[idx], 3e-3);
        }
    }.run;
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.tok_emb, g.tok_emb, 1 * 8 + 2, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.tala_w_base, g.tala_w_base, 7, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].wk, g.layers[1].wk, 5, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].wv, g.layers[1].wv, 9, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].w_kb, g.layers[1].w_kb, 3, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[2].w_vb, g.layers[2].w_vb, 2, h);
}

test "CPU finite-difference parity: BlockAttnRes Looped-2" {
    const alloc = std.testing.allocator;
    const ex = ExtraOpts{ .block_attn_res = true };
    const args = TrainArgs{ .layers = 4, .loop_passes = 2, .d_model = 8, .d_ff = 12, .n_heads = 2, .n_kv_heads = 1, .head_dim = 4, .batch = 2, .seq = 4, .vocab = 8, .block_attn_res = true, .rms_eps = 1e-5 };
    const mcfg = try args.resolveModelConfig();
    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);
    var w = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer w.deinit(alloc);
    var g = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer g.deinit(alloc);
    var s: u64 = 7272;
    const fill = struct {
        fn run(dst: []f32, sc: f32, st: *u64) void {
            for (dst) |*x| x.* = @floatCast((uniform01(st) * 2.0 - 1.0) * @as(f64, sc));
        }
    }.run;
    fill(w.tok_emb, 0.3, &s);
    // Start with zero w_q[0] (Step-0 init) to verify gradient flows even at zero-init, and non-zero w_q[1..]
    for (w.bar_w_q, 0..) |bp, bi| {
        if (bi == 0) {
            @memset(bp, 0.0);
        } else {
            fill(bp, 0.3, &s);
        }
    }
    for (w.layers) |*lp| {
        fill(lp.attn_norm, 0.2, &s);
        for (lp.attn_norm) |*x| x.* += 1.0;
        fill(lp.wq, 0.3, &s);
        fill(lp.wk, 0.3, &s);
        fill(lp.wv, 0.3, &s);
        fill(lp.wo, 0.25, &s);
        fill(lp.mlp_norm, 0.2, &s);
        for (lp.mlp_norm) |*x| x.* += 1.0;
        fill(lp.w_gate, 0.25, &s);
        fill(lp.w_up, 0.25, &s);
        fill(lp.w_down, 0.25, &s);
    }
    fill(w.final_norm, 0.2, &s);
    for (w.final_norm) |*x| x.* += 1.0;
    fill(w.lm_head, 0.3, &s);

    const inp = [_]u32{ 1, 3, 2, 1, 4, 0, 2, 5 };
    const tgt = [_]u32{ 3, 2, 1, 5, 0, 2, 5, 1 };
    _ = try cpuLoopedTransformerFwdBwdBatched(alloc, mcfg, sched, &w, &inp, &tgt, 2, 4, ex, &g);
    try std.testing.expect(w.bar_w_q.len >= 3);
    var wq0_sq: f64 = 0.0;
    for (g.bar_w_q[0]) |gv| wq0_sq += @as(f64, gv) * @as(f64, gv);
    try std.testing.expect(@sqrt(wq0_sq) > 1e-4);

    const h: f32 = 1e-3;
    const chk = struct {
        fn run(a: std.mem.Allocator, mc: ModelConfig, sc: []const usize, wt: *CpuModelState, in_t: []const u32, tg_t: []const u32, e: ExtraOpts, param: []f32, grad: []const f32, idx: usize, eps: f32) !void {
            const orig = param[idx];
            param[idx] = orig + eps;
            const lp = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig - eps;
            const lm = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try std.testing.expectApproxEqAbs(fd, grad[idx], 3e-3);
        }
    }.run;
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.bar_w_q[0], g.bar_w_q[0], 3, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.bar_w_q[1], g.bar_w_q[1], 5, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.bar_w_q[2], g.bar_w_q[2], 2, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.tok_emb, g.tok_emb, 1 * 8 + 4, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[0].wo, g.layers[0].wo, 7, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].w_down, g.layers[1].w_down, 6, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[3].wq, g.layers[3].wq, 4, h);
}

test "CPU finite-difference parity: combined v3 stack Looped-2" {
    const alloc = std.testing.allocator;
    const ex = ExtraOpts{
        .tala_res = true,
        .tala_base_dim = 6,
        .shortconv = true,
        .block_attn_res = true,
        .qk_norm = true,
        .x0_anchor = true,
        .value_res = true,
    };
    const args = TrainArgs{
        .layers = 4, .loop_passes = 2, .d_model = 8, .d_ff = 12, .n_heads = 2, .n_kv_heads = 1, .head_dim = 4,
        .batch = 2, .seq = 4, .vocab = 8,
        .tala_res = true, .tala_base_dim = 6, .shortconv = true, .block_attn_res = true,
        .qk_norm = true, .x0_anchor = true, .value_res = true, .rms_eps = 1e-5,
    };
    const mcfg = try args.resolveModelConfig();
    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);
    var w = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer w.deinit(alloc);
    var g = try CpuModelState.allocInit(alloc, mcfg, ex);
    defer g.deinit(alloc);
    var s: u64 = 8383;
    const fill = struct {
        fn run(dst: []f32, sc: f32, st: *u64) void {
            for (dst) |*x| x.* = @floatCast((uniform01(st) * 2.0 - 1.0) * @as(f64, sc));
        }
    }.run;
    fill(w.tok_emb, 0.25, &s);
    fill(w.tala_w_base, 0.25, &s);
    for (w.bar_w_q) |bp| fill(bp, 0.25, &s);
    for (w.layers) |*lp| {
        fill(lp.attn_norm, 0.2, &s);
        for (lp.attn_norm) |*x| x.* += 1.0;
        fill(lp.sc_attn_w, 0.15, &s);
        fill(lp.wq, 0.25, &s);
        fill(lp.wk, 0.25, &s);
        fill(lp.wv, 0.25, &s);
        fill(lp.w_kb, 0.2, &s);
        fill(lp.w_vb, 0.2, &s);
        fill(lp.wo, 0.2, &s);
        fill(lp.mlp_norm, 0.2, &s);
        for (lp.mlp_norm) |*x| x.* += 1.0;
        fill(lp.sc_mlp_w, 0.15, &s);
        fill(lp.w_gate, 0.25, &s);
        fill(lp.w_up, 0.25, &s);
        fill(lp.w_down, 0.2, &s);
    }
    @memset(w.alpha_x0, 0.05);
    @memset(w.val_lam, 0.15);
    fill(w.final_norm, 0.2, &s);
    for (w.final_norm) |*x| x.* += 1.0;
    fill(w.lm_head, 0.25, &s);

    const inp = [_]u32{ 1, 3, 2, 1, 4, 0, 2, 5 };
    const tgt = [_]u32{ 3, 2, 1, 5, 0, 2, 5, 1 };
    _ = try cpuLoopedTransformerFwdBwdBatched(alloc, mcfg, sched, &w, &inp, &tgt, 2, 4, ex, &g);

    const h: f32 = 1e-3;
    const chk = struct {
        fn run(a: std.mem.Allocator, mc: ModelConfig, sc: []const usize, wt: *CpuModelState, in_t: []const u32, tg_t: []const u32, e: ExtraOpts, param: []f32, grad: []const f32, idx: usize, eps: f32) !void {
            const orig = param[idx];
            param[idx] = orig + eps;
            const lp = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig - eps;
            const lm = try cpuLoopedTransformerFwdBwdBatched(a, mc, sc, wt, in_t, tg_t, 2, 4, e, null);
            param[idx] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            try std.testing.expectApproxEqAbs(fd, grad[idx], 3e-3);
        }
    }.run;
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.tok_emb, g.tok_emb, 1 * 8 + 1, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.tala_w_base, g.tala_w_base, 11, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.bar_w_q[1], g.bar_w_q[1], 4, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].sc_attn_w, g.layers[1].sc_attn_w, 10, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[2].sc_mlp_w, g.layers[2].sc_mlp_w, 19, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].wk, g.layers[1].wk, 3, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[1].w_kb, g.layers[1].w_kb, 7, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.layers[2].w_vb, g.layers[2].w_vb, 5, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.alpha_x0, g.alpha_x0, 2, h);
    try chk(alloc, mcfg, sched, &w, &inp, &tgt, ex, w.val_lam, g.val_lam, 3, h);
}

test "v4 exact 110-core peak_tflops physics and CLI flags" {
    try std.testing.expectApproxEqAbs(@as(f64, 608.256), blackholePeakTflopsForGrid(11, 10, .lofi, 1350), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 304.128), blackholePeakTflopsForGrid(11, 10, .hifi2, 1350), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 202.7025), blackholePeakTflopsForGrid(11, 10, .hifi3, 1350), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 152.064), blackholePeakTflopsForGrid(11, 10, .hifi4, 1350), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 304.128), blackholePeakTflops(.bfp8, 1350), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 608.256), blackholePeakTflops(.bfp4, 1350), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 152.064), blackholePeakTflops(.bf16, 1350), 1e-3);

    const def = try parseArgs(&[_][]const u8{});
    try std.testing.expectEqual(MathFidelityArg.auto, def.math_fidelity);
    try std.testing.expectEqual(AttnDTypeArg.auto, def.attn_dtype);
    try std.testing.expect(def.fuse_proj);
    try std.testing.expect(def.trace);
    try std.testing.expect(!def.profile_step);

    const argv = [_][]const u8{
        "--dtype", "bfp8", "--math-fidelity", "lofi", "--attn-dtype", "bfp8",
        "--fuse-proj", "0", "--trace", "0", "--profile-step", "1",
    };
    const p = try parseArgs(&argv);
    try std.testing.expectEqual(tt.MathFidelity.lofi, p.math_fidelity.resolve(p.dtype));
    try std.testing.expectEqual(tt.DType.bfp8_b, p.attn_dtype.resolve(p.dtype));
    try std.testing.expect(!p.fuse_proj);
    try std.testing.expect(!p.trace);
    try std.testing.expect(p.profile_step);
}
