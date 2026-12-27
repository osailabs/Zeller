//! Standalone Zero-Python Tenstorrent Blackhole (p150a) Transformer Trainer in Pure Zig 0.14.1.
//!
//! Drives a full multi-layer GQA Causal Self-Attention + RMSNorm + (Soft)SwiGLU Residual Transformer
//! training loop directly against `libosai_tt.so` (`src/hal/tt.zig`):
//!   embed_fwd -> L x (rmsnorm -> Q/K/V -> gqa_causal_attn -> O -> res -> rmsnorm -> gate/up/swiglu/down -> res)
//!   -> final_norm -> lm_head -> exact FP32 softcap cross-entropy -> full backward -> on-device AdamW.
//!
//! Links ZERO Python (`ldd` shows no `libpython`). Supports both `bf16` (`HiFi4`) and mixed-precision
//! `bfp8` (`BFP8_B` `HiFi2` GEMMs with `F32` master weights + `F32` AdamW moments), optional live
//! backward parity checks (`--parity-check`), and atomic `.safetensors` checkpoint export (`--save-ckpt`).

const std = @import("std");
const tt = @import("tt_hal");
const cfg_mod = @import("config");
const stw = @import("safetensors_writer");

const ModelConfig = cfg_mod.ModelConfig;

pub const TrainDType = enum {
    bf16,
    bfp8,

    pub fn parse(s: []const u8) !TrainDType {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "bfp8") or std.mem.eql(u8, s, "bfp8_b")) return .bfp8;
        return error.InvalidDType;
    }

    pub fn asStr(self: TrainDType) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .bfp8 => "bfp8",
        };
    }

    pub fn ttDType(self: TrainDType) tt.DType {
        return switch (self) {
            .bf16 => .bf16,
            .bfp8 => .bfp8_b,
        };
    }

    pub fn fidelity(self: TrainDType) tt.MathFidelity {
        return switch (self) {
            .bf16 => .hifi4,
            .bfp8 => .hifi2,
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
    seq: usize = 256,
    vocab: usize = 1024,
    steps: usize = 30,
    warmup_steps: usize = 0,
    grad_clip: f32 = 0.0,
    dtype: TrainDType = .bf16,
    lr: f32 = 1e-3,
    wd: f32 = 0.01,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    rms_eps: f32 = 1e-6,
    rope_theta: f32 = 10000.0,
    softcap: f32 = 30.0,
    use_soft_swiglu: bool = true,
    seed: u64 = 42,
    device_id: c_int = 0,
    data_bin: ?[]const u8 = null,
    save_ckpt: ?[]const u8 = null,
    parity_check: bool = false,
    log_steps: bool = false,

    pub fn resolveModelConfig(self: TrainArgs) !ModelConfig {
        if (self.layers == 0 or self.d_model == 0 or self.d_ff == 0 or self.seq == 0 or self.vocab == 0) {
            return error.InvalidConfig;
        }
        if (self.loop_passes < 1 or self.loop_passes > 3) {
            return error.InvalidLoopPasses;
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
        } else if (std.mem.eql(u8, flag, "--seq")) {
            args.seq = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--vocab")) {
            args.vocab = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--steps")) {
            args.steps = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--warmup-steps")) {
            args.warmup_steps = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, flag, "--grad-clip")) {
            args.grad_clip = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--dtype") or std.mem.eql(u8, flag, "--precision")) {
            args.dtype = try TrainDType.parse(val);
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
        } else if (std.mem.eql(u8, flag, "--rms-eps")) {
            args.rms_eps = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--rope-theta")) {
            args.rope_theta = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--softcap")) {
            args.softcap = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--use-soft-swiglu")) {
            const v = try std.fmt.parseInt(u8, val, 10);
            args.use_soft_swiglu = (v != 0);
        } else if (std.mem.eql(u8, flag, "--seed")) {
            args.seed = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, flag, "--device")) {
            args.device_id = try std.fmt.parseInt(c_int, val, 10);
        } else if (std.mem.eql(u8, flag, "--data-bin")) {
            args.data_bin = val;
        } else if (std.mem.eql(u8, flag, "--save-ckpt")) {
            args.save_ckpt = val;
        } else {
            return error.UnknownFlag;
        }
    }
    return args;
}

// ============================================================================
// Pure-Zig Numeric Helpers (BF16 <-> F32, PRNG, Metrics)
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
        const v: f32 = @floatCast((u * 2.0 - 1.0) * @as(f64, scale));
        dst.* = f32ToBf16Rn(v);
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

/// Linear warmup followed by cosine decay down to `0.1 * base_lr`.
pub fn computeLr(base_lr: f32, step_idx: usize, total_steps: usize, warmup_steps: usize) f32 {
    if (total_steps <= 1) return base_lr;
    if (warmup_steps > 0 and step_idx < warmup_steps) {
        const frac = @as(f64, @floatFromInt(step_idx + 1)) / @as(f64, @floatFromInt(warmup_steps));
        return @floatCast(@as(f64, base_lr) * frac);
    }
    const min_lr = @as(f64, base_lr) * 0.1;
    const decay_start = warmup_steps;
    if (total_steps <= decay_start + 1) return base_lr;
    const progress = @as(f64, @floatFromInt(step_idx - decay_start)) /
        @as(f64, @floatFromInt(total_steps - decay_start - 1));
    const clamped = @min(@as(f64, 1.0), @max(@as(f64, 0.0), progress));
    const cos_w = 0.5 * (1.0 + @cos(std.math.pi * clamped));
    return @floatCast(min_lr + (base_lr - min_lr) * cos_w);
}

/// Unrolled virtual-layer schedule: prologue [0..core_start), core [core_start..core_end) x n_passes, epilogue [core_end..n_layers).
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

/// Pure-Zig streaming reader over raw little-endian uint32 `.bin` token shards.
/// Deterministic wrap-around cursor yielding contiguous `(input[t], target[t+1])` windows.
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
        return .{
            .file = file,
            .n_tokens = n_tokens,
            .cursor = 0,
            .raw_buf = raw_buf,
        };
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
};

/// Deterministic structured synthetic token batch (motif repetition over the full vocab).
/// Random initial weights yield CE loss ~ ln(vocab); a causal Transformer learns the
/// repeating token grammar cleanly in < 30 steps.
pub fn buildSyntheticTokens(inputs: []u32, targets: []u32, vocab: usize, seed: u64) void {
    std.debug.assert(inputs.len == targets.len);
    const motif_len: usize = @min(@as(usize, 16), @max(@as(usize, 4), inputs.len));
    var s = seed ^ 0x51a7_c0de_1234_5678;
    var motif: [16]u32 = undefined;
    for (0..motif_len) |i| {
        motif[i] = @intCast(splitmix64(&s) % vocab);
    }
    for (0..inputs.len) |i| {
        inputs[i] = motif[i % motif_len];
        targets[i] = motif[(i + 1) % motif_len];
    }
}

// ============================================================================
// Pure-Zig CPU FP32 Reference Implementations (Parity & Unit Tests)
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
            const w_v: f64 = w[c];
            dw[c] += @floatCast(dy_v * x_hat);
            proj_sum += (dy_v * w_v) * x_hat;
        }
        const proj = proj_sum / df;
        for (0..d) |c| {
            const x_hat = @as(f64, x[row + c]) * inv;
            const dy_w = @as(f64, dy[row + c]) * @as(f64, w[c]);
            dx[row + c] = @floatCast(inv * (dy_w - x_hat * proj));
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
        for (0..d_model) |c| {
            dweight[dst_off + c] += dy[src_off + c];
        }
    }
}

pub fn cpuApplyRopeHalfSplitInplace(x: []f32, t_len: usize, n_heads: usize, head_dim: usize, rope_theta: f32) void {
    cpuApplyRopeHalfSplitImpl(x, t_len, n_heads, head_dim, rope_theta, false);
}

pub fn cpuApplyRopeHalfSplitBwdInplace(dx: []f32, t_len: usize, n_heads: usize, head_dim: usize, rope_theta: f32) void {
    cpuApplyRopeHalfSplitImpl(dx, t_len, n_heads, head_dim, rope_theta, true);
}

fn cpuApplyRopeHalfSplitImpl(
    x: []f32,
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
    for (0..t_len) |pos| {
        const pf: f64 = @floatFromInt(pos);
        for (0..half) |d| {
            const inv_freq = std.math.pow(f64, @as(f64, rope_theta), @as(f64, @floatFromInt(d)) * inv_dh);
            const ang = pf * inv_freq;
            const c = @cos(ang);
            const s = sign * @sin(ang);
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
    const q_dim = n_heads * dh;
    const kv_dim = n_kv_heads * dh;
    const groups = n_heads / n_kv_heads;
    const scores = try alloc.alloc(f64, t_len);
    defer alloc.free(scores);

    for (0..n_heads) |h| {
        const hkv = h / groups;
        const p_head = h * t_len * t_len;
        for (0..t_len) |i| {
            var mx: f64 = -1e300;
            for (0..(i + 1)) |j| {
                var dot: f64 = 0.0;
                for (0..dh) |d| {
                    dot += @as(f64, q[i * q_dim + h * dh + d]) * @as(f64, k[j * kv_dim + hkv * dh + d]);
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
                    acc += @as(f64, probs[p_head + i * t_len + j]) * @as(f64, v[j * kv_dim + hkv * dh + d]);
                }
                out[i * q_dim + h * dh + d] = @floatCast(acc);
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
    @memset(dq, 0.0);
    @memset(dk, 0.0);
    @memset(dv, 0.0);
    const q_dim = n_heads * dh;
    const kv_dim = n_kv_heads * dh;
    const groups = n_heads / n_kv_heads;
    const dp_row = try alloc.alloc(f64, t_len);
    defer alloc.free(dp_row);

    for (0..n_heads) |h| {
        const hkv = h / groups;
        const p_head = h * t_len * t_len;
        for (0..t_len) |i| {
            var row_dot: f64 = 0.0;
            for (0..(i + 1)) |j| {
                var dp: f64 = 0.0;
                for (0..dh) |d| {
                    dp += @as(f64, dout[i * q_dim + h * dh + d]) * @as(f64, v[j * kv_dim + hkv * dh + d]);
                    dv[j * kv_dim + hkv * dh + d] += @floatCast(@as(f64, probs[p_head + i * t_len + j]) * @as(f64, dout[i * q_dim + h * dh + d]));
                }
                dp_row[j] = dp;
                row_dot += dp * @as(f64, probs[p_head + i * t_len + j]);
            }
            for (0..(i + 1)) |j| {
                const ds = @as(f64, probs[p_head + i * t_len + j]) * (dp_row[j] - row_dot) * @as(f64, scale);
                for (0..dh) |d| {
                    dq[i * q_dim + h * dh + d] += @floatCast(ds * @as(f64, k[j * kv_dim + hkv * dh + d]));
                    dk[j * kv_dim + hkv * dh + d] += @floatCast(ds * @as(f64, q[i * q_dim + h * dh + d]));
                }
            }
        }
    }
}

// ============================================================================
// Pure-Zig CPU FP32 Looped Transformer Reference (Finite-Diff & Live Parity)
// ============================================================================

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

const CpuLayerBufs = struct {
    attn_norm: []f32,
    wq: []f32,
    wk: []f32,
    wv: []f32,
    wo: []f32,
    mlp_norm: []f32,
    w_gate: []f32,
    w_up: []f32,
    w_down: []f32,

    fn allocInit(alloc: std.mem.Allocator, d: usize, q_dim: usize, kv_dim: usize, ff: usize) !CpuLayerBufs {
        return .{
            .attn_norm = try alloc.alloc(f32, d),
            .wq = try alloc.alloc(f32, d * q_dim),
            .wk = try alloc.alloc(f32, d * kv_dim),
            .wv = try alloc.alloc(f32, d * kv_dim),
            .wo = try alloc.alloc(f32, q_dim * d),
            .mlp_norm = try alloc.alloc(f32, d),
            .w_gate = try alloc.alloc(f32, d * ff),
            .w_up = try alloc.alloc(f32, d * ff),
            .w_down = try alloc.alloc(f32, ff * d),
        };
    }

    fn zero(self: *CpuLayerBufs) void {
        @memset(self.attn_norm, 0.0);
        @memset(self.wq, 0.0);
        @memset(self.wk, 0.0);
        @memset(self.wv, 0.0);
        @memset(self.wo, 0.0);
        @memset(self.mlp_norm, 0.0);
        @memset(self.w_gate, 0.0);
        @memset(self.w_up, 0.0);
        @memset(self.w_down, 0.0);
    }

    fn deinit(self: *CpuLayerBufs, alloc: std.mem.Allocator) void {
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

const CpuLayerActs = struct {
    layer_in: []f32,
    xn1: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn_out: []f32,
    probs: []f32,
    o_proj: []f32,
    h: []f32,
    xn2: []f32,
    gate: []f32,
    up: []f32,
    act: []f32,
    down: []f32,
    layer_out: []f32,

    fn allocInit(alloc: std.mem.Allocator, t_len: usize, d: usize, q_dim: usize, kv_dim: usize, ff: usize, n_heads: usize) !CpuLayerActs {
        return .{
            .layer_in = try alloc.alloc(f32, t_len * d),
            .xn1 = try alloc.alloc(f32, t_len * d),
            .q = try alloc.alloc(f32, t_len * q_dim),
            .k = try alloc.alloc(f32, t_len * kv_dim),
            .v = try alloc.alloc(f32, t_len * kv_dim),
            .attn_out = try alloc.alloc(f32, t_len * q_dim),
            .probs = try alloc.alloc(f32, n_heads * t_len * t_len),
            .o_proj = try alloc.alloc(f32, t_len * d),
            .h = try alloc.alloc(f32, t_len * d),
            .xn2 = try alloc.alloc(f32, t_len * d),
            .gate = try alloc.alloc(f32, t_len * ff),
            .up = try alloc.alloc(f32, t_len * ff),
            .act = try alloc.alloc(f32, t_len * ff),
            .down = try alloc.alloc(f32, t_len * d),
            .layer_out = try alloc.alloc(f32, t_len * d),
        };
    }

    fn deinit(self: *CpuLayerActs, alloc: std.mem.Allocator) void {
        alloc.free(self.layer_in);
        alloc.free(self.xn1);
        alloc.free(self.q);
        alloc.free(self.k);
        alloc.free(self.v);
        alloc.free(self.attn_out);
        alloc.free(self.probs);
        alloc.free(self.o_proj);
        alloc.free(self.h);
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
    layers: []CpuLayerBufs,
    final_norm: []f32,
    lm_head: []f32,

    fn allocInit(alloc: std.mem.Allocator, mcfg: ModelConfig) !CpuModelState {
        const d = mcfg.d_model;
        const v = mcfg.vocab_size;
        const q_dim = mcfg.qDim();
        const kv_dim = mcfg.kvDim();
        const tok_emb = try alloc.alloc(f32, v * d);
        errdefer alloc.free(tok_emb);
        const layers = try alloc.alloc(CpuLayerBufs, mcfg.n_layers);
        errdefer alloc.free(layers);
        var inited: usize = 0;
        errdefer for (layers[0..inited]) |*lp| lp.deinit(alloc);
        for (0..mcfg.n_layers) |l| {
            layers[l] = try CpuLayerBufs.allocInit(alloc, d, q_dim, kv_dim, mcfg.d_ff);
            inited += 1;
        }
        const final_norm = try alloc.alloc(f32, d);
        errdefer alloc.free(final_norm);
        const lm_head = try alloc.alloc(f32, d * v);
        return .{ .tok_emb = tok_emb, .layers = layers, .final_norm = final_norm, .lm_head = lm_head };
    }

    fn zero(self: *CpuModelState) void {
        @memset(self.tok_emb, 0.0);
        for (self.layers) |*lp| lp.zero();
        @memset(self.final_norm, 0.0);
        @memset(self.lm_head, 0.0);
    }

    fn deinit(self: *CpuModelState, alloc: std.mem.Allocator) void {
        alloc.free(self.tok_emb);
        for (self.layers) |*lp| lp.deinit(alloc);
        alloc.free(self.layers);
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
    acts: []CpuLayerActs,
    x_final: []f32,
    logits: []f32,
) !void {
    const t_len = inputs.len;
    const d = mcfg.d_model;
    const ff = mcfg.d_ff;
    const v = mcfg.vocab_size;
    const q_dim = mcfg.qDim();
    const kv_dim = mcfg.kvDim();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(mcfg.head_dim)));
    const exec_len = exec_sched.len;

    cpuEmbedFwd(weights.tok_emb, inputs, acts[0].layer_in, d);
    for (exec_sched, 0..) |l, s| {
        const lp = &weights.layers[l];
        const la = &acts[s];
        const next_in = if (s + 1 < exec_len) acts[s + 1].layer_in else la.layer_out;

        cpuRmsNormFwd(la.layer_in, lp.attn_norm, la.xn1, t_len, d, mcfg.rms_eps);
        cpuMatmul(la.xn1, lp.wq, la.q, t_len, d, q_dim, false, false, false);
        cpuMatmul(la.xn1, lp.wk, la.k, t_len, d, kv_dim, false, false, false);
        cpuMatmul(la.xn1, lp.wv, la.v, t_len, d, kv_dim, false, false, false);
        cpuApplyRopeHalfSplitInplace(la.q, t_len, mcfg.n_heads, mcfg.head_dim, mcfg.rope_theta);
        cpuApplyRopeHalfSplitInplace(la.k, t_len, mcfg.n_kv_heads, mcfg.head_dim, mcfg.rope_theta);
        try cpuGqaCausalFwd(alloc, la.q, la.k, la.v, la.attn_out, la.probs, t_len, mcfg.n_heads, mcfg.n_kv_heads, mcfg.head_dim, scale);
        cpuMatmul(la.attn_out, lp.wo, la.o_proj, t_len, q_dim, d, false, false, false);
        for (0..(t_len * d)) |i| la.h[i] = la.layer_in[i] + la.o_proj[i];

        cpuRmsNormFwd(la.h, lp.mlp_norm, la.xn2, t_len, d, mcfg.rms_eps);
        cpuMatmul(la.xn2, lp.w_gate, la.gate, t_len, d, ff, false, false, false);
        cpuMatmul(la.xn2, lp.w_up, la.up, t_len, d, ff, false, false, false);
        cpuSwiGluFwd(la.gate, la.up, la.act, mcfg.use_soft_swiglu);
        cpuMatmul(la.act, lp.w_down, la.down, t_len, ff, d, false, false, false);
        for (0..(t_len * d)) |i| next_in[i] = la.h[i] + la.down[i];
    }
    const last_out = acts[exec_len - 1].layer_out;
    cpuRmsNormFwd(last_out, weights.final_norm, x_final, t_len, d, mcfg.rms_eps);
    cpuMatmul(x_final, weights.lm_head, logits, t_len, d, v, false, false, false);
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

    const acts = try alloc.alloc(CpuLayerActs, exec_len);
    var inited: usize = 0;
    defer {
        for (acts[0..inited]) |*la| la.deinit(alloc);
        alloc.free(acts);
    }
    for (0..exec_len) |s| {
        acts[s] = try CpuLayerActs.allocInit(alloc, t_len, d, q_dim, kv_dim, ff, mcfg.n_heads);
        inited += 1;
    }

    const x_final = try alloc.alloc(f32, t_len * d);
    defer alloc.free(x_final);
    const logits = try alloc.alloc(f32, t_len * v);
    defer alloc.free(logits);

    try cpuForwardIntoActs(alloc, mcfg, exec_sched, weights, inputs, acts, x_final, logits);
    const last_row = logits[(t_len - 1) * v .. t_len * v];
    if (mcfg.logit_softcap > 0.0) {
        const cap: f64 = mcfg.logit_softcap;
        const inv_cap: f64 = 1.0 / cap;
        for (last_row, out_last_logits) |lv, *ov| {
            ov.* = @floatCast(cap * std.math.tanh(@as(f64, lv) * inv_cap));
        }
    } else {
        @memcpy(out_last_logits, last_row);
    }
}

fn cpuLoopedTransformerFwdBwd(
    alloc: std.mem.Allocator,
    mcfg: ModelConfig,
    exec_sched: []const usize,
    weights: *const CpuModelState,
    inputs: []const u32,
    targets: []const u32,
    grads_opt: ?*CpuModelState,
) !f32 {
    const t_len = inputs.len;
    const d = mcfg.d_model;
    const ff = mcfg.d_ff;
    const v = mcfg.vocab_size;
    const q_dim = mcfg.qDim();
    const kv_dim = mcfg.kvDim();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(mcfg.head_dim)));
    const exec_len = exec_sched.len;

    const acts = try alloc.alloc(CpuLayerActs, exec_len);
    var inited: usize = 0;
    defer {
        for (acts[0..inited]) |*la| la.deinit(alloc);
        alloc.free(acts);
    }
    for (0..exec_len) |s| {
        acts[s] = try CpuLayerActs.allocInit(alloc, t_len, d, q_dim, kv_dim, ff, mcfg.n_heads);
        inited += 1;
    }

    const x_final = try alloc.alloc(f32, t_len * d);
    defer alloc.free(x_final);
    const logits = try alloc.alloc(f32, t_len * v);
    defer alloc.free(logits);
    const dlogits = try alloc.alloc(f32, t_len * v);
    defer alloc.free(dlogits);

    // Forward (exact half-split RoPE applied to Q/K before causal GQA attention)
    try cpuForwardIntoActs(alloc, mcfg, exec_sched, weights, inputs, acts, x_final, logits);
    const last_out = acts[exec_len - 1].layer_out;
    const loss = try cpuCeFwdBwd(alloc, logits, targets, t_len, v, mcfg.logit_softcap, dlogits);

    if (grads_opt) |grads| {
        grads.zero();
        const dx_final = try alloc.alloc(f32, t_len * d);
        defer alloc.free(dx_final);
        const dx = try alloc.alloc(f32, t_len * d);
        defer alloc.free(dx);
        const d_act = try alloc.alloc(f32, t_len * ff);
        defer alloc.free(d_act);
        const d_gate = try alloc.alloc(f32, t_len * ff);
        defer alloc.free(d_gate);
        const d_up = try alloc.alloc(f32, t_len * ff);
        defer alloc.free(d_up);
        const d_xn2 = try alloc.alloc(f32, t_len * d);
        defer alloc.free(d_xn2);
        const d_xn2_tmp = try alloc.alloc(f32, t_len * d);
        defer alloc.free(d_xn2_tmp);
        const d_h_mlp = try alloc.alloc(f32, t_len * d);
        defer alloc.free(d_h_mlp);
        const d_h = try alloc.alloc(f32, t_len * d);
        defer alloc.free(d_h);
        const d_attn_out = try alloc.alloc(f32, t_len * q_dim);
        defer alloc.free(d_attn_out);
        const dq = try alloc.alloc(f32, t_len * q_dim);
        defer alloc.free(dq);
        const dk = try alloc.alloc(f32, t_len * kv_dim);
        defer alloc.free(dk);
        const dv = try alloc.alloc(f32, t_len * kv_dim);
        defer alloc.free(dv);
        const d_xn1 = try alloc.alloc(f32, t_len * d);
        defer alloc.free(d_xn1);
        const d_xn1_tmp = try alloc.alloc(f32, t_len * d);
        defer alloc.free(d_xn1_tmp);
        const d_in_attn = try alloc.alloc(f32, t_len * d);
        defer alloc.free(d_in_attn);
        const dw_tmp = try alloc.alloc(f32, d);
        defer alloc.free(dw_tmp);

        cpuMatmul(x_final, dlogits, grads.lm_head, d, t_len, v, true, false, false);
        cpuMatmul(dlogits, weights.lm_head, dx_final, t_len, v, d, false, true, false);
        cpuRmsNormBwd(last_out, weights.final_norm, dx_final, dx, grads.final_norm, t_len, d, mcfg.rms_eps);

        var rev = exec_len;
        while (rev > 0) {
            rev -= 1;
            const l = exec_sched[rev];
            const lp = &weights.layers[l];
            const lg = &grads.layers[l];
            const la = &acts[rev];

            cpuMatmul(la.act, dx, lg.w_down, ff, t_len, d, true, false, true);
            cpuMatmul(dx, lp.w_down, d_act, t_len, d, ff, false, true, false);
            cpuSwiGluBwd(la.gate, la.up, d_act, d_gate, d_up, mcfg.use_soft_swiglu);
            cpuMatmul(la.xn2, d_gate, lg.w_gate, d, t_len, ff, true, false, true);
            cpuMatmul(la.xn2, d_up, lg.w_up, d, t_len, ff, true, false, true);
            cpuMatmul(d_gate, lp.w_gate, d_xn2, t_len, ff, d, false, true, false);
            cpuMatmul(d_up, lp.w_up, d_xn2_tmp, t_len, ff, d, false, true, false);
            for (0..(t_len * d)) |i| d_xn2[i] += d_xn2_tmp[i];
            cpuRmsNormBwd(la.h, lp.mlp_norm, d_xn2, d_h_mlp, dw_tmp, t_len, d, mcfg.rms_eps);
            for (0..d) |i| lg.mlp_norm[i] += dw_tmp[i];
            for (0..(t_len * d)) |i| d_h[i] = dx[i] + d_h_mlp[i];

            cpuMatmul(la.attn_out, d_h, lg.wo, q_dim, t_len, d, true, false, true);
            cpuMatmul(d_h, lp.wo, d_attn_out, t_len, d, q_dim, false, true, false);
            try cpuGqaCausalBwd(alloc, la.q, la.k, la.v, la.probs, d_attn_out, dq, dk, dv, t_len, mcfg.n_heads, mcfg.n_kv_heads, mcfg.head_dim, scale);
            cpuApplyRopeHalfSplitBwdInplace(dq, t_len, mcfg.n_heads, mcfg.head_dim, mcfg.rope_theta);
            cpuApplyRopeHalfSplitBwdInplace(dk, t_len, mcfg.n_kv_heads, mcfg.head_dim, mcfg.rope_theta);
            cpuMatmul(la.xn1, dq, lg.wq, d, t_len, q_dim, true, false, true);
            cpuMatmul(la.xn1, dk, lg.wk, d, t_len, kv_dim, true, false, true);
            cpuMatmul(la.xn1, dv, lg.wv, d, t_len, kv_dim, true, false, true);
            cpuMatmul(dq, lp.wq, d_xn1, t_len, q_dim, d, false, true, false);
            cpuMatmul(dk, lp.wk, d_xn1_tmp, t_len, kv_dim, d, false, true, false);
            for (0..(t_len * d)) |i| d_xn1[i] += d_xn1_tmp[i];
            cpuMatmul(dv, lp.wv, d_xn1_tmp, t_len, kv_dim, d, false, true, false);
            for (0..(t_len * d)) |i| d_xn1[i] += d_xn1_tmp[i];
            cpuRmsNormBwd(la.layer_in, lp.attn_norm, d_xn1, d_in_attn, dw_tmp, t_len, d, mcfg.rms_eps);
            for (0..d) |i| lg.attn_norm[i] += dw_tmp[i];
            for (0..(t_len * d)) |i| dx[i] = d_h[i] + d_in_attn[i];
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
    const ptr = tt.osai_tt_tensor_create_empty(
        ctx,
        shape.ptr,
        @intCast(shape.len),
        @intFromEnum(dtype),
        @intFromEnum(tt.MemLayout.dram_interleaved),
    );
    if (ptr == null) {
        std.debug.print("[zeller_tt_train] FAIL create_empty: {s}\n", .{tt.osai_tt_last_error()});
        return error.TtOutOfMemory;
    }
    return ptr.?;
}

fn createFromBf16(ctx: *tt.OsaiTtCtx, data: []const u16, shape: []const u32, dtype: tt.DType) !*tt.OsaiTtTensor {
    const ptr = tt.osai_tt_tensor_create_from_bf16(
        ctx,
        data.ptr,
        shape.ptr,
        @intCast(shape.len),
        @intFromEnum(dtype),
        @intFromEnum(tt.MemLayout.dram_interleaved),
    );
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
    master: *tt.OsaiTtTensor, // F32 master weights on device
    exec: *tt.OsaiTtTensor, // BF16 or BFP8_B execution copy for matmuls / norms
    grad: *tt.OsaiTtTensor, // BF16 gradient
    m: *tt.OsaiTtTensor, // F32 AdamW first moment
    v: *tt.OsaiTtTensor, // F32 AdamW second moment
    exec_dtype: tt.DType,

    fn init(
        alloc: std.mem.Allocator,
        ctx: *tt.OsaiTtCtx,
        name: []const u8,
        shape_u32: []const u32,
        init_bf16: []const u16,
        exec_dtype: tt.DType,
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
        const v = try createZero(ctx, shape_u32, .f32);
        errdefer tt.osai_tt_tensor_destroy(v);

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
        };
    }

    fn deinit(self: *Param, alloc: std.mem.Allocator) void {
        tt.osai_tt_tensor_destroy(self.master);
        tt.osai_tt_tensor_destroy(self.exec);
        tt.osai_tt_tensor_destroy(self.grad);
        tt.osai_tt_tensor_destroy(self.m);
        tt.osai_tt_tensor_destroy(self.v);
        alloc.free(self.name);
    }

    fn stepAdamW(self: *Param, ctx: *tt.OsaiTtCtx, args: TrainArgs, eff_lr: f32, step_1based: u32) !void {
        try checkTt(
            tt.osai_tt_adamw_step(
                ctx,
                self.master,
                self.grad,
                self.m,
                self.v,
                eff_lr,
                args.beta1,
                args.beta2,
                args.eps,
                args.wd,
                step_1based,
            ),
            "osai_tt_adamw_step",
        );
        try checkTt(tt.osai_tt_cast(ctx, self.master, self.exec), "osai_tt_cast(master->exec)");
    }
};

const LayerParams = struct {
    attn_norm: Param,
    wq: Param,
    wk: Param,
    wv: Param,
    wo: Param,
    mlp_norm: Param,
    w_gate: Param,
    w_up: Param,
    w_down: Param,

    fn deinit(self: *LayerParams, alloc: std.mem.Allocator) void {
        self.attn_norm.deinit(alloc);
        self.wq.deinit(alloc);
        self.wk.deinit(alloc);
        self.wv.deinit(alloc);
        self.wo.deinit(alloc);
        self.mlp_norm.deinit(alloc);
        self.w_gate.deinit(alloc);
        self.w_up.deinit(alloc);
        self.w_down.deinit(alloc);
    }
};

const LayerActs = struct {
    layer_in: *tt.OsaiTtTensor,
    xn1: *tt.OsaiTtTensor,
    q: *tt.OsaiTtTensor,
    k: *tt.OsaiTtTensor,
    v: *tt.OsaiTtTensor,
    attn_out: *tt.OsaiTtTensor,
    probs: *tt.OsaiTtTensor,
    o_proj: *tt.OsaiTtTensor,
    h: *tt.OsaiTtTensor,
    xn2: *tt.OsaiTtTensor,
    gate: *tt.OsaiTtTensor,
    up: *tt.OsaiTtTensor,
    act: *tt.OsaiTtTensor,
    down: *tt.OsaiTtTensor,
    layer_out: *tt.OsaiTtTensor,

    fn init(ctx: *tt.OsaiTtCtx, t_len: u32, d: u32, q_dim: u32, kv_dim: u32, ff: u32, h: u32) !LayerActs {
        const sd = [_]u32{ t_len, d };
        const sq = [_]u32{ t_len, q_dim };
        const skv = [_]u32{ t_len, kv_dim };
        const sff = [_]u32{ t_len, ff };
        const sp = [_]u32{ 1, h, t_len, t_len };
        return .{
            .layer_in = try createEmpty(ctx, &sd, .bf16),
            .xn1 = try createEmpty(ctx, &sd, .bf16),
            .q = try createEmpty(ctx, &sq, .bf16),
            .k = try createEmpty(ctx, &skv, .bf16),
            .v = try createEmpty(ctx, &skv, .bf16),
            .attn_out = try createEmpty(ctx, &sq, .bf16),
            .probs = try createEmpty(ctx, &sp, .bf16),
            .o_proj = try createEmpty(ctx, &sd, .bf16),
            .h = try createEmpty(ctx, &sd, .bf16),
            .xn2 = try createEmpty(ctx, &sd, .bf16),
            .gate = try createEmpty(ctx, &sff, .bf16),
            .up = try createEmpty(ctx, &sff, .bf16),
            .act = try createEmpty(ctx, &sff, .bf16),
            .down = try createEmpty(ctx, &sd, .bf16),
            .layer_out = try createEmpty(ctx, &sd, .bf16),
        };
    }

    fn deinit(self: *LayerActs) void {
        tt.osai_tt_tensor_destroy(self.layer_in);
        tt.osai_tt_tensor_destroy(self.xn1);
        tt.osai_tt_tensor_destroy(self.q);
        tt.osai_tt_tensor_destroy(self.k);
        tt.osai_tt_tensor_destroy(self.v);
        tt.osai_tt_tensor_destroy(self.attn_out);
        tt.osai_tt_tensor_destroy(self.probs);
        tt.osai_tt_tensor_destroy(self.o_proj);
        tt.osai_tt_tensor_destroy(self.h);
        tt.osai_tt_tensor_destroy(self.xn2);
        tt.osai_tt_tensor_destroy(self.gate);
        tt.osai_tt_tensor_destroy(self.up);
        tt.osai_tt_tensor_destroy(self.act);
        tt.osai_tt_tensor_destroy(self.down);
        tt.osai_tt_tensor_destroy(self.layer_out);
    }
};

fn runMatmulMixed(
    ctx: *tt.OsaiTtCtx,
    a: *const tt.OsaiTtTensor,
    b: *const tt.OsaiTtTensor,
    out: *tt.OsaiTtTensor,
    a_cast: ?*tt.OsaiTtTensor,
    b_cast: ?*tt.OsaiTtTensor,
    transpose_a: bool,
    transpose_b: bool,
    dtype: TrainDType,
) !void {
    const use_a: *const tt.OsaiTtTensor = if (a_cast) |ac| blk: {
        try checkTt(tt.osai_tt_cast(ctx, a, ac), "osai_tt_cast(a)");
        break :blk ac;
    } else a;
    const use_b: *const tt.OsaiTtTensor = if (b_cast) |bc| blk: {
        try checkTt(tt.osai_tt_cast(ctx, b, bc), "osai_tt_cast(b)");
        break :blk bc;
    } else b;
    try checkTt(
        tt.osai_tt_matmul(
            ctx,
            use_a,
            use_b,
            out,
            @intFromBool(transpose_a),
            @intFromBool(transpose_b),
            @intFromEnum(dtype.fidelity()),
        ),
        "osai_tt_matmul",
    );
}

const TrainScratch = struct {
    x_final: *tt.OsaiTtTensor,
    logits: *tt.OsaiTtTensor,
    dlogits: *tt.OsaiTtTensor,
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
    d_xn1: *tt.OsaiTtTensor,
    d_xn1_tmp: *tt.OsaiTtTensor,
    d_in_attn: *tt.OsaiTtTensor,
    // Optional BFP8_B execution cast scratchpads
    c_td_a: ?*tt.OsaiTtTensor,
    c_td_b: ?*tt.OsaiTtTensor,
    c_tq: ?*tt.OsaiTtTensor,
    c_tkv: ?*tt.OsaiTtTensor,
    c_tff_a: ?*tt.OsaiTtTensor,
    c_tff_b: ?*tt.OsaiTtTensor,
    c_tv: ?*tt.OsaiTtTensor,
    // Optional looped-layer gradient accumulation scratchpads
    g_d: ?*tt.OsaiTtTensor,
    g_dq: ?*tt.OsaiTtTensor,
    g_dkv: ?*tt.OsaiTtTensor,
    g_qd: ?*tt.OsaiTtTensor,
    g_dff: ?*tt.OsaiTtTensor,
    g_ffd: ?*tt.OsaiTtTensor,

    fn init(ctx: *tt.OsaiTtCtx, mcfg: ModelConfig, seq: usize, dtype: TrainDType, has_looping: bool) !TrainScratch {
        const t_len: u32 = @intCast(seq);
        const d: u32 = @intCast(mcfg.d_model);
        const ff: u32 = @intCast(mcfg.d_ff);
        const v: u32 = @intCast(mcfg.vocab_size);
        const q_dim: u32 = @intCast(mcfg.qDim());
        const kv_dim: u32 = @intCast(mcfg.kvDim());
        const s_td = [_]u32{ t_len, d };
        const s_tq = [_]u32{ t_len, q_dim };
        const s_tkv = [_]u32{ t_len, kv_dim };
        const s_tff = [_]u32{ t_len, ff };
        const s_tv = [_]u32{ t_len, v };
        const s_d = [_]u32{d};
        const s_dq = [_]u32{ d, q_dim };
        const s_dkv = [_]u32{ d, kv_dim };
        const s_qd = [_]u32{ q_dim, d };
        const s_dff = [_]u32{ d, ff };
        const s_ffd = [_]u32{ ff, d };
        const is_bfp8 = (dtype == .bfp8);
        return .{
            .x_final = try createEmpty(ctx, &s_td, .bf16),
            .logits = try createEmpty(ctx, &s_tv, .bf16),
            .dlogits = try createEmpty(ctx, &s_tv, .bf16),
            .dx_final = try createEmpty(ctx, &s_td, .bf16),
            .dx = try createEmpty(ctx, &s_td, .bf16),
            .d_act = try createEmpty(ctx, &s_tff, .bf16),
            .d_gate = try createEmpty(ctx, &s_tff, .bf16),
            .d_up = try createEmpty(ctx, &s_tff, .bf16),
            .d_xn2 = try createEmpty(ctx, &s_td, .bf16),
            .d_xn2_tmp = try createEmpty(ctx, &s_td, .bf16),
            .d_h_mlp = try createEmpty(ctx, &s_td, .bf16),
            .d_h = try createEmpty(ctx, &s_td, .bf16),
            .d_attn_out = try createEmpty(ctx, &s_tq, .bf16),
            .dq = try createEmpty(ctx, &s_tq, .bf16),
            .dk = try createEmpty(ctx, &s_tkv, .bf16),
            .dv = try createEmpty(ctx, &s_tkv, .bf16),
            .d_xn1 = try createEmpty(ctx, &s_td, .bf16),
            .d_xn1_tmp = try createEmpty(ctx, &s_td, .bf16),
            .d_in_attn = try createEmpty(ctx, &s_td, .bf16),
            .c_td_a = if (is_bfp8) try createEmpty(ctx, &s_td, .bfp8_b) else null,
            .c_td_b = if (is_bfp8) try createEmpty(ctx, &s_td, .bfp8_b) else null,
            .c_tq = if (is_bfp8) try createEmpty(ctx, &s_tq, .bfp8_b) else null,
            .c_tkv = if (is_bfp8) try createEmpty(ctx, &s_tkv, .bfp8_b) else null,
            .c_tff_a = if (is_bfp8) try createEmpty(ctx, &s_tff, .bfp8_b) else null,
            .c_tff_b = if (is_bfp8) try createEmpty(ctx, &s_tff, .bfp8_b) else null,
            .c_tv = if (is_bfp8) try createEmpty(ctx, &s_tv, .bfp8_b) else null,
            .g_d = if (has_looping) try createEmpty(ctx, &s_d, .bf16) else null,
            .g_dq = if (has_looping) try createEmpty(ctx, &s_dq, .bf16) else null,
            .g_dkv = if (has_looping) try createEmpty(ctx, &s_dkv, .bf16) else null,
            .g_qd = if (has_looping) try createEmpty(ctx, &s_qd, .bf16) else null,
            .g_dff = if (has_looping) try createEmpty(ctx, &s_dff, .bf16) else null,
            .g_ffd = if (has_looping) try createEmpty(ctx, &s_ffd, .bf16) else null,
        };
    }

    fn deinit(self: *TrainScratch) void {
        tt.osai_tt_tensor_destroy(self.x_final);
        tt.osai_tt_tensor_destroy(self.logits);
        tt.osai_tt_tensor_destroy(self.dlogits);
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
        tt.osai_tt_tensor_destroy(self.d_xn1);
        tt.osai_tt_tensor_destroy(self.d_xn1_tmp);
        tt.osai_tt_tensor_destroy(self.d_in_attn);
        if (self.c_td_a) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_td_b) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tq) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tkv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tff_a) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tff_b) |p| tt.osai_tt_tensor_destroy(p);
        if (self.c_tv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_d) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dq) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dkv) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_qd) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_dff) |p| tt.osai_tt_tensor_destroy(p);
        if (self.g_ffd) |p| tt.osai_tt_tensor_destroy(p);
    }
};

fn runTrainStepFwdBwd(
    ctx: *tt.OsaiTtCtx,
    mcfg: ModelConfig,
    exec_sched: []const usize,
    tok_emb: *Param,
    layers: []LayerParams,
    final_norm: *Param,
    lm_head: *Param,
    acts: []LayerActs,
    sc: *TrainScratch,
    grad_written: []bool,
    input_tokens: []const u32,
    target_tokens: []const u32,
    dtype: TrainDType,
) !f32 {
    const seq = input_tokens.len;
    const d: c_int = @intCast(mcfg.d_model);
    const v: c_int = @intCast(mcfg.vocab_size);
    const h: c_int = @intCast(mcfg.n_heads);
    const hkv: c_int = @intCast(mcfg.n_kv_heads);
    const dh: c_int = @intCast(mcfg.head_dim);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(mcfg.head_dim)));
    const soft_flag: c_int = @intFromBool(mcfg.use_soft_swiglu);
    const exec_len = exec_sched.len;

    // ---------------- Forward Pass (supports looped core layers) ----------------
    try checkTt(
        tt.osai_tt_embed_fwd(ctx, tok_emb.exec, input_tokens.ptr, @intCast(seq), d, acts[0].layer_in),
        "embed_fwd",
    );

    for (exec_sched, 0..) |l, s| {
        const lp = &layers[l];
        const la = &acts[s];
        const next_in: *tt.OsaiTtTensor = if (s + 1 < exec_len) acts[s + 1].layer_in else la.layer_out;

        // Native bare-metal tt-metalium RMSNorm (cleanly falls back if D > 4096 or non-aligned)
        try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, la.layer_in, lp.attn_norm.exec, la.xn1, mcfg.rms_eps), "rmsnorm1_fwd");
        try runMatmulMixed(ctx, la.xn1, lp.wq.exec, la.q, sc.c_td_a, null, false, false, dtype);
        try runMatmulMixed(ctx, la.xn1, lp.wk.exec, la.k, sc.c_td_a, null, false, false, dtype);
        try runMatmulMixed(ctx, la.xn1, lp.wv.exec, la.v, sc.c_td_a, null, false, false, dtype);
        try checkTt(tt.osai_tt_rope_half_split_fwd(ctx, la.q, la.q, h, dh, mcfg.rope_theta), "rope_q_fwd");
        try checkTt(tt.osai_tt_rope_half_split_fwd(ctx, la.k, la.k, hkv, dh, mcfg.rope_theta), "rope_k_fwd");
        try checkTt(
            tt.osai_tt_gqa_causal_fwd_train(ctx, la.q, la.k, la.v, la.attn_out, la.probs, h, hkv, dh, attn_scale),
            "gqa_fwd",
        );
        try runMatmulMixed(ctx, la.attn_out, lp.wo.exec, la.o_proj, sc.c_tq, null, false, false, dtype);
        try checkTt(tt.osai_tt_add(ctx, la.layer_in, la.o_proj, la.h), "res1_add");

        try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, la.h, lp.mlp_norm.exec, la.xn2, mcfg.rms_eps), "rmsnorm2_fwd");
        try runMatmulMixed(ctx, la.xn2, lp.w_gate.exec, la.gate, sc.c_td_a, null, false, false, dtype);
        try runMatmulMixed(ctx, la.xn2, lp.w_up.exec, la.up, sc.c_td_a, null, false, false, dtype);
        if (mcfg.use_soft_swiglu) {
            try checkTt(tt.osai_tt_swiglu_fwd(ctx, la.gate, la.up, la.act, soft_flag), "soft_swiglu_fwd");
        } else {
            // Native bare-metal fused Blackhole SFPU silu_glu kernel
            try checkTt(tt.osai_tt_metal_silu_mul_bf16(ctx, la.gate, la.up, la.act), "metal_silu_mul_fwd");
        }
        try runMatmulMixed(ctx, la.act, lp.w_down.exec, la.down, sc.c_tff_a, null, false, false, dtype);
        try checkTt(tt.osai_tt_add(ctx, la.h, la.down, next_in), "res2_add");
    }

    const last_out = acts[exec_len - 1].layer_out;
    try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, last_out, final_norm.exec, sc.x_final, mcfg.rms_eps), "final_norm_fwd");
    try runMatmulMixed(ctx, sc.x_final, lm_head.exec, sc.logits, sc.c_td_a, null, false, false, dtype);

    var loss: f32 = 0.0;
    try checkTt(
        tt.osai_tt_ce_fwd_bwd(ctx, sc.logits, target_tokens.ptr, @intCast(seq), v, mcfg.logit_softcap, sc.dlogits, &loss),
        "ce_fwd_bwd",
    );
    if (std.math.isNan(loss) or std.math.isInf(loss)) return error.LossDiverged;

    // ---------------- Backward Pass (accumulates grads across loop passes) ----------------
    try runMatmulMixed(ctx, sc.x_final, sc.dlogits, lm_head.grad, sc.c_td_a, sc.c_tv, true, false, dtype);
    try runMatmulMixed(ctx, sc.dlogits, lm_head.exec, sc.dx_final, sc.c_tv, null, false, true, dtype);
    try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, last_out, final_norm.exec, sc.dx_final, sc.dx, final_norm.grad, mcfg.rms_eps), "final_norm_bwd");

    @memset(grad_written, false);
    var rev = exec_len;
    while (rev > 0) {
        rev -= 1;
        const l = exec_sched[rev];
        const lp = &layers[l];
        const la = &acts[rev];
        const accum = grad_written[l];

        // MLP backward
        const w_down_dst = if (accum) sc.g_ffd.? else lp.w_down.grad;
        try runMatmulMixed(ctx, la.act, sc.dx, w_down_dst, sc.c_tff_a, sc.c_td_a, true, false, dtype);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_down.grad, w_down_dst), "accum w_down");

        try runMatmulMixed(ctx, sc.dx, lp.w_down.exec, sc.d_act, sc.c_td_a, null, false, true, dtype);
        try checkTt(tt.osai_tt_swiglu_bwd(ctx, la.gate, la.up, sc.d_act, sc.d_gate, sc.d_up, soft_flag), "swiglu_bwd");

        const w_gate_dst = if (accum) sc.g_dff.? else lp.w_gate.grad;
        try runMatmulMixed(ctx, la.xn2, sc.d_gate, w_gate_dst, sc.c_td_a, sc.c_tff_a, true, false, dtype);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_gate.grad, w_gate_dst), "accum w_gate");

        const w_up_dst = if (accum) sc.g_dff.? else lp.w_up.grad;
        try runMatmulMixed(ctx, la.xn2, sc.d_up, w_up_dst, sc.c_td_a, sc.c_tff_b, true, false, dtype);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.w_up.grad, w_up_dst), "accum w_up");

        try runMatmulMixed(ctx, sc.d_gate, lp.w_gate.exec, sc.d_xn2, sc.c_tff_a, null, false, true, dtype);
        try runMatmulMixed(ctx, sc.d_up, lp.w_up.exec, sc.d_xn2_tmp, sc.c_tff_b, null, false, true, dtype);
        try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn2, sc.d_xn2_tmp), "dxn2_add");

        const mn_dst = if (accum) sc.g_d.? else lp.mlp_norm.grad;
        try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, la.h, lp.mlp_norm.exec, sc.d_xn2, sc.d_h_mlp, mn_dst, mcfg.rms_eps), "rmsnorm2_bwd");
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.mlp_norm.grad, mn_dst), "accum mlp_norm");
        try checkTt(tt.osai_tt_add(ctx, sc.dx, sc.d_h_mlp, sc.d_h), "dh_add");

        // Attention backward
        const wo_dst = if (accum) sc.g_qd.? else lp.wo.grad;
        try runMatmulMixed(ctx, la.attn_out, sc.d_h, wo_dst, sc.c_tq, sc.c_td_a, true, false, dtype);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wo.grad, wo_dst), "accum wo");

        try runMatmulMixed(ctx, sc.d_h, lp.wo.exec, sc.d_attn_out, sc.c_td_a, null, false, true, dtype);
        try checkTt(
            tt.osai_tt_gqa_causal_bwd(ctx, la.q, la.k, la.v, la.probs, sc.d_attn_out, sc.dq, sc.dk, sc.dv, h, hkv, dh, attn_scale),
            "gqa_bwd",
        );
        try checkTt(tt.osai_tt_rope_half_split_bwd(ctx, sc.dq, sc.dq, h, dh, mcfg.rope_theta), "rope_q_bwd");
        try checkTt(tt.osai_tt_rope_half_split_bwd(ctx, sc.dk, sc.dk, hkv, dh, mcfg.rope_theta), "rope_k_bwd");

        const wq_dst = if (accum) sc.g_dq.? else lp.wq.grad;
        try runMatmulMixed(ctx, la.xn1, sc.dq, wq_dst, sc.c_td_a, sc.c_tq, true, false, dtype);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wq.grad, wq_dst), "accum wq");

        const wk_dst = if (accum) sc.g_dkv.? else lp.wk.grad;
        try runMatmulMixed(ctx, la.xn1, sc.dk, wk_dst, sc.c_td_a, sc.c_tkv, true, false, dtype);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wk.grad, wk_dst), "accum wk");

        const wv_dst = if (accum) sc.g_dkv.? else lp.wv.grad;
        try runMatmulMixed(ctx, la.xn1, sc.dv, wv_dst, sc.c_td_a, sc.c_tkv, true, false, dtype);
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.wv.grad, wv_dst), "accum wv");

        try runMatmulMixed(ctx, sc.dq, lp.wq.exec, sc.d_xn1, sc.c_tq, null, false, true, dtype);
        try runMatmulMixed(ctx, sc.dk, lp.wk.exec, sc.d_xn1_tmp, sc.c_tkv, null, false, true, dtype);
        try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn1, sc.d_xn1_tmp), "dxn1_add_k");
        try runMatmulMixed(ctx, sc.dv, lp.wv.exec, sc.d_xn1_tmp, sc.c_tkv, null, false, true, dtype);
        try checkTt(tt.osai_tt_add_inplace(ctx, sc.d_xn1, sc.d_xn1_tmp), "dxn1_add_v");

        const an_dst = if (accum) sc.g_d.? else lp.attn_norm.grad;
        try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, la.layer_in, lp.attn_norm.exec, sc.d_xn1, sc.d_in_attn, an_dst, mcfg.rms_eps), "rmsnorm1_bwd");
        if (accum) try checkTt(tt.osai_tt_add_inplace(ctx, lp.attn_norm.grad, an_dst), "accum attn_norm");
        try checkTt(tt.osai_tt_add(ctx, sc.d_h, sc.d_in_attn, sc.dx), "dx_add");

        grad_written[l] = true;
    }

    try checkTt(
        tt.osai_tt_embed_bwd(ctx, input_tokens.ptr, @intCast(seq), v, d, sc.dx, tok_emb.grad),
        "embed_bwd",
    );
    return loss;
}

fn clipGradsOnDevice(ctx: *tt.OsaiTtCtx, all_params: []const *Param, max_norm: f32) !f32 {
    if (max_norm <= 0.0) return 0.0;
    var sum_sq: f64 = 0.0;
    for (all_params) |p| {
        var part: f32 = 0.0;
        try checkTt(tt.osai_tt_sum_sq_f32(ctx, p.grad, &part), "sum_sq_f32");
        sum_sq += @as(f64, part);
    }
    const norm: f32 = @floatCast(@sqrt(sum_sq));
    if (std.math.isNan(norm) or std.math.isInf(norm)) return error.GradNormInvalid;
    if (norm > max_norm) {
        const scale: f32 = max_norm / (norm + 1e-6);
        for (all_params) |p| {
            try checkTt(tt.osai_tt_scale_inplace(ctx, p.grad, scale), "scale_inplace");
        }
    }
    return norm;
}

// ============================================================================
// Live Blackhole p150a Backward Parity Suite (--parity-check)
// ============================================================================

fn reportParity(label: []const u8, m: Metrics, min_pcc: f64, failures: *usize) void {
    const ok = isMetricAtLeast(m.pcc, min_pcc) and std.math.isFinite(m.max_abs);
    const status: []const u8 = if (ok) "PASS" else "FAIL";
    std.debug.print("  [{s}] {s:<38} PCC={d:.6} (min {d:.4})  MaxAbs={d:.6}\n", .{
        status, label, m.pcc, min_pcc, m.max_abs,
    });
    if (!ok) failures.* += 1;
}

fn runLoopedParityCheck(
    alloc: std.mem.Allocator,
    ctx: *tt.OsaiTtCtx,
    loop_passes: usize,
    dtype: TrainDType,
    require_min_cos: f64,
    failures: *usize,
) !void {
    const p_args = TrainArgs{
        .layers = 4,
        .loop_passes = loop_passes,
        .d_model = 64,
        .d_ff = 128,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 32,
        .seq = 32,
        .vocab = 64,
        .dtype = dtype,
        .softcap = 30.0,
        .use_soft_swiglu = true,
        .rms_eps = 1e-6,
        .seed = 777,
    };
    const mcfg = try p_args.resolveModelConfig();
    const exec_sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(exec_sched);
    const exec_len = exec_sched.len;
    const t_len: u32 = @intCast(p_args.seq);
    const d: u32 = @intCast(mcfg.d_model);
    const ff: u32 = @intCast(mcfg.d_ff);
    const v: u32 = @intCast(mcfg.vocab_size);
    const h: u32 = @intCast(mcfg.n_heads);
    const q_dim: u32 = @intCast(mcfg.qDim());
    const kv_dim: u32 = @intCast(mcfg.kvDim());
    const exec_dt: tt.DType = dtype.ttDType();

    var cpu_w = try CpuModelState.allocInit(alloc, mcfg);
    defer cpu_w.deinit(alloc);
    var cpu_g = try CpuModelState.allocInit(alloc, mcfg);
    defer cpu_g.deinit(alloc);

    const max_len = @max(@max(@as(usize, v) * d, @as(usize, d) * ff), @max(@as(usize, d) * q_dim, @as(usize, d) * d));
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
    const s_dq = [_]u32{ d, q_dim };
    const s_dkv = [_]u32{ d, kv_dim };
    const s_qd = [_]u32{ q_dim, d };
    const s_dff = [_]u32{ d, ff };
    const s_ffd = [_]u32{ ff, d };

    fillPair(cpu_w.tok_emb, init_bf16, w_std, 7001);
    var tok_emb = try Param.init(alloc, ctx, "embed_tokens.weight", &s_vd, init_bf16[0 .. @as(usize, v) * d], .bf16);
    defer tok_emb.deinit(alloc);

    const layers = try alloc.alloc(LayerParams, mcfg.n_layers);
    var l_inited: usize = 0;
    defer {
        for (layers[0..l_inited]) |*lp| lp.deinit(alloc);
        alloc.free(layers);
    }
    for (0..mcfg.n_layers) |l| {
        const bs = 7100 +% @as(u64, @intCast(l * 50));
        var lp: LayerParams = undefined;
        for (ones_d, cpu_w.layers[l].attn_norm) |b, *f| f.* = bf16ToF32(b);
        lp.attn_norm = try Param.init(alloc, ctx, "an", &s_d, ones_d, .bf16);
        errdefer lp.attn_norm.deinit(alloc);

        fillPair(cpu_w.layers[l].wq, init_bf16, w_std, bs +% 1);
        lp.wq = try Param.init(alloc, ctx, "wq", &s_dq, init_bf16[0 .. @as(usize, d) * q_dim], exec_dt);
        errdefer lp.wq.deinit(alloc);

        fillPair(cpu_w.layers[l].wk, init_bf16, w_std, bs +% 2);
        lp.wk = try Param.init(alloc, ctx, "wk", &s_dkv, init_bf16[0 .. @as(usize, d) * kv_dim], exec_dt);
        errdefer lp.wk.deinit(alloc);

        fillPair(cpu_w.layers[l].wv, init_bf16, w_std, bs +% 3);
        lp.wv = try Param.init(alloc, ctx, "wv", &s_dkv, init_bf16[0 .. @as(usize, d) * kv_dim], exec_dt);
        errdefer lp.wv.deinit(alloc);

        fillPair(cpu_w.layers[l].wo, init_bf16, res_std, bs +% 4);
        lp.wo = try Param.init(alloc, ctx, "wo", &s_qd, init_bf16[0 .. @as(usize, q_dim) * d], exec_dt);
        errdefer lp.wo.deinit(alloc);

        for (ones_d, cpu_w.layers[l].mlp_norm) |b, *f| f.* = bf16ToF32(b);
        lp.mlp_norm = try Param.init(alloc, ctx, "mn", &s_d, ones_d, .bf16);
        errdefer lp.mlp_norm.deinit(alloc);

        fillPair(cpu_w.layers[l].w_gate, init_bf16, w_std, bs +% 5);
        lp.w_gate = try Param.init(alloc, ctx, "wg", &s_dff, init_bf16[0 .. @as(usize, d) * ff], exec_dt);
        errdefer lp.w_gate.deinit(alloc);

        fillPair(cpu_w.layers[l].w_up, init_bf16, w_std, bs +% 6);
        lp.w_up = try Param.init(alloc, ctx, "wu", &s_dff, init_bf16[0 .. @as(usize, d) * ff], exec_dt);
        errdefer lp.w_up.deinit(alloc);

        fillPair(cpu_w.layers[l].w_down, init_bf16, res_std, bs +% 7);
        lp.w_down = try Param.init(alloc, ctx, "wd", &s_ffd, init_bf16[0 .. @as(usize, ff) * d], exec_dt);
        errdefer lp.w_down.deinit(alloc);

        layers[l] = lp;
        l_inited += 1;
    }

    for (ones_d, cpu_w.final_norm) |b, *f| f.* = bf16ToF32(b);
    var final_norm = try Param.init(alloc, ctx, "norm.weight", &s_d, ones_d, .bf16);
    defer final_norm.deinit(alloc);

    fillPair(cpu_w.lm_head, init_bf16, w_std, 7999);
    var lm_head = try Param.init(alloc, ctx, "lm_head.weight", &s_dv, init_bf16[0 .. @as(usize, d) * v], exec_dt);
    defer lm_head.deinit(alloc);

    const acts = try alloc.alloc(LayerActs, exec_len);
    var a_inited: usize = 0;
    defer {
        for (acts[0..a_inited]) |*la| la.deinit();
        alloc.free(acts);
    }
    for (0..exec_len) |s| {
        acts[s] = try LayerActs.init(ctx, t_len, d, q_dim, kv_dim, ff, h);
        a_inited += 1;
    }

    var scratch = try TrainScratch.init(ctx, mcfg, p_args.seq, dtype, exec_len > mcfg.n_layers);
    defer scratch.deinit();
    const grad_written = try alloc.alloc(bool, mcfg.n_layers);
    defer alloc.free(grad_written);

    const inp = try alloc.alloc(u32, p_args.seq);
    defer alloc.free(inp);
    const tgt = try alloc.alloc(u32, p_args.seq);
    defer alloc.free(tgt);
    buildSyntheticTokens(inp, tgt, p_args.vocab, p_args.seed);

    const loss_ref = try cpuLoopedTransformerFwdBwd(alloc, mcfg, exec_sched, &cpu_w, inp, tgt, &cpu_g);
    const loss_got = try runTrainStepFwdBwd(ctx, mcfg, exec_sched, &tok_emb, layers, &final_norm, &lm_head, acts, &scratch, grad_written, inp, tgt, dtype);
    try checkTt(tt.osai_tt_sync(ctx), "sync looped parity");

    var min_cos: f64 = 1.0;
    var min_name: []const u8 = "none";
    const checkParam = struct {
        fn run(
            a: std.mem.Allocator,
            c: *tt.OsaiTtCtx,
            t: *const tt.OsaiTtTensor,
            ref: []const f32,
            label: []const u8,
            out_min: *f64,
            out_name: *[]const u8,
        ) !void {
            const raw = try a.alloc(u16, ref.len);
            defer a.free(raw);
            try checkTt(tt.osai_tt_tensor_download_bf16(c, t, raw.ptr, ref.len), "dl parity grad");
            const got = try bf16SliceToF32(a, raw);
            defer a.free(got);
            const cs = cosineSimilarity(ref, got);
            if (!std.math.isFinite(cs) or (std.math.isFinite(out_min.*) and cs < out_min.*)) {
                out_min.* = cs;
                out_name.* = label;
            }
        }
    }.run;

    try checkParam(alloc, ctx, tok_emb.grad, cpu_g.tok_emb, "embed_tokens", &min_cos, &min_name);
    for (0..mcfg.n_layers) |l| {
        const lp = &layers[l];
        const cg = &cpu_g.layers[l];
        try checkParam(alloc, ctx, lp.attn_norm.grad, cg.attn_norm, "attn_norm", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.wq.grad, cg.wq, "wq", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.wk.grad, cg.wk, "wk", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.wv.grad, cg.wv, "wv", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.wo.grad, cg.wo, "wo", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.mlp_norm.grad, cg.mlp_norm, "mlp_norm", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.w_gate.grad, cg.w_gate, "w_gate", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.w_up.grad, cg.w_up, "w_up", &min_cos, &min_name);
        try checkParam(alloc, ctx, lp.w_down.grad, cg.w_down, "w_down", &min_cos, &min_name);
    }
    try checkParam(alloc, ctx, final_norm.grad, cpu_g.final_norm, "final_norm", &min_cos, &min_name);
    try checkParam(alloc, ctx, lm_head.grad, cpu_g.lm_head, "lm_head", &min_cos, &min_name);

    const loss_abs = @abs(loss_ref - loss_got);
    const max_loss_diff: f32 = if (dtype == .bf16) 0.02 else 0.1;
    const ok = isMetricAtLeast(min_cos, require_min_cos) and isLossDiffBelow(loss_ref, loss_got, max_loss_diff);
    std.debug.print("  [{s}] looped-{d} ({s}, L={d}->L_eff={d})    loss={d:.5} (ref {d:.5}, abs {d:.5})  min_cos={d:.6} (min {d:.4}, worst={s})\n", .{
        if (ok) "PASS" else "FAIL", loop_passes, dtype.asStr(), mcfg.n_layers, exec_len, loss_got, loss_ref, loss_abs, min_cos, require_min_cos, min_name,
    });
    if (!ok) failures.* += 1;
}

fn runLiveParityChecks(alloc: std.mem.Allocator, ctx: *tt.OsaiTtCtx, loop_passes: usize, dtype: TrainDType) !bool {
    var failures: usize = 0;
    std.debug.print("\n--- [Parity] Live Blackhole p150a Backward & Loss Ops vs Pure-Zig CPU FP32 ---\n", .{});

    // 0. New bare-metal tt-metalium kernels from Zig FFI (silu_mul_bf16 & rmsnorm_bf16)
    {
        const m: usize = 128;
        const d: usize = 512;
        const n = m * d;
        const s = [_]u32{ @intCast(m), @intCast(d) };
        const sw = [_]u32{@intCast(d)};
        const ha = try alloc.alloc(u16, n);
        defer alloc.free(ha);
        const hb = try alloc.alloc(u16, n);
        defer alloc.free(hb);
        const hw = try alloc.alloc(u16, d);
        defer alloc.free(hw);
        fillBf16Uniform(ha, 3.0, 91);
        fillBf16Uniform(hb, 3.0, 92);
        fillBf16Uniform(hw, 1.5, 93);
        const af = try bf16SliceToF32(alloc, ha);
        defer alloc.free(af);
        const bf = try bf16SliceToF32(alloc, hb);
        defer alloc.free(bf);
        const wf = try bf16SliceToF32(alloc, hw);
        defer alloc.free(wf);
        const ref_sm = try alloc.alloc(f32, n);
        defer alloc.free(ref_sm);
        const ref_rn = try alloc.alloc(f32, n);
        defer alloc.free(ref_rn);
        cpuSwiGluFwd(af, bf, ref_sm, false);
        cpuRmsNormFwd(af, wf, ref_rn, m, d, 1e-6);

        const ta = try createFromBf16(ctx, ha, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(ta);
        const tb = try createFromBf16(ctx, hb, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(tb);
        const tw = try createFromBf16(ctx, hw, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(tw);
        const ty = try createEmpty(ctx, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(ty);
        const hy = try alloc.alloc(u16, n);
        defer alloc.free(hy);

        try checkTt(tt.osai_tt_metal_silu_mul_bf16(ctx, ta, tb, ty), "metal_silu_mul_bf16");
        try checkTt(tt.osai_tt_sync(ctx), "sync metal_silu_mul");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ty, hy.ptr, n), "dl metal_silu_mul");
        const sm_got = try bf16SliceToF32(alloc, hy);
        defer alloc.free(sm_got);
        reportParity("metal silu_mul_bf16 (128x512)", computeMetrics(ref_sm, sm_got), 0.9999, &failures);

        try checkTt(tt.osai_tt_metal_rmsnorm_bf16(ctx, ta, tw, ty, 1e-6), "metal_rmsnorm_bf16");
        try checkTt(tt.osai_tt_sync(ctx), "sync metal_rmsnorm");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ty, hy.ptr, n), "dl metal_rmsnorm");
        const rn_got = try bf16SliceToF32(alloc, hy);
        defer alloc.free(rn_got);
        reportParity("metal rmsnorm_bf16 (128x512)", computeMetrics(ref_rn, rn_got), 0.9999, &failures);
    }

    // 1. rmsnorm_bwd (128x512)
    {
        const m: usize = 128;
        const d: usize = 512;
        const n = m * d;
        const sx = [_]u32{ @intCast(m), @intCast(d) };
        const sw = [_]u32{@intCast(d)};

        const hx = try alloc.alloc(u16, n);
        defer alloc.free(hx);
        const hw = try alloc.alloc(u16, d);
        defer alloc.free(hw);
        const hdy = try alloc.alloc(u16, n);
        defer alloc.free(hdy);
        fillBf16Uniform(hx, 2.0, 101);
        fillBf16Uniform(hw, 1.5, 102);
        fillBf16Uniform(hdy, 1.0, 103);

        const xf = try bf16SliceToF32(alloc, hx);
        defer alloc.free(xf);
        const wf = try bf16SliceToF32(alloc, hw);
        defer alloc.free(wf);
        const dyf = try bf16SliceToF32(alloc, hdy);
        defer alloc.free(dyf);
        const dx_ref = try alloc.alloc(f32, n);
        defer alloc.free(dx_ref);
        const dw_ref = try alloc.alloc(f32, d);
        defer alloc.free(dw_ref);
        cpuRmsNormBwd(xf, wf, dyf, dx_ref, dw_ref, m, d, 1e-6);

        const dx_t = try createFromBf16(ctx, hx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(dx_t);
        const dw_t = try createFromBf16(ctx, hw, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(dw_t);
        const ddy_t = try createFromBf16(ctx, hdy, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(ddy_t);
        const ddx_t = try createEmpty(ctx, &sx, .bf16);
        defer tt.osai_tt_tensor_destroy(ddx_t);
        const ddw_t = try createEmpty(ctx, &sw, .bf16);
        defer tt.osai_tt_tensor_destroy(ddw_t);

        try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, dx_t, dw_t, ddy_t, ddx_t, ddw_t, 1e-6), "rmsnorm_bwd");
        try checkTt(tt.osai_tt_sync(ctx), "sync rmsnorm_bwd");

        const hdx = try alloc.alloc(u16, n);
        defer alloc.free(hdx);
        const hdw = try alloc.alloc(u16, d);
        defer alloc.free(hdw);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ddx_t, hdx.ptr, n), "dl dx");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, ddw_t, hdw.ptr, d), "dl dw");
        const dx_got = try bf16SliceToF32(alloc, hdx);
        defer alloc.free(dx_got);
        const dw_got = try bf16SliceToF32(alloc, hdw);
        defer alloc.free(dw_got);
        reportParity("rmsnorm_bwd dX (128x512)", computeMetrics(dx_ref, dx_got), 0.999, &failures);
        reportParity("rmsnorm_bwd dW (512)", computeMetrics(dw_ref, dw_got), 0.999, &failures);
    }

    // 2. swiglu_bwd (standard + Model-1 SoftSwiGLU, 128x1024)
    {
        const m: usize = 128;
        const ff: usize = 1024;
        const n = m * ff;
        const s = [_]u32{ @intCast(m), @intCast(ff) };

        const hg = try alloc.alloc(u16, n);
        defer alloc.free(hg);
        const hu = try alloc.alloc(u16, n);
        defer alloc.free(hu);
        const hdo = try alloc.alloc(u16, n);
        defer alloc.free(hdo);
        fillBf16Uniform(hg, 3.0, 201);
        fillBf16Uniform(hu, 6.0, 202);
        fillBf16Uniform(hdo, 1.0, 203);

        const gf = try bf16SliceToF32(alloc, hg);
        defer alloc.free(gf);
        const uf = try bf16SliceToF32(alloc, hu);
        defer alloc.free(uf);
        const dof = try bf16SliceToF32(alloc, hdo);
        defer alloc.free(dof);
        const dg_ref = try alloc.alloc(f32, n);
        defer alloc.free(dg_ref);
        const du_ref = try alloc.alloc(f32, n);
        defer alloc.free(du_ref);

        const g_t = try createFromBf16(ctx, hg, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(g_t);
        const u_t = try createFromBf16(ctx, hu, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(u_t);
        const do_t = try createFromBf16(ctx, hdo, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(do_t);
        const dg_t = try createEmpty(ctx, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(dg_t);
        const du_t = try createEmpty(ctx, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(du_t);
        const hdg = try alloc.alloc(u16, n);
        defer alloc.free(hdg);
        const hdu = try alloc.alloc(u16, n);
        defer alloc.free(hdu);

        inline for ([_]bool{ false, true }) |sc| {
            cpuSwiGluBwd(gf, uf, dof, dg_ref, du_ref, sc);
            try checkTt(tt.osai_tt_swiglu_bwd(ctx, g_t, u_t, do_t, dg_t, du_t, @intFromBool(sc)), "swiglu_bwd");
            try checkTt(tt.osai_tt_sync(ctx), "sync swiglu_bwd");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dg_t, hdg.ptr, n), "dl dg");
            try checkTt(tt.osai_tt_tensor_download_bf16(ctx, du_t, hdu.ptr, n), "dl du");
            const dg_got = try bf16SliceToF32(alloc, hdg);
            defer alloc.free(dg_got);
            const du_got = try bf16SliceToF32(alloc, hdu);
            defer alloc.free(du_got);
            const tag = if (sc) "soft_swiglu_bwd" else "swiglu_bwd";
            reportParity(tag ++ " dGate (128x1024)", computeMetrics(dg_ref, dg_got), 0.999, &failures);
            reportParity(tag ++ " dUp   (128x1024)", computeMetrics(du_ref, du_got), 0.999, &failures);
        }
    }

    // 3. ce_fwd_bwd (softcap=30.0, 256x1024)
    {
        const bt: usize = 256;
        const vocab: usize = 1024;
        const n = bt * vocab;
        const s = [_]u32{ @intCast(bt), @intCast(vocab) };
        const hz = try alloc.alloc(u16, n);
        defer alloc.free(hz);
        fillBf16Uniform(hz, 4.0, 301);
        const tgts = try alloc.alloc(u32, bt);
        defer alloc.free(tgts);
        var prng: u64 = 302;
        for (tgts) |*t| t.* = @intCast(splitmix64(&prng) % vocab);

        const zf = try bf16SliceToF32(alloc, hz);
        defer alloc.free(zf);
        const dz_ref = try alloc.alloc(f32, n);
        defer alloc.free(dz_ref);
        const loss_ref = try cpuCeFwdBwd(alloc, zf, tgts, bt, vocab, 30.0, dz_ref);

        const z_t = try createFromBf16(ctx, hz, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(z_t);
        const dz_t = try createEmpty(ctx, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(dz_t);
        var loss_got: f32 = 0.0;
        try checkTt(
            tt.osai_tt_ce_fwd_bwd(ctx, z_t, tgts.ptr, @intCast(bt), @intCast(vocab), 30.0, dz_t, &loss_got),
            "ce_fwd_bwd",
        );
        try checkTt(tt.osai_tt_sync(ctx), "sync ce_fwd_bwd");
        const hdz = try alloc.alloc(u16, n);
        defer alloc.free(hdz);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dz_t, hdz.ptr, n), "dl dz");
        const dz_got = try bf16SliceToF32(alloc, hdz);
        defer alloc.free(dz_got);
        const loss_err = @abs(loss_ref - loss_got);
        const loss_ok = isLossDiffBelow(loss_ref, loss_got, 1e-4);
        std.debug.print("  [{s}] {s:<38} ref={d:.6} got={d:.6} abs={d:.6}\n", .{
            if (loss_ok) "PASS" else "FAIL", "ce_fwd_bwd loss (softcap=30)", loss_ref, loss_got, loss_err,
        });
        if (!loss_ok) failures += 1;
        reportParity("ce_fwd_bwd dLogits (256x1024)", computeMetrics(dz_ref, dz_got), 0.9999, &failures);
    }

    // 4. embed_fwd / embed_bwd (V=1024, T=128, D=256)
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

        try checkTt(tt.osai_tt_embed_fwd(ctx, w_t, toks.ptr, @intCast(bt), @intCast(d), y_t), "embed_fwd");
        try checkTt(tt.osai_tt_embed_bwd(ctx, toks.ptr, @intCast(bt), @intCast(vocab), @intCast(d), dy_t, dw_t), "embed_bwd");
        try checkTt(tt.osai_tt_sync(ctx), "sync embed");
        const hy = try alloc.alloc(u16, bt * d);
        defer alloc.free(hy);
        const hdw = try alloc.alloc(u16, vocab * d);
        defer alloc.free(hdw);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, y_t, hy.ptr, bt * d), "dl embed y");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dw_t, hdw.ptr, vocab * d), "dl embed dw");
        const y_got = try bf16SliceToF32(alloc, hy);
        defer alloc.free(y_got);
        const dw_got = try bf16SliceToF32(alloc, hdw);
        defer alloc.free(dw_got);
        reportParity("embed_fwd (1024x256, T=128)", computeMetrics(y_ref, y_got), 0.9999, &failures);
        reportParity("embed_bwd (1024x256, T=128)", computeMetrics(dw_ref, dw_got), 0.9999, &failures);
    }

    // 5. gqa_causal_fwd_train / gqa_causal_bwd (T=64, H=4, Hkv=2, Dh=64)
    {
        const t_len: usize = 64;
        const h: usize = 4;
        const hkv: usize = 2;
        const dh: usize = 64;
        const q_dim = h * dh;
        const kv_dim = hkv * dh;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));

        const sq = [_]u32{ @intCast(t_len), @intCast(q_dim) };
        const skv = [_]u32{ @intCast(t_len), @intCast(kv_dim) };
        const sp = [_]u32{ 1, @intCast(h), @intCast(t_len), @intCast(t_len) };

        const hq = try alloc.alloc(u16, t_len * q_dim);
        defer alloc.free(hq);
        const hk = try alloc.alloc(u16, t_len * kv_dim);
        defer alloc.free(hk);
        const hv = try alloc.alloc(u16, t_len * kv_dim);
        defer alloc.free(hv);
        const hdo = try alloc.alloc(u16, t_len * q_dim);
        defer alloc.free(hdo);
        fillBf16Uniform(hq, 0.8, 501);
        fillBf16Uniform(hk, 0.8, 502);
        fillBf16Uniform(hv, 0.8, 503);
        fillBf16Uniform(hdo, 0.8, 504);

        const qf = try bf16SliceToF32(alloc, hq);
        defer alloc.free(qf);
        const kf = try bf16SliceToF32(alloc, hk);
        defer alloc.free(kf);
        const vf = try bf16SliceToF32(alloc, hv);
        defer alloc.free(vf);
        const dof = try bf16SliceToF32(alloc, hdo);
        defer alloc.free(dof);
        const o_ref = try alloc.alloc(f32, t_len * q_dim);
        defer alloc.free(o_ref);
        const p_ref = try alloc.alloc(f32, h * t_len * t_len);
        defer alloc.free(p_ref);
        const dq_ref = try alloc.alloc(f32, t_len * q_dim);
        defer alloc.free(dq_ref);
        const dk_ref = try alloc.alloc(f32, t_len * kv_dim);
        defer alloc.free(dk_ref);
        const dv_ref = try alloc.alloc(f32, t_len * kv_dim);
        defer alloc.free(dv_ref);

        try cpuGqaCausalFwd(alloc, qf, kf, vf, o_ref, p_ref, t_len, h, hkv, dh, scale);
        try cpuGqaCausalBwd(alloc, qf, kf, vf, p_ref, dof, dq_ref, dk_ref, dv_ref, t_len, h, hkv, dh, scale);

        const q_t = try createFromBf16(ctx, hq, &sq, .bf16);
        defer tt.osai_tt_tensor_destroy(q_t);
        const k_t = try createFromBf16(ctx, hk, &skv, .bf16);
        defer tt.osai_tt_tensor_destroy(k_t);
        const v_t = try createFromBf16(ctx, hv, &skv, .bf16);
        defer tt.osai_tt_tensor_destroy(v_t);
        const o_t = try createEmpty(ctx, &sq, .bf16);
        defer tt.osai_tt_tensor_destroy(o_t);
        const p_t = try createEmpty(ctx, &sp, .bf16);
        defer tt.osai_tt_tensor_destroy(p_t);
        const do_t = try createFromBf16(ctx, hdo, &sq, .bf16);
        defer tt.osai_tt_tensor_destroy(do_t);
        const dq_t = try createEmpty(ctx, &sq, .bf16);
        defer tt.osai_tt_tensor_destroy(dq_t);
        const dk_t = try createEmpty(ctx, &skv, .bf16);
        defer tt.osai_tt_tensor_destroy(dk_t);
        const dv_t = try createEmpty(ctx, &skv, .bf16);
        defer tt.osai_tt_tensor_destroy(dv_t);

        try checkTt(
            tt.osai_tt_gqa_causal_fwd_train(ctx, q_t, k_t, v_t, o_t, p_t, @intCast(h), @intCast(hkv), @intCast(dh), scale),
            "gqa_causal_fwd_train",
        );
        try checkTt(
            tt.osai_tt_gqa_causal_bwd(ctx, q_t, k_t, v_t, p_t, do_t, dq_t, dk_t, dv_t, @intCast(h), @intCast(hkv), @intCast(dh), scale),
            "gqa_causal_bwd",
        );
        try checkTt(tt.osai_tt_sync(ctx), "sync gqa");

        const ho = try alloc.alloc(u16, t_len * q_dim);
        defer alloc.free(ho);
        const hdq = try alloc.alloc(u16, t_len * q_dim);
        defer alloc.free(hdq);
        const hdk = try alloc.alloc(u16, t_len * kv_dim);
        defer alloc.free(hdk);
        const hdv = try alloc.alloc(u16, t_len * kv_dim);
        defer alloc.free(hdv);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, o_t, ho.ptr, ho.len), "dl gqa o");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dq_t, hdq.ptr, hdq.len), "dl gqa dq");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dk_t, hdk.ptr, hdk.len), "dl gqa dk");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dv_t, hdv.ptr, hdv.len), "dl gqa dv");

        const o_got = try bf16SliceToF32(alloc, ho);
        defer alloc.free(o_got);
        const dq_got = try bf16SliceToF32(alloc, hdq);
        defer alloc.free(dq_got);
        const dk_got = try bf16SliceToF32(alloc, hdk);
        defer alloc.free(dk_got);
        const dv_got = try bf16SliceToF32(alloc, hdv);
        defer alloc.free(dv_got);
        reportParity("gqa_causal_fwd (T=64 H=4 Hkv=2)", computeMetrics(o_ref, o_got), 0.999, &failures);
        reportParity("gqa_causal_bwd dQ (T=64 H=4 Hkv=2)", computeMetrics(dq_ref, dq_got), 0.999, &failures);
        reportParity("gqa_causal_bwd dK (T=64 H=4 Hkv=2)", computeMetrics(dk_ref, dk_got), 0.999, &failures);
        reportParity("gqa_causal_bwd dV (T=64 H=4 Hkv=2)", computeMetrics(dv_ref, dv_got), 0.999, &failures);
    }

    // 5b. rope_half_split_fwd / rope_half_split_bwd (in-place, tile-aligned T=64 & unaligned T=31)
    inline for ([_]usize{ 64, 31 }) |t_len| {
        const h: usize = 4;
        const dh: usize = 64;
        const row_dim = h * dh;
        const theta: f32 = 10000.0;
        const s = [_]u32{ @intCast(t_len), @intCast(row_dim) };

        const hx = try alloc.alloc(u16, t_len * row_dim);
        defer alloc.free(hx);
        const hdy = try alloc.alloc(u16, t_len * row_dim);
        defer alloc.free(hdy);
        fillBf16Uniform(hx, 1.5, 601 + t_len);
        fillBf16Uniform(hdy, 1.5, 701 + t_len);

        const y_ref = try bf16SliceToF32(alloc, hx);
        defer alloc.free(y_ref);
        const dx_ref = try bf16SliceToF32(alloc, hdy);
        defer alloc.free(dx_ref);
        cpuApplyRopeHalfSplitInplace(y_ref, t_len, h, dh, theta);
        cpuApplyRopeHalfSplitBwdInplace(dx_ref, t_len, h, dh, theta);

        const x_t = try createFromBf16(ctx, hx, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(x_t);
        const dy_t = try createFromBf16(ctx, hdy, &s, .bf16);
        defer tt.osai_tt_tensor_destroy(dy_t);

        try checkTt(tt.osai_tt_rope_half_split_fwd(ctx, x_t, x_t, @intCast(h), @intCast(dh), theta), "rope_half_split_fwd");
        try checkTt(tt.osai_tt_rope_half_split_bwd(ctx, dy_t, dy_t, @intCast(h), @intCast(dh), theta), "rope_half_split_bwd");
        try checkTt(tt.osai_tt_sync(ctx), "sync rope");

        const hy = try alloc.alloc(u16, t_len * row_dim);
        defer alloc.free(hy);
        const hdx = try alloc.alloc(u16, t_len * row_dim);
        defer alloc.free(hdx);
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, x_t, hy.ptr, hy.len), "dl rope fwd");
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, dy_t, hdx.ptr, hdx.len), "dl rope bwd");
        const y_got = try bf16SliceToF32(alloc, hy);
        defer alloc.free(y_got);
        const dx_got = try bf16SliceToF32(alloc, hdx);
        defer alloc.free(dx_got);

        const fwd_label = if (t_len == 64) "rope_half_split_fwd (T=64 H=4 Dh=64)" else "rope_half_split_fwd (T=31 H=4 Dh=64)";
        const bwd_label = if (t_len == 64) "rope_half_split_bwd (T=64 H=4 Dh=64)" else "rope_half_split_bwd (T=31 H=4 Dh=64)";
        reportParity(fwd_label, computeMetrics(y_ref, y_got), 0.9999, &failures);
        reportParity(bwd_label, computeMetrics(dx_ref, dx_got), 0.9999, &failures);
    }

    // 6. End-to-end Looped Transformer backward gradient parity (always verify >= Looped-2 in BF16!)
    const check_passes: usize = if (loop_passes >= 2) loop_passes else 2;
    try runLoopedParityCheck(alloc, ctx, check_passes, .bf16, 0.999, &failures);
    if (dtype == .bfp8) {
        // Also report live BFP8_B HiFi2 looped gradient cosine similarity
        try runLoopedParityCheck(alloc, ctx, check_passes, .bfp8, 0.95, &failures);
    }

    std.debug.print("--- [Parity] Complete: {d} failures ---\n\n", .{failures});
    return failures == 0;
}

// ============================================================================
// Checkpoint Export via Zeller's Pure-Zig safetensors_writer.zig
// ============================================================================

const CheckpointBuffers = struct {
    specs: []stw.TensorSpec,
    bf16_bufs: [][]u16,
    shapes: [][2]usize,
    inited: usize = 0,

    fn deinit(self: *CheckpointBuffers, alloc: std.mem.Allocator) void {
        for (self.bf16_bufs[0..self.inited]) |b| alloc.free(b);
        alloc.free(self.bf16_bufs);
        alloc.free(self.shapes);
        alloc.free(self.specs);
    }
};

fn downloadParamBf16(ctx: *tt.OsaiTtCtx, tensor: *const tt.OsaiTtTensor, out_buf: []u16) !void {
    try checkTt(tt.osai_tt_tensor_download_bf16(ctx, tensor, out_buf.ptr, out_buf.len), "dl ckpt param");
}

fn prepareCheckpointBuffers(
    alloc: std.mem.Allocator,
    all_params: []const *const Param,
    download_ctx: anytype,
    comptime download_fn: fn (@TypeOf(download_ctx), *const tt.OsaiTtTensor, []u16) anyerror!void,
) !CheckpointBuffers {
    const specs = try alloc.alloc(stw.TensorSpec, all_params.len);
    errdefer alloc.free(specs);
    const bf16_bufs = try alloc.alloc([]u16, all_params.len);
    errdefer alloc.free(bf16_bufs);
    const shapes = try alloc.alloc([2]usize, all_params.len);
    errdefer alloc.free(shapes);

    var inited: usize = 0;
    errdefer for (bf16_bufs[0..inited]) |b| alloc.free(b);

    for (all_params, 0..) |p, idx| {
        const bf16_buf = try alloc.alloc(u16, p.elems);
        errdefer alloc.free(bf16_buf);
        try download_fn(download_ctx, p.master, bf16_buf);
        bf16_bufs[idx] = bf16_buf;
        inited += 1;
        shapes[idx] = p.shape;
        specs[idx] = .{
            .name = p.name,
            .dtype = .BF16,
            .shape = shapes[idx][0..p.rank],
            .bytes = std.mem.sliceAsBytes(bf16_buf),
        };
    }

    return .{
        .specs = specs,
        .bf16_bufs = bf16_bufs,
        .shapes = shapes,
        .inited = inited,
    };
}

fn saveCheckpoint(
    alloc: std.mem.Allocator,
    ctx: *tt.OsaiTtCtx,
    ckpt_path: []const u8,
    all_params: []const *const Param,
    mcfg: ModelConfig,
    args: TrainArgs,
    loss_start: f32,
    loss_end: f32,
) !void {
    var prepared = try prepareCheckpointBuffers(alloc, all_params, ctx, downloadParamBf16);
    defer prepared.deinit(alloc);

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
    const s_nheads = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.n_heads});
    defer alloc.free(s_nheads);
    const s_nkv = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.n_kv_heads});
    defer alloc.free(s_nkv);
    const s_head_dim = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.head_dim});
    defer alloc.free(s_head_dim);
    const s_vocab = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.vocab_size});
    defer alloc.free(s_vocab);
    const s_rope_theta = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.rope_theta});
    defer alloc.free(s_rope_theta);
    const s_rms_eps = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.rms_eps});
    defer alloc.free(s_rms_eps);
    const s_softcap = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.logit_softcap});
    defer alloc.free(s_softcap);
    const s_steps = try std.fmt.allocPrint(alloc, "{d}", .{args.steps});
    defer alloc.free(s_steps);
    const s_lstart = try std.fmt.allocPrint(alloc, "{d:.6}", .{loss_start});
    defer alloc.free(s_lstart);
    const s_lend = try std.fmt.allocPrint(alloc, "{d:.6}", .{loss_end});
    defer alloc.free(s_lend);

    const meta = [_]stw.MetaEntry{
        .{ .key = "format", .value = "pt" },
        .{ .key = "engine", .value = "zeller-tt" },
        .{ .key = "layout", .value = "zeller_tt_in_out" },
        .{ .key = "pos_encoding", .value = "rope_half_split" },
        .{ .key = "rope_theta", .value = s_rope_theta },
        .{ .key = "dtype", .value = args.dtype.asStr() },
        .{ .key = "layers", .value = s_layers },
        .{ .key = "loop_passes", .value = s_passes },
        .{ .key = "effective_layers", .value = s_leff },
        .{ .key = "d_model", .value = s_dmodel },
        .{ .key = "d_ff", .value = s_dff },
        .{ .key = "n_heads", .value = s_nheads },
        .{ .key = "n_kv_heads", .value = s_nkv },
        .{ .key = "head_dim", .value = s_head_dim },
        .{ .key = "vocab_size", .value = s_vocab },
        .{ .key = "rms_eps", .value = s_rms_eps },
        .{ .key = "softcap", .value = s_softcap },
        .{ .key = "use_soft_swiglu", .value = if (mcfg.use_soft_swiglu) "1" else "0" },
        .{ .key = "steps", .value = s_steps },
        .{ .key = "loss_start", .value = s_lstart },
        .{ .key = "loss_end", .value = s_lend },
    };

    try stw.writeSafetensorsFile(alloc, ckpt_path, prepared.specs, &meta);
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
                    "[--n-heads 0] [--n-kv-heads 0] [--seq 256] [--vocab 1024] [--steps 30] " ++
                    "[--warmup-steps 0] [--grad-clip 0] [--precision bf16|bfp8] [--dtype bf16|bfp8] " ++
                    "[--lr 1e-3] [--wd 0.01] [--rope-theta 10000] [--softcap 30] [--use-soft-swiglu 1] [--seed 42] " ++
                    "[--data-bin shard.bin] [--save-ckpt path.safetensors] [--parity-check] [--log-steps]\n",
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

    const t_len: u32 = @intCast(args.seq);
    const d: u32 = @intCast(mcfg.d_model);
    const ff: u32 = @intCast(mcfg.d_ff);
    const v: u32 = @intCast(mcfg.vocab_size);
    const h: u32 = @intCast(mcfg.n_heads);
    const q_dim: u32 = @intCast(mcfg.qDim());
    const kv_dim: u32 = @intCast(mcfg.kvDim());
    const exec_dt: tt.DType = args.dtype.ttDType();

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

    std.debug.print(
        "[zeller_tt_train] Device: {s} | Grid: {d}x{d} ({d} Tensix) | DRAM: {d:.2} GiB ({d} ch) | AI Clock: {d} MHz\n",
        .{ dev_name, grid_x, grid_y, grid_x * grid_y, dram_gb, n_dram_ch, ai_mhz },
    );

    var parity_ok: ?bool = null;
    if (args.parity_check) {
        const ok = try runLiveParityChecks(alloc, ctx, args.loop_passes, args.dtype);
        parity_ok = ok;
        if (!ok) return error.ParityCheckFailed;
    }

    if (args.steps == 0) {
        const stdout = std.io.getStdOut().writer();
        try stdout.print(
            "{{\"engine\":\"zeller-tt\",\"device\":\"{s}\",\"grid\":\"{d}x{d}\",\"tensix_cores\":{d}," ++
                "\"dram_gb\":{d:.2},\"ai_clock_mhz\":{d},\"precision\":\"{s}\",\"dtype\":\"{s}\"," ++
                "\"pos_encoding\":\"rope_half_split\",\"rope_theta\":{d}," ++
                "\"loop_passes\":{d},\"effective_layers\":{d},\"steps\":0,\"parity_ok\":{s},\"parity_status\":\"{s}\"}}\n",
            .{ dev_name, grid_x, grid_y, grid_x * grid_y, dram_gb, ai_mhz, args.dtype.asStr(), args.dtype.asStr(), mcfg.rope_theta, mcfg.n_passes, exec_len, parityOkJson(parity_ok), parityStatusStr(parity_ok) },
        );
        return;
    }

    // Allocate & deterministically initialize model parameters (F32 master + exec + BF16 grad + F32 m/v)
    const max_init_len = @max(
        @max(@as(usize, v) * d, @as(usize, d) * ff),
        @max(@as(usize, d) * q_dim, @as(usize, d) * d),
    );
    const init_buf = try alloc.alloc(u16, max_init_len);
    defer alloc.free(init_buf);
    const ones_d = try alloc.alloc(u16, d);
    defer alloc.free(ones_d);
    for (ones_d) |*o| o.* = f32ToBf16Rn(1.0);

    const w_std: f32 = 0.02;
    const res_std: f32 = w_std / @sqrt(@as(f32, @floatFromInt(2 * exec_len)));

    const s_vd = [_]u32{ v, d };
    const s_dv = [_]u32{ d, v };
    const s_d = [_]u32{d};
    const s_dq = [_]u32{ d, q_dim };
    const s_dkv = [_]u32{ d, kv_dim };
    const s_qd = [_]u32{ q_dim, d };
    const s_dff = [_]u32{ d, ff };
    const s_ffd = [_]u32{ ff, d };

    fillBf16Normal(init_buf[0 .. @as(usize, v) * d], w_std, args.seed +% 1);
    var tok_emb = try Param.init(alloc, ctx, "embed_tokens.weight", &s_vd, init_bf16_slice(init_buf, @as(usize, v) * d), .bf16);
    defer tok_emb.deinit(alloc);

    const layers = try alloc.alloc(LayerParams, args.layers);
    var n_layers_inited: usize = 0;
    defer {
        for (layers[0..n_layers_inited]) |*lp| lp.deinit(alloc);
        alloc.free(layers);
    }

    for (0..args.layers) |l| {
        const base_seed = args.seed +% @as(u64, @intCast((l + 1) * 100));
        const n_an = try std.fmt.allocPrint(alloc, "layers.{d}.input_layernorm.weight", .{l});
        defer alloc.free(n_an);
        const n_wq = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.q_proj.weight", .{l});
        defer alloc.free(n_wq);
        const n_wk = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.k_proj.weight", .{l});
        defer alloc.free(n_wk);
        const n_wv = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.v_proj.weight", .{l});
        defer alloc.free(n_wv);
        const n_wo = try std.fmt.allocPrint(alloc, "layers.{d}.self_attn.o_proj.weight", .{l});
        defer alloc.free(n_wo);
        const n_mn = try std.fmt.allocPrint(alloc, "layers.{d}.post_attention_layernorm.weight", .{l});
        defer alloc.free(n_mn);
        const n_wg = try std.fmt.allocPrint(alloc, "layers.{d}.mlp.gate_proj.weight", .{l});
        defer alloc.free(n_wg);
        const n_wu = try std.fmt.allocPrint(alloc, "layers.{d}.mlp.up_proj.weight", .{l});
        defer alloc.free(n_wu);
        const n_wd = try std.fmt.allocPrint(alloc, "layers.{d}.mlp.down_proj.weight", .{l});
        defer alloc.free(n_wd);

        var lp: LayerParams = undefined;
        lp.attn_norm = try Param.init(alloc, ctx, n_an, &s_d, ones_d, .bf16);
        errdefer lp.attn_norm.deinit(alloc);

        fillBf16Normal(init_buf[0 .. @as(usize, d) * q_dim], w_std, base_seed +% 1);
        lp.wq = try Param.init(alloc, ctx, n_wq, &s_dq, init_buf[0 .. @as(usize, d) * q_dim], exec_dt);
        errdefer lp.wq.deinit(alloc);

        fillBf16Normal(init_buf[0 .. @as(usize, d) * kv_dim], w_std, base_seed +% 2);
        lp.wk = try Param.init(alloc, ctx, n_wk, &s_dkv, init_buf[0 .. @as(usize, d) * kv_dim], exec_dt);
        errdefer lp.wk.deinit(alloc);

        fillBf16Normal(init_buf[0 .. @as(usize, d) * kv_dim], w_std, base_seed +% 3);
        lp.wv = try Param.init(alloc, ctx, n_wv, &s_dkv, init_buf[0 .. @as(usize, d) * kv_dim], exec_dt);
        errdefer lp.wv.deinit(alloc);

        fillBf16Normal(init_buf[0 .. @as(usize, q_dim) * d], res_std, base_seed +% 4);
        lp.wo = try Param.init(alloc, ctx, n_wo, &s_qd, init_buf[0 .. @as(usize, q_dim) * d], exec_dt);
        errdefer lp.wo.deinit(alloc);

        lp.mlp_norm = try Param.init(alloc, ctx, n_mn, &s_d, ones_d, .bf16);
        errdefer lp.mlp_norm.deinit(alloc);

        fillBf16Normal(init_buf[0 .. @as(usize, d) * ff], w_std, base_seed +% 5);
        lp.w_gate = try Param.init(alloc, ctx, n_wg, &s_dff, init_buf[0 .. @as(usize, d) * ff], exec_dt);
        errdefer lp.w_gate.deinit(alloc);

        fillBf16Normal(init_buf[0 .. @as(usize, d) * ff], w_std, base_seed +% 6);
        lp.w_up = try Param.init(alloc, ctx, n_wu, &s_dff, init_buf[0 .. @as(usize, d) * ff], exec_dt);
        errdefer lp.w_up.deinit(alloc);

        fillBf16Normal(init_buf[0 .. @as(usize, ff) * d], res_std, base_seed +% 7);
        lp.w_down = try Param.init(alloc, ctx, n_wd, &s_ffd, init_buf[0 .. @as(usize, ff) * d], exec_dt);
        errdefer lp.w_down.deinit(alloc);

        layers[l] = lp;
        n_layers_inited += 1;
    }

    var final_norm = try Param.init(alloc, ctx, "norm.weight", &s_d, ones_d, .bf16);
    defer final_norm.deinit(alloc);

    fillBf16Normal(init_buf[0 .. @as(usize, d) * v], w_std, args.seed +% 9999);
    var lm_head = try Param.init(alloc, ctx, "lm_head.weight", &s_dv, init_buf[0 .. @as(usize, d) * v], exec_dt);
    defer lm_head.deinit(alloc);

    // Collect flat parameter list for grad clipping, AdamW & checkpoint export
    const total_param_tensors = 3 + args.layers * 9;
    const all_params = try alloc.alloc(*Param, total_param_tensors);
    defer alloc.free(all_params);
    var pi: usize = 0;
    all_params[pi] = &tok_emb;
    pi += 1;
    for (layers) |*lp| {
        all_params[pi] = &lp.attn_norm;
        pi += 1;
        all_params[pi] = &lp.wq;
        pi += 1;
        all_params[pi] = &lp.wk;
        pi += 1;
        all_params[pi] = &lp.wv;
        pi += 1;
        all_params[pi] = &lp.wo;
        pi += 1;
        all_params[pi] = &lp.mlp_norm;
        pi += 1;
        all_params[pi] = &lp.w_gate;
        pi += 1;
        all_params[pi] = &lp.w_up;
        pi += 1;
        all_params[pi] = &lp.w_down;
        pi += 1;
    }
    all_params[pi] = &final_norm;
    pi += 1;
    all_params[pi] = &lm_head;
    pi += 1;
    std.debug.assert(pi == total_param_tensors);

    var param_elems: u64 = 0;
    for (all_params) |p| param_elems += p.elems;

    // Allocate one LayerActs per virtual execution step (preserves activations across looped passes!)
    const acts = try alloc.alloc(LayerActs, exec_len);
    var n_acts_inited: usize = 0;
    defer {
        for (acts[0..n_acts_inited]) |*la| la.deinit();
        alloc.free(acts);
    }
    for (0..exec_len) |s| {
        acts[s] = try LayerActs.init(ctx, t_len, d, q_dim, kv_dim, ff, h);
        n_acts_inited += 1;
    }

    var scratch = try TrainScratch.init(ctx, mcfg, args.seq, args.dtype, exec_len > args.layers);
    defer scratch.deinit();
    const grad_written = try alloc.alloc(bool, args.layers);
    defer alloc.free(grad_written);

    // Optional streaming raw little-endian u32 .bin token shard; deterministic synthetic motif by default
    const input_tokens = try alloc.alloc(u32, args.seq);
    defer alloc.free(input_tokens);
    const target_tokens = try alloc.alloc(u32, args.seq);
    defer alloc.free(target_tokens);
    var shard_opt: ?ShardStream = if (args.data_bin) |p| try ShardStream.init(alloc, p, args.seq) else null;
    defer if (shard_opt) |*sh| sh.deinit(alloc);
    if (shard_opt == null) {
        buildSyntheticTokens(input_tokens, target_tokens, args.vocab, args.seed);
    }

    std.debug.print(
        "[zeller_tt_train] Model: L={d} (passes={d}, core=[{d}..{d}), L_eff={d}) D={d} FF={d} H={d} Hkv={d} Dh={d} T={d} V={d} params={d} (cfg_total={d}) precision={s} lr={d:.5} warmup={d} clip={d:.2} steps={d}\n",
        .{
            mcfg.n_layers,
            mcfg.n_passes,
            mcfg.core_start,
            mcfg.core_end,
            exec_len,
            mcfg.d_model,
            mcfg.d_ff,
            mcfg.n_heads,
            mcfg.n_kv_heads,
            mcfg.head_dim,
            args.seq,
            mcfg.vocab_size,
            param_elems,
            mcfg.totalParams(),
            args.dtype.asStr(),
            args.lr,
            args.warmup_steps,
            args.grad_clip,
            args.steps,
        },
    );

    var loss_start: f32 = 0.0;
    var loss_end: f32 = 0.0;
    var loss_min: f32 = std.math.inf(f32);
    var lr_final: f32 = args.lr;
    var grad_norm_last: f32 = 0.0;
    var grad_norm_max: f32 = 0.0;
    var total_ns: u64 = 0;
    var steady_ns: u64 = 0;
    var steady_steps: usize = 0;

    for (0..args.steps) |step_idx| {
        if (shard_opt) |*sh| {
            try sh.nextBatch(input_tokens, target_tokens, args.vocab);
        }
        const eff_lr = computeLr(args.lr, step_idx, args.steps, args.warmup_steps);
        lr_final = eff_lr;

        const t0 = try std.time.Instant.now();

        const loss = try runTrainStepFwdBwd(
            ctx,
            mcfg,
            exec_sched,
            &tok_emb,
            layers,
            &final_norm,
            &lm_head,
            acts,
            &scratch,
            grad_written,
            input_tokens,
            target_tokens,
            args.dtype,
        );
        if (step_idx == 0) loss_start = loss;
        loss_end = loss;
        if (loss < loss_min) loss_min = loss;

        const gnorm = try clipGradsOnDevice(ctx, all_params, args.grad_clip);
        grad_norm_last = gnorm;
        if (gnorm > grad_norm_max) grad_norm_max = gnorm;

        // ---------------- On-Device AdamW Step ----------------
        const step_1based: u32 = @intCast(step_idx + 1);
        for (all_params) |p| {
            try p.stepAdamW(ctx, args, eff_lr, step_1based);
        }
        try checkTt(tt.osai_tt_sync(ctx), "sync step");

        const t1 = try std.time.Instant.now();
        const dt_ns = t1.since(t0);
        total_ns += dt_ns;
        if (step_idx > 0 or args.steps == 1) {
            steady_ns += dt_ns;
            steady_steps += 1;
        }
        if (args.log_steps) {
            std.debug.print(
                "{{\"step\":{d},\"loss\":{d:.6},\"lr\":{d:.6},\"grad_norm\":{d:.4},\"step_ms\":{d:.2}}}\n",
                .{ step_1based, loss, eff_lr, gnorm, @as(f64, @floatFromInt(dt_ns)) / 1.0e6 },
            );
        }
    }

    const total_ms: f64 = @as(f64, @floatFromInt(total_ns)) / 1.0e6;
    const step_ms: f64 = if (steady_steps > 0)
        (@as(f64, @floatFromInt(steady_ns)) / @as(f64, @floatFromInt(steady_steps))) / 1.0e6
    else
        0.0;
    const tok_per_s: f64 = if (step_ms > 0.0)
        (@as(f64, @floatFromInt(args.seq)) / (step_ms * 1.0e-3))
    else
        0.0;

    var ckpt_saved = false;
    if (args.save_ckpt) |path| {
        const const_params = try alloc.alloc(*const Param, all_params.len);
        defer alloc.free(const_params);
        for (all_params, 0..) |p, idx| const_params[idx] = p;
        try saveCheckpoint(alloc, ctx, path, const_params, mcfg, args, loss_start, loss_end);
        ckpt_saved = true;
    }

    const stdout = std.io.getStdOut().writer();
    try stdout.print(
        "{{\"engine\":\"zeller-tt\",\"device\":\"{s}\",\"grid\":\"{d}x{d}\",\"tensix_cores\":{d}," ++
            "\"dram_gb\":{d:.2},\"ai_clock_mhz\":{d},\"precision\":\"{s}\",\"dtype\":\"{s}\"," ++
            "\"layers\":{d},\"loop_passes\":{d},\"core_start\":{d},\"core_end\":{d},\"effective_layers\":{d}," ++
            "\"d_model\":{d},\"d_ff\":{d},\"n_heads\":{d},\"n_kv_heads\":{d},\"head_dim\":{d},",
        .{
            dev_name,
            grid_x,
            grid_y,
            grid_x * grid_y,
            dram_gb,
            ai_mhz,
            args.dtype.asStr(),
            args.dtype.asStr(),
            mcfg.n_layers,
            mcfg.n_passes,
            mcfg.core_start,
            mcfg.core_end,
            exec_len,
            mcfg.d_model,
            mcfg.d_ff,
            mcfg.n_heads,
            mcfg.n_kv_heads,
            mcfg.head_dim,
        },
    );
    try stdout.print(
        "\"seq\":{d},\"vocab\":{d},\"params\":{d},\"steps\":{d},\"warmup_steps\":{d}," ++
            "\"grad_clip\":{d:.4},\"grad_norm_last\":{d:.4},\"grad_norm_max\":{d:.4}," ++
            "\"lr\":{d:.6},\"lr_final\":{d:.6}," ++
            "\"step_ms\":{d:.2},\"tok_per_s\":{d:.1},\"total_ms\":{d:.1}," ++
            "\"loss_start\":{d:.6},\"loss_end\":{d:.6},\"loss_min\":{d:.6}," ++
            "\"pos_encoding\":\"rope_half_split\",\"rope_theta\":{d}," ++
            "\"parity_ok\":{s},\"parity_status\":\"{s}\",\"ckpt_saved\":{}",
        .{
            args.seq,
            mcfg.vocab_size,
            param_elems,
            args.steps,
            args.warmup_steps,
            args.grad_clip,
            grad_norm_last,
            grad_norm_max,
            args.lr,
            lr_final,
            step_ms,
            tok_per_s,
            total_ms,
            loss_start,
            loss_end,
            loss_min,
            mcfg.rope_theta,
            parityOkJson(parity_ok),
            parityStatusStr(parity_ok),
            ckpt_saved,
        },
    );
    if (args.data_bin) |p| {
        try stdout.print(",\"data_bin\":\"{s}\"", .{p});
    }
    if (args.save_ckpt) |path| {
        try stdout.print(",\"ckpt_path\":\"{s}\"", .{path});
    }
    try stdout.print("}}\n", .{});
}

fn init_bf16_slice(buf: []u16, len: usize) []const u16 {
    return buf[0..len];
}

// ============================================================================
// Pure-Zig CPU Unit Tests (zero GPU / zero libosai_tt.so required)
// ============================================================================

test "BF16 roundtrip and CLI argument parsing" {
    const samples = [_]f32{ 0.0, -0.0, 1.0, -2.5, 3.1415927, 1e-6, 42.25 };
    for (samples) |x| {
        const b = f32ToBf16Rn(x);
        const y = bf16ToF32(b);
        if (x == 0.0) {
            try std.testing.expectEqual(@as(f32, 0.0), y);
        } else {
            try std.testing.expectApproxEqRel(x, y, 0.01);
        }
    }

    const argv = [_][]const u8{
        "--layers", "4", "--d-model", "512", "--d-ff", "1024",
        "--seq", "256", "--vocab", "1024", "--steps", "30",
        "--dtype", "bfp8", "--lr", "2e-3", "--save-ckpt", "out.safetensors",
        "--parity-check",
    };
    const parsed = try parseArgs(&argv);
    try std.testing.expectEqual(@as(usize, 4), parsed.layers);
    try std.testing.expectEqual(@as(usize, 512), parsed.d_model);
    try std.testing.expectEqual(@as(usize, 1024), parsed.d_ff);
    try std.testing.expectEqual(TrainDType.bfp8, parsed.dtype);
    try std.testing.expectEqual(tt.DType.bfp8_b, parsed.dtype.ttDType());
    try std.testing.expectEqual(tt.MathFidelity.hifi2, parsed.dtype.fidelity());
    try std.testing.expect(parsed.parity_check);
    try std.testing.expectEqualStrings("out.safetensors", parsed.save_ckpt.?);

    const mcfg = try parsed.resolveModelConfig();
    try std.testing.expectEqual(@as(usize, 8), mcfg.n_heads);
    try std.testing.expectEqual(@as(usize, 4), mcfg.n_kv_heads);
    try std.testing.expectEqual(@as(usize, 64), mcfg.head_dim);
    try std.testing.expect(mcfg.totalParams() > 10_000_000);
}

test "CPU RMSNorm backward matches finite differences" {
    const m: usize = 3;
    const d: usize = 5;
    const eps: f32 = 1e-5;
    const x = [_]f32{ 0.4, -1.2, 0.7, 0.9, -0.3, -0.8, 0.2, 1.5, -0.6, 0.1, 1.1, -0.5, 0.3, -1.0, 0.8 };
    const w = [_]f32{ 1.1, -0.7, 0.9, 1.3, 0.6 };
    const dy = [_]f32{ 0.2, -0.4, 0.5, -0.1, 0.3, 0.6, -0.2, 0.1, 0.4, -0.5, -0.3, 0.7, -0.2, 0.8, 0.1 };

    var dx: [m * d]f32 = undefined;
    var dw: [d]f32 = undefined;
    cpuRmsNormBwd(&x, &w, &dy, &dx, &dw, m, d, eps);

    const h: f32 = 1e-3;
    for (0..(m * d)) |i| {
        var xp = x;
        var xm = x;
        xp[i] += h;
        xm[i] -= h;
        var yp: [m * d]f32 = undefined;
        var ym: [m * d]f32 = undefined;
        cpuRmsNormFwd(&xp, &w, &yp, m, d, eps);
        cpuRmsNormFwd(&xm, &w, &ym, m, d, eps);
        var fd: f64 = 0.0;
        for (0..(m * d)) |k| fd += @as(f64, dy[k]) * (@as(f64, yp[k] - ym[k]) / (2.0 * h));
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(fd)), dx[i], 2e-3);
    }
    for (0..d) |i| {
        var wp = w;
        var wm = w;
        wp[i] += h;
        wm[i] -= h;
        var yp: [m * d]f32 = undefined;
        var ym: [m * d]f32 = undefined;
        cpuRmsNormFwd(&x, &wp, &yp, m, d, eps);
        cpuRmsNormFwd(&x, &wm, &ym, m, d, eps);
        var fd: f64 = 0.0;
        for (0..(m * d)) |k| fd += @as(f64, dy[k]) * (@as(f64, yp[k] - ym[k]) / (2.0 * h));
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(fd)), dw[i], 2e-3);
    }
}

test "CPU SwiGLU and SoftSwiGLU backward match finite differences" {
    const g = [_]f32{ -3.5, -0.8, 0.2, 1.7, 5.2, -1.1 };
    const u = [_]f32{ 2.0, -4.5, 1.3, 18.0, -12.0, 0.4 };
    const dout = [_]f32{ 0.3, -0.7, 1.1, -0.2, 0.5, 0.9 };
    const h: f32 = 1e-3;

    inline for ([_]bool{ false, true }) |sc| {
        var dg: [6]f32 = undefined;
        var du: [6]f32 = undefined;
        cpuSwiGluBwd(&g, &u, &dout, &dg, &du, sc);
        for (0..6) |i| {
            var gp = g;
            var gm = g;
            gp[i] += h;
            gm[i] -= h;
            var yp: [6]f32 = undefined;
            var ym: [6]f32 = undefined;
            cpuSwiGluFwd(&gp, &u, &yp, sc);
            cpuSwiGluFwd(&gm, &u, &ym, sc);
            const fdg = dout[i] * ((yp[i] - ym[i]) / (2.0 * h));
            try std.testing.expectApproxEqAbs(fdg, dg[i], 5e-3);

            var up = u;
            var um = u;
            up[i] += h;
            um[i] -= h;
            cpuSwiGluFwd(&g, &up, &yp, sc);
            cpuSwiGluFwd(&g, &um, &ym, sc);
            const fdu = dout[i] * ((yp[i] - ym[i]) / (2.0 * h));
            try std.testing.expectApproxEqAbs(fdu, du[i], 5e-3);
        }
    }
}

test "CPU Softcap CE loss & gradient match finite differences" {
    const alloc = std.testing.allocator;
    const bt: usize = 3;
    const vocab: usize = 5;
    const logits = [_]f32{
        0.5, -1.2, 2.3, 0.1, -0.4,
        -2.0, 1.5, 0.2, 3.1, -0.9,
        1.1, 0.4, -0.7, -1.5, 2.2,
    };
    const targets = [_]u32{ 2, 3, 4 };
    var dz: [bt * vocab]f32 = undefined;
    var tmp: [bt * vocab]f32 = undefined;
    const h: f32 = 1e-3;

    inline for ([_]f32{ 0.0, 30.0 }) |cap| {
        const loss = try cpuCeFwdBwd(alloc, &logits, &targets, bt, vocab, cap, &dz);
        try std.testing.expect(loss > 0.0 and std.math.isFinite(loss));
        for (0..(bt * vocab)) |i| {
            var lp = logits;
            var lm = logits;
            lp[i] += h;
            lm[i] -= h;
            const loss_p = try cpuCeFwdBwd(alloc, &lp, &targets, bt, vocab, cap, &tmp);
            const loss_m = try cpuCeFwdBwd(alloc, &lm, &targets, bt, vocab, cap, &tmp);
            const fd = (loss_p - loss_m) / (2.0 * h);
            try std.testing.expectApproxEqAbs(fd, dz[i], 1e-3);
        }
    }
}

test "CPU GQA causal attention backward matches finite differences" {
    const alloc = std.testing.allocator;
    const t_len: usize = 4;
    const h: usize = 4;
    const hkv: usize = 2;
    const dh: usize = 3;
    const q_dim = h * dh;
    const kv_dim = hkv * dh;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));

    var q: [t_len * q_dim]f32 = undefined;
    var k: [t_len * kv_dim]f32 = undefined;
    var v: [t_len * kv_dim]f32 = undefined;
    var dout: [t_len * q_dim]f32 = undefined;
    var s: u64 = 77;
    for (&q) |*x| x.* = @floatCast((uniform01(&s) * 2.0 - 1.0) * 0.7);
    for (&k) |*x| x.* = @floatCast((uniform01(&s) * 2.0 - 1.0) * 0.7);
    for (&v) |*x| x.* = @floatCast((uniform01(&s) * 2.0 - 1.0) * 0.7);
    for (&dout) |*x| x.* = @floatCast((uniform01(&s) * 2.0 - 1.0) * 0.7);

    var o: [t_len * q_dim]f32 = undefined;
    var p: [h * t_len * t_len]f32 = undefined;
    var dq: [t_len * q_dim]f32 = undefined;
    var dk: [t_len * kv_dim]f32 = undefined;
    var dv: [t_len * kv_dim]f32 = undefined;
    try cpuGqaCausalFwd(alloc, &q, &k, &v, &o, &p, t_len, h, hkv, dh, scale);
    try cpuGqaCausalBwd(alloc, &q, &k, &v, &p, &dout, &dq, &dk, &dv, t_len, h, hkv, dh, scale);

    const eps_fd: f32 = 1e-3;
    var op: [t_len * q_dim]f32 = undefined;
    var om: [t_len * q_dim]f32 = undefined;
    var pt: [h * t_len * t_len]f32 = undefined;
    for (0..q.len) |i| {
        var qp = q;
        var qm = q;
        qp[i] += eps_fd;
        qm[i] -= eps_fd;
        try cpuGqaCausalFwd(alloc, &qp, &k, &v, &op, &pt, t_len, h, hkv, dh, scale);
        try cpuGqaCausalFwd(alloc, &qm, &k, &v, &om, &pt, t_len, h, hkv, dh, scale);
        var fd: f64 = 0.0;
        for (0..o.len) |j| fd += @as(f64, dout[j]) * (@as(f64, op[j] - om[j]) / (2.0 * eps_fd));
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(fd)), dq[i], 2e-3);
    }
    for (0..k.len) |i| {
        var kp = k;
        var km = k;
        kp[i] += eps_fd;
        km[i] -= eps_fd;
        try cpuGqaCausalFwd(alloc, &q, &kp, &v, &op, &pt, t_len, h, hkv, dh, scale);
        try cpuGqaCausalFwd(alloc, &q, &km, &v, &om, &pt, t_len, h, hkv, dh, scale);
        var fd: f64 = 0.0;
        for (0..o.len) |j| fd += @as(f64, dout[j]) * (@as(f64, op[j] - om[j]) / (2.0 * eps_fd));
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(fd)), dk[i], 2e-3);
    }
    for (0..v.len) |i| {
        var vp = v;
        var vm = v;
        vp[i] += eps_fd;
        vm[i] -= eps_fd;
        try cpuGqaCausalFwd(alloc, &q, &k, &vp, &op, &pt, t_len, h, hkv, dh, scale);
        try cpuGqaCausalFwd(alloc, &q, &k, &vm, &om, &pt, t_len, h, hkv, dh, scale);
        var fd: f64 = 0.0;
        for (0..o.len) |j| fd += @as(f64, dout[j]) * (@as(f64, op[j] - om[j]) / (2.0 * eps_fd));
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(fd)), dv[i], 2e-3);
    }
}

test "synthetic dataset and embed fwd/bwd invariants" {
    var inp: [32]u32 = undefined;
    var tgt: [32]u32 = undefined;
    buildSyntheticTokens(&inp, &tgt, 1024, 42);
    for (inp, tgt) |x, y| {
        try std.testing.expect(x < 1024);
        try std.testing.expect(y < 1024);
    }
    // Verify next-token shift
    try std.testing.expectEqual(inp[1], tgt[0]);

    const w = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }; // [3, 2]
    const toks = [_]u32{ 2, 0, 2 };
    var y: [6]f32 = undefined;
    cpuEmbedFwd(&w, &toks, &y, 2);
    try std.testing.expectEqualSlices(f32, &.{ 5.0, 6.0, 1.0, 2.0, 5.0, 6.0 }, &y);
    var dw: [6]f32 = undefined;
    cpuEmbedBwd(&toks, &.{ 0.5, -1.0, 2.0, 3.0, 1.5, 4.0 }, &dw, 2);
    try std.testing.expectEqualSlices(f32, &.{ 2.0, 3.0, 0.0, 0.0, 2.0, 3.0 }, &dw);
}

test "v0.7 CLI flags, looped schedule, cosine warmup LR, and .bin shard streaming" {
    const alloc = std.testing.allocator;
    const argv = [_][]const u8{
        "--layers", "4", "--loop-passes", "2", "--warmup-steps", "3",
        "--grad-clip", "1.0", "--precision", "bfp8", "--data-bin", "toks.bin",
    };
    const parsed = try parseArgs(&argv);
    try std.testing.expectEqual(@as(usize, 2), parsed.loop_passes);
    try std.testing.expectEqual(@as(usize, 3), parsed.warmup_steps);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), parsed.grad_clip, 1e-6);
    try std.testing.expectEqual(TrainDType.bfp8, parsed.dtype);
    try std.testing.expectEqualStrings("toks.bin", parsed.data_bin.?);

    const mcfg = try parsed.resolveModelConfig();
    try std.testing.expectEqual(@as(usize, 1), mcfg.core_start);
    try std.testing.expectEqual(@as(usize, 3), mcfg.core_end);
    try std.testing.expectEqual(@as(usize, 6), mcfg.effectiveLayers());
    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 2, 1, 2, 3 }, sched);

    var bad_args = parsed;
    bad_args.loop_passes = 4;
    try std.testing.expectError(error.InvalidLoopPasses, bad_args.resolveModelConfig());

    // Cosine warmup/decay LR check
    try std.testing.expectApproxEqRel(@as(f32, 1e-3 / 3.0), computeLr(1e-3, 0, 20, 3), 1e-5);
    try std.testing.expectApproxEqRel(@as(f32, 1e-3), computeLr(1e-3, 2, 20, 3), 1e-5);
    try std.testing.expectApproxEqRel(@as(f32, 1e-3), computeLr(1e-3, 3, 20, 3), 1e-5);
    try std.testing.expectApproxEqRel(@as(f32, 1e-4), computeLr(1e-3, 19, 20, 3), 1e-5);

    // Raw little-endian u32 .bin token shard streaming + wraparound check
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const toks = [_]u32{ 10, 11, 12, 13, 14, 15 };
    {
        const f = try tmp.dir.createFile("shard.bin", .{});
        defer f.close();
        var le_buf: [4]u8 = undefined;
        for (toks) |t| {
            std.mem.writeInt(u32, &le_buf, t, .little);
            try f.writeAll(&le_buf);
        }
    }
    const path = try tmp.dir.realpathAlloc(alloc, "shard.bin");
    defer alloc.free(path);
    var stream = try ShardStream.init(alloc, path, 4);
    defer stream.deinit(alloc);
    var inp: [4]u32 = undefined;
    var tgt: [4]u32 = undefined;
    try stream.nextBatch(&inp, &tgt, 32);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12, 13 }, &inp);
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13, 14 }, &tgt);
    // Second batch wraps cleanly around EOF!
    try stream.nextBatch(&inp, &tgt, 32);
    try std.testing.expectEqualSlices(u32, &.{ 14, 15, 10, 11 }, &inp);
    try std.testing.expectEqualSlices(u32, &.{ 15, 10, 11, 12 }, &tgt);
    try std.testing.expectError(error.TokenOutOfRange, stream.nextBatch(&inp, &tgt, 12));
}

test "CPU Looped-2 Transformer backward matches central finite differences" {
    const alloc = std.testing.allocator;
    const args = TrainArgs{
        .layers = 4,
        .loop_passes = 2,
        .d_model = 8,
        .d_ff = 12,
        .n_heads = 2,
        .n_kv_heads = 1,
        .head_dim = 4,
        .seq = 4,
        .vocab = 8,
        .softcap = 30.0,
        .use_soft_swiglu = true,
        .rms_eps = 1e-5,
    };
    const mcfg = try args.resolveModelConfig();
    try std.testing.expectEqual(@as(usize, 6), mcfg.effectiveLayers());
    const sched = try buildExecSchedule(alloc, mcfg);
    defer alloc.free(sched);

    var w = try CpuModelState.allocInit(alloc, mcfg);
    defer w.deinit(alloc);
    var g = try CpuModelState.allocInit(alloc, mcfg);
    defer g.deinit(alloc);

    var s: u64 = 12345;
    const fill = struct {
        fn run(dst: []f32, scale: f32, state: *u64) void {
            for (dst) |*x| x.* = @floatCast((uniform01(state) * 2.0 - 1.0) * @as(f64, scale));
        }
    }.run;
    fill(w.tok_emb, 0.25, &s);
    for (w.layers) |*lp| {
        fill(lp.attn_norm, 0.3, &s);
        for (lp.attn_norm) |*x| x.* += 1.0;
        fill(lp.wq, 0.25, &s);
        fill(lp.wk, 0.25, &s);
        fill(lp.wv, 0.25, &s);
        fill(lp.wo, 0.2, &s);
        fill(lp.mlp_norm, 0.3, &s);
        for (lp.mlp_norm) |*x| x.* += 1.0;
        fill(lp.w_gate, 0.25, &s);
        fill(lp.w_up, 0.25, &s);
        fill(lp.w_down, 0.2, &s);
    }
    fill(w.final_norm, 0.3, &s);
    for (w.final_norm) |*x| x.* += 1.0;
    fill(w.lm_head, 0.25, &s);

    const inp = [_]u32{ 1, 3, 2, 1 };
    const tgt = [_]u32{ 3, 2, 1, 5 };
    _ = try cpuLoopedTransformerFwdBwd(alloc, mcfg, sched, &w, &inp, &tgt, &g);

    const eps_fd: f32 = 1e-3;
    const checkIdx = struct {
        fn run(
            a: std.mem.Allocator,
            mc: ModelConfig,
            sc: []const usize,
            wt: *CpuModelState,
            in_t: []const u32,
            tg_t: []const u32,
            param: []f32,
            grad: []const f32,
            idx: usize,
            h: f32,
        ) !void {
            const orig = param[idx];
            param[idx] = orig + h;
            const lp = try cpuLoopedTransformerFwdBwd(a, mc, sc, wt, in_t, tg_t, null);
            param[idx] = orig - h;
            const lm = try cpuLoopedTransformerFwdBwd(a, mc, sc, wt, in_t, tg_t, null);
            param[idx] = orig;
            const fd = (lp - lm) / (2.0 * h);
            try std.testing.expectApproxEqAbs(fd, grad[idx], 3e-3);
        }
    }.run;

    // Spot-check embedding, prologue layer 0, shared core layers 1 & 2 (pass0+pass1!), epilogue layer 3, final_norm, lm_head
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.tok_emb, g.tok_emb, 1 * 8 + 3, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.layers[0].wq, g.layers[0].wq, 5, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.layers[1].wq, g.layers[1].wq, 7, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.layers[1].w_down, g.layers[1].w_down, 11, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.layers[1].attn_norm, g.layers[1].attn_norm, 2, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.layers[2].wk, g.layers[2].wk, 9, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.layers[2].w_gate, g.layers[2].w_gate, 13, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.layers[2].mlp_norm, g.layers[2].mlp_norm, 4, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.layers[3].wo, g.layers[3].wo, 6, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.final_norm, g.final_norm, 3, eps_fd);
    try checkIdx(alloc, mcfg, sched, &w, &inp, &tgt, w.lm_head, g.lm_head, 15, eps_fd);
}

test "CPU half-split RoPE forward/backward transpose & audit counterexample parity" {
    const alloc = std.testing.allocator;

    // 1. CLI --rope-theta parsing & validation
    const rope_argv = [_][]const u8{ "--rope-theta", "500000", "--d-model", "64", "--n-heads", "2" };
    const rope_args = try parseArgs(&rope_argv);
    try std.testing.expectApproxEqAbs(@as(f32, 500000.0), rope_args.rope_theta, 1e-3);
    const rope_mcfg = try rope_args.resolveModelConfig();
    try std.testing.expectApproxEqAbs(@as(f32, 500000.0), rope_mcfg.rope_theta, 1e-3);

    var bad_theta = rope_args;
    bad_theta.rope_theta = std.math.nan(f32);
    try std.testing.expectError(error.InvalidRopeTheta, bad_theta.resolveModelConfig());
    bad_theta.rope_theta = 0.0;
    try std.testing.expectError(error.InvalidRopeTheta, bad_theta.resolveModelConfig());

    // 2. Exact transpose/inverse identity for half-split RoPE
    const t_len: usize = 5;
    const h: usize = 2;
    const dh: usize = 4;
    var x: [t_len * h * dh]f32 = undefined;
    var prng: u64 = 31415;
    for (&x) |*v| v.* = @floatCast((uniform01(&prng) * 2.0 - 1.0));
    var y = x;
    cpuApplyRopeHalfSplitInplace(&y, t_len, h, dh, 10000.0);
    var roundtrip = y;
    cpuApplyRopeHalfSplitBwdInplace(&roundtrip, t_len, h, dh, 10000.0);
    for (x, roundtrip) |xv, rv| {
        try std.testing.expectApproxEqAbs(xv, rv, 1e-5);
    }

    // 3. Audit Section 5.1 exact counterexample: [0], [0, 1], and [0, 1, 2, 3]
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
    var w = try CpuModelState.allocInit(alloc, mcfg);
    defer w.deinit(alloc);
    w.zero();
    for (0..32) |i| {
        w.tok_emb[i * 32 + i] = 1.0;
        w.layers[0].attn_norm[i] = 1.0;
        w.layers[0].wv[i * 32 + i] = 1.0;
        w.layers[0].wo[i * 32 + i] = 1.0;
        w.layers[0].mlp_norm[i] = 1.0;
        w.final_norm[i] = 1.0;
        w.lm_head[i * 32 + i] = 1.0;
    }
    // Map input basis vectors 0, 1, 2, 3 to the same Q/K vector so unrotated vs RoPE diverges strongly
    for (0..4) |tok| {
        w.layers[0].wq[tok * 32 + 0] = 1.0;
        w.layers[0].wk[tok * 32 + 0] = 1.0;
    }

    // Independent half-split RoPE incremental KV-cache decode reference
    const runInferRopeDecode = struct {
        fn run(a: std.mem.Allocator, mc: ModelConfig, wt: *const CpuModelState, tokens: []const u32, out_logits: []f32) !void {
            const d = mc.d_model;
            const dh_l = mc.head_dim;
            const k_cache = try a.alloc(f32, tokens.len * dh_l);
            defer a.free(k_cache);
            const v_cache = try a.alloc(f32, tokens.len * dh_l);
            defer a.free(v_cache);
            const xn = try a.alloc(f32, d);
            defer a.free(xn);
            const q = try a.alloc(f32, d);
            defer a.free(q);
            const k = try a.alloc(f32, d);
            defer a.free(k);
            const v = try a.alloc(f32, d);
            defer a.free(v);
            const attn = try a.alloc(f32, d);
            defer a.free(attn);
            const proj = try a.alloc(f32, d);
            defer a.free(proj);
            const h_cur = try a.alloc(f32, d);
            defer a.free(h_cur);
            const scores = try a.alloc(f64, tokens.len);
            defer a.free(scores);
            const half = dh_l / 2;
            const inv_dh: f64 = -2.0 / @as(f64, @floatFromInt(dh_l));
            const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(dh_l)));
            const lp = &wt.layers[0];

            for (tokens, 0..) |tok, pos| {
                @memcpy(h_cur, wt.tok_emb[@as(usize, tok) * d .. (@as(usize, tok) + 1) * d]);
                cpuRmsNormFwd(h_cur, lp.attn_norm, xn, 1, d, mc.rms_eps);
                cpuMatmul(xn, lp.wq, q, 1, d, d, false, false, false);
                cpuMatmul(xn, lp.wk, k, 1, d, d, false, false, false);
                cpuMatmul(xn, lp.wv, v, 1, d, d, false, false, false);
                const pf: f64 = @floatFromInt(pos);
                for (0..half) |ci| {
                    const ang = pf * std.math.pow(f64, @as(f64, mc.rope_theta), @as(f64, @floatFromInt(ci)) * inv_dh);
                    const c = @cos(ang);
                    const s = @sin(ang);
                    const q0: f64 = q[ci];
                    const q1: f64 = q[ci + half];
                    q[ci] = @floatCast(q0 * c - q1 * s);
                    q[ci + half] = @floatCast(q0 * s + q1 * c);
                    const k0: f64 = k[ci];
                    const k1: f64 = k[ci + half];
                    k[ci] = @floatCast(k0 * c - k1 * s);
                    k[ci + half] = @floatCast(k0 * s + k1 * c);
                }
                @memcpy(k_cache[pos * dh_l .. (pos + 1) * dh_l], k);
                @memcpy(v_cache[pos * dh_l .. (pos + 1) * dh_l], v);
                if (pos == tokens.len - 1) {
                    var mx: f64 = -1e300;
                    for (0..(pos + 1)) |j| {
                        var dot: f64 = 0.0;
                        for (0..dh_l) |ci| dot += @as(f64, q[ci]) * @as(f64, k_cache[j * dh_l + ci]);
                        scores[j] = dot * scale;
                        if (scores[j] > mx) mx = scores[j];
                    }
                    var se: f64 = 0.0;
                    for (0..(pos + 1)) |j| {
                        scores[j] = @exp(scores[j] - mx);
                        se += scores[j];
                    }
                    @memset(attn, 0.0);
                    for (0..(pos + 1)) |j| {
                        const pw = scores[j] / se;
                        for (0..dh_l) |ci| attn[ci] += @floatCast(pw * @as(f64, v_cache[j * dh_l + ci]));
                    }
                    cpuMatmul(attn, lp.wo, proj, 1, d, d, false, false, false);
                    for (0..d) |ci| h_cur[ci] += proj[ci];
                    cpuRmsNormFwd(h_cur, wt.final_norm, xn, 1, d, mc.rms_eps);
                    cpuMatmul(xn, wt.lm_head, out_logits, 1, d, mc.vocab_size, false, false, false);
                }
            }
        }
    }.run;

    const seqs = [_][]const u32{
        &.{0},
        &.{ 0, 1 },
        &.{ 0, 1, 2, 3 },
    };
    for (seqs) |toks| {
        var train_logits: [32]f32 = undefined;
        var infer_logits: [32]f32 = undefined;
        try cpuLoopedTransformerForwardLogits(alloc, mcfg, &sched, &w, toks, &train_logits);
        try runInferRopeDecode(alloc, mcfg, &w, toks, &infer_logits);
        const cs = cosineSimilarity(&train_logits, &infer_logits);
        try std.testing.expect(isMetricAtLeast(cs, 0.999999));
        if (toks.len == 1) {
            try std.testing.expectApproxEqAbs(@as(f32, 5.656852), train_logits[0], 1e-4);
            try std.testing.expectApproxEqAbs(@as(f32, 0.0), train_logits[1], 1e-4);
        }
    }

    // Sanity check: confirm unrotated attention diverges meaningfully from RoPE on [0, 1]
    var rope_logits_01: [32]f32 = undefined;
    try cpuLoopedTransformerForwardLogits(alloc, mcfg, &sched, &w, &.{ 0, 1 }, &rope_logits_01);
    const unrot_01 = [_]f32{ 1.788854, 5.366563 };
    const cs_vs_unrot = cosineSimilarity(rope_logits_01[0..2], &unrot_01);
    try std.testing.expect(cs_vs_unrot < 0.98);
}

test "parity finite checks and skipped status formatting" {
    try std.testing.expect(!isMetricAtLeast(std.math.nan(f64), 0.99));
    try std.testing.expect(!isMetricAtLeast(std.math.inf(f64), 0.99));
    try std.testing.expect(!isMetricAtLeast(0.99, std.math.nan(f64)));
    try std.testing.expect(isMetricAtLeast(0.9995, 0.999));
    try std.testing.expect(!isLossDiffBelow(std.math.nan(f32), 1.0, 0.1));
    try std.testing.expect(!isLossDiffBelow(1.0, std.math.inf(f32), 0.1));
    try std.testing.expect(isLossDiffBelow(1.0, 1.01, 0.02));
    try std.testing.expectEqualStrings("null", parityOkJson(null));
    try std.testing.expectEqualStrings("not_run", parityStatusStr(null));
    try std.testing.expectEqualStrings("true", parityOkJson(true));
    try std.testing.expectEqualStrings("pass", parityStatusStr(true));
    try std.testing.expectEqualStrings("false", parityOkJson(false));
    try std.testing.expectEqualStrings("fail", parityStatusStr(false));
}

test "prepareCheckpointBuffers cleans up typed allocations cleanly on OOM and download error" {
    const fake_tensor: *const tt.OsaiTtTensor = @ptrFromInt(0x1000);
    const p0 = Param{
        .name = @constCast("p0"),
        .shape = .{ 4, 4 },
        .rank = 2,
        .elems = 16,
        .master = @constCast(fake_tensor),
        .exec = @constCast(fake_tensor),
        .grad = @constCast(fake_tensor),
        .m = @constCast(fake_tensor),
        .v = @constCast(fake_tensor),
        .exec_dtype = .bf16,
    };
    const p1 = Param{
        .name = @constCast("p1"),
        .shape = .{ 8, 1 },
        .rank = 1,
        .elems = 8,
        .master = @constCast(fake_tensor),
        .exec = @constCast(fake_tensor),
        .grad = @constCast(fake_tensor),
        .m = @constCast(fake_tensor),
        .v = @constCast(fake_tensor),
        .exec_dtype = .bf16,
    };
    const p2 = Param{
        .name = @constCast("p2"),
        .shape = .{ 6, 2 },
        .rank = 2,
        .elems = 12,
        .master = @constCast(fake_tensor),
        .exec = @constCast(fake_tensor),
        .grad = @constCast(fake_tensor),
        .m = @constCast(fake_tensor),
        .v = @constCast(fake_tensor),
        .exec_dtype = .bf16,
    };
    const params = [_]*const Param{ &p0, &p1, &p2 };

    const MockDl = struct {
        fail_at: ?usize,
        calls: usize = 0,
        fn dl(self: *@This(), _: *const tt.OsaiTtTensor, buf: []u16) !void {
            defer self.calls += 1;
            if (self.fail_at) |idx| {
                if (self.calls == idx) return error.MockDownloadFailed;
            }
            @memset(buf, 0x3f80);
        }
    };

    // Fail at every single allocation index (specs, bf16_bufs, shapes, p0, p1, p2)
    var fail_idx: usize = 0;
    while (fail_idx < 10) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        var dl = MockDl{ .fail_at = null };
        if (prepareCheckpointBuffers(fa.allocator(), &params, &dl, MockDl.dl)) |res| {
            var owned = res;
            owned.deinit(fa.allocator());
            try std.testing.expect(fail_idx >= 6);
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
        }
    }

    // Fail mid-loop during download (after p0 succeeded and p1 buffer was allocated)
    var dl_fail = MockDl{ .fail_at = 1 };
    try std.testing.expectError(
        error.MockDownloadFailed,
        prepareCheckpointBuffers(std.testing.allocator, &params, &dl_fail, MockDl.dl),
    );
}
