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
    d_model: usize = 512,
    d_ff: usize = 1024,
    n_heads: usize = 0, // 0 => auto (max(1, d_model / 64))
    n_kv_heads: usize = 0, // 0 => auto (2:1 GQA when even)
    head_dim: usize = 0, // 0 => auto (d_model / n_heads)
    seq: usize = 256,
    vocab: usize = 1024,
    steps: usize = 30,
    dtype: TrainDType = .bf16,
    lr: f32 = 1e-3,
    wd: f32 = 0.01,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    rms_eps: f32 = 1e-6,
    softcap: f32 = 30.0,
    use_soft_swiglu: bool = true,
    seed: u64 = 42,
    device_id: c_int = 0,
    save_ckpt: ?[]const u8 = null,
    parity_check: bool = false,
    log_steps: bool = false,

    pub fn resolveModelConfig(self: TrainArgs) !ModelConfig {
        if (self.layers == 0 or self.d_model == 0 or self.d_ff == 0 or self.seq == 0 or self.vocab == 0) {
            return error.InvalidConfig;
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

        return .{
            .name = "zeller_tt_train",
            .vocab_size = self.vocab,
            .d_model = self.d_model,
            .n_layers = self.layers,
            .n_passes = 1,
            .core_start = 0,
            .core_end = 0,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .d_ff = self.d_ff,
            .rms_eps = self.rms_eps,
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
        } else if (std.mem.eql(u8, flag, "--dtype")) {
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
        } else if (std.mem.eql(u8, flag, "--softcap")) {
            args.softcap = try std.fmt.parseFloat(f32, val);
        } else if (std.mem.eql(u8, flag, "--use-soft-swiglu")) {
            const v = try std.fmt.parseInt(u8, val, 10);
            args.use_soft_swiglu = (v != 0);
        } else if (std.mem.eql(u8, flag, "--seed")) {
            args.seed = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, flag, "--device")) {
            args.device_id = try std.fmt.parseInt(c_int, val, 10);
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
        if (diff > max_abs) max_abs = diff;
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

    fn stepAdamW(self: *Param, ctx: *tt.OsaiTtCtx, args: TrainArgs, step_1based: u32) !void {
        try checkTt(
            tt.osai_tt_adamw_step(
                ctx,
                self.master,
                self.grad,
                self.m,
                self.v,
                args.lr,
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

// ============================================================================
// Live Blackhole p150a Backward Parity Suite (--parity-check)
// ============================================================================

fn reportParity(label: []const u8, m: Metrics, min_pcc: f64, failures: *usize) void {
    const ok = m.pcc >= min_pcc;
    const status: []const u8 = if (ok) "PASS" else "FAIL";
    std.debug.print("  [{s}] {s:<38} PCC={d:.6} (min {d:.4})  MaxAbs={d:.6}\n", .{
        status, label, m.pcc, min_pcc, m.max_abs,
    });
    if (!ok) failures.* += 1;
}

fn runLiveParityChecks(alloc: std.mem.Allocator, ctx: *tt.OsaiTtCtx) !bool {
    var failures: usize = 0;
    std.debug.print("\n--- [Parity] Live Blackhole p150a Backward & Loss Ops vs Pure-Zig CPU FP32 ---\n", .{});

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
        const loss_ok = loss_err < 1e-4;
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

    std.debug.print("--- [Parity] Complete: {d} failures ---\n\n", .{failures});
    return failures == 0;
}

// ============================================================================
// Checkpoint Export via Zeller's Pure-Zig safetensors_writer.zig
// ============================================================================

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
    const specs = try alloc.alloc(stw.TensorSpec, all_params.len);
    defer alloc.free(specs);
    const bufs = try alloc.alloc([]u8, all_params.len);
    defer {
        for (bufs) |b| alloc.free(b);
        alloc.free(bufs);
    }
    const shapes = try alloc.alloc([2]usize, all_params.len);
    defer alloc.free(shapes);

    for (all_params, 0..) |p, idx| {
        const bf16_buf = try alloc.alloc(u16, p.elems);
        const byte_slice = std.mem.sliceAsBytes(bf16_buf);
        bufs[idx] = byte_slice;
        try checkTt(tt.osai_tt_tensor_download_bf16(ctx, p.master, bf16_buf.ptr, p.elems), "dl ckpt param");
        shapes[idx] = p.shape;
        specs[idx] = .{
            .name = p.name,
            .dtype = .BF16,
            .shape = shapes[idx][0..p.rank],
            .bytes = byte_slice,
        };
    }

    const s_layers = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.n_layers});
    defer alloc.free(s_layers);
    const s_dmodel = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.d_model});
    defer alloc.free(s_dmodel);
    const s_dff = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.d_ff});
    defer alloc.free(s_dff);
    const s_nheads = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.n_heads});
    defer alloc.free(s_nheads);
    const s_nkv = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.n_kv_heads});
    defer alloc.free(s_nkv);
    const s_vocab = try std.fmt.allocPrint(alloc, "{d}", .{mcfg.vocab_size});
    defer alloc.free(s_vocab);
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
        .{ .key = "dtype", .value = args.dtype.asStr() },
        .{ .key = "layers", .value = s_layers },
        .{ .key = "d_model", .value = s_dmodel },
        .{ .key = "d_ff", .value = s_dff },
        .{ .key = "n_heads", .value = s_nheads },
        .{ .key = "n_kv_heads", .value = s_nkv },
        .{ .key = "vocab_size", .value = s_vocab },
        .{ .key = "steps", .value = s_steps },
        .{ .key = "loss_start", .value = s_lstart },
        .{ .key = "loss_end", .value = s_lend },
    };

    try stw.writeSafetensorsFile(alloc, ckpt_path, specs, &meta);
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
                "Usage: zeller_tt_train [--layers 4] [--d-model 512] [--d-ff 1024] [--n-heads 0] [--n-kv-heads 0] " ++
                    "[--seq 256] [--vocab 1024] [--steps 30] [--dtype bf16|bfp8] [--lr 1e-3] [--wd 0.01] " ++
                    "[--softcap 30] [--use-soft-swiglu 1] [--seed 42] [--save-ckpt path.safetensors] " ++
                    "[--parity-check] [--log-steps]\n",
                .{},
            );
            return;
        }
        return err;
    };

    const mcfg = try args.resolveModelConfig();
    const t_len: u32 = @intCast(args.seq);
    const d: u32 = @intCast(mcfg.d_model);
    const ff: u32 = @intCast(mcfg.d_ff);
    const v: u32 = @intCast(mcfg.vocab_size);
    const h: u32 = @intCast(mcfg.n_heads);
    const hkv: u32 = @intCast(mcfg.n_kv_heads);
    const dh: u32 = @intCast(mcfg.head_dim);
    const q_dim: u32 = @intCast(mcfg.qDim());
    const kv_dim: u32 = @intCast(mcfg.kvDim());
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dh)));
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

    var parity_ok = true;
    if (args.parity_check) {
        parity_ok = try runLiveParityChecks(alloc, ctx);
        if (!parity_ok) return error.ParityCheckFailed;
    }

    if (args.steps == 0) {
        const stdout = std.io.getStdOut().writer();
        try stdout.print(
            "{{\"engine\":\"zeller-tt\",\"device\":\"{s}\",\"grid\":\"{d}x{d}\",\"tensix_cores\":{d}," ++
                "\"dram_gb\":{d:.2},\"ai_clock_mhz\":{d},\"dtype\":\"{s}\",\"steps\":0,\"parity_ok\":{}}}\n",
            .{ dev_name, grid_x, grid_y, grid_x * grid_y, dram_gb, ai_mhz, args.dtype.asStr(), parity_ok },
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
    const res_std: f32 = w_std / @sqrt(@as(f32, @floatFromInt(2 * args.layers)));

    const s_vd = [_]u32{ v, d };
    const s_dv = [_]u32{ d, v };
    const s_d = [_]u32{d};
    const s_dq = [_]u32{ d, q_dim };
    const s_dkv = [_]u32{ d, kv_dim };
    const s_qd = [_]u32{ q_dim, d };
    const s_dff = [_]u32{ d, ff };
    const s_ffd = [_]u32{ ff, d };

    fillBf16Normal(init_buf[0 .. @as(usize, v) * d], w_std, args.seed +% 1);
    var tok_emb = try Param.init(alloc, ctx, "embed_tokens.weight", &s_vd, init_buf[0 .. @as(usize, v) * d], .bf16);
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

    // Collect flat parameter list for AdamW & checkpoint export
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

    // Allocate per-layer activations + backward scratch tensors
    const acts = try alloc.alloc(LayerActs, args.layers);
    var n_acts_inited: usize = 0;
    defer {
        for (acts[0..n_acts_inited]) |*la| la.deinit();
        alloc.free(acts);
    }
    for (0..args.layers) |l| {
        acts[l] = try LayerActs.init(ctx, t_len, d, q_dim, kv_dim, ff, h);
        n_acts_inited += 1;
    }

    const s_td = [_]u32{ t_len, d };
    const s_tq = [_]u32{ t_len, q_dim };
    const s_tkv = [_]u32{ t_len, kv_dim };
    const s_tff = [_]u32{ t_len, ff };
    const s_tv = [_]u32{ t_len, v };

    const x_final = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(x_final);
    const logits = try createEmpty(ctx, &s_tv, .bf16);
    defer tt.osai_tt_tensor_destroy(logits);
    const dlogits = try createEmpty(ctx, &s_tv, .bf16);
    defer tt.osai_tt_tensor_destroy(dlogits);
    const dx_final = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(dx_final);
    const dx = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(dx);
    const d_act = try createEmpty(ctx, &s_tff, .bf16);
    defer tt.osai_tt_tensor_destroy(d_act);
    const d_gate = try createEmpty(ctx, &s_tff, .bf16);
    defer tt.osai_tt_tensor_destroy(d_gate);
    const d_up = try createEmpty(ctx, &s_tff, .bf16);
    defer tt.osai_tt_tensor_destroy(d_up);
    const d_xn2 = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(d_xn2);
    const d_xn2_tmp = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(d_xn2_tmp);
    const d_h_mlp = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(d_h_mlp);
    const d_h = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(d_h);
    const d_attn_out = try createEmpty(ctx, &s_tq, .bf16);
    defer tt.osai_tt_tensor_destroy(d_attn_out);
    const dq = try createEmpty(ctx, &s_tq, .bf16);
    defer tt.osai_tt_tensor_destroy(dq);
    const dk = try createEmpty(ctx, &s_tkv, .bf16);
    defer tt.osai_tt_tensor_destroy(dk);
    const dv = try createEmpty(ctx, &s_tkv, .bf16);
    defer tt.osai_tt_tensor_destroy(dv);
    const d_xn1 = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(d_xn1);
    const d_xn1_tmp = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(d_xn1_tmp);
    const d_in_attn = try createEmpty(ctx, &s_td, .bf16);
    defer tt.osai_tt_tensor_destroy(d_in_attn);

    // Optional BFP8_B execution cast scratchpads (only allocated in --dtype bfp8 mode)
    const c_td_a: ?*tt.OsaiTtTensor = if (args.dtype == .bfp8) try createEmpty(ctx, &s_td, .bfp8_b) else null;
    defer if (c_td_a) |p| tt.osai_tt_tensor_destroy(p);
    const c_td_b: ?*tt.OsaiTtTensor = if (args.dtype == .bfp8) try createEmpty(ctx, &s_td, .bfp8_b) else null;
    defer if (c_td_b) |p| tt.osai_tt_tensor_destroy(p);
    const c_tq: ?*tt.OsaiTtTensor = if (args.dtype == .bfp8) try createEmpty(ctx, &s_tq, .bfp8_b) else null;
    defer if (c_tq) |p| tt.osai_tt_tensor_destroy(p);
    const c_tkv: ?*tt.OsaiTtTensor = if (args.dtype == .bfp8) try createEmpty(ctx, &s_tkv, .bfp8_b) else null;
    defer if (c_tkv) |p| tt.osai_tt_tensor_destroy(p);
    const c_tff_a: ?*tt.OsaiTtTensor = if (args.dtype == .bfp8) try createEmpty(ctx, &s_tff, .bfp8_b) else null;
    defer if (c_tff_a) |p| tt.osai_tt_tensor_destroy(p);
    const c_tff_b: ?*tt.OsaiTtTensor = if (args.dtype == .bfp8) try createEmpty(ctx, &s_tff, .bfp8_b) else null;
    defer if (c_tff_b) |p| tt.osai_tt_tensor_destroy(p);
    const c_tv: ?*tt.OsaiTtTensor = if (args.dtype == .bfp8) try createEmpty(ctx, &s_tv, .bfp8_b) else null;
    defer if (c_tv) |p| tt.osai_tt_tensor_destroy(p);

    // Deterministic synthetic training sequence
    const input_tokens = try alloc.alloc(u32, args.seq);
    defer alloc.free(input_tokens);
    const target_tokens = try alloc.alloc(u32, args.seq);
    defer alloc.free(target_tokens);
    buildSyntheticTokens(input_tokens, target_tokens, args.vocab, args.seed);

    const soft_flag: c_int = @intFromBool(args.use_soft_swiglu);

    std.debug.print(
        "[zeller_tt_train] Model: L={d} D={d} FF={d} H={d} Hkv={d} Dh={d} T={d} V={d} params={d} (cfg_total={d}) dtype={s} lr={d:.5} steps={d}\n",
        .{ mcfg.n_layers, mcfg.d_model, mcfg.d_ff, mcfg.n_heads, mcfg.n_kv_heads, mcfg.head_dim, args.seq, mcfg.vocab_size, param_elems, mcfg.totalParams(), args.dtype.asStr(), args.lr, args.steps },
    );

    var loss_start: f32 = 0.0;
    var loss_end: f32 = 0.0;
    var loss_min: f32 = std.math.inf(f32);
    var total_ns: u64 = 0;
    var steady_ns: u64 = 0;
    var steady_steps: usize = 0;

    for (0..args.steps) |step_idx| {
        const t0 = try std.time.Instant.now();

        // ---------------- Forward Pass ----------------
        try checkTt(
            tt.osai_tt_embed_fwd(ctx, tok_emb.exec, input_tokens.ptr, @intCast(args.seq), @intCast(d), acts[0].layer_in),
            "embed_fwd",
        );

        for (0..args.layers) |l| {
            const lp = &layers[l];
            const la = &acts[l];
            const next_in: *tt.OsaiTtTensor = if (l + 1 < args.layers) acts[l + 1].layer_in else la.layer_out;

            try checkTt(tt.osai_tt_rmsnorm_fwd(ctx, la.layer_in, lp.attn_norm.exec, la.xn1, args.rms_eps), "rmsnorm1_fwd");
            try runMatmulMixed(ctx, la.xn1, lp.wq.exec, la.q, c_td_a, null, false, false, args.dtype);
            try runMatmulMixed(ctx, la.xn1, lp.wk.exec, la.k, c_td_a, null, false, false, args.dtype);
            try runMatmulMixed(ctx, la.xn1, lp.wv.exec, la.v, c_td_a, null, false, false, args.dtype);
            try checkTt(
                tt.osai_tt_gqa_causal_fwd_train(ctx, la.q, la.k, la.v, la.attn_out, la.probs, @intCast(h), @intCast(hkv), @intCast(dh), attn_scale),
                "gqa_fwd",
            );
            try runMatmulMixed(ctx, la.attn_out, lp.wo.exec, la.o_proj, c_tq, null, false, false, args.dtype);
            try checkTt(tt.osai_tt_add(ctx, la.layer_in, la.o_proj, la.h), "res1_add");

            try checkTt(tt.osai_tt_rmsnorm_fwd(ctx, la.h, lp.mlp_norm.exec, la.xn2, args.rms_eps), "rmsnorm2_fwd");
            try runMatmulMixed(ctx, la.xn2, lp.w_gate.exec, la.gate, c_td_a, null, false, false, args.dtype);
            try runMatmulMixed(ctx, la.xn2, lp.w_up.exec, la.up, c_td_a, null, false, false, args.dtype);
            try checkTt(tt.osai_tt_swiglu_fwd(ctx, la.gate, la.up, la.act, soft_flag), "swiglu_fwd");
            try runMatmulMixed(ctx, la.act, lp.w_down.exec, la.down, c_tff_a, null, false, false, args.dtype);
            try checkTt(tt.osai_tt_add(ctx, la.h, la.down, next_in), "res2_add");
        }

        const last_out = acts[args.layers - 1].layer_out;
        try checkTt(tt.osai_tt_rmsnorm_fwd(ctx, last_out, final_norm.exec, x_final, args.rms_eps), "final_norm_fwd");
        try runMatmulMixed(ctx, x_final, lm_head.exec, logits, c_td_a, null, false, false, args.dtype);

        var loss: f32 = 0.0;
        try checkTt(
            tt.osai_tt_ce_fwd_bwd(ctx, logits, target_tokens.ptr, @intCast(args.seq), @intCast(v), args.softcap, dlogits, &loss),
            "ce_fwd_bwd",
        );
        if (std.math.isNan(loss) or std.math.isInf(loss)) return error.LossDiverged;
        if (step_idx == 0) loss_start = loss;
        loss_end = loss;
        if (loss < loss_min) loss_min = loss;

        // ---------------- Backward Pass ----------------
        try runMatmulMixed(ctx, x_final, dlogits, lm_head.grad, c_td_a, c_tv, true, false, args.dtype);
        try runMatmulMixed(ctx, dlogits, lm_head.exec, dx_final, c_tv, null, false, true, args.dtype);
        try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, last_out, final_norm.exec, dx_final, dx, final_norm.grad, args.rms_eps), "final_norm_bwd");

        var rev = args.layers;
        while (rev > 0) {
            rev -= 1;
            const lp = &layers[rev];
            const la = &acts[rev];

            // MLP backward (dx currently holds d_layer_out = d_h_res = d_down)
            try runMatmulMixed(ctx, la.act, dx, lp.w_down.grad, c_tff_a, c_td_a, true, false, args.dtype);
            try runMatmulMixed(ctx, dx, lp.w_down.exec, d_act, c_td_a, null, false, true, args.dtype);
            try checkTt(tt.osai_tt_swiglu_bwd(ctx, la.gate, la.up, d_act, d_gate, d_up, soft_flag), "swiglu_bwd");
            try runMatmulMixed(ctx, la.xn2, d_gate, lp.w_gate.grad, c_td_a, c_tff_a, true, false, args.dtype);
            try runMatmulMixed(ctx, la.xn2, d_up, lp.w_up.grad, c_td_a, c_tff_b, true, false, args.dtype);
            try runMatmulMixed(ctx, d_gate, lp.w_gate.exec, d_xn2, c_tff_a, null, false, true, args.dtype);
            try runMatmulMixed(ctx, d_up, lp.w_up.exec, d_xn2_tmp, c_tff_b, null, false, true, args.dtype);
            try checkTt(tt.osai_tt_add_inplace(ctx, d_xn2, d_xn2_tmp), "dxn2_add");
            try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, la.h, lp.mlp_norm.exec, d_xn2, d_h_mlp, lp.mlp_norm.grad, args.rms_eps), "rmsnorm2_bwd");
            try checkTt(tt.osai_tt_add(ctx, dx, d_h_mlp, d_h), "dh_add");

            // Attention backward (d_h = d_in_res = d_oproj)
            try runMatmulMixed(ctx, la.attn_out, d_h, lp.wo.grad, c_tq, c_td_a, true, false, args.dtype);
            try runMatmulMixed(ctx, d_h, lp.wo.exec, d_attn_out, c_td_a, null, false, true, args.dtype);
            try checkTt(
                tt.osai_tt_gqa_causal_bwd(ctx, la.q, la.k, la.v, la.probs, d_attn_out, dq, dk, dv, @intCast(h), @intCast(hkv), @intCast(dh), attn_scale),
                "gqa_bwd",
            );
            try runMatmulMixed(ctx, la.xn1, dq, lp.wq.grad, c_td_a, c_tq, true, false, args.dtype);
            try runMatmulMixed(ctx, la.xn1, dk, lp.wk.grad, c_td_a, c_tkv, true, false, args.dtype);
            try runMatmulMixed(ctx, la.xn1, dv, lp.wv.grad, c_td_a, c_tkv, true, false, args.dtype);
            try runMatmulMixed(ctx, dq, lp.wq.exec, d_xn1, c_tq, null, false, true, args.dtype);
            try runMatmulMixed(ctx, dk, lp.wk.exec, d_xn1_tmp, c_tkv, null, false, true, args.dtype);
            try checkTt(tt.osai_tt_add_inplace(ctx, d_xn1, d_xn1_tmp), "dxn1_add_k");
            try runMatmulMixed(ctx, dv, lp.wv.exec, d_xn1_tmp, c_tkv, null, false, true, args.dtype);
            try checkTt(tt.osai_tt_add_inplace(ctx, d_xn1, d_xn1_tmp), "dxn1_add_v");
            try checkTt(tt.osai_tt_rmsnorm_bwd(ctx, la.layer_in, lp.attn_norm.exec, d_xn1, d_in_attn, lp.attn_norm.grad, args.rms_eps), "rmsnorm1_bwd");
            try checkTt(tt.osai_tt_add(ctx, d_h, d_in_attn, dx), "dx_add");
        }

        try checkTt(
            tt.osai_tt_embed_bwd(ctx, input_tokens.ptr, @intCast(args.seq), @intCast(v), @intCast(d), dx, tok_emb.grad),
            "embed_bwd",
        );

        // ---------------- On-Device AdamW Step ----------------
        const step_1based: u32 = @intCast(step_idx + 1);
        for (all_params) |p| {
            try p.stepAdamW(ctx, args, step_1based);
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
                "{{\"step\":{d},\"loss\":{d:.6},\"step_ms\":{d:.2}}}\n",
                .{ step_1based, loss, @as(f64, @floatFromInt(dt_ns)) / 1.0e6 },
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
            "\"dram_gb\":{d:.2},\"ai_clock_mhz\":{d},\"dtype\":\"{s}\"," ++
            "\"layers\":{d},\"d_model\":{d},\"d_ff\":{d},\"n_heads\":{d},\"n_kv_heads\":{d},\"head_dim\":{d}," ++
            "\"seq\":{d},\"vocab\":{d},\"params\":{d},\"steps\":{d},\"lr\":{d:.6}," ++
            "\"step_ms\":{d:.2},\"tok_per_s\":{d:.1},\"total_ms\":{d:.1}," ++
            "\"loss_start\":{d:.6},\"loss_end\":{d:.6},\"loss_min\":{d:.6}," ++
            "\"parity_ok\":{},\"ckpt_saved\":{}",
        .{
            dev_name,
            grid_x,
            grid_y,
            grid_x * grid_y,
            dram_gb,
            ai_mhz,
            args.dtype.asStr(),
            mcfg.n_layers,
            mcfg.d_model,
            mcfg.d_ff,
            mcfg.n_heads,
            mcfg.n_kv_heads,
            mcfg.head_dim,
            args.seq,
            mcfg.vocab_size,
            param_elems,
            args.steps,
            args.lr,
            step_ms,
            tok_per_s,
            total_ms,
            loss_start,
            loss_end,
            loss_min,
            parity_ok,
            ckpt_saved,
        },
    );
    if (args.save_ckpt) |path| {
        try stdout.print(",\"ckpt_path\":\"{s}\"", .{path});
    }
    try stdout.print("}}\n", .{});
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
