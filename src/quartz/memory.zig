const std = @import("std");

pub const Allocator = std.mem.Allocator;

/// Compile-time check limiting Quartz tensors to standard IEEE floating-point types.
pub fn assertFloat(comptime Float: type) void {
    if (Float != f32 and Float != f64) {
        @compileError("Quartz supports only f32 and f64");
    }
}

/// Sentinel target token indicating a position excluded from cross-entropy loss.
pub const IGNORE_TARGET: usize = std.math.maxInt(usize);

/// Configuration for a complete Project Quartz v0.1 instance.
pub const QuartzConfig = struct {
    vocab_size: usize,
    d_mem: usize,
    n_scales: usize = 4,
    d_k: usize,
    d_pk: usize,
    d_v: usize,
    d_z: usize,
    ltm_grid: usize,
    top_m: usize,
    d_phase: usize = 4,
    k_max: usize,
    max_seq_len: usize,
    beta_tick: f64 = 0.01,
    beta_effort: f64 = 0.01,
    pop_threshold: f64 = 0.5,
    rms_eps: f64 = 1e-6,
    settle_eps: f64 = 1e-6,
    init_seed: u64 = 0x5155_4152_545A_3031,

    pub fn validate(self: QuartzConfig) !void {
        if (self.vocab_size == 0 or
            self.d_mem == 0 or
            self.n_scales == 0 or
            self.d_pk == 0 or
            self.d_v == 0 or
            self.d_z == 0 or
            self.ltm_grid == 0 or
            self.top_m == 0 or
            self.d_phase < 2 or
            self.k_max == 0 or
            self.max_seq_len == 0)
        {
            return error.InvalidQuartzConfig;
        }
        if (self.d_k != 2 * self.d_pk) {
            return error.InvalidProductKeyDim;
        }
        const total_slots = std.math.mul(usize, self.ltm_grid, self.ltm_grid) catch {
            return error.InvalidQuartzConfig;
        };
        if (self.top_m > total_slots) {
            return error.InvalidTopM;
        }
        if (self.pop_threshold <= 0.0 or self.pop_threshold >= 1.0) {
            return error.InvalidPopThreshold;
        }
        if (self.rms_eps <= 0.0 or self.settle_eps <= 0.0) {
            return error.InvalidEpsilon;
        }
    }

    pub fn ltmSlots(self: QuartzConfig) usize {
        return self.ltm_grid * self.ltm_grid;
    }

    pub fn ltmCandidateWidth(self: QuartzConfig) usize {
        return @min(self.ltm_grid, @max(self.top_m, 4));
    }
};

/// Borrowed view over one trainable parameter tensor and its matching gradient buffer.
pub fn ParamView(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        name: []const u8,
        data: []Float,
        grad: []Float,
        apply_weight_decay: bool,
    };
}

/// Deterministic SplitMix64 PRNG for reproducible initialization and benchmarks.
pub const SplitMix64 = struct {
    state: u64,

    pub fn init(seed: u64) SplitMix64 {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9E37_79B9_7F4A_7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    pub fn nextF64(self: *SplitMix64) f64 {
        const bits = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(bits)) * (1.0 / 9007199254740992.0);
    }

    pub fn nextSigned(self: *SplitMix64, comptime Float: type) Float {
        return @floatCast(self.nextF64() * 2.0 - 1.0);
    }

    pub fn nextNormal(self: *SplitMix64, comptime Float: type) Float {
        const u1_raw = self.nextF64();
        const u1_val = @max(u1_raw, 1e-12);
        const u2_val = self.nextF64();
        const mag = @sqrt(-2.0 * @log(u1_val));
        return @floatCast(mag * @cos(2.0 * std.math.pi * u2_val));
    }

    pub fn nextIndex(self: *SplitMix64, upper: usize) usize {
        return @intCast(self.nextU64() % @as(u64, @intCast(upper)));
    }
};

pub fn xavierFill(comptime Float: type, slice: []Float, rng: *SplitMix64, fan_in: usize, fan_out: usize) void {
    assertFloat(Float);
    const denom: f64 = @floatFromInt(fan_in + fan_out);
    const limit: Float = @floatCast(@sqrt(6.0 / denom));
    for (slice) |*v| {
        v.* = rng.nextSigned(Float) * limit;
    }
}

pub fn normalFill(comptime Float: type, slice: []Float, rng: *SplitMix64, std_dev: f64) void {
    assertFloat(Float);
    const s: Float = @floatCast(std_dev);
    for (slice) |*v| {
        v.* = rng.nextNormal(Float) * s;
    }
}

pub fn zeroSlice(comptime Float: type, slice: []Float) void {
    @memset(slice, 0);
}

pub fn sigmoid(comptime Float: type, x: Float) Float {
    assertFloat(Float);
    if (x >= 0) {
        const e = @exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        const e = @exp(x);
        return e / (1.0 + e);
    }
}

pub fn logit(p: f64) f64 {
    return @log(p / (1.0 - p));
}

pub fn dot(comptime Float: type, a: []const Float, b: []const Float) Float {
    assertFloat(Float);
    std.debug.assert(a.len == b.len);
    var acc: Float = 0;
    for (a, b) |av, bv| {
        acc += av * bv;
    }
    return acc;
}

pub fn vecNorm(comptime Float: type, x: []const Float) Float {
    assertFloat(Float);
    var sq: Float = 0;
    for (x) |v| sq += v * v;
    return @sqrt(sq);
}

/// Computes out = x / sqrt(mean(x^2) + eps) and returns inv_rms.
pub fn rmsNormFwd(comptime Float: type, x: []const Float, out: []Float, eps: Float) Float {
    assertFloat(Float);
    std.debug.assert(x.len == out.len and x.len > 0);
    var sq: Float = 0;
    for (x) |v| sq += v * v;
    const mean_sq = sq / @as(Float, @floatFromInt(x.len));
    const inv_rms = 1.0 / @sqrt(mean_sq + eps);
    for (x, out) |v, *o| o.* = v * inv_rms;
    return inv_rms;
}

/// Accumulates RMSNorm backward gradient into d_x.
pub fn rmsNormBwd(comptime Float: type, x: []const Float, inv_rms: Float, d_out: []const Float, d_x: []Float) void {
    assertFloat(Float);
    std.debug.assert(x.len == d_out.len and x.len == d_x.len and x.len > 0);
    var dot_val: Float = 0;
    for (d_out, x) |do_i, x_i| dot_val += do_i * x_i;
    const scale = (inv_rms * inv_rms * inv_rms * dot_val) / @as(Float, @floatFromInt(x.len));
    for (x, d_out, d_x) |x_i, do_i, *dx_i| {
        dx_i.* += do_i * inv_rms - x_i * scale;
    }
}

/// Numerically stable softmax from src into dst (src and dst may alias).
pub fn softmax(comptime Float: type, src: []const Float, dst: []Float) void {
    assertFloat(Float);
    std.debug.assert(src.len == dst.len and src.len > 0);
    var max_v = src[0];
    for (src[1..]) |v| {
        if (v > max_v) max_v = v;
    }
    var sum_exp: Float = 0;
    for (src, dst) |v, *o| {
        const e = @exp(v - max_v);
        o.* = e;
        sum_exp += e;
    }
    const inv_sum = 1.0 / sum_exp;
    for (dst) |*o| o.* *= inv_sum;
}

/// Computes y = W * x + b (b optional). W is row-major [out_dim, in_dim].
pub fn matVec(
    comptime Float: type,
    w: []const Float,
    b: ?[]const Float,
    x: []const Float,
    y: []Float,
) void {
    assertFloat(Float);
    const out_dim = y.len;
    const in_dim = x.len;
    std.debug.assert(w.len == out_dim * in_dim);
    for (0..out_dim) |r| {
        const row = w[r * in_dim .. (r + 1) * in_dim];
        var acc: Float = if (b) |bias| bias[r] else 0;
        for (row, x) |wv, xv| acc += wv * xv;
        y[r] = acc;
    }
}

/// Accumulates backward gradients for y = W * x + b into d_w, d_b, and d_x.
pub fn matVecBwd(
    comptime Float: type,
    w: []const Float,
    x: []const Float,
    d_y: []const Float,
    d_w: []Float,
    d_b: ?[]Float,
    d_x: []Float,
) void {
    assertFloat(Float);
    const out_dim = d_y.len;
    const in_dim = x.len;
    std.debug.assert(w.len == out_dim * in_dim);
    std.debug.assert(d_w.len == out_dim * in_dim);
    std.debug.assert(d_x.len == in_dim);
    for (0..out_dim) |r| {
        const dy = d_y[r];
        if (d_b) |db| db[r] += dy;
        const row_off = r * in_dim;
        for (0..in_dim) |c| {
            d_w[row_off + c] += dy * x[c];
            d_x[c] += dy * w[row_off + c];
        }
    }
}

/// Streaming multi-timescale echo state for incremental 1-unit-at-a-time inference.
pub fn EchoState(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();
        s: []Float, // [n_scales, d_mem]
        c_tmp: []Float, // [d_mem]
        bind_in: []Float, // [2 * d_mem]
        u_tmp: []Float, // [d_mem]

        pub fn init(allocator: Allocator, n_scales: usize, d_mem: usize) !Self {
            const s = try allocator.alloc(Float, n_scales * d_mem);
            errdefer allocator.free(s);
            const c_tmp = try allocator.alloc(Float, d_mem);
            errdefer allocator.free(c_tmp);
            const bind_in = try allocator.alloc(Float, 2 * d_mem);
            errdefer allocator.free(bind_in);
            const u_tmp = try allocator.alloc(Float, d_mem);
            @memset(s, 0);
            return .{
                .s = s,
                .c_tmp = c_tmp,
                .bind_in = bind_in,
                .u_tmp = u_tmp,
            };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.s);
            allocator.free(self.c_tmp);
            allocator.free(self.bind_in);
            allocator.free(self.u_tmp);
        }

        pub fn reset(self: *Self) void {
            @memset(self.s, 0);
        }
    };
}

/// Sequence cache saved by EchoBinder.forwardSequence for exact analytical BPTT.
pub fn EchoCache(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();
        seq_len: usize = 0,
        max_seq_len: usize,
        n_scales: usize,
        d_mem: usize,
        tokens: []usize, // [max_seq_len]
        lambdas: []Float, // [n_scales]
        s_all: []Float, // [max_seq_len, n_scales, d_mem]
        c_all: []Float, // [max_seq_len, d_mem]
        bind_in_all: []Float, // [max_seq_len, 2 * d_mem]
        u_all: []Float, // [max_seq_len, d_mem]
        // Scratch buffers for backward
        ds_carry: []Float, // [n_scales, d_mem]
        d_lambda: []Float, // [n_scales]
        d_u: []Float, // [d_mem]
        d_u_pre: []Float, // [d_mem]
        d_bind_in: []Float, // [2 * d_mem]

        pub fn init(allocator: Allocator, max_seq_len: usize, n_scales: usize, d_mem: usize) !Self {
            const tokens = try allocator.alloc(usize, max_seq_len);
            errdefer allocator.free(tokens);
            const lambdas = try allocator.alloc(Float, n_scales);
            errdefer allocator.free(lambdas);
            const s_all = try allocator.alloc(Float, max_seq_len * n_scales * d_mem);
            errdefer allocator.free(s_all);
            const c_all = try allocator.alloc(Float, max_seq_len * d_mem);
            errdefer allocator.free(c_all);
            const bind_in_all = try allocator.alloc(Float, max_seq_len * 2 * d_mem);
            errdefer allocator.free(bind_in_all);
            const u_all = try allocator.alloc(Float, max_seq_len * d_mem);
            errdefer allocator.free(u_all);
            const ds_carry = try allocator.alloc(Float, n_scales * d_mem);
            errdefer allocator.free(ds_carry);
            const d_lambda = try allocator.alloc(Float, n_scales);
            errdefer allocator.free(d_lambda);
            const d_u = try allocator.alloc(Float, d_mem);
            errdefer allocator.free(d_u);
            const d_u_pre = try allocator.alloc(Float, d_mem);
            errdefer allocator.free(d_u_pre);
            const d_bind_in = try allocator.alloc(Float, 2 * d_mem);
            return .{
                .max_seq_len = max_seq_len,
                .n_scales = n_scales,
                .d_mem = d_mem,
                .tokens = tokens,
                .lambdas = lambdas,
                .s_all = s_all,
                .c_all = c_all,
                .bind_in_all = bind_in_all,
                .u_all = u_all,
                .ds_carry = ds_carry,
                .d_lambda = d_lambda,
                .d_u = d_u,
                .d_u_pre = d_u_pre,
                .d_bind_in = d_bind_in,
            };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.tokens);
            allocator.free(self.lambdas);
            allocator.free(self.s_all);
            allocator.free(self.c_all);
            allocator.free(self.bind_in_all);
            allocator.free(self.u_all);
            allocator.free(self.ds_carry);
            allocator.free(self.d_lambda);
            allocator.free(self.d_u);
            allocator.free(self.d_u_pre);
            allocator.free(self.d_bind_in);
        }
    };
}

/// Mechanism 1A: O(1) Per-Event Multi-Timescale Sensory Echo Binder.
/// Runs strictly once per discrete event x_t to emit a frozen (k_t, v_t)
/// EpisodicTape slot and the initial fuzzy frontier seed z_0.
pub fn EchoBinder(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();

        vocab_size: usize,
        d_mem: usize,
        n_scales: usize,
        d_k: usize,
        d_v: usize,
        d_z: usize,

        embed: []Float, // [vocab_size, d_mem]
        logit_lambda: []Float, // [n_scales]
        scale_mix: []Float, // [n_scales, d_mem]
        w_bind: []Float, // [d_mem, 2 * d_mem]
        b_bind: []Float, // [d_mem]
        w_k: []Float, // [d_k, d_mem]
        w_v: []Float, // [d_v, d_mem]
        w_seed: []Float, // [d_z, d_mem]

        d_embed: []Float,
        d_logit_lambda: []Float,
        d_scale_mix: []Float,
        d_w_bind: []Float,
        d_b_bind: []Float,
        d_w_k: []Float,
        d_w_v: []Float,
        d_w_seed: []Float,

        pub fn init(allocator: Allocator, cfg: QuartzConfig, rng: *SplitMix64) !Self {
            const embed_len = cfg.vocab_size * cfg.d_mem;
            const scale_len = cfg.n_scales * cfg.d_mem;
            const bind_len = cfg.d_mem * 2 * cfg.d_mem;
            const wk_len = cfg.d_k * cfg.d_mem;
            const wv_len = cfg.d_v * cfg.d_mem;
            const wseed_len = cfg.d_z * cfg.d_mem;

            const embed = try allocator.alloc(Float, embed_len);
            errdefer allocator.free(embed);
            const logit_lambda = try allocator.alloc(Float, cfg.n_scales);
            errdefer allocator.free(logit_lambda);
            const scale_mix = try allocator.alloc(Float, scale_len);
            errdefer allocator.free(scale_mix);
            const w_bind = try allocator.alloc(Float, bind_len);
            errdefer allocator.free(w_bind);
            const b_bind = try allocator.alloc(Float, cfg.d_mem);
            errdefer allocator.free(b_bind);
            const w_k = try allocator.alloc(Float, wk_len);
            errdefer allocator.free(w_k);
            const w_v = try allocator.alloc(Float, wv_len);
            errdefer allocator.free(w_v);
            const w_seed = try allocator.alloc(Float, wseed_len);
            errdefer allocator.free(w_seed);

            const d_embed = try allocator.alloc(Float, embed_len);
            errdefer allocator.free(d_embed);
            const d_logit_lambda = try allocator.alloc(Float, cfg.n_scales);
            errdefer allocator.free(d_logit_lambda);
            const d_scale_mix = try allocator.alloc(Float, scale_len);
            errdefer allocator.free(d_scale_mix);
            const d_w_bind = try allocator.alloc(Float, bind_len);
            errdefer allocator.free(d_w_bind);
            const d_b_bind = try allocator.alloc(Float, cfg.d_mem);
            errdefer allocator.free(d_b_bind);
            const d_w_k = try allocator.alloc(Float, wk_len);
            errdefer allocator.free(d_w_k);
            const d_w_v = try allocator.alloc(Float, wv_len);
            errdefer allocator.free(d_w_v);
            const d_w_seed = try allocator.alloc(Float, wseed_len);
            errdefer allocator.free(d_w_seed);

            normalFill(Float, embed, rng, 0.5 / @sqrt(@as(f64, @floatFromInt(cfg.d_mem))));
            if (cfg.n_scales == 4) {
                const defaults = [_]f64{ 0.35, 0.70, 0.90, 0.97 };
                for (defaults, 0..) |lam, s| {
                    logit_lambda[s] = @floatCast(logit(lam));
                }
            } else if (cfg.n_scales == 1) {
                logit_lambda[0] = @floatCast(logit(0.70));
            } else {
                const lo = logit(0.35);
                const hi = logit(0.97);
                for (0..cfg.n_scales) |s| {
                    const frac = @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(cfg.n_scales - 1));
                    logit_lambda[s] = @floatCast(lo + frac * (hi - lo));
                }
            }
            const mix_init: Float = @floatCast(1.0 / @as(f64, @floatFromInt(cfg.n_scales)));
            @memset(scale_mix, mix_init);

            xavierFill(Float, w_bind, rng, 2 * cfg.d_mem, cfg.d_mem);
            @memset(b_bind, 0);
            xavierFill(Float, w_k, rng, cfg.d_mem, cfg.d_k);
            xavierFill(Float, w_v, rng, cfg.d_mem, cfg.d_v);
            xavierFill(Float, w_seed, rng, cfg.d_mem, cfg.d_z);
            // Slightly scale down initial seed projection so |z_0_i| < 1 cleanly.
            for (w_seed) |*v| v.* *= 0.5;

            var self = Self{
                .vocab_size = cfg.vocab_size,
                .d_mem = cfg.d_mem,
                .n_scales = cfg.n_scales,
                .d_k = cfg.d_k,
                .d_v = cfg.d_v,
                .d_z = cfg.d_z,
                .embed = embed,
                .logit_lambda = logit_lambda,
                .scale_mix = scale_mix,
                .w_bind = w_bind,
                .b_bind = b_bind,
                .w_k = w_k,
                .w_v = w_v,
                .w_seed = w_seed,
                .d_embed = d_embed,
                .d_logit_lambda = d_logit_lambda,
                .d_scale_mix = d_scale_mix,
                .d_w_bind = d_w_bind,
                .d_b_bind = d_b_bind,
                .d_w_k = d_w_k,
                .d_w_v = d_w_v,
                .d_w_seed = d_w_seed,
            };
            self.zeroGrad();
            return self;
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.embed);
            allocator.free(self.logit_lambda);
            allocator.free(self.scale_mix);
            allocator.free(self.w_bind);
            allocator.free(self.b_bind);
            allocator.free(self.w_k);
            allocator.free(self.w_v);
            allocator.free(self.w_seed);
            allocator.free(self.d_embed);
            allocator.free(self.d_logit_lambda);
            allocator.free(self.d_scale_mix);
            allocator.free(self.d_w_bind);
            allocator.free(self.d_b_bind);
            allocator.free(self.d_w_k);
            allocator.free(self.d_w_v);
            allocator.free(self.d_w_seed);
        }

        pub fn zeroGrad(self: *Self) void {
            zeroSlice(Float, self.d_embed);
            zeroSlice(Float, self.d_logit_lambda);
            zeroSlice(Float, self.d_scale_mix);
            zeroSlice(Float, self.d_w_bind);
            zeroSlice(Float, self.d_b_bind);
            zeroSlice(Float, self.d_w_k);
            zeroSlice(Float, self.d_w_v);
            zeroSlice(Float, self.d_w_seed);
        }

        pub fn paramViews(self: *Self) [8]ParamView(Float) {
            return .{
                .{ .name = "echo.embed", .data = self.embed, .grad = self.d_embed, .apply_weight_decay = true },
                .{ .name = "echo.logit_lambda", .data = self.logit_lambda, .grad = self.d_logit_lambda, .apply_weight_decay = false },
                .{ .name = "echo.scale_mix", .data = self.scale_mix, .grad = self.d_scale_mix, .apply_weight_decay = false },
                .{ .name = "echo.w_bind", .data = self.w_bind, .grad = self.d_w_bind, .apply_weight_decay = true },
                .{ .name = "echo.b_bind", .data = self.b_bind, .grad = self.d_b_bind, .apply_weight_decay = false },
                .{ .name = "echo.w_k", .data = self.w_k, .grad = self.d_w_k, .apply_weight_decay = true },
                .{ .name = "echo.w_v", .data = self.w_v, .grad = self.d_w_v, .apply_weight_decay = true },
                .{ .name = "echo.w_seed", .data = self.w_seed, .grad = self.d_w_seed, .apply_weight_decay = true },
            };
        }

        /// O(1) incremental step for streaming FSM inference.
        pub fn step(
            self: *const Self,
            token: usize,
            state: *EchoState(Float),
            out_k: []Float,
            out_v: []Float,
            out_z0: []Float,
        ) void {
            std.debug.assert(token < self.vocab_size);
            std.debug.assert(out_k.len == self.d_k);
            std.debug.assert(out_v.len == self.d_v);
            std.debug.assert(out_z0.len == self.d_z);

            const e_t = self.embed[token * self.d_mem .. (token + 1) * self.d_mem];
            @memset(state.c_tmp, 0);
            for (0..self.n_scales) |s| {
                const lam = sigmoid(Float, self.logit_lambda[s]);
                const one_minus = 1.0 - lam;
                const s_row = state.s[s * self.d_mem .. (s + 1) * self.d_mem];
                const mix_row = self.scale_mix[s * self.d_mem .. (s + 1) * self.d_mem];
                for (0..self.d_mem) |d| {
                    const updated = lam * s_row[d] + one_minus * e_t[d];
                    s_row[d] = updated;
                    state.c_tmp[d] += mix_row[d] * updated;
                }
            }
            @memcpy(state.bind_in[0..self.d_mem], e_t);
            @memcpy(state.bind_in[self.d_mem .. 2 * self.d_mem], state.c_tmp);
            matVec(Float, self.w_bind, self.b_bind, state.bind_in, state.u_tmp);
            for (state.u_tmp) |*u_i| u_i.* = std.math.tanh(u_i.*);
            matVec(Float, self.w_k, null, state.u_tmp, out_k);
            matVec(Float, self.w_v, null, state.u_tmp, out_v);
            matVec(Float, self.w_seed, null, state.u_tmp, out_z0);
        }

        /// Causal sequence echo scan writing frozen (k_t, v_t) into tape and seeds into out_z0.
        pub fn forwardSequence(
            self: *const Self,
            tokens: []const usize,
            tape: *EpisodicTape(Float),
            out_z0: []Float, // [T, d_z]
            cache: *EchoCache(Float),
        ) void {
            const seq_len = tokens.len;
            std.debug.assert(seq_len <= cache.max_seq_len);
            std.debug.assert(seq_len <= tape.max_seq_len);
            std.debug.assert(out_z0.len >= seq_len * self.d_z);

            cache.seq_len = seq_len;
            tape.reset();
            for (0..self.n_scales) |s| {
                cache.lambdas[s] = sigmoid(Float, self.logit_lambda[s]);
            }

            const stride_s = self.n_scales * self.d_mem;
            for (0..seq_len) |t| {
                const tok = tokens[t];
                std.debug.assert(tok < self.vocab_size);
                cache.tokens[t] = tok;
                const e_t = self.embed[tok * self.d_mem .. (tok + 1) * self.d_mem];
                const s_cur = cache.s_all[t * stride_s .. (t + 1) * stride_s];
                const c_t = cache.c_all[t * self.d_mem .. (t + 1) * self.d_mem];
                @memset(c_t, 0);

                for (0..self.n_scales) |s| {
                    const lam = cache.lambdas[s];
                    const one_minus = 1.0 - lam;
                    const s_row = s_cur[s * self.d_mem .. (s + 1) * self.d_mem];
                    const mix_row = self.scale_mix[s * self.d_mem .. (s + 1) * self.d_mem];
                    if (t == 0) {
                        for (0..self.d_mem) |d| {
                            const updated = one_minus * e_t[d];
                            s_row[d] = updated;
                            c_t[d] += mix_row[d] * updated;
                        }
                    } else {
                        const s_prev = cache.s_all[(t - 1) * stride_s + s * self.d_mem .. (t - 1) * stride_s + (s + 1) * self.d_mem];
                        for (0..self.d_mem) |d| {
                            const updated = lam * s_prev[d] + one_minus * e_t[d];
                            s_row[d] = updated;
                            c_t[d] += mix_row[d] * updated;
                        }
                    }
                }

                const bind_in = cache.bind_in_all[t * 2 * self.d_mem .. (t + 1) * 2 * self.d_mem];
                @memcpy(bind_in[0..self.d_mem], e_t);
                @memcpy(bind_in[self.d_mem .. 2 * self.d_mem], c_t);

                const u_t = cache.u_all[t * self.d_mem .. (t + 1) * self.d_mem];
                matVec(Float, self.w_bind, self.b_bind, bind_in, u_t);
                for (u_t) |*u_i| u_i.* = std.math.tanh(u_i.*);

                const k_t = tape.keys[t * self.d_k .. (t + 1) * self.d_k];
                const v_t = tape.vals[t * self.d_v .. (t + 1) * self.d_v];
                const z0_t = out_z0[t * self.d_z .. (t + 1) * self.d_z];
                matVec(Float, self.w_k, null, u_t, k_t);
                matVec(Float, self.w_v, null, u_t, v_t);
                matVec(Float, self.w_seed, null, u_t, z0_t);
            }
            tape.len = seq_len;
        }

        /// Exact analytical backward pass through the echo scan into EchoBinder gradients.
        pub fn backwardSequence(
            self: *Self,
            d_keys: []const Float, // [T, d_k]
            d_vals: []const Float, // [T, d_v]
            d_z0: []const Float, // [T, d_z]
            cache: *EchoCache(Float),
        ) void {
            const seq_len = cache.seq_len;
            const stride_s = self.n_scales * self.d_mem;
            @memset(cache.ds_carry, 0);
            @memset(cache.d_lambda, 0);

            var t = seq_len;
            while (t > 0) {
                t -= 1;
                const tok = cache.tokens[t];
                const e_t = self.embed[tok * self.d_mem .. (tok + 1) * self.d_mem];
                const u_t = cache.u_all[t * self.d_mem .. (t + 1) * self.d_mem];
                const bind_in = cache.bind_in_all[t * 2 * self.d_mem .. (t + 1) * 2 * self.d_mem];
                const dk_t = d_keys[t * self.d_k .. (t + 1) * self.d_k];
                const dv_t = d_vals[t * self.d_v .. (t + 1) * self.d_v];
                const dz0_t = d_z0[t * self.d_z .. (t + 1) * self.d_z];

                @memset(cache.d_u, 0);
                matVecBwd(Float, self.w_k, u_t, dk_t, self.d_w_k, null, cache.d_u);
                matVecBwd(Float, self.w_v, u_t, dv_t, self.d_w_v, null, cache.d_u);
                matVecBwd(Float, self.w_seed, u_t, dz0_t, self.d_w_seed, null, cache.d_u);

                for (0..self.d_mem) |d| {
                    const u_val = u_t[d];
                    cache.d_u_pre[d] = cache.d_u[d] * (1.0 - u_val * u_val);
                }

                @memset(cache.d_bind_in, 0);
                matVecBwd(Float, self.w_bind, bind_in, cache.d_u_pre, self.d_w_bind, self.d_b_bind, cache.d_bind_in);

                const de_t = cache.d_bind_in[0..self.d_mem];
                const dc_t = cache.d_bind_in[self.d_mem .. 2 * self.d_mem];
                const s_cur = cache.s_all[t * stride_s .. (t + 1) * stride_s];

                for (0..self.n_scales) |s| {
                    const lam = cache.lambdas[s];
                    const one_minus = 1.0 - lam;
                    const s_row = s_cur[s * self.d_mem .. (s + 1) * self.d_mem];
                    const mix_row = self.scale_mix[s * self.d_mem .. (s + 1) * self.d_mem];
                    const d_mix_row = self.d_scale_mix[s * self.d_mem .. (s + 1) * self.d_mem];
                    const ds_row = cache.ds_carry[s * self.d_mem .. (s + 1) * self.d_mem];
                    const s_prev_opt: ?[]const Float = if (t == 0)
                        null
                    else
                        cache.s_all[(t - 1) * stride_s + s * self.d_mem .. (t - 1) * stride_s + (s + 1) * self.d_mem];

                    for (0..self.d_mem) |d| {
                        d_mix_row[d] += dc_t[d] * s_row[d];
                        const ds_tot = ds_row[d] + dc_t[d] * mix_row[d];
                        const s_prev: Float = if (s_prev_opt) |sp| sp[d] else 0;
                        cache.d_lambda[s] += ds_tot * (s_prev - e_t[d]);
                        de_t[d] += ds_tot * one_minus;
                        ds_row[d] = ds_tot * lam;
                    }
                }

                const d_emb_row = self.d_embed[tok * self.d_mem .. (tok + 1) * self.d_mem];
                for (0..self.d_mem) |d| {
                    d_emb_row[d] += de_t[d];
                }
            }

            for (0..self.n_scales) |s| {
                const lam = cache.lambdas[s];
                self.d_logit_lambda[s] += cache.d_lambda[s] * lam * (1.0 - lam);
            }
        }
    };
}

/// Scratch cache for a single causal EpisodicTape read.
pub fn EpisodicReadCache(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();
        scores: []Float, // [max_seq_len]
        weights: []Float, // [max_seq_len]

        pub fn init(allocator: Allocator, max_seq_len: usize) !Self {
            const scores = try allocator.alloc(Float, max_seq_len);
            errdefer allocator.free(scores);
            const weights = try allocator.alloc(Float, max_seq_len);
            return .{ .scores = scores, .weights = weights };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.scores);
            allocator.free(self.weights);
        }
    };
}

/// Mechanism 1B: Write-Once Frozen Episodic Working Tape.
/// Past slots (k_t, v_t) are never re-iterated; queries read via causal match + blend
/// with a gentle learned exponential recency decay.
pub fn EpisodicTape(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();

        max_seq_len: usize,
        d_k: usize,
        d_v: usize,
        len: usize = 0,
        keys: []Float, // [max_seq_len, d_k]
        vals: []Float, // [max_seq_len, d_v]

        log_decay: []Float, // [1]
        d_log_decay: []Float, // [1]

        pub fn init(allocator: Allocator, cfg: QuartzConfig) !Self {
            const keys = try allocator.alloc(Float, cfg.max_seq_len * cfg.d_k);
            errdefer allocator.free(keys);
            const vals = try allocator.alloc(Float, cfg.max_seq_len * cfg.d_v);
            errdefer allocator.free(vals);
            const log_decay = try allocator.alloc(Float, 1);
            errdefer allocator.free(log_decay);
            const d_log_decay = try allocator.alloc(Float, 1);
            log_decay[0] = @floatCast(@log(0.05));
            d_log_decay[0] = 0;
            return .{
                .max_seq_len = cfg.max_seq_len,
                .d_k = cfg.d_k,
                .d_v = cfg.d_v,
                .keys = keys,
                .vals = vals,
                .log_decay = log_decay,
                .d_log_decay = d_log_decay,
            };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.keys);
            allocator.free(self.vals);
            allocator.free(self.log_decay);
            allocator.free(self.d_log_decay);
        }

        pub fn zeroGrad(self: *Self) void {
            self.d_log_decay[0] = 0;
        }

        pub fn paramViews(self: *Self) [1]ParamView(Float) {
            return .{
                .{ .name = "episodic.log_decay", .data = self.log_decay, .grad = self.d_log_decay, .apply_weight_decay = false },
            };
        }

        pub fn reset(self: *Self) void {
            self.len = 0;
        }

        pub fn append(self: *Self, k: []const Float, v: []const Float) !usize {
            if (self.len >= self.max_seq_len) return error.EpisodicTapeFull;
            std.debug.assert(k.len == self.d_k and v.len == self.d_v);
            const idx = self.len;
            @memcpy(self.keys[idx * self.d_k .. (idx + 1) * self.d_k], k);
            @memcpy(self.vals[idx * self.d_v .. (idx + 1) * self.d_v], v);
            self.len += 1;
            return idx;
        }

        /// Unified causal match + blend read across slots 0..t inclusive.
        pub fn readCausal(
            self: *const Self,
            q: []const Float,
            t: usize,
            out_r: []Float,
            scores_buf: []Float,
            out_weights: []Float,
        ) void {
            std.debug.assert(t < self.len);
            std.debug.assert(q.len == self.d_k and out_r.len == self.d_v);
            const n = t + 1;
            std.debug.assert(scores_buf.len >= n and out_weights.len >= n);

            const inv_sqrt_dk: Float = 1.0 / @sqrt(@as(Float, @floatFromInt(self.d_k)));
            const decay = @exp(self.log_decay[0]);
            const scores = scores_buf[0..n];
            const weights = out_weights[0..n];

            for (0..n) |j| {
                const k_j = self.keys[j * self.d_k .. (j + 1) * self.d_k];
                const dist: Float = @floatFromInt(t - j);
                scores[j] = dot(Float, q, k_j) * inv_sqrt_dk - decay * dist;
            }
            softmax(Float, scores, weights);

            @memset(out_r, 0);
            for (0..n) |j| {
                const w_j = weights[j];
                const v_j = self.vals[j * self.d_v .. (j + 1) * self.d_v];
                for (0..self.d_v) |d| {
                    out_r[d] += w_j * v_j[d];
                }
            }
        }

        /// Exact analytical backward for causal match + blend read.
        /// Accumulates into d_q, d_keys[0..t+1], d_vals[0..t+1], and self.d_log_decay.
        pub fn readCausalBwd(
            self: *Self,
            q: []const Float,
            t: usize,
            weights_full: []const Float,
            d_r: []const Float,
            d_q: []Float,
            d_keys: []Float,
            d_vals: []Float,
        ) void {
            std.debug.assert(t < self.len);
            const n = t + 1;
            const weights = weights_full[0..n];
            const inv_sqrt_dk: Float = 1.0 / @sqrt(@as(Float, @floatFromInt(self.d_k)));
            const decay = @exp(self.log_decay[0]);

            var dot_wdw: Float = 0;
            for (0..n) |j| {
                const v_j = self.vals[j * self.d_v .. (j + 1) * self.d_v];
                const d_w_j = dot(Float, d_r, v_j);
                dot_wdw += weights[j] * d_w_j;
            }

            var d_decay: Float = 0;
            for (0..n) |j| {
                const w_j = weights[j];
                const v_j = self.vals[j * self.d_v .. (j + 1) * self.d_v];
                const dv_j = d_vals[j * self.d_v .. (j + 1) * self.d_v];
                for (0..self.d_v) |d| {
                    dv_j[d] += w_j * d_r[d];
                }
                const d_w_j = dot(Float, d_r, v_j);
                const d_score_j = w_j * (d_w_j - dot_wdw);
                const scaled = d_score_j * inv_sqrt_dk;
                const k_j = self.keys[j * self.d_k .. (j + 1) * self.d_k];
                const dk_j = d_keys[j * self.d_k .. (j + 1) * self.d_k];
                for (0..self.d_k) |d| {
                    d_q[d] += scaled * k_j[d];
                    dk_j[d] += scaled * q[d];
                }
                const dist: Float = @floatFromInt(t - j);
                d_decay -= d_score_j * dist;
            }
            self.d_log_decay[0] += d_decay * decay;
        }
    };
}

/// Cache of the exact sparse Top-m slots touched by a LongTermMemory read.
pub fn SparseReadCache(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();
        top_m: usize,
        i_idx: []usize, // [top_m]
        j_idx: []usize, // [top_m]
        slot_idx: []usize, // [top_m]
        scores: []Float, // [top_m]
        weights: []Float, // [top_m]

        pub fn init(allocator: Allocator, top_m: usize) !Self {
            const i_idx = try allocator.alloc(usize, top_m);
            errdefer allocator.free(i_idx);
            const j_idx = try allocator.alloc(usize, top_m);
            errdefer allocator.free(j_idx);
            const slot_idx = try allocator.alloc(usize, top_m);
            errdefer allocator.free(slot_idx);
            const scores = try allocator.alloc(Float, top_m);
            errdefer allocator.free(scores);
            const weights = try allocator.alloc(Float, top_m);
            return .{
                .top_m = top_m,
                .i_idx = i_idx,
                .j_idx = j_idx,
                .slot_idx = slot_idx,
                .scores = scores,
                .weights = weights,
            };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.i_idx);
            allocator.free(self.j_idx);
            allocator.free(self.slot_idx);
            allocator.free(self.scores);
            allocator.free(self.weights);
        }
    };
}

/// Reusable scratch buffers for Product-Key candidate selection (zero hot-loop mallocs).
pub fn SparseReadScratch(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();
        s1: []Float, // [G]
        s2: []Float, // [G]
        top1_idx: []usize, // [c]
        top1_val: []Float, // [c]
        top2_idx: []usize, // [c]
        top2_val: []Float, // [c]

        pub fn init(allocator: Allocator, grid: usize, cand_width: usize) !Self {
            const s1 = try allocator.alloc(Float, grid);
            errdefer allocator.free(s1);
            const s2 = try allocator.alloc(Float, grid);
            errdefer allocator.free(s2);
            const top1_idx = try allocator.alloc(usize, cand_width);
            errdefer allocator.free(top1_idx);
            const top1_val = try allocator.alloc(Float, cand_width);
            errdefer allocator.free(top1_val);
            const top2_idx = try allocator.alloc(usize, cand_width);
            errdefer allocator.free(top2_idx);
            const top2_val = try allocator.alloc(Float, cand_width);
            return .{
                .s1 = s1,
                .s2 = s2,
                .top1_idx = top1_idx,
                .top1_val = top1_val,
                .top2_idx = top2_idx,
                .top2_val = top2_val,
            };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.s1);
            allocator.free(self.s2);
            allocator.free(self.top1_idx);
            allocator.free(self.top1_val);
            allocator.free(self.top2_idx);
            allocator.free(self.top2_val);
        }
    };
}

/// Inserts (val, idx) into descending top-k arrays; smaller index breaks ties deterministically.
fn selectTopK(
    comptime Float: type,
    scores: []const Float,
    out_idx: []usize,
    out_val: []Float,
) void {
    const k = out_idx.len;
    var filled: usize = 0;
    for (scores, 0..) |val, idx| {
        if (filled == k) {
            const worst_val = out_val[k - 1];
            const worst_idx = out_idx[k - 1];
            if (val < worst_val or (val == worst_val and idx > worst_idx)) continue;
        }
        var pos = filled;
        if (pos == k) {
            pos = k - 1;
        } else {
            filled += 1;
        }
        while (pos > 0) {
            const prev_val = out_val[pos - 1];
            const prev_idx = out_idx[pos - 1];
            if (val > prev_val or (val == prev_val and idx < prev_idx)) {
                out_val[pos] = prev_val;
                out_idx[pos] = prev_idx;
                pos -= 1;
            } else {
                break;
            }
        }
        out_val[pos] = val;
        out_idx[pos] = idx;
    }
}

/// Mechanism 1C: Dormant Product-Key Sparse Associative Long-Term Memory Bank.
/// Scores 2*G sub-keys instead of G*G full keys, then gathers only Top-m value slots.
pub fn LongTermMemory(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();

        grid: usize,
        d_pk: usize,
        d_v: usize,
        top_m: usize,
        cand_width: usize,

        k1: []Float, // [G, d_pk]
        k2: []Float, // [G, d_pk]
        v_mem: []Float, // [G * G, d_v]

        d_k1: []Float,
        d_k2: []Float,
        d_v_mem: []Float,

        pub fn init(allocator: Allocator, cfg: QuartzConfig, rng: *SplitMix64) !Self {
            const g = cfg.ltm_grid;
            const k_len = g * cfg.d_pk;
            const v_len = g * g * cfg.d_v;

            const k1 = try allocator.alloc(Float, k_len);
            errdefer allocator.free(k1);
            const k2 = try allocator.alloc(Float, k_len);
            errdefer allocator.free(k2);
            const v_mem = try allocator.alloc(Float, v_len);
            errdefer allocator.free(v_mem);

            const d_k1 = try allocator.alloc(Float, k_len);
            errdefer allocator.free(d_k1);
            const d_k2 = try allocator.alloc(Float, k_len);
            errdefer allocator.free(d_k2);
            const d_v_mem = try allocator.alloc(Float, v_len);
            errdefer allocator.free(d_v_mem);

            const k_std = 1.0 / @sqrt(@as(f64, @floatFromInt(cfg.d_pk)));
            const v_std = 0.25 / @sqrt(@as(f64, @floatFromInt(cfg.d_v)));
            normalFill(Float, k1, rng, k_std);
            normalFill(Float, k2, rng, k_std);
            normalFill(Float, v_mem, rng, v_std);

            var self = Self{
                .grid = g,
                .d_pk = cfg.d_pk,
                .d_v = cfg.d_v,
                .top_m = cfg.top_m,
                .cand_width = cfg.ltmCandidateWidth(),
                .k1 = k1,
                .k2 = k2,
                .v_mem = v_mem,
                .d_k1 = d_k1,
                .d_k2 = d_k2,
                .d_v_mem = d_v_mem,
            };
            self.zeroGrad();
            return self;
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.k1);
            allocator.free(self.k2);
            allocator.free(self.v_mem);
            allocator.free(self.d_k1);
            allocator.free(self.d_k2);
            allocator.free(self.d_v_mem);
        }

        pub fn zeroGrad(self: *Self) void {
            zeroSlice(Float, self.d_k1);
            zeroSlice(Float, self.d_k2);
            zeroSlice(Float, self.d_v_mem);
        }

        pub fn paramViews(self: *Self) [3]ParamView(Float) {
            return .{
                .{ .name = "ltm.k1", .data = self.k1, .grad = self.d_k1, .apply_weight_decay = true },
                .{ .name = "ltm.k2", .data = self.k2, .grad = self.d_k2, .apply_weight_decay = true },
                .{ .name = "ltm.v_mem", .data = self.v_mem, .grad = self.d_v_mem, .apply_weight_decay = true },
            };
        }

        /// Factorized Product-Key sparse Top-m read.
        pub fn readSparse(
            self: *const Self,
            q: []const Float,
            top_m_req: usize,
            out_r: []Float,
            cache: *SparseReadCache(Float),
            scratch: *SparseReadScratch(Float),
        ) void {
            std.debug.assert(q.len == 2 * self.d_pk);
            std.debug.assert(out_r.len == self.d_v);
            const m = top_m_req;
            std.debug.assert(m > 0 and m <= cache.top_m);

            const q1 = q[0..self.d_pk];
            const q2 = q[self.d_pk .. 2 * self.d_pk];
            const inv_sqrt_dpk: Float = 1.0 / @sqrt(@as(Float, @floatFromInt(self.d_pk)));

            for (0..self.grid) |i| {
                const k1_i = self.k1[i * self.d_pk .. (i + 1) * self.d_pk];
                const k2_i = self.k2[i * self.d_pk .. (i + 1) * self.d_pk];
                scratch.s1[i] = dot(Float, k1_i, q1) * inv_sqrt_dpk;
                scratch.s2[i] = dot(Float, k2_i, q2) * inv_sqrt_dpk;
            }

            const c = @min(self.grid, @max(m, 4));
            std.debug.assert(c <= scratch.top1_idx.len);
            selectTopK(Float, scratch.s1, scratch.top1_idx[0..c], scratch.top1_val[0..c]);
            selectTopK(Float, scratch.s2, scratch.top2_idx[0..c], scratch.top2_val[0..c]);

            var filled: usize = 0;
            for (0..c) |a| {
                const i = scratch.top1_idx[a];
                const v1 = scratch.top1_val[a];
                for (0..c) |b| {
                    const j = scratch.top2_idx[b];
                    const score = v1 + scratch.top2_val[b];
                    const slot = i * self.grid + j;
                    if (filled == m) {
                        const worst_score = cache.scores[m - 1];
                        const worst_slot = cache.slot_idx[m - 1];
                        if (score < worst_score or (score == worst_score and slot > worst_slot)) continue;
                    }
                    var pos = filled;
                    if (pos == m) {
                        pos = m - 1;
                    } else {
                        filled += 1;
                    }
                    while (pos > 0) {
                        const prev_score = cache.scores[pos - 1];
                        const prev_slot = cache.slot_idx[pos - 1];
                        if (score > prev_score or (score == prev_score and slot < prev_slot)) {
                            cache.scores[pos] = prev_score;
                            cache.slot_idx[pos] = prev_slot;
                            cache.i_idx[pos] = cache.i_idx[pos - 1];
                            cache.j_idx[pos] = cache.j_idx[pos - 1];
                            pos -= 1;
                        } else {
                            break;
                        }
                    }
                    cache.scores[pos] = score;
                    cache.slot_idx[pos] = slot;
                    cache.i_idx[pos] = i;
                    cache.j_idx[pos] = j;
                }
            }
            std.debug.assert(filled == m);
            softmax(Float, cache.scores[0..m], cache.weights[0..m]);

            @memset(out_r, 0);
            for (0..m) |a| {
                const w_a = cache.weights[a];
                const slot = cache.slot_idx[a];
                const v_row = self.v_mem[slot * self.d_v .. (slot + 1) * self.d_v];
                for (0..self.d_v) |d| {
                    out_r[d] += w_a * v_row[d];
                }
            }
        }

        /// Exact analytical backward through ONLY the selected Top-m sparse slots.
        pub fn readSparseBwd(
            self: *Self,
            q: []const Float,
            m: usize,
            d_r: []const Float,
            cache: *const SparseReadCache(Float),
            d_q: []Float,
        ) void {
            std.debug.assert(q.len == 2 * self.d_pk and d_q.len == 2 * self.d_pk);
            std.debug.assert(d_r.len == self.d_v);
            const q1 = q[0..self.d_pk];
            const q2 = q[self.d_pk .. 2 * self.d_pk];
            const dq1 = d_q[0..self.d_pk];
            const dq2 = d_q[self.d_pk .. 2 * self.d_pk];
            const inv_sqrt_dpk: Float = 1.0 / @sqrt(@as(Float, @floatFromInt(self.d_pk)));

            var dot_wdw: Float = 0;
            for (0..m) |a| {
                const slot = cache.slot_idx[a];
                const v_row = self.v_mem[slot * self.d_v .. (slot + 1) * self.d_v];
                dot_wdw += cache.weights[a] * dot(Float, d_r, v_row);
            }

            for (0..m) |a| {
                const w_a = cache.weights[a];
                const slot = cache.slot_idx[a];
                const v_row = self.v_mem[slot * self.d_v .. (slot + 1) * self.d_v];
                const dv_row = self.d_v_mem[slot * self.d_v .. (slot + 1) * self.d_v];
                for (0..self.d_v) |d| {
                    dv_row[d] += w_a * d_r[d];
                }

                const d_w_a = dot(Float, d_r, v_row);
                const d_score_a = w_a * (d_w_a - dot_wdw);
                const scaled = d_score_a * inv_sqrt_dpk;

                const i = cache.i_idx[a];
                const j = cache.j_idx[a];
                const k1_row = self.k1[i * self.d_pk .. (i + 1) * self.d_pk];
                const dk1_row = self.d_k1[i * self.d_pk .. (i + 1) * self.d_pk];
                const k2_row = self.k2[j * self.d_pk .. (j + 1) * self.d_pk];
                const dk2_row = self.d_k2[j * self.d_pk .. (j + 1) * self.d_pk];

                for (0..self.d_pk) |d| {
                    dq1[d] += scaled * k1_row[d];
                    dk1_row[d] += scaled * q1[d];
                    dq2[d] += scaled * k2_row[d];
                    dk2_row[d] += scaled * q2[d];
                }
            }
        }
    };
}
