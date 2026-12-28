const std = @import("std");
const mem = @import("memory.zig");

const Allocator = std.mem.Allocator;
const assertFloat = mem.assertFloat;

/// Deterministic crystal clock phase phi(k) in R^{d_phase}.
/// Exact normalized phase k / K_max for k < K_max; clamped at 1.0 for k >= K_max
/// so extended inference horizons remain bounded and autonomous.
pub fn fillClockPhase(comptime Float: type, k: usize, k_max: usize, out: []Float) void {
    assertFloat(Float);
    std.debug.assert(out.len >= 2 and k_max > 0);
    const tau_raw = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(k_max));
    const tau = @min(tau_raw, 1.0);
    if (out.len == 2) {
        out[0] = @floatCast(@sin(std.math.pi * tau));
        out[1] = @floatCast(@cos(std.math.pi * tau));
        return;
    }
    out[0] = @floatCast(tau);
    var idx: usize = 1;
    var freq: f64 = 2.0 * std.math.pi;
    while (idx < out.len) : (freq *= 2.0) {
        out[idx] = @floatCast(@sin(freq * tau));
        idx += 1;
        if (idx < out.len) {
            out[idx] = @floatCast(@cos(freq * tau));
            idx += 1;
        }
    }
}

/// Saved per-tick activations enabling exact analytical BPTT and FSM parity tracing.
pub fn TickCache(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();
        t: usize = 0,
        k: usize = 0,
        z_in: []Float, // [d_z]
        z_hat: []Float, // [d_z]
        inv_rms_z: Float = 0,
        phi: []Float, // [d_phase]
        q_ep: []Float, // [d_k]
        ep_scores: []Float, // [max_seq_len]
        ep_weights: []Float, // [max_seq_len]
        r_ep: []Float, // [d_v]
        eff_in: []Float, // [d_z + d_v + d_phase]
        effort: Float = 0,
        q_lt: []Float, // [d_k]
        sparse: mem.SparseReadCache(Float),
        r_lt_raw: []Float, // [d_v]
        r_lt: []Float, // [d_v]
        inp: []Float, // [d_z + 2*d_v + d_phase]
        cand: []Float, // [d_z]
        gate: []Float, // [d_z]
        dz: []Float, // [d_z]
        z_next: []Float, // [d_z]
        dz_norm: Float = 0,
        z_norm: Float = 0,
        settle: Float = 0,
        hazard: Float = 0,

        pub fn init(allocator: Allocator, cfg: mem.QuartzConfig) !Self {
            const d_eff_in = cfg.d_z + cfg.d_v + cfg.d_phase;
            const d_inp = cfg.d_z + 2 * cfg.d_v + cfg.d_phase;

            const z_in = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(z_in);
            const z_hat = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(z_hat);
            const phi = try allocator.alloc(Float, cfg.d_phase);
            errdefer allocator.free(phi);
            const q_ep = try allocator.alloc(Float, cfg.d_k);
            errdefer allocator.free(q_ep);
            const ep_scores = try allocator.alloc(Float, cfg.max_seq_len);
            errdefer allocator.free(ep_scores);
            const ep_weights = try allocator.alloc(Float, cfg.max_seq_len);
            errdefer allocator.free(ep_weights);
            const r_ep = try allocator.alloc(Float, cfg.d_v);
            errdefer allocator.free(r_ep);
            const eff_in = try allocator.alloc(Float, d_eff_in);
            errdefer allocator.free(eff_in);
            const q_lt = try allocator.alloc(Float, cfg.d_k);
            errdefer allocator.free(q_lt);
            var sparse = try mem.SparseReadCache(Float).init(allocator, cfg.top_m);
            errdefer sparse.deinit(allocator);
            const r_lt_raw = try allocator.alloc(Float, cfg.d_v);
            errdefer allocator.free(r_lt_raw);
            const r_lt = try allocator.alloc(Float, cfg.d_v);
            errdefer allocator.free(r_lt);
            const inp = try allocator.alloc(Float, d_inp);
            errdefer allocator.free(inp);
            const cand = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(cand);
            const gate = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(gate);
            const dz = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(dz);
            const z_next = try allocator.alloc(Float, cfg.d_z);

            return .{
                .z_in = z_in,
                .z_hat = z_hat,
                .phi = phi,
                .q_ep = q_ep,
                .ep_scores = ep_scores,
                .ep_weights = ep_weights,
                .r_ep = r_ep,
                .eff_in = eff_in,
                .q_lt = q_lt,
                .sparse = sparse,
                .r_lt_raw = r_lt_raw,
                .r_lt = r_lt,
                .inp = inp,
                .cand = cand,
                .gate = gate,
                .dz = dz,
                .z_next = z_next,
            };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.z_in);
            allocator.free(self.z_hat);
            allocator.free(self.phi);
            allocator.free(self.q_ep);
            allocator.free(self.ep_scores);
            allocator.free(self.ep_weights);
            allocator.free(self.r_ep);
            allocator.free(self.eff_in);
            allocator.free(self.q_lt);
            self.sparse.deinit(allocator);
            allocator.free(self.r_lt_raw);
            allocator.free(self.r_lt);
            allocator.free(self.inp);
            allocator.free(self.cand);
            allocator.free(self.gate);
            allocator.free(self.dz);
            allocator.free(self.z_next);
        }
    };
}

/// Reusable scratch buffers for Loop backward pass (zero hot-loop allocations).
pub fn LoopBackwardScratch(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();
        d_z_next: []Float,
        d_dz: []Float,
        d_cand_pre: []Float,
        d_gate_pre: []Float,
        d_inp: []Float,
        d_rlt_raw: []Float,
        d_qlt: []Float,
        d_eff_in: []Float,
        d_rep: []Float,
        d_qep: []Float,
        d_zhat: []Float,
        d_p_pop: []Float,
        d_h: []Float,

        pub fn init(allocator: Allocator, cfg: mem.QuartzConfig) !Self {
            const d_eff_in = cfg.d_z + cfg.d_v + cfg.d_phase;
            const d_inp = cfg.d_z + 2 * cfg.d_v + cfg.d_phase;

            const d_z_next = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_z_next);
            const d_dz = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_dz);
            const d_cand_pre = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_cand_pre);
            const d_gate_pre = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_gate_pre);
            const d_inp_buf = try allocator.alloc(Float, d_inp);
            errdefer allocator.free(d_inp_buf);
            const d_rlt_raw = try allocator.alloc(Float, cfg.d_v);
            errdefer allocator.free(d_rlt_raw);
            const d_qlt = try allocator.alloc(Float, cfg.d_k);
            errdefer allocator.free(d_qlt);
            const d_eff_in_buf = try allocator.alloc(Float, d_eff_in);
            errdefer allocator.free(d_eff_in_buf);
            const d_rep = try allocator.alloc(Float, cfg.d_v);
            errdefer allocator.free(d_rep);
            const d_qep = try allocator.alloc(Float, cfg.d_k);
            errdefer allocator.free(d_qep);
            const d_zhat = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_zhat);
            const d_p_pop = try allocator.alloc(Float, cfg.k_max);
            errdefer allocator.free(d_p_pop);
            const d_h = try allocator.alloc(Float, cfg.k_max);

            return .{
                .d_z_next = d_z_next,
                .d_dz = d_dz,
                .d_cand_pre = d_cand_pre,
                .d_gate_pre = d_gate_pre,
                .d_inp = d_inp_buf,
                .d_rlt_raw = d_rlt_raw,
                .d_qlt = d_qlt,
                .d_eff_in = d_eff_in_buf,
                .d_rep = d_rep,
                .d_qep = d_qep,
                .d_zhat = d_zhat,
                .d_p_pop = d_p_pop,
                .d_h = d_h,
            };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.d_z_next);
            allocator.free(self.d_dz);
            allocator.free(self.d_cand_pre);
            allocator.free(self.d_gate_pre);
            allocator.free(self.d_inp);
            allocator.free(self.d_rlt_raw);
            allocator.free(self.d_qlt);
            allocator.free(self.d_eff_in);
            allocator.free(self.d_rep);
            allocator.free(self.d_qep);
            allocator.free(self.d_zhat);
            allocator.free(self.d_p_pop);
            allocator.free(self.d_h);
        }
    };
}

/// Mechanism 2: Recurrent Latent Thought Loop operating solely on the frontier latent z_k.
pub fn QuartzLoop(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();

        d_z: usize,
        d_k: usize,
        d_v: usize,
        d_phase: usize,
        d_eff_in: usize,
        d_inp: usize,
        k_max: usize,
        top_m: usize,
        rms_eps: Float,
        settle_eps: Float,

        w_qep: []Float, // [d_k, d_z]
        w_qlt: []Float, // [d_k, d_z]
        w_e: []Float, // [d_eff_in]
        b_e: []Float, // [1]
        w_c: []Float, // [d_z, d_inp]
        b_c: []Float, // [d_z]
        w_g: []Float, // [d_z, d_inp]
        b_g: []Float, // [d_z]
        w_pop: []Float, // [d_z]
        log_gamma: []Float, // [1]
        b_pop: []Float, // [1]

        d_w_qep: []Float,
        d_w_qlt: []Float,
        d_w_e: []Float,
        d_b_e: []Float,
        d_w_c: []Float,
        d_b_c: []Float,
        d_w_g: []Float,
        d_b_g: []Float,
        d_w_pop: []Float,
        d_log_gamma: []Float,
        d_b_pop: []Float,

        pub fn init(allocator: Allocator, cfg: mem.QuartzConfig, rng: *mem.SplitMix64) !Self {
            const d_eff_in = cfg.d_z + cfg.d_v + cfg.d_phase;
            const d_inp = cfg.d_z + 2 * cfg.d_v + cfg.d_phase;
            const wq_len = cfg.d_k * cfg.d_z;
            const wi_len = cfg.d_z * d_inp;

            const w_qep = try allocator.alloc(Float, wq_len);
            errdefer allocator.free(w_qep);
            const w_qlt = try allocator.alloc(Float, wq_len);
            errdefer allocator.free(w_qlt);
            const w_e = try allocator.alloc(Float, d_eff_in);
            errdefer allocator.free(w_e);
            const b_e = try allocator.alloc(Float, 1);
            errdefer allocator.free(b_e);
            const w_c = try allocator.alloc(Float, wi_len);
            errdefer allocator.free(w_c);
            const b_c = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(b_c);
            const w_g = try allocator.alloc(Float, wi_len);
            errdefer allocator.free(w_g);
            const b_g = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(b_g);
            const w_pop = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(w_pop);
            const log_gamma = try allocator.alloc(Float, 1);
            errdefer allocator.free(log_gamma);
            const b_pop = try allocator.alloc(Float, 1);
            errdefer allocator.free(b_pop);

            const d_w_qep = try allocator.alloc(Float, wq_len);
            errdefer allocator.free(d_w_qep);
            const d_w_qlt = try allocator.alloc(Float, wq_len);
            errdefer allocator.free(d_w_qlt);
            const d_w_e = try allocator.alloc(Float, d_eff_in);
            errdefer allocator.free(d_w_e);
            const d_b_e = try allocator.alloc(Float, 1);
            errdefer allocator.free(d_b_e);
            const d_w_c = try allocator.alloc(Float, wi_len);
            errdefer allocator.free(d_w_c);
            const d_b_c = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_b_c);
            const d_w_g = try allocator.alloc(Float, wi_len);
            errdefer allocator.free(d_w_g);
            const d_b_g = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_b_g);
            const d_w_pop = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_w_pop);
            const d_log_gamma = try allocator.alloc(Float, 1);
            errdefer allocator.free(d_log_gamma);
            const d_b_pop = try allocator.alloc(Float, 1);
            errdefer allocator.free(d_b_pop);

            mem.xavierFill(Float, w_qep, rng, cfg.d_z, cfg.d_k);
            mem.xavierFill(Float, w_qlt, rng, cfg.d_z, cfg.d_k);
            mem.normalFill(Float, w_e, rng, 0.25 / @sqrt(@as(f64, @floatFromInt(d_eff_in))));
            b_e[0] = -0.5;
            mem.xavierFill(Float, w_c, rng, d_inp, cfg.d_z);
            @memset(b_c, 0);
            mem.xavierFill(Float, w_g, rng, d_inp, cfg.d_z);
            @memset(b_g, -0.25);
            mem.normalFill(Float, w_pop, rng, 0.2 / @sqrt(@as(f64, @floatFromInt(cfg.d_z))));
            log_gamma[0] = @floatCast(@log(2.0));
            b_pop[0] = 0.0;

            var self = Self{
                .d_z = cfg.d_z,
                .d_k = cfg.d_k,
                .d_v = cfg.d_v,
                .d_phase = cfg.d_phase,
                .d_eff_in = d_eff_in,
                .d_inp = d_inp,
                .k_max = cfg.k_max,
                .top_m = cfg.top_m,
                .rms_eps = @floatCast(cfg.rms_eps),
                .settle_eps = @floatCast(cfg.settle_eps),
                .w_qep = w_qep,
                .w_qlt = w_qlt,
                .w_e = w_e,
                .b_e = b_e,
                .w_c = w_c,
                .b_c = b_c,
                .w_g = w_g,
                .b_g = b_g,
                .w_pop = w_pop,
                .log_gamma = log_gamma,
                .b_pop = b_pop,
                .d_w_qep = d_w_qep,
                .d_w_qlt = d_w_qlt,
                .d_w_e = d_w_e,
                .d_b_e = d_b_e,
                .d_w_c = d_w_c,
                .d_b_c = d_b_c,
                .d_w_g = d_w_g,
                .d_b_g = d_b_g,
                .d_w_pop = d_w_pop,
                .d_log_gamma = d_log_gamma,
                .d_b_pop = d_b_pop,
            };
            self.zeroGrad();
            return self;
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.w_qep);
            allocator.free(self.w_qlt);
            allocator.free(self.w_e);
            allocator.free(self.b_e);
            allocator.free(self.w_c);
            allocator.free(self.b_c);
            allocator.free(self.w_g);
            allocator.free(self.b_g);
            allocator.free(self.w_pop);
            allocator.free(self.log_gamma);
            allocator.free(self.b_pop);
            allocator.free(self.d_w_qep);
            allocator.free(self.d_w_qlt);
            allocator.free(self.d_w_e);
            allocator.free(self.d_b_e);
            allocator.free(self.d_w_c);
            allocator.free(self.d_b_c);
            allocator.free(self.d_w_g);
            allocator.free(self.d_b_g);
            allocator.free(self.d_w_pop);
            allocator.free(self.d_log_gamma);
            allocator.free(self.d_b_pop);
        }

        pub fn zeroGrad(self: *Self) void {
            mem.zeroSlice(Float, self.d_w_qep);
            mem.zeroSlice(Float, self.d_w_qlt);
            mem.zeroSlice(Float, self.d_w_e);
            mem.zeroSlice(Float, self.d_b_e);
            mem.zeroSlice(Float, self.d_w_c);
            mem.zeroSlice(Float, self.d_b_c);
            mem.zeroSlice(Float, self.d_w_g);
            mem.zeroSlice(Float, self.d_b_g);
            mem.zeroSlice(Float, self.d_w_pop);
            mem.zeroSlice(Float, self.d_log_gamma);
            mem.zeroSlice(Float, self.d_b_pop);
        }

        pub fn paramViews(self: *Self) [11]mem.ParamView(Float) {
            return .{
                .{ .name = "loop.w_qep", .data = self.w_qep, .grad = self.d_w_qep, .apply_weight_decay = true },
                .{ .name = "loop.w_qlt", .data = self.w_qlt, .grad = self.d_w_qlt, .apply_weight_decay = true },
                .{ .name = "loop.w_e", .data = self.w_e, .grad = self.d_w_e, .apply_weight_decay = false },
                .{ .name = "loop.b_e", .data = self.b_e, .grad = self.d_b_e, .apply_weight_decay = false },
                .{ .name = "loop.w_c", .data = self.w_c, .grad = self.d_w_c, .apply_weight_decay = true },
                .{ .name = "loop.b_c", .data = self.b_c, .grad = self.d_b_c, .apply_weight_decay = false },
                .{ .name = "loop.w_g", .data = self.w_g, .grad = self.d_w_g, .apply_weight_decay = true },
                .{ .name = "loop.b_g", .data = self.b_g, .grad = self.d_b_g, .apply_weight_decay = false },
                .{ .name = "loop.w_pop", .data = self.w_pop, .grad = self.d_w_pop, .apply_weight_decay = false },
                .{ .name = "loop.log_gamma", .data = self.log_gamma, .grad = self.d_log_gamma, .apply_weight_decay = false },
                .{ .name = "loop.b_pop", .data = self.b_pop, .grad = self.d_b_pop, .apply_weight_decay = false },
            };
        }

        /// Executes one Quartz contractive attractor tick on frontier state z_k.
        pub fn stepForward(
            self: *const Self,
            z_k: []const Float,
            k: usize,
            t: usize,
            tape: *const mem.EpisodicTape(Float),
            ltm: *const mem.LongTermMemory(Float),
            sparse_scratch: *mem.SparseReadScratch(Float),
            cache: *TickCache(Float),
        ) void {
            std.debug.assert(z_k.len == self.d_z);
            cache.t = t;
            cache.k = k;
            @memcpy(cache.z_in, z_k);

            // 1. Unit-sphere normalization + clock phase.
            cache.inv_rms_z = mem.rmsNormFwd(Float, cache.z_in, cache.z_hat, self.rms_eps);
            fillClockPhase(Float, k, self.k_max, cache.phi);

            // 2. Unified match + blend reads (episodic working tape + effort-gated dormant LTM).
            mem.matVec(Float, self.w_qep, null, cache.z_hat, cache.q_ep);
            tape.readCausal(cache.q_ep, t, cache.r_ep, cache.ep_scores, cache.ep_weights);

            @memcpy(cache.eff_in[0..self.d_z], cache.z_hat);
            @memcpy(cache.eff_in[self.d_z .. self.d_z + self.d_v], cache.r_ep);
            @memcpy(cache.eff_in[self.d_z + self.d_v .. self.d_eff_in], cache.phi);
            const eff_logit = mem.dot(Float, self.w_e, cache.eff_in) + self.b_e[0];
            cache.effort = mem.sigmoid(Float, eff_logit);

            mem.matVec(Float, self.w_qlt, null, cache.z_hat, cache.q_lt);
            ltm.readSparse(cache.q_lt, self.top_m, cache.r_lt_raw, &cache.sparse, sparse_scratch);
            for (0..self.d_v) |d| {
                cache.r_lt[d] = cache.effort * cache.r_lt_raw[d];
            }

            // 3. Fuzzy -> Full contractive attractor ODE.
            @memcpy(cache.inp[0..self.d_z], cache.z_hat);
            @memcpy(cache.inp[self.d_z .. self.d_z + self.d_v], cache.r_ep);
            @memcpy(cache.inp[self.d_z + self.d_v .. self.d_z + 2 * self.d_v], cache.r_lt);
            @memcpy(cache.inp[self.d_z + 2 * self.d_v .. self.d_inp], cache.phi);

            mem.matVec(Float, self.w_c, self.b_c, cache.inp, cache.cand);
            mem.matVec(Float, self.w_g, self.b_g, cache.inp, cache.gate);
            for (0..self.d_z) |d| {
                const c = std.math.tanh(cache.cand[d]);
                const g = mem.sigmoid(Float, cache.gate[d]);
                const dz_d = g * (c - cache.z_in[d]);
                cache.cand[d] = c;
                cache.gate[d] = g;
                cache.dz[d] = dz_d;
                cache.z_next[d] = cache.z_in[d] + dz_d;
            }

            // 4. Equilibrium + confidence integrate-and-fire pop gate.
            cache.dz_norm = mem.vecNorm(Float, cache.dz);
            cache.z_norm = mem.vecNorm(Float, cache.z_in);
            cache.settle = cache.dz_norm / (cache.z_norm + self.settle_eps);

            const gamma = @exp(self.log_gamma[0]);
            const pop_logit = mem.dot(Float, self.w_pop, cache.z_next) - gamma * cache.settle + self.b_pop[0];
            cache.hazard = mem.sigmoid(Float, pop_logit);
        }

        /// Computes exact survival and pop probabilities across k = 0..K_max-1.
        pub fn computeSurvival(
            k_max: usize,
            caches: []const TickCache(Float),
            out_survival: []Float,
            out_p_pop: []Float,
        ) void {
            std.debug.assert(caches.len >= k_max);
            std.debug.assert(out_survival.len >= k_max and out_p_pop.len >= k_max);
            var s: Float = 1.0;
            for (0..k_max) |k| {
                out_survival[k] = s;
                if (k + 1 < k_max) {
                    const h_k = caches[k].hazard;
                    out_p_pop[k] = s * h_k;
                    s = s * (1.0 - h_k);
                } else {
                    out_p_pop[k] = s;
                }
            }
        }

        /// Exact analytical backward pass through one Quartz tick.
        /// Consumes d_z_next (total upstream gradient w.r.t. cache.z_next), d_hazard,
        /// and d_effort_loss; accumulates into loop/tape/ltm grads, d_tape_keys,
        /// d_tape_vals, and d_z_in (overwritten? No: caller clears or accumulates).
        pub fn stepBackward(
            self: *Self,
            cache: *const TickCache(Float),
            d_z_next_in: []const Float,
            d_hazard: Float,
            d_effort_loss: Float,
            tape: *mem.EpisodicTape(Float),
            ltm: *mem.LongTermMemory(Float),
            d_tape_keys: []Float,
            d_tape_vals: []Float,
            scratch: *LoopBackwardScratch(Float),
            d_z_in_out: []Float,
        ) void {
            std.debug.assert(d_z_next_in.len == self.d_z and d_z_in_out.len == self.d_z);
            @memcpy(scratch.d_z_next, d_z_next_in);

            // Pop gate backward.
            var d_settle: Float = 0;
            if (d_hazard != 0) {
                const h = cache.hazard;
                const d_pop_logit = d_hazard * h * (1.0 - h);
                const gamma = @exp(self.log_gamma[0]);
                for (0..self.d_z) |d| {
                    self.d_w_pop[d] += d_pop_logit * cache.z_next[d];
                    scratch.d_z_next[d] += d_pop_logit * self.w_pop[d];
                }
                self.d_log_gamma[0] += d_pop_logit * (-gamma * cache.settle);
                d_settle += d_pop_logit * (-gamma);
                self.d_b_pop[0] += d_pop_logit;
            }

            // z_next = z_in + dz
            for (0..self.d_z) |d| {
                d_z_in_out[d] += scratch.d_z_next[d];
                scratch.d_dz[d] = scratch.d_z_next[d];
            }

            // settle = ||dz||_2 / (||z_in||_2 + settle_eps)
            const denom = cache.z_norm + self.settle_eps;
            if (d_settle != 0) {
                if (cache.dz_norm > 0) {
                    const scale_dz = d_settle / (denom * cache.dz_norm);
                    for (0..self.d_z) |d| {
                        scratch.d_dz[d] += scale_dz * cache.dz[d];
                    }
                }
                if (cache.z_norm > 0) {
                    const scale_z = -d_settle * cache.settle / (denom * cache.z_norm);
                    for (0..self.d_z) |d| {
                        d_z_in_out[d] += scale_z * cache.z_in[d];
                    }
                }
            }

            // dz = gate * (cand - z_in)
            for (0..self.d_z) |d| {
                const c = cache.cand[d];
                const g = cache.gate[d];
                const d_dz_d = scratch.d_dz[d];
                const d_cand = d_dz_d * g;
                const d_gate = d_dz_d * (c - cache.z_in[d]);
                d_z_in_out[d] -= d_dz_d * g;
                scratch.d_cand_pre[d] = d_cand * (1.0 - c * c);
                scratch.d_gate_pre[d] = d_gate * g * (1.0 - g);
            }

            @memset(scratch.d_inp, 0);
            mem.matVecBwd(Float, self.w_c, cache.inp, scratch.d_cand_pre, self.d_w_c, self.d_b_c, scratch.d_inp);
            mem.matVecBwd(Float, self.w_g, cache.inp, scratch.d_gate_pre, self.d_w_g, self.d_b_g, scratch.d_inp);

            @memcpy(scratch.d_zhat, scratch.d_inp[0..self.d_z]);
            @memcpy(scratch.d_rep, scratch.d_inp[self.d_z .. self.d_z + self.d_v]);
            const d_rlt = scratch.d_inp[self.d_z + self.d_v .. self.d_z + 2 * self.d_v];

            // r_lt = effort * r_lt_raw
            var d_effort: Float = d_effort_loss;
            for (0..self.d_v) |d| {
                d_effort += d_rlt[d] * cache.r_lt_raw[d];
                scratch.d_rlt_raw[d] = cache.effort * d_rlt[d];
            }

            // Sparse LTM read backward.
            @memset(scratch.d_qlt, 0);
            ltm.readSparseBwd(cache.q_lt, self.top_m, scratch.d_rlt_raw, &cache.sparse, scratch.d_qlt);
            mem.matVecBwd(Float, self.w_qlt, cache.z_hat, scratch.d_qlt, self.d_w_qlt, null, scratch.d_zhat);

            // Effort gate backward.
            const eff = cache.effort;
            const d_eff_logit = d_effort * eff * (1.0 - eff);
            self.d_b_e[0] += d_eff_logit;
            for (0..self.d_eff_in) |d| {
                self.d_w_e[d] += d_eff_logit * cache.eff_in[d];
                scratch.d_eff_in[d] = d_eff_logit * self.w_e[d];
            }
            for (0..self.d_z) |d| scratch.d_zhat[d] += scratch.d_eff_in[d];
            for (0..self.d_v) |d| scratch.d_rep[d] += scratch.d_eff_in[self.d_z + d];

            // Episodic working tape read backward.
            @memset(scratch.d_qep, 0);
            tape.readCausalBwd(cache.q_ep, cache.t, cache.ep_weights, scratch.d_rep, scratch.d_qep, d_tape_keys, d_tape_vals);
            mem.matVecBwd(Float, self.w_qep, cache.z_hat, scratch.d_qep, self.d_w_qep, null, scratch.d_zhat);

            // RMSNorm backward into z_in.
            mem.rmsNormBwd(Float, cache.z_in, cache.inv_rms_z, scratch.d_zhat, d_z_in_out);
        }
    };
}

/// Exact analytical backward through P_pop[k] = S_k * h_k (with tail mass on K_max-1).
pub fn survivalBackward(
    comptime Float: type,
    k_max: usize,
    survival: []const Float,
    caches: []const TickCache(Float),
    d_p_pop: []const Float,
    d_s_loss: []const Float,
    out_d_h: []Float,
) void {
    assertFloat(Float);
    std.debug.assert(k_max > 0);
    var d_s_carry = d_p_pop[k_max - 1] + d_s_loss[k_max - 1];
    out_d_h[k_max - 1] = 0;
    var k = k_max - 1;
    while (k > 0) {
        k -= 1;
        const s_k = survival[k];
        const h_k = caches[k].hazard;
        out_d_h[k] = (d_p_pop[k] - d_s_carry) * s_k;
        d_s_carry = d_s_loss[k] + d_p_pop[k] * h_k + d_s_carry * (1.0 - h_k);
    }
}
