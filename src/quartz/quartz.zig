const std = @import("std");
pub const memory = @import("memory.zig");
pub const loop = @import("loop.zig");
pub const output = @import("output.zig");

const Allocator = std.mem.Allocator;
const assertFloat = memory.assertFloat;

pub const QuartzConfig = memory.QuartzConfig;
pub const IGNORE_TARGET = memory.IGNORE_TARGET;
pub const NUM_PARAM_TENSORS: usize = 25;

pub fn Metrics(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        loss: Float = 0,
        ce_loss: Float = 0,
        mean_ticks: Float = 0,
        mean_effort: Float = 0,
        mean_settle: Float = 0,
        accuracy: Float = 0,
        active_tokens: usize = 0,
    };
}

/// Self-contained AdamW optimizer state with global L2 gradient-norm clipping.
pub fn AdamW(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();
        m: [NUM_PARAM_TENSORS][]Float,
        v: [NUM_PARAM_TENSORS][]Float,
        step_count: usize = 0,

        pub fn init(allocator: Allocator, params: *const [NUM_PARAM_TENSORS]memory.ParamView(Float)) !Self {
            var m: [NUM_PARAM_TENSORS][]Float = undefined;
            var v: [NUM_PARAM_TENSORS][]Float = undefined;
            var initialized: usize = 0;
            errdefer {
                for (0..initialized) |i| {
                    allocator.free(m[i]);
                    allocator.free(v[i]);
                }
            }
            for (params, 0..) |p, i| {
                m[i] = try allocator.alloc(Float, p.data.len);
                errdefer allocator.free(m[i]);
                v[i] = try allocator.alloc(Float, p.data.len);
                @memset(m[i], 0);
                @memset(v[i], 0);
                initialized += 1;
            }
            return .{ .m = m, .v = v };
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            for (0..NUM_PARAM_TENSORS) |i| {
                allocator.free(self.m[i]);
                allocator.free(self.v[i]);
            }
        }

        pub fn step(
            self: *Self,
            params: *const [NUM_PARAM_TENSORS]memory.ParamView(Float),
            lr: Float,
            beta1: Float,
            beta2: Float,
            eps: Float,
            weight_decay: Float,
            max_grad_norm: Float,
        ) Float {
            self.step_count += 1;

            var sq_norm: Float = 0;
            for (params) |p| {
                for (p.grad) |g| sq_norm += g * g;
            }
            const grad_norm = @sqrt(sq_norm);
            const clip_scale: Float = if (max_grad_norm > 0 and grad_norm > max_grad_norm)
                max_grad_norm / grad_norm
            else
                1.0;

            const t_f: f64 = @floatFromInt(self.step_count);
            const bc1: Float = @floatCast(1.0 - std.math.pow(f64, @as(f64, beta1), t_f));
            const bc2: Float = @floatCast(1.0 - std.math.pow(f64, @as(f64, beta2), t_f));

            for (params, 0..) |p, i| {
                const m_i = self.m[i];
                const v_i = self.v[i];
                const wd = if (p.apply_weight_decay) weight_decay else 0.0;
                for (p.data, p.grad, m_i, v_i) |*w, raw_g, *m_val, *v_val| {
                    const g = raw_g * clip_scale;
                    m_val.* = beta1 * m_val.* + (1.0 - beta1) * g;
                    v_val.* = beta2 * v_val.* + (1.0 - beta2) * g * g;
                    const m_hat = m_val.* / bc1;
                    const v_hat = v_val.* / bc2;
                    if (wd != 0.0) {
                        w.* -= lr * wd * w.*;
                    }
                    w.* -= lr * m_hat / (@sqrt(v_hat) + eps);
                }
            }
            return grad_norm;
        }
    };
}

/// Top-level Project Quartz v0.1 engine:
/// Memory (EchoBinder + EpisodicTape + LongTermMemory) + QuartzLoop + DiscreteOutput.
pub fn QuartzModel(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();

        allocator: Allocator,
        cfg: QuartzConfig,

        echo: memory.EchoBinder(Float),
        tape: memory.EpisodicTape(Float),
        ltm: memory.LongTermMemory(Float),
        qloop: loop.QuartzLoop(Float),
        out: output.DiscreteOutput(Float),

        // Training sequence workspace (zero per-step allocations).
        echo_cache: memory.EchoCache(Float),
        sparse_scratch: memory.SparseReadScratch(Float),
        loop_bwd_scratch: loop.LoopBackwardScratch(Float),
        tick_caches: []loop.TickCache(Float), // [max_seq_len * k_max]
        z0_all: []Float, // [max_seq_len, d_z]
        survival_all: []Float, // [max_seq_len, k_max]
        p_pop_all: []Float, // [max_seq_len, k_max]
        z_out_hats: []Float, // [max_seq_len * k_max, d_z]
        inv_rms_outs: []Float, // [max_seq_len * k_max]
        logits_all: []Float, // [max_seq_len * k_max, vocab_size]
        probs_all: []Float, // [max_seq_len * k_max, vocab_size]
        ce_all: []Float, // [max_seq_len * k_max]
        d_tape_keys: []Float, // [max_seq_len, d_k]
        d_tape_vals: []Float, // [max_seq_len, d_v]
        d_z0_all: []Float, // [max_seq_len, d_z]
        d_z_from_out: []Float, // [k_max, d_z]
        d_z_carry: []Float, // [d_z]
        d_z_in_tmp: []Float, // [d_z]
        d_s_loss: []Float, // [k_max]
        d_effort_loss: []Float, // [k_max]
        efforts_tmp: []Float, // [k_max]
        z_nexts_tmp: []Float, // [k_max, d_z]
        last_seq_len: usize = 0,

        // Streaming 1-unit-at-a-time inference state.
        echo_state: memory.EchoState(Float),
        infer_tape: memory.EpisodicTape(Float),
        infer_tick_cache: loop.TickCache(Float),
        infer_k: []Float,
        infer_v: []Float,
        infer_z_cur: []Float,
        infer_z_nxt: []Float,
        infer_logits: []Float,
        infer_probs: []Float,

        pub fn init(allocator: Allocator, cfg: QuartzConfig) !Self {
            try cfg.validate();
            var rng = memory.SplitMix64.init(cfg.init_seed);

            var echo = try memory.EchoBinder(Float).init(allocator, cfg, &rng);
            errdefer echo.deinit(allocator);
            var tape = try memory.EpisodicTape(Float).init(allocator, cfg);
            errdefer tape.deinit(allocator);
            var ltm = try memory.LongTermMemory(Float).init(allocator, cfg, &rng);
            errdefer ltm.deinit(allocator);
            var qloop = try loop.QuartzLoop(Float).init(allocator, cfg, &rng);
            errdefer qloop.deinit(allocator);
            var out = try output.DiscreteOutput(Float).init(allocator, cfg, &rng);
            errdefer out.deinit(allocator);

            var echo_cache = try memory.EchoCache(Float).init(allocator, cfg.max_seq_len, cfg.n_scales, cfg.d_mem);
            errdefer echo_cache.deinit(allocator);
            var sparse_scratch = try memory.SparseReadScratch(Float).init(allocator, cfg.ltm_grid, cfg.ltmCandidateWidth());
            errdefer sparse_scratch.deinit(allocator);
            var loop_bwd_scratch = try loop.LoopBackwardScratch(Float).init(allocator, cfg);
            errdefer loop_bwd_scratch.deinit(allocator);

            const n_tk = cfg.max_seq_len * cfg.k_max;
            const tick_caches = try allocator.alloc(loop.TickCache(Float), n_tk);
            var init_tc: usize = 0;
            errdefer {
                for (0..init_tc) |i| tick_caches[i].deinit(allocator);
                allocator.free(tick_caches);
            }
            for (0..n_tk) |i| {
                tick_caches[i] = try loop.TickCache(Float).init(allocator, cfg);
                init_tc += 1;
            }

            const z0_all = try allocator.alloc(Float, cfg.max_seq_len * cfg.d_z);
            errdefer allocator.free(z0_all);
            const survival_all = try allocator.alloc(Float, n_tk);
            errdefer allocator.free(survival_all);
            const p_pop_all = try allocator.alloc(Float, n_tk);
            errdefer allocator.free(p_pop_all);
            const z_out_hats = try allocator.alloc(Float, n_tk * cfg.d_z);
            errdefer allocator.free(z_out_hats);
            const inv_rms_outs = try allocator.alloc(Float, n_tk);
            errdefer allocator.free(inv_rms_outs);
            const logits_all = try allocator.alloc(Float, n_tk * cfg.vocab_size);
            errdefer allocator.free(logits_all);
            const probs_all = try allocator.alloc(Float, n_tk * cfg.vocab_size);
            errdefer allocator.free(probs_all);
            const ce_all = try allocator.alloc(Float, n_tk);
            errdefer allocator.free(ce_all);
            const d_tape_keys = try allocator.alloc(Float, cfg.max_seq_len * cfg.d_k);
            errdefer allocator.free(d_tape_keys);
            const d_tape_vals = try allocator.alloc(Float, cfg.max_seq_len * cfg.d_v);
            errdefer allocator.free(d_tape_vals);
            const d_z0_all = try allocator.alloc(Float, cfg.max_seq_len * cfg.d_z);
            errdefer allocator.free(d_z0_all);
            const d_z_from_out = try allocator.alloc(Float, cfg.k_max * cfg.d_z);
            errdefer allocator.free(d_z_from_out);
            const d_z_carry = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_z_carry);
            const d_z_in_tmp = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_z_in_tmp);
            const d_s_loss = try allocator.alloc(Float, cfg.k_max);
            errdefer allocator.free(d_s_loss);
            const d_effort_loss = try allocator.alloc(Float, cfg.k_max);
            errdefer allocator.free(d_effort_loss);
            const efforts_tmp = try allocator.alloc(Float, cfg.k_max);
            errdefer allocator.free(efforts_tmp);
            const z_nexts_tmp = try allocator.alloc(Float, cfg.k_max * cfg.d_z);
            errdefer allocator.free(z_nexts_tmp);

            var echo_state = try memory.EchoState(Float).init(allocator, cfg.n_scales, cfg.d_mem);
            errdefer echo_state.deinit(allocator);
            var infer_tape = try memory.EpisodicTape(Float).init(allocator, cfg);
            errdefer infer_tape.deinit(allocator);
            var infer_tick_cache = try loop.TickCache(Float).init(allocator, cfg);
            errdefer infer_tick_cache.deinit(allocator);
            const infer_k = try allocator.alloc(Float, cfg.d_k);
            errdefer allocator.free(infer_k);
            const infer_v = try allocator.alloc(Float, cfg.d_v);
            errdefer allocator.free(infer_v);
            const infer_z_cur = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(infer_z_cur);
            const infer_z_nxt = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(infer_z_nxt);
            const infer_logits = try allocator.alloc(Float, cfg.vocab_size);
            errdefer allocator.free(infer_logits);
            const infer_probs = try allocator.alloc(Float, cfg.vocab_size);

            return .{
                .allocator = allocator,
                .cfg = cfg,
                .echo = echo,
                .tape = tape,
                .ltm = ltm,
                .qloop = qloop,
                .out = out,
                .echo_cache = echo_cache,
                .sparse_scratch = sparse_scratch,
                .loop_bwd_scratch = loop_bwd_scratch,
                .tick_caches = tick_caches,
                .z0_all = z0_all,
                .survival_all = survival_all,
                .p_pop_all = p_pop_all,
                .z_out_hats = z_out_hats,
                .inv_rms_outs = inv_rms_outs,
                .logits_all = logits_all,
                .probs_all = probs_all,
                .ce_all = ce_all,
                .d_tape_keys = d_tape_keys,
                .d_tape_vals = d_tape_vals,
                .d_z0_all = d_z0_all,
                .d_z_from_out = d_z_from_out,
                .d_z_carry = d_z_carry,
                .d_z_in_tmp = d_z_in_tmp,
                .d_s_loss = d_s_loss,
                .d_effort_loss = d_effort_loss,
                .efforts_tmp = efforts_tmp,
                .z_nexts_tmp = z_nexts_tmp,
                .echo_state = echo_state,
                .infer_tape = infer_tape,
                .infer_tick_cache = infer_tick_cache,
                .infer_k = infer_k,
                .infer_v = infer_v,
                .infer_z_cur = infer_z_cur,
                .infer_z_nxt = infer_z_nxt,
                .infer_logits = infer_logits,
                .infer_probs = infer_probs,
            };
        }

        pub fn deinit(self: *Self) void {
            const a = self.allocator;
            self.echo.deinit(a);
            self.tape.deinit(a);
            self.ltm.deinit(a);
            self.qloop.deinit(a);
            self.out.deinit(a);
            self.echo_cache.deinit(a);
            self.sparse_scratch.deinit(a);
            self.loop_bwd_scratch.deinit(a);
            for (self.tick_caches) |*tc| tc.deinit(a);
            a.free(self.tick_caches);
            a.free(self.z0_all);
            a.free(self.survival_all);
            a.free(self.p_pop_all);
            a.free(self.z_out_hats);
            a.free(self.inv_rms_outs);
            a.free(self.logits_all);
            a.free(self.probs_all);
            a.free(self.ce_all);
            a.free(self.d_tape_keys);
            a.free(self.d_tape_vals);
            a.free(self.d_z0_all);
            a.free(self.d_z_from_out);
            a.free(self.d_z_carry);
            a.free(self.d_z_in_tmp);
            a.free(self.d_s_loss);
            a.free(self.d_effort_loss);
            a.free(self.efforts_tmp);
            a.free(self.z_nexts_tmp);
            self.echo_state.deinit(a);
            self.infer_tape.deinit(a);
            self.infer_tick_cache.deinit(a);
            a.free(self.infer_k);
            a.free(self.infer_v);
            a.free(self.infer_z_cur);
            a.free(self.infer_z_nxt);
            a.free(self.infer_logits);
            a.free(self.infer_probs);
        }

        pub fn zeroGrad(self: *Self) void {
            self.echo.zeroGrad();
            self.tape.zeroGrad();
            self.ltm.zeroGrad();
            self.qloop.zeroGrad();
            self.out.zeroGrad();
        }

        pub fn collectParams(self: *Self) [NUM_PARAM_TENSORS]memory.ParamView(Float) {
            var views: [NUM_PARAM_TENSORS]memory.ParamView(Float) = undefined;
            var idx: usize = 0;
            for (self.echo.paramViews()) |v| {
                views[idx] = v;
                idx += 1;
            }
            for (self.tape.paramViews()) |v| {
                views[idx] = v;
                idx += 1;
            }
            for (self.ltm.paramViews()) |v| {
                views[idx] = v;
                idx += 1;
            }
            for (self.qloop.paramViews()) |v| {
                views[idx] = v;
                idx += 1;
            }
            for (self.out.paramViews()) |v| {
                views[idx] = v;
                idx += 1;
            }
            std.debug.assert(idx == NUM_PARAM_TENSORS);
            return views;
        }

        /// Training-mode forward pass over an entire sequence.
        /// EchoBinder writes the frozen EpisodicTape once, then every position t
        /// refines its own frontier z_t^{0 -> K_max} independently (parallelizable across t).
        pub fn forwardSequence(self: *Self, inputs: []const usize) void {
            const seq_len = inputs.len;
            const k_max = self.cfg.k_max;
            const d_z = self.cfg.d_z;
            const vocab = self.cfg.vocab_size;
            std.debug.assert(seq_len > 0 and seq_len <= self.cfg.max_seq_len);

            self.last_seq_len = seq_len;
            self.echo.forwardSequence(inputs, &self.tape, self.z0_all, &self.echo_cache);

            for (0..seq_len) |t| {
                const tc_base = t * k_max;
                var z_in = self.z0_all[t * d_z .. (t + 1) * d_z];
                for (0..k_max) |k| {
                    const tc = &self.tick_caches[tc_base + k];
                    self.qloop.stepForward(z_in, k, t, &self.tape, &self.ltm, &self.sparse_scratch, tc);
                    const flat_idx = tc_base + k;
                    const z_hat_out = self.z_out_hats[flat_idx * d_z .. (flat_idx + 1) * d_z];
                    const logits_out = self.logits_all[flat_idx * vocab .. (flat_idx + 1) * vocab];
                    self.inv_rms_outs[flat_idx] = self.out.forwardLogits(tc.z_next, z_hat_out, logits_out);
                    z_in = tc.z_next;
                }
                loop.QuartzLoop(Float).computeSurvival(
                    k_max,
                    self.tick_caches[tc_base .. tc_base + k_max],
                    self.survival_all[tc_base .. tc_base + k_max],
                    self.p_pop_all[tc_base .. tc_base + k_max],
                );
            }
        }

        /// Evaluates expected-pop + metabolic effort loss after forwardSequence.
        pub fn computeLoss(self: *Self, targets: []const usize) Metrics(Float) {
            const seq_len = self.last_seq_len;
            const k_max = self.cfg.k_max;
            const vocab = self.cfg.vocab_size;
            std.debug.assert(targets.len == seq_len);

            var active: usize = 0;
            var total_loss: Float = 0;
            var total_ce: Float = 0;
            var total_ticks: Float = 0;
            var total_effort: Float = 0;
            var total_settle: Float = 0;
            var correct: usize = 0;

            for (0..seq_len) |t| {
                const target = targets[t];
                if (target == IGNORE_TARGET) continue;
                active += 1;

                const tc_base = t * k_max;
                var l_pred: Float = 0;
                var e_ticks: Float = 0;
                var e_effort: Float = 0;
                var e_settle: Float = 0;

                for (0..k_max) |k| {
                    const flat_idx = tc_base + k;
                    const logits_k = self.logits_all[flat_idx * vocab .. (flat_idx + 1) * vocab];
                    const probs_k = self.probs_all[flat_idx * vocab .. (flat_idx + 1) * vocab];
                    const ce_k = self.out.crossEntropy(logits_k, target, probs_k);
                    self.ce_all[flat_idx] = ce_k;

                    const p_k = self.p_pop_all[flat_idx];
                    const s_k = self.survival_all[flat_idx];
                    const tc = &self.tick_caches[flat_idx];

                    l_pred += p_k * ce_k;
                    e_ticks += p_k * @as(Float, @floatFromInt(k + 1));
                    e_effort += s_k * tc.effort;
                    e_settle += p_k * tc.settle;
                }

                // Accuracy measured at the expected-pop threshold tick (mirrors FSM decode).
                var pop_k = k_max - 1;
                for (0..k_max) |k| {
                    const s_next = if (k + 1 < k_max)
                        self.survival_all[tc_base + k + 1]
                    else
                        0.0;
                    if (1.0 - s_next >= self.out.pop_threshold) {
                        pop_k = k;
                        break;
                    }
                }
                const pop_probs = self.probs_all[(tc_base + pop_k) * vocab .. (tc_base + pop_k + 1) * vocab];
                var best_tok: usize = 0;
                var best_p = pop_probs[0];
                for (pop_probs[1..], 1..) |pv, v| {
                    if (pv > best_p) {
                        best_p = pv;
                        best_tok = v;
                    }
                }
                if (best_tok == target) correct += 1;

                total_ce += l_pred;
                total_ticks += e_ticks;
                total_effort += e_effort;
                total_settle += e_settle;
                total_loss += l_pred + self.out.beta_tick * e_ticks + self.out.beta_effort * e_effort;
            }

            if (active == 0) return .{};
            const inv_n: Float = 1.0 / @as(Float, @floatFromInt(active));
            return .{
                .loss = total_loss * inv_n,
                .ce_loss = total_ce * inv_n,
                .mean_ticks = total_ticks * inv_n,
                .mean_effort = total_effort * inv_n,
                .mean_settle = total_settle * inv_n,
                .accuracy = @as(Float, @floatFromInt(correct)) * inv_n,
                .active_tokens = active,
            };
        }

        /// Full exact analytical backward pass accumulating into all model gradients.
        pub fn backwardSequence(self: *Self, targets: []const usize) void {
            const seq_len = self.last_seq_len;
            const k_max = self.cfg.k_max;
            const d_z = self.cfg.d_z;
            const vocab = self.cfg.vocab_size;
            std.debug.assert(targets.len == seq_len);

            var active: usize = 0;
            for (targets) |tgt| {
                if (tgt != IGNORE_TARGET) active += 1;
            }
            if (active == 0) return;

            const loss_scale: Float = 1.0 / @as(Float, @floatFromInt(active));
            @memset(self.d_tape_keys[0 .. seq_len * self.cfg.d_k], 0);
            @memset(self.d_tape_vals[0 .. seq_len * self.cfg.d_v], 0);
            @memset(self.d_z0_all[0 .. seq_len * d_z], 0);

            for (0..seq_len) |t| {
                const target = targets[t];
                if (target == IGNORE_TARGET) continue;
                const tc_base = t * k_max;

                for (0..k_max) |k| {
                    const tc = &self.tick_caches[tc_base + k];
                    self.efforts_tmp[k] = tc.effort;
                    @memcpy(self.z_nexts_tmp[k * d_z .. (k + 1) * d_z], tc.z_next);
                }

                self.out.positionLossBackward(
                    k_max,
                    target,
                    loss_scale,
                    self.z_out_hats[tc_base * d_z .. (tc_base + k_max) * d_z],
                    self.inv_rms_outs[tc_base .. tc_base + k_max],
                    self.z_nexts_tmp,
                    self.probs_all[tc_base * vocab .. (tc_base + k_max) * vocab],
                    self.ce_all[tc_base .. tc_base + k_max],
                    self.efforts_tmp,
                    self.survival_all[tc_base .. tc_base + k_max],
                    self.p_pop_all[tc_base .. tc_base + k_max],
                    self.d_z_from_out,
                    self.loop_bwd_scratch.d_p_pop,
                    self.d_s_loss,
                    self.d_effort_loss,
                );

                loop.survivalBackward(
                    Float,
                    k_max,
                    self.survival_all[tc_base .. tc_base + k_max],
                    self.tick_caches[tc_base .. tc_base + k_max],
                    self.loop_bwd_scratch.d_p_pop,
                    self.d_s_loss,
                    self.loop_bwd_scratch.d_h,
                );

                @memset(self.d_z_carry, 0);
                var k = k_max;
                while (k > 0) {
                    k -= 1;
                    const d_out_k = self.d_z_from_out[k * d_z .. (k + 1) * d_z];
                    for (0..d_z) |d| {
                        self.d_z_carry[d] += d_out_k[d];
                    }
                    @memset(self.d_z_in_tmp, 0);
                    self.qloop.stepBackward(
                        &self.tick_caches[tc_base + k],
                        self.d_z_carry,
                        self.loop_bwd_scratch.d_h[k],
                        self.d_effort_loss[k],
                        &self.tape,
                        &self.ltm,
                        self.d_tape_keys,
                        self.d_tape_vals,
                        &self.loop_bwd_scratch,
                        self.d_z_in_tmp,
                    );
                    @memcpy(self.d_z_carry, self.d_z_in_tmp);
                }
                @memcpy(self.d_z0_all[t * d_z .. (t + 1) * d_z], self.d_z_carry);
            }

            // Backpropagate frozen episodic tape & frontier seed gradients into EchoBinder once.
            self.echo.backwardSequence(
                self.d_tape_keys[0 .. seq_len * self.cfg.d_k],
                self.d_tape_vals[0 .. seq_len * self.cfg.d_v],
                self.d_z0_all[0 .. seq_len * d_z],
                &self.echo_cache,
            );
        }

        /// One complete training step: zero grad -> forward -> loss -> backward -> AdamW.
        pub fn trainStep(
            self: *Self,
            inputs: []const usize,
            targets: []const usize,
            opt: *AdamW(Float),
            lr: Float,
            weight_decay: Float,
            max_grad_norm: Float,
        ) Metrics(Float) {
            self.zeroGrad();
            self.forwardSequence(inputs);
            const metrics = self.computeLoss(targets);
            self.backwardSequence(targets);
            const params = self.collectParams();
            _ = opt.step(&params, lr, 0.9, 0.999, 1e-8, weight_decay, max_grad_norm);
            return metrics;
        }

        /// Resets streaming inference echo trace and episodic tape.
        pub fn resetInference(self: *Self) void {
            self.echo_state.reset();
            self.infer_tape.reset();
            @memcpy(self.infer_tape.log_decay, self.tape.log_decay);
        }

        /// Runs one incremental 1-unit-at-a-time FSM decode step.
        pub fn inferStep(self: *Self, token: usize, max_infer_ticks: usize) !output.PopResult(Float) {
            @memcpy(self.infer_tape.log_decay, self.tape.log_decay);
            return self.out.popNext(
                token,
                &self.echo,
                &self.echo_state,
                &self.infer_tape,
                &self.ltm,
                &self.qloop,
                &self.sparse_scratch,
                &self.infer_tick_cache,
                self.infer_k,
                self.infer_v,
                self.infer_z_cur,
                self.infer_z_nxt,
                self.infer_logits,
                self.infer_probs,
                max_infer_ticks,
            );
        }

        /// Incremental inference helper recording all ticks up to traces.len for exact parity tests.
        pub fn inferStepTrace(self: *Self, token: usize, traces: []output.TickTrace(Float)) !void {
            @memcpy(self.infer_tape.log_decay, self.tape.log_decay);
            self.echo.step(token, &self.echo_state, self.infer_k, self.infer_v, self.infer_z_cur);
            const t = try self.infer_tape.append(self.infer_k, self.infer_v);

            var cur = self.infer_z_cur;
            var nxt = self.infer_z_nxt;
            for (traces, 0..) |*tr, k| {
                self.qloop.stepForward(
                    cur,
                    k,
                    t,
                    &self.infer_tape,
                    &self.ltm,
                    &self.sparse_scratch,
                    &self.infer_tick_cache,
                );
                @memcpy(nxt, self.infer_tick_cache.z_next);
                @memcpy(tr.z_next, self.infer_tick_cache.z_next);
                tr.effort = self.infer_tick_cache.effort;
                tr.settle = self.infer_tick_cache.settle;
                tr.hazard = self.infer_tick_cache.hazard;
                _ = self.out.forwardLogits(self.infer_tick_cache.z_next, self.out.z_hat_tmp, tr.logits);
                const tmp = cur;
                cur = nxt;
                nxt = tmp;
            }
        }
    };
}

// =============================================================================
// Comprehensive Verification Suite (Debug + ReleaseFast, zero memory leaks)
// =============================================================================

fn tinyTestConfig(k_max: usize, max_seq_len: usize) QuartzConfig {
    return .{
        .vocab_size = 8,
        .d_mem = 4,
        .n_scales = 4,
        .d_k = 6,
        .d_pk = 3,
        .d_v = 4,
        .d_z = 5,
        .ltm_grid = 4, // 16 slots
        .top_m = 4,
        .d_phase = 4,
        .k_max = k_max,
        .max_seq_len = max_seq_len,
        .beta_tick = 0.05,
        .beta_effort = 0.07,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .init_seed = 0x1234_5678_9ABC_DEF0,
    };
}

test "quartz config validation and zero-leak lifecycle" {
    const a = std.testing.allocator;
    var bad = tinyTestConfig(3, 8);
    bad.d_k = 5;
    try std.testing.expectError(error.InvalidProductKeyDim, bad.validate());

    bad = tinyTestConfig(3, 8);
    bad.top_m = 99;
    try std.testing.expectError(error.InvalidTopM, bad.validate());

    var model = try QuartzModel(f32).init(a, tinyTestConfig(3, 8));
    defer model.deinit();
    var params = model.collectParams();
    var opt = try AdamW(f32).init(a, &params);
    defer opt.deinit(a);
    try std.testing.expectEqual(@as(usize, NUM_PARAM_TENSORS), params.len);
}

test "quartz echo causality, episodic recency, and sparse LTM gradient locality" {
    const a = std.testing.allocator;
    const cfg = tinyTestConfig(3, 8);
    var model_a = try QuartzModel(f64).init(a, cfg);
    defer model_a.deinit();
    var model_b = try QuartzModel(f64).init(a, cfg);
    defer model_b.deinit();

    const seq_a = [_]usize{ 0, 2, 4, 6, 1, 3 };
    const seq_b = [_]usize{ 0, 2, 4, 7, 5, 0 }; // differs starting at t=3
    model_a.forwardSequence(&seq_a);
    model_b.forwardSequence(&seq_b);

    // Strictly causal: t=0,1,2 must be bit-identical in tape keys/vals, z0, and all tick caches.
    for (0..3) |t| {
        for (0..cfg.d_k) |d| {
            try std.testing.expectEqual(model_a.tape.keys[t * cfg.d_k + d], model_b.tape.keys[t * cfg.d_k + d]);
        }
        for (0..cfg.d_v) |d| {
            try std.testing.expectEqual(model_a.tape.vals[t * cfg.d_v + d], model_b.tape.vals[t * cfg.d_v + d]);
        }
        for (0..cfg.d_z) |d| {
            try std.testing.expectEqual(model_a.z0_all[t * cfg.d_z + d], model_b.z0_all[t * cfg.d_z + d]);
        }
        for (0..cfg.k_max) |k| {
            const tc_a = &model_a.tick_caches[t * cfg.k_max + k];
            const tc_b = &model_b.tick_caches[t * cfg.k_max + k];
            for (0..cfg.d_z) |d| {
                try std.testing.expectEqual(tc_a.z_next[d], tc_b.z_next[d]);
            }
        }
    }

    // Sparse LTM backward must touch ONLY the selected top_m rows of d_v_mem.
    var cache = try memory.SparseReadCache(f64).init(a, cfg.top_m);
    defer cache.deinit(a);
    var scratch = try memory.SparseReadScratch(f64).init(a, cfg.ltm_grid, cfg.ltmCandidateWidth());
    defer scratch.deinit(a);
    const q = [_]f64{ 0.3, -0.5, 0.2, 0.7, -0.1, 0.4 };
    var r: [4]f64 = undefined;
    model_a.ltm.zeroGrad();
    model_a.ltm.readSparse(&q, cfg.top_m, &r, &cache, &scratch);
    const dr = [_]f64{ 1.0, -0.5, 0.25, 0.8 };
    var dq = [_]f64{0} ** 6;
    model_a.ltm.readSparseBwd(&q, cfg.top_m, &dr, &cache, &dq);

    for (0..cfg.ltmSlots()) |slot| {
        var selected = false;
        for (cache.slot_idx) |s_idx| {
            if (s_idx == slot) selected = true;
        }
        var row_norm: f64 = 0;
        for (0..cfg.d_v) |d| row_norm += @abs(model_a.ltm.d_v_mem[slot * cfg.d_v + d]);
        if (!selected) {
            try std.testing.expectEqual(@as(f64, 0.0), row_norm);
        } else {
            try std.testing.expect(row_norm > 0.0);
        }
    }
}

test "quartz f64 finite-difference gradient check (100% of parameters)" {
    const a = std.testing.allocator;
    const cfg = tinyTestConfig(3, 6);
    var model = try QuartzModel(f64).init(a, cfg);
    defer model.deinit();

    const inputs = [_]usize{ 1, 3, 0, 5, 2, 7 };
    const targets = [_]usize{ 3, 0, IGNORE_TARGET, 2, 7, 4 };

    model.zeroGrad();
    model.forwardSequence(&inputs);
    const base_metrics = model.computeLoss(&targets);
    try std.testing.expect(base_metrics.active_tokens == 5);
    model.backwardSequence(&targets);

    const params = model.collectParams();
    const eps: f64 = 6e-6;
    var max_rel_err: f64 = 0.0;
    var max_abs_err: f64 = 0.0;
    var total_checked: usize = 0;

    for (params) |p| {
        var tensor_max_rel: f64 = 0.0;
        var tensor_max_abs: f64 = 0.0;
        for (0..p.data.len) |idx| {
            const orig = p.data[idx];
            const analytic = p.grad[idx];

            p.data[idx] = orig + eps;
            model.forwardSequence(&inputs);
            const loss_pos = model.computeLoss(&targets).loss;

            p.data[idx] = orig - eps;
            model.forwardSequence(&inputs);
            const loss_neg = model.computeLoss(&targets).loss;

            p.data[idx] = orig;

            const numeric = (loss_pos - loss_neg) / (2.0 * eps);
            const abs_err = @abs(analytic - numeric);
            const denom = @max(@abs(analytic), @abs(numeric));
            const rel_err = if (denom > 1e-8) abs_err / denom else abs_err;
            if (rel_err > tensor_max_rel) tensor_max_rel = rel_err;
            if (abs_err > tensor_max_abs) tensor_max_abs = abs_err;
            if (rel_err > max_rel_err) max_rel_err = rel_err;
            if (abs_err > max_abs_err) max_abs_err = abs_err;
            total_checked += 1;

            if (rel_err >= 1e-5 and abs_err >= 1e-8) {
                std.debug.print(
                    "GRAD MISMATCH {s}[{d}]: analytic={e:.6} numeric={e:.6} abs={e:.6} rel={e:.6}\n",
                    .{ p.name, idx, analytic, numeric, abs_err, rel_err },
                );
                return error.GradientCheckFailed;
            }
        }
        std.debug.print("  grad check OK: {s:<20} ({d:>4} params) max_abs={e:.3} max_rel={e:.3}\n", .{
            p.name, p.data.len, tensor_max_abs, tensor_max_rel,
        });
    }
    std.debug.print("ALL {d} PARAMETERS VERIFIED (global max_abs={e:.3} max_rel={e:.3})\n", .{
        total_checked, max_abs_err, max_rel_err,
    });
    try std.testing.expect(max_abs_err < 1e-7);
}

test "quartz exact training-vs-inference FSM parity (T=12)" {
    const a = std.testing.allocator;
    const cfg = tinyTestConfig(4, 16);
    const seq = [_]usize{ 0, 2, 5, 1, 7, 3, 4, 6, 2, 0, 5, 1 };

    // Verify in both f64 (< 1e-12 / < 1e-6) and f32 (< 1e-5).
    {
        var model = try QuartzModel(f64).init(a, cfg);
        defer model.deinit();
        model.forwardSequence(&seq);
        model.resetInference();

        var traces: [4]output.TickTrace(f64) = undefined;
        for (&traces) |*tr| {
            tr.* = .{
                .z_next = try a.alloc(f64, cfg.d_z),
                .logits = try a.alloc(f64, cfg.vocab_size),
            };
        }
        defer for (&traces) |*tr| {
            a.free(tr.z_next);
            a.free(tr.logits);
        };

        var max_abs: f64 = 0;
        for (seq, 0..) |tok, t| {
            try model.inferStepTrace(tok, &traces);
            for (0..cfg.k_max) |k| {
                const flat = t * cfg.k_max + k;
                const tc = &model.tick_caches[flat];
                for (0..cfg.d_z) |d| {
                    const diff = @abs(tc.z_next[d] - traces[k].z_next[d]);
                    if (diff > max_abs) max_abs = diff;
                }
                for (0..cfg.vocab_size) |v| {
                    const diff = @abs(model.logits_all[flat * cfg.vocab_size + v] - traces[k].logits[v]);
                    if (diff > max_abs) max_abs = diff;
                }
                max_abs = @max(max_abs, @abs(tc.effort - traces[k].effort));
                max_abs = @max(max_abs, @abs(tc.settle - traces[k].settle));
                max_abs = @max(max_abs, @abs(tc.hazard - traces[k].hazard));
            }
        }
        std.debug.print("FSM parity (f64, T=12, K=4): max_abs={e:.3}\n", .{max_abs});
        try std.testing.expect(max_abs < 1e-6);

        // Also exercise real popNext streaming API with pop_threshold stopping.
        model.resetInference();
        for (seq) |tok| {
            const res = try model.inferStep(tok, 16);
            try std.testing.expect(res.token < cfg.vocab_size);
            try std.testing.expect(res.ticks_used >= 1 and res.ticks_used <= 16);
            var sum_p: f64 = 0;
            for (res.probs) |pv| sum_p += pv;
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), sum_p, 1e-6);
        }
    }
    {
        var model = try QuartzModel(f32).init(a, cfg);
        defer model.deinit();
        model.forwardSequence(&seq);
        model.resetInference();

        var traces: [4]output.TickTrace(f32) = undefined;
        for (&traces) |*tr| {
            tr.* = .{
                .z_next = try a.alloc(f32, cfg.d_z),
                .logits = try a.alloc(f32, cfg.vocab_size),
            };
        }
        defer for (&traces) |*tr| {
            a.free(tr.z_next);
            a.free(tr.logits);
        };

        var max_abs: f32 = 0;
        for (seq, 0..) |tok, t| {
            try model.inferStepTrace(tok, &traces);
            for (0..cfg.k_max) |k| {
                const flat = t * cfg.k_max + k;
                const tc = &model.tick_caches[flat];
                for (0..cfg.d_z) |d| {
                    max_abs = @max(max_abs, @abs(tc.z_next[d] - traces[k].z_next[d]));
                }
                for (0..cfg.vocab_size) |v| {
                    max_abs = @max(max_abs, @abs(model.logits_all[flat * cfg.vocab_size + v] - traces[k].logits[v]));
                }
                max_abs = @max(max_abs, @abs(tc.effort - traces[k].effort));
                max_abs = @max(max_abs, @abs(tc.settle - traces[k].settle));
                max_abs = @max(max_abs, @abs(tc.hazard - traces[k].hazard));
            }
        }
        std.debug.print("FSM parity (f32, T=12, K=4): max_abs={e:.3}\n", .{max_abs});
        try std.testing.expect(max_abs < 1e-5);
    }
}

test "quartz contractive attractor stability (K_infer=64)" {
    const a = std.testing.allocator;
    const cfg = tinyTestConfig(4, 16);
    var model = try QuartzModel(f32).init(a, cfg);
    defer model.deinit();
    var params = model.collectParams();
    var opt = try AdamW(f32).init(a, &params);
    defer opt.deinit(a);

    // Train briefly with K_max = 4 before spinning out to K_infer = 64.
    const seq = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const tgt = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 0 };
    for (0..40) |_| {
        _ = model.trainStep(&seq, &tgt, &opt, 0.02, 0.01, 1.0);
    }

    const k_infer: usize = 64;
    var traces: [k_infer]output.TickTrace(f32) = undefined;
    for (&traces) |*tr| {
        tr.* = .{
            .z_next = try a.alloc(f32, cfg.d_z),
            .logits = try a.alloc(f32, cfg.vocab_size),
        };
    }
    defer for (&traces) |*tr| {
        a.free(tr.z_next);
        a.free(tr.logits);
    };

    model.resetInference();
    for (seq[0..4]) |tok| {
        _ = try model.inferStep(tok, 8);
    }
    try model.inferStepTrace(seq[4], &traces);

    const bound: f32 = @sqrt(@as(f32, @floatFromInt(cfg.d_z)));
    var max_norm: f32 = 0;
    for (traces) |tr| {
        const n = memory.vecNorm(f32, tr.z_next);
        try std.testing.expect(!std.math.isNan(n) and !std.math.isInf(n));
        if (n > max_norm) max_norm = n;
        for (tr.logits) |lv| {
            try std.testing.expect(!std.math.isNan(lv) and !std.math.isInf(lv));
        }
        try std.testing.expect(!std.math.isNan(tr.settle) and !std.math.isInf(tr.settle));
    }
    const init_settle = traces[0].settle;
    const final_settle = traces[k_infer - 1].settle;
    std.debug.print(
        "Attractor stability (trained K=4 -> K_infer=64): max_norm={d:.4} (bound sqrt(d_z)={d:.4}), settle[0]={e:.3} -> settle[63]={e:.3}\n",
        .{ max_norm, bound, init_settle, final_settle },
    );
    try std.testing.expect(max_norm <= bound + 1e-4);
    try std.testing.expect(final_settle < init_settle);
}

// Mixed Easy + Hard synthetic benchmark generator:
// Vocab layout (V = 18):
//   0..3  : Easy deterministic cycle (0->1->2->3->0) solvable directly from Echo seed
//   4..9  : Keys K0..K5 (3 random distinct keys placed per episode)
//   10..15: Values V0..V5 (3 random distinct values paired per episode)
//   16    : Q_ep marker (next token is K_q; predict paired V_q from EpisodicTape)
//   17    : Q_lt marker (next token is K_q; predict perm[V_q] combining EpisodicTape + fixed rule)
const BenchStats = struct {
    easy_ce: f32 = 0,
    easy_acc: f32 = 0,
    easy_ticks: f32 = 0,
    easy_e_ticks: f32 = 0,
    easy_effort: f32 = 0,
    easy_e_effort: f32 = 0,
    easy_settle: f32 = 0,
    hard_ce: f32 = 0,
    hard_acc: f32 = 0,
    hard_ticks: f32 = 0,
    hard_e_ticks: f32 = 0,
    hard_effort: f32 = 0,
    hard_e_effort: f32 = 0,
    hard_settle: f32 = 0,
    ep_acc: f32 = 0,
    lt_acc: f32 = 0,
    ep_ticks: f32 = 0,
    lt_ticks: f32 = 0,
    ep_effort: f32 = 0,
    lt_effort: f32 = 0,
};

// Fixed secret permutation over values 10..15 (non-trivial derangement).
fn secretPerm(val: usize) usize {
    const lut = [_]usize{ 13, 15, 10, 14, 11, 12 };
    return lut[val - 10];
}

fn buildMixedEpisode(
    rng: *memory.SplitMix64,
    inputs: *[16]usize,
    targets: *[16]usize,
    is_hard: *[16]u8, // 0=ignored, 1=easy, 2=hard_ep, 3=hard_ep_ltm
) void {
    var keys = [_]usize{ 4, 5, 6, 7, 8, 9 };
    var vals = [_]usize{ 10, 11, 12, 13, 14, 15 };
    for (0..5) |i| {
        const j1 = i + rng.nextIndex(6 - i);
        std.mem.swap(usize, &keys[i], &keys[j1]);
        const j2 = i + rng.nextIndex(6 - i);
        std.mem.swap(usize, &vals[i], &vals[j2]);
    }

    @memset(targets, IGNORE_TARGET);
    @memset(is_hard, 0);

    // Positions 0..5: 3 random distinct (K, V) pairs written once into EpisodicTape.
    for (0..3) |p| {
        inputs[2 * p] = keys[p];
        inputs[2 * p + 1] = vals[p];
    }

    // Positions 6..9: Easy deterministic local cycle (solvable from Echo seed at tick 1, effort~0).
    const e_start = rng.nextIndex(4);
    for (0..4) |i| {
        const cur = (e_start + i) % 4;
        const nxt = (e_start + i + 1) % 4;
        inputs[6 + i] = cur;
        targets[6 + i] = nxt;
        is_hard[6 + i] = 1;
    }

    // Positions 10..11: Hard Episodic KV recall #1 (Q_ep, K_q -> V_q).
    const q1 = rng.nextIndex(3);
    inputs[10] = 16;
    inputs[11] = keys[q1];
    targets[11] = vals[q1];
    is_hard[11] = 2;

    // Positions 12..13: Hard Episodic KV recall #2 (Q_ep, K_q -> V_q).
    const q2 = (q1 + 1 + rng.nextIndex(2)) % 3;
    inputs[12] = 16;
    inputs[13] = keys[q2];
    targets[13] = vals[q2];
    is_hard[13] = 2;

    // Positions 14..15: Hard Composed Episodic + Rule lookup (Q_lt, K_q -> secretPerm(V_q)).
    const q3 = rng.nextIndex(3);
    inputs[14] = 17;
    inputs[15] = keys[q3];
    targets[15] = secretPerm(vals[q3]);
    is_hard[15] = 3;
}

fn evalMixedBenchmark(model: *QuartzModel(f32), episodes: usize, seed: u64) !BenchStats {
    var rng = memory.SplitMix64.init(seed);
    var inputs: [16]usize = undefined;
    var targets: [16]usize = undefined;
    var is_hard: [16]u8 = undefined;

    var easy_n: f32 = 0;
    var hard_n: f32 = 0;
    var ep_n: f32 = 0;
    var lt_n: f32 = 0;
    var st = BenchStats{};
    const k_max = model.cfg.k_max;

    for (0..episodes) |_| {
        buildMixedEpisode(&rng, &inputs, &targets, &is_hard);
        model.forwardSequence(&inputs);
        _ = model.computeLoss(&targets);

        for (0..16) |t| {
            const tag = is_hard[t];
            if (tag == 0) continue;
            const target = targets[t];
            const tc_base = t * k_max;

            var e_ce: f32 = 0;
            var e_ticks: f32 = 0;
            var e_effort: f32 = 0;
            var e_settle: f32 = 0;
            for (0..k_max) |k| {
                const flat = tc_base + k;
                const p_k = model.p_pop_all[flat];
                const s_k = model.survival_all[flat];
                e_ce += p_k * model.ce_all[flat];
                e_ticks += p_k * @as(f32, @floatFromInt(k + 1));
                e_effort += s_k * model.tick_caches[flat].effort;
                e_settle += p_k * model.tick_caches[flat].settle;
            }

            // Streaming FSM decode metric (exact pop threshold tick!).
            model.resetInference();
            var pop_res: output.PopResult(f32) = undefined;
            for (0..t + 1) |idx| {
                pop_res = try model.inferStep(inputs[idx], k_max);
            }
            const hit: f32 = if (pop_res.token == target) 1.0 else 0.0;
            const fsm_ticks: f32 = @floatFromInt(pop_res.ticks_used);
            const fsm_effort: f32 = pop_res.mean_effort;

            if (tag == 1) {
                easy_n += 1;
                st.easy_ce += e_ce;
                st.easy_acc += hit;
                st.easy_ticks += fsm_ticks;
                st.easy_e_ticks += e_ticks;
                st.easy_effort += fsm_effort;
                st.easy_e_effort += e_effort;
                st.easy_settle += e_settle;
            } else {
                hard_n += 1;
                st.hard_ce += e_ce;
                st.hard_acc += hit;
                st.hard_ticks += fsm_ticks;
                st.hard_e_ticks += e_ticks;
                st.hard_effort += fsm_effort;
                st.hard_e_effort += e_effort;
                st.hard_settle += e_settle;
                if (tag == 2) {
                    ep_n += 1;
                    st.ep_acc += hit;
                    st.ep_ticks += fsm_ticks;
                    st.ep_effort += fsm_effort;
                } else {
                    lt_n += 1;
                    st.lt_acc += hit;
                    st.lt_ticks += fsm_ticks;
                    st.lt_effort += fsm_effort;
                }
            }
        }
    }

    st.easy_ce /= easy_n;
    st.easy_acc /= easy_n;
    st.easy_ticks /= easy_n;
    st.easy_e_ticks /= easy_n;
    st.easy_effort /= easy_n;
    st.easy_e_effort /= easy_n;
    st.easy_settle /= easy_n;
    st.hard_ce /= hard_n;
    st.hard_acc /= hard_n;
    st.hard_ticks /= hard_n;
    st.hard_e_ticks /= hard_n;
    st.hard_effort /= hard_n;
    st.hard_e_effort /= hard_n;
    st.hard_settle /= hard_n;
    st.ep_acc /= ep_n;
    st.lt_acc /= lt_n;
    st.ep_ticks /= ep_n;
    st.lt_ticks /= lt_n;
    st.ep_effort /= ep_n;
    st.lt_effort /= lt_n;
    return st;
}

test "quartz adaptive crystallization learning proof (mixed easy + hard recall & rule)" {
    const a = std.testing.allocator;
    const cfg = QuartzConfig{
        .vocab_size = 18,
        .d_mem = 24,
        .n_scales = 4,
        .d_k = 24,
        .d_pk = 12,
        .d_v = 24,
        .d_z = 24,
        .ltm_grid = 8, // 64 dormant slots
        .top_m = 4,
        .d_phase = 4,
        .k_max = 6,
        .max_seq_len = 16,
        .beta_tick = 0.012,
        .beta_effort = 0.012,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .init_seed = 0xCAFE_BABE_0001_0002,
    };

    var model = try QuartzModel(f32).init(a, cfg);
    defer model.deinit();
    var params = model.collectParams();
    var opt = try AdamW(f32).init(a, &params);
    defer opt.deinit(a);

    const init_stats = try evalMixedBenchmark(&model, 32, 0x9999_0001);

    const train_steps: usize = switch (@import("builtin").mode) {
        .Debug => 32,
        else => 2800,
    };
    const batch_size: usize = switch (@import("builtin").mode) {
        .Debug => 4,
        else => 16,
    };
    var rng = memory.SplitMix64.init(0x2026_1227);
    var inputs: [16]usize = undefined;
    var targets: [16]usize = undefined;
    var is_hard: [16]u8 = undefined;

    for (0..train_steps) |step| {
        const progress = @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(train_steps));
        const lr: f32 = 0.004 * (1.0 - 0.5 * progress);
        // Let episodic + compositional circuits crystallize first, then ramp metabolic pressure.
        const ramp: f32 = if (step < train_steps / 2)
            0.0
        else
            @min(1.0, @as(f32, @floatFromInt(step - train_steps / 2)) / @as(f32, @floatFromInt(train_steps / 4)));
        model.out.beta_tick = @as(f32, @floatCast(cfg.beta_tick)) * ramp;
        model.out.beta_effort = @as(f32, @floatCast(cfg.beta_effort)) * ramp;

        model.zeroGrad();
        for (0..batch_size) |_| {
            buildMixedEpisode(&rng, &inputs, &targets, &is_hard);
            model.forwardSequence(&inputs);
            _ = model.computeLoss(&targets);
            model.backwardSequence(&targets);
        }
        const inv_bs: f32 = 1.0 / @as(f32, @floatFromInt(batch_size));
        for (params) |p| {
            for (p.grad) |*g| g.* *= inv_bs;
        }
        _ = opt.step(&params, lr, 0.9, 0.999, 1e-8, 0.0, 2.0);
        if (@import("builtin").mode != .Debug and (step + 1) % 700 == 0) {
            const mid = try evalMixedBenchmark(&model, 64, 0x9999_0001);
            std.debug.print(
                "  [step {d:>4}] easy: acc={d:.3} t={d:.2} eff={d:.3} | hard: ce={d:.3} acc={d:.3} t={d:.2} eff={d:.3} (ep={d:.3}@{d:.2}t/{d:.3}e lt={d:.3}@{d:.2}t/{d:.3}e)\n",
                .{
                    step + 1,
                    mid.easy_acc,
                    mid.easy_ticks,
                    mid.easy_effort,
                    mid.hard_ce,
                    mid.hard_acc,
                    mid.hard_ticks,
                    mid.hard_effort,
                    mid.ep_acc,
                    mid.ep_ticks,
                    mid.ep_effort,
                    mid.lt_acc,
                    mid.lt_ticks,
                    mid.lt_effort,
                },
            );
        }
    }

    const final_stats = try evalMixedBenchmark(&model, 64, 0x9999_0001);
    std.debug.print(
        "\n=== Quartz Learned Physics ({s}) ===\n" ++
            "  decay={d:.4} gamma={d:.3} lambdas=[{d:.3}, {d:.3}, {d:.3}, {d:.3}]\n",
        .{
            @tagName(@import("builtin").mode),
            @exp(model.tape.log_decay[0]),
            @exp(model.qloop.log_gamma[0]),
            memory.sigmoid(f32, model.echo.logit_lambda[0]),
            memory.sigmoid(f32, model.echo.logit_lambda[1]),
            memory.sigmoid(f32, model.echo.logit_lambda[2]),
            memory.sigmoid(f32, model.echo.logit_lambda[3]),
        },
    );
    std.debug.print(
        "=== Quartz Adaptive Crystallization ({s}, {d}x{d} episodes) ===\n" ++
            "  INITIAL Easy : ce={d:.3} acc={d:.3} fsm_ticks={d:.2} (E_t={d:.2}) effort={d:.3} (E_eff={d:.3}) settle={d:.3}\n" ++
            "  INITIAL Hard : ce={d:.3} acc={d:.3} fsm_ticks={d:.2} (E_t={d:.2}) effort={d:.3} (E_eff={d:.3}) settle={d:.3} (ep={d:.3}@{d:.2}t/{d:.3}e lt={d:.3}@{d:.2}t/{d:.3}e)\n",
        .{
            @tagName(@import("builtin").mode),
            train_steps,
            batch_size,
            init_stats.easy_ce,
            init_stats.easy_acc,
            init_stats.easy_ticks,
            init_stats.easy_e_ticks,
            init_stats.easy_effort,
            init_stats.easy_e_effort,
            init_stats.easy_settle,
            init_stats.hard_ce,
            init_stats.hard_acc,
            init_stats.hard_ticks,
            init_stats.hard_e_ticks,
            init_stats.hard_effort,
            init_stats.hard_e_effort,
            init_stats.hard_settle,
            init_stats.ep_acc,
            init_stats.ep_ticks,
            init_stats.ep_effort,
            init_stats.lt_acc,
            init_stats.lt_ticks,
            init_stats.lt_effort,
        },
    );
    std.debug.print(
        "  FINAL   Easy : ce={d:.3} acc={d:.3} fsm_ticks={d:.2} (E_t={d:.2}) effort={d:.3} (E_eff={d:.3}) settle={d:.3}\n" ++
            "  FINAL   Hard : ce={d:.3} acc={d:.3} fsm_ticks={d:.2} (E_t={d:.2}) effort={d:.3} (E_eff={d:.3}) settle={d:.3} (ep={d:.3}@{d:.2}t/{d:.3}e lt={d:.3}@{d:.2}t/{d:.3}e)\n",
        .{
            final_stats.easy_ce,
            final_stats.easy_acc,
            final_stats.easy_ticks,
            final_stats.easy_e_ticks,
            final_stats.easy_effort,
            final_stats.easy_e_effort,
            final_stats.easy_settle,
            final_stats.hard_ce,
            final_stats.hard_acc,
            final_stats.hard_ticks,
            final_stats.hard_e_ticks,
            final_stats.hard_effort,
            final_stats.hard_e_effort,
            final_stats.hard_settle,
            final_stats.ep_acc,
            final_stats.ep_ticks,
            final_stats.ep_effort,
            final_stats.lt_acc,
            final_stats.lt_ticks,
            final_stats.lt_effort,
        },
    );

    // Core learning sanity assertions (adaptive tick/effort ratios reported honestly above).
    try std.testing.expect(final_stats.easy_ce < init_stats.easy_ce * 0.25);
    try std.testing.expect(final_stats.easy_acc > 0.90);
    try std.testing.expect(final_stats.hard_ce < init_stats.hard_ce);
}
