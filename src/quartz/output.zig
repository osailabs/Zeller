const std = @import("std");
const mem = @import("memory.zig");
const loop_mod = @import("loop.zig");

const Allocator = std.mem.Allocator;
const assertFloat = mem.assertFloat;

/// Result of a single 1-unit-at-a-time FSM decode step.
pub fn PopResult(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        token: usize,
        ticks_used: usize,
        mean_effort: Float,
        final_settle: Float,
        probs: []const Float,
    };
}

/// Per-tick telemetry snapshot used for exact training-vs-inference parity checks.
pub fn TickTrace(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        z_next: []Float, // [d_z]
        logits: []Float, // [vocab_size]
        effort: Float = 0,
        settle: Float = 0,
        hazard: Float = 0,
    };
}

/// Mechanism 3: 1-Unit Discrete Output Bottleneck + Expected-Pop Metabolic Loss.
pub fn DiscreteOutput(comptime Float: type) type {
    assertFloat(Float);
    return struct {
        const Self = @This();

        vocab_size: usize,
        d_z: usize,
        rms_eps: Float,
        beta_tick: Float,
        beta_effort: Float,
        pop_threshold: Float,

        w_out: []Float, // [vocab_size, d_z]
        b_out: []Float, // [vocab_size]
        d_w_out: []Float,
        d_b_out: []Float,

        // Scratch buffers for readout & loss backward.
        z_hat_tmp: []Float,
        d_zhat_tmp: []Float,
        d_logits_tmp: []Float,

        pub fn init(allocator: Allocator, cfg: mem.QuartzConfig, rng: *mem.SplitMix64) !Self {
            const w_len = cfg.vocab_size * cfg.d_z;
            const w_out = try allocator.alloc(Float, w_len);
            errdefer allocator.free(w_out);
            const b_out = try allocator.alloc(Float, cfg.vocab_size);
            errdefer allocator.free(b_out);
            const d_w_out = try allocator.alloc(Float, w_len);
            errdefer allocator.free(d_w_out);
            const d_b_out = try allocator.alloc(Float, cfg.vocab_size);
            errdefer allocator.free(d_b_out);
            const z_hat_tmp = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(z_hat_tmp);
            const d_zhat_tmp = try allocator.alloc(Float, cfg.d_z);
            errdefer allocator.free(d_zhat_tmp);
            const d_logits_tmp = try allocator.alloc(Float, cfg.vocab_size);

            mem.xavierFill(Float, w_out, rng, cfg.d_z, cfg.vocab_size);
            @memset(b_out, 0);

            var self = Self{
                .vocab_size = cfg.vocab_size,
                .d_z = cfg.d_z,
                .rms_eps = @floatCast(cfg.rms_eps),
                .beta_tick = @floatCast(cfg.beta_tick),
                .beta_effort = @floatCast(cfg.beta_effort),
                .pop_threshold = @floatCast(cfg.pop_threshold),
                .w_out = w_out,
                .b_out = b_out,
                .d_w_out = d_w_out,
                .d_b_out = d_b_out,
                .z_hat_tmp = z_hat_tmp,
                .d_zhat_tmp = d_zhat_tmp,
                .d_logits_tmp = d_logits_tmp,
            };
            self.zeroGrad();
            return self;
        }

        pub fn deinit(self: *Self, allocator: Allocator) void {
            allocator.free(self.w_out);
            allocator.free(self.b_out);
            allocator.free(self.d_w_out);
            allocator.free(self.d_b_out);
            allocator.free(self.z_hat_tmp);
            allocator.free(self.d_zhat_tmp);
            allocator.free(self.d_logits_tmp);
        }

        pub fn zeroGrad(self: *Self) void {
            mem.zeroSlice(Float, self.d_w_out);
            mem.zeroSlice(Float, self.d_b_out);
        }

        pub fn paramViews(self: *Self) [2]mem.ParamView(Float) {
            return .{
                .{ .name = "output.w_out", .data = self.w_out, .grad = self.d_w_out, .apply_weight_decay = true },
                .{ .name = "output.b_out", .data = self.b_out, .grad = self.d_b_out, .apply_weight_decay = false },
            };
        }

        /// Projects RMSNorm(z) -> logits = W_out * RMSNorm(z) + b_out.
        pub fn forwardLogits(
            self: *const Self,
            z: []const Float,
            out_z_hat: []Float,
            out_logits: []Float,
        ) Float {
            std.debug.assert(z.len == self.d_z and out_z_hat.len == self.d_z);
            std.debug.assert(out_logits.len == self.vocab_size);
            const inv_rms = mem.rmsNormFwd(Float, z, out_z_hat, self.rms_eps);
            mem.matVec(Float, self.w_out, self.b_out, out_z_hat, out_logits);
            return inv_rms;
        }

        /// Computes numerically stable cross-entropy loss and softmax probabilities for one tick.
        pub fn crossEntropy(
            self: *const Self,
            logits: []const Float,
            target: usize,
            out_probs: []Float,
        ) Float {
            std.debug.assert(logits.len == self.vocab_size and out_probs.len == self.vocab_size);
            std.debug.assert(target < self.vocab_size);
            mem.softmax(Float, logits, out_probs);
            var max_l = logits[0];
            for (logits[1..]) |l| {
                if (l > max_l) max_l = l;
            }
            var sum_exp: Float = 0;
            for (logits) |l| sum_exp += @exp(l - max_l);
            return @log(sum_exp) - (logits[target] - max_l);
        }

        /// Accumulates exact backward gradients for one position's Expected-Pop + Metabolic loss.
        pub fn positionLossBackward(
            self: *Self,
            k_max: usize,
            target: usize,
            loss_scale: Float,
            z_out_hats: []const Float, // [k_max, d_z]
            inv_rms_outs: []const Float, // [k_max]
            z_nexts: []const Float, // [k_max, d_z]
            probs_all: []const Float, // [k_max, vocab_size]
            ce_all: []const Float, // [k_max]
            efforts: []const Float, // [k_max]
            survival: []const Float, // [k_max]
            p_pop: []const Float, // [k_max]
            out_d_z_from_out: []Float, // [k_max, d_z] (overwritten)
            out_d_p_pop: []Float, // [k_max]
            out_d_s_loss: []Float, // [k_max]
            out_d_effort_loss: []Float, // [k_max]
        ) void {
            for (0..k_max) |k| {
                const tick_f: Float = @floatFromInt(k + 1);
                out_d_p_pop[k] = loss_scale * (ce_all[k] + self.beta_tick * tick_f);
                out_d_s_loss[k] = loss_scale * self.beta_effort * efforts[k];
                out_d_effort_loss[k] = loss_scale * self.beta_effort * survival[k];

                const d_ce_k = loss_scale * p_pop[k];
                const probs_k = probs_all[k * self.vocab_size .. (k + 1) * self.vocab_size];
                for (0..self.vocab_size) |v| {
                    const indicator: Float = if (v == target) 1.0 else 0.0;
                    self.d_logits_tmp[v] = d_ce_k * (probs_k[v] - indicator);
                }

                const z_hat_k = z_out_hats[k * self.d_z .. (k + 1) * self.d_z];
                @memset(self.d_zhat_tmp, 0);
                mem.matVecBwd(
                    Float,
                    self.w_out,
                    z_hat_k,
                    self.d_logits_tmp,
                    self.d_w_out,
                    self.d_b_out,
                    self.d_zhat_tmp,
                );

                const dz_k = out_d_z_from_out[k * self.d_z .. (k + 1) * self.d_z];
                @memset(dz_k, 0);
                const z_next_k = z_nexts[k * self.d_z .. (k + 1) * self.d_z];
                mem.rmsNormBwd(Float, z_next_k, inv_rms_outs[k], self.d_zhat_tmp, dz_k);
            }
        }

        /// True 1-unit-at-a-time FSM decode: spins QuartzLoop on a single frontier vector z_k
        /// until cumulative pop probability 1 - S_{k+1} >= pop_threshold or max_infer_ticks,
        /// then projects z_{ticks_used} ONCE through W_out.
        pub fn popNext(
            self: *Self,
            token_in: usize,
            echo: *const mem.EchoBinder(Float),
            echo_state: *mem.EchoState(Float),
            tape: *mem.EpisodicTape(Float),
            ltm: *const mem.LongTermMemory(Float),
            qloop: *const loop_mod.QuartzLoop(Float),
            sparse_scratch: *mem.SparseReadScratch(Float),
            tick_cache: *loop_mod.TickCache(Float),
            k_buf: []Float,
            v_buf: []Float,
            z_cur: []Float,
            z_nxt: []Float,
            out_logits: []Float,
            out_probs: []Float,
            max_infer_ticks: usize,
        ) !PopResult(Float) {
            std.debug.assert(max_infer_ticks > 0);
            echo.step(token_in, echo_state, k_buf, v_buf, z_cur);
            const t = try tape.append(k_buf, v_buf);

            var survival: Float = 1.0;
            var effort_sum: Float = 0.0;
            var last_settle: Float = 0.0;
            var ticks_used: usize = 0;

            var cur = z_cur;
            var nxt = z_nxt;
            for (0..max_infer_ticks) |k| {
                qloop.stepForward(cur, k, t, tape, ltm, sparse_scratch, tick_cache);
                @memcpy(nxt, tick_cache.z_next);
                effort_sum += tick_cache.effort;
                last_settle = tick_cache.settle;
                survival *= (1.0 - tick_cache.hazard);
                ticks_used = k + 1;

                const tmp = cur;
                cur = nxt;
                nxt = tmp;

                if (1.0 - survival >= self.pop_threshold) {
                    break;
                }
            }

            // Project crystallized z_{ticks_used} ONCE through W_out.
            _ = self.forwardLogits(cur, self.z_hat_tmp, out_logits);
            mem.softmax(Float, out_logits, out_probs);

            var best_tok: usize = 0;
            var best_p = out_probs[0];
            for (out_probs[1..], 1..) |p, v| {
                if (p > best_p) {
                    best_p = p;
                    best_tok = v;
                }
            }

            return .{
                .token = best_tok,
                .ticks_used = ticks_used,
                .mean_effort = effort_sum / @as(Float, @floatFromInt(ticks_used)),
                .final_settle = last_settle,
                .probs = out_probs,
            };
        }
    };
}
