const std = @import("std");

const Allocator = std.mem.Allocator;

// =============================================================================
// Standalone C ABI bindings to kernels/cuda/quartz/osai_quartz.h
// (Zero imports from any other Zeller module.)
// =============================================================================

pub const IGNORE_TARGET: u32 = 0xFFFF_FFFF;
pub const PREC_BF16: c_int = 0;
pub const PREC_FP8: c_int = 1;

pub const OQ_PARAM_EMBED: c_int = 0;
pub const OQ_PARAM_LOGIT_LAMBDA: c_int = 1;
pub const OQ_PARAM_SCALE_MIX: c_int = 2;
pub const OQ_PARAM_W_BIND: c_int = 3;
pub const OQ_PARAM_B_BIND: c_int = 4;
pub const OQ_PARAM_W_K: c_int = 5;
pub const OQ_PARAM_W_V: c_int = 6;
pub const OQ_PARAM_W_SEED: c_int = 7;
pub const OQ_PARAM_LOG_DECAY: c_int = 8;
pub const OQ_PARAM_LTM_K1: c_int = 9;
pub const OQ_PARAM_LTM_K2: c_int = 10;
pub const OQ_PARAM_LTM_VMEM: c_int = 11;
pub const OQ_PARAM_W_QEP: c_int = 12;
pub const OQ_PARAM_W_QLT: c_int = 13;
pub const OQ_PARAM_W_E: c_int = 14;
pub const OQ_PARAM_B_E: c_int = 15;
pub const OQ_PARAM_W_C1: c_int = 16;
pub const OQ_PARAM_B_C1: c_int = 17;
pub const OQ_PARAM_W_C2: c_int = 18;
pub const OQ_PARAM_B_C2: c_int = 19;
pub const OQ_PARAM_W_G: c_int = 20;
pub const OQ_PARAM_B_G: c_int = 21;
pub const OQ_PARAM_W_POP: c_int = 22;
pub const OQ_PARAM_LOG_GAMMA: c_int = 23;
pub const OQ_PARAM_B_POP: c_int = 24;
pub const OQ_PARAM_W_OUT: c_int = 25;
pub const OQ_PARAM_B_OUT: c_int = 26;
pub const OQ_PARAM_COUNT: usize = 27;

const PARAM_NAMES = [OQ_PARAM_COUNT][]const u8{
    "echo.embed",
    "echo.logit_lambda",
    "echo.scale_mix",
    "echo.w_bind",
    "echo.b_bind",
    "echo.w_k",
    "echo.w_v",
    "echo.w_seed",
    "episodic.log_decay",
    "ltm.k1",
    "ltm.k2",
    "ltm.v_mem",
    "loop.w_qep",
    "loop.w_qlt",
    "loop.w_e",
    "loop.b_e",
    "loop.w_c1",
    "loop.b_c1",
    "loop.w_c2",
    "loop.b_c2",
    "loop.w_g",
    "loop.b_g",
    "loop.w_pop",
    "loop.log_gamma",
    "loop.b_pop",
    "output.w_out",
    "output.b_out",
};

pub const OsaiQuartzConfig = extern struct {
    vocab_size: i32,
    d_mem: i32,
    n_scales: i32,
    d_k: i32,
    d_v: i32,
    d_z: i32,
    d_ode: i32,
    d_phase: i32,
    h_ep: i32,
    h_lt: i32,
    ltm_grid: i32,
    ltm_top_m: i32,
    ltm_cand_w: i32,
    k_max: i32,
    max_batch: i32,
    max_seq_len: i32,
    tie_embed: i32,
    precision: i32,
    beta_tick: f32,
    beta_effort: f32,
    pop_threshold: f32,
    rms_eps: f32,
    settle_eps: f32,
};

pub const OsaiQuartzMetrics = extern struct {
    loss: f64,
    ce_loss: f64,
    mean_ticks: f64,
    mean_effort: f64,
    mean_settle: f64,
    accuracy: f64,
    active_tokens: u64,
    grad_norm: f32,
};

pub const OsaiQuartzDiagnostics = extern struct {
    gamma: f32,
    lambdas: [16]f32,
    decays: [32]f32,
    n_scales: i32,
    h_ep: i32,
};

pub const OsaiQuartzPopResult = extern struct {
    token: u32,
    ticks_used: i32,
    mean_effort: f32,
    final_settle: f32,
    final_hazard: f32,
};

pub const OsaiQuartzCtx = opaque {};

extern "c" fn osai_quartz_create(cfg: *const OsaiQuartzConfig, out_err: *c_int) ?*OsaiQuartzCtx;
extern "c" fn osai_quartz_destroy(ctx: *OsaiQuartzCtx) void;
extern "c" fn osai_quartz_vram_bytes(ctx: *const OsaiQuartzCtx) u64;
extern "c" fn osai_quartz_sync(ctx: *OsaiQuartzCtx) c_int;
extern "c" fn osai_quartz_param_len(ctx: *const OsaiQuartzCtx, param_id: c_int, out_len: *usize) c_int;
extern "c" fn osai_quartz_set_param_f32(ctx: *OsaiQuartzCtx, param_id: c_int, host_src: [*]const f32, n: usize) c_int;
extern "c" fn osai_quartz_get_param_f32(ctx: *OsaiQuartzCtx, param_id: c_int, host_dst: [*]f32, n: usize) c_int;
extern "c" fn osai_quartz_get_grad_f32(ctx: *OsaiQuartzCtx, param_id: c_int, host_dst: [*]f32, n: usize) c_int;
extern "c" fn osai_quartz_set_metabolic(ctx: *OsaiQuartzCtx, beta_tick: f32, beta_effort: f32) c_int;
extern "c" fn osai_quartz_set_precision(ctx: *OsaiQuartzCtx, precision: c_int) c_int;
extern "c" fn osai_quartz_get_diagnostics(ctx: *OsaiQuartzCtx, out_diag: *OsaiQuartzDiagnostics) c_int;
extern "c" fn osai_quartz_get_metrics(ctx: *OsaiQuartzCtx, out_metrics: *OsaiQuartzMetrics) c_int;
extern "c" fn osai_quartz_get_last_tick_stats(
    ctx: *OsaiQuartzCtx,
    host_z_next_k: ?[*]f32,
    host_effort_k: ?[*]f32,
    host_settle_k: ?[*]f32,
    host_hazard_k: ?[*]f32,
    host_p_pop_k: ?[*]f32,
    host_ce_k: ?[*]f32,
    max_bt: c_int,
) c_int;
extern "c" fn osai_quartz_zero_grad(ctx: *OsaiQuartzCtx) c_int;
extern "c" fn osai_quartz_upload_batch(
    ctx: *OsaiQuartzCtx,
    host_inputs: [*]const u32,
    host_targets: [*]const u32,
    batch_size: c_int,
    seq_len: c_int,
) c_int;
extern "c" fn osai_quartz_forward(ctx: *OsaiQuartzCtx, batch_size: c_int, seq_len: c_int, compute_loss: c_int) c_int;
extern "c" fn osai_quartz_backward(ctx: *OsaiQuartzCtx, batch_size: c_int, seq_len: c_int, loss_scale_override: f32) c_int;
extern "c" fn osai_quartz_adamw_step(
    ctx: *OsaiQuartzCtx,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    max_grad_norm: f32,
) c_int;
extern "c" fn osai_quartz_get_grad_norm(ctx: *OsaiQuartzCtx, out_norm: *f32) c_int;
extern "c" fn osai_quartz_infer_reset(ctx: *OsaiQuartzCtx) c_int;
extern "c" fn osai_quartz_infer_step(
    ctx: *OsaiQuartzCtx,
    token_in: u32,
    max_infer_ticks: c_int,
    out_res: *OsaiQuartzPopResult,
    host_out_logits: ?[*]f32,
) c_int;
extern "c" fn osai_quartz_infer_step_trace(
    ctx: *OsaiQuartzCtx,
    token_in: u32,
    n_ticks: c_int,
    host_z_next: ?[*]f32,
    host_effort: ?[*]f32,
    host_settle: ?[*]f32,
    host_hazard: ?[*]f32,
    host_logits: ?[*]f32,
) c_int;
extern "c" fn osai_quartz_linear_fwd(
    ctx: *OsaiQuartzCtx,
    M: c_int,
    N: c_int,
    K: c_int,
    X_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    bias_f32: ?[*]const f32,
    Y_bf16: *anyopaque,
    precision: c_int,
) c_int;
extern "c" fn osai_quartz_linear_bwd_dx(
    ctx: *OsaiQuartzCtx,
    M: c_int,
    N: c_int,
    K: c_int,
    dY_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    dX_bf16: *anyopaque,
    accum: c_int,
    precision: c_int,
) c_int;
extern "c" fn osai_quartz_linear_bwd_dw(
    ctx: *OsaiQuartzCtx,
    M: c_int,
    N: c_int,
    K: c_int,
    dY_bf16: *const anyopaque,
    X_bf16: *const anyopaque,
    dW_f32: [*]f32,
    dBias_f32: ?[*]f32,
    precision: c_int,
) c_int;
extern "c" fn osai_quartz_echo_fwd(
    ctx: *OsaiQuartzCtx,
    B: c_int,
    T: c_int,
    n_scales: c_int,
    d_mem: c_int,
    e_bf16: *const anyopaque,
    logit_lambda_f32: [*]const f32,
    scale_mix_f32: [*]const f32,
    s_all_f32: [*]f32,
    bind_in_bf16: *anyopaque,
) c_int;
extern "c" fn osai_quartz_echo_bwd(
    ctx: *OsaiQuartzCtx,
    B: c_int,
    T: c_int,
    n_scales: c_int,
    d_mem: c_int,
    e_bf16: *const anyopaque,
    logit_lambda_f32: [*]const f32,
    scale_mix_f32: [*]const f32,
    s_all_f32: [*]const f32,
    d_bind_in_bf16: *const anyopaque,
    d_e_f32: [*]f32,
    d_logit_lambda_f32: [*]f32,
    d_scale_mix_f32: [*]f32,
) c_int;
extern "c" fn osai_quartz_episodic_read_fwd(
    ctx: *OsaiQuartzCtx,
    B: c_int,
    T: c_int,
    H_ep: c_int,
    d_k_h: c_int,
    d_v_h: c_int,
    q_bf16: *const anyopaque,
    k_bf16: *const anyopaque,
    v_bf16: *const anyopaque,
    log_decay_f32: [*]const f32,
    out_r_bf16: *anyopaque,
    lse_f32: [*]f32,
) c_int;
extern "c" fn osai_quartz_episodic_read_bwd(
    ctx: *OsaiQuartzCtx,
    B: c_int,
    T: c_int,
    H_ep: c_int,
    d_k_h: c_int,
    d_v_h: c_int,
    q_bf16: *const anyopaque,
    k_bf16: *const anyopaque,
    v_bf16: *const anyopaque,
    log_decay_f32: [*]const f32,
    out_r_bf16: *const anyopaque,
    lse_f32: [*]const f32,
    d_out_r_bf16: *const anyopaque,
    d_q_bf16: *anyopaque,
    d_k_f32: [*]f32,
    d_v_f32: [*]f32,
    d_log_decay_f32: [*]f32,
) c_int;
extern "c" fn osai_quartz_ltm_sparse_fwd(
    ctx: *OsaiQuartzCtx,
    BT: c_int,
    H_lt: c_int,
    G: c_int,
    d_pk_h: c_int,
    d_v_lt: c_int,
    top_m: c_int,
    cand_w: c_int,
    q_bf16: *const anyopaque,
    k1_bf16: *const anyopaque,
    k2_bf16: *const anyopaque,
    v_mem_bf16: *const anyopaque,
    out_r_bf16: *anyopaque,
    top_slot_i32: [*]i32,
    top_i_u16: [*]u16,
    top_j_u16: [*]u16,
    top_w_f32: [*]f32,
) c_int;
extern "c" fn osai_quartz_ltm_sparse_bwd(
    ctx: *OsaiQuartzCtx,
    BT: c_int,
    H_lt: c_int,
    G: c_int,
    d_pk_h: c_int,
    d_v_lt: c_int,
    top_m: c_int,
    q_bf16: *const anyopaque,
    k1_bf16: *const anyopaque,
    k2_bf16: *const anyopaque,
    v_mem_bf16: *const anyopaque,
    top_slot_i32: [*]const i32,
    top_i_u16: [*]const u16,
    top_j_u16: [*]const u16,
    top_w_f32: [*]const f32,
    d_out_r_bf16: *const anyopaque,
    d_q_bf16: *anyopaque,
    d_k1_f32: [*]f32,
    d_k2_f32: [*]f32,
    d_v_mem_f32: [*]f32,
) c_int;
extern "c" fn osai_quartz_ode_fire_fwd(
    ctx: *OsaiQuartzCtx,
    BT: c_int,
    d_z: c_int,
    settle_eps: f32,
    z_in_bf16: *const anyopaque,
    cand_pre_bf16: *const anyopaque,
    gate_pre_bf16: *const anyopaque,
    w_pop_f32: [*]const f32,
    log_gamma_f32: [*]const f32,
    b_pop_f32: [*]const f32,
    cand_bf16: *anyopaque,
    gate_bf16: *anyopaque,
    dz_bf16: *anyopaque,
    z_next_bf16: *anyopaque,
    dz_norm_f32: [*]f32,
    z_norm_f32: [*]f32,
    settle_f32: [*]f32,
    hazard_f32: [*]f32,
) c_int;
extern "c" fn osai_quartz_ode_fire_bwd(
    ctx: *OsaiQuartzCtx,
    BT: c_int,
    d_z: c_int,
    settle_eps: f32,
    z_in_bf16: *const anyopaque,
    cand_bf16: *const anyopaque,
    gate_bf16: *const anyopaque,
    dz_bf16: *const anyopaque,
    z_next_bf16: *const anyopaque,
    dz_norm_f32: [*]const f32,
    z_norm_f32: [*]const f32,
    settle_f32: [*]const f32,
    hazard_f32: [*]const f32,
    w_pop_f32: [*]const f32,
    log_gamma_f32: [*]const f32,
    d_z_next_bf16: *const anyopaque,
    d_hazard_f32: [*]const f32,
    d_cand_pre_bf16: *anyopaque,
    d_gate_pre_bf16: *anyopaque,
    d_z_in_bf16: *anyopaque,
    d_w_pop_f32: [*]f32,
    d_log_gamma_f32: [*]f32,
    d_b_pop_f32: [*]f32,
) c_int;
extern "c" fn osai_quartz_expected_pop_ce_fwd_bwd_tick(
    ctx: *OsaiQuartzCtx,
    BT: c_int,
    V: c_int,
    loss_scale: f32,
    logits_bf16: *const anyopaque,
    targets_u32: [*]const u32,
    p_pop_f32: ?[*]const f32,
    d_logits_bf16: ?*anyopaque,
    ce_out_f32: ?[*]f32,
    lse_out_f32: ?[*]f32,
    pred_out_u32: ?[*]u32,
    d_b_out_f32: ?[*]f32,
) c_int;
extern "c" fn osai_quartz_dev_alloc(bytes: usize) ?*anyopaque;
extern "c" fn osai_quartz_dev_free(ptr: ?*anyopaque) void;
extern "c" fn osai_quartz_h2d(dst_dev: *anyopaque, src_host: *const anyopaque, bytes: usize) c_int;
extern "c" fn osai_quartz_d2h(dst_host: *anyopaque, src_dev: *const anyopaque, bytes: usize) c_int;
extern "c" fn osai_quartz_f32_to_bf16(ctx: *OsaiQuartzCtx, src_f32: [*]const f32, dst_bf16: *anyopaque, n: usize) c_int;
extern "c" fn osai_quartz_bf16_to_f32(ctx: *OsaiQuartzCtx, src_bf16: *const anyopaque, dst_f32: [*]f32, n: usize) c_int;
extern "c" fn osai_quartz_dev_memset_zero(ctx: *OsaiQuartzCtx, dst_dev: *anyopaque, bytes: usize) c_int;
extern "c" fn osai_quartz_probe_cublaslt_fp8(M: c_int, N: c_int, K: c_int) c_int;

// =============================================================================
// Deterministic SplitMix64 PRNG & Initialization (matches Quartz v0.1)
// =============================================================================

const SplitMix64 = struct {
    state: u64,

    fn init(seed: u64) SplitMix64 {
        return .{ .state = seed };
    }

    fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9E37_79B9_7F4A_7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    fn nextF64(self: *SplitMix64) f64 {
        const bits = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(bits)) * (1.0 / 9007199254740992.0);
    }

    fn nextSigned(self: *SplitMix64) f64 {
        return self.nextF64() * 2.0 - 1.0;
    }

    fn nextNormal(self: *SplitMix64) f64 {
        const u1_val = @max(self.nextF64(), 1e-12);
        const u2_val = self.nextF64();
        return @sqrt(-2.0 * @log(u1_val)) * @cos(2.0 * std.math.pi * u2_val);
    }
};

fn sigmoid64(x: f64) f64 {
    if (x >= 0.0) {
        const e = @exp(-x);
        return 1.0 / (1.0 + e);
    }
    const e = @exp(x);
    return e / (1.0 + e);
}

fn silu64(x: f64) f64 {
    return x * sigmoid64(x);
}

fn logit64(p: f64) f64 {
    return @log(p / (1.0 - p));
}

fn xavierFillF32(slice: []f32, rng: *SplitMix64, fan_in: usize, fan_out: usize) void {
    const limit = @sqrt(6.0 / @as(f64, @floatFromInt(fan_in + fan_out)));
    for (slice) |*v| v.* = @floatCast(rng.nextSigned() * limit);
}

fn normalFillF32(slice: []f32, rng: *SplitMix64, std_dev: f64) void {
    for (slice) |*v| v.* = @floatCast(rng.nextNormal() * std_dev);
}

fn fillClockPhase64(k: usize, k_max: usize, out: []f64) void {
    const tau = @min(@as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(k_max)), 1.0);
    if (out.len == 2) {
        out[0] = @sin(std.math.pi * tau);
        out[1] = @cos(std.math.pi * tau);
        return;
    }
    out[0] = tau;
    var idx: usize = 1;
    var freq: f64 = 2.0 * std.math.pi;
    while (idx < out.len) : (freq *= 2.0) {
        out[idx] = @sin(freq * tau);
        idx += 1;
        if (idx < out.len) {
            out[idx] = @cos(freq * tau);
            idx += 1;
        }
    }
}

fn roundToBf16F64(x: f32) f64 {
    var bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    bits +%= 0x7FFF + lsb;
    bits &= 0xFFFF_0000;
    const f: f32 = @bitCast(bits);
    return @floatCast(f);
}

fn cosineSim64(a: []const f64, b: []const f64) f64 {
    var dot_ab: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        dot_ab += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 and nb == 0.0) return 1.0;
    if (na == 0.0 or nb == 0.0) return 0.0;
    return dot_ab / (@sqrt(na) * @sqrt(nb));
}

fn maxAbsDiff64(a: []const f64, b: []const f64) f64 {
    var m: f64 = 0.0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

fn f32SliceToF64(allocator: Allocator, src: []const f32) ![]f64 {
    const out = try allocator.alloc(f64, src.len);
    for (src, out) |s, *d| d.* = @floatCast(s);
    return out;
}

fn f64SliceToF32(allocator: Allocator, src: []const f64) ![]f32 {
    const out = try allocator.alloc(f32, src.len);
    for (src, out) |s, *d| d.* = @floatCast(s);
    return out;
}

fn checkRc(rc: c_int, label: []const u8) !void {
    if (rc != 0) {
        std.debug.print("CUDA call failed ({s}): rc={d}\n", .{ label, rc });
        return error.CudaError;
    }
}

// =============================================================================
// Parameter Breakdown & Roofline Stats
// =============================================================================

const ParamStats = struct {
    total_params: u64,
    non_embed_params: u64,
    echo_params: u64,
    ltm_total_params: u64,
    ltm_dormant_params: u64,
    loop_params: u64,
    out_extra_params: u64,
    active_fwd_flops_per_tok: f64,
    kv_bytes_per_tok: u64,
};

fn computeParamStats(cfg: OsaiQuartzConfig) ParamStats {
    const v: u64 = @intCast(cfg.vocab_size);
    const dm: u64 = @intCast(cfg.d_mem);
    const ns: u64 = @intCast(cfg.n_scales);
    const dk: u64 = @intCast(cfg.d_k);
    const dv: u64 = @intCast(cfg.d_v);
    const dz: u64 = @intCast(cfg.d_z);
    const d_ode: u64 = @intCast(cfg.d_ode);
    const dp: u64 = @intCast(cfg.d_phase);
    const hep: u64 = @intCast(cfg.h_ep);
    const hlt: u64 = @intCast(cfg.h_lt);
    const g: u64 = @intCast(cfg.ltm_grid);
    const top_m: u64 = @intCast(cfg.ltm_top_m);
    const kmax: u64 = @intCast(cfg.k_max);
    const d_pk_h = dk / (2 * hlt);
    const d_v_lt = dv / hlt;
    const d_eff = dz + dv + dp;
    const d_inp = dz + 2 * dv + dp;

    const embed_p = v * dm;
    const echo_p = ns + ns * dm + dm * 2 * dm + dm + dk * dm + dv * dm + dz * dm;
    const ep_p = hep;
    const ltm_keys = 2 * hlt * g * d_pk_h;
    const ltm_dormant = hlt * g * g * d_v_lt;
    const ltm_p = ltm_keys + ltm_dormant;
    const ode_p = if (d_ode == 0) (dz * d_inp + dz) else (d_ode * d_inp + d_ode + dz * d_ode + dz);
    const loop_p = dk * dz + dk * dz + d_eff + 1 + ode_p + (dz * d_inp + dz) + dz + 1 + 1;
    const out_extra = (if (cfg.tie_embed != 0) @as(u64, 0) else v * dz) + v;
    const total = embed_p + echo_p + ep_p + ltm_p + loop_p + out_extra;
    const non_embed = total - embed_p;

    // Approximate active forward FLOPs per token at steady-state avg seq pos T/2 & K_max ticks.
    const echo_fl: f64 = @floatFromInt(2 * (dm * 2 * dm + dk * dm + dv * dm + dz * dm));
    const per_tick_linear: f64 = @floatFromInt(2 * (dk * dz + dk * dz + ode_p + dz * d_inp + v * dz));
    const per_tick_ep: f64 = @as(f64, @floatFromInt(cfg.max_seq_len)) * @as(f64, @floatFromInt(dk + dv)); // avg causal len T/2 * 2*(dk+dv)
    const per_tick_ltm: f64 = @floatFromInt(hlt * (2 * 2 * g * d_pk_h + 2 * top_m * d_v_lt));
    const active_fwd = echo_fl + @as(f64, @floatFromInt(kmax)) * (per_tick_linear + per_tick_ep + per_tick_ltm);

    // BF16 write-once frozen EpisodicTape (K, V) bytes/token.
    const kv_bytes = 2 * (dk + dv);

    return .{
        .total_params = total,
        .non_embed_params = non_embed,
        .echo_params = echo_p + ep_p,
        .ltm_total_params = ltm_p,
        .ltm_dormant_params = ltm_dormant,
        .loop_params = loop_p,
        .out_extra_params = out_extra,
        .active_fwd_flops_per_tok = active_fwd,
        .kv_bytes_per_tok = kv_bytes,
    };
}

fn initModelWeightsOnGpu(allocator: Allocator, ctx: *OsaiQuartzCtx, cfg: OsaiQuartzConfig, seed: u64) !void {
    var rng = SplitMix64.init(seed);
    const dm: usize = @intCast(cfg.d_mem);
    const ns: usize = @intCast(cfg.n_scales);
    const dk: usize = @intCast(cfg.d_k);
    const dv: usize = @intCast(cfg.d_v);
    const dz: usize = @intCast(cfg.d_z);
    const d_ode: usize = @intCast(cfg.d_ode);
    const dp: usize = @intCast(cfg.d_phase);
    const hep: usize = @intCast(cfg.h_ep);
    const hlt: usize = @intCast(cfg.h_lt);
    const g: usize = @intCast(cfg.ltm_grid);
    const v: usize = @intCast(cfg.vocab_size);
    const d_pk_h = dk / (2 * hlt);
    const d_v_lt = dv / hlt;
    const d_eff = dz + dv + dp;
    const d_inp = dz + 2 * dv + dp;

    const upload = struct {
        fn go(c: *OsaiQuartzCtx, pid: c_int, buf: []const f32) !void {
            try checkRc(osai_quartz_set_param_f32(c, pid, buf.ptr, buf.len), PARAM_NAMES[@intCast(pid)]);
        }
    }.go;

    // 1. Embed
    {
        const b = try allocator.alloc(f32, v * dm);
        defer allocator.free(b);
        normalFillF32(b, &rng, 0.5 / @sqrt(@as(f64, @floatFromInt(dm))));
        try upload(ctx, OQ_PARAM_EMBED, b);
    }
    // 2. logit_lambda
    {
        const b = try allocator.alloc(f32, ns);
        defer allocator.free(b);
        if (ns == 4) {
            const defs = [_]f64{ 0.35, 0.70, 0.90, 0.97 };
            for (defs, 0..) |lam, s| b[s] = @floatCast(logit64(lam));
        } else if (ns == 1) {
            b[0] = @floatCast(logit64(0.70));
        } else {
            const lo = logit64(0.35);
            const hi = logit64(0.97);
            for (0..ns) |s| {
                const frac = @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(ns - 1));
                b[s] = @floatCast(lo + frac * (hi - lo));
            }
        }
        try upload(ctx, OQ_PARAM_LOGIT_LAMBDA, b);
    }
    // 3. scale_mix
    {
        const b = try allocator.alloc(f32, ns * dm);
        defer allocator.free(b);
        const mv: f32 = @floatCast(1.0 / @as(f64, @floatFromInt(ns)));
        @memset(b, mv);
        try upload(ctx, OQ_PARAM_SCALE_MIX, b);
    }
    // 4. w_bind, b_bind, w_k, w_v, w_seed
    {
        const b = try allocator.alloc(f32, dm * 2 * dm);
        defer allocator.free(b);
        xavierFillF32(b, &rng, 2 * dm, dm);
        try upload(ctx, OQ_PARAM_W_BIND, b);
    }
    {
        const b = try allocator.alloc(f32, dm);
        defer allocator.free(b);
        @memset(b, 0);
        try upload(ctx, OQ_PARAM_B_BIND, b);
    }
    {
        const b = try allocator.alloc(f32, dk * dm);
        defer allocator.free(b);
        xavierFillF32(b, &rng, dm, dk);
        try upload(ctx, OQ_PARAM_W_K, b);
    }
    {
        const b = try allocator.alloc(f32, dv * dm);
        defer allocator.free(b);
        xavierFillF32(b, &rng, dm, dv);
        try upload(ctx, OQ_PARAM_W_V, b);
    }
    {
        const b = try allocator.alloc(f32, dz * dm);
        defer allocator.free(b);
        xavierFillF32(b, &rng, dm, dz);
        for (b) |*x| x.* *= 0.5;
        try upload(ctx, OQ_PARAM_W_SEED, b);
    }
    // 5. Episodic log_decay
    {
        const b = try allocator.alloc(f32, hep);
        defer allocator.free(b);
        if (hep == 1) {
            b[0] = @floatCast(@log(0.05));
        } else {
            const lo = @log(0.01);
            const hi = @log(0.25);
            for (0..hep) |h| {
                const frac = @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(hep - 1));
                b[h] = @floatCast(lo + frac * (hi - lo));
            }
        }
        try upload(ctx, OQ_PARAM_LOG_DECAY, b);
    }
    // 6. LTM k1, k2, v_mem
    {
        const k_std = 1.0 / @sqrt(@as(f64, @floatFromInt(d_pk_h)));
        const b1 = try allocator.alloc(f32, hlt * g * d_pk_h);
        defer allocator.free(b1);
        normalFillF32(b1, &rng, k_std);
        try upload(ctx, OQ_PARAM_LTM_K1, b1);

        const b2 = try allocator.alloc(f32, hlt * g * d_pk_h);
        defer allocator.free(b2);
        normalFillF32(b2, &rng, k_std);
        try upload(ctx, OQ_PARAM_LTM_K2, b2);

        const v_std = 0.25 / @sqrt(@as(f64, @floatFromInt(d_v_lt)));
        const bv = try allocator.alloc(f32, hlt * g * g * d_v_lt);
        defer allocator.free(bv);
        normalFillF32(bv, &rng, v_std);
        try upload(ctx, OQ_PARAM_LTM_VMEM, bv);
    }
    // 7. Loop
    {
        const bq = try allocator.alloc(f32, dk * dz);
        defer allocator.free(bq);
        xavierFillF32(bq, &rng, dz, dk);
        try upload(ctx, OQ_PARAM_W_QEP, bq);
        xavierFillF32(bq, &rng, dz, dk);
        try upload(ctx, OQ_PARAM_W_QLT, bq);
    }
    {
        const be = try allocator.alloc(f32, d_eff);
        defer allocator.free(be);
        normalFillF32(be, &rng, 0.25 / @sqrt(@as(f64, @floatFromInt(d_eff))));
        try upload(ctx, OQ_PARAM_W_E, be);
        const b_e = [_]f32{-0.5};
        try upload(ctx, OQ_PARAM_B_E, &b_e);
    }
    if (d_ode == 0) {
        const wc = try allocator.alloc(f32, dz * d_inp);
        defer allocator.free(wc);
        xavierFillF32(wc, &rng, d_inp, dz);
        try upload(ctx, OQ_PARAM_W_C1, wc);
        const bc = try allocator.alloc(f32, dz);
        defer allocator.free(bc);
        @memset(bc, 0);
        try upload(ctx, OQ_PARAM_B_C1, bc);
    } else {
        const wc1 = try allocator.alloc(f32, d_ode * d_inp);
        defer allocator.free(wc1);
        xavierFillF32(wc1, &rng, d_inp, d_ode);
        try upload(ctx, OQ_PARAM_W_C1, wc1);
        const bc1 = try allocator.alloc(f32, d_ode);
        defer allocator.free(bc1);
        @memset(bc1, 0);
        try upload(ctx, OQ_PARAM_B_C1, bc1);

        const wc2 = try allocator.alloc(f32, dz * d_ode);
        defer allocator.free(wc2);
        xavierFillF32(wc2, &rng, d_ode, dz);
        try upload(ctx, OQ_PARAM_W_C2, wc2);
        const bc2 = try allocator.alloc(f32, dz);
        defer allocator.free(bc2);
        @memset(bc2, 0);
        try upload(ctx, OQ_PARAM_B_C2, bc2);
    }
    {
        const wg = try allocator.alloc(f32, dz * d_inp);
        defer allocator.free(wg);
        xavierFillF32(wg, &rng, d_inp, dz);
        try upload(ctx, OQ_PARAM_W_G, wg);
        const bg = try allocator.alloc(f32, dz);
        defer allocator.free(bg);
        @memset(bg, -0.25);
        try upload(ctx, OQ_PARAM_B_G, bg);
    }
    {
        const wp = try allocator.alloc(f32, dz);
        defer allocator.free(wp);
        normalFillF32(wp, &rng, 0.2 / @sqrt(@as(f64, @floatFromInt(dz))));
        try upload(ctx, OQ_PARAM_W_POP, wp);
        const lg = [_]f32{@floatCast(@log(2.0))};
        try upload(ctx, OQ_PARAM_LOG_GAMMA, &lg);
        const bp = [_]f32{0.0};
        try upload(ctx, OQ_PARAM_B_POP, &bp);
    }
    if (cfg.tie_embed == 0) {
        const wo = try allocator.alloc(f32, v * dz);
        defer allocator.free(wo);
        xavierFillF32(wo, &rng, dz, v);
        try upload(ctx, OQ_PARAM_W_OUT, wo);
    }
    {
        const bo = try allocator.alloc(f32, v);
        defer allocator.free(bo);
        @memset(bo, 0);
        try upload(ctx, OQ_PARAM_B_OUT, bo);
    }
    try checkRc(osai_quartz_sync(ctx), "init_sync");
}

// =============================================================================
// Self-Contained Pure-Zig FP64 Quartz v0.1/v0.2 Reference (for --parity-check)
// =============================================================================

const RefQuartz = struct {
    allocator: Allocator,
    cfg: OsaiQuartzConfig,
    p: [OQ_PARAM_COUNT][]f64,
    g: [OQ_PARAM_COUNT][]f64,

    fn initFromGpu(allocator: Allocator, ctx: *OsaiQuartzCtx, cfg: OsaiQuartzConfig) !RefQuartz {
        var p: [OQ_PARAM_COUNT][]f64 = undefined;
        var g: [OQ_PARAM_COUNT][]f64 = undefined;
        for (0..OQ_PARAM_COUNT) |id| {
            var n: usize = 0;
            try checkRc(osai_quartz_param_len(ctx, @intCast(id), &n), "param_len");
            p[id] = try allocator.alloc(f64, n);
            g[id] = try allocator.alloc(f64, n);
            @memset(g[id], 0);
            if (n > 0) {
                const tmp = try allocator.alloc(f32, n);
                defer allocator.free(tmp);
                try checkRc(osai_quartz_get_param_f32(ctx, @intCast(id), tmp.ptr, n), "get_param");
                for (tmp, p[id]) |s, *d| d.* = @floatCast(s);
            }
        }
        return .{ .allocator = allocator, .cfg = cfg, .p = p, .g = g };
    }

    fn deinit(self: *RefQuartz) void {
        for (0..OQ_PARAM_COUNT) |id| {
            self.allocator.free(self.p[id]);
            self.allocator.free(self.g[id]);
        }
    }

    fn matVec(w: []const f64, b: ?[]const f64, x: []const f64, y: []f64) void {
        const out_d = y.len;
        const in_d = x.len;
        for (0..out_d) |r| {
            var acc: f64 = if (b) |bias| bias[r] else 0.0;
            const row = w[r * in_d .. (r + 1) * in_d];
            for (row, x) |wv, xv| acc += wv * xv;
            y[r] = acc;
        }
    }

    fn matVecBwd(w: []const f64, x: []const f64, dy: []const f64, dw: []f64, db: ?[]f64, dx: []f64) void {
        const out_d = dy.len;
        const in_d = x.len;
        for (0..out_d) |r| {
            const dyv = dy[r];
            if (db) |bias| bias[r] += dyv;
            const off = r * in_d;
            for (0..in_d) |c| {
                dw[off + c] += dyv * x[c];
                dx[c] += dyv * w[off + c];
            }
        }
    }

    fn rmsNormFwd(x: []const f64, out: []f64, eps: f64) f64 {
        var sq: f64 = 0.0;
        for (x) |v| sq += v * v;
        const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + eps);
        for (x, out) |v, *o| o.* = v * inv;
        return inv;
    }

    fn rmsNormBwd(x: []const f64, inv: f64, dout: []const f64, dx: []f64) void {
        var dval: f64 = 0.0;
        for (dout, x) |dov, xv| dval += dov * xv;
        const scale = (inv * inv * inv * dval) / @as(f64, @floatFromInt(x.len));
        for (x, dout, dx) |xv, dov, *dxv| dxv.* += dov * inv - xv * scale;
    }

    fn refSoftmax(src: []const f64, dst: []f64) f64 {
        var mx = src[0];
        for (src[1..]) |v| if (v > mx) {
            mx = v;
        };
        var sum: f64 = 0.0;
        for (src, dst) |v, *o| {
            const e = @exp(v - mx);
            o.* = e;
            sum += e;
        }
        const inv = 1.0 / sum;
        for (dst) |*o| o.* *= inv;
        return mx + @log(sum);
    }

    fn betterPair(va: f64, ia: usize, vb: f64, ib: usize) bool {
        return (va > vb) or (va == vb and ia < ib);
    }

    fn selectTopK(scores: []const f64, out_idx: []usize, out_val: []f64) void {
        const k = out_idx.len;
        var filled: usize = 0;
        for (scores, 0..) |val, idx| {
            if (filled == k and !betterPair(val, idx, out_val[k - 1], out_idx[k - 1])) continue;
            var pos = if (filled == k) k - 1 else filled;
            if (filled < k) filled += 1;
            while (pos > 0 and betterPair(val, idx, out_val[pos - 1], out_idx[pos - 1])) {
                out_val[pos] = out_val[pos - 1];
                out_idx[pos] = out_idx[pos - 1];
                pos -= 1;
            }
            out_val[pos] = val;
            out_idx[pos] = idx;
        }
    }

    const ForwardMetrics = struct {
        loss: f64,
        ce_loss: f64,
        mean_ticks: f64,
        mean_effort: f64,
        mean_settle: f64,
        accuracy: f64,
        active: usize,
        z_next_k: []f64,
        logits_0_0: []f64,
        effort_k: []f64,
        settle_k: []f64,
        hazard_k: []f64,
    };

    fn forwardBackward(self: *RefQuartz, inputs: []const u32, targets: []const u32, B: usize, T: usize) !ForwardMetrics {
        const a = self.allocator;
        const c = self.cfg;
        const V: usize = @intCast(c.vocab_size);
        const dm: usize = @intCast(c.d_mem);
        const ns: usize = @intCast(c.n_scales);
        const dk: usize = @intCast(c.d_k);
        const dv: usize = @intCast(c.d_v);
        const dz: usize = @intCast(c.d_z);
        const d_ode: usize = @intCast(c.d_ode);
        const dp: usize = @intCast(c.d_phase);
        const hep: usize = @intCast(c.h_ep);
        const hlt: usize = @intCast(c.h_lt);
        const g_sz: usize = @intCast(c.ltm_grid);
        const top_m: usize = @intCast(c.ltm_top_m);
        const cand_w: usize = @min(g_sz, if (c.ltm_cand_w > 0) @as(usize, @intCast(c.ltm_cand_w)) else if (top_m >= 8) top_m else 4);
        const kmax: usize = @intCast(c.k_max);
        const d_k_h = dk / hep;
        const d_v_h = dv / hep;
        const d_pk_h = dk / (2 * hlt);
        const d_v_lt = dv / hlt;
        const d_inp = dz + 2 * dv + dp;
        const BT = B * T;
        const rms_eps: f64 = c.rms_eps;
        const settle_eps: f64 = c.settle_eps;
        const w_out = if (c.tie_embed != 0) self.p[OQ_PARAM_EMBED] else self.p[OQ_PARAM_W_OUT];
        const dw_out = if (c.tie_embed != 0) self.g[OQ_PARAM_EMBED] else self.g[OQ_PARAM_W_OUT];

        for (0..OQ_PARAM_COUNT) |id| @memset(self.g[id], 0);

        // EchoBinder fwd
        const s_all = try a.alloc(f64, BT * ns * dm);
        defer a.free(s_all);
        const bind_in = try a.alloc(f64, BT * 2 * dm);
        defer a.free(bind_in);
        const u_all = try a.alloc(f64, BT * dm);
        defer a.free(u_all);
        const tape_k = try a.alloc(f64, BT * dk);
        defer a.free(tape_k);
        const tape_v = try a.alloc(f64, BT * dv);
        defer a.free(tape_v);
        const z0 = try a.alloc(f64, BT * dz);
        defer a.free(z0);
        const lambdas = try a.alloc(f64, ns);
        defer a.free(lambdas);
        for (0..ns) |s| lambdas[s] = sigmoid64(self.p[OQ_PARAM_LOGIT_LAMBDA][s]);

        for (0..B) |b| {
            for (0..T) |t| {
                const bt = b * T + t;
                const tok: usize = inputs[bt];
                const e_t = self.p[OQ_PARAM_EMBED][tok * dm .. (tok + 1) * dm];
                const bi = bind_in[bt * 2 * dm .. (bt + 1) * 2 * dm];
                @memcpy(bi[0..dm], e_t);
                @memset(bi[dm .. 2 * dm], 0);
                for (0..ns) |s| {
                    const lam = lambdas[s];
                    for (0..dm) |d| {
                        const prev = if (t == 0) 0.0 else s_all[(bt - 1) * ns * dm + s * dm + d];
                        const val = lam * prev + (1.0 - lam) * e_t[d];
                        s_all[bt * ns * dm + s * dm + d] = val;
                        bi[dm + d] += self.p[OQ_PARAM_SCALE_MIX][s * dm + d] * val;
                    }
                }
                const u_t = u_all[bt * dm .. (bt + 1) * dm];
                matVec(self.p[OQ_PARAM_W_BIND], self.p[OQ_PARAM_B_BIND], bi, u_t);
                for (u_t) |*x| x.* = std.math.tanh(x.*);
                matVec(self.p[OQ_PARAM_W_K], null, u_t, tape_k[bt * dk .. (bt + 1) * dk]);
                matVec(self.p[OQ_PARAM_W_V], null, u_t, tape_v[bt * dv .. (bt + 1) * dv]);
                matVec(self.p[OQ_PARAM_W_SEED], null, u_t, z0[bt * dz .. (bt + 1) * dz]);
            }
        }

        // Per-tick caches
        const z_in_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(z_in_a);
        const z_hat_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(z_hat_a);
        const inv_rms_z_a = try a.alloc(f64, kmax * BT);
        defer a.free(inv_rms_z_a);
        const q_ep_a = try a.alloc(f64, kmax * BT * dk);
        defer a.free(q_ep_a);
        const ep_w_a = try a.alloc(f64, kmax * B * hep * T * T);
        defer a.free(ep_w_a);
        @memset(ep_w_a, 0);
        const r_ep_a = try a.alloc(f64, kmax * BT * dv);
        defer a.free(r_ep_a);
        const eff_a = try a.alloc(f64, kmax * BT);
        const q_lt_a = try a.alloc(f64, kmax * BT * dk);
        defer a.free(q_lt_a);
        const ltm_i_a = try a.alloc(usize, kmax * BT * hlt * top_m);
        defer a.free(ltm_i_a);
        const ltm_j_a = try a.alloc(usize, kmax * BT * hlt * top_m);
        defer a.free(ltm_j_a);
        const ltm_sl_a = try a.alloc(usize, kmax * BT * hlt * top_m);
        defer a.free(ltm_sl_a);
        const ltm_w_a = try a.alloc(f64, kmax * BT * hlt * top_m);
        defer a.free(ltm_w_a);
        const r_lt_raw_a = try a.alloc(f64, kmax * BT * dv);
        defer a.free(r_lt_raw_a);
        const inp_a = try a.alloc(f64, kmax * BT * d_inp);
        defer a.free(inp_a);
        const ode_hpre_a = try a.alloc(f64, if (d_ode > 0) kmax * BT * d_ode else 1);
        defer a.free(ode_hpre_a);
        const ode_h_a = try a.alloc(f64, if (d_ode > 0) kmax * BT * d_ode else 1);
        defer a.free(ode_h_a);
        const cand_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(cand_a);
        const gate_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(gate_a);
        const dz_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(dz_a);
        const z_next_a = try a.alloc(f64, kmax * BT * dz);
        const dzn_a = try a.alloc(f64, kmax * BT);
        defer a.free(dzn_a);
        const zn_a = try a.alloc(f64, kmax * BT);
        defer a.free(zn_a);
        const settle_a = try a.alloc(f64, kmax * BT);
        const hazard_a = try a.alloc(f64, kmax * BT);
        const surv_a = try a.alloc(f64, kmax * BT);
        defer a.free(surv_a);
        const ppop_a = try a.alloc(f64, kmax * BT);
        defer a.free(ppop_a);
        const z_out_hat_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(z_out_hat_a);
        const inv_rms_out_a = try a.alloc(f64, kmax * BT);
        defer a.free(inv_rms_out_a);
        const probs_a = try a.alloc(f64, kmax * BT * V);
        defer a.free(probs_a);
        const ce_a = try a.alloc(f64, kmax * BT);
        defer a.free(ce_a);
        const logits_0_0 = try a.alloc(f64, V);
        @memset(logits_0_0, 0);

        const phi = try a.alloc(f64, dp);
        defer a.free(phi);
        const s1 = try a.alloc(f64, g_sz);
        defer a.free(s1);
        const s2 = try a.alloc(f64, g_sz);
        defer a.free(s2);
        const t1_i = try a.alloc(usize, cand_w);
        defer a.free(t1_i);
        const t1_v = try a.alloc(f64, cand_w);
        defer a.free(t1_v);
        const t2_i = try a.alloc(usize, cand_w);
        defer a.free(t2_i);
        const t2_v = try a.alloc(f64, cand_w);
        defer a.free(t2_v);
        const p_sc = try a.alloc(f64, top_m);
        defer a.free(p_sc);
        const logits_tmp = try a.alloc(f64, V);
        defer a.free(logits_tmp);
        const ep_sc = try a.alloc(f64, T);
        defer a.free(ep_sc);

        const inv_sqrt_dkh = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k_h)));
        const inv_sqrt_dpkh = 1.0 / @sqrt(@as(f64, @floatFromInt(d_pk_h)));
        const gamma = @exp(self.p[OQ_PARAM_LOG_GAMMA][0]);

        for (0..kmax) |k| {
            fillClockPhase64(k, kmax, phi);
            for (0..B) |b| {
                for (0..T) |t| {
                    const bt = b * T + t;
                    const kbt = k * BT + bt;
                    const z_in = z_in_a[kbt * dz .. (kbt + 1) * dz];
                    if (k == 0) {
                        @memcpy(z_in, z0[bt * dz .. (bt + 1) * dz]);
                    } else {
                        @memcpy(z_in, z_next_a[((k - 1) * BT + bt) * dz .. ((k - 1) * BT + bt + 1) * dz]);
                    }
                    const zh = z_hat_a[kbt * dz .. (kbt + 1) * dz];
                    inv_rms_z_a[kbt] = rmsNormFwd(z_in, zh, rms_eps);

                    const qep = q_ep_a[kbt * dk .. (kbt + 1) * dk];
                    matVec(self.p[OQ_PARAM_W_QEP], null, zh, qep);
                    const rep = r_ep_a[kbt * dv .. (kbt + 1) * dv];
                    @memset(rep, 0);
                    for (0..hep) |h| {
                        const dec = @exp(self.p[OQ_PARAM_LOG_DECAY][h]);
                        const qh = qep[h * d_k_h .. (h + 1) * d_k_h];
                        for (0..t + 1) |j| {
                            const kh = tape_k[(b * T + j) * dk + h * d_k_h .. (b * T + j) * dk + (h + 1) * d_k_h];
                            var dv_qk: f64 = 0.0;
                            for (qh, kh) |qv, kv| dv_qk += qv * kv;
                            ep_sc[j] = dv_qk * inv_sqrt_dkh - dec * @as(f64, @floatFromInt(t - j));
                        }
                        const w_row = ep_w_a[(((k * B + b) * hep + h) * T + t) * T .. (((k * B + b) * hep + h) * T + t) * T + t + 1];
                        _ = refSoftmax(ep_sc[0 .. t + 1], w_row);
                        for (0..t + 1) |j| {
                            const vh = tape_v[(b * T + j) * dv + h * d_v_h .. (b * T + j) * dv + (h + 1) * d_v_h];
                            for (0..d_v_h) |d| rep[h * d_v_h + d] += w_row[j] * vh[d];
                        }
                    }

                    // effort
                    var eff_logit = self.p[OQ_PARAM_B_E][0];
                    for (0..dz) |d| eff_logit += self.p[OQ_PARAM_W_E][d] * zh[d];
                    for (0..dv) |d| eff_logit += self.p[OQ_PARAM_W_E][dz + d] * rep[d];
                    for (0..dp) |d| eff_logit += self.p[OQ_PARAM_W_E][dz + dv + d] * phi[d];
                    const eff = sigmoid64(eff_logit);
                    eff_a[kbt] = eff;

                    // LTM sparse read
                    const qlt = q_lt_a[kbt * dk .. (kbt + 1) * dk];
                    matVec(self.p[OQ_PARAM_W_QLT], null, zh, qlt);
                    const rlt = r_lt_raw_a[kbt * dv .. (kbt + 1) * dv];
                    @memset(rlt, 0);
                    for (0..hlt) |h| {
                        const q1 = qlt[h * 2 * d_pk_h .. h * 2 * d_pk_h + d_pk_h];
                        const q2 = qlt[h * 2 * d_pk_h + d_pk_h .. (h + 1) * 2 * d_pk_h];
                        const k1h = self.p[OQ_PARAM_LTM_K1][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const k2h = self.p[OQ_PARAM_LTM_K2][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        for (0..g_sz) |i| {
                            var d1: f64 = 0.0;
                            var d2: f64 = 0.0;
                            for (0..d_pk_h) |d| {
                                d1 += k1h[i * d_pk_h + d] * q1[d];
                                d2 += k2h[i * d_pk_h + d] * q2[d];
                            }
                            s1[i] = d1 * inv_sqrt_dpkh;
                            s2[i] = d2 * inv_sqrt_dpkh;
                        }
                        selectTopK(s1, t1_i, t1_v);
                        selectTopK(s2, t2_i, t2_v);
                        const mb = (kbt * hlt + h) * top_m;
                        var filled: usize = 0;
                        for (0..cand_w) |ca| {
                            for (0..cand_w) |cb| {
                                const ii = t1_i[ca];
                                const jj = t2_i[cb];
                                const sl = ii * g_sz + jj;
                                const sc = t1_v[ca] + t2_v[cb];
                                if (filled == top_m and !betterPair(sc, sl, p_sc[top_m - 1], ltm_sl_a[mb + top_m - 1])) continue;
                                var pos = if (filled == top_m) top_m - 1 else filled;
                                if (filled < top_m) filled += 1;
                                while (pos > 0 and betterPair(sc, sl, p_sc[pos - 1], ltm_sl_a[mb + pos - 1])) {
                                    p_sc[pos] = p_sc[pos - 1];
                                    ltm_sl_a[mb + pos] = ltm_sl_a[mb + pos - 1];
                                    ltm_i_a[mb + pos] = ltm_i_a[mb + pos - 1];
                                    ltm_j_a[mb + pos] = ltm_j_a[mb + pos - 1];
                                    pos -= 1;
                                }
                                p_sc[pos] = sc;
                                ltm_sl_a[mb + pos] = sl;
                                ltm_i_a[mb + pos] = ii;
                                ltm_j_a[mb + pos] = jj;
                            }
                        }
                        _ = refSoftmax(p_sc, ltm_w_a[mb .. mb + top_m]);
                        const vh = self.p[OQ_PARAM_LTM_VMEM][h * g_sz * g_sz * d_v_lt .. (h + 1) * g_sz * g_sz * d_v_lt];
                        for (0..top_m) |m| {
                            const sl = ltm_sl_a[mb + m];
                            const wm = ltm_w_a[mb + m];
                            for (0..d_v_lt) |d| rlt[h * d_v_lt + d] += wm * vh[sl * d_v_lt + d];
                        }
                    }

                    // Pack inp
                    const inp = inp_a[kbt * d_inp .. (kbt + 1) * d_inp];
                    @memcpy(inp[0..dz], zh);
                    @memcpy(inp[dz .. dz + dv], rep);
                    for (0..dv) |d| inp[dz + dv + d] = eff * rlt[d];
                    @memcpy(inp[dz + 2 * dv .. d_inp], phi);

                    // ODE
                    const cand = cand_a[kbt * dz .. (kbt + 1) * dz];
                    if (d_ode == 0) {
                        matVec(self.p[OQ_PARAM_W_C1], self.p[OQ_PARAM_B_C1], inp, cand);
                    } else {
                        const hp = ode_hpre_a[kbt * d_ode .. (kbt + 1) * d_ode];
                        const hh = ode_h_a[kbt * d_ode .. (kbt + 1) * d_ode];
                        matVec(self.p[OQ_PARAM_W_C1], self.p[OQ_PARAM_B_C1], inp, hp);
                        for (hp, hh) |x, *o| o.* = silu64(x);
                        matVec(self.p[OQ_PARAM_W_C2], self.p[OQ_PARAM_B_C2], hh, cand);
                    }
                    const gate = gate_a[kbt * dz .. (kbt + 1) * dz];
                    matVec(self.p[OQ_PARAM_W_G], self.p[OQ_PARAM_B_G], inp, gate);
                    const dzv = dz_a[kbt * dz .. (kbt + 1) * dz];
                    const zn = z_next_a[kbt * dz .. (kbt + 1) * dz];
                    var dz_sq: f64 = 0.0;
                    var z_sq: f64 = 0.0;
                    var pop_dot = self.p[OQ_PARAM_B_POP][0];
                    for (0..dz) |d| {
                        const cv = std.math.tanh(cand[d]);
                        const gv = sigmoid64(gate[d]);
                        const dv_i = gv * (cv - z_in[d]);
                        const zv_n = z_in[d] + dv_i;
                        cand[d] = cv;
                        gate[d] = gv;
                        dzv[d] = dv_i;
                        zn[d] = zv_n;
                        dz_sq += dv_i * dv_i;
                        z_sq += z_in[d] * z_in[d];
                        pop_dot += self.p[OQ_PARAM_W_POP][d] * zv_n;
                    }
                    dzn_a[kbt] = @sqrt(dz_sq);
                    zn_a[kbt] = @sqrt(z_sq);
                    settle_a[kbt] = dzn_a[kbt] / (zn_a[kbt] + settle_eps);
                    hazard_a[kbt] = sigmoid64(pop_dot - gamma * settle_a[kbt]);

                    // Output head
                    const zoh = z_out_hat_a[kbt * dz .. (kbt + 1) * dz];
                    inv_rms_out_a[kbt] = rmsNormFwd(zn, zoh, rms_eps);
                    matVec(w_out, self.p[OQ_PARAM_B_OUT], zoh, logits_tmp);
                    if (k == 0 and bt == 0) @memcpy(logits_0_0, logits_tmp);
                    const pr = probs_a[kbt * V .. (kbt + 1) * V];
                    const lse = refSoftmax(logits_tmp, pr);
                    const tgt = targets[bt];
                    ce_a[kbt] = if (tgt != IGNORE_TARGET) (lse - logits_tmp[tgt]) else 0.0;
                }
            }
        }

        // Survival + loss
        var active: usize = 0;
        var sum_loss: f64 = 0.0;
        var sum_ce: f64 = 0.0;
        var sum_tk: f64 = 0.0;
        var sum_ef: f64 = 0.0;
        var sum_st: f64 = 0.0;
        var correct: usize = 0;
        const d_h_a = try a.alloc(f64, kmax * BT);
        defer a.free(d_h_a);
        const d_ef_loss_a = try a.alloc(f64, kmax * BT);
        defer a.free(d_ef_loss_a);
        @memset(d_h_a, 0);
        @memset(d_ef_loss_a, 0);

        for (0..BT) |bt| {
            var s: f64 = 1.0;
            for (0..kmax) |k| {
                const kbt = k * BT + bt;
                surv_a[kbt] = s;
                if (k + 1 < kmax) {
                    ppop_a[kbt] = s * hazard_a[kbt];
                    s *= (1.0 - hazard_a[kbt]);
                } else {
                    ppop_a[kbt] = s;
                }
            }
            const tgt = targets[bt];
            if (tgt == IGNORE_TARGET) continue;
            active += 1;
            var pop_k = kmax - 1;
            var popped = false;
            for (0..kmax) |k| {
                const kbt = k * BT + bt;
                sum_ce += ppop_a[kbt] * ce_a[kbt];
                sum_tk += ppop_a[kbt] * @as(f64, @floatFromInt(k + 1));
                sum_ef += surv_a[kbt] * eff_a[kbt];
                sum_st += ppop_a[kbt] * settle_a[kbt];
                sum_loss += ppop_a[kbt] * (ce_a[kbt] + @as(f64, c.beta_tick) * @as(f64, @floatFromInt(k + 1))) + @as(f64, c.beta_effort) * surv_a[kbt] * eff_a[kbt];
                if (!popped) {
                    const s_next = if (k + 1 < kmax) surv_a[(k + 1) * BT + bt] else 0.0;
                    if (1.0 - s_next >= c.pop_threshold) {
                        pop_k = k;
                        popped = true;
                    }
                }
            }
            const pp = probs_a[(pop_k * BT + bt) * V .. (pop_k * BT + bt + 1) * V];
            var best_v: usize = 0;
            var best_p = pp[0];
            for (pp[1..], 1..) |pv, vi| if (pv > best_p) {
                best_p = pv;
                best_v = vi;
            };
            if (best_v == tgt) correct += 1;
        }

        const loss_scale: f64 = if (active > 0) 1.0 / @as(f64, @floatFromInt(active)) else 0.0;
        const d_tk = try a.alloc(f64, BT * dk);
        defer a.free(d_tk);
        const d_tv = try a.alloc(f64, BT * dv);
        defer a.free(d_tv);
        const d_z_carry = try a.alloc(f64, BT * dz);
        defer a.free(d_z_carry);
        @memset(d_tk, 0);
        @memset(d_tv, 0);
        @memset(d_z_carry, 0);

        const d_p_k = try a.alloc(f64, kmax);
        defer a.free(d_p_k);
        const d_s_k = try a.alloc(f64, kmax);
        defer a.free(d_s_k);
        for (0..BT) |bt| {
            if (targets[bt] == IGNORE_TARGET) continue;
            for (0..kmax) |k| {
                const kbt = k * BT + bt;
                d_p_k[k] = loss_scale * (ce_a[kbt] + @as(f64, c.beta_tick) * @as(f64, @floatFromInt(k + 1)));
                d_s_k[k] = loss_scale * @as(f64, c.beta_effort) * eff_a[kbt];
                d_ef_loss_a[kbt] = loss_scale * @as(f64, c.beta_effort) * surv_a[kbt];
            }
            var d_sc = d_p_k[kmax - 1] + d_s_k[kmax - 1];
            d_h_a[(kmax - 1) * BT + bt] = 0.0;
            var k = kmax - 1;
            while (k > 0) {
                k -= 1;
                const kbt = k * BT + bt;
                d_h_a[kbt] = (d_p_k[k] - d_sc) * surv_a[kbt];
                d_sc = d_s_k[k] + d_p_k[k] * hazard_a[kbt] + d_sc * (1.0 - hazard_a[kbt]);
            }
        }

        // Backward through ticks
        const d_logits = try a.alloc(f64, V);
        defer a.free(d_logits);
        const d_zoh = try a.alloc(f64, dz);
        defer a.free(d_zoh);
        const d_cpre = try a.alloc(f64, dz);
        defer a.free(d_cpre);
        const d_gpre = try a.alloc(f64, dz);
        defer a.free(d_gpre);
        const d_inp_v = try a.alloc(f64, d_inp);
        defer a.free(d_inp_v);
        const d_h_v = try a.alloc(f64, if (d_ode > 0) d_ode else 1);
        defer a.free(d_h_v);
        const d_hpre_v = try a.alloc(f64, if (d_ode > 0) d_ode else 1);
        defer a.free(d_hpre_v);
        const d_zh = try a.alloc(f64, dz);
        defer a.free(d_zh);
        const d_rep = try a.alloc(f64, dv);
        defer a.free(d_rep);
        const d_rlt_raw = try a.alloc(f64, dv);
        defer a.free(d_rlt_raw);
        const d_qlt = try a.alloc(f64, dk);
        defer a.free(d_qlt);
        const d_qep = try a.alloc(f64, dk);
        defer a.free(d_qep);
        const d_zi = try a.alloc(f64, dz);
        defer a.free(d_zi);
        const d_dz_v = try a.alloc(f64, dz);
        defer a.free(d_dz_v);

        var kk = kmax;
        while (kk > 0) {
            kk -= 1;
            fillClockPhase64(kk, kmax, phi);
            for (0..B) |b| {
                for (0..T) |t| {
                    const bt = b * T + t;
                    const kbt = kk * BT + bt;
                    const dzc = d_z_carry[bt * dz .. (bt + 1) * dz];
                    const tgt = targets[bt];
                    if (tgt != IGNORE_TARGET) {
                        const d_ce = loss_scale * ppop_a[kbt];
                        const pr = probs_a[kbt * V .. (kbt + 1) * V];
                        for (0..V) |vi| {
                            const ind: f64 = if (vi == tgt) 1.0 else 0.0;
                            d_logits[vi] = d_ce * (pr[vi] - ind);
                        }
                        @memset(d_zoh, 0);
                        matVecBwd(w_out, z_out_hat_a[kbt * dz .. (kbt + 1) * dz], d_logits, dw_out, self.g[OQ_PARAM_B_OUT], d_zoh);
                        rmsNormBwd(z_next_a[kbt * dz .. (kbt + 1) * dz], inv_rms_out_a[kbt], d_zoh, dzc);
                    }

                    // ODE + fire bwd
                    const hz = hazard_a[kbt];
                    const d_pl = d_h_a[kbt] * hz * (1.0 - hz);
                    const zn = z_next_a[kbt * dz .. (kbt + 1) * dz];
                    for (0..dz) |d| {
                        self.g[OQ_PARAM_W_POP][d] += d_pl * zn[d];
                        dzc[d] += d_pl * self.p[OQ_PARAM_W_POP][d];
                    }
                    self.g[OQ_PARAM_LOG_GAMMA][0] += d_pl * (-gamma * settle_a[kbt]);
                    self.g[OQ_PARAM_B_POP][0] += d_pl;
                    const d_set = -gamma * d_pl;
                    const denom = zn_a[kbt] + settle_eps;
                    const sc_dz = if (d_set != 0 and dzn_a[kbt] > 0) d_set / (denom * dzn_a[kbt]) else 0.0;
                    const sc_z = if (d_set != 0 and zn_a[kbt] > 0) -d_set * settle_a[kbt] / (denom * zn_a[kbt]) else 0.0;
                    const zi = z_in_a[kbt * dz .. (kbt + 1) * dz];
                    const cc = cand_a[kbt * dz .. (kbt + 1) * dz];
                    const gg = gate_a[kbt * dz .. (kbt + 1) * dz];
                    const dzv = dz_a[kbt * dz .. (kbt + 1) * dz];
                    for (0..dz) |d| {
                        d_dz_v[d] = dzc[d] + sc_dz * dzv[d];
                        d_zi[d] = dzc[d] + sc_z * zi[d] - d_dz_v[d] * gg[d];
                        d_cpre[d] = d_dz_v[d] * gg[d] * (1.0 - cc[d] * cc[d]);
                        d_gpre[d] = d_dz_v[d] * (cc[d] - zi[d]) * gg[d] * (1.0 - gg[d]);
                    }
                    const inp = inp_a[kbt * d_inp .. (kbt + 1) * d_inp];
                    @memset(d_inp_v, 0);
                    matVecBwd(self.p[OQ_PARAM_W_G], inp, d_gpre, self.g[OQ_PARAM_W_G], self.g[OQ_PARAM_B_G], d_inp_v);
                    if (d_ode == 0) {
                        matVecBwd(self.p[OQ_PARAM_W_C1], inp, d_cpre, self.g[OQ_PARAM_W_C1], self.g[OQ_PARAM_B_C1], d_inp_v);
                    } else {
                        const hh = ode_h_a[kbt * d_ode .. (kbt + 1) * d_ode];
                        const hp = ode_hpre_a[kbt * d_ode .. (kbt + 1) * d_ode];
                        @memset(d_h_v, 0);
                        matVecBwd(self.p[OQ_PARAM_W_C2], hh, d_cpre, self.g[OQ_PARAM_W_C2], self.g[OQ_PARAM_B_C2], d_h_v);
                        for (0..d_ode) |d| {
                            const s = sigmoid64(hp[d]);
                            d_hpre_v[d] = d_h_v[d] * s * (1.0 + hp[d] * (1.0 - s));
                        }
                        matVecBwd(self.p[OQ_PARAM_W_C1], inp, d_hpre_v, self.g[OQ_PARAM_W_C1], self.g[OQ_PARAM_B_C1], d_inp_v);
                    }

                    @memcpy(d_zh, d_inp_v[0..dz]);
                    @memcpy(d_rep, d_inp_v[dz .. dz + dv]);
                    const eff = eff_a[kbt];
                    const rlt = r_lt_raw_a[kbt * dv .. (kbt + 1) * dv];
                    var d_effort = d_ef_loss_a[kbt];
                    for (0..dv) |d| {
                        const dr = d_inp_v[dz + dv + d];
                        d_effort += dr * rlt[d];
                        d_rlt_raw[d] = eff * dr;
                    }

                    // LTM bwd
                    const qlt = q_lt_a[kbt * dk .. (kbt + 1) * dk];
                    @memset(d_qlt, 0);
                    for (0..hlt) |h| {
                        const mb = (kbt * hlt + h) * top_m;
                        const vh = self.p[OQ_PARAM_LTM_VMEM][h * g_sz * g_sz * d_v_lt .. (h + 1) * g_sz * g_sz * d_v_lt];
                        const dvh = self.g[OQ_PARAM_LTM_VMEM][h * g_sz * g_sz * d_v_lt .. (h + 1) * g_sz * g_sz * d_v_lt];
                        const k1h = self.p[OQ_PARAM_LTM_K1][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const k2h = self.p[OQ_PARAM_LTM_K2][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const dk1h = self.g[OQ_PARAM_LTM_K1][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const dk2h = self.g[OQ_PARAM_LTM_K2][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const q1 = qlt[h * 2 * d_pk_h .. h * 2 * d_pk_h + d_pk_h];
                        const q2 = qlt[h * 2 * d_pk_h + d_pk_h .. (h + 1) * 2 * d_pk_h];
                        const dq1 = d_qlt[h * 2 * d_pk_h .. h * 2 * d_pk_h + d_pk_h];
                        const dq2 = d_qlt[h * 2 * d_pk_h + d_pk_h .. (h + 1) * 2 * d_pk_h];
                        var dot_wdw: f64 = 0.0;
                        for (0..top_m) |m| {
                            const sl = ltm_sl_a[mb + m];
                            var dw: f64 = 0.0;
                            for (0..d_v_lt) |d| dw += d_rlt_raw[h * d_v_lt + d] * vh[sl * d_v_lt + d];
                            dot_wdw += ltm_w_a[mb + m] * dw;
                        }
                        for (0..top_m) |m| {
                            const sl = ltm_sl_a[mb + m];
                            const wm = ltm_w_a[mb + m];
                            var dw: f64 = 0.0;
                            for (0..d_v_lt) |d| {
                                dvh[sl * d_v_lt + d] += wm * d_rlt_raw[h * d_v_lt + d];
                                dw += d_rlt_raw[h * d_v_lt + d] * vh[sl * d_v_lt + d];
                            }
                            const scaled = wm * (dw - dot_wdw) * inv_sqrt_dpkh;
                            const ii = ltm_i_a[mb + m];
                            const jj = ltm_j_a[mb + m];
                            for (0..d_pk_h) |d| {
                                dq1[d] += scaled * k1h[ii * d_pk_h + d];
                                dk1h[ii * d_pk_h + d] += scaled * q1[d];
                                dq2[d] += scaled * k2h[jj * d_pk_h + d];
                                dk2h[jj * d_pk_h + d] += scaled * q2[d];
                            }
                        }
                    }
                    const zh = z_hat_a[kbt * dz .. (kbt + 1) * dz];
                    matVecBwd(self.p[OQ_PARAM_W_QLT], zh, d_qlt, self.g[OQ_PARAM_W_QLT], null, d_zh);

                    // Effort bwd
                    const d_el = d_effort * eff * (1.0 - eff);
                    self.g[OQ_PARAM_B_E][0] += d_el;
                    const rep = r_ep_a[kbt * dv .. (kbt + 1) * dv];
                    for (0..dz) |d| {
                        self.g[OQ_PARAM_W_E][d] += d_el * zh[d];
                        d_zh[d] += d_el * self.p[OQ_PARAM_W_E][d];
                    }
                    for (0..dv) |d| {
                        self.g[OQ_PARAM_W_E][dz + d] += d_el * rep[d];
                        d_rep[d] += d_el * self.p[OQ_PARAM_W_E][dz + d];
                    }
                    for (0..dp) |d| self.g[OQ_PARAM_W_E][dz + dv + d] += d_el * phi[d];

                    // Episodic bwd
                    const qep = q_ep_a[kbt * dk .. (kbt + 1) * dk];
                    @memset(d_qep, 0);
                    for (0..hep) |h| {
                        const dec = @exp(self.p[OQ_PARAM_LOG_DECAY][h]);
                        const w_row = ep_w_a[(((kk * B + b) * hep + h) * T + t) * T .. (((kk * B + b) * hep + h) * T + t) * T + t + 1];
                        var dot_wdw: f64 = 0.0;
                        for (0..t + 1) |j| {
                            const vh = tape_v[(b * T + j) * dv + h * d_v_h .. (b * T + j) * dv + (h + 1) * d_v_h];
                            var dw: f64 = 0.0;
                            for (0..d_v_h) |d| dw += d_rep[h * d_v_h + d] * vh[d];
                            dot_wdw += w_row[j] * dw;
                        }
                        var d_dec: f64 = 0.0;
                        for (0..t + 1) |j| {
                            const wj = w_row[j];
                            const vh = tape_v[(b * T + j) * dv + h * d_v_h .. (b * T + j) * dv + (h + 1) * d_v_h];
                            const dvh = d_tv[(b * T + j) * dv + h * d_v_h .. (b * T + j) * dv + (h + 1) * d_v_h];
                            var dw: f64 = 0.0;
                            for (0..d_v_h) |d| {
                                dvh[d] += wj * d_rep[h * d_v_h + d];
                                dw += d_rep[h * d_v_h + d] * vh[d];
                            }
                            const d_sc = wj * (dw - dot_wdw);
                            const sc = d_sc * inv_sqrt_dkh;
                            const kh = tape_k[(b * T + j) * dk + h * d_k_h .. (b * T + j) * dk + (h + 1) * d_k_h];
                            const dkh = d_tk[(b * T + j) * dk + h * d_k_h .. (b * T + j) * dk + (h + 1) * d_k_h];
                            for (0..d_k_h) |d| {
                                d_qep[h * d_k_h + d] += sc * kh[d];
                                dkh[d] += sc * qep[h * d_k_h + d];
                            }
                            d_dec -= d_sc * @as(f64, @floatFromInt(t - j));
                        }
                        self.g[OQ_PARAM_LOG_DECAY][h] += d_dec * dec;
                    }
                    matVecBwd(self.p[OQ_PARAM_W_QEP], zh, d_qep, self.g[OQ_PARAM_W_QEP], null, d_zh);
                    rmsNormBwd(zi, inv_rms_z_a[kbt], d_zh, d_zi);
                    @memcpy(dzc, d_zi);
                }
            }
        }

        // EchoBinder bwd
        const ds_carry = try a.alloc(f64, ns * dm);
        defer a.free(ds_carry);
        const d_lam = try a.alloc(f64, ns);
        defer a.free(d_lam);
        const d_u = try a.alloc(f64, dm);
        defer a.free(d_u);
        const d_bi = try a.alloc(f64, 2 * dm);
        defer a.free(d_bi);
        @memset(d_lam, 0);

        for (0..B) |b| {
            @memset(ds_carry, 0);
            var t = T;
            while (t > 0) {
                t -= 1;
                const bt = b * T + t;
                const tok: usize = inputs[bt];
                const e_t = self.p[OQ_PARAM_EMBED][tok * dm .. (tok + 1) * dm];
                const u_t = u_all[bt * dm .. (bt + 1) * dm];
                @memset(d_u, 0);
                matVecBwd(self.p[OQ_PARAM_W_K], u_t, d_tk[bt * dk .. (bt + 1) * dk], self.g[OQ_PARAM_W_K], null, d_u);
                matVecBwd(self.p[OQ_PARAM_W_V], u_t, d_tv[bt * dv .. (bt + 1) * dv], self.g[OQ_PARAM_W_V], null, d_u);
                matVecBwd(self.p[OQ_PARAM_W_SEED], u_t, d_z_carry[bt * dz .. (bt + 1) * dz], self.g[OQ_PARAM_W_SEED], null, d_u);
                for (0..dm) |d| d_u[d] *= (1.0 - u_t[d] * u_t[d]);
                @memset(d_bi, 0);
                matVecBwd(self.p[OQ_PARAM_W_BIND], bind_in[bt * 2 * dm .. (bt + 1) * 2 * dm], d_u, self.g[OQ_PARAM_W_BIND], self.g[OQ_PARAM_B_BIND], d_bi);
                const de = d_bi[0..dm];
                const dc = d_bi[dm .. 2 * dm];
                for (0..ns) |s| {
                    const lam = lambdas[s];
                    for (0..dm) |d| {
                        const sv = s_all[bt * ns * dm + s * dm + d];
                        const sp = if (t == 0) 0.0 else s_all[(bt - 1) * ns * dm + s * dm + d];
                        self.g[OQ_PARAM_SCALE_MIX][s * dm + d] += dc[d] * sv;
                        const ds_tot = ds_carry[s * dm + d] + dc[d] * self.p[OQ_PARAM_SCALE_MIX][s * dm + d];
                        d_lam[s] += ds_tot * (sp - e_t[d]);
                        de[d] += ds_tot * (1.0 - lam);
                        ds_carry[s * dm + d] = ds_tot * lam;
                    }
                }
                for (0..dm) |d| self.g[OQ_PARAM_EMBED][tok * dm + d] += de[d];
            }
        }
        for (0..ns) |s| self.g[OQ_PARAM_LOGIT_LAMBDA][s] += d_lam[s] * lambdas[s] * (1.0 - lambdas[s]);

        const inv_n = if (active > 0) 1.0 / @as(f64, @floatFromInt(active)) else 0.0;
        return .{
            .loss = sum_loss * inv_n,
            .ce_loss = sum_ce * inv_n,
            .mean_ticks = sum_tk * inv_n,
            .mean_effort = sum_ef * inv_n,
            .mean_settle = sum_st * inv_n,
            .accuracy = @as(f64, @floatFromInt(correct)) * inv_n,
            .active = active,
            .z_next_k = z_next_a,
            .logits_0_0 = logits_0_0,
            .effort_k = eff_a,
            .settle_k = settle_a,
            .hazard_k = hazard_a,
        };
    }
};

// =============================================================================
// Comprehensive Parity Suite (--parity-check)
// =============================================================================

fn runOneKernelLinearParity(allocator: Allocator, ctx: *OsaiQuartzCtx, prec: c_int, label: []const u8, M: usize, N: usize, K: usize) !void {
    var rng = SplitMix64.init(0xA1B2_C3D4_E5F6_0001 +% @as(u64, M) * 31 +% @as(u64, K) * 17);
    const x_f = try allocator.alloc(f32, M * K);
    defer allocator.free(x_f);
    const w_f = try allocator.alloc(f32, N * K);
    defer allocator.free(w_f);
    const b_f = try allocator.alloc(f32, N);
    defer allocator.free(b_f);
    const dy_f = try allocator.alloc(f32, M * N);
    defer allocator.free(dy_f);
    normalFillF32(x_f, &rng, 0.5);
    normalFillF32(w_f, &rng, 0.25);
    normalFillF32(b_f, &rng, 0.1);
    normalFillF32(dy_f, &rng, 0.3);

    const d_x_f = osai_quartz_dev_alloc(M * K * 4) orelse return error.Oom;
    defer osai_quartz_dev_free(d_x_f);
    const d_w_f = osai_quartz_dev_alloc(N * K * 4) orelse return error.Oom;
    defer osai_quartz_dev_free(d_w_f);
    const d_b = osai_quartz_dev_alloc(N * 4) orelse return error.Oom;
    defer osai_quartz_dev_free(d_b);
    const d_dy_f = osai_quartz_dev_alloc(M * N * 4) orelse return error.Oom;
    defer osai_quartz_dev_free(d_dy_f);
    const d_x_b = osai_quartz_dev_alloc(M * K * 2) orelse return error.Oom;
    defer osai_quartz_dev_free(d_x_b);
    const d_w_b = osai_quartz_dev_alloc(N * K * 2) orelse return error.Oom;
    defer osai_quartz_dev_free(d_w_b);
    const d_y_b = osai_quartz_dev_alloc(M * N * 2) orelse return error.Oom;
    defer osai_quartz_dev_free(d_y_b);
    const d_dy_b = osai_quartz_dev_alloc(M * N * 2) orelse return error.Oom;
    defer osai_quartz_dev_free(d_dy_b);
    const d_dx_b = osai_quartz_dev_alloc(M * K * 2) orelse return error.Oom;
    defer osai_quartz_dev_free(d_dx_b);
    const d_dw_f = osai_quartz_dev_alloc(N * K * 4) orelse return error.Oom;
    defer osai_quartz_dev_free(d_dw_f);
    const d_db_f = osai_quartz_dev_alloc(N * 4) orelse return error.Oom;
    defer osai_quartz_dev_free(d_db_f);
    const d_tmp_f = osai_quartz_dev_alloc(@max(M * N, M * K) * 4) orelse return error.Oom;
    defer osai_quartz_dev_free(d_tmp_f);

    try checkRc(osai_quartz_h2d(d_x_f, x_f.ptr, x_f.len * 4), "h2d x");
    try checkRc(osai_quartz_h2d(d_w_f, w_f.ptr, w_f.len * 4), "h2d w");
    try checkRc(osai_quartz_h2d(d_b, b_f.ptr, b_f.len * 4), "h2d b");
    try checkRc(osai_quartz_h2d(d_dy_f, dy_f.ptr, dy_f.len * 4), "h2d dy");
    try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_x_f)), d_x_b, x_f.len), "cvt x");
    try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_w_f)), d_w_b, w_f.len), "cvt w");
    try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_dy_f)), d_dy_b, dy_f.len), "cvt dy");
    try checkRc(osai_quartz_linear_fwd(ctx, @intCast(M), @intCast(N), @intCast(K), d_x_b, d_w_b, @ptrCast(@alignCast(d_b)), d_y_b, prec), "lin_fwd");
    try checkRc(osai_quartz_linear_bwd_dx(ctx, @intCast(M), @intCast(N), @intCast(K), d_dy_b, d_w_b, d_dx_b, 0, prec), "lin_dx");
    try checkRc(osai_quartz_linear_bwd_dw(ctx, @intCast(M), @intCast(N), @intCast(K), d_dy_b, d_x_b, @ptrCast(@alignCast(d_dw_f)), @ptrCast(@alignCast(d_db_f)), prec), "lin_dw");
    try checkRc(osai_quartz_sync(ctx), "lin_sync");

    const y_gpu_f = try allocator.alloc(f32, M * N);
    defer allocator.free(y_gpu_f);
    const dx_gpu_f = try allocator.alloc(f32, M * K);
    defer allocator.free(dx_gpu_f);
    const dw_gpu_f = try allocator.alloc(f32, N * K);
    defer allocator.free(dw_gpu_f);
    const db_gpu_f = try allocator.alloc(f32, N);
    defer allocator.free(db_gpu_f);

    try checkRc(osai_quartz_bf16_to_f32(ctx, d_y_b, @ptrCast(@alignCast(d_tmp_f)), M * N), "y_f32");
    try checkRc(osai_quartz_sync(ctx), "sync");
    try checkRc(osai_quartz_d2h(y_gpu_f.ptr, d_tmp_f, y_gpu_f.len * 4), "d2h y");
    try checkRc(osai_quartz_bf16_to_f32(ctx, d_dx_b, @ptrCast(@alignCast(d_tmp_f)), M * K), "dx_f32");
    try checkRc(osai_quartz_sync(ctx), "sync");
    try checkRc(osai_quartz_d2h(dx_gpu_f.ptr, d_tmp_f, dx_gpu_f.len * 4), "d2h dx");
    try checkRc(osai_quartz_d2h(dw_gpu_f.ptr, d_dw_f, dw_gpu_f.len * 4), "d2h dw");
    try checkRc(osai_quartz_d2h(db_gpu_f.ptr, d_db_f, db_gpu_f.len * 4), "d2h db");

    const y_ref = try allocator.alloc(f64, M * N);
    defer allocator.free(y_ref);
    const dx_ref = try allocator.alloc(f64, M * K);
    defer allocator.free(dx_ref);
    const dw_ref = try allocator.alloc(f64, N * K);
    defer allocator.free(dw_ref);
    const db_ref = try allocator.alloc(f64, N);
    defer allocator.free(db_ref);
    @memset(dx_ref, 0);
    @memset(dw_ref, 0);
    @memset(db_ref, 0);
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f64 = b_f[n];
            for (0..K) |k| acc += @as(f64, x_f[m * K + k]) * @as(f64, w_f[n * K + k]);
            y_ref[m * N + n] = acc;
            const dyv: f64 = dy_f[m * N + n];
            db_ref[n] += dyv;
            for (0..K) |k| {
                dx_ref[m * K + k] += dyv * @as(f64, w_f[n * K + k]);
                dw_ref[n * K + k] += dyv * @as(f64, x_f[m * K + k]);
            }
        }
    }

    const yg = try f32SliceToF64(allocator, y_gpu_f);
    defer allocator.free(yg);
    const dxg = try f32SliceToF64(allocator, dx_gpu_f);
    defer allocator.free(dxg);
    const dwg = try f32SliceToF64(allocator, dw_gpu_f);
    defer allocator.free(dwg);
    const dbg = try f32SliceToF64(allocator, db_gpu_f);
    defer allocator.free(dbg);

    const min_cos: f64 = if (prec == PREC_BF16) 0.999 else 0.99;
    const cy = cosineSim64(yg, y_ref);
    const cdx = cosineSim64(dxg, dx_ref);
    const cdw = cosineSim64(dwg, dw_ref);
    const cdb = cosineSim64(dbg, db_ref);
    const ok = (cy >= min_cos and cdx >= min_cos and cdw >= min_cos and cdb >= min_cos);
    std.debug.print("  [LINEAR {s} {d}x{d}x{d}] cos(Y)={d:.6} cos(dX)={d:.6} cos(dW)={d:.6} cos(dB)={d:.6} => {s}\n", .{ label, M, N, K, cy, cdx, cdw, cdb, if (ok) "PASS" else "FAIL" });
    if (!ok) return error.ParityFailed;
}

const ParityPolicy = struct {
    min_cos_cont: f64,
    min_cos_ltm_boundary: f64,
    loss_tol: f64,
    check_zero_leak_vs_ref: bool,
    note: []const u8,
};

fn isLtmBoundaryParam(id: usize) bool {
    return id == OQ_PARAM_LTM_K1 or
        id == OQ_PARAM_LTM_K2 or
        id == OQ_PARAM_LTM_VMEM or
        id == OQ_PARAM_W_QLT;
}

fn runEndToEndParity(allocator: Allocator, label: []const u8, cfg: OsaiQuartzConfig, inputs: []const u32, targets: []const u32, policy: ParityPolicy) !void {
    const B: usize = @intCast(cfg.max_batch);
    const T: usize = @intCast(cfg.max_seq_len);
    const BT = B * T;

    var cerr: c_int = 0;
    const ctx = osai_quartz_create(&cfg, &cerr) orelse {
        std.debug.print("create failed err={d}\n", .{cerr});
        return error.CreateFailed;
    };
    defer osai_quartz_destroy(ctx);
    try initModelWeightsOnGpu(allocator, ctx, cfg, 0x5155_4152_545A_3032);

    var ref = try RefQuartz.initFromGpu(allocator, ctx, cfg);
    defer ref.deinit();
    const ref_m = try ref.forwardBackward(inputs, targets, B, T);
    defer {
        allocator.free(ref_m.z_next_k);
        allocator.free(ref_m.logits_0_0);
        allocator.free(ref_m.effort_k);
        allocator.free(ref_m.settle_k);
        allocator.free(ref_m.hazard_k);
    }

    try checkRc(osai_quartz_zero_grad(ctx), "zero_grad");
    try checkRc(osai_quartz_upload_batch(ctx, inputs.ptr, targets.ptr, @intCast(B), @intCast(T)), "upload");
    try checkRc(osai_quartz_forward(ctx, @intCast(B), @intCast(T), 1), "forward");
    var gm: OsaiQuartzMetrics = undefined;
    try checkRc(osai_quartz_get_metrics(ctx, &gm), "get_metrics");
    try checkRc(osai_quartz_backward(ctx, @intCast(B), @intCast(T), 0.0), "backward");
    try checkRc(osai_quartz_sync(ctx), "sync");

    const loss_diff = @abs(gm.loss - ref_m.loss);
    const ce_diff = @abs(gm.ce_loss - ref_m.ce_loss);
    const tk_diff = @abs(gm.mean_ticks - ref_m.mean_ticks);
    const ef_diff = @abs(gm.mean_effort - ref_m.mean_effort);
    std.debug.print("[E2E {s}] loss gpu={d:.6} ref={d:.6} diff={d:.6} | ce diff={d:.6} | ticks diff={d:.6} | eff diff={d:.6}\n", .{ label, gm.loss, ref_m.loss, loss_diff, ce_diff, tk_diff, ef_diff });
    const loss_tol: f64 = policy.loss_tol;
    if (loss_diff > loss_tol or ce_diff > loss_tol) {
        std.debug.print("  FAIL: loss/ce diff exceeded tol={d:.4}\n", .{loss_tol});
        return error.ParityFailed;
    }

    // Check every parameter gradient cosine similarity.
    var failures: usize = 0;
    var min_cont_seen: f64 = 1.0;
    var min_bnd_seen: f64 = 1.0;
    var min_cont_name: []const u8 = "-";
    var min_bnd_name: []const u8 = "-";
    var leaked_rows: usize = 0;
    for (0..OQ_PARAM_COUNT) |id| {
        const n = ref.g[id].len;
        if (n == 0) continue;
        const gf32 = try allocator.alloc(f32, n);
        defer allocator.free(gf32);
        try checkRc(osai_quartz_get_grad_f32(ctx, @intCast(id), gf32.ptr, n), "get_grad");
        const gf64 = try f32SliceToF64(allocator, gf32);
        defer allocator.free(gf64);

        var ref_norm: f64 = 0.0;
        var gpu_norm: f64 = 0.0;
        for (ref.g[id], gf64) |rv, gv| {
            ref_norm += rv * rv;
            gpu_norm += gv * gv;
        }
        ref_norm = @sqrt(ref_norm);
        gpu_norm = @sqrt(gpu_norm);

        // Verify sparse LTM gradient locality: zero rows in ref must stay zero on GPU!
        if (id == OQ_PARAM_LTM_VMEM and policy.check_zero_leak_vs_ref) {
            const d_v_lt: usize = @intCast(@divExact(cfg.d_v, cfg.h_lt));
            const n_rows = n / d_v_lt;
            var leaked: usize = 0;
            for (0..n_rows) |r| {
                var rn: f64 = 0.0;
                var gn: f64 = 0.0;
                for (0..d_v_lt) |d| {
                    rn += @abs(ref.g[id][r * d_v_lt + d]);
                    gn += @abs(gf64[r * d_v_lt + d]);
                }
                if (rn == 0.0 and gn > 0.0) leaked += 1;
            }
            leaked_rows = leaked;
            if (leaked > 0) {
                std.debug.print("  FAIL: LTM sparse grad leaked into {d} untouched rows!\n", .{leaked});
                failures += 1;
            }
        }

        if (ref_norm < 1e-10 and gpu_norm < 1e-8) continue;
        const cos = cosineSim64(gf64, ref.g[id]);
        const is_bnd = isLtmBoundaryParam(id);
        const min_cos = if (is_bnd) policy.min_cos_ltm_boundary else policy.min_cos_cont;
        if (is_bnd) {
            if (cos < min_bnd_seen) {
                min_bnd_seen = cos;
                min_bnd_name = PARAM_NAMES[id];
            }
        } else {
            if (cos < min_cont_seen) {
                min_cont_seen = cos;
                min_cont_name = PARAM_NAMES[id];
            }
        }
        // Small scalar parameters (like log_gamma, b_pop, log_decay) are checked by sign/magnitude too.
        const pass = if (n <= 4 and ref_norm > 0 and gpu_norm > 0)
            (cos >= min_cos or (cos >= 0.90 and @abs(gpu_norm - ref_norm) / @max(ref_norm, 1e-6) < 0.25))
        else
            (cos >= min_cos);
        if (!pass) {
            std.debug.print("  FAIL [{s}] cos={d:.6} (min={d:.3}) ||gpu||={d:.6} ||ref||={d:.6}\n", .{ PARAM_NAMES[id], cos, min_cos, gpu_norm, ref_norm });
            failures += 1;
        }
    }
    if (failures > 0) return error.ParityFailed;
    std.debug.print("  ALL {d} param grads PASS | min_cont={d:.6} ({s} >= {d:.3}) min_ltm_bnd={d:.6} ({s} >= {d:.3}) leaked_rows={d} [{s}]\n", .{ OQ_PARAM_COUNT, min_cont_seen, min_cont_name, policy.min_cos_cont, min_bnd_seen, min_bnd_name, policy.min_cos_ltm_boundary, leaked_rows, policy.note });

    // Streaming 1-token FSM parity check on batch 0 (comparing inferStepTrace vs batched forward).
    const kmax: usize = @intCast(cfg.k_max);
    const dz: usize = @intCast(cfg.d_z);
    const V: usize = @intCast(cfg.vocab_size);
    const gpu_zn = try allocator.alloc(f32, kmax * BT * dz);
    defer allocator.free(gpu_zn);
    const gpu_eff = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(gpu_eff);
    const gpu_set = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(gpu_set);
    const gpu_haz = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(gpu_haz);
    try checkRc(osai_quartz_get_last_tick_stats(ctx, gpu_zn.ptr, gpu_eff.ptr, gpu_set.ptr, gpu_haz.ptr, null, null, @intCast(BT)), "tick_stats");

    try checkRc(osai_quartz_infer_reset(ctx), "infer_reset");
    const tr_z = try allocator.alloc(f32, kmax * dz);
    defer allocator.free(tr_z);
    const tr_ef = try allocator.alloc(f32, kmax);
    defer allocator.free(tr_ef);
    const tr_st = try allocator.alloc(f32, kmax);
    defer allocator.free(tr_st);
    const tr_hz = try allocator.alloc(f32, kmax);
    defer allocator.free(tr_hz);
    const tr_lg = try allocator.alloc(f32, kmax * V);
    defer allocator.free(tr_lg);

    const check_t = @min(T, 6);
    var max_z_diff: f64 = 0.0;
    var max_hz_diff: f64 = 0.0;
    for (0..check_t) |t| {
        try checkRc(osai_quartz_infer_step_trace(ctx, inputs[t], @intCast(kmax), tr_z.ptr, tr_ef.ptr, tr_st.ptr, tr_hz.ptr, tr_lg.ptr), "infer_trace");
        for (0..kmax) |k| {
            const hz_d = @abs(@as(f64, tr_hz[k]) - @as(f64, gpu_haz[k * BT + t]));
            if (hz_d > max_hz_diff) max_hz_diff = hz_d;
            for (0..dz) |d| {
                const zd = @abs(@as(f64, tr_z[k * dz + d]) - @as(f64, gpu_zn[(k * BT + t) * dz + d]));
                if (zd > max_z_diff) max_z_diff = zd;
            }
        }
    }
    std.debug.print("  [FSM infer_step_trace vs batched] max_z_diff={d:.6} max_hz_diff={d:.6} => {s}\n", .{ max_z_diff, max_hz_diff, if (max_z_diff < 0.25 and max_hz_diff < 0.1) "PASS" else "FAIL" });
    if (max_z_diff >= 0.25 or max_hz_diff >= 0.1) return error.ParityFailed;
}

fn runUnitKernelParity(allocator: Allocator, ctx: *OsaiQuartzCtx) !void {
    var rng = SplitMix64.init(0xCAFE_BABE_1234_5678);

    // A. Echo forward/backward parity
    {
        const B: usize = 2;
        const T: usize = 16;
        const ns: usize = 4;
        const dm: usize = 16;
        const BT = B * T;
        const e_f = try allocator.alloc(f32, BT * dm);
        defer allocator.free(e_f);
        const lam_f = [_]f32{ -0.6, 0.85, 2.2, 3.5 };
        const mix_f = try allocator.alloc(f32, ns * dm);
        defer allocator.free(mix_f);
        const dbin_f = try allocator.alloc(f32, BT * 2 * dm);
        defer allocator.free(dbin_f);
        normalFillF32(e_f, &rng, 0.4);
        normalFillF32(mix_f, &rng, 0.3);
        normalFillF32(dbin_f, &rng, 0.3);

        const d_ef = osai_quartz_dev_alloc(e_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_ef);
        const d_eb = osai_quartz_dev_alloc(e_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_eb);
        const d_lam = osai_quartz_dev_alloc(ns * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_lam);
        const d_mix = osai_quartz_dev_alloc(mix_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_mix);
        const d_s = osai_quartz_dev_alloc(BT * ns * dm * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_s);
        const d_bin = osai_quartz_dev_alloc(BT * 2 * dm * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_bin);
        const d_dbinf = osai_quartz_dev_alloc(dbin_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dbinf);
        const d_dbinb = osai_quartz_dev_alloc(dbin_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dbinb);
        const d_de = osai_quartz_dev_alloc(e_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_de);
        const d_dlam = osai_quartz_dev_alloc(ns * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dlam);
        const d_dmix = osai_quartz_dev_alloc(mix_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dmix);
        const d_tmp = osai_quartz_dev_alloc(dbin_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_tmp);

        try checkRc(osai_quartz_h2d(d_ef, e_f.ptr, e_f.len * 4), "echo e");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_ef)), d_eb, e_f.len), "echo cvt e");
        try checkRc(osai_quartz_h2d(d_lam, &lam_f, ns * 4), "echo lam");
        try checkRc(osai_quartz_h2d(d_mix, mix_f.ptr, mix_f.len * 4), "echo mix");
        try checkRc(osai_quartz_h2d(d_dbinf, dbin_f.ptr, dbin_f.len * 4), "echo dbin");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_dbinf)), d_dbinb, dbin_f.len), "echo cvt dbin");
        try checkRc(osai_quartz_echo_fwd(ctx, @intCast(B), @intCast(T), @intCast(ns), @intCast(dm), d_eb, @ptrCast(@alignCast(d_lam)), @ptrCast(@alignCast(d_mix)), @ptrCast(@alignCast(d_s)), d_bin), "echo_fwd");
        try checkRc(osai_quartz_echo_bwd(ctx, @intCast(B), @intCast(T), @intCast(ns), @intCast(dm), d_eb, @ptrCast(@alignCast(d_lam)), @ptrCast(@alignCast(d_mix)), @ptrCast(@alignCast(d_s)), d_dbinb, @ptrCast(@alignCast(d_de)), @ptrCast(@alignCast(d_dlam)), @ptrCast(@alignCast(d_dmix))), "echo_bwd");
        try checkRc(osai_quartz_bf16_to_f32(ctx, d_bin, @ptrCast(@alignCast(d_tmp)), dbin_f.len), "echo bin_f32");
        try checkRc(osai_quartz_sync(ctx), "echo sync");

        const g_bin_f = try allocator.alloc(f32, dbin_f.len);
        defer allocator.free(g_bin_f);
        const g_de_f = try allocator.alloc(f32, e_f.len);
        defer allocator.free(g_de_f);
        const g_dlam_f = try allocator.alloc(f32, ns);
        defer allocator.free(g_dlam_f);
        const g_dmix_f = try allocator.alloc(f32, mix_f.len);
        defer allocator.free(g_dmix_f);
        try checkRc(osai_quartz_d2h(g_bin_f.ptr, d_tmp, g_bin_f.len * 4), "d2h bin");
        try checkRc(osai_quartz_d2h(g_de_f.ptr, d_de, g_de_f.len * 4), "d2h de");
        try checkRc(osai_quartz_d2h(g_dlam_f.ptr, d_dlam, ns * 4), "d2h dlam");
        try checkRc(osai_quartz_d2h(g_dmix_f.ptr, d_dmix, g_dmix_f.len * 4), "d2h dmix");

        const r_bin = try allocator.alloc(f64, dbin_f.len);
        defer allocator.free(r_bin);
        const r_s = try allocator.alloc(f64, BT * ns * dm);
        defer allocator.free(r_s);
        const r_de = try allocator.alloc(f64, e_f.len);
        defer allocator.free(r_de);
        const r_dlam = try allocator.alloc(f64, ns);
        defer allocator.free(r_dlam);
        @memset(r_dlam, 0);
        const r_dmix = try allocator.alloc(f64, mix_f.len);
        defer allocator.free(r_dmix);
        @memset(r_dmix, 0);
        var lams: [4]f64 = undefined;
        for (0..ns) |s| lams[s] = sigmoid64(lam_f[s]);
        for (0..B) |b| {
            for (0..T) |t| {
                const bt = b * T + t;
                for (0..dm) |d| {
                    const et: f64 = e_f[bt * dm + d];
                    var ct: f64 = 0.0;
                    for (0..ns) |s| {
                        const prev = if (t == 0) 0.0 else r_s[(bt - 1) * ns * dm + s * dm + d];
                        const sv = lams[s] * prev + (1.0 - lams[s]) * et;
                        r_s[bt * ns * dm + s * dm + d] = sv;
                        ct += @as(f64, mix_f[s * dm + d]) * sv;
                    }
                    r_bin[bt * 2 * dm + d] = et;
                    r_bin[bt * 2 * dm + dm + d] = ct;
                }
            }
            var ds = try allocator.alloc(f64, ns * dm);
            defer allocator.free(ds);
            @memset(ds, 0);
            var t = T;
            while (t > 0) {
                t -= 1;
                const bt = b * T + t;
                for (0..dm) |d| {
                    var de: f64 = dbin_f[bt * 2 * dm + d];
                    const dc: f64 = dbin_f[bt * 2 * dm + dm + d];
                    const et: f64 = e_f[bt * dm + d];
                    for (0..ns) |s| {
                        const sv = r_s[bt * ns * dm + s * dm + d];
                        const sp = if (t == 0) 0.0 else r_s[(bt - 1) * ns * dm + s * dm + d];
                        r_dmix[s * dm + d] += dc * sv;
                        const dt = ds[s * dm + d] + dc * @as(f64, mix_f[s * dm + d]);
                        r_dlam[s] += dt * (sp - et);
                        de += dt * (1.0 - lams[s]);
                        ds[s * dm + d] = dt * lams[s];
                    }
                    r_de[bt * dm + d] = de;
                }
            }
        }
        for (0..ns) |s| r_dlam[s] *= lams[s] * (1.0 - lams[s]);
        const gb = try f32SliceToF64(allocator, g_bin_f);
        defer allocator.free(gb);
        const gde = try f32SliceToF64(allocator, g_de_f);
        defer allocator.free(gde);
        const gdlam = try f32SliceToF64(allocator, g_dlam_f);
        defer allocator.free(gdlam);
        const gdmix = try f32SliceToF64(allocator, g_dmix_f);
        defer allocator.free(gdmix);
        const c1 = cosineSim64(gb, r_bin);
        const c2 = cosineSim64(gde, r_de);
        const c3 = cosineSim64(gdlam, r_dlam);
        const c4 = cosineSim64(gdmix, r_dmix);
        const ok = (c1 >= 0.9999 and c2 >= 0.9999 and c3 >= 0.9999 and c4 >= 0.9999);
        std.debug.print("  [UNIT ECHO] cos(out)={d:.6} cos(de)={d:.6} cos(dlam)={d:.6} cos(dmix)={d:.6} => {s}\n", .{ c1, c2, c3, c4, if (ok) "PASS" else "FAIL" });
        if (!ok) return error.ParityFailed;
    }

    // B. Multi-head Episodic Read forward/backward parity (H_ep=4, Dh=64)
    {
        const B: usize = 2;
        const T: usize = 32;
        const H: usize = 4;
        const Dh: usize = 64;
        const D = H * Dh;
        const BT = B * T;
        const q_f = try allocator.alloc(f32, BT * D);
        defer allocator.free(q_f);
        const k_f = try allocator.alloc(f32, BT * D);
        defer allocator.free(k_f);
        const v_f = try allocator.alloc(f32, BT * D);
        defer allocator.free(v_f);
        const do_f = try allocator.alloc(f32, BT * D);
        defer allocator.free(do_f);
        const ld_f = [_]f32{ -4.6, -3.5, -2.4, -1.4 };
        normalFillF32(q_f, &rng, 0.5);
        normalFillF32(k_f, &rng, 0.5);
        normalFillF32(v_f, &rng, 0.5);
        normalFillF32(do_f, &rng, 0.3);

        const d_tmp = osai_quartz_dev_alloc(BT * D * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_tmp);
        const d_qb = osai_quartz_dev_alloc(BT * D * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_qb);
        const d_kb = osai_quartz_dev_alloc(BT * D * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_kb);
        const d_vb = osai_quartz_dev_alloc(BT * D * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_vb);
        const d_dob = osai_quartz_dev_alloc(BT * D * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dob);
        const d_ob = osai_quartz_dev_alloc(BT * D * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_ob);
        const d_dqb = osai_quartz_dev_alloc(BT * D * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dqb);
        const d_dkf = osai_quartz_dev_alloc(BT * D * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dkf);
        const d_dvf = osai_quartz_dev_alloc(BT * D * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dvf);
        const d_lse = osai_quartz_dev_alloc(BT * H * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_lse);
        const d_ld = osai_quartz_dev_alloc(H * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_ld);
        const d_dld = osai_quartz_dev_alloc(H * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dld);

        try checkRc(osai_quartz_h2d(d_tmp, q_f.ptr, q_f.len * 4), "ep q");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_qb, q_f.len), "cvt q");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, k_f.ptr, k_f.len * 4), "ep k");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_kb, k_f.len), "cvt k");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, v_f.ptr, v_f.len * 4), "ep v");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_vb, v_f.len), "cvt v");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, do_f.ptr, do_f.len * 4), "ep do");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_dob, do_f.len), "cvt do");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_ld, &ld_f, H * 4), "ep ld");
        try checkRc(osai_quartz_episodic_read_fwd(ctx, @intCast(B), @intCast(T), @intCast(H), @intCast(Dh), @intCast(Dh), d_qb, d_kb, d_vb, @ptrCast(@alignCast(d_ld)), d_ob, @ptrCast(@alignCast(d_lse))), "ep_fwd");
        try checkRc(osai_quartz_episodic_read_bwd(ctx, @intCast(B), @intCast(T), @intCast(H), @intCast(Dh), @intCast(Dh), d_qb, d_kb, d_vb, @ptrCast(@alignCast(d_ld)), d_ob, @ptrCast(@alignCast(d_lse)), d_dob, d_dqb, @ptrCast(@alignCast(d_dkf)), @ptrCast(@alignCast(d_dvf)), @ptrCast(@alignCast(d_dld))), "ep_bwd");
        try checkRc(osai_quartz_sync(ctx), "sync");

        const g_o_f = try allocator.alloc(f32, BT * D);
        defer allocator.free(g_o_f);
        const g_dq_f = try allocator.alloc(f32, BT * D);
        defer allocator.free(g_dq_f);
        const g_dk_f = try allocator.alloc(f32, BT * D);
        defer allocator.free(g_dk_f);
        const g_dv_f = try allocator.alloc(f32, BT * D);
        defer allocator.free(g_dv_f);
        const g_dld_f = try allocator.alloc(f32, H);
        defer allocator.free(g_dld_f);
        try checkRc(osai_quartz_bf16_to_f32(ctx, d_ob, @ptrCast(@alignCast(d_tmp)), BT * D), "o f32");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_d2h(g_o_f.ptr, d_tmp, g_o_f.len * 4), "d2h o");
        try checkRc(osai_quartz_bf16_to_f32(ctx, d_dqb, @ptrCast(@alignCast(d_tmp)), BT * D), "dq f32");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_d2h(g_dq_f.ptr, d_tmp, g_dq_f.len * 4), "d2h dq");
        try checkRc(osai_quartz_d2h(g_dk_f.ptr, d_dkf, g_dk_f.len * 4), "d2h dk");
        try checkRc(osai_quartz_d2h(g_dv_f.ptr, d_dvf, g_dv_f.len * 4), "d2h dv");
        try checkRc(osai_quartz_d2h(g_dld_f.ptr, d_dld, H * 4), "d2h dld");

        const r_o = try allocator.alloc(f64, BT * D);
        defer allocator.free(r_o);
        @memset(r_o, 0);
        const r_dq = try allocator.alloc(f64, BT * D);
        defer allocator.free(r_dq);
        @memset(r_dq, 0);
        const r_dk = try allocator.alloc(f64, BT * D);
        defer allocator.free(r_dk);
        @memset(r_dk, 0);
        const r_dv = try allocator.alloc(f64, BT * D);
        defer allocator.free(r_dv);
        @memset(r_dv, 0);
        var r_dld = [_]f64{0} ** 4;
        var sc: [32]f64 = undefined;
        var wt: [32]f64 = undefined;
        const inv_sd = 1.0 / @sqrt(@as(f64, @floatFromInt(Dh)));
        for (0..B) |b| {
            for (0..H) |h| {
                const dec = @exp(@as(f64, ld_f[h]));
                for (0..T) |t| {
                    const bt = b * T + t;
                    for (0..t + 1) |j| {
                        var dot_v: f64 = 0.0;
                        for (0..Dh) |d| dot_v += @as(f64, q_f[bt * D + h * Dh + d]) * @as(f64, k_f[(b * T + j) * D + h * Dh + d]);
                        sc[j] = dot_v * inv_sd - dec * @as(f64, @floatFromInt(t - j));
                    }
                    _ = RefQuartz.refSoftmax(sc[0 .. t + 1], wt[0 .. t + 1]);
                    var dot_wdw: f64 = 0.0;
                    for (0..t + 1) |j| {
                        var dw: f64 = 0.0;
                        for (0..Dh) |d| {
                            const vv: f64 = v_f[(b * T + j) * D + h * Dh + d];
                            r_o[bt * D + h * Dh + d] += wt[j] * vv;
                            dw += @as(f64, do_f[bt * D + h * Dh + d]) * vv;
                        }
                        dot_wdw += wt[j] * dw;
                    }
                    var d_dec: f64 = 0.0;
                    for (0..t + 1) |j| {
                        var dw: f64 = 0.0;
                        for (0..Dh) |d| {
                            const dov: f64 = do_f[bt * D + h * Dh + d];
                            r_dv[(b * T + j) * D + h * Dh + d] += wt[j] * dov;
                            dw += dov * @as(f64, v_f[(b * T + j) * D + h * Dh + d]);
                        }
                        const d_sc = wt[j] * (dw - dot_wdw);
                        const scaled = d_sc * inv_sd;
                        for (0..Dh) |d| {
                            r_dq[bt * D + h * Dh + d] += scaled * @as(f64, k_f[(b * T + j) * D + h * Dh + d]);
                            r_dk[(b * T + j) * D + h * Dh + d] += scaled * @as(f64, q_f[bt * D + h * Dh + d]);
                        }
                        d_dec -= d_sc * @as(f64, @floatFromInt(t - j));
                    }
                    r_dld[h] += d_dec * dec;
                }
            }
        }
        const go = try f32SliceToF64(allocator, g_o_f);
        defer allocator.free(go);
        const gdq = try f32SliceToF64(allocator, g_dq_f);
        defer allocator.free(gdq);
        const gdk = try f32SliceToF64(allocator, g_dk_f);
        defer allocator.free(gdk);
        const gdv = try f32SliceToF64(allocator, g_dv_f);
        defer allocator.free(gdv);
        const gdld = try f32SliceToF64(allocator, g_dld_f);
        defer allocator.free(gdld);
        const c1 = cosineSim64(go, r_o);
        const c2 = cosineSim64(gdq, r_dq);
        const c3 = cosineSim64(gdk, r_dk);
        const c4 = cosineSim64(gdv, r_dv);
        const c5 = cosineSim64(gdld, &r_dld);
        const ok = (c1 >= 0.9999 and c2 >= 0.9999 and c3 >= 0.9999 and c4 >= 0.9999 and c5 >= 0.9999);
        std.debug.print("  [UNIT EPISODIC H=4 Dh=64] cos(O)={d:.6} cos(dQ)={d:.6} cos(dK)={d:.6} cos(dV)={d:.6} cos(dDec)={d:.6} => {s}\n", .{ c1, c2, c3, c4, c5, if (ok) "PASS" else "FAIL" });
        if (!ok) return error.ParityFailed;
    }

    // C. Multi-head LTM Sparse Top-m parity (H_lt=4, G=16, top_m=8, exact slot locality!)
    {
        const BT: usize = 32;
        const H: usize = 4;
        const G: usize = 16;
        const dpk: usize = 32;
        const dvl: usize = 64;
        const m: usize = 8;
        const q_f = try allocator.alloc(f32, BT * H * 2 * dpk);
        defer allocator.free(q_f);
        const k1_f = try allocator.alloc(f32, H * G * dpk);
        defer allocator.free(k1_f);
        const k2_f = try allocator.alloc(f32, H * G * dpk);
        defer allocator.free(k2_f);
        const v_f = try allocator.alloc(f32, H * G * G * dvl);
        defer allocator.free(v_f);
        const dr_f = try allocator.alloc(f32, BT * H * dvl);
        defer allocator.free(dr_f);
        normalFillF32(q_f, &rng, 0.5);
        normalFillF32(k1_f, &rng, 0.5);
        normalFillF32(k2_f, &rng, 0.5);
        normalFillF32(v_f, &rng, 0.25);
        normalFillF32(dr_f, &rng, 0.3);

        const d_tmp = osai_quartz_dev_alloc(v_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_tmp);
        const d_qb = osai_quartz_dev_alloc(q_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_qb);
        const d_k1b = osai_quartz_dev_alloc(k1_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_k1b);
        const d_k2b = osai_quartz_dev_alloc(k2_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_k2b);
        const d_vb = osai_quartz_dev_alloc(v_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_vb);
        const d_drb = osai_quartz_dev_alloc(dr_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_drb);
        const d_rb = osai_quartz_dev_alloc(dr_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_rb);
        const d_dqb = osai_quartz_dev_alloc(q_f.len * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dqb);
        const d_dk1f = osai_quartz_dev_alloc(k1_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dk1f);
        const d_dk2f = osai_quartz_dev_alloc(k2_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dk2f);
        const d_dvf = osai_quartz_dev_alloc(v_f.len * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dvf);
        const d_sl = osai_quartz_dev_alloc(BT * H * m * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_sl);
        const d_ti = osai_quartz_dev_alloc(BT * H * m * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_ti);
        const d_tj = osai_quartz_dev_alloc(BT * H * m * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_tj);
        const d_tw = osai_quartz_dev_alloc(BT * H * m * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_tw);

        try checkRc(osai_quartz_h2d(d_tmp, q_f.ptr, q_f.len * 4), "ltm q");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_qb, q_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, k1_f.ptr, k1_f.len * 4), "ltm k1");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_k1b, k1_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, k2_f.ptr, k2_f.len * 4), "ltm k2");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_k2b, k2_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, v_f.ptr, v_f.len * 4), "ltm v");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_vb, v_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, dr_f.ptr, dr_f.len * 4), "ltm dr");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_drb, dr_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_ltm_sparse_fwd(ctx, @intCast(BT), @intCast(H), @intCast(G), @intCast(dpk), @intCast(dvl), @intCast(m), 8, d_qb, d_k1b, d_k2b, d_vb, d_rb, @ptrCast(@alignCast(d_sl)), @ptrCast(@alignCast(d_ti)), @ptrCast(@alignCast(d_tj)), @ptrCast(@alignCast(d_tw))), "ltm_fwd");
        try checkRc(osai_quartz_ltm_sparse_bwd(ctx, @intCast(BT), @intCast(H), @intCast(G), @intCast(dpk), @intCast(dvl), @intCast(m), d_qb, d_k1b, d_k2b, d_vb, @ptrCast(@alignCast(d_sl)), @ptrCast(@alignCast(d_ti)), @ptrCast(@alignCast(d_tj)), @ptrCast(@alignCast(d_tw)), d_drb, d_dqb, @ptrCast(@alignCast(d_dk1f)), @ptrCast(@alignCast(d_dk2f)), @ptrCast(@alignCast(d_dvf))), "ltm_bwd");
        try checkRc(osai_quartz_sync(ctx), "sync");

        const g_r_f = try allocator.alloc(f32, dr_f.len);
        defer allocator.free(g_r_f);
        const g_dq_f = try allocator.alloc(f32, q_f.len);
        defer allocator.free(g_dq_f);
        const g_dk1_f = try allocator.alloc(f32, k1_f.len);
        defer allocator.free(g_dk1_f);
        const g_dk2_f = try allocator.alloc(f32, k2_f.len);
        defer allocator.free(g_dk2_f);
        const g_dv_f = try allocator.alloc(f32, v_f.len);
        defer allocator.free(g_dv_f);
        try checkRc(osai_quartz_bf16_to_f32(ctx, d_rb, @ptrCast(@alignCast(d_tmp)), dr_f.len), "r f32");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_d2h(g_r_f.ptr, d_tmp, g_r_f.len * 4), "d2h r");
        try checkRc(osai_quartz_bf16_to_f32(ctx, d_dqb, @ptrCast(@alignCast(d_tmp)), q_f.len), "dq f32");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_d2h(g_dq_f.ptr, d_tmp, g_dq_f.len * 4), "d2h dq");
        try checkRc(osai_quartz_d2h(g_dk1_f.ptr, d_dk1f, g_dk1_f.len * 4), "d2h dk1");
        try checkRc(osai_quartz_d2h(g_dk2_f.ptr, d_dk2f, g_dk2_f.len * 4), "d2h dk2");
        try checkRc(osai_quartz_d2h(g_dv_f.ptr, d_dvf, g_dv_f.len * 4), "d2h dv");

        const r_r = try allocator.alloc(f64, dr_f.len);
        defer allocator.free(r_r);
        @memset(r_r, 0);
        const r_dq = try allocator.alloc(f64, q_f.len);
        defer allocator.free(r_dq);
        @memset(r_dq, 0);
        const r_dk1 = try allocator.alloc(f64, k1_f.len);
        defer allocator.free(r_dk1);
        @memset(r_dk1, 0);
        const r_dk2 = try allocator.alloc(f64, k2_f.len);
        defer allocator.free(r_dk2);
        @memset(r_dk2, 0);
        const r_dv = try allocator.alloc(f64, v_f.len);
        defer allocator.free(r_dv);
        @memset(r_dv, 0);
        // Round inputs identically to GPU BF16 buffers so discrete Top-m selection matches bit-for-bit.
        const inv_sp = 1.0 / @sqrt(@as(f64, @floatFromInt(dpk)));
        for (0..BT) |bt| {
            for (0..H) |h| {
                var s1: [16]f64 = undefined;
                var s2: [16]f64 = undefined;
                for (0..G) |i| {
                    var d1: f64 = 0.0;
                    var d2: f64 = 0.0;
                    for (0..dpk) |d| {
                        d1 += roundToBf16F64(q_f[(bt * H + h) * 2 * dpk + d]) * roundToBf16F64(k1_f[(h * G + i) * dpk + d]);
                        d2 += roundToBf16F64(q_f[(bt * H + h) * 2 * dpk + dpk + d]) * roundToBf16F64(k2_f[(h * G + i) * dpk + d]);
                    }
                    s1[i] = d1 * inv_sp;
                    s2[i] = d2 * inv_sp;
                }
                var t1i: [8]usize = undefined;
                var t1v: [8]f64 = undefined;
                var t2i: [8]usize = undefined;
                var t2v: [8]f64 = undefined;
                RefQuartz.selectTopK(&s1, &t1i, &t1v);
                RefQuartz.selectTopK(&s2, &t2i, &t2v);
                var sl: [8]usize = undefined;
                var ii: [8]usize = undefined;
                var jj: [8]usize = undefined;
                var sc: [8]f64 = undefined;
                var wt: [8]f64 = undefined;
                var filled: usize = 0;
                for (0..8) |ca| for (0..8) |cb| {
                    const s_val = t1v[ca] + t2v[cb];
                    const slot = t1i[ca] * G + t2i[cb];
                    if (filled == m and !RefQuartz.betterPair(s_val, slot, sc[m - 1], sl[m - 1])) continue;
                    var pos = if (filled == m) m - 1 else filled;
                    if (filled < m) filled += 1;
                    while (pos > 0 and RefQuartz.betterPair(s_val, slot, sc[pos - 1], sl[pos - 1])) {
                        sc[pos] = sc[pos - 1];
                        sl[pos] = sl[pos - 1];
                        ii[pos] = ii[pos - 1];
                        jj[pos] = jj[pos - 1];
                        pos -= 1;
                    }
                    sc[pos] = s_val;
                    sl[pos] = slot;
                    ii[pos] = t1i[ca];
                    jj[pos] = t2i[cb];
                };
                _ = RefQuartz.refSoftmax(&sc, &wt);
                var dot_wdw: f64 = 0.0;
                for (0..m) |a| {
                    var dw: f64 = 0.0;
                    for (0..dvl) |d| {
                        const vv = roundToBf16F64(v_f[(h * G * G + sl[a]) * dvl + d]);
                        r_r[(bt * H + h) * dvl + d] += wt[a] * vv;
                        dw += roundToBf16F64(dr_f[(bt * H + h) * dvl + d]) * vv;
                    }
                    dot_wdw += wt[a] * dw;
                }
                for (0..m) |a| {
                    var dw: f64 = 0.0;
                    for (0..dvl) |d| {
                        const drv = roundToBf16F64(dr_f[(bt * H + h) * dvl + d]);
                        r_dv[(h * G * G + sl[a]) * dvl + d] += wt[a] * drv;
                        dw += drv * roundToBf16F64(v_f[(h * G * G + sl[a]) * dvl + d]);
                    }
                    const scaled = wt[a] * (dw - dot_wdw) * inv_sp;
                    for (0..dpk) |d| {
                        r_dq[(bt * H + h) * 2 * dpk + d] += scaled * roundToBf16F64(k1_f[(h * G + ii[a]) * dpk + d]);
                        r_dk1[(h * G + ii[a]) * dpk + d] += scaled * roundToBf16F64(q_f[(bt * H + h) * 2 * dpk + d]);
                        r_dq[(bt * H + h) * 2 * dpk + dpk + d] += scaled * roundToBf16F64(k2_f[(h * G + jj[a]) * dpk + d]);
                        r_dk2[(h * G + jj[a]) * dpk + d] += scaled * roundToBf16F64(q_f[(bt * H + h) * 2 * dpk + dpk + d]);
                    }
                }
            }
        }
        const gr = try f32SliceToF64(allocator, g_r_f);
        defer allocator.free(gr);
        const gdq = try f32SliceToF64(allocator, g_dq_f);
        defer allocator.free(gdq);
        const gdk1 = try f32SliceToF64(allocator, g_dk1_f);
        defer allocator.free(gdk1);
        const gdk2 = try f32SliceToF64(allocator, g_dk2_f);
        defer allocator.free(gdk2);
        const gdv = try f32SliceToF64(allocator, g_dv_f);
        defer allocator.free(gdv);
        const c1 = cosineSim64(gr, r_r);
        const c2 = cosineSim64(gdq, r_dq);
        const c3 = cosineSim64(gdk1, r_dk1);
        const c4 = cosineSim64(gdk2, r_dk2);
        const c5 = cosineSim64(gdv, r_dv);
        const ok = (c1 >= 0.9999 and c2 >= 0.9999 and c3 >= 0.9999 and c4 >= 0.9999 and c5 >= 0.9999);
        std.debug.print("  [UNIT LTM H=4 G=16 m=8] cos(R)={d:.6} cos(dQ)={d:.6} cos(dK1)={d:.6} cos(dK2)={d:.6} cos(dV)={d:.6} => {s}\n", .{ c1, c2, c3, c4, c5, if (ok) "PASS" else "FAIL" });
        if (!ok) return error.ParityFailed;
    }

    // D. ODE + Fire parity
    {
        const BT: usize = 32;
        const dz: usize = 64;
        const zi_f = try allocator.alloc(f32, BT * dz);
        defer allocator.free(zi_f);
        const cp_f = try allocator.alloc(f32, BT * dz);
        defer allocator.free(cp_f);
        const gp_f = try allocator.alloc(f32, BT * dz);
        defer allocator.free(gp_f);
        const wp_f = try allocator.alloc(f32, dz);
        defer allocator.free(wp_f);
        const dzn_f = try allocator.alloc(f32, BT * dz);
        defer allocator.free(dzn_f);
        const dh_f = try allocator.alloc(f32, BT);
        defer allocator.free(dh_f);
        const lg_f = [_]f32{@floatCast(@log(2.0))};
        const bp_f = [_]f32{0.1};
        normalFillF32(zi_f, &rng, 0.5);
        normalFillF32(cp_f, &rng, 0.7);
        normalFillF32(gp_f, &rng, 0.7);
        normalFillF32(wp_f, &rng, 0.2);
        normalFillF32(dzn_f, &rng, 0.3);
        normalFillF32(dh_f, &rng, 0.4);

        const d_tmp = osai_quartz_dev_alloc(BT * dz * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_tmp);
        const d_zib = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_zib);
        const d_cpb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_cpb);
        const d_gpb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_gpb);
        const d_cb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_cb);
        const d_gb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_gb);
        const d_dzb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dzb);
        const d_znb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_znb);
        const d_dznb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dznb);
        const d_dcpb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dcpb);
        const d_dgpb = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dgpb);
        const d_dzib = osai_quartz_dev_alloc(BT * dz * 2) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dzib);
        const d_wp = osai_quartz_dev_alloc(dz * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_wp);
        const d_dwp = osai_quartz_dev_alloc(dz * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dwp);
        const d_lg = osai_quartz_dev_alloc(4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_lg);
        const d_dlg = osai_quartz_dev_alloc(4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dlg);
        const d_bp = osai_quartz_dev_alloc(4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_bp);
        const d_dbp = osai_quartz_dev_alloc(4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dbp);
        const d_dh = osai_quartz_dev_alloc(BT * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dh);
        const d_dzn = osai_quartz_dev_alloc(BT * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_dzn);
        const d_zn = osai_quartz_dev_alloc(BT * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_zn);
        const d_st = osai_quartz_dev_alloc(BT * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_st);
        const d_hz = osai_quartz_dev_alloc(BT * 4) orelse return error.Oom;
        defer osai_quartz_dev_free(d_hz);

        try checkRc(osai_quartz_h2d(d_tmp, zi_f.ptr, zi_f.len * 4), "ode zi");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_zib, zi_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, cp_f.ptr, cp_f.len * 4), "ode cp");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_cpb, cp_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, gp_f.ptr, gp_f.len * 4), "ode gp");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_gpb, gp_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_tmp, dzn_f.ptr, dzn_f.len * 4), "ode dzn");
        try checkRc(osai_quartz_f32_to_bf16(ctx, @ptrCast(@alignCast(d_tmp)), d_dznb, dzn_f.len), "cvt");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_h2d(d_wp, wp_f.ptr, wp_f.len * 4), "ode wp");
        try checkRc(osai_quartz_h2d(d_lg, &lg_f, 4), "ode lg");
        try checkRc(osai_quartz_h2d(d_bp, &bp_f, 4), "ode bp");
        try checkRc(osai_quartz_h2d(d_dh, dh_f.ptr, dh_f.len * 4), "ode dh");
        try checkRc(osai_quartz_ode_fire_fwd(ctx, @intCast(BT), @intCast(dz), 1e-6, d_zib, d_cpb, d_gpb, @ptrCast(@alignCast(d_wp)), @ptrCast(@alignCast(d_lg)), @ptrCast(@alignCast(d_bp)), d_cb, d_gb, d_dzb, d_znb, @ptrCast(@alignCast(d_dzn)), @ptrCast(@alignCast(d_zn)), @ptrCast(@alignCast(d_st)), @ptrCast(@alignCast(d_hz))), "ode_fwd");
        try checkRc(osai_quartz_ode_fire_bwd(ctx, @intCast(BT), @intCast(dz), 1e-6, d_zib, d_cb, d_gb, d_dzb, d_znb, @ptrCast(@alignCast(d_dzn)), @ptrCast(@alignCast(d_zn)), @ptrCast(@alignCast(d_st)), @ptrCast(@alignCast(d_hz)), @ptrCast(@alignCast(d_wp)), @ptrCast(@alignCast(d_lg)), d_dznb, @ptrCast(@alignCast(d_dh)), d_dcpb, d_dgpb, d_dzib, @ptrCast(@alignCast(d_dwp)), @ptrCast(@alignCast(d_dlg)), @ptrCast(@alignCast(d_dbp))), "ode_bwd");

        const g_hz_f = try allocator.alloc(f32, BT);
        defer allocator.free(g_hz_f);
        const g_dcp_f = try allocator.alloc(f32, BT * dz);
        defer allocator.free(g_dcp_f);
        const g_dwp_f = try allocator.alloc(f32, dz);
        defer allocator.free(g_dwp_f);
        var g_dlg: f32 = 0;
        var g_dbp: f32 = 0;
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_d2h(g_hz_f.ptr, d_hz, BT * 4), "d2h hz");
        try checkRc(osai_quartz_bf16_to_f32(ctx, d_dcpb, @ptrCast(@alignCast(d_tmp)), BT * dz), "dcp");
        try checkRc(osai_quartz_sync(ctx), "sync");
        try checkRc(osai_quartz_d2h(g_dcp_f.ptr, d_tmp, g_dcp_f.len * 4), "d2h dcp");
        try checkRc(osai_quartz_d2h(g_dwp_f.ptr, d_dwp, dz * 4), "d2h dwp");
        try checkRc(osai_quartz_d2h(&g_dlg, d_dlg, 4), "d2h dlg");
        try checkRc(osai_quartz_d2h(&g_dbp, d_dbp, 4), "d2h dbp");

        const r_hz = try allocator.alloc(f64, BT);
        defer allocator.free(r_hz);
        const r_dcp = try allocator.alloc(f64, BT * dz);
        defer allocator.free(r_dcp);
        const r_dwp = try allocator.alloc(f64, dz);
        defer allocator.free(r_dwp);
        @memset(r_dwp, 0);
        var r_dlg: f64 = 0;
        var r_dbp: f64 = 0;
        const gamma = @exp(@as(f64, lg_f[0]));
        for (0..BT) |bt| {
            var dz_sq: f64 = 0.0;
            var z_sq: f64 = 0.0;
            var pd: f64 = bp_f[0];
            var cv: [64]f64 = undefined;
            var gv: [64]f64 = undefined;
            var dzv: [64]f64 = undefined;
            var znv: [64]f64 = undefined;
            for (0..dz) |d| {
                cv[d] = std.math.tanh(@as(f64, cp_f[bt * dz + d]));
                gv[d] = sigmoid64(@as(f64, gp_f[bt * dz + d]));
                dzv[d] = gv[d] * (cv[d] - @as(f64, zi_f[bt * dz + d]));
                znv[d] = @as(f64, zi_f[bt * dz + d]) + dzv[d];
                dz_sq += dzv[d] * dzv[d];
                z_sq += @as(f64, zi_f[bt * dz + d]) * @as(f64, zi_f[bt * dz + d]);
                pd += @as(f64, wp_f[d]) * znv[d];
            }
            const dn = @sqrt(dz_sq);
            const zn = @sqrt(z_sq);
            const st = dn / (zn + 1e-6);
            const hz = sigmoid64(pd - gamma * st);
            r_hz[bt] = hz;
            const dpl = @as(f64, dh_f[bt]) * hz * (1.0 - hz);
            r_dlg += dpl * (-gamma * st);
            r_dbp += dpl;
            const sc_dz = (-gamma * dpl) / ((zn + 1e-6) * dn);
            for (0..dz) |d| {
                r_dwp[d] += dpl * znv[d];
                const d_dz = @as(f64, dzn_f[bt * dz + d]) + dpl * @as(f64, wp_f[d]) + sc_dz * dzv[d];
                r_dcp[bt * dz + d] = d_dz * gv[d] * (1.0 - cv[d] * cv[d]);
            }
        }
        const ghz = try f32SliceToF64(allocator, g_hz_f);
        defer allocator.free(ghz);
        const gdcp = try f32SliceToF64(allocator, g_dcp_f);
        defer allocator.free(gdcp);
        const gdwp = try f32SliceToF64(allocator, g_dwp_f);
        defer allocator.free(gdwp);
        const c1 = cosineSim64(ghz, r_hz);
        const c2 = cosineSim64(gdcp, r_dcp);
        const c3 = cosineSim64(gdwp, r_dwp);
        const ok = (c1 >= 0.9999 and c2 >= 0.9999 and c3 >= 0.9999 and @abs(@as(f64, g_dlg) - r_dlg) < 5e-2 and @abs(@as(f64, g_dbp) - r_dbp) < 5e-2);
        std.debug.print("  [UNIT ODE+FIRE] cos(hz)={d:.6} cos(dcand)={d:.6} cos(dwpop)={d:.6} dlg={d:.4}/{d:.4} dbp={d:.4}/{d:.4} => {s}\n", .{ c1, c2, c3, g_dlg, r_dlg, g_dbp, r_dbp, if (ok) "PASS" else "FAIL" });
        if (!ok) return error.ParityFailed;
    }
}

fn runParitySuite(allocator: Allocator) !void {
    std.debug.print("=== Project Quartz v0.2 Live GPU Parity Suite (BF16 + FP8 E4M3) ===\n", .{});

    // 1. cuBLASLt FP8 shape probe for exact TinyStories B=32, T=512 GEMMs
    const probes = [_][3]c_int{
        .{ 16384, 256, 256 },
        .{ 16384, 256, 512 },
        .{ 16384, 512, 784 },
        .{ 16384, 256, 784 },
        .{ 16384, 4096, 256 },
    };
    for (probes) |sh| {
        const rc = osai_quartz_probe_cublaslt_fp8(sh[0], sh[1], sh[2]);
        std.debug.print("  [probe cuBLASLt FP8 TN {d}x{d}x{d}] => {s} (rc={d})\n", .{ sh[0], sh[1], sh[2], if (rc == 0) "SUPPORTED" else "UNSUPPORTED", rc });
        if (rc != 0) return error.Fp8Unsupported;
    }

    // 2. Unit linear kernel parity (BF16 & FP8, including padded d_inp=208 and V=4096!)
    const unit_cfg = OsaiQuartzConfig{
        .vocab_size = 64,
        .d_mem = 64,
        .n_scales = 4,
        .d_k = 64,
        .d_v = 64,
        .d_z = 64,
        .d_ode = 128,
        .d_phase = 4,
        .h_ep = 4,
        .h_lt = 4,
        .ltm_grid = 8,
        .ltm_top_m = 4,
        .ltm_cand_w = 0,
        .k_max = 4,
        .max_batch = 2,
        .max_seq_len = 32,
        .tie_embed = 1,
        .precision = PREC_FP8,
        .beta_tick = 0.05,
        .beta_effort = 0.03,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
    };
    var cerr: c_int = 0;
    const uctx = osai_quartz_create(&unit_cfg, &cerr) orelse return error.CreateFailed;
    defer osai_quartz_destroy(uctx);

    try runOneKernelLinearParity(allocator, uctx, PREC_BF16, "BF16", 64, 64, 64);
    try runOneKernelLinearParity(allocator, uctx, PREC_FP8, "FP8", 64, 64, 64);
    try runOneKernelLinearParity(allocator, uctx, PREC_FP8, "FP8", 64, 128, 208); // padded d_inp=196->208!
    try runOneKernelLinearParity(allocator, uctx, PREC_FP8, "FP8", 64, 64, 128);
    try runUnitKernelParity(allocator, uctx);

    const pol_bf16_exact = ParityPolicy{
        .min_cos_cont = 0.999,
        .min_cos_ltm_boundary = 0.999,
        .loss_tol = 5e-2,
        .check_zero_leak_vs_ref = true,
        .note = "exact allslots BF16",
    };
    const pol_bf16_sparse = ParityPolicy{
        .min_cos_cont = 0.999,
        .min_cos_ltm_boundary = 0.97,
        .loss_tol = 5e-2,
        .check_zero_leak_vs_ref = true,
        .note = "sparse BF16 Top-m boundary",
    };
    const pol_fp8_allslots = ParityPolicy{
        .min_cos_cont = 0.975,
        .min_cos_ltm_boundary = 0.975,
        .loss_tol = 0.25,
        .check_zero_leak_vs_ref = false,
        .note = "chained multi-tick FP8 E4M3",
    };
    const pol_fp8_v1_d16 = ParityPolicy{
        .min_cos_cont = 0.97,
        .min_cos_ltm_boundary = 0.85,
        .loss_tol = 0.25,
        .check_zero_leak_vs_ref = false,
        .note = "D=16 tiny-width chained FP8 E4M3",
    };

    var total_e2e_fail: usize = 0;
    // 3. End-to-end v0.1 exact configuration (d_ode=0, h_ep=1, h_lt=1, tie_embed=0)
    var rng = SplitMix64.init(0x9988_7766_5544_3322);
    {
        const v1_cfg = OsaiQuartzConfig{
            .vocab_size = 32,
            .d_mem = 16,
            .n_scales = 4,
            .d_k = 16,
            .d_v = 16,
            .d_z = 16,
            .d_ode = 0,
            .d_phase = 4,
            .h_ep = 1,
            .h_lt = 1,
            .ltm_grid = 8,
            .ltm_top_m = 4,
            .ltm_cand_w = 4,
            .k_max = 3,
            .max_batch = 2,
            .max_seq_len = 16,
            .tie_embed = 0,
            .precision = PREC_BF16,
            .beta_tick = 0.05,
            .beta_effort = 0.07,
            .pop_threshold = 0.5,
            .rms_eps = 1e-6,
            .settle_eps = 1e-6,
        };
        const bt = 2 * 16;
        const inp = try allocator.alloc(u32, bt);
        defer allocator.free(inp);
        const tgt = try allocator.alloc(u32, bt);
        defer allocator.free(tgt);
        for (0..bt) |i| {
            inp[i] = @intCast(rng.nextU64() % 32);
            tgt[i] = if (i % 7 == 3) IGNORE_TARGET else @intCast(rng.nextU64() % 32);
        }
        var v1_full = v1_cfg;
        v1_full.ltm_grid = 2;
        v1_full.ltm_top_m = 4;
        v1_full.ltm_cand_w = 2;
        runEndToEndParity(allocator, "v0.1-allslots BF16", v1_full, inp, tgt, pol_bf16_exact) catch { total_e2e_fail += 1; };
        v1_full.precision = PREC_FP8;
        runEndToEndParity(allocator, "v0.1-allslots FP8", v1_full, inp, tgt, pol_fp8_v1_d16) catch { total_e2e_fail += 1; };

        runEndToEndParity(allocator, "v0.1-sparse BF16", v1_cfg, inp, tgt, pol_bf16_sparse) catch { total_e2e_fail += 1; };
    }

    // 4. End-to-end v0.2 scaled multi-head configuration (d_ode=128, h_ep=4, h_lt=4, tie_embed=1, d_inp=196->208)
    //    (a) Exact differentiable all-slots LTM (G=2, top_m=4 => zero discrete Top-m boundary flips!)
    //    (b) Sparse Product-Key LTM (G=8, top_m=4 => verifies exact sparse gradient locality!)
    {
        var v2_full = unit_cfg;
        v2_full.ltm_grid = 2;
        v2_full.ltm_top_m = 4;
        v2_full.ltm_cand_w = 2;
        const bt = 2 * 32;
        const inp = try allocator.alloc(u32, bt);
        defer allocator.free(inp);
        const tgt = try allocator.alloc(u32, bt);
        defer allocator.free(tgt);
        for (0..bt) |i| {
            inp[i] = @intCast(rng.nextU64() % 64);
            tgt[i] = if (i % 11 == 5) IGNORE_TARGET else @intCast(rng.nextU64() % 64);
        }
        v2_full.precision = PREC_BF16;
        runEndToEndParity(allocator, "v0.2-allslots BF16", v2_full, inp, tgt, pol_bf16_exact) catch { total_e2e_fail += 1; };
        v2_full.precision = PREC_FP8;
        runEndToEndParity(allocator, "v0.2-allslots FP8", v2_full, inp, tgt, pol_fp8_allslots) catch { total_e2e_fail += 1; };

        var v2_cfg = unit_cfg;
        v2_cfg.precision = PREC_BF16;
        runEndToEndParity(allocator, "v0.2-sparse BF16", v2_cfg, inp, tgt, pol_bf16_sparse) catch { total_e2e_fail += 1; };
    }

    if (total_e2e_fail > 0) {
        std.debug.print("=== PARITY RESULT: {d} E2E FAILURES ===\n", .{total_e2e_fail});
        return error.ParityFailed;
    }
    std.debug.print("=== PARITY RESULT: 100% PASS (0 failures) ===\n", .{});
}

// =============================================================================
// Data Loading (manifest.json + shard_*.bin + optional tokenizer.json)
// =============================================================================

const TokenDataset = struct {
    allocator: Allocator,
    tokens: []u32,
    bytes_per_token_utf8: f64,
    vocab_names: ?[][]u8,

    fn deinit(self: *TokenDataset) void {
        self.allocator.free(self.tokens);
        if (self.vocab_names) |vn| {
            for (vn) |s| self.allocator.free(s);
            self.allocator.free(vn);
        }
    }
};

fn readBinTokens(allocator: Allocator, path: []const u8, bytes_per_tok: usize, out: *std.ArrayList(u32)) !void {
    const file = try std.fs.cwd().openFile(path, .{});
    defer file.close();
    const stat = try file.stat();
    const n_tok: usize = @intCast(stat.size / bytes_per_tok);
    if (bytes_per_tok == 4) {
        const raw = try allocator.alloc(u8, n_tok * 4);
        defer allocator.free(raw);
        _ = try file.readAll(raw);
        try out.ensureUnusedCapacity(n_tok);
        for (0..n_tok) |i| {
            out.appendAssumeCapacity(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        }
    } else if (bytes_per_tok == 2) {
        const raw = try allocator.alloc(u8, n_tok * 2);
        defer allocator.free(raw);
        _ = try file.readAll(raw);
        try out.ensureUnusedCapacity(n_tok);
        for (0..n_tok) |i| {
            out.appendAssumeCapacity(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)));
        }
    } else {
        return error.UnsupportedBytesPerToken;
    }
}

fn loadManifestInfo(allocator: Allocator, data_dir: []const u8) !struct { bpt: usize, utf8_bpt: f64 } {
    const mp = try std.fs.path.join(allocator, &.{ data_dir, "manifest.json" });
    defer allocator.free(mp);
    const data = std.fs.cwd().readFileAlloc(allocator, mp, 16 * 1024 * 1024) catch {
        return .{ .bpt = 4, .utf8_bpt = 4.0 };
    };
    defer allocator.free(data);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch {
        return .{ .bpt = 4, .utf8_bpt = 4.0 };
    };
    defer parsed.deinit();
    var bpt: usize = 4;
    var utf8_bpt: f64 = 4.0;
    if (parsed.value == .object) {
        const obj = parsed.value.object;
        if (obj.get("bytes_per_token")) |v| {
            if (v == .integer) bpt = @intCast(v.integer)
            else if (v == .float) utf8_bpt = v.float;
        }
        if (obj.get("utf8_bytes_per_token")) |v| {
            if (v == .float) utf8_bpt = v.float else if (v == .integer) utf8_bpt = @floatFromInt(v.integer);
        }
        if (obj.get("avg_bytes_per_token")) |v| {
            if (v == .float) utf8_bpt = v.float else if (v == .integer) utf8_bpt = @floatFromInt(v.integer);
        }
        if (obj.get("dtype")) |v| {
            if (v == .string) {
                if (std.mem.indexOf(u8, v.string, "16") != null) bpt = 2;
                if (std.mem.indexOf(u8, v.string, "32") != null) bpt = 4;
            }
        }
    }
    return .{ .bpt = bpt, .utf8_bpt = utf8_bpt };
}

fn loadVocabNames(allocator: Allocator, data_dir: []const u8, vocab_size: usize) ?[][]u8 {
    const tp = std.fs.path.join(allocator, &.{ data_dir, "tokenizer.json" }) catch return null;
    defer allocator.free(tp);
    const data = std.fs.cwd().readFileAlloc(allocator, tp, 32 * 1024 * 1024) catch return null;
    defer allocator.free(data);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const model = parsed.value.object.get("model") orelse return null;
    if (model != .object) return null;
    const vocab = model.object.get("vocab") orelse return null;
    if (vocab != .object) return null;
    const names = allocator.alloc([]u8, vocab_size) catch return null;
    for (names) |*n| n.* = allocator.dupe(u8, "") catch "";
    var it = vocab.object.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.* == .integer) {
            const id: i64 = entry.value_ptr.integer;
            if (id >= 0 and id < @as(i64, @intCast(vocab_size))) {
                const idx: usize = @intCast(id);
                allocator.free(names[idx]);
                names[idx] = allocator.dupe(u8, entry.key_ptr.*) catch "";
            }
        }
    }
    return names;
}

fn loadSplit(allocator: Allocator, data_dir: []const u8, split: []const u8, preferred_file: ?[]const u8, bpt: usize) ![]u32 {
    var list = std.ArrayList(u32).init(allocator);
    errdefer list.deinit();
    if (preferred_file) |pf| {
        const full = try std.fs.path.join(allocator, &.{ data_dir, split, pf });
        defer allocator.free(full);
        if (readBinTokens(allocator, full, bpt, &list)) |_| {
            return list.toOwnedSlice();
        } else |_| {}
    }
    const split_dir_path = try std.fs.path.join(allocator, &.{ data_dir, split });
    defer allocator.free(split_dir_path);
    var dir = try std.fs.cwd().openDir(split_dir_path, .{ .iterate = true });
    defer dir.close();
    var names = std.ArrayList([]u8).init(allocator);
    defer {
        for (names.items) |nm| allocator.free(nm);
        names.deinit();
    }
    var it = dir.iterate();
    while (try it.next()) |e| {
        if (e.kind == .file and std.mem.endsWith(u8, e.name, ".bin")) {
            try names.append(try allocator.dupe(u8, e.name));
        }
    }
    std.sort.pdq([]u8, names.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    for (names.items) |nm| {
        const full = try std.fs.path.join(allocator, &.{ split_dir_path, nm });
        defer allocator.free(full);
        try readBinTokens(allocator, full, bpt, &list);
    }
    return list.toOwnedSlice();
}

// =============================================================================
// CLI Parsing & Trainer
// =============================================================================

const CliOpts = struct {
    parity_check: bool = false,
    synthetic: bool = false,
    data_dir: ?[]const u8 = null,
    inspect_ticks: ?[]const u8 = null,
    log_jsonl: ?[]const u8 = null,
    save_ckpt: ?[]const u8 = null,
    d_model: i32 = 256,
    d_ode: i32 = 512,
    k_max: i32 = 6,
    h_ep: i32 = 4,
    h_lt: i32 = 4,
    ltm_grid: i32 = 112,
    ltm_top_m: i32 = 8,
    vocab: i32 = 4096,
    seq: i32 = 512,
    batch: i32 = 32,
    grad_accum: usize = 1,
    d_phase: i32 = 4,
    n_scales: i32 = 4,
    tie_embed: bool = true,
    precision: c_int = PREC_FP8,
    steps: usize = 20,
    warmup: usize = 10,
    lr: f32 = 1.5e-3,
    min_lr_ratio: f32 = 0.1,
    wd: f32 = 0.05,
    grad_clip: f32 = 1.0,
    beta_tick: f32 = 0.01,
    beta_effort: f32 = 0.005,
    ramp_start: f32 = 0.25,
    ramp_end: f32 = 0.50,
    pop_threshold: f32 = 0.5,
    eval_every: usize = 100,
    log_every: usize = 1,
    seed: u64 = 0x5155_4152_545A_3032,
};

fn parseArgs(allocator: Allocator) !CliOpts {
    var opts = CliOpts{};
    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--parity-check")) {
            opts.parity_check = true;
        } else if (std.mem.eql(u8, arg, "--synthetic")) {
            opts.synthetic = true;
        } else if (std.mem.eql(u8, arg, "--no-tie-embed")) {
            opts.tie_embed = false;
        } else if (std.mem.eql(u8, arg, "--data-dir")) {
            opts.data_dir = try allocator.dupe(u8, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--inspect-ticks")) {
            opts.inspect_ticks = try allocator.dupe(u8, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--log-jsonl")) {
            opts.log_jsonl = try allocator.dupe(u8, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--save-ckpt")) {
            opts.save_ckpt = try allocator.dupe(u8, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--d-model")) {
            opts.d_model = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--d-ode")) {
            opts.d_ode = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--k-max")) {
            opts.k_max = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--h-ep")) {
            opts.h_ep = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--h-lt")) {
            opts.h_lt = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--ltm-grid")) {
            opts.ltm_grid = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--ltm-top-m")) {
            opts.ltm_top_m = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--vocab")) {
            opts.vocab = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--seq")) {
            opts.seq = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--batch")) {
            opts.batch = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--grad-accum")) {
            opts.grad_accum = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--d-phase")) {
            opts.d_phase = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--n-scales")) {
            opts.n_scales = try std.fmt.parseInt(i32, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--precision")) {
            const ps = args.next() orelse return error.MissingArg;
            if (std.mem.eql(u8, ps, "fp8")) opts.precision = PREC_FP8
            else if (std.mem.eql(u8, ps, "bf16")) opts.precision = PREC_BF16
            else return error.InvalidPrecision;
        } else if (std.mem.eql(u8, arg, "--steps")) {
            opts.steps = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            opts.warmup = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            opts.lr = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--min-lr-ratio")) {
            opts.min_lr_ratio = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--wd")) {
            opts.wd = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--grad-clip")) {
            opts.grad_clip = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--beta-tick")) {
            opts.beta_tick = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--beta-effort")) {
            opts.beta_effort = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--metabolic-ramp-start")) {
            opts.ramp_start = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--metabolic-ramp-end")) {
            opts.ramp_end = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--pop-threshold")) {
            opts.pop_threshold = try std.fmt.parseFloat(f32, args.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--eval-every")) {
            opts.eval_every = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--log-every")) {
            opts.log_every = try std.fmt.parseInt(usize, args.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            opts.seed = try std.fmt.parseInt(u64, args.next() orelse return error.MissingArg, 10);
        } else {
            std.debug.print("Unknown flag: {s}\n", .{arg});
            return error.UnknownArg;
        }
    }
    return opts;
}

fn cosineLr(step: usize, total: usize, warmup: usize, lr_max: f32, min_ratio: f32) f32 {
    if (warmup > 0 and step < warmup) {
        return lr_max * @as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(warmup));
    }
    if (total <= warmup) return lr_max;
    const progress = @min(1.0, @as(f32, @floatFromInt(step - warmup)) / @as(f32, @floatFromInt(total - warmup)));
    const cos_v = 0.5 * (1.0 + @cos(std.math.pi * progress));
    return lr_max * (min_ratio + (1.0 - min_ratio) * cos_v);
}

fn metabolicScale(step: usize, total: usize, start: f32, end: f32) f32 {
    if (total == 0) return 1.0;
    const frac = @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(total));
    if (frac <= start) return 0.0;
    if (frac >= end or end <= start) return 1.0;
    return (frac - start) / (end - start);
}

fn fillBatchFromStream(tokens: []const u32, cursor: *usize, B: usize, T: usize, inp: []u32, tgt: []u32) void {
    const stride = T + 1;
    for (0..B) |b| {
        if (cursor.* + stride > tokens.len) cursor.* = 0;
        const base = cursor.*;
        @memcpy(inp[b * T .. (b + 1) * T], tokens[base .. base + T]);
        @memcpy(tgt[b * T .. (b + 1) * T], tokens[base + 1 .. base + T + 1]);
        cursor.* += T;
    }
}

fn saveCheckpoint(allocator: Allocator, ctx: *OsaiQuartzCtx, cfg: OsaiQuartzConfig, path: []const u8) !void {
    const file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    const w = file.writer();
    try w.writeAll("QRTZ02\x00\x00");
    try w.writeInt(u32, 2, .little);
    try w.writeAll(std.mem.asBytes(&cfg));
    for (0..OQ_PARAM_COUNT) |id| {
        var n: usize = 0;
        try checkRc(osai_quartz_param_len(ctx, @intCast(id), &n), "param_len");
        try w.writeInt(u64, @intCast(n), .little);
        if (n > 0) {
            const buf = try allocator.alloc(f32, n);
            defer allocator.free(buf);
            try checkRc(osai_quartz_get_param_f32(ctx, @intCast(id), buf.ptr, n), "get_param");
            try w.writeAll(std.mem.sliceAsBytes(buf));
        }
    }
}

fn runTickInspection(
    allocator: Allocator,
    ctx: *OsaiQuartzCtx,
    cfg: OsaiQuartzConfig,
    val_tokens: []const u32,
    vocab_names: ?[][]u8,
    log_writer: ?std.fs.File.Writer,
) !void {
    const kmax: usize = @intCast(cfg.k_max);
    const max_seq: usize = @intCast(cfg.max_seq_len);
    const n_inspect = @min(val_tokens.len, @as(usize, 512));
    var hist = try allocator.alloc(usize, kmax);
    defer allocator.free(hist);
    @memset(hist, 0);
    var total_ticks: usize = 0;
    var sum_effort: f64 = 0.0;

    std.debug.print("\n=== Streaming 1-Token FSM Tick Inspection (first {d} val tokens) ===\n", .{n_inspect});
    try checkRc(osai_quartz_infer_reset(ctx), "infer_reset");
    for (0..n_inspect) |i| {
        if (i > 0 and i % max_seq == 0) {
            try checkRc(osai_quartz_infer_reset(ctx), "infer_reset_chunk");
        }
        var res: OsaiQuartzPopResult = undefined;
        try checkRc(osai_quartz_infer_step(ctx, val_tokens[i], @intCast(kmax), &res, null), "infer_step");
        const tk: usize = @intCast(@max(1, @min(res.ticks_used, cfg.k_max)));
        hist[tk - 1] += 1;
        total_ticks += tk;
        sum_effort += res.mean_effort;
        if (i < 128) {
            const tname: []const u8 = if (vocab_names) |vn| (if (val_tokens[i] < vn.len) vn[val_tokens[i]] else "?") else "";
            if (i < 32) {
                std.debug.print("  pos={d:3} tok={d:4} ({s}) ticks={d} effort={d:.3} settle={d:.3}\n", .{ i, val_tokens[i], tname, res.ticks_used, res.mean_effort, res.final_settle });
            }
            if (log_writer) |lw| {
                try lw.print("{{\"type\":\"tick_trace\",\"pos\":{d},\"tok\":{d},\"ticks\":{d},\"effort\":{d:.5},\"settle\":{d:.5}}}\n", .{ i, val_tokens[i], res.ticks_used, res.mean_effort, res.final_settle });
            }
        }
    }
    const mean_tk = @as(f64, @floatFromInt(total_ticks)) / @as(f64, @floatFromInt(@max(1, n_inspect)));
    const mean_ef = sum_effort / @as(f64, @floatFromInt(@max(1, n_inspect)));
    std.debug.print("  Tick histogram (k=1..{d}):", .{kmax});
    for (hist, 0..) |cnt, idx| std.debug.print(" k{d}={d}", .{ idx + 1, cnt });
    std.debug.print(" | mean_ticks={d:.3} mean_effort={d:.4}\n", .{ mean_tk, mean_ef });
}

pub fn main() !void {
    const allocator = std.heap.c_allocator;
    const opts = try parseArgs(allocator);

    if (opts.parity_check) {
        try runParitySuite(allocator);
        return;
    }

    const cfg = OsaiQuartzConfig{
        .vocab_size = opts.vocab,
        .d_mem = opts.d_model,
        .n_scales = opts.n_scales,
        .d_k = opts.d_model,
        .d_v = opts.d_model,
        .d_z = opts.d_model,
        .d_ode = opts.d_ode,
        .d_phase = opts.d_phase,
        .h_ep = opts.h_ep,
        .h_lt = opts.h_lt,
        .ltm_grid = opts.ltm_grid,
        .ltm_top_m = opts.ltm_top_m,
        .ltm_cand_w = 0,
        .k_max = opts.k_max,
        .max_batch = opts.batch,
        .max_seq_len = opts.seq,
        .tie_embed = if (opts.tie_embed) 1 else 0,
        .precision = opts.precision,
        .beta_tick = opts.beta_tick,
        .beta_effort = opts.beta_effort,
        .pop_threshold = opts.pop_threshold,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
    };

    const pstats = computeParamStats(cfg);
    var cerr: c_int = 0;
    const ctx = osai_quartz_create(&cfg, &cerr) orelse {
        std.debug.print("Failed to create Quartz CUDA context: err={d}\n", .{cerr});
        return error.CreateFailed;
    };
    defer osai_quartz_destroy(ctx);
    const vram_mb = @as(f64, @floatFromInt(osai_quartz_vram_bytes(ctx))) / (1024.0 * 1024.0);

    std.debug.print("=== Project Quartz v0.2 Raw-Zig + Raw-CUDA ({s}) ===\n", .{if (opts.precision == PREC_FP8) "FP8_E4M3" else "BF16"});
    std.debug.print("Shape: V={d} D={d} d_ode={d} K_max={d} H_ep={d} H_lt={d} G={d} top_m={d} B={d} T={d} tie={d}\n", .{
        cfg.vocab_size, cfg.d_mem, cfg.d_ode, cfg.k_max, cfg.h_ep, cfg.h_lt, cfg.ltm_grid, cfg.ltm_top_m, cfg.max_batch, cfg.max_seq_len, cfg.tie_embed,
    });
    std.debug.print("Params: total={d} ({d:.3}M) non_embed={d} ({d:.3}M) echo+ep={d} ltm_total={d} ltm_dormant={d} ({d:.3}M) loop={d} out_extra={d}\n", .{
        pstats.total_params,
        @as(f64, @floatFromInt(pstats.total_params)) / 1e6,
        pstats.non_embed_params,
        @as(f64, @floatFromInt(pstats.non_embed_params)) / 1e6,
        pstats.echo_params,
        pstats.ltm_total_params,
        pstats.ltm_dormant_params,
        @as(f64, @floatFromInt(pstats.ltm_dormant_params)) / 1e6,
        pstats.loop_params,
        pstats.out_extra_params,
    });
    std.debug.print("Roofline: active_fwd_flops_per_tok={d:.0} kv_bytes_per_tok={d} (BF16 frozen tape) allocated_vram={d:.1} MiB\n", .{
        pstats.active_fwd_flops_per_tok, pstats.kv_bytes_per_tok, vram_mb,
    });

    try initModelWeightsOnGpu(allocator, ctx, cfg, opts.seed);

    // Load data (or deterministic synthetic tokens for smoke testing)
    var train_tokens: []u32 = undefined;
    var val_tokens: []u32 = undefined;
    var utf8_bpt: f64 = 4.0;
    var vocab_names: ?[][]u8 = null;
    defer {
        allocator.free(train_tokens);
        allocator.free(val_tokens);
        if (vocab_names) |vn| {
            for (vn) |s| allocator.free(s);
            allocator.free(vn);
        }
    }

    if (opts.data_dir) |dd| {
        const minfo = try loadManifestInfo(allocator, dd);
        utf8_bpt = minfo.utf8_bpt;
        train_tokens = try loadSplit(allocator, dd, "train", null, minfo.bpt);
        val_tokens = try loadSplit(allocator, dd, "val", "val_tinystories.bin", minfo.bpt);
        vocab_names = loadVocabNames(allocator, dd, @intCast(cfg.vocab_size));
        std.debug.print("Loaded data from {s}: train={d} toks, val={d} toks (shard_bpt={d}, utf8_bpt={d:.3})\n", .{
            dd, train_tokens.len, val_tokens.len, minfo.bpt, utf8_bpt,
        });
    } else if (opts.synthetic) {
        var rng = SplitMix64.init(opts.seed ^ 0xDEAD_BEEF);
        const n_syn: usize = @as(usize, @intCast(opts.batch)) * @as(usize, @intCast(opts.seq)) * 4 + 1024;
        train_tokens = try allocator.alloc(u32, n_syn);
        val_tokens = try allocator.alloc(u32, @as(usize, @intCast(opts.batch)) * @as(usize, @intCast(opts.seq)) + 1024);
        // Structured repeating pattern so smoke test verifies convergence cleanly!
        for (train_tokens, 0..) |*t, i| {
            t.* = @intCast(((i * 7 + (i % 13) * 31) ^ (rng.nextU64() % 3)) % @as(u64, @intCast(cfg.vocab_size)));
        }
        for (val_tokens, 0..) |*t, i| {
            t.* = @intCast((i * 7 + (i % 13) * 31) % @as(u64, @intCast(cfg.vocab_size)));
        }
        std.debug.print("Using deterministic synthetic token stream: train={d} toks, val={d} toks\n", .{ train_tokens.len, val_tokens.len });
    } else {
        std.debug.print("Error: specify --data-dir <dir>, --synthetic, or --parity-check\n", .{});
        return error.MissingData;
    }

    var log_file: ?std.fs.File = null;
    defer if (log_file) |f| f.close();
    if (opts.log_jsonl) |lp| {
        log_file = try std.fs.cwd().createFile(lp, .{});
    }
    const lw: ?std.fs.File.Writer = if (log_file) |f| f.writer() else null;

    const B: usize = @intCast(opts.batch);
    const T: usize = @intCast(opts.seq);
    const BT = B * T;
    const h_inp = try allocator.alloc(u32, BT);
    defer allocator.free(h_inp);
    const h_tgt = try allocator.alloc(u32, BT);
    defer allocator.free(h_tgt);

    var cursor: usize = 0;
    const toks_per_step = BT * opts.grad_accum;
    var step_ms_sum: f64 = 0.0;
    var timed_steps: usize = 0;

    for (0..opts.steps) |step| {
        const t0 = std.time.nanoTimestamp();
        const lr = cosineLr(step, opts.steps, opts.warmup, opts.lr, opts.min_lr_ratio);
        const mscale = metabolicScale(step, opts.steps, opts.ramp_start, opts.ramp_end);
        const cur_bt = opts.beta_tick * mscale;
        const cur_be = opts.beta_effort * mscale;
        try checkRc(osai_quartz_set_metabolic(ctx, cur_bt, cur_be), "set_metabolic");
        try checkRc(osai_quartz_zero_grad(ctx), "zero_grad");

        var loss_acc: f64 = 0.0;
        var ce_acc: f64 = 0.0;
        var tk_acc: f64 = 0.0;
        var ef_acc: f64 = 0.0;
        var st_acc: f64 = 0.0;
        var acc_acc: f64 = 0.0;
        const inv_ga: f32 = 1.0 / @as(f32, @floatFromInt(BT * opts.grad_accum));

        for (0..opts.grad_accum) |_| {
            fillBatchFromStream(train_tokens, &cursor, B, T, h_inp, h_tgt);
            try checkRc(osai_quartz_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, opts.batch, opts.seq), "upload");
            try checkRc(osai_quartz_forward(ctx, opts.batch, opts.seq, 1), "forward");
            var m: OsaiQuartzMetrics = undefined;
            try checkRc(osai_quartz_get_metrics(ctx, &m), "metrics");
            loss_acc += m.loss;
            ce_acc += m.ce_loss;
            tk_acc += m.mean_ticks;
            ef_acc += m.mean_effort;
            st_acc += m.mean_settle;
            acc_acc += m.accuracy;
            try checkRc(osai_quartz_backward(ctx, opts.batch, opts.seq, inv_ga), "backward");
        }
        try checkRc(osai_quartz_adamw_step(ctx, lr, 0.9, 0.95, 1e-8, opts.wd, opts.grad_clip), "adamw");
        try checkRc(osai_quartz_sync(ctx), "sync");
        const t1 = std.time.nanoTimestamp();
        const dt_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
        if (step >= 2 or opts.steps <= 3) {
            step_ms_sum += dt_ms;
            timed_steps += 1;
        }
        const tok_s = @as(f64, @floatFromInt(toks_per_step)) / (dt_ms / 1000.0);
        const fga = @as(f64, @floatFromInt(opts.grad_accum));
        const ce = ce_acc / fga;
        const loss = loss_acc / fga;
        const tks = tk_acc / fga;
        const eff = ef_acc / fga;
        const stl = st_acc / fga;
        const acc = acc_acc / fga;
        const ppl = @exp(@min(ce, 20.0));
        const bpb = ce / @log(2.0) / utf8_bpt;
        var gnorm: f32 = 0.0;
        try checkRc(osai_quartz_get_grad_norm(ctx, &gnorm), "gnorm");

        if (step == 0 or (step + 1) % opts.log_every == 0 or step + 1 == opts.steps) {
            var diag: OsaiQuartzDiagnostics = undefined;
            try checkRc(osai_quartz_get_diagnostics(ctx, &diag), "diag");
            std.debug.print("step {d:5}/{d} | loss={d:.4} ce={d:.4} ppl={d:.2} bpb={d:.3} | ticks={d:.2} eff={d:.3} set={d:.3} acc={d:.3} | gnorm={d:.2} lr={e:.2} | {d:.1}ms {d:.0} tok/s | gamma={d:.2}\n", .{
                step + 1, opts.steps, loss, ce, ppl, bpb, tks, eff, stl, acc, gnorm, lr, dt_ms, tok_s, diag.gamma,
            });
            if (lw) |w| {
                try w.print("{{\"step\":{d},\"loss\":{d:.6},\"ce\":{d:.6},\"ppl\":{d:.4},\"bpb\":{d:.5},\"ticks\":{d:.4},\"effort\":{d:.5},\"settle\":{d:.5},\"acc\":{d:.5},\"grad_norm\":{d:.5},\"lr\":{d:.7},\"step_ms\":{d:.3},\"tok_s\":{d:.1},\"beta_tick\":{d:.6},\"beta_effort\":{d:.6},\"gamma\":{d:.4},\"lambdas\":[", .{
                    step + 1, loss, ce, ppl, bpb, tks, eff, stl, acc, gnorm, lr, dt_ms, tok_s, cur_bt, cur_be, diag.gamma,
                });
                for (0..@intCast(diag.n_scales)) |s| {
                    if (s > 0) try w.writeByte(',');
                    try w.print("{d:.5}", .{diag.lambdas[s]});
                }
                try w.writeAll("],\"decays\":[");
                for (0..@intCast(diag.h_ep)) |h| {
                    if (h > 0) try w.writeByte(',');
                    try w.print("{d:.5}", .{diag.decays[h]});
                }
                try w.writeAll("]}\n");
            }
        }

        if (opts.eval_every > 0 and ((step + 1) % opts.eval_every == 0 or step + 1 == opts.steps)) {
            var vcur: usize = 0;
            const n_eval = @max(1, @min(4, val_tokens.len / (BT + 1)));
            var vce: f64 = 0.0;
            var vtk: f64 = 0.0;
            var vef: f64 = 0.0;
            for (0..n_eval) |_| {
                fillBatchFromStream(val_tokens, &vcur, B, T, h_inp, h_tgt);
                try checkRc(osai_quartz_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, opts.batch, opts.seq), "val_upload");
                try checkRc(osai_quartz_forward(ctx, opts.batch, opts.seq, 1), "val_fwd");
                var vm: OsaiQuartzMetrics = undefined;
                try checkRc(osai_quartz_get_metrics(ctx, &vm), "val_metrics");
                vce += vm.ce_loss;
                vtk += vm.mean_ticks;
                vef += vm.mean_effort;
            }
            vce /= @as(f64, @floatFromInt(n_eval));
            vtk /= @as(f64, @floatFromInt(n_eval));
            vef /= @as(f64, @floatFromInt(n_eval));
            const vppl = @exp(@min(vce, 20.0));
            const vbpb = vce / @log(2.0) / utf8_bpt;
            std.debug.print("  [VAL step {d}] val_nll={d:.4} val_ppl={d:.2} val_bpb={d:.4} mean_ticks={d:.3} mean_effort={d:.4}\n", .{ step + 1, vce, vppl, vbpb, vtk, vef });
            if (lw) |w| {
                try w.print("{{\"split\":\"val\",\"step\":{d},\"val_nll\":{d:.6},\"val_ppl\":{d:.4},\"val_bpb\":{d:.5},\"mean_ticks\":{d:.4},\"mean_effort\":{d:.5}}}\n", .{ step + 1, vce, vppl, vbpb, vtk, vef });
            }
        }
    }

    if (timed_steps > 0) {
        const avg_ms = step_ms_sum / @as(f64, @floatFromInt(timed_steps));
        const avg_tps = @as(f64, @floatFromInt(toks_per_step)) / (avg_ms / 1000.0);
        const est_10m_s = 10_000_000.0 / avg_tps;
        const est_50m_s = 50_000_000.0 / avg_tps;
        std.debug.print("Throughput (steady-state avg over {d} steps): {d:.2} ms/step | {d:.0} tok/s | est 10M={d:.1}s ({d:.2}m) | est 50M={d:.1}s ({d:.2}m)\n", .{
            timed_steps, avg_ms, avg_tps, est_10m_s, est_10m_s / 60.0, est_50m_s, est_50m_s / 60.0,
        });
    }

    if (opts.save_ckpt) |cp| {
        try saveCheckpoint(allocator, ctx, cfg, cp);
        std.debug.print("Saved checkpoint to {s}\n", .{cp});
    }

    if (opts.inspect_ticks) |vp| {
        var list = std.ArrayList(u32).init(allocator);
        defer list.deinit();
        const bpt: usize = if (opts.data_dir) |dd| (try loadManifestInfo(allocator, dd)).bpt else 4;
        try readBinTokens(allocator, vp, bpt, &list);
        try runTickInspection(allocator, ctx, cfg, list.items, vocab_names, lw);
    }
}
