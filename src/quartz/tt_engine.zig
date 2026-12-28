const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

// =============================================================================
// Standalone C ABI bindings to kernels/tt/quartz/osai_quartz_tt.h
// (Zero imports from any other Zeller module.)
// =============================================================================

pub const OSAI_QUARTZ_TT_IGNORE_TARGET: u32 = 0xFFFF_FFFF;
pub const IGNORE_TARGET: u32 = OSAI_QUARTZ_TT_IGNORE_TARGET;

pub const OSAI_QUARTZ_TT_PREC_BF16: c_int = 0;
pub const OSAI_QUARTZ_TT_PREC_BFP8: c_int = 1;
pub const OSAI_QUARTZ_TT_PREC_BFP4: c_int = 2;
pub const PREC_BF16: c_int = OSAI_QUARTZ_TT_PREC_BF16;
pub const PREC_BFP8: c_int = OSAI_QUARTZ_TT_PREC_BFP8;
pub const PREC_BFP4: c_int = OSAI_QUARTZ_TT_PREC_BFP4;

pub const OSAI_QUARTZ_TT_FID_LOFI: c_int = 0;
pub const OSAI_QUARTZ_TT_FID_HIFI2: c_int = 1;
pub const OSAI_QUARTZ_TT_FID_HIFI3: c_int = 2;
pub const OSAI_QUARTZ_TT_FID_HIFI4: c_int = 3;
pub const FID_LOFI: c_int = OSAI_QUARTZ_TT_FID_LOFI;
pub const FID_HIFI2: c_int = OSAI_QUARTZ_TT_FID_HIFI2;
pub const FID_HIFI3: c_int = OSAI_QUARTZ_TT_FID_HIFI3;
pub const FID_HIFI4: c_int = OSAI_QUARTZ_TT_FID_HIFI4;

pub const OsaiQuartzTtParamId = enum(c_int) {
    OQTT_PARAM_EMBED = 0, // [vocab_size, d_mem]
    OQTT_PARAM_LOGIT_LAMBDA = 1, // [n_scales]
    OQTT_PARAM_SCALE_MIX = 2, // [n_scales, d_mem]
    OQTT_PARAM_W_BIND = 3, // [d_mem, 2 * d_mem]
    OQTT_PARAM_B_BIND = 4, // [d_mem]
    OQTT_PARAM_W_K = 5, // [d_k, d_mem]
    OQTT_PARAM_W_V = 6, // [d_v, d_mem]
    OQTT_PARAM_W_SEED = 7, // [d_z, d_mem]
    OQTT_PARAM_LOG_DECAY = 8, // [h_ep]
    OQTT_PARAM_LTM_K1 = 9, // [h_lt, ltm_grid, d_pk_h]
    OQTT_PARAM_LTM_K2 = 10, // [h_lt, ltm_grid, d_pk_h]
    OQTT_PARAM_LTM_VMEM = 11, // [h_lt, ltm_grid * ltm_grid, d_v_lt]
    OQTT_PARAM_W_QEP = 12, // [d_k, d_z]
    OQTT_PARAM_W_QLT = 13, // [d_k, d_z]
    OQTT_PARAM_W_E = 14, // [d_z + d_v + d_phase]
    OQTT_PARAM_B_E = 15, // [1]
    OQTT_PARAM_W_C1 = 16, // d_ode==0: [d_z, d_inp], d_ode>0: [d_ode, d_inp]
    OQTT_PARAM_B_C1 = 17, // d_ode==0: [d_z], d_ode>0: [d_ode]
    OQTT_PARAM_W_C2 = 18, // d_ode==0: empty(0), d_ode>0: [d_z, d_ode]
    OQTT_PARAM_B_C2 = 19, // d_ode==0: empty(0), d_ode>0: [d_z]
    OQTT_PARAM_W_G = 20, // [d_z, d_inp]
    OQTT_PARAM_B_G = 21, // [d_z]
    OQTT_PARAM_W_POP = 22, // [d_z]
    OQTT_PARAM_LOG_GAMMA = 23, // [1]
    OQTT_PARAM_B_POP = 24, // [1]
    OQTT_PARAM_W_OUT = 25, // tie_embed==1: empty(0), else [vocab_size, d_z]
    OQTT_PARAM_B_OUT = 26, // [vocab_size]
    OQTT_PARAM_COUNT = 27,
};

pub const OQTT_PARAM_EMBED: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_EMBED);
pub const OQTT_PARAM_LOGIT_LAMBDA: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_LOGIT_LAMBDA);
pub const OQTT_PARAM_SCALE_MIX: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_SCALE_MIX);
pub const OQTT_PARAM_W_BIND: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_BIND);
pub const OQTT_PARAM_B_BIND: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_B_BIND);
pub const OQTT_PARAM_W_K: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_K);
pub const OQTT_PARAM_W_V: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_V);
pub const OQTT_PARAM_W_SEED: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_SEED);
pub const OQTT_PARAM_LOG_DECAY: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_LOG_DECAY);
pub const OQTT_PARAM_LTM_K1: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_LTM_K1);
pub const OQTT_PARAM_LTM_K2: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_LTM_K2);
pub const OQTT_PARAM_LTM_VMEM: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_LTM_VMEM);
pub const OQTT_PARAM_W_QEP: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_QEP);
pub const OQTT_PARAM_W_QLT: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_QLT);
pub const OQTT_PARAM_W_E: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_E);
pub const OQTT_PARAM_B_E: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_B_E);
pub const OQTT_PARAM_W_C1: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_C1);
pub const OQTT_PARAM_B_C1: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_B_C1);
pub const OQTT_PARAM_W_C2: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_C2);
pub const OQTT_PARAM_B_C2: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_B_C2);
pub const OQTT_PARAM_W_G: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_G);
pub const OQTT_PARAM_B_G: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_B_G);
pub const OQTT_PARAM_W_POP: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_POP);
pub const OQTT_PARAM_LOG_GAMMA: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_LOG_GAMMA);
pub const OQTT_PARAM_B_POP: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_B_POP);
pub const OQTT_PARAM_W_OUT: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_W_OUT);
pub const OQTT_PARAM_B_OUT: c_int = @intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_B_OUT);
pub const OQTT_PARAM_COUNT: usize = @intCast(@intFromEnum(OsaiQuartzTtParamId.OQTT_PARAM_COUNT));

const PARAM_NAMES = [OQTT_PARAM_COUNT][]const u8{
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

pub const OsaiQuartzTtConfig = extern struct {
    device_id: i32,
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
    math_fidelity: i32,
    use_trace: i32,
    beta_tick: f32,
    beta_effort: f32,
    pop_threshold: f32,
    rms_eps: f32,
    settle_eps: f32,
};

pub const OsaiQuartzTtDeviceInfo = extern struct {
    name: [128]u8,
    grid_x: i32,
    grid_y: i32,
    tensix_cores: i32,
    num_dram_channels: i32,
    ai_clock_mhz: i32,
    dram_gb: f64,
};

pub const OsaiQuartzTtMetrics = extern struct {
    loss: f64,
    ce_loss: f64,
    mean_ticks: f64,
    mean_effort: f64,
    mean_settle: f64,
    accuracy: f64,
    active_tokens: u64,
    grad_norm: f32,
};

pub const OsaiQuartzTtDiagnostics = extern struct {
    gamma: f32,
    lambdas: [16]f32,
    decays: [32]f32,
    n_scales: i32,
    h_ep: i32,
};

pub const OsaiQuartzTtPopResult = extern struct {
    token: u32,
    ticks_used: i32,
    mean_effort: f32,
    final_settle: f32,
    final_hazard: f32,
};

pub const OsaiQuartzTtCtx = opaque {};

// Context lifecycle & info
extern "c" fn osai_quartz_tt_create(cfg: *const OsaiQuartzTtConfig, out_err: *c_int) ?*OsaiQuartzTtCtx;
extern "c" fn osai_quartz_tt_destroy(ctx: *OsaiQuartzTtCtx) void;
extern "c" fn osai_quartz_tt_last_error() ?[*:0]const u8;
extern "c" fn osai_quartz_tt_device_info(ctx: *const OsaiQuartzTtCtx, out_info: *OsaiQuartzTtDeviceInfo) c_int;
extern "c" fn osai_quartz_tt_dram_bytes(ctx: *const OsaiQuartzTtCtx) u64;
extern "c" fn osai_quartz_tt_sync(ctx: *OsaiQuartzTtCtx) c_int;

// Parameter / gradient / config I/O
extern "c" fn osai_quartz_tt_param_len(ctx: *const OsaiQuartzTtCtx, param_id: c_int, out_len: *usize) c_int;
extern "c" fn osai_quartz_tt_set_param_f32(ctx: *OsaiQuartzTtCtx, param_id: c_int, host_src: [*]const f32, n: usize) c_int;
extern "c" fn osai_quartz_tt_get_param_f32(ctx: *const OsaiQuartzTtCtx, param_id: c_int, host_dst: [*]f32, n: usize) c_int;
extern "c" fn osai_quartz_tt_get_grad_f32(ctx: *const OsaiQuartzTtCtx, param_id: c_int, host_dst: [*]f32, n: usize) c_int;
extern "c" fn osai_quartz_tt_set_metabolic(ctx: *OsaiQuartzTtCtx, beta_tick: f32, beta_effort: f32) c_int;
extern "c" fn osai_quartz_tt_set_precision(ctx: *OsaiQuartzTtCtx, precision: c_int, math_fidelity: c_int) c_int;
extern "c" fn osai_quartz_tt_sync_working_weights(ctx: *OsaiQuartzTtCtx) c_int;
extern "c" fn osai_quartz_tt_get_diagnostics(ctx: *const OsaiQuartzTtCtx, out_diag: *OsaiQuartzTtDiagnostics) c_int;
extern "c" fn osai_quartz_tt_get_metrics(ctx: *const OsaiQuartzTtCtx, out_metrics: *OsaiQuartzTtMetrics) c_int;
extern "c" fn osai_quartz_tt_get_last_tick_stats(
    ctx: *OsaiQuartzTtCtx,
    host_z_next_k: ?[*]f32,
    host_effort_k: ?[*]f32,
    host_settle_k: ?[*]f32,
    host_hazard_k: ?[*]f32,
    host_p_pop_k: ?[*]f32,
    host_ce_k: ?[*]f32,
    max_bt: c_int,
) c_int;

// Training loop ops
extern "c" fn osai_quartz_tt_zero_grad(ctx: *OsaiQuartzTtCtx) c_int;
extern "c" fn osai_quartz_tt_upload_batch(
    ctx: *OsaiQuartzTtCtx,
    host_inputs: [*]const u32,
    host_targets: [*]const u32,
    batch_size: c_int,
    seq_len: c_int,
) c_int;
extern "c" fn osai_quartz_tt_forward(ctx: *OsaiQuartzTtCtx, batch_size: c_int, seq_len: c_int, compute_loss: c_int) c_int;
extern "c" fn osai_quartz_tt_backward(ctx: *OsaiQuartzTtCtx, batch_size: c_int, seq_len: c_int, loss_scale_override: f32) c_int;
extern "c" fn osai_quartz_tt_adamw_step(
    ctx: *OsaiQuartzTtCtx,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    max_grad_norm: f32,
) c_int;
extern "c" fn osai_quartz_tt_get_grad_norm(ctx: *OsaiQuartzTtCtx, out_norm: *f32) c_int;

// Streaming 1-token FSM inference
extern "c" fn osai_quartz_tt_infer_reset(ctx: *OsaiQuartzTtCtx) c_int;
extern "c" fn osai_quartz_tt_infer_step(
    ctx: *OsaiQuartzTtCtx,
    token_in: u32,
    max_infer_ticks: c_int,
    out_res: *OsaiQuartzTtPopResult,
    host_out_logits: ?[*]f32,
) c_int;
extern "c" fn osai_quartz_tt_infer_step_trace(
    ctx: *OsaiQuartzTtCtx,
    token_in: u32,
    n_ticks: c_int,
    host_z_next: ?[*]f32,
    host_effort: ?[*]f32,
    host_settle: ?[*]f32,
    host_hazard: ?[*]f32,
    host_logits: ?[*]f32,
) c_int;

// =============================================================================
// Blackhole p150a Physics & Precision/Fidelity Helpers
// =============================================================================

pub fn precisionName(precision: c_int) []const u8 {
    return switch (precision) {
        PREC_BF16 => "BF16",
        PREC_BFP8 => "BFP8_B",
        PREC_BFP4 => "BFP4_B",
        else => "UNKNOWN",
    };
}

pub fn precisionCliName(precision: c_int) []const u8 {
    return switch (precision) {
        PREC_BF16 => "bf16",
        PREC_BFP8 => "bfp8",
        PREC_BFP4 => "bfp4",
        else => "unknown",
    };
}

pub fn fidelityName(fidelity: c_int) []const u8 {
    return switch (fidelity) {
        FID_LOFI => "LoFi",
        FID_HIFI2 => "HiFi2",
        FID_HIFI3 => "HiFi3",
        FID_HIFI4 => "HiFi4",
        else => "UNKNOWN",
    };
}

pub fn fidelityCliName(fidelity: c_int) []const u8 {
    return switch (fidelity) {
        FID_LOFI => "lofi",
        FID_HIFI2 => "hifi2",
        FID_HIFI3 => "hifi3",
        FID_HIFI4 => "hifi4",
        else => "unknown",
    };
}

pub const MathFidelityChoice = enum {
    auto,
    lofi,
    hifi2,
    hifi3,
    hifi4,
};

pub fn resolveMathFidelity(precision: c_int, choice: MathFidelityChoice) c_int {
    return switch (choice) {
        .auto => switch (precision) {
            PREC_BF16 => FID_HIFI4,
            PREC_BFP8 => FID_HIFI2,
            PREC_BFP4 => FID_LOFI,
            else => FID_HIFI4,
        },
        .lofi => FID_LOFI,
        .hifi2 => FID_HIFI2,
        .hifi3 => FID_HIFI3,
        .hifi4 => FID_HIFI4,
    };
}

/// Exact Blackhole Tensix FPU throughput per core per cycle:
///   LoFi  = 4096 FLOPs/core/cycle
///   HiFi2 = 2048 FLOPs/core/cycle
///   HiFi3 = 1365 FLOPs/core/cycle
///   HiFi4 = 1024 FLOPs/core/cycle
pub fn blackholeFlopsPerCorePerCycle(math_fidelity: c_int) f64 {
    return switch (math_fidelity) {
        FID_LOFI => 4096.0,
        FID_HIFI2 => 2048.0,
        FID_HIFI3 => 1365.0,
        FID_HIFI4 => 1024.0,
        else => 1024.0,
    };
}

/// Exact peak TFLOPS for Blackhole geometry reported by osai_quartz_tt_device_info:
///   tensix_cores * flops_per_core_per_cycle * ai_clock_mhz / 1e6
/// On p150a (110 cores @ 1350 MHz):
///   HiFi4 = 152.064 TFLOPS, HiFi3 = 202.7025 TFLOPS,
///   HiFi2 = 304.128 TFLOPS, LoFi  = 608.256 TFLOPS.
pub fn blackholePeakTflops(tensix_cores: i32, ai_clock_mhz: i32, math_fidelity: c_int) f64 {
    if (tensix_cores <= 0 or ai_clock_mhz <= 0) return 0.0;
    return @as(f64, @floatFromInt(tensix_cores)) *
        blackholeFlopsPerCorePerCycle(math_fidelity) *
        @as(f64, @floatFromInt(ai_clock_mhz)) / 1e6;
}

fn deviceNameSlice(info: *const OsaiQuartzTtDeviceInfo) []const u8 {
    return std.mem.sliceTo(&info.name, 0);
}

fn lastErrorSlice() []const u8 {
    const ptr = osai_quartz_tt_last_error() orelse return "<none>";
    return std.mem.span(ptr);
}

fn checkRc(rc: c_int, label: []const u8) !void {
    if (rc != 0) {
        std.debug.print("TT call failed ({s}): rc={d} err={s}\n", .{ label, rc, lastErrorSlice() });
        return error.TenstorrentError;
    }
}

// =============================================================================
// Deterministic SplitMix64 PRNG & Initialization (matches Quartz v0.1/v0.2)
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

fn f32SliceToF64(allocator: Allocator, src: []const f32) ![]f64 {
    const out = try allocator.alloc(f64, src.len);
    for (src, out) |s, *d| d.* = @floatCast(s);
    return out;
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

fn computeParamStats(cfg: OsaiQuartzTtConfig) ParamStats {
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
    const per_tick_ep: f64 = @as(f64, @floatFromInt(cfg.max_seq_len)) * @as(f64, @floatFromInt(dk + dv));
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

fn paramExpectedLen(cfg: OsaiQuartzTtConfig, id: usize) usize {
    const v: usize = @intCast(cfg.vocab_size);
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
    const d_pk_h = dk / (2 * hlt);
    const d_v_lt = dv / hlt;
    const d_eff = dz + dv + dp;
    const d_inp = dz + 2 * dv + dp;

    return switch (id) {
        0 => v * dm, // EMBED
        1 => ns, // LOGIT_LAMBDA
        2 => ns * dm, // SCALE_MIX
        3 => dm * 2 * dm, // W_BIND
        4 => dm, // B_BIND
        5 => dk * dm, // W_K
        6 => dv * dm, // W_V
        7 => dz * dm, // W_SEED
        8 => hep, // LOG_DECAY
        9 => hlt * g * d_pk_h, // LTM_K1
        10 => hlt * g * d_pk_h, // LTM_K2
        11 => hlt * g * g * d_v_lt, // LTM_VMEM
        12 => dk * dz, // W_QEP
        13 => dk * dz, // W_QLT
        14 => d_eff, // W_E
        15 => 1, // B_E
        16 => if (d_ode == 0) dz * d_inp else d_ode * d_inp, // W_C1
        17 => if (d_ode == 0) dz else d_ode, // B_C1
        18 => if (d_ode == 0) 0 else dz * d_ode, // W_C2
        19 => if (d_ode == 0) 0 else dz, // B_C2
        20 => dz * d_inp, // W_G
        21 => dz, // B_G
        22 => dz, // W_POP
        23 => 1, // LOG_GAMMA
        24 => 1, // B_POP
        25 => if (cfg.tie_embed != 0) 0 else v * dz, // W_OUT
        26 => v, // B_OUT
        else => unreachable,
    };
}

fn freeParamBuffersF32(allocator: Allocator, params: *[OQTT_PARAM_COUNT][]f32) void {
    for (0..OQTT_PARAM_COUNT) |id| allocator.free(params[id]);
}

/// Generates deterministic Quartz v0.1/v0.2 weights matching cuda_engine.zig
/// RNG call-for-call so cross-backend parity starts from identical weights.
fn generateInitialWeightsF32(allocator: Allocator, cfg: OsaiQuartzTtConfig, seed: u64) ![OQTT_PARAM_COUNT][]f32 {
    var rng = SplitMix64.init(seed);
    var out: [OQTT_PARAM_COUNT][]f32 = undefined;
    var allocated: usize = 0;
    errdefer {
        for (0..allocated) |id| allocator.free(out[id]);
    }
    for (0..OQTT_PARAM_COUNT) |id| {
        out[id] = try allocator.alloc(f32, paramExpectedLen(cfg, id));
        allocated += 1;
    }

    const dm: usize = @intCast(cfg.d_mem);
    const ns: usize = @intCast(cfg.n_scales);
    const dk: usize = @intCast(cfg.d_k);
    const dv: usize = @intCast(cfg.d_v);
    const dz: usize = @intCast(cfg.d_z);
    const d_ode: usize = @intCast(cfg.d_ode);
    const dp: usize = @intCast(cfg.d_phase);
    const hep: usize = @intCast(cfg.h_ep);
    const hlt: usize = @intCast(cfg.h_lt);
    const v: usize = @intCast(cfg.vocab_size);
    const d_pk_h = dk / (2 * hlt);
    const d_v_lt = dv / hlt;
    const d_eff = dz + dv + dp;
    const d_inp = dz + 2 * dv + dp;

    // 1. Embed
    normalFillF32(out[0], &rng, 0.5 / @sqrt(@as(f64, @floatFromInt(dm))));

    // 2. logit_lambda
    if (ns == 4) {
        const defs = [_]f64{ 0.35, 0.70, 0.90, 0.97 };
        for (defs, 0..) |lam, s| out[1][s] = @floatCast(logit64(lam));
    } else if (ns == 1) {
        out[1][0] = @floatCast(logit64(0.70));
    } else {
        const lo = logit64(0.35);
        const hi = logit64(0.97);
        for (0..ns) |s| {
            const frac = @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(ns - 1));
            out[1][s] = @floatCast(lo + frac * (hi - lo));
        }
    }

    // 3. scale_mix
    @memset(out[2], @floatCast(1.0 / @as(f64, @floatFromInt(ns))));

    // 4. w_bind, b_bind, w_k, w_v, w_seed
    xavierFillF32(out[3], &rng, 2 * dm, dm);
    @memset(out[4], 0);
    xavierFillF32(out[5], &rng, dm, dk);
    xavierFillF32(out[6], &rng, dm, dv);
    xavierFillF32(out[7], &rng, dm, dz);
    for (out[7]) |*x| x.* *= 0.5;

    // 5. Episodic log_decay
    if (hep == 1) {
        out[8][0] = @floatCast(@log(0.05));
    } else {
        const lo = @log(0.01);
        const hi = @log(0.25);
        for (0..hep) |h| {
            const frac = @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(hep - 1));
            out[8][h] = @floatCast(lo + frac * (hi - lo));
        }
    }

    // 6. LTM k1, k2, v_mem
    const k_std = 1.0 / @sqrt(@as(f64, @floatFromInt(d_pk_h)));
    normalFillF32(out[9], &rng, k_std);
    normalFillF32(out[10], &rng, k_std);
    normalFillF32(out[11], &rng, 0.25 / @sqrt(@as(f64, @floatFromInt(d_v_lt))));

    // 7. Loop
    xavierFillF32(out[12], &rng, dz, dk);
    xavierFillF32(out[13], &rng, dz, dk);
    normalFillF32(out[14], &rng, 0.25 / @sqrt(@as(f64, @floatFromInt(d_eff))));
    out[15][0] = -0.5;

    if (d_ode == 0) {
        xavierFillF32(out[16], &rng, d_inp, dz);
        @memset(out[17], 0);
    } else {
        xavierFillF32(out[16], &rng, d_inp, d_ode);
        @memset(out[17], 0);
        xavierFillF32(out[18], &rng, d_ode, dz);
        @memset(out[19], 0);
    }

    xavierFillF32(out[20], &rng, d_inp, dz);
    @memset(out[21], -0.25);
    normalFillF32(out[22], &rng, 0.2 / @sqrt(@as(f64, @floatFromInt(dz))));
    out[23][0] = @floatCast(@log(2.0));
    out[24][0] = 0.0;

    if (cfg.tie_embed == 0) {
        xavierFillF32(out[25], &rng, dz, v);
    }
    @memset(out[26], 0);

    return out;
}

fn initModelWeightsOnDevice(allocator: Allocator, ctx: *OsaiQuartzTtCtx, cfg: OsaiQuartzTtConfig, seed: u64) !void {
    var params = try generateInitialWeightsF32(allocator, cfg, seed);
    defer freeParamBuffersF32(allocator, &params);
    for (0..OQTT_PARAM_COUNT) |id| {
        if (params[id].len == 0) continue;
        try checkRc(osai_quartz_tt_set_param_f32(ctx, @intCast(id), params[id].ptr, params[id].len), PARAM_NAMES[id]);
    }
    try checkRc(osai_quartz_tt_sync_working_weights(ctx), "sync_working_weights");
    try checkRc(osai_quartz_tt_sync(ctx), "init_sync");
}

// =============================================================================
// Self-Contained Pure-Zig FP64 Quartz v0.1/v0.2 Reference (for --parity-check)
// =============================================================================

const RefQuartz = struct {
    allocator: Allocator,
    cfg: OsaiQuartzTtConfig,
    p: [OQTT_PARAM_COUNT][]f64,
    g: [OQTT_PARAM_COUNT][]f64,

    fn initFromDevice(allocator: Allocator, ctx: *OsaiQuartzTtCtx, cfg: OsaiQuartzTtConfig) !RefQuartz {
        var p: [OQTT_PARAM_COUNT][]f64 = undefined;
        var g: [OQTT_PARAM_COUNT][]f64 = undefined;
        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |id| {
                allocator.free(p[id]);
                allocator.free(g[id]);
            }
        }
        for (0..OQTT_PARAM_COUNT) |id| {
            var n: usize = 0;
            try checkRc(osai_quartz_tt_param_len(ctx, @intCast(id), &n), "param_len");
            const expected = paramExpectedLen(cfg, id);
            if (n != expected) {
                std.debug.print("PARAM LEN MISMATCH [{s}]: device={d} expected={d}\n", .{ PARAM_NAMES[id], n, expected });
                return error.ParityFailed;
            }
            p[id] = try allocator.alloc(f64, n);
            errdefer allocator.free(p[id]);
            g[id] = try allocator.alloc(f64, n);
            allocated += 1;
            @memset(g[id], 0);
            if (n > 0) {
                const tmp = try allocator.alloc(f32, n);
                defer allocator.free(tmp);
                try checkRc(osai_quartz_tt_get_param_f32(ctx, @intCast(id), tmp.ptr, n), "get_param");
                for (tmp, p[id]) |s, *d| d.* = @floatCast(s);
            }
        }
        return .{ .allocator = allocator, .cfg = cfg, .p = p, .g = g };
    }

    fn initFromSeed(allocator: Allocator, cfg: OsaiQuartzTtConfig, seed: u64) !RefQuartz {
        var f32_params = try generateInitialWeightsF32(allocator, cfg, seed);
        defer freeParamBuffersF32(allocator, &f32_params);
        var p: [OQTT_PARAM_COUNT][]f64 = undefined;
        var g: [OQTT_PARAM_COUNT][]f64 = undefined;
        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |id| {
                allocator.free(p[id]);
                allocator.free(g[id]);
            }
        }
        for (0..OQTT_PARAM_COUNT) |id| {
            const n = f32_params[id].len;
            p[id] = try allocator.alloc(f64, n);
            errdefer allocator.free(p[id]);
            g[id] = try allocator.alloc(f64, n);
            allocated += 1;
            @memset(g[id], 0);
            for (f32_params[id], p[id]) |s, *d| d.* = @floatCast(s);
        }
        return .{ .allocator = allocator, .cfg = cfg, .p = p, .g = g };
    }

    fn deinit(self: *RefQuartz) void {
        for (0..OQTT_PARAM_COUNT) |id| {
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

        fn deinit(self: *const ForwardMetrics, allocator: Allocator) void {
            allocator.free(self.z_next_k);
            allocator.free(self.logits_0_0);
            allocator.free(self.effort_k);
            allocator.free(self.settle_k);
            allocator.free(self.hazard_k);
        }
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
        const w_out = if (c.tie_embed != 0) self.p[OQTT_PARAM_EMBED] else self.p[OQTT_PARAM_W_OUT];
        const dw_out = if (c.tie_embed != 0) self.g[OQTT_PARAM_EMBED] else self.g[OQTT_PARAM_W_OUT];

        for (0..OQTT_PARAM_COUNT) |id| @memset(self.g[id], 0);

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
        for (0..ns) |s| lambdas[s] = sigmoid64(self.p[OQTT_PARAM_LOGIT_LAMBDA][s]);

        for (0..B) |b| {
            for (0..T) |t| {
                const bt = b * T + t;
                const tok: usize = inputs[bt];
                const e_t = self.p[OQTT_PARAM_EMBED][tok * dm .. (tok + 1) * dm];
                const bi = bind_in[bt * 2 * dm .. (bt + 1) * 2 * dm];
                @memcpy(bi[0..dm], e_t);
                @memset(bi[dm .. 2 * dm], 0);
                for (0..ns) |s| {
                    const lam = lambdas[s];
                    for (0..dm) |d| {
                        const prev = if (t == 0) 0.0 else s_all[(bt - 1) * ns * dm + s * dm + d];
                        const val = lam * prev + (1.0 - lam) * e_t[d];
                        s_all[bt * ns * dm + s * dm + d] = val;
                        bi[dm + d] += self.p[OQTT_PARAM_SCALE_MIX][s * dm + d] * val;
                    }
                }
                const u_t = u_all[bt * dm .. (bt + 1) * dm];
                matVec(self.p[OQTT_PARAM_W_BIND], self.p[OQTT_PARAM_B_BIND], bi, u_t);
                for (u_t) |*x| x.* = std.math.tanh(x.*);
                matVec(self.p[OQTT_PARAM_W_K], null, u_t, tape_k[bt * dk .. (bt + 1) * dk]);
                matVec(self.p[OQTT_PARAM_W_V], null, u_t, tape_v[bt * dv .. (bt + 1) * dv]);
                matVec(self.p[OQTT_PARAM_W_SEED], null, u_t, z0[bt * dz .. (bt + 1) * dz]);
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
        errdefer a.free(eff_a);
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
        errdefer a.free(z_next_a);
        const dzn_a = try a.alloc(f64, kmax * BT);
        defer a.free(dzn_a);
        const zn_a = try a.alloc(f64, kmax * BT);
        defer a.free(zn_a);
        const settle_a = try a.alloc(f64, kmax * BT);
        errdefer a.free(settle_a);
        const hazard_a = try a.alloc(f64, kmax * BT);
        errdefer a.free(hazard_a);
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
        errdefer a.free(logits_0_0);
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
        const gamma = @exp(self.p[OQTT_PARAM_LOG_GAMMA][0]);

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
                    matVec(self.p[OQTT_PARAM_W_QEP], null, zh, qep);
                    const rep = r_ep_a[kbt * dv .. (kbt + 1) * dv];
                    @memset(rep, 0);
                    for (0..hep) |h| {
                        const dec = @exp(self.p[OQTT_PARAM_LOG_DECAY][h]);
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
                    var eff_logit = self.p[OQTT_PARAM_B_E][0];
                    for (0..dz) |d| eff_logit += self.p[OQTT_PARAM_W_E][d] * zh[d];
                    for (0..dv) |d| eff_logit += self.p[OQTT_PARAM_W_E][dz + d] * rep[d];
                    for (0..dp) |d| eff_logit += self.p[OQTT_PARAM_W_E][dz + dv + d] * phi[d];
                    const eff = sigmoid64(eff_logit);
                    eff_a[kbt] = eff;

                    // LTM sparse read
                    const qlt = q_lt_a[kbt * dk .. (kbt + 1) * dk];
                    matVec(self.p[OQTT_PARAM_W_QLT], null, zh, qlt);
                    const rlt = r_lt_raw_a[kbt * dv .. (kbt + 1) * dv];
                    @memset(rlt, 0);
                    for (0..hlt) |h| {
                        const q1 = qlt[h * 2 * d_pk_h .. h * 2 * d_pk_h + d_pk_h];
                        const q2 = qlt[h * 2 * d_pk_h + d_pk_h .. (h + 1) * 2 * d_pk_h];
                        const k1h = self.p[OQTT_PARAM_LTM_K1][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const k2h = self.p[OQTT_PARAM_LTM_K2][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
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
                        const vh = self.p[OQTT_PARAM_LTM_VMEM][h * g_sz * g_sz * d_v_lt .. (h + 1) * g_sz * g_sz * d_v_lt];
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
                        matVec(self.p[OQTT_PARAM_W_C1], self.p[OQTT_PARAM_B_C1], inp, cand);
                    } else {
                        const hp = ode_hpre_a[kbt * d_ode .. (kbt + 1) * d_ode];
                        const hh = ode_h_a[kbt * d_ode .. (kbt + 1) * d_ode];
                        matVec(self.p[OQTT_PARAM_W_C1], self.p[OQTT_PARAM_B_C1], inp, hp);
                        for (hp, hh) |x, *o| o.* = silu64(x);
                        matVec(self.p[OQTT_PARAM_W_C2], self.p[OQTT_PARAM_B_C2], hh, cand);
                    }
                    const gate = gate_a[kbt * dz .. (kbt + 1) * dz];
                    matVec(self.p[OQTT_PARAM_W_G], self.p[OQTT_PARAM_B_G], inp, gate);
                    const dzv = dz_a[kbt * dz .. (kbt + 1) * dz];
                    const zn = z_next_a[kbt * dz .. (kbt + 1) * dz];
                    var dz_sq: f64 = 0.0;
                    var z_sq: f64 = 0.0;
                    var pop_dot = self.p[OQTT_PARAM_B_POP][0];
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
                        pop_dot += self.p[OQTT_PARAM_W_POP][d] * zv_n;
                    }
                    dzn_a[kbt] = @sqrt(dz_sq);
                    zn_a[kbt] = @sqrt(z_sq);
                    settle_a[kbt] = dzn_a[kbt] / (zn_a[kbt] + settle_eps);
                    hazard_a[kbt] = sigmoid64(pop_dot - gamma * settle_a[kbt]);

                    // Output head
                    const zoh = z_out_hat_a[kbt * dz .. (kbt + 1) * dz];
                    inv_rms_out_a[kbt] = rmsNormFwd(zn, zoh, rms_eps);
                    matVec(w_out, self.p[OQTT_PARAM_B_OUT], zoh, logits_tmp);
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
                        matVecBwd(w_out, z_out_hat_a[kbt * dz .. (kbt + 1) * dz], d_logits, dw_out, self.g[OQTT_PARAM_B_OUT], d_zoh);
                        rmsNormBwd(z_next_a[kbt * dz .. (kbt + 1) * dz], inv_rms_out_a[kbt], d_zoh, dzc);
                    }

                    // ODE + fire bwd
                    const hz = hazard_a[kbt];
                    const d_pl = d_h_a[kbt] * hz * (1.0 - hz);
                    const zn = z_next_a[kbt * dz .. (kbt + 1) * dz];
                    for (0..dz) |d| {
                        self.g[OQTT_PARAM_W_POP][d] += d_pl * zn[d];
                        dzc[d] += d_pl * self.p[OQTT_PARAM_W_POP][d];
                    }
                    self.g[OQTT_PARAM_LOG_GAMMA][0] += d_pl * (-gamma * settle_a[kbt]);
                    self.g[OQTT_PARAM_B_POP][0] += d_pl;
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
                    matVecBwd(self.p[OQTT_PARAM_W_G], inp, d_gpre, self.g[OQTT_PARAM_W_G], self.g[OQTT_PARAM_B_G], d_inp_v);
                    if (d_ode == 0) {
                        matVecBwd(self.p[OQTT_PARAM_W_C1], inp, d_cpre, self.g[OQTT_PARAM_W_C1], self.g[OQTT_PARAM_B_C1], d_inp_v);
                    } else {
                        const hh = ode_h_a[kbt * d_ode .. (kbt + 1) * d_ode];
                        const hp = ode_hpre_a[kbt * d_ode .. (kbt + 1) * d_ode];
                        @memset(d_h_v, 0);
                        matVecBwd(self.p[OQTT_PARAM_W_C2], hh, d_cpre, self.g[OQTT_PARAM_W_C2], self.g[OQTT_PARAM_B_C2], d_h_v);
                        for (0..d_ode) |d| {
                            const s = sigmoid64(hp[d]);
                            d_hpre_v[d] = d_h_v[d] * s * (1.0 + hp[d] * (1.0 - s));
                        }
                        matVecBwd(self.p[OQTT_PARAM_W_C1], inp, d_hpre_v, self.g[OQTT_PARAM_W_C1], self.g[OQTT_PARAM_B_C1], d_inp_v);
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
                        const vh = self.p[OQTT_PARAM_LTM_VMEM][h * g_sz * g_sz * d_v_lt .. (h + 1) * g_sz * g_sz * d_v_lt];
                        const dvh = self.g[OQTT_PARAM_LTM_VMEM][h * g_sz * g_sz * d_v_lt .. (h + 1) * g_sz * g_sz * d_v_lt];
                        const k1h = self.p[OQTT_PARAM_LTM_K1][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const k2h = self.p[OQTT_PARAM_LTM_K2][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const dk1h = self.g[OQTT_PARAM_LTM_K1][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
                        const dk2h = self.g[OQTT_PARAM_LTM_K2][h * g_sz * d_pk_h .. (h + 1) * g_sz * d_pk_h];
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
                    matVecBwd(self.p[OQTT_PARAM_W_QLT], zh, d_qlt, self.g[OQTT_PARAM_W_QLT], null, d_zh);

                    // Effort bwd
                    const d_el = d_effort * eff * (1.0 - eff);
                    self.g[OQTT_PARAM_B_E][0] += d_el;
                    const rep = r_ep_a[kbt * dv .. (kbt + 1) * dv];
                    for (0..dz) |d| {
                        self.g[OQTT_PARAM_W_E][d] += d_el * zh[d];
                        d_zh[d] += d_el * self.p[OQTT_PARAM_W_E][d];
                    }
                    for (0..dv) |d| {
                        self.g[OQTT_PARAM_W_E][dz + d] += d_el * rep[d];
                        d_rep[d] += d_el * self.p[OQTT_PARAM_W_E][dz + d];
                    }
                    for (0..dp) |d| self.g[OQTT_PARAM_W_E][dz + dv + d] += d_el * phi[d];

                    // Episodic bwd
                    const qep = q_ep_a[kbt * dk .. (kbt + 1) * dk];
                    @memset(d_qep, 0);
                    for (0..hep) |h| {
                        const dec = @exp(self.p[OQTT_PARAM_LOG_DECAY][h]);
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
                        self.g[OQTT_PARAM_LOG_DECAY][h] += d_dec * dec;
                    }
                    matVecBwd(self.p[OQTT_PARAM_W_QEP], zh, d_qep, self.g[OQTT_PARAM_W_QEP], null, d_zh);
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
                const e_t = self.p[OQTT_PARAM_EMBED][tok * dm .. (tok + 1) * dm];
                const u_t = u_all[bt * dm .. (bt + 1) * dm];
                @memset(d_u, 0);
                matVecBwd(self.p[OQTT_PARAM_W_K], u_t, d_tk[bt * dk .. (bt + 1) * dk], self.g[OQTT_PARAM_W_K], null, d_u);
                matVecBwd(self.p[OQTT_PARAM_W_V], u_t, d_tv[bt * dv .. (bt + 1) * dv], self.g[OQTT_PARAM_W_V], null, d_u);
                matVecBwd(self.p[OQTT_PARAM_W_SEED], u_t, d_z_carry[bt * dz .. (bt + 1) * dz], self.g[OQTT_PARAM_W_SEED], null, d_u);
                for (0..dm) |d| d_u[d] *= (1.0 - u_t[d] * u_t[d]);
                @memset(d_bi, 0);
                matVecBwd(self.p[OQTT_PARAM_W_BIND], bind_in[bt * 2 * dm .. (bt + 1) * 2 * dm], d_u, self.g[OQTT_PARAM_W_BIND], self.g[OQTT_PARAM_B_BIND], d_bi);
                const de = d_bi[0..dm];
                const dc = d_bi[dm .. 2 * dm];
                for (0..ns) |s| {
                    const lam = lambdas[s];
                    for (0..dm) |d| {
                        const sv = s_all[bt * ns * dm + s * dm + d];
                        const sp = if (t == 0) 0.0 else s_all[(bt - 1) * ns * dm + s * dm + d];
                        self.g[OQTT_PARAM_SCALE_MIX][s * dm + d] += dc[d] * sv;
                        const ds_tot = ds_carry[s * dm + d] + dc[d] * self.p[OQTT_PARAM_SCALE_MIX][s * dm + d];
                        d_lam[s] += ds_tot * (sp - e_t[d]);
                        de[d] += ds_tot * (1.0 - lam);
                        ds_carry[s * dm + d] = ds_tot * lam;
                    }
                }
                for (0..dm) |d| self.g[OQTT_PARAM_EMBED][tok * dm + d] += de[d];
            }
        }
        for (0..ns) |s| self.g[OQTT_PARAM_LOGIT_LAMBDA][s] += d_lam[s] * lambdas[s] * (1.0 - lambdas[s]);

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
// Comprehensive Blackhole Parity Suite (--parity-check)
// =============================================================================

const ParityPolicy = struct {
    min_cos_cont: f64,
    min_cos_ltm_boundary: f64,
    loss_tol: f64,
    fsm_z_tol: f64,
    fsm_hz_tol: f64,
    check_zero_leak_vs_ref: bool,
    note: []const u8,
};

fn isLtmBoundaryParam(id: usize) bool {
    return id == OQTT_PARAM_LTM_K1 or
        id == OQTT_PARAM_LTM_K2 or
        id == OQTT_PARAM_LTM_VMEM or
        id == OQTT_PARAM_W_QLT;
}

fn runEndToEndParity(
    allocator: Allocator,
    label: []const u8,
    cfg: OsaiQuartzTtConfig,
    inputs: []const u32,
    targets: []const u32,
    policy: ParityPolicy,
) !void {
    const B: usize = @intCast(cfg.max_batch);
    const T: usize = @intCast(cfg.max_seq_len);
    const BT = B * T;

    var cerr: c_int = 0;
    const ctx = osai_quartz_tt_create(&cfg, &cerr) orelse {
        std.debug.print("TT create failed ({s}): err={d} msg={s}\n", .{ label, cerr, lastErrorSlice() });
        return error.CreateFailed;
    };
    defer osai_quartz_tt_destroy(ctx);
    try initModelWeightsOnDevice(allocator, ctx, cfg, 0x5155_4152_545A_3032);

    var ref = try RefQuartz.initFromDevice(allocator, ctx, cfg);
    defer ref.deinit();
    const ref_m = try ref.forwardBackward(inputs, targets, B, T);
    defer ref_m.deinit(allocator);

    try checkRc(osai_quartz_tt_zero_grad(ctx), "zero_grad");
    try checkRc(osai_quartz_tt_upload_batch(ctx, inputs.ptr, targets.ptr, @intCast(B), @intCast(T)), "upload");
    try checkRc(osai_quartz_tt_forward(ctx, @intCast(B), @intCast(T), 1), "forward");
    var tm: OsaiQuartzTtMetrics = undefined;
    try checkRc(osai_quartz_tt_get_metrics(ctx, &tm), "get_metrics");
    try checkRc(osai_quartz_tt_backward(ctx, @intCast(B), @intCast(T), 0.0), "backward");
    try checkRc(osai_quartz_tt_sync(ctx), "sync");

    const loss_diff = @abs(tm.loss - ref_m.loss);
    const ce_diff = @abs(tm.ce_loss - ref_m.ce_loss);
    const tk_diff = @abs(tm.mean_ticks - ref_m.mean_ticks);
    const ef_diff = @abs(tm.mean_effort - ref_m.mean_effort);
    std.debug.print("[E2E {s}] loss tt={d:.6} ref={d:.6} diff={d:.6} | ce diff={d:.6} | ticks diff={d:.6} | eff diff={d:.6}\n", .{
        label, tm.loss, ref_m.loss, loss_diff, ce_diff, tk_diff, ef_diff,
    });
    if (loss_diff > policy.loss_tol or ce_diff > policy.loss_tol) {
        std.debug.print("  FAIL: loss/ce diff exceeded tol={d:.4}\n", .{policy.loss_tol});
        return error.ParityFailed;
    }

    // Check every one of the 27 parameter gradients.
    var failures: usize = 0;
    var min_cont_seen: f64 = 1.0;
    var min_bnd_seen: f64 = 1.0;
    var min_cont_name: []const u8 = "-";
    var min_bnd_name: []const u8 = "-";
    var leaked_rows: usize = 0;
    for (0..OQTT_PARAM_COUNT) |id| {
        const n = ref.g[id].len;
        if (n == 0) continue;
        const gf32 = try allocator.alloc(f32, n);
        defer allocator.free(gf32);
        try checkRc(osai_quartz_tt_get_grad_f32(ctx, @intCast(id), gf32.ptr, n), "get_grad");
        const gf64 = try f32SliceToF64(allocator, gf32);
        defer allocator.free(gf64);

        var ref_norm: f64 = 0.0;
        var tt_norm: f64 = 0.0;
        for (ref.g[id], gf64) |rv, tv| {
            ref_norm += rv * rv;
            tt_norm += tv * tv;
        }
        ref_norm = @sqrt(ref_norm);
        tt_norm = @sqrt(tt_norm);

        // Verify sparse LTM gradient locality: zero rows in ref must stay zero on device.
        if (id == OQTT_PARAM_LTM_VMEM and policy.check_zero_leak_vs_ref) {
            const d_v_lt: usize = @intCast(@divExact(cfg.d_v, cfg.h_lt));
            const n_rows = n / d_v_lt;
            var leaked: usize = 0;
            for (0..n_rows) |r| {
                var rn: f64 = 0.0;
                var tn: f64 = 0.0;
                for (0..d_v_lt) |d| {
                    rn += @abs(ref.g[id][r * d_v_lt + d]);
                    tn += @abs(gf64[r * d_v_lt + d]);
                }
                if (rn == 0.0 and tn > 0.0) leaked += 1;
            }
            leaked_rows = leaked;
            if (leaked > 0) {
                std.debug.print("  FAIL: LTM sparse grad leaked into {d} untouched rows!\n", .{leaked});
                failures += 1;
            }
        }

        if (ref_norm < 1e-10 and tt_norm < 1e-8) continue;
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
        const pass = if (n <= 4 and ref_norm > 0 and tt_norm > 0)
            (cos >= min_cos or (cos >= 0.90 and @abs(tt_norm - ref_norm) / @max(ref_norm, 1e-6) < 0.25))
        else
            (cos >= min_cos);
        if (!pass) {
            std.debug.print("  FAIL [{s}] cos={d:.6} (min={d:.3}) ||tt||={d:.6} ||ref||={d:.6}\n", .{
                PARAM_NAMES[id], cos, min_cos, tt_norm, ref_norm,
            });
            failures += 1;
        }
    }
    if (failures > 0) return error.ParityFailed;
    std.debug.print("  ALL {d} param grads PASS | min_cont={d:.6} ({s} >= {d:.3}) min_ltm_bnd={d:.6} ({s} >= {d:.3}) leaked_rows={d} [{s}]\n", .{
        OQTT_PARAM_COUNT, min_cont_seen, min_cont_name, policy.min_cos_cont, min_bnd_seen, min_bnd_name, policy.min_cos_ltm_boundary, leaked_rows, policy.note,
    });

    // Streaming 1-token FSM parity check on batch 0 (infer_step_trace vs batched forward).
    const kmax: usize = @intCast(cfg.k_max);
    const dz: usize = @intCast(cfg.d_z);
    const V: usize = @intCast(cfg.vocab_size);
    const tt_zn = try allocator.alloc(f32, kmax * BT * dz);
    defer allocator.free(tt_zn);
    const tt_eff = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(tt_eff);
    const tt_set = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(tt_set);
    const tt_haz = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(tt_haz);
    try checkRc(osai_quartz_tt_get_last_tick_stats(ctx, tt_zn.ptr, tt_eff.ptr, tt_set.ptr, tt_haz.ptr, null, null, @intCast(BT)), "tick_stats");

    try checkRc(osai_quartz_tt_infer_reset(ctx), "infer_reset");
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
        try checkRc(osai_quartz_tt_infer_step_trace(ctx, inputs[t], @intCast(kmax), tr_z.ptr, tr_ef.ptr, tr_st.ptr, tr_hz.ptr, tr_lg.ptr), "infer_trace");
        for (0..kmax) |k| {
            const hz_d = @abs(@as(f64, tr_hz[k]) - @as(f64, tt_haz[k * BT + t]));
            if (hz_d > max_hz_diff) max_hz_diff = hz_d;
            for (0..dz) |d| {
                const zd = @abs(@as(f64, tr_z[k * dz + d]) - @as(f64, tt_zn[(k * BT + t) * dz + d]));
                if (zd > max_z_diff) max_z_diff = zd;
            }
        }
    }
    const fsm_ok = (max_z_diff < policy.fsm_z_tol and max_hz_diff < policy.fsm_hz_tol);
    std.debug.print("  [FSM infer_step_trace vs batched] max_z_diff={d:.6} (tol={d:.3}) max_hz_diff={d:.6} (tol={d:.3}) => {s}\n", .{
        max_z_diff, policy.fsm_z_tol, max_hz_diff, policy.fsm_hz_tol, if (fsm_ok) "PASS" else "FAIL",
    });
    if (!fsm_ok) return error.ParityFailed;
}

fn runParitySuite(allocator: Allocator, device_id: i32) !void {
    std.debug.print("=== Project Quartz v0.2 Live Blackhole p150a Parity Suite (BF16 + BFP8_B, device={d}) ===\n", .{device_id});

    const probe_cfg = OsaiQuartzTtConfig{
        .device_id = device_id,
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
        .precision = PREC_BF16,
        .math_fidelity = FID_HIFI4,
        .use_trace = 0,
        .beta_tick = 0.05,
        .beta_effort = 0.03,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
    };

    // Report live Blackhole device geometry and exact fidelity peak TFLOPS.
    {
        var cerr: c_int = 0;
        const pctx = osai_quartz_tt_create(&probe_cfg, &cerr) orelse {
            std.debug.print("Failed to open TT device {d}: err={d} msg={s}\n", .{ device_id, cerr, lastErrorSlice() });
            return error.CreateFailed;
        };
        defer osai_quartz_tt_destroy(pctx);
        var info: OsaiQuartzTtDeviceInfo = undefined;
        try checkRc(osai_quartz_tt_device_info(pctx, &info), "device_info");
        std.debug.print("  Device: {s} | grid={d}x{d} ({d} tensix cores) | dram={d:.1} GiB ({d} ch) | ai_clock={d} MHz\n", .{
            deviceNameSlice(&info), info.grid_x, info.grid_y, info.tensix_cores, info.dram_gb, info.num_dram_channels, info.ai_clock_mhz,
        });
        std.debug.print("  Peak TFLOPS: HiFi4={d:.1} | HiFi3={d:.1} | HiFi2={d:.1} | LoFi={d:.1}\n", .{
            blackholePeakTflops(info.tensix_cores, info.ai_clock_mhz, FID_HIFI4),
            blackholePeakTflops(info.tensix_cores, info.ai_clock_mhz, FID_HIFI3),
            blackholePeakTflops(info.tensix_cores, info.ai_clock_mhz, FID_HIFI2),
            blackholePeakTflops(info.tensix_cores, info.ai_clock_mhz, FID_LOFI),
        });
    }

    const pol_bf16_exact = ParityPolicy{
        .min_cos_cont = 0.999,
        .min_cos_ltm_boundary = 0.999,
        .loss_tol = 5e-2,
        .fsm_z_tol = 0.25,
        .fsm_hz_tol = 0.1,
        .check_zero_leak_vs_ref = true,
        .note = "exact allslots BF16 HiFi4",
    };
    const pol_bf16_sparse = ParityPolicy{
        .min_cos_cont = 0.999,
        .min_cos_ltm_boundary = 0.97,
        .loss_tol = 5e-2,
        .fsm_z_tol = 0.25,
        .fsm_hz_tol = 0.1,
        .check_zero_leak_vs_ref = true,
        .note = "sparse BF16 HiFi4 Top-m boundary",
    };
    const pol_bfp8_allslots = ParityPolicy{
        .min_cos_cont = 0.975,
        .min_cos_ltm_boundary = 0.975,
        .loss_tol = 0.25,
        .fsm_z_tol = 0.25,
        .fsm_hz_tol = 0.1,
        .check_zero_leak_vs_ref = false,
        .note = "chained multi-tick BFP8_B HiFi2",
    };
    const pol_bfp8_v1_d16 = ParityPolicy{
        .min_cos_cont = 0.97,
        .min_cos_ltm_boundary = 0.85,
        .loss_tol = 0.25,
        .fsm_z_tol = 0.25,
        .fsm_hz_tol = 0.1,
        .check_zero_leak_vs_ref = false,
        .note = "D=16 tiny-width chained BFP8_B HiFi2",
    };
    const pol_bfp8_sparse = ParityPolicy{
        .min_cos_cont = 0.97,
        .min_cos_ltm_boundary = 0.90,
        .loss_tol = 0.25,
        .fsm_z_tol = 0.25,
        .fsm_hz_tol = 0.1,
        .check_zero_leak_vs_ref = false,
        .note = "sparse BFP8_B HiFi2 Top-m boundary",
    };

    var total_e2e_fail: usize = 0;
    var rng = SplitMix64.init(0x9988_7766_5544_3322);

    // 1. End-to-end v0.1 exact configuration (d_ode=0, h_ep=1, h_lt=1, tie_embed=0)
    {
        const v1_cfg = OsaiQuartzTtConfig{
            .device_id = device_id,
            .vocab_size = 32,
            .d_mem = 32,
            .n_scales = 4,
            .d_k = 32,
            .d_v = 32,
            .d_z = 32,
            .d_ode = 0,
            .d_phase = 4,
            .h_ep = 1,
            .h_lt = 1,
            .ltm_grid = 8,
            .ltm_top_m = 4,
            .ltm_cand_w = 4,
            .k_max = 3,
            .max_batch = 2,
            .max_seq_len = 32,
            .tie_embed = 0,
            .precision = PREC_BF16,
            .math_fidelity = FID_HIFI4,
            .use_trace = 0,
            .beta_tick = 0.05,
            .beta_effort = 0.07,
            .pop_threshold = 0.5,
            .rms_eps = 1e-6,
            .settle_eps = 1e-6,
        };
        const bt = 2 * 32;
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
        runEndToEndParity(allocator, "v0.1-allslots BF16/HiFi4", v1_full, inp, tgt, pol_bf16_exact) catch {
            total_e2e_fail += 1;
        };
        v1_full.precision = PREC_BFP8;
        v1_full.math_fidelity = FID_HIFI2;
        runEndToEndParity(allocator, "v0.1-allslots BFP8_B/HiFi2", v1_full, inp, tgt, pol_bfp8_v1_d16) catch {
            total_e2e_fail += 1;
        };

        runEndToEndParity(allocator, "v0.1-sparse BF16/HiFi4", v1_cfg, inp, tgt, pol_bf16_sparse) catch {
            total_e2e_fail += 1;
        };
    }

    // 2. End-to-end v0.2 scaled multi-head configuration (d_ode=128, h_ep=4, h_lt=4, tie_embed=1, d_inp=196)
    {
        var v2_full = probe_cfg;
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
        v2_full.math_fidelity = FID_HIFI4;
        runEndToEndParity(allocator, "v0.2-allslots BF16/HiFi4", v2_full, inp, tgt, pol_bf16_exact) catch {
            total_e2e_fail += 1;
        };
        v2_full.precision = PREC_BFP8;
        v2_full.math_fidelity = FID_HIFI2;
        runEndToEndParity(allocator, "v0.2-allslots BFP8_B/HiFi2", v2_full, inp, tgt, pol_bfp8_allslots) catch {
            total_e2e_fail += 1;
        };

        var v2_sparse = probe_cfg;
        v2_sparse.precision = PREC_BF16;
        v2_sparse.math_fidelity = FID_HIFI4;
        runEndToEndParity(allocator, "v0.2-sparse BF16/HiFi4", v2_sparse, inp, tgt, pol_bf16_sparse) catch {
            total_e2e_fail += 1;
        };
        v2_sparse.precision = PREC_BFP8;
        v2_sparse.math_fidelity = FID_HIFI2;
        runEndToEndParity(allocator, "v0.2-sparse BFP8_B/HiFi2", v2_sparse, inp, tgt, pol_bfp8_sparse) catch {
            total_e2e_fail += 1;
        };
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

const ManifestInfo = struct {
    bpt: usize = 4,
    val_bytes_per_token: f64 = 4.0,
    val_bpt_source: []const u8 = "default",
};

fn jsonAsPositiveFloat(v: std.json.Value) ?f64 {
    const f: f64 = switch (v) {
        .float => v.float,
        .integer => @floatFromInt(v.integer),
        else => return null,
    };
    if (!std.math.isFinite(f) or f <= 0.0) return null;
    return f;
}

fn parseManifestInfo(allocator: Allocator, json_bytes: []const u8) ManifestInfo {
    var info = ManifestInfo{};
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return info;
    defer parsed.deinit();
    if (parsed.value != .object) return info;
    const obj = parsed.value.object;

    if (obj.get("bytes_per_token")) |v| {
        if (v == .integer and (v.integer == 2 or v.integer == 4)) {
            info.bpt = @intCast(v.integer);
        } else if (jsonAsPositiveFloat(v)) |f| {
            info.val_bytes_per_token = f;
            info.val_bpt_source = "bytes_per_token";
        }
    }
    if (obj.get("avg_bytes_per_token")) |v| {
        if (jsonAsPositiveFloat(v)) |f| {
            info.val_bytes_per_token = f;
            info.val_bpt_source = "avg_bytes_per_token";
        }
    }
    if (obj.get("utf8_bytes_per_token")) |v| {
        if (jsonAsPositiveFloat(v)) |f| {
            info.val_bytes_per_token = f;
            info.val_bpt_source = "utf8_bytes_per_token";
        }
    }
    if (obj.get("val_decoded_bytes_per_token")) |v| {
        if (jsonAsPositiveFloat(v)) |f| {
            info.val_bytes_per_token = f;
            info.val_bpt_source = "val_decoded_bytes_per_token";
        }
    }
    if (obj.get("val_bytes_per_token")) |v| {
        if (jsonAsPositiveFloat(v)) |f| {
            info.val_bytes_per_token = f;
            info.val_bpt_source = "val_bytes_per_token";
        }
    }
    if (obj.get("dtype")) |v| {
        if (v == .string) {
            if (std.mem.indexOf(u8, v.string, "16") != null) info.bpt = 2;
            if (std.mem.indexOf(u8, v.string, "32") != null) info.bpt = 4;
        }
    }
    return info;
}

fn loadManifestInfo(allocator: Allocator, data_dir: []const u8) !ManifestInfo {
    const mp = try std.fs.path.join(allocator, &.{ data_dir, "manifest.json" });
    defer allocator.free(mp);
    const data = std.fs.cwd().readFileAlloc(allocator, mp, 16 * 1024 * 1024) catch {
        return ManifestInfo{};
    };
    defer allocator.free(data);
    return parseManifestInfo(allocator, data);
}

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
    device_id: i32 = 0,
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
    precision: c_int = PREC_BFP8,
    math_fidelity_choice: MathFidelityChoice = .auto,
    math_fidelity: c_int = FID_HIFI2,
    use_trace: i32 = 1,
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

fn parseArgsSlice(args: []const []const u8) !CliOpts {
    var opts = CliOpts{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--parity-check")) {
            opts.parity_check = true;
        } else if (std.mem.eql(u8, arg, "--synthetic")) {
            opts.synthetic = true;
        } else if (std.mem.eql(u8, arg, "--no-tie-embed")) {
            opts.tie_embed = false;
        } else if (std.mem.eql(u8, arg, "--data-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.data_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--inspect-ticks")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.inspect_ticks = args[i];
        } else if (std.mem.eql(u8, arg, "--log-jsonl")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.log_jsonl = args[i];
        } else if (std.mem.eql(u8, arg, "--save-ckpt")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.save_ckpt = args[i];
        } else if (std.mem.eql(u8, arg, "--device")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.device_id = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-model")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.d_model = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-ode")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.d_ode = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--k-max")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.k_max = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--h-ep")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.h_ep = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--h-lt")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.h_lt = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--ltm-grid")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.ltm_grid = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--ltm-top-m")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.ltm_top_m = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--vocab")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.vocab = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--seq")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.seq = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--batch")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.batch = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--grad-accum")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.grad_accum = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-phase")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.d_phase = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--n-scales")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.n_scales = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--precision")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            const ps = args[i];
            if (std.mem.eql(u8, ps, "bf16")) {
                opts.precision = PREC_BF16;
            } else if (std.mem.eql(u8, ps, "bfp8")) {
                opts.precision = PREC_BFP8;
            } else if (std.mem.eql(u8, ps, "bfp4")) {
                opts.precision = PREC_BFP4;
            } else {
                return error.InvalidPrecision;
            }
        } else if (std.mem.eql(u8, arg, "--math-fidelity")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            const fs = args[i];
            if (std.mem.eql(u8, fs, "auto")) {
                opts.math_fidelity_choice = .auto;
            } else if (std.mem.eql(u8, fs, "lofi")) {
                opts.math_fidelity_choice = .lofi;
            } else if (std.mem.eql(u8, fs, "hifi2")) {
                opts.math_fidelity_choice = .hifi2;
            } else if (std.mem.eql(u8, fs, "hifi3")) {
                opts.math_fidelity_choice = .hifi3;
            } else if (std.mem.eql(u8, fs, "hifi4")) {
                opts.math_fidelity_choice = .hifi4;
            } else {
                return error.InvalidMathFidelity;
            }
        } else if (std.mem.eql(u8, arg, "--trace")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            const ts = args[i];
            if (std.mem.eql(u8, ts, "0")) {
                opts.use_trace = 0;
            } else if (std.mem.eql(u8, ts, "1")) {
                opts.use_trace = 1;
            } else {
                return error.InvalidTrace;
            }
        } else if (std.mem.eql(u8, arg, "--steps")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.warmup = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--min-lr-ratio")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.min_lr_ratio = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--wd")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.wd = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--grad-clip")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.grad_clip = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--beta-tick")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.beta_tick = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--beta-effort")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.beta_effort = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--metabolic-ramp-start")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.ramp_start = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--metabolic-ramp-end")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.ramp_end = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--pop-threshold")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.pop_threshold = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--eval-every")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.eval_every = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--log-every")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.log_every = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            i += 1;
            if (i >= args.len) return error.MissingArg;
            opts.seed = try std.fmt.parseInt(u64, args[i], 10);
        } else {
            std.debug.print("Unknown flag: {s}\n", .{arg});
            return error.UnknownArg;
        }
    }
    opts.math_fidelity = resolveMathFidelity(opts.precision, opts.math_fidelity_choice);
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

fn computeBpb(nll: f64, val_bytes_per_token: f64) f64 {
    return nll / (@log(2.0) * val_bytes_per_token);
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

/// Saves checkpoint with QRTZ02\0\0 magic header, version 2, OsaiQuartzTtConfig (104 B),
/// and 27 little-endian (u64 length, f32[length]) parameter payloads.
fn saveCheckpoint(allocator: Allocator, ctx: *OsaiQuartzTtCtx, cfg: OsaiQuartzTtConfig, path: []const u8) !void {
    const file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    const w = file.writer();
    try w.writeAll("QRTZ02\x00\x00");
    try w.writeInt(u32, 2, .little);
    try w.writeAll(std.mem.asBytes(&cfg));
    for (0..OQTT_PARAM_COUNT) |id| {
        var n: usize = 0;
        try checkRc(osai_quartz_tt_param_len(ctx, @intCast(id), &n), "param_len");
        try w.writeInt(u64, @intCast(n), .little);
        if (n > 0) {
            const buf = try allocator.alloc(f32, n);
            defer allocator.free(buf);
            try checkRc(osai_quartz_tt_get_param_f32(ctx, @intCast(id), buf.ptr, n), "get_param");
            try w.writeAll(std.mem.sliceAsBytes(buf));
        }
    }
}

fn runTickInspection(
    allocator: Allocator,
    ctx: *OsaiQuartzTtCtx,
    cfg: OsaiQuartzTtConfig,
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
    try checkRc(osai_quartz_tt_infer_reset(ctx), "infer_reset");
    for (0..n_inspect) |i| {
        if (i > 0 and i % max_seq == 0) {
            try checkRc(osai_quartz_tt_infer_reset(ctx), "infer_reset_chunk");
        }
        var res: OsaiQuartzTtPopResult = undefined;
        try checkRc(osai_quartz_tt_infer_step(ctx, val_tokens[i], @intCast(kmax), &res, null), "infer_step");
        const tk: usize = @intCast(@max(1, @min(res.ticks_used, cfg.k_max)));
        hist[tk - 1] += 1;
        total_ticks += tk;
        sum_effort += res.mean_effort;
        if (i < 128) {
            const tname: []const u8 = if (vocab_names) |vn| (if (val_tokens[i] < vn.len) vn[val_tokens[i]] else "?") else "";
            if (i < 32) {
                std.debug.print("  pos={d:3} tok={d:4} ({s}) ticks={d} effort={d:.3} settle={d:.3}\n", .{
                    i, val_tokens[i], tname, res.ticks_used, res.mean_effort, res.final_settle,
                });
            }
            if (log_writer) |lw| {
                try lw.print("{{\"type\":\"tick_trace\",\"pos\":{d},\"tok\":{d},\"ticks\":{d},\"effort\":{d:.5},\"settle\":{d:.5}}}\n", .{
                    i, val_tokens[i], res.ticks_used, res.mean_effort, res.final_settle,
                });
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
    const raw_args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, raw_args);

    const arg_slices = try allocator.alloc([]const u8, if (raw_args.len > 1) raw_args.len - 1 else 0);
    defer allocator.free(arg_slices);
    if (raw_args.len > 1) {
        for (raw_args[1..], arg_slices) |s, *d| d.* = s;
    }

    const opts = try parseArgsSlice(arg_slices);

    if (opts.parity_check) {
        try runParitySuite(allocator, opts.device_id);
        return;
    }

    const cfg = OsaiQuartzTtConfig{
        .device_id = opts.device_id,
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
        .math_fidelity = opts.math_fidelity,
        .use_trace = opts.use_trace,
        .beta_tick = opts.beta_tick,
        .beta_effort = opts.beta_effort,
        .pop_threshold = opts.pop_threshold,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
    };

    const pstats = computeParamStats(cfg);
    var cerr: c_int = 0;
    const ctx = osai_quartz_tt_create(&cfg, &cerr) orelse {
        std.debug.print("Failed to create Quartz TT context: err={d} msg={s}\n", .{ cerr, lastErrorSlice() });
        return error.CreateFailed;
    };
    defer osai_quartz_tt_destroy(ctx);

    var dev_info: OsaiQuartzTtDeviceInfo = undefined;
    try checkRc(osai_quartz_tt_device_info(ctx, &dev_info), "device_info");
    const dram_mb = @as(f64, @floatFromInt(osai_quartz_tt_dram_bytes(ctx))) / (1024.0 * 1024.0);
    const peak_tflops = blackholePeakTflops(dev_info.tensix_cores, dev_info.ai_clock_mhz, cfg.math_fidelity);
    const active_train_flops_per_tok = 3.0 * pstats.active_fwd_flops_per_tok;

    std.debug.print("=== Project Quartz v0.2 Raw-Zig + Tenstorrent Blackhole ({s} / {s}) ===\n", .{
        precisionName(cfg.precision), fidelityName(cfg.math_fidelity),
    });
    std.debug.print("Device: {s} (id={d}) | grid={d}x{d} ({d} tensix cores) | dram={d:.1} GiB ({d} ch) | ai_clock={d} MHz | peak={d:.1} TFLOPS ({s}) | trace={d}\n", .{
        deviceNameSlice(&dev_info), cfg.device_id, dev_info.grid_x, dev_info.grid_y, dev_info.tensix_cores, dev_info.dram_gb, dev_info.num_dram_channels, dev_info.ai_clock_mhz, peak_tflops, fidelityName(cfg.math_fidelity), cfg.use_trace,
    });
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
    std.debug.print("Roofline: active_fwd_flops_per_tok={d:.0} active_train_flops_per_tok={d:.0} kv_bytes_per_tok={d} (BF16 frozen tape) allocated_dram={d:.1} MiB\n", .{
        pstats.active_fwd_flops_per_tok, active_train_flops_per_tok, pstats.kv_bytes_per_tok, dram_mb,
    });

    try initModelWeightsOnDevice(allocator, ctx, cfg, opts.seed);

    // Load data (or deterministic synthetic tokens for smoke testing)
    var train_tokens: []u32 = undefined;
    var val_tokens: []u32 = undefined;
    var shard_bpt: usize = 4;
    var val_bpt: f64 = 4.0;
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
        shard_bpt = minfo.bpt;
        val_bpt = minfo.val_bytes_per_token;
        train_tokens = try loadSplit(allocator, dd, "train", null, shard_bpt);
        errdefer allocator.free(train_tokens);
        val_tokens = try loadSplit(allocator, dd, "val", "val_tinystories.bin", shard_bpt);
        vocab_names = loadVocabNames(allocator, dd, @intCast(cfg.vocab_size));
        std.debug.print("Loaded data from {s}: train={d} toks, val={d} toks (shard_bpt={d}, val_bpt={d:.9} [{s}])\n", .{
            dd, train_tokens.len, val_tokens.len, shard_bpt, val_bpt, minfo.val_bpt_source,
        });
    } else if (opts.synthetic) {
        var rng = SplitMix64.init(opts.seed ^ 0xDEAD_BEEF);
        const n_syn: usize = @as(usize, @intCast(opts.batch)) * @as(usize, @intCast(opts.seq)) * 4 + 1024;
        train_tokens = try allocator.alloc(u32, n_syn);
        errdefer allocator.free(train_tokens);
        val_tokens = try allocator.alloc(u32, @as(usize, @intCast(opts.batch)) * @as(usize, @intCast(opts.seq)) + 1024);
        for (train_tokens, 0..) |*t, i| {
            t.* = @intCast(((i * 7 + (i % 13) * 31) ^ (rng.nextU64() % 3)) % @as(u64, @intCast(cfg.vocab_size)));
        }
        for (val_tokens, 0..) |*t, i| {
            t.* = @intCast((i * 7 + (i % 13) * 31) % @as(u64, @intCast(cfg.vocab_size)));
        }
        std.debug.print("Using deterministic synthetic token stream: train={d} toks, val={d} toks\n", .{
            train_tokens.len, val_tokens.len,
        });
    } else {
        std.debug.print("Error: specify --data-dir <dir>, --synthetic, or --parity-check\n", .{});
        return error.MissingData;
    }

    const B: usize = @intCast(opts.batch);
    const T: usize = @intCast(opts.seq);
    if (train_tokens.len < T + 1) return error.DatasetTooSmall;

    var log_file: ?std.fs.File = null;
    defer if (log_file) |f| f.close();
    if (opts.log_jsonl) |lp| {
        log_file = try std.fs.cwd().createFile(lp, .{});
    }
    const lw: ?std.fs.File.Writer = if (log_file) |f| f.writer() else null;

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
        try checkRc(osai_quartz_tt_set_metabolic(ctx, cur_bt, cur_be), "set_metabolic");
        try checkRc(osai_quartz_tt_zero_grad(ctx), "zero_grad");

        var loss_acc: f64 = 0.0;
        var ce_acc: f64 = 0.0;
        var tk_acc: f64 = 0.0;
        var ef_acc: f64 = 0.0;
        var st_acc: f64 = 0.0;
        var acc_acc: f64 = 0.0;
        const inv_ga: f32 = 1.0 / @as(f32, @floatFromInt(BT * opts.grad_accum));

        for (0..opts.grad_accum) |_| {
            fillBatchFromStream(train_tokens, &cursor, B, T, h_inp, h_tgt);
            try checkRc(osai_quartz_tt_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, opts.batch, opts.seq), "upload");
            try checkRc(osai_quartz_tt_forward(ctx, opts.batch, opts.seq, 1), "forward");
            var m: OsaiQuartzTtMetrics = undefined;
            try checkRc(osai_quartz_tt_get_metrics(ctx, &m), "metrics");
            loss_acc += m.loss;
            ce_acc += m.ce_loss;
            tk_acc += m.mean_ticks;
            ef_acc += m.mean_effort;
            st_acc += m.mean_settle;
            acc_acc += m.accuracy;
            try checkRc(osai_quartz_tt_backward(ctx, opts.batch, opts.seq, inv_ga), "backward");
        }
        try checkRc(osai_quartz_tt_adamw_step(ctx, lr, 0.9, 0.95, 1e-8, opts.wd, opts.grad_clip), "adamw");
        try checkRc(osai_quartz_tt_sync(ctx), "sync");
        const t1 = std.time.nanoTimestamp();
        const dt_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
        if (step >= 2 or opts.steps <= 3) {
            step_ms_sum += dt_ms;
            timed_steps += 1;
        }
        const dt_s = dt_ms / 1000.0;
        const tok_s = if (dt_s > 0.0) @as(f64, @floatFromInt(toks_per_step)) / dt_s else 0.0;
        const achieved_tflops = if (dt_s > 0.0) (active_train_flops_per_tok * @as(f64, @floatFromInt(toks_per_step))) / (dt_s * 1e12) else 0.0;
        const mfu_pct = if (peak_tflops > 0.0) 100.0 * achieved_tflops / peak_tflops else 0.0;
        const fga = @as(f64, @floatFromInt(opts.grad_accum));
        const ce = ce_acc / fga;
        const loss = loss_acc / fga;
        const tks = tk_acc / fga;
        const eff = ef_acc / fga;
        const stl = st_acc / fga;
        const acc = acc_acc / fga;
        const ppl = @exp(@min(ce, 20.0));
        const bpb = computeBpb(ce, val_bpt);
        var gnorm: f32 = 0.0;
        try checkRc(osai_quartz_tt_get_grad_norm(ctx, &gnorm), "gnorm");

        if (step == 0 or (step + 1) % opts.log_every == 0 or step + 1 == opts.steps) {
            var diag: OsaiQuartzTtDiagnostics = undefined;
            try checkRc(osai_quartz_tt_get_diagnostics(ctx, &diag), "diag");
            std.debug.print("step {d:5}/{d} | loss={d:.4} ce={d:.4} ppl={d:.2} bpb={d:.3} | ticks={d:.2} eff={d:.3} set={d:.3} acc={d:.3} | gnorm={d:.2} lr={e:.2} | {d:.1}ms {d:.0} tok/s {d:.2} TF ({d:.2}% MFU) | gamma={d:.2}\n", .{
                step + 1, opts.steps, loss, ce, ppl, bpb, tks, eff, stl, acc, gnorm, lr, dt_ms, tok_s, achieved_tflops, mfu_pct, diag.gamma,
            });
            if (lw) |w| {
                try w.print("{{\"step\":{d},\"loss\":{d:.6},\"ce\":{d:.6},\"ppl\":{d:.4},\"bpb\":{d:.5},\"ticks\":{d:.4},\"effort\":{d:.5},\"settle\":{d:.5},\"acc\":{d:.5},\"grad_norm\":{d:.5},\"lr\":{d:.7},\"step_ms\":{d:.3},\"tok_s\":{d:.1},\"tflops\":{d:.4},\"peak_tflops\":{d:.3},\"mfu_pct\":{d:.3},\"val_bpt\":{d:.9},\"precision\":\"{s}\",\"math_fidelity\":\"{s}\",\"use_trace\":{d},\"beta_tick\":{d:.6},\"beta_effort\":{d:.6},\"gamma\":{d:.4},\"lambdas\":[", .{
                    step + 1, loss, ce, ppl, bpb, tks, eff, stl, acc, gnorm, lr, dt_ms, tok_s, achieved_tflops, peak_tflops, mfu_pct, val_bpt, precisionCliName(cfg.precision), fidelityCliName(cfg.math_fidelity), cfg.use_trace, cur_bt, cur_be, diag.gamma,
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
            if (val_tokens.len < T + 1) {
                std.debug.print("  [VAL step {d}] skipped (val_tokens={d} < T+1={d})\n", .{ step + 1, val_tokens.len, T + 1 });
            } else {
                var vcur: usize = 0;
                const n_eval = @max(1, @min(4, val_tokens.len / (BT + 1)));
                var vce: f64 = 0.0;
                var vtk: f64 = 0.0;
                var vef: f64 = 0.0;
                for (0..n_eval) |_| {
                    fillBatchFromStream(val_tokens, &vcur, B, T, h_inp, h_tgt);
                    try checkRc(osai_quartz_tt_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, opts.batch, opts.seq), "val_upload");
                    try checkRc(osai_quartz_tt_forward(ctx, opts.batch, opts.seq, 1), "val_fwd");
                    var vm: OsaiQuartzTtMetrics = undefined;
                    try checkRc(osai_quartz_tt_get_metrics(ctx, &vm), "val_metrics");
                    vce += vm.ce_loss;
                    vtk += vm.mean_ticks;
                    vef += vm.mean_effort;
                }
                vce /= @as(f64, @floatFromInt(n_eval));
                vtk /= @as(f64, @floatFromInt(n_eval));
                vef /= @as(f64, @floatFromInt(n_eval));
                const vppl = @exp(@min(vce, 20.0));
                const vbpb = computeBpb(vce, val_bpt);
                std.debug.print("  [VAL step {d}] val_nll={d:.4} val_ppl={d:.2} val_bpb={d:.5} (val_bpt={d:.9}) mean_ticks={d:.3} mean_effort={d:.4}\n", .{
                    step + 1, vce, vppl, vbpb, val_bpt, vtk, vef,
                });
                if (lw) |w| {
                    try w.print("{{\"split\":\"val\",\"step\":{d},\"val_nll\":{d:.6},\"val_ppl\":{d:.4},\"val_bpb\":{d:.6},\"val_bpt\":{d:.9},\"mean_ticks\":{d:.4},\"mean_effort\":{d:.5}}}\n", .{
                        step + 1, vce, vppl, vbpb, val_bpt, vtk, vef,
                    });
                }
            }
        }
    }

    if (timed_steps > 0) {
        const avg_ms = step_ms_sum / @as(f64, @floatFromInt(timed_steps));
        const avg_s = avg_ms / 1000.0;
        const avg_tps = @as(f64, @floatFromInt(toks_per_step)) / avg_s;
        const avg_tflops = (active_train_flops_per_tok * @as(f64, @floatFromInt(toks_per_step))) / (avg_s * 1e12);
        const avg_mfu = if (peak_tflops > 0.0) 100.0 * avg_tflops / peak_tflops else 0.0;
        const est_10m_s = 10_000_000.0 / avg_tps;
        const est_50m_s = 50_000_000.0 / avg_tps;
        std.debug.print("Throughput (steady-state avg over {d} steps): {d:.2} ms/step | {d:.0} tok/s | {d:.2} TFLOPS ({d:.2}% MFU of {d:.1} TF) | est 10M={d:.1}s ({d:.2}m) | est 50M={d:.1}s ({d:.2}m)\n", .{
            timed_steps, avg_ms, avg_tps, avg_tflops, avg_mfu, peak_tflops, est_10m_s, est_10m_s / 60.0, est_50m_s, est_50m_s / 60.0,
        });
    }

    if (opts.save_ckpt) |cp| {
        try saveCheckpoint(allocator, ctx, cfg, cp);
        std.debug.print("Saved checkpoint to {s}\n", .{cp});
    }

    if (opts.inspect_ticks) |vp| {
        var list = std.ArrayList(u32).init(allocator);
        defer list.deinit();
        try readBinTokens(allocator, vp, shard_bpt, &list);
        try runTickInspection(allocator, ctx, cfg, list.items, vocab_names, lw);
    }
}

// =============================================================================
// CPU-Only Unit Tests (verify frozen C ABI, CLI, manifest, physics, FP64 ref)
// =============================================================================

test "C ABI struct layout, enum values, constants, and extern signatures match osai_quartz_tt.h" {
    comptime {
        std.debug.assert(OSAI_QUARTZ_TT_IGNORE_TARGET == 0xFFFF_FFFF);
        std.debug.assert(OSAI_QUARTZ_TT_PREC_BF16 == 0);
        std.debug.assert(OSAI_QUARTZ_TT_PREC_BFP8 == 1);
        std.debug.assert(OSAI_QUARTZ_TT_PREC_BFP4 == 2);
        std.debug.assert(OSAI_QUARTZ_TT_FID_LOFI == 0);
        std.debug.assert(OSAI_QUARTZ_TT_FID_HIFI2 == 1);
        std.debug.assert(OSAI_QUARTZ_TT_FID_HIFI3 == 2);
        std.debug.assert(OSAI_QUARTZ_TT_FID_HIFI4 == 3);

        // OsaiQuartzTtConfig: 21 * i32 (84 B) + 5 * f32 (20 B) = 104 B, align 4
        std.debug.assert(@sizeOf(OsaiQuartzTtConfig) == 104);
        std.debug.assert(@alignOf(OsaiQuartzTtConfig) == 4);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "device_id") == 0);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "vocab_size") == 4);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "d_mem") == 8);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "d_ode") == 28);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "tie_embed") == 68);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "precision") == 72);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "math_fidelity") == 76);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "use_trace") == 80);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "beta_tick") == 84);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "beta_effort") == 88);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "pop_threshold") == 92);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "rms_eps") == 96);
        std.debug.assert(@offsetOf(OsaiQuartzTtConfig, "settle_eps") == 100);

        // OsaiQuartzTtDeviceInfo: char[128] + 5 * i32 (148) + 4B pad + f64 (152..160)
        std.debug.assert(@sizeOf(OsaiQuartzTtDeviceInfo) == 160);
        std.debug.assert(@alignOf(OsaiQuartzTtDeviceInfo) == 8);
        std.debug.assert(@offsetOf(OsaiQuartzTtDeviceInfo, "name") == 0);
        std.debug.assert(@offsetOf(OsaiQuartzTtDeviceInfo, "grid_x") == 128);
        std.debug.assert(@offsetOf(OsaiQuartzTtDeviceInfo, "grid_y") == 132);
        std.debug.assert(@offsetOf(OsaiQuartzTtDeviceInfo, "tensix_cores") == 136);
        std.debug.assert(@offsetOf(OsaiQuartzTtDeviceInfo, "num_dram_channels") == 140);
        std.debug.assert(@offsetOf(OsaiQuartzTtDeviceInfo, "ai_clock_mhz") == 144);
        std.debug.assert(@offsetOf(OsaiQuartzTtDeviceInfo, "dram_gb") == 152);

        // OsaiQuartzTtMetrics: 6 * f64 (48) + u64 (56) + f32 (60) + 4B tail pad = 64 B
        std.debug.assert(@sizeOf(OsaiQuartzTtMetrics) == 64);
        std.debug.assert(@alignOf(OsaiQuartzTtMetrics) == 8);
        std.debug.assert(@offsetOf(OsaiQuartzTtMetrics, "loss") == 0);
        std.debug.assert(@offsetOf(OsaiQuartzTtMetrics, "ce_loss") == 8);
        std.debug.assert(@offsetOf(OsaiQuartzTtMetrics, "mean_ticks") == 16);
        std.debug.assert(@offsetOf(OsaiQuartzTtMetrics, "mean_effort") == 24);
        std.debug.assert(@offsetOf(OsaiQuartzTtMetrics, "mean_settle") == 32);
        std.debug.assert(@offsetOf(OsaiQuartzTtMetrics, "accuracy") == 40);
        std.debug.assert(@offsetOf(OsaiQuartzTtMetrics, "active_tokens") == 48);
        std.debug.assert(@offsetOf(OsaiQuartzTtMetrics, "grad_norm") == 56);

        // OsaiQuartzTtDiagnostics: f32 + [16]f32 + [32]f32 + 2 * i32 = 204 B
        std.debug.assert(@sizeOf(OsaiQuartzTtDiagnostics) == 204);
        std.debug.assert(@alignOf(OsaiQuartzTtDiagnostics) == 4);
        std.debug.assert(@offsetOf(OsaiQuartzTtDiagnostics, "gamma") == 0);
        std.debug.assert(@offsetOf(OsaiQuartzTtDiagnostics, "lambdas") == 4);
        std.debug.assert(@offsetOf(OsaiQuartzTtDiagnostics, "decays") == 68);
        std.debug.assert(@offsetOf(OsaiQuartzTtDiagnostics, "n_scales") == 196);
        std.debug.assert(@offsetOf(OsaiQuartzTtDiagnostics, "h_ep") == 200);

        // OsaiQuartzTtPopResult: u32 + i32 + 3 * f32 = 20 B
        std.debug.assert(@sizeOf(OsaiQuartzTtPopResult) == 20);
        std.debug.assert(@alignOf(OsaiQuartzTtPopResult) == 4);
        std.debug.assert(@offsetOf(OsaiQuartzTtPopResult, "token") == 0);
        std.debug.assert(@offsetOf(OsaiQuartzTtPopResult, "ticks_used") == 4);
        std.debug.assert(@offsetOf(OsaiQuartzTtPopResult, "mean_effort") == 8);
        std.debug.assert(@offsetOf(OsaiQuartzTtPopResult, "final_settle") == 12);
        std.debug.assert(@offsetOf(OsaiQuartzTtPopResult, "final_hazard") == 16);

        // Enum values 0..27
        std.debug.assert(@sizeOf(OsaiQuartzTtParamId) == @sizeOf(c_int));
        std.debug.assert(OQTT_PARAM_EMBED == 0);
        std.debug.assert(OQTT_PARAM_LOGIT_LAMBDA == 1);
        std.debug.assert(OQTT_PARAM_SCALE_MIX == 2);
        std.debug.assert(OQTT_PARAM_W_BIND == 3);
        std.debug.assert(OQTT_PARAM_B_BIND == 4);
        std.debug.assert(OQTT_PARAM_W_K == 5);
        std.debug.assert(OQTT_PARAM_W_V == 6);
        std.debug.assert(OQTT_PARAM_W_SEED == 7);
        std.debug.assert(OQTT_PARAM_LOG_DECAY == 8);
        std.debug.assert(OQTT_PARAM_LTM_K1 == 9);
        std.debug.assert(OQTT_PARAM_LTM_K2 == 10);
        std.debug.assert(OQTT_PARAM_LTM_VMEM == 11);
        std.debug.assert(OQTT_PARAM_W_QEP == 12);
        std.debug.assert(OQTT_PARAM_W_QLT == 13);
        std.debug.assert(OQTT_PARAM_W_E == 14);
        std.debug.assert(OQTT_PARAM_B_E == 15);
        std.debug.assert(OQTT_PARAM_W_C1 == 16);
        std.debug.assert(OQTT_PARAM_B_C1 == 17);
        std.debug.assert(OQTT_PARAM_W_C2 == 18);
        std.debug.assert(OQTT_PARAM_B_C2 == 19);
        std.debug.assert(OQTT_PARAM_W_G == 20);
        std.debug.assert(OQTT_PARAM_B_G == 21);
        std.debug.assert(OQTT_PARAM_W_POP == 22);
        std.debug.assert(OQTT_PARAM_LOG_GAMMA == 23);
        std.debug.assert(OQTT_PARAM_B_POP == 24);
        std.debug.assert(OQTT_PARAM_W_OUT == 25);
        std.debug.assert(OQTT_PARAM_B_OUT == 26);
        std.debug.assert(OQTT_PARAM_COUNT == 27);

        // Compile-time type check of every extern "c" binding when libc is linked
        // (avoids forcing -lc for standalone CPU-only `zig test src/quartz/tt_engine.zig`).
        if (builtin.link_libc) {
            const _chk_create: fn (*const OsaiQuartzTtConfig, *c_int) callconv(.c) ?*OsaiQuartzTtCtx = osai_quartz_tt_create;
            const _chk_destroy: fn (*OsaiQuartzTtCtx) callconv(.c) void = osai_quartz_tt_destroy;
            const _chk_err: fn () callconv(.c) ?[*:0]const u8 = osai_quartz_tt_last_error;
            const _chk_info: fn (*const OsaiQuartzTtCtx, *OsaiQuartzTtDeviceInfo) callconv(.c) c_int = osai_quartz_tt_device_info;
            const _chk_dram: fn (*const OsaiQuartzTtCtx) callconv(.c) u64 = osai_quartz_tt_dram_bytes;
            const _chk_sync: fn (*OsaiQuartzTtCtx) callconv(.c) c_int = osai_quartz_tt_sync;
            const _chk_plen: fn (*const OsaiQuartzTtCtx, c_int, *usize) callconv(.c) c_int = osai_quartz_tt_param_len;
            const _chk_sp: fn (*OsaiQuartzTtCtx, c_int, [*]const f32, usize) callconv(.c) c_int = osai_quartz_tt_set_param_f32;
            const _chk_gp: fn (*const OsaiQuartzTtCtx, c_int, [*]f32, usize) callconv(.c) c_int = osai_quartz_tt_get_param_f32;
            const _chk_gg: fn (*const OsaiQuartzTtCtx, c_int, [*]f32, usize) callconv(.c) c_int = osai_quartz_tt_get_grad_f32;
            const _chk_met: fn (*OsaiQuartzTtCtx, f32, f32) callconv(.c) c_int = osai_quartz_tt_set_metabolic;
            const _chk_prec: fn (*OsaiQuartzTtCtx, c_int, c_int) callconv(.c) c_int = osai_quartz_tt_set_precision;
            const _chk_sww: fn (*OsaiQuartzTtCtx) callconv(.c) c_int = osai_quartz_tt_sync_working_weights;
            const _chk_diag: fn (*const OsaiQuartzTtCtx, *OsaiQuartzTtDiagnostics) callconv(.c) c_int = osai_quartz_tt_get_diagnostics;
            const _chk_metrics: fn (*const OsaiQuartzTtCtx, *OsaiQuartzTtMetrics) callconv(.c) c_int = osai_quartz_tt_get_metrics;
            const _chk_ts: fn (*OsaiQuartzTtCtx, ?[*]f32, ?[*]f32, ?[*]f32, ?[*]f32, ?[*]f32, ?[*]f32, c_int) callconv(.c) c_int = osai_quartz_tt_get_last_tick_stats;
            const _chk_zg: fn (*OsaiQuartzTtCtx) callconv(.c) c_int = osai_quartz_tt_zero_grad;
            const _chk_ub: fn (*OsaiQuartzTtCtx, [*]const u32, [*]const u32, c_int, c_int) callconv(.c) c_int = osai_quartz_tt_upload_batch;
            const _chk_fwd: fn (*OsaiQuartzTtCtx, c_int, c_int, c_int) callconv(.c) c_int = osai_quartz_tt_forward;
            const _chk_bwd: fn (*OsaiQuartzTtCtx, c_int, c_int, f32) callconv(.c) c_int = osai_quartz_tt_backward;
            const _chk_adamw: fn (*OsaiQuartzTtCtx, f32, f32, f32, f32, f32, f32) callconv(.c) c_int = osai_quartz_tt_adamw_step;
            const _chk_gn: fn (*OsaiQuartzTtCtx, *f32) callconv(.c) c_int = osai_quartz_tt_get_grad_norm;
            const _chk_ireset: fn (*OsaiQuartzTtCtx) callconv(.c) c_int = osai_quartz_tt_infer_reset;
            const _chk_istep: fn (*OsaiQuartzTtCtx, u32, c_int, *OsaiQuartzTtPopResult, ?[*]f32) callconv(.c) c_int = osai_quartz_tt_infer_step;
            const _chk_itrace: fn (*OsaiQuartzTtCtx, u32, c_int, ?[*]f32, ?[*]f32, ?[*]f32, ?[*]f32, ?[*]f32) callconv(.c) c_int = osai_quartz_tt_infer_step_trace;
            _ = .{
                _chk_create, _chk_destroy, _chk_err,   _chk_info,   _chk_dram,
                _chk_sync,   _chk_plen,    _chk_sp,    _chk_gp,     _chk_gg,
                _chk_met,    _chk_prec,    _chk_sww,   _chk_diag,   _chk_metrics,
                _chk_ts,     _chk_zg,      _chk_ub,    _chk_fwd,    _chk_bwd,
                _chk_adamw,  _chk_gn,      _chk_ireset, _chk_istep, _chk_itrace,
            };
        }
    }
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(OsaiQuartzTtConfig));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(OsaiQuartzTtDeviceInfo));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(OsaiQuartzTtMetrics));
    try std.testing.expectEqual(@as(usize, 204), @sizeOf(OsaiQuartzTtDiagnostics));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(OsaiQuartzTtPopResult));
}

test "CLI parsing covers defaults, all TT flags, auto fidelity ordering, and validation" {
    // Defaults: bfp8 + auto -> hifi2, trace=1, device=0
    {
        const opts = try parseArgsSlice(&.{});
        try std.testing.expectEqual(PREC_BFP8, opts.precision);
        try std.testing.expectEqual(FID_HIFI2, opts.math_fidelity);
        try std.testing.expectEqual(@as(i32, 1), opts.use_trace);
        try std.testing.expectEqual(@as(i32, 0), opts.device_id);
        try std.testing.expect(opts.tie_embed);
        try std.testing.expectEqual(@as(i32, 256), opts.d_model);
        try std.testing.expectEqual(@as(i32, 512), opts.d_ode);
        try std.testing.expectEqual(@as(i32, 112), opts.ltm_grid);
    }

    // --math-fidelity auto resolves after --precision regardless of order
    {
        const opts_bf16 = try parseArgsSlice(&.{ "--math-fidelity", "auto", "--precision", "bf16" });
        try std.testing.expectEqual(PREC_BF16, opts_bf16.precision);
        try std.testing.expectEqual(FID_HIFI4, opts_bf16.math_fidelity);

        const opts_bfp4 = try parseArgsSlice(&.{ "--precision", "bfp4", "--math-fidelity", "auto" });
        try std.testing.expectEqual(PREC_BFP4, opts_bfp4.precision);
        try std.testing.expectEqual(FID_LOFI, opts_bfp4.math_fidelity);
    }

    // Full TT + Quartz flag surface
    {
        const opts = try parseArgsSlice(&.{
            "--device",               "0",
            "--precision",            "bfp8",
            "--math-fidelity",        "hifi3",
            "--trace",                "0",
            "--no-tie-embed",         "--data-dir",
            "/tmp/tinystories",       "--inspect-ticks",
            "/tmp/val.bin",           "--log-jsonl",
            "/tmp/run.jsonl",         "--save-ckpt",
            "/tmp/ckpt.bin",          "--d-model",
            "128",                    "--d-ode",
            "256",                    "--k-max",
            "4",                      "--h-ep",
            "2",                      "--h-lt",
            "2",                      "--ltm-grid",
            "64",                     "--ltm-top-m",
            "4",                      "--vocab",
            "2048",                   "--seq",
            "256",                    "--batch",
            "16",                     "--grad-accum",
            "2",                      "--d-phase",
            "6",                      "--n-scales",
            "3",                      "--steps",
            "100",                    "--warmup",
            "15",                     "--lr",
            "0.002",                  "--min-lr-ratio",
            "0.2",                    "--wd",
            "0.01",                   "--grad-clip",
            "0.5",                    "--beta-tick",
            "0.02",                   "--beta-effort",
            "0.008",                  "--metabolic-ramp-start",
            "0.2",                    "--metabolic-ramp-end",
            "0.6",                    "--pop-threshold",
            "0.65",                   "--eval-every",
            "25",                     "--log-every",
            "5",                      "--seed",
            "42",                     "--parity-check",
            "--synthetic",
        });
        try std.testing.expectEqual(@as(i32, 0), opts.device_id);
        try std.testing.expectEqual(PREC_BFP8, opts.precision);
        try std.testing.expectEqual(FID_HIFI3, opts.math_fidelity);
        try std.testing.expectEqual(@as(i32, 0), opts.use_trace);
        try std.testing.expect(!opts.tie_embed);
        try std.testing.expectEqualStrings("/tmp/tinystories", opts.data_dir.?);
        try std.testing.expectEqualStrings("/tmp/val.bin", opts.inspect_ticks.?);
        try std.testing.expectEqualStrings("/tmp/run.jsonl", opts.log_jsonl.?);
        try std.testing.expectEqualStrings("/tmp/ckpt.bin", opts.save_ckpt.?);
        try std.testing.expectEqual(@as(i32, 128), opts.d_model);
        try std.testing.expectEqual(@as(i32, 256), opts.d_ode);
        try std.testing.expectEqual(@as(i32, 4), opts.k_max);
        try std.testing.expectEqual(@as(i32, 2), opts.h_ep);
        try std.testing.expectEqual(@as(i32, 2), opts.h_lt);
        try std.testing.expectEqual(@as(i32, 64), opts.ltm_grid);
        try std.testing.expectEqual(@as(i32, 4), opts.ltm_top_m);
        try std.testing.expectEqual(@as(i32, 2048), opts.vocab);
        try std.testing.expectEqual(@as(i32, 256), opts.seq);
        try std.testing.expectEqual(@as(i32, 16), opts.batch);
        try std.testing.expectEqual(@as(usize, 2), opts.grad_accum);
        try std.testing.expectEqual(@as(i32, 6), opts.d_phase);
        try std.testing.expectEqual(@as(i32, 3), opts.n_scales);
        try std.testing.expectEqual(@as(usize, 100), opts.steps);
        try std.testing.expectEqual(@as(usize, 15), opts.warmup);
        try std.testing.expectApproxEqAbs(@as(f32, 0.002), opts.lr, 1e-7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.2), opts.min_lr_ratio, 1e-7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.01), opts.wd, 1e-7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), opts.grad_clip, 1e-7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.02), opts.beta_tick, 1e-7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.008), opts.beta_effort, 1e-7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.2), opts.ramp_start, 1e-7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.6), opts.ramp_end, 1e-7);
        try std.testing.expectApproxEqAbs(@as(f32, 0.65), opts.pop_threshold, 1e-7);
        try std.testing.expectEqual(@as(usize, 25), opts.eval_every);
        try std.testing.expectEqual(@as(usize, 5), opts.log_every);
        try std.testing.expectEqual(@as(u64, 42), opts.seed);
        try std.testing.expect(opts.parity_check);
        try std.testing.expect(opts.synthetic);
    }

    // Invalid flag values rejected cleanly
    try std.testing.expectError(error.InvalidPrecision, parseArgsSlice(&.{ "--precision", "fp8" }));
    try std.testing.expectError(error.InvalidMathFidelity, parseArgsSlice(&.{ "--math-fidelity", "hifi1" }));
    try std.testing.expectError(error.InvalidTrace, parseArgsSlice(&.{ "--trace", "2" }));
    try std.testing.expectError(error.UnknownArg, parseArgsSlice(&.{"--bogus"}));
    try std.testing.expectError(error.MissingArg, parseArgsSlice(&.{"--device"}));
}

test "manifest.json parses exact val_bytes_per_token and computes exact BPB" {
    const sample =
        \\{
        \\  "corpus_name": "tinystories-50m-v1",
        \\  "dtype": "uint32_le",
        \\  "val_bytes_per_token": 3.938723564147949,
        \\  "val_decoded_bytes_per_token": 3.938723564147949,
        \\  "train_bytes_per_token_est": 3.9154779434204103,
        \\  "utf8_bytes_per_token": 3.50
        \\}
    ;
    const info = parseManifestInfo(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(usize, 4), info.bpt);
    try std.testing.expectApproxEqAbs(@as(f64, 3.938723564147949), info.val_bytes_per_token, 1e-12);
    try std.testing.expectEqualStrings("val_bytes_per_token", info.val_bpt_source);

    // Exact BPB formula: val_nll / (ln(2) * val_bytes_per_token)
    const nll: f64 = 3.0;
    const expected_bpb = nll / (@log(2.0) * 3.938723564147949);
    try std.testing.expectApproxEqAbs(expected_bpb, computeBpb(nll, info.val_bytes_per_token), 1e-12);

    // Fallback to val_decoded_bytes_per_token and uint16 dtype
    const sample_u16 =
        \\{"dtype":"uint16","val_decoded_bytes_per_token":3.8125}
    ;
    const info_u16 = parseManifestInfo(std.testing.allocator, sample_u16);
    try std.testing.expectEqual(@as(usize, 2), info_u16.bpt);
    try std.testing.expectApproxEqAbs(@as(f64, 3.8125), info_u16.val_bytes_per_token, 1e-12);
    try std.testing.expectEqualStrings("val_decoded_bytes_per_token", info_u16.val_bpt_source);

    // Invalid JSON returns safe defaults
    const info_bad = parseManifestInfo(std.testing.allocator, "{bad");
    try std.testing.expectEqual(@as(usize, 4), info_bad.bpt);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), info_bad.val_bytes_per_token, 1e-12);
}

test "blackholePeakTflops matches exact 110-core p150a physics at 1350 MHz" {
    try std.testing.expectApproxEqAbs(@as(f64, 608.256), blackholePeakTflops(110, 1350, FID_LOFI), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 304.128), blackholePeakTflops(110, 1350, FID_HIFI2), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 202.7025), blackholePeakTflops(110, 1350, FID_HIFI3), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 152.064), blackholePeakTflops(110, 1350, FID_HIFI4), 1e-9);
    try std.testing.expectEqual(@as(f64, 0.0), blackholePeakTflops(0, 1350, FID_HIFI4));
    try std.testing.expectEqual(@as(f64, 0.0), blackholePeakTflops(110, 0, FID_LOFI));
}

test "exact parameter counts and active FLOP formulas match tie=0 (6,526,991) and tie=1 (5,478,415)" {
    var cfg = OsaiQuartzTtConfig{
        .device_id = 0,
        .vocab_size = 4096,
        .d_mem = 256,
        .n_scales = 4,
        .d_k = 256,
        .d_v = 256,
        .d_z = 256,
        .d_ode = 512,
        .d_phase = 4,
        .h_ep = 4,
        .h_lt = 4,
        .ltm_grid = 112,
        .ltm_top_m = 8,
        .ltm_cand_w = 0,
        .k_max = 6,
        .max_batch = 32,
        .max_seq_len = 512,
        .tie_embed = 1,
        .precision = PREC_BFP8,
        .math_fidelity = FID_HIFI2,
        .use_trace = 1,
        .beta_tick = 0.01,
        .beta_effort = 0.005,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
    };

    const st_tie1 = computeParamStats(cfg);
    try std.testing.expectEqual(@as(u64, 5_478_415), st_tie1.total_params);
    try std.testing.expectEqual(@as(u64, 4_429_839), st_tie1.non_embed_params);
    try std.testing.expectEqual(@as(u64, 3_211_264), st_tie1.ltm_dormant_params);
    try std.testing.expectEqual(@as(u64, 1024), st_tie1.kv_bytes_per_tok);

    var sum1: u64 = 0;
    for (0..OQTT_PARAM_COUNT) |id| sum1 += paramExpectedLen(cfg, id);
    try std.testing.expectEqual(st_tie1.total_params, sum1);

    // Exact active forward FLOPs/tok sanity check
    const echo_fl: f64 = 2.0 * (256.0 * 512.0 + 3.0 * 256.0 * 256.0);
    const ode_p: f64 = 512.0 * 772.0 + 512.0 + 256.0 * 512.0 + 256.0;
    const per_tick_lin: f64 = 2.0 * (2.0 * 256.0 * 256.0 + ode_p + 256.0 * 772.0 + 4096.0 * 256.0);
    const per_tick_ep: f64 = 512.0 * 512.0;
    const per_tick_ltm: f64 = 4.0 * (4.0 * 112.0 * 32.0 + 2.0 * 8.0 * 64.0);
    const expected_fwd: f64 = echo_fl + 6.0 * (per_tick_lin + per_tick_ep + per_tick_ltm);
    try std.testing.expectApproxEqAbs(expected_fwd, st_tie1.active_fwd_flops_per_tok, 1e-6);

    cfg.tie_embed = 0;
    const st_tie0 = computeParamStats(cfg);
    try std.testing.expectEqual(@as(u64, 6_526_991), st_tie0.total_params);
    try std.testing.expectEqual(@as(u64, 5_478_415), st_tie0.non_embed_params);
    var sum0: u64 = 0;
    for (0..OQTT_PARAM_COUNT) |id| sum0 += paramExpectedLen(cfg, id);
    try std.testing.expectEqual(st_tie0.total_params, sum0);
}

test "CPU FP64 Quartz v0.1 and v0.2 forward/backward finite-difference self-consistency" {
    const alloc = std.testing.allocator;
    const configs = [_]OsaiQuartzTtConfig{
        // v0.1: d_ode=0, h_ep=1, h_lt=1, tie_embed=0, exact allslots (G=2, top_m=4)
        .{
            .device_id = 0,
            .vocab_size = 8,
            .d_mem = 4,
            .n_scales = 2,
            .d_k = 4,
            .d_v = 4,
            .d_z = 4,
            .d_ode = 0,
            .d_phase = 2,
            .h_ep = 1,
            .h_lt = 1,
            .ltm_grid = 2,
            .ltm_top_m = 4,
            .ltm_cand_w = 2,
            .k_max = 3,
            .max_batch = 1,
            .max_seq_len = 4,
            .tie_embed = 0,
            .precision = PREC_BF16,
            .math_fidelity = FID_HIFI4,
            .use_trace = 0,
            .beta_tick = 0.05,
            .beta_effort = 0.07,
            .pop_threshold = 0.5,
            .rms_eps = 1e-6,
            .settle_eps = 1e-6,
        },
        // v0.2: d_ode=8, h_ep=2, h_lt=2, tie_embed=1, exact allslots (G=2, top_m=4)
        .{
            .device_id = 0,
            .vocab_size = 8,
            .d_mem = 8,
            .n_scales = 4,
            .d_k = 8,
            .d_v = 8,
            .d_z = 8,
            .d_ode = 8,
            .d_phase = 4,
            .h_ep = 2,
            .h_lt = 2,
            .ltm_grid = 2,
            .ltm_top_m = 4,
            .ltm_cand_w = 2,
            .k_max = 3,
            .max_batch = 1,
            .max_seq_len = 4,
            .tie_embed = 1,
            .precision = PREC_BFP8,
            .math_fidelity = FID_HIFI2,
            .use_trace = 0,
            .beta_tick = 0.03,
            .beta_effort = 0.05,
            .pop_threshold = 0.5,
            .rms_eps = 1e-6,
            .settle_eps = 1e-6,
        },
    };

    const inputs = [_]u32{ 1, 3, 2, 5 };
    const targets = [_]u32{ 3, IGNORE_TARGET, 5, 0 };
    const eps: f64 = 1e-6;

    for (configs) |cfg| {
        var ref = try RefQuartz.initFromSeed(alloc, cfg, 0x1234_5678_9ABC_DEF0);
        defer ref.deinit();

        const base = try ref.forwardBackward(&inputs, &targets, @intCast(cfg.max_batch), @intCast(cfg.max_seq_len));
        defer base.deinit(alloc);
        try std.testing.expectEqual(@as(usize, 3), base.active);
        try std.testing.expect(std.math.isFinite(base.loss));

        // Copy analytical gradients before finite-difference perturbations overwrite ref.g.
        var ana_g: [OQTT_PARAM_COUNT][]f64 = undefined;
        var copied: usize = 0;
        defer {
            for (0..copied) |id| alloc.free(ana_g[id]);
        }
        for (0..OQTT_PARAM_COUNT) |id| {
            ana_g[id] = try alloc.dupe(f64, ref.g[id]);
            copied += 1;
        }

        // Check one element of every non-empty parameter tensor via central finite differences.
        for (0..OQTT_PARAM_COUNT) |id| {
            if (ref.p[id].len == 0) continue;
            const idx: usize = if (ref.p[id].len > 3) 3 else 0;
            const orig = ref.p[id][idx];

            ref.p[id][idx] = orig + eps;
            const mp = try ref.forwardBackward(&inputs, &targets, @intCast(cfg.max_batch), @intCast(cfg.max_seq_len));
            const lp = mp.loss;
            mp.deinit(alloc);

            ref.p[id][idx] = orig - eps;
            const mm = try ref.forwardBackward(&inputs, &targets, @intCast(cfg.max_batch), @intCast(cfg.max_seq_len));
            const lm = mm.loss;
            mm.deinit(alloc);

            ref.p[id][idx] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            const ag = ana_g[id][idx];
            const denom = @max(@max(@abs(fd), @abs(ag)), 1e-6);
            const rel_err = @abs(fd - ag) / denom;
            try std.testing.expect(rel_err < 1e-4);
        }
    }
}

test "cosineLr, metabolicScale, and fillBatchFromStream behave as expected" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), cosineLr(0, 100, 10, 1.0, 0.1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cosineLr(9, 100, 10, 1.0, 0.1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), cosineLr(100, 100, 10, 1.0, 0.1), 1e-6);

    try std.testing.expectEqual(@as(f32, 0.0), metabolicScale(0, 100, 0.25, 0.50));
    try std.testing.expectEqual(@as(f32, 0.0), metabolicScale(25, 100, 0.25, 0.50));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), metabolicScale(37, 100, 0.25, 0.50), 0.03);
    try std.testing.expectEqual(@as(f32, 1.0), metabolicScale(50, 100, 0.25, 0.50));
    try std.testing.expectEqual(@as(f32, 1.0), metabolicScale(99, 100, 0.25, 0.50));

    const toks = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18 };
    var inp: [6]u32 = undefined;
    var tgt: [6]u32 = undefined;
    var cur: usize = 0;
    fillBatchFromStream(&toks, &cur, 2, 3, &inp, &tgt);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 10, 11, 12, 13, 14, 15 }, &inp);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 11, 12, 13, 14, 15, 16 }, &tgt);
    try std.testing.expectEqual(@as(usize, 6), cur);
}
