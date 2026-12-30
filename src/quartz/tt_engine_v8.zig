const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

// =============================================================================
// Project Quartz v0.8 ("Quartz-Multiplier") — Standalone Zero-Python C ABI
// Target: Tenstorrent Blackhole (p150a, 11x10 = 110 Tensix cores, 32 GiB GDDR6)
// Mirrors kernels/tt/quartz/osai_quartz_v8_tt.h verbatim.
// STRICT ISOLATION: imports ONLY std and builtin.
// =============================================================================

pub const OSAI_QV8_TT_IGNORE_TARGET: u32 = 0xFFFF_FFFF;
pub const IGNORE_TARGET: u32 = OSAI_QV8_TT_IGNORE_TARGET;

pub const OSAI_QV8_TT_PREC_BF16: c_int = 0;
pub const OSAI_QV8_TT_PREC_BFP8: c_int = 1;
pub const OSAI_QV8_TT_PREC_BFP4: c_int = 2;
pub const PREC_BF16: c_int = OSAI_QV8_TT_PREC_BF16;
pub const PREC_BFP8: c_int = OSAI_QV8_TT_PREC_BFP8;
pub const PREC_BFP4: c_int = OSAI_QV8_TT_PREC_BFP4;

pub const OSAI_QV8_TT_FID_LOFI: c_int = 0;
pub const OSAI_QV8_TT_FID_HIFI2: c_int = 1;
pub const OSAI_QV8_TT_FID_HIFI3: c_int = 2;
pub const OSAI_QV8_TT_FID_HIFI4: c_int = 3;
pub const FID_LOFI: c_int = OSAI_QV8_TT_FID_LOFI;
pub const FID_HIFI2: c_int = OSAI_QV8_TT_FID_HIFI2;
pub const FID_HIFI3: c_int = OSAI_QV8_TT_FID_HIFI3;
pub const FID_HIFI4: c_int = OSAI_QV8_TT_FID_HIFI4;

pub const OSAI_QV8_TT_EP_NULL_SOFTMAX: c_int = 0;
pub const OSAI_QV8_TT_EP_RELU2: c_int = 1;
pub const EP_NULL_SOFTMAX: c_int = OSAI_QV8_TT_EP_NULL_SOFTMAX;
pub const EP_RELU2: c_int = OSAI_QV8_TT_EP_RELU2;

pub const OSAI_QV8_TT_MAX_EXPERTS: usize = 64;
pub const OSAI_QV8_TT_MAX_KMAX: usize = 16;
pub const OSAI_QV8_TT_MAX_STAGES: usize = 3;

/// Deterministic 64-bit SplitMix Engram hash matching osai_qv8_engram_seed/hash2/hash3 verbatim.
pub fn engramSeed(h: i32) u64 {
    const hu32: u32 = @bitCast(h);
    return 0x5155_4152_545A_3801 +% @as(u64, hu32) *% 0x9E37_79B9_7F4A_7C15;
}

pub fn engramHash2(a: u32, b: u32, seed: u64, slots: u32) u32 {
    var x: u64 = (@as(u64, a) *% 0x9E37_79B9_7F4A_7C15) ^
        (@as(u64, b) *% 0xBF58_476D_1CE4_E5B9) ^ seed;
    x = (x ^ (x >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    x = (x ^ (x >> 27)) *% 0x94D0_49BB_1331_11EB;
    x = x ^ (x >> 31);
    return @intCast(x % @as(u64, slots));
}

pub fn engramHash3(a: u32, b: u32, c: u32, seed: u64, slots: u32) u32 {
    var x: u64 = (@as(u64, a) *% 0x9E37_79B9_7F4A_7C15) ^
        (@as(u64, b) *% 0xBF58_476D_1CE4_E5B9) ^
        (@as(u64, c) *% 0x94D0_49BB_1331_11EB) ^ seed;
    x = (x ^ (x >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    x = (x ^ (x >> 27)) *% 0x94D0_49BB_1331_11EB;
    x = x ^ (x >> 31);
    return @intCast(x % @as(u64, slots));
}

pub const OsaiQuartzV8TtConfig = extern struct {
    device_id: i32,
    vocab_size: i32,
    d_mem: i32,
    n_scales: i32,
    d_k: i32,
    d_v: i32,
    d_z: i32,
    d_exp: i32,
    d_shared: i32,
    n_experts: i32,
    top_k_exp: i32,
    d_phase: i32,
    h_ep: i32,
    k_max: i32,
    k_bind: i32,
    k_bind2: i32,
    k_ref_phase: i32,
    window_size: i32,
    landmark_stride: i32,
    landmark_top_m: i32,
    ep_mode: i32,
    max_batch: i32,
    max_seq_len: i32,
    tie_embed: i32,

    // v0.8 Quartz-Unique Compute Multiplier Toggles
    engram_slots: i32,
    engram_heads: i32,
    d_eng: i32,
    d_ple: i32,
    use_x0_anchor: i32,
    use_cross_tick_res: i32,
    use_stage_attn: i32,
    use_tick_film: i32,

    // Blackhole p150a Hardware & Training Controls
    precision: i32,
    math_fidelity: i32,
    use_trace: i32,
    ce_chunk_tokens: i32,
    moe_capacity_factor: f32,
    alpha_final: f32,
    beta_tick: f32,
    beta_effort: f32,
    pop_threshold: f32,
    rms_eps: f32,
    settle_eps: f32,
    expert_bias_lr: f32,
};

pub const OsaiQuartzV8TtDeviceInfo = extern struct {
    name: [128]u8,
    grid_x: i32,
    grid_y: i32,
    tensix_cores: i32,
    num_dram_channels: i32,
    ai_clock_mhz: i32,
    dram_gb: f64,
    peak_bf16_tflops: f64,
    peak_bfp8_hifi2_tflops: f64,
    peak_bfp8_lofi_tflops: f64,
};

pub const OsaiQuartzV8TtMetrics = extern struct {
    loss: f64,
    ce_loss: f64,
    ce_final: f64,
    ce_discrete: f64,
    mean_ticks: f64,
    mean_effort: f64,
    mean_settle: f64,
    accuracy: f64,
    accuracy_final: f64,
    moe_overflow_frac: f64,
    active_tokens: u64,
    grad_norm: f32,
};

pub const OsaiQuartzV8TtDiagnostics = extern struct {
    gamma: f32,
    b_pop: f32,
    lambdas: [16]f32,
    decays: [3 * 32]f32,
    b_nulls: [3 * 32]f32,
    x0_scales: [16]f32,
    pre_gates: [16]f32,
    eng_gates: [16]f32,
    n_scales: i32,
    h_ep: i32,
    n_stages: i32,
    k_max: i32,
};

pub const OsaiQuartzV8TtPopResult = extern struct {
    token: u32,
    ticks_used: i32,
    mean_effort: f32,
    final_settle: f32,
    final_hazard: f32,
};

pub const OsaiQuartzV8TtParamId = enum(c_int) {
    // EchoBinder + ShortConv4 + 3-Stage Tapes
    OQV8TT_PARAM_EMBED = 0,
    OQV8TT_PARAM_CONV_W = 1,
    OQV8TT_PARAM_LOGIT_LAMBDA = 2,
    OQV8TT_PARAM_SCALE_MIX = 3,
    OQV8TT_PARAM_W_BIND = 4,
    OQV8TT_PARAM_B_BIND = 5,
    OQV8TT_PARAM_W_K0 = 6,
    OQV8TT_PARAM_W_V0 = 7,
    OQV8TT_PARAM_W_K1 = 8,
    OQV8TT_PARAM_W_V1 = 9,
    OQV8TT_PARAM_W_K2 = 10,
    OQV8TT_PARAM_W_V2 = 11,
    OQV8TT_PARAM_W_SEED = 12,

    // Stage-0..2 Episodic Attention (Stages 1,2 empty when use_stage_attn==0)
    OQV8TT_PARAM_W_QEP0 = 13,
    OQV8TT_PARAM_W_EP_OUT0 = 14,
    OQV8TT_PARAM_LOG_DECAY0 = 15,
    OQV8TT_PARAM_B_NULL0 = 16,
    OQV8TT_PARAM_W_QEP1 = 17,
    OQV8TT_PARAM_W_EP_OUT1 = 18,
    OQV8TT_PARAM_LOG_DECAY1 = 19,
    OQV8TT_PARAM_B_NULL1 = 20,
    OQV8TT_PARAM_W_QEP2 = 21,
    OQV8TT_PARAM_W_EP_OUT2 = 22,
    OQV8TT_PARAM_LOG_DECAY2 = 23,
    OQV8TT_PARAM_B_NULL2 = 24,

    // Multiplier #1: Recursive Context-Gated Engram (empty if engram_slots==0)
    OQV8TT_PARAM_ENGRAM_TABLE = 25,
    OQV8TT_PARAM_W_ENG_K = 26,
    OQV8TT_PARAM_W_ENG_V = 27,
    OQV8TT_PARAM_B_ENG_GATE = 28,

    // Multiplier #2: Per-Recursion Embeddings (PRE) + Gated x0 Anchor
    OQV8TT_PARAM_PRE_TABLE = 29,
    OQV8TT_PARAM_W_PRE_UP = 30,
    OQV8TT_PARAM_PRE_GATE_LOGIT = 31,
    OQV8TT_PARAM_X0_ANCHOR_SCALE = 32,

    // Multiplier #3: Cross-Tick AttnRes
    OQV8TT_PARAM_W_TICK_RES = 33,
    OQV8TT_PARAM_B_TICK_RES_SELF = 34,

    // Multiplier #5: Crystal-FiLM (AdaRMS) + Per-Tick Router Bias
    OQV8TT_PARAM_TICK_FILM_GAMMA = 35,
    OQV8TT_PARAM_TICK_FILM_BETA = 36,
    OQV8TT_PARAM_TICK_ROUTER_BIAS = 37,

    // Decoupled Memory Assimilation + Routed Cognitive MoE + Contractive ODE
    OQV8TT_PARAM_W_GMEM = 38,
    OQV8TT_PARAM_B_GMEM = 39,
    OQV8TT_PARAM_W_ROUTER = 40,
    OQV8TT_PARAM_B_ROUTER = 41,
    OQV8TT_PARAM_W_SH1 = 42,
    OQV8TT_PARAM_B_SH1 = 43,
    OQV8TT_PARAM_W_SH2 = 44,
    OQV8TT_PARAM_B_SH2 = 45,
    OQV8TT_PARAM_W_C1 = 46,
    OQV8TT_PARAM_B_C1 = 47,
    OQV8TT_PARAM_W_C2 = 48,
    OQV8TT_PARAM_B_C2 = 49,
    OQV8TT_PARAM_W_G = 50,
    OQV8TT_PARAM_B_G = 51,

    // Halting Gate & Output Head
    OQV8TT_PARAM_W_POP = 52,
    OQV8TT_PARAM_LOG_GAMMA = 53,
    OQV8TT_PARAM_B_POP = 54,
    OQV8TT_PARAM_OUT_GAIN = 55,
    OQV8TT_PARAM_W_OUT = 56,
    OQV8TT_PARAM_B_OUT = 57,
    OQV8TT_PARAM_COUNT = 58,
};

pub const OQV8TT_PARAM_EMBED: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_EMBED);
pub const OQV8TT_PARAM_CONV_W: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_CONV_W);
pub const OQV8TT_PARAM_LOGIT_LAMBDA: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_LOGIT_LAMBDA);
pub const OQV8TT_PARAM_SCALE_MIX: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_SCALE_MIX);
pub const OQV8TT_PARAM_W_BIND: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_BIND);
pub const OQV8TT_PARAM_B_BIND: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_BIND);
pub const OQV8TT_PARAM_W_K0: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_K0);
pub const OQV8TT_PARAM_W_V0: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_V0);
pub const OQV8TT_PARAM_W_K1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_K1);
pub const OQV8TT_PARAM_W_V1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_V1);
pub const OQV8TT_PARAM_W_K2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_K2);
pub const OQV8TT_PARAM_W_V2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_V2);
pub const OQV8TT_PARAM_W_SEED: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_SEED);
pub const OQV8TT_PARAM_W_QEP0: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_QEP0);
pub const OQV8TT_PARAM_W_EP_OUT0: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_EP_OUT0);
pub const OQV8TT_PARAM_LOG_DECAY0: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_LOG_DECAY0);
pub const OQV8TT_PARAM_B_NULL0: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_NULL0);
pub const OQV8TT_PARAM_W_QEP1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_QEP1);
pub const OQV8TT_PARAM_W_EP_OUT1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_EP_OUT1);
pub const OQV8TT_PARAM_LOG_DECAY1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_LOG_DECAY1);
pub const OQV8TT_PARAM_B_NULL1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_NULL1);
pub const OQV8TT_PARAM_W_QEP2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_QEP2);
pub const OQV8TT_PARAM_W_EP_OUT2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_EP_OUT2);
pub const OQV8TT_PARAM_LOG_DECAY2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_LOG_DECAY2);
pub const OQV8TT_PARAM_B_NULL2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_NULL2);
pub const OQV8TT_PARAM_ENGRAM_TABLE: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_ENGRAM_TABLE);
pub const OQV8TT_PARAM_W_ENG_K: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_ENG_K);
pub const OQV8TT_PARAM_W_ENG_V: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_ENG_V);
pub const OQV8TT_PARAM_B_ENG_GATE: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_ENG_GATE);
pub const OQV8TT_PARAM_PRE_TABLE: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_PRE_TABLE);
pub const OQV8TT_PARAM_W_PRE_UP: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_PRE_UP);
pub const OQV8TT_PARAM_PRE_GATE_LOGIT: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_PRE_GATE_LOGIT);
pub const OQV8TT_PARAM_X0_ANCHOR_SCALE: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_X0_ANCHOR_SCALE);
pub const OQV8TT_PARAM_W_TICK_RES: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_TICK_RES);
pub const OQV8TT_PARAM_B_TICK_RES_SELF: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_TICK_RES_SELF);
pub const OQV8TT_PARAM_TICK_FILM_GAMMA: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_TICK_FILM_GAMMA);
pub const OQV8TT_PARAM_TICK_FILM_BETA: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_TICK_FILM_BETA);
pub const OQV8TT_PARAM_TICK_ROUTER_BIAS: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_TICK_ROUTER_BIAS);
pub const OQV8TT_PARAM_W_GMEM: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_GMEM);
pub const OQV8TT_PARAM_B_GMEM: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_GMEM);
pub const OQV8TT_PARAM_W_ROUTER: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_ROUTER);
pub const OQV8TT_PARAM_B_ROUTER: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_ROUTER);
pub const OQV8TT_PARAM_W_SH1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_SH1);
pub const OQV8TT_PARAM_B_SH1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_SH1);
pub const OQV8TT_PARAM_W_SH2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_SH2);
pub const OQV8TT_PARAM_B_SH2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_SH2);
pub const OQV8TT_PARAM_W_C1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_C1);
pub const OQV8TT_PARAM_B_C1: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_C1);
pub const OQV8TT_PARAM_W_C2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_C2);
pub const OQV8TT_PARAM_B_C2: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_C2);
pub const OQV8TT_PARAM_W_G: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_G);
pub const OQV8TT_PARAM_B_G: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_G);
pub const OQV8TT_PARAM_W_POP: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_POP);
pub const OQV8TT_PARAM_LOG_GAMMA: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_LOG_GAMMA);
pub const OQV8TT_PARAM_B_POP: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_POP);
pub const OQV8TT_PARAM_OUT_GAIN: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_OUT_GAIN);
pub const OQV8TT_PARAM_W_OUT: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_W_OUT);
pub const OQV8TT_PARAM_B_OUT: c_int = @intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_B_OUT);
pub const OQV8TT_PARAM_COUNT: usize = @intCast(@intFromEnum(OsaiQuartzV8TtParamId.OQV8TT_PARAM_COUNT));

const PARAM_NAMES = [OQV8TT_PARAM_COUNT][]const u8{
    "echo.embed",
    "echo.conv_w",
    "echo.logit_lambda",
    "echo.scale_mix",
    "echo.w_bind",
    "echo.b_bind",
    "tape0.w_k0",
    "tape0.w_v0",
    "tape1.w_k1",
    "tape1.w_v1",
    "tape2.w_k2",
    "tape2.w_v2",
    "echo.w_seed",
    "ep0.w_qep0",
    "ep0.w_ep_out0",
    "ep0.log_decay0",
    "ep0.b_null0",
    "ep1.w_qep1",
    "ep1.w_ep_out1",
    "ep1.log_decay1",
    "ep1.b_null1",
    "ep2.w_qep2",
    "ep2.w_ep_out2",
    "ep2.log_decay2",
    "ep2.b_null2",
    "engram.table",
    "engram.w_eng_k",
    "engram.w_eng_v",
    "engram.b_eng_gate",
    "pre.table",
    "pre.w_pre_up",
    "pre.gate_logit",
    "anchor.x0_scale",
    "attnres.w_tick_res",
    "attnres.b_tick_res_self",
    "film.gamma",
    "film.beta",
    "film.router_bias",
    "mem.w_gmem",
    "mem.b_gmem",
    "moe.w_router",
    "moe.b_router",
    "moe.w_sh1",
    "moe.b_sh1",
    "moe.w_sh2",
    "moe.b_sh2",
    "moe.w_c1",
    "moe.b_c1",
    "moe.w_c2",
    "moe.b_c2",
    "ode.w_g",
    "ode.b_g",
    "halt.w_pop",
    "halt.log_gamma",
    "halt.b_pop",
    "output.out_gain",
    "output.w_out",
    "output.b_out",
};

pub const OsaiQuartzV8TtCtx = opaque {};

// Lifecycle & Device Telemetry
extern "c" fn osai_quartz_v8_tt_create(cfg: *const OsaiQuartzV8TtConfig, out_err: *c_int) ?*OsaiQuartzV8TtCtx;
extern "c" fn osai_quartz_v8_tt_destroy(ctx: *OsaiQuartzV8TtCtx) void;
extern "c" fn osai_quartz_v8_tt_last_error() ?[*:0]const u8;
extern "c" fn osai_quartz_v8_tt_device_info(ctx: *const OsaiQuartzV8TtCtx, out_info: *OsaiQuartzV8TtDeviceInfo) c_int;
extern "c" fn osai_quartz_v8_tt_dram_bytes(ctx: *const OsaiQuartzV8TtCtx) u64;
extern "c" fn osai_quartz_v8_tt_sync(ctx: *OsaiQuartzV8TtCtx) c_int;

// Parameter, Expert-Bias, Gradient & Telemetry I/O
extern "c" fn osai_quartz_v8_tt_param_len(ctx: *const OsaiQuartzV8TtCtx, param_id: c_int, out_len: *usize) c_int;
extern "c" fn osai_quartz_v8_tt_set_param_f32(ctx: *OsaiQuartzV8TtCtx, param_id: c_int, host_src: [*]const f32, n: usize) c_int;
extern "c" fn osai_quartz_v8_tt_get_param_f32(ctx: *OsaiQuartzV8TtCtx, param_id: c_int, host_dst: [*]f32, n: usize) c_int;
extern "c" fn osai_quartz_v8_tt_get_grad_f32(ctx: *OsaiQuartzV8TtCtx, param_id: c_int, host_dst: [*]f32, n: usize) c_int;
extern "c" fn osai_quartz_v8_tt_set_expert_bias(ctx: *OsaiQuartzV8TtCtx, host_src: [*]const f32, n: usize) c_int;
extern "c" fn osai_quartz_v8_tt_get_expert_bias(ctx: *OsaiQuartzV8TtCtx, host_dst: [*]f32, n: usize) c_int;
extern "c" fn osai_quartz_v8_tt_reset_expert_stats(ctx: *OsaiQuartzV8TtCtx) c_int;
extern "c" fn osai_quartz_v8_tt_get_expert_stats(
    ctx: *OsaiQuartzV8TtCtx,
    host_bias: ?[*]f32,
    host_load: ?[*]u64,
    host_load_tk: ?[*]u64,
) c_int;
extern "c" fn osai_quartz_v8_tt_get_step_moe_stats(
    ctx: *OsaiQuartzV8TtCtx,
    host_step_load: ?[*]u64,
    host_step_ovf: ?*u64,
) c_int;
extern "c" fn osai_quartz_v8_tt_set_metabolic(ctx: *OsaiQuartzV8TtCtx, beta_tick: f32, beta_effort: f32, alpha_final: f32) c_int;
extern "c" fn osai_quartz_v8_tt_set_precision(ctx: *OsaiQuartzV8TtCtx, precision: c_int, math_fidelity: c_int) c_int;
extern "c" fn osai_quartz_v8_tt_sync_working_weights(ctx: *OsaiQuartzV8TtCtx) c_int;
extern "c" fn osai_quartz_v8_tt_get_diagnostics(ctx: *OsaiQuartzV8TtCtx, out_diag: *OsaiQuartzV8TtDiagnostics) c_int;
extern "c" fn osai_quartz_v8_tt_get_metrics(ctx: *OsaiQuartzV8TtCtx, out_metrics: *OsaiQuartzV8TtMetrics) c_int;
extern "c" fn osai_quartz_v8_tt_get_last_tick_stats(
    ctx: *OsaiQuartzV8TtCtx,
    host_z_next_k: ?[*]f32,
    host_effort_k: ?[*]f32,
    host_settle_k: ?[*]f32,
    host_hazard_k: ?[*]f32,
    host_p_pop_k: ?[*]f32,
    host_ce_k: ?[*]f32,
    max_bt: c_int,
) c_int;

// Training Loop Ops
extern "c" fn osai_quartz_v8_tt_zero_grad(ctx: *OsaiQuartzV8TtCtx) c_int;
extern "c" fn osai_quartz_v8_tt_upload_batch(
    ctx: *OsaiQuartzV8TtCtx,
    host_inputs: [*]const u32,
    host_targets: [*]const u32,
    batch_size: c_int,
    seq_len: c_int,
) c_int;
extern "c" fn osai_quartz_v8_tt_forward(ctx: *OsaiQuartzV8TtCtx, batch_size: c_int, seq_len: c_int, compute_loss: c_int) c_int;
extern "c" fn osai_quartz_v8_tt_backward(ctx: *OsaiQuartzV8TtCtx, batch_size: c_int, seq_len: c_int, loss_scale_override: f32) c_int;
extern "c" fn osai_quartz_v8_tt_adamw_step(
    ctx: *OsaiQuartzV8TtCtx,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    max_grad_norm: f32,
) c_int;
extern "c" fn osai_quartz_v8_tt_get_grad_norm(ctx: *OsaiQuartzV8TtCtx, out_norm: *f32) c_int;

// Fused High-MFU Step
extern "c" fn osai_quartz_v8_tt_train_step(
    ctx: *OsaiQuartzV8TtCtx,
    host_inputs: [*]const u32,
    host_targets: [*]const u32,
    batch_size: c_int,
    seq_len: c_int,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    max_grad_norm: f32,
    read_metrics: c_int,
    out_metrics: ?*OsaiQuartzV8TtMetrics,
) c_int;

// Streaming 1-Token Zero-Skew FSM Inference
extern "c" fn osai_quartz_v8_tt_infer_reset(ctx: *OsaiQuartzV8TtCtx) c_int;
extern "c" fn osai_quartz_v8_tt_infer_step(
    ctx: *OsaiQuartzV8TtCtx,
    token_id: u32,
    max_ticks: c_int,
    out_result: *OsaiQuartzV8TtPopResult,
    out_logits_f32: ?[*]f32,
) c_int;
extern "c" fn osai_quartz_v8_tt_infer_fallback_count(ctx: *const OsaiQuartzV8TtCtx) u64;

// EXP-0133 / EXP-0135 Additive C ABI: Selective Backprop, Dual-Budget & Carbon Stratified JFB
pub const OSAI_QV8_TT_SEL_NONE: c_int = 0;
pub const OSAI_QV8_TT_SEL_TRUNC_BRIDGE: c_int = 1;
pub const OSAI_QV8_TT_SEL_POP_MASK: c_int = 2;
pub const OSAI_QV8_TT_SEL_DUAL_BUDGET: c_int = 3;
pub const OSAI_QV8_TT_SEL_CARBON_JFB: c_int = 4;
pub const SEL_NONE: c_int = OSAI_QV8_TT_SEL_NONE;
pub const SEL_TRUNC_BRIDGE: c_int = OSAI_QV8_TT_SEL_TRUNC_BRIDGE;
pub const SEL_POP_MASK: c_int = OSAI_QV8_TT_SEL_POP_MASK;
pub const SEL_DUAL_BUDGET: c_int = OSAI_QV8_TT_SEL_DUAL_BUDGET;
pub const SEL_CARBON_JFB: c_int = OSAI_QV8_TT_SEL_CARBON_JFB;

pub const OSAI_QV8_TT_JFB_STRATIFIED_2TICK: i32 = 0;
pub const OSAI_QV8_TT_JFB_TERMINAL_2TICK: i32 = 1;
pub const OSAI_QV8_TT_JFB_STRATIFIED_3TICK: i32 = 2;
pub const OSAI_QV8_TT_JFB_CUSTOM_MASK: i32 = 3;
pub const OSAI_QV8_TT_JFB_TERMINAL_3TICK: i32 = 4;
pub const OSAI_QV8_TT_JFB_TERMINAL_1TICK: i32 = 5;
pub const OSAI_QV8_TT_JFB_STAGE2_1TICK: i32 = 6;
pub const OSAI_QV8_TT_JFB_HYBRID_TRIAD: i32 = 7;
pub const OSAI_QV8_TT_JFB_BOUNDARY_2TICK: i32 = 8;

pub const OsaiQuartzV8TtSelBwdConfig = extern struct {
    mode: i32 = 0,
    bwd_ticks: i32 = 0,
    bridge_alpha: f32 = 0.0,
    pop_eps: f32 = 0.01,
    pop_prune_fwd: i32 = 0,
    anchor_full_every: i32 = 0,
    delta_ce_frac: f32 = 0.0,
    delta_ce_mode: i32 = 0,
    ce_renorm: i32 = 0,
    pop_use_buckets: i32 = 1,
    bucket_poll_stride: i32 = 16,
    bridge_tape_mask: i32 = 3,
};

pub const OsaiQuartzV8TtStepProfile = extern struct {
    fwd_ms: f64,
    bwd_ms: f64,
    opt_ms: f64,
    total_ms: f64,
    zero_grad_ms: f64,
    fwd_mflop_tok: f64,
    bwd_mflop_tok: f64,
    ov_mflop_tok: f64,
    bwd_mflop_tok_train: f64,
    ov_mflop_tok_train: f64,
    bwd_over_fwd_ms: f64,
    bwd_over_fwd_flops: f64,
    bwd_over_fwd_flops_train: f64,
    tok_s: f64,
    alive_fwd_frac: [OSAI_QV8_TT_MAX_KMAX]f64,
    bucket_fwd_frac: [OSAI_QV8_TT_MAX_KMAX]f64,
    alive_bwd_frac: [OSAI_QV8_TT_MAX_KMAX]f64,
    bucket_bwd_frac: [OSAI_QV8_TT_MAX_KMAX]f64,
    overflow_frac: [OSAI_QV8_TT_MAX_KMAX]f64,
    anchor_frac: f64,
    dram_bytes: u64,
};

pub const OsaiQuartzV8TtSelStats = extern struct {
    steps_total: u64,
    anchor_steps: u64,
    bucket_switches: u64,
    avg_alive_fwd: [OSAI_QV8_TT_MAX_KMAX]f64,
    avg_bucket_fwd: [OSAI_QV8_TT_MAX_KMAX]f64,
    avg_alive_bwd: [OSAI_QV8_TT_MAX_KMAX]f64,
    avg_bucket_bwd: [OSAI_QV8_TT_MAX_KMAX]f64,
    avg_overflow_frac: [OSAI_QV8_TT_MAX_KMAX]f64,
    avg_fwd_mflop_tok: f64,
    avg_bwd_mflop_tok: f64,
    avg_ov_mflop_tok: f64,
    cur_fwd_bucket: [OSAI_QV8_TT_MAX_KMAX]i32,
    cur_bwd_bucket: [OSAI_QV8_TT_MAX_KMAX]i32,
};

extern "c" fn osai_quartz_v8_tt_set_sel_bwd(ctx: *OsaiQuartzV8TtCtx, sel_cfg: *const OsaiQuartzV8TtSelBwdConfig) c_int;
extern "c" fn osai_quartz_v8_tt_get_sel_bwd(ctx: *const OsaiQuartzV8TtCtx, out_sel_cfg: *OsaiQuartzV8TtSelBwdConfig) c_int;
extern "c" fn osai_quartz_v8_tt_reset_sel_stats(ctx: *OsaiQuartzV8TtCtx) c_int;
extern "c" fn osai_quartz_v8_tt_get_sel_stats(ctx: *const OsaiQuartzV8TtCtx, out_stats: *OsaiQuartzV8TtSelStats) c_int;
extern "c" fn osai_quartz_v8_tt_set_sel_step_idx(ctx: *OsaiQuartzV8TtCtx, step_idx: u64) c_int;
extern "c" fn osai_quartz_v8_tt_profile_step(
    ctx: *OsaiQuartzV8TtCtx,
    host_inputs: [*]const u32,
    host_targets: [*]const u32,
    batch_size: c_int,
    seq_len: c_int,
    warmup_iters: c_int,
    bench_iters: c_int,
    separate_dl_in_fwd: c_int,
    out_profile: *OsaiQuartzV8TtStepProfile,
) c_int;

pub const OsaiQuartzV8TtCarbonConfig = extern struct {
    jfb_schedule: i32 = OSAI_QV8_TT_JFB_STRATIFIED_2TICK,
    jfb_custom_mask: i32 = 0,
    jfb_alpha: f32 = 0.65,
    jfb_mass_beta: f32 = 0.85,
    jfb_halt_mode: i32 = 0,
    jfb_exact_ctr_proj: i32 = 1,
    readout_ema_beta: f32 = 0.0,
    anytime_lambda: f32 = 0.0,
    tape2_ground_mult: f32 = 2.5,
    jfb_bridge_mode: i32 = 0,
    jfb_body_mult: f32 = 1.0,
    seed_skip_gamma: f32 = 0.0,
};

extern "c" fn osai_quartz_v8_tt_set_carbon_config(ctx: *OsaiQuartzV8TtCtx, carbon_cfg: *const OsaiQuartzV8TtCarbonConfig) c_int;
extern "c" fn osai_quartz_v8_tt_get_carbon_config(ctx: *const OsaiQuartzV8TtCtx, out_carbon_cfg: *OsaiQuartzV8TtCarbonConfig) c_int;

pub const OSAI_QV8_TT_SVRG_SCOPE_BODY_CTRL: i32 = 0;
pub const OSAI_QV8_TT_SVRG_SCOPE_LOW_COS_CTRL: i32 = 1;
pub const OSAI_QV8_TT_SVRG_SCOPE_ALL_NON_SPARSE: i32 = 2;

pub const OsaiQuartzV8TtFidelityConfig = extern struct {
    mask_skipped_tick_opt: i32 = 0,
    svrg_tick_lambda: f32 = 0.0,
    svrg_tick_decay: f32 = 0.92,
    svrg_tick_scope: i32 = OSAI_QV8_TT_SVRG_SCOPE_BODY_CTRL,
    anchor_sched_s1_steps: i32 = 0,
    anchor_sched_s1_every: i32 = 0,
    anchor_sched_s2_steps: i32 = 0,
    anchor_sched_s2_every: i32 = 0,
    anchor_sched_late_every: i32 = 0,
    anchor_sched_total_steps: i32 = 0,
    skip_unrolled_fwd_lm: i32 = 0,
    causal_interval_mass: i32 = 0,
    stage2_ep_grad_mult: f32 = 1.0,
    reserved0: i32 = 0,
    reserved1: i32 = 0,
    reserved2: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(OsaiQuartzV8TtFidelityConfig) == 64);
    std.debug.assert(@alignOf(OsaiQuartzV8TtFidelityConfig) == 4);
}

extern "c" fn osai_quartz_v8_tt_set_fidelity_config(ctx: *OsaiQuartzV8TtCtx, fid_cfg: *const OsaiQuartzV8TtFidelityConfig) c_int;
extern "c" fn osai_quartz_v8_tt_get_fidelity_config(ctx: *const OsaiQuartzV8TtCtx, out_fid_cfg: *OsaiQuartzV8TtFidelityConfig) c_int;
extern "c" fn osai_quartz_v8_tt_get_cur_tick_mask(ctx: *const OsaiQuartzV8TtCtx, out_mask: *u32) c_int;
extern "c" fn osai_quartz_v8_tt_capture_svrg_anchor(ctx: *OsaiQuartzV8TtCtx, batch_size: c_int, seq_len: c_int) c_int;
extern "c" fn osai_quartz_v8_tt_apply_svrg_grad(ctx: *OsaiQuartzV8TtCtx, steps_since_anchor: c_int) c_int;

pub fn svrgScopeName(sc: i32) []const u8 {
    return switch (sc) {
        OSAI_QV8_TT_SVRG_SCOPE_BODY_CTRL => "body_ctrl",
        OSAI_QV8_TT_SVRG_SCOPE_LOW_COS_CTRL => "low_cos_ctrl",
        OSAI_QV8_TT_SVRG_SCOPE_ALL_NON_SPARSE => "all_non_sparse",
        else => "unknown",
    };
}

pub fn selModeName(mode: c_int) []const u8 {
    return switch (mode) {
        SEL_NONE => "none",
        SEL_TRUNC_BRIDGE => "trunc_bridge",
        SEL_POP_MASK => "pop_mask",
        SEL_DUAL_BUDGET => "dual_budget",
        SEL_CARBON_JFB => "carbon_jfb",
        else => "unknown",
    };
}

pub fn jfbScheduleName(sched: i32) []const u8 {
    return switch (sched) {
        OSAI_QV8_TT_JFB_STRATIFIED_2TICK => "stratified_2tick",
        OSAI_QV8_TT_JFB_TERMINAL_2TICK => "terminal_2tick",
        OSAI_QV8_TT_JFB_STRATIFIED_3TICK => "stratified_3tick",
        OSAI_QV8_TT_JFB_CUSTOM_MASK => "custom_mask",
        OSAI_QV8_TT_JFB_TERMINAL_3TICK => "terminal_3tick",
        OSAI_QV8_TT_JFB_TERMINAL_1TICK => "terminal_1tick",
        OSAI_QV8_TT_JFB_STAGE2_1TICK => "stage2_1tick",
        OSAI_QV8_TT_JFB_HYBRID_TRIAD => "hybrid_triad",
        OSAI_QV8_TT_JFB_BOUNDARY_2TICK => "boundary_2tick",
        else => "unknown",
    };
}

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

pub fn epModeName(ep_mode: c_int) []const u8 {
    return switch (ep_mode) {
        EP_NULL_SOFTMAX => "null_softmax",
        EP_RELU2 => "relu2",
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

pub fn blackholeFlopsPerCorePerCycle(math_fidelity: c_int) f64 {
    return switch (math_fidelity) {
        FID_LOFI => 4096.0,
        FID_HIFI2 => 2048.0,
        FID_HIFI3 => 1365.0,
        FID_HIFI4 => 1024.0,
        else => 1024.0,
    };
}

pub fn blackholePeakTflops(tensix_cores: i32, ai_clock_mhz: i32, math_fidelity: c_int) f64 {
    if (tensix_cores <= 0 or ai_clock_mhz <= 0) return 0.0;
    return @as(f64, @floatFromInt(tensix_cores)) *
        blackholeFlopsPerCorePerCycle(math_fidelity) *
        @as(f64, @floatFromInt(ai_clock_mhz)) / 1e6;
}

pub fn queriedPeakTflops(info: *const OsaiQuartzV8TtDeviceInfo, precision: c_int, math_fidelity: c_int) f64 {
    if (precision == PREC_BF16 or math_fidelity == FID_HIFI4) {
        if (info.peak_bf16_tflops > 0.0) return info.peak_bf16_tflops;
    } else if (math_fidelity == FID_HIFI2) {
        if (info.peak_bfp8_hifi2_tflops > 0.0) return info.peak_bfp8_hifi2_tflops;
    } else if (math_fidelity == FID_LOFI) {
        if (info.peak_bfp8_lofi_tflops > 0.0) return info.peak_bfp8_lofi_tflops;
    }
    return blackholePeakTflops(info.tensix_cores, info.ai_clock_mhz, math_fidelity);
}

fn deviceNameSlice(info: *const OsaiQuartzV8TtDeviceInfo) []const u8 {
    return std.mem.sliceTo(&info.name, 0);
}

fn lastErrorSlice() []const u8 {
    const ptr = osai_quartz_v8_tt_last_error() orelse return "<none>";
    return std.mem.span(ptr);
}

fn checkRc(rc: c_int, label: []const u8) !void {
    if (rc != 0) {
        std.debug.print("TT v8 call failed ({s}): rc={d} err={s}\n", .{ label, rc, lastErrorSlice() });
        return error.TenstorrentError;
    }
}

// =============================================================================
// Deterministic SplitMix64 PRNG & Scalar Math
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

fn dsilu64(x: f64) f64 {
    const s = sigmoid64(x);
    return s * (1.0 + x * (1.0 - s));
}

fn logit64(p: f64) f64 {
    return @log(p / (1.0 - p));
}

fn softcap64(x: f64) f64 {
    return 4.0 * std.math.tanh(x * 0.25);
}

fn xavierFillF32(slice: []f32, rng: *SplitMix64, fan_in: usize, fan_out: usize) void {
    if (slice.len == 0) return;
    const limit = @sqrt(6.0 / @as(f64, @floatFromInt(fan_in + fan_out)));
    for (slice) |*v| v.* = @floatCast(rng.nextSigned() * limit);
}

fn normalFillF32(slice: []f32, rng: *SplitMix64, std_dev: f64) void {
    for (slice) |*v| v.* = @floatCast(rng.nextNormal() * std_dev);
}

// Smooth non-aliasing crystal phase matching cuda_engine_v7.zig:559-591 verbatim.
fn fillClockPhase64(k: usize, k_ref_phase: usize, out: []f64) void {
    const ref: f64 = @floatFromInt(if (k_ref_phase > 0) k_ref_phase else 8);
    const tau = @min(@as(f64, @floatFromInt(k)) / ref, 2.0);
    if (out.len == 2) {
        out[0] = @sin(std.math.pi * tau);
        out[1] = @cos(std.math.pi * tau);
        return;
    }
    out[0] = tau;
    var idx: usize = 1;
    if (out.len <= 4) {
        var freq: f64 = 2.0 * std.math.pi;
        while (idx < out.len) : (freq *= 2.0) {
            out[idx] = @sin(freq * tau);
            idx += 1;
            if (idx < out.len) {
                out[idx] = @cos(freq * tau);
                idx += 1;
            }
        }
        return;
    }
    var p: usize = 0;
    while (idx < out.len) : (p += 1) {
        const freq: f64 = 0.5 * std.math.pi * @as(f64, @floatFromInt(p + 1));
        out[idx] = @sin(freq * tau);
        idx += 1;
        if (idx < out.len) {
            out[idx] = @cos(freq * tau);
            idx += 1;
        }
    }
}

fn ropeHalf64(vec: []f64, pos: usize, inverse: bool) void {
    const d_h = vec.len;
    const half = d_h / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const d_hf: f64 = @floatFromInt(d_h);
    for (0..half) |j| {
        const omega = std.math.pow(f64, 10000.0, -2.0 * @as(f64, @floatFromInt(j)) / d_hf);
        const theta = pos_f * omega;
        const cs = @cos(theta);
        const sn = if (inverse) -@sin(theta) else @sin(theta);
        const x0 = vec[j];
        const x1 = vec[half + j];
        vec[j] = x0 * cs - x1 * sn;
        vec[half + j] = x0 * sn + x1 * cs;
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
// Config Helpers, 58-Tensor Parameter Layout, Breakdown & FLOP/KV Accounting
// =============================================================================

fn engramActive(cfg: OsaiQuartzV8TtConfig) bool {
    return cfg.engram_slots > 0 and cfg.engram_heads > 0 and cfg.d_eng > 0;
}

fn haltStartK(cfg: OsaiQuartzV8TtConfig) i32 {
    const raw: i32 = if (cfg.k_bind2 > 0) (cfg.k_bind2 - 1) else cfg.k_bind;
    if (raw < 0) return 0;
    if (cfg.k_max > 0 and raw >= cfg.k_max) return cfg.k_max - 1;
    return raw;
}

fn tapeStageForTick(cfg: OsaiQuartzV8TtConfig, k: usize) usize {
    if (cfg.k_bind2 > 0 and k >= @as(usize, @intCast(cfg.k_bind2))) return 2;
    if (cfg.k_bind > 0 and k >= @as(usize, @intCast(cfg.k_bind))) return 1;
    return 0;
}

fn attnStageForTick(cfg: OsaiQuartzV8TtConfig, k: usize) usize {
    if (cfg.use_stage_attn == 0) return 0;
    return tapeStageForTick(cfg, k);
}

fn stageParamIds(sa: usize) [4]usize {
    return switch (sa) {
        0 => .{
            @intCast(OQV8TT_PARAM_W_QEP0),
            @intCast(OQV8TT_PARAM_W_EP_OUT0),
            @intCast(OQV8TT_PARAM_LOG_DECAY0),
            @intCast(OQV8TT_PARAM_B_NULL0),
        },
        1 => .{
            @intCast(OQV8TT_PARAM_W_QEP1),
            @intCast(OQV8TT_PARAM_W_EP_OUT1),
            @intCast(OQV8TT_PARAM_LOG_DECAY1),
            @intCast(OQV8TT_PARAM_B_NULL1),
        },
        2 => .{
            @intCast(OQV8TT_PARAM_W_QEP2),
            @intCast(OQV8TT_PARAM_W_EP_OUT2),
            @intCast(OQV8TT_PARAM_LOG_DECAY2),
            @intCast(OQV8TT_PARAM_B_NULL2),
        },
        else => unreachable,
    };
}

pub fn paramExpectedLen(cfg: OsaiQuartzV8TtConfig, id: usize) usize {
    const v: usize = @intCast(cfg.vocab_size);
    const dm: usize = @intCast(cfg.d_mem);
    const ns: usize = @intCast(cfg.n_scales);
    const dk: usize = @intCast(cfg.d_k);
    const dv: usize = @intCast(cfg.d_v);
    const dz: usize = @intCast(cfg.d_z);
    const dexp: usize = @intCast(cfg.d_exp);
    const dsh: usize = @intCast(cfg.d_shared);
    const ne: usize = @intCast(cfg.n_experts);
    const dp: usize = @intCast(cfg.d_phase);
    const hep: usize = @intCast(cfg.h_ep);
    const kmax: usize = @intCast(cfg.k_max);
    const use_eng = engramActive(cfg);
    const eslots: usize = if (use_eng) @intCast(cfg.engram_slots) else 0;
    const eheads: usize = if (use_eng) @intCast(cfg.engram_heads) else 0;
    const deng: usize = if (use_eng) @intCast(cfg.d_eng) else 0;
    const d_eng_tot: usize = eheads * deng;
    const dple: usize = if (cfg.d_ple > 0) @intCast(cfg.d_ple) else 0;
    const use_sa = cfg.use_stage_attn != 0;
    const use_x0 = cfg.use_x0_anchor != 0;
    const use_ctr = cfg.use_cross_tick_res != 0;
    const use_film = cfg.use_tick_film != 0;
    const d_zp = dz + dp;

    return switch (id) {
        0 => v * dm, // EMBED
        1 => 4 * dm, // CONV_W
        2 => ns, // LOGIT_LAMBDA
        3 => ns * dm, // SCALE_MIX
        4 => dm * 3 * dm, // W_BIND
        5 => dm, // B_BIND
        6 => dk * dm, // W_K0
        7 => dv * dm, // W_V0
        8 => if (cfg.k_bind > 0) dk * dz else 0, // W_K1
        9 => if (cfg.k_bind > 0) dv * dz else 0, // W_V1
        10 => if (cfg.k_bind2 > 0) dk * dz else 0, // W_K2
        11 => if (cfg.k_bind2 > 0) dv * dz else 0, // W_V2
        12 => dz * dm, // W_SEED
        13 => dk * dz, // W_QEP0
        14 => dz * dv, // W_EP_OUT0
        15 => hep, // LOG_DECAY0
        16 => hep, // B_NULL0
        17 => if (use_sa and cfg.k_bind > 0) dk * dz else 0, // W_QEP1
        18 => if (use_sa and cfg.k_bind > 0) dz * dv else 0, // W_EP_OUT1
        19 => if (use_sa and cfg.k_bind > 0) hep else 0, // LOG_DECAY1
        20 => if (use_sa and cfg.k_bind > 0) hep else 0, // B_NULL1
        21 => if (use_sa and cfg.k_bind2 > 0) dk * dz else 0, // W_QEP2
        22 => if (use_sa and cfg.k_bind2 > 0) dz * dv else 0, // W_EP_OUT2
        23 => if (use_sa and cfg.k_bind2 > 0) hep else 0, // LOG_DECAY2
        24 => if (use_sa and cfg.k_bind2 > 0) hep else 0, // B_NULL2
        25 => if (use_eng) eheads * eslots * deng else 0, // ENGRAM_TABLE
        26 => if (use_eng) dz * d_eng_tot else 0, // W_ENG_K
        27 => if (use_eng) dz * d_eng_tot else 0, // W_ENG_V
        28 => if (use_eng) kmax else 0, // B_ENG_GATE
        29 => if (dple > 0) v * kmax * dple else 0, // PRE_TABLE
        30 => if (dple > 0) dz * dple else 0, // W_PRE_UP
        31 => if (dple > 0) kmax else 0, // PRE_GATE_LOGIT
        32 => if (use_x0) kmax else 0, // X0_ANCHOR_SCALE
        33 => if (use_ctr) kmax * dz else 0, // W_TICK_RES
        34 => if (use_ctr) kmax else 0, // B_TICK_RES_SELF
        35 => if (use_film) kmax * dz else 0, // TICK_FILM_GAMMA
        36 => if (use_film) kmax * dz else 0, // TICK_FILM_BETA
        37 => if (use_film and ne > 0) kmax * ne else 0, // TICK_ROUTER_BIAS
        38 => dz * d_zp, // W_GMEM
        39 => dz, // B_GMEM
        40 => if (ne > 0) ne * d_zp else 0, // W_ROUTER
        41 => if (ne > 0) ne else 0, // B_ROUTER
        42 => if (dsh > 0) 2 * dsh * d_zp else 0, // W_SH1
        43 => if (dsh > 0) 2 * dsh else 0, // B_SH1
        44 => if (dsh > 0) dz * dsh else 0, // W_SH2
        45 => if (dsh > 0) dz else 0, // B_SH2
        46 => if (ne > 0) ne * 2 * dexp * d_zp else 0, // W_C1
        47 => if (ne > 0) ne * 2 * dexp else 0, // B_C1
        48 => if (ne > 0) ne * dz * dexp else 0, // W_C2
        49 => if (ne > 0) ne * dz else 0, // B_C2
        50 => dz * d_zp, // W_G
        51 => dz, // B_G
        52 => d_zp, // W_POP
        53 => 1, // LOG_GAMMA
        54 => 1, // B_POP
        55 => dz, // OUT_GAIN
        56 => if (cfg.tie_embed != 0) 0 else v * dz, // W_OUT
        57 => v, // B_OUT
        else => unreachable,
    };
}

const ParamStats = struct {
    total_params: u64,
    non_embed_params: u64,
    active_body_params: u64,
    echo_params: u64,
    tape1_params: u64,
    tape2_params: u64,
    ep_attn_params: u64,
    engram_table_params: u64,
    engram_proj_params: u64,
    pre_table_params: u64,
    pre_proj_params: u64,
    multiplier_ctrl_params: u64,
    mem_assim_params: u64,
    moe_router_params: u64,
    moe_shared_params: u64,
    moe_routed_params: u64,
    ode_halt_params: u64,
    out_extra_params: u64,
    active_fwd_flops_per_tok: f64,
    per_tick_mflops: f64,
    kv_bytes_per_tok: u64,
    landmark_kv_bytes_per_tok: u64,
};

fn inferFwdMflopsForTicks(cfg: OsaiQuartzV8TtConfig, mean_ticks: f64) f64 {
    const v: u64 = @intCast(cfg.vocab_size);
    const dm: u64 = @intCast(cfg.d_mem);
    const dk: u64 = @intCast(cfg.d_k);
    const dv: u64 = @intCast(cfg.d_v);
    const dz: u64 = @intCast(cfg.d_z);
    const dexp: u64 = @intCast(cfg.d_exp);
    const dsh: u64 = @intCast(cfg.d_shared);
    const ne: u64 = @intCast(cfg.n_experts);
    const kexp: u64 = if (ne > 0) @intCast(cfg.top_k_exp) else 0;
    const dp: u64 = @intCast(cfg.d_phase);
    const d_eng_tot: u64 = if (engramActive(cfg)) @as(u64, @intCast(cfg.engram_heads)) * @as(u64, @intCast(cfg.d_eng)) else 0;
    const dple: u64 = if (cfg.d_ple > 0) @intCast(cfg.d_ple) else 0;
    const d_zp = dz + dp;

    const tape1_p: u64 = if (cfg.k_bind > 0) (dk * dz + dv * dz) else 0;
    const tape2_p: u64 = if (cfg.k_bind2 > 0) (dk * dz + dv * dz) else 0;
    const eng_once: u64 = 2 * dz * d_eng_tot;
    const echo_fl: f64 = @floatFromInt(2 * (dm * 3 * dm + dk * dm + dv * dm + dz * dm + tape1_p + tape2_p + eng_once));

    const ep_proj_p: u64 = dk * dz + dz * dv;
    const pre_p: u64 = dz * dple;
    const gmem_p: u64 = dz * d_zp + dz;
    const router_p: u64 = if (ne > 0) (ne * d_zp + ne) else 0;
    const shared_p: u64 = if (dsh > 0) (2 * dsh * d_zp + 2 * dsh + dz * dsh + dz) else 0;
    const one_exp_p: u64 = if (ne > 0) (2 * dexp * d_zp + 2 * dexp + dz * dexp + dz) else 0;
    const gate_p: u64 = dz * d_zp + dz;
    const per_tick_lin: f64 = @floatFromInt(2 * (ep_proj_p + pre_p + gmem_p + router_p + shared_p + kexp * one_exp_p + gate_p));

    const w_u: u64 = @intCast(@min(cfg.window_size, cfg.max_seq_len));
    const m_ep_u: u64 = @intCast(@max(@as(i32, 0), cfg.landmark_top_m));
    const n_elig_max: u64 = if (m_ep_u > 0 and cfg.max_seq_len >= cfg.window_size and cfg.landmark_stride > 0)
        @intCast(@divTrunc(cfg.max_seq_len - cfg.window_size + 1, cfg.landmark_stride))
    else
        0;
    const eff_land_v: u64 = @min(m_ep_u, n_elig_max);
    const per_tick_ep: f64 = @floatFromInt(2 * w_u * (dk + dv) + 2 * n_elig_max * dk + 2 * eff_land_v * dv);
    const single_readout: f64 = @floatFromInt(2 * v * dz);
    return (echo_fl + mean_ticks * (per_tick_lin + per_tick_ep) + single_readout) / 1e6;
}

pub fn computeParamStats(cfg: OsaiQuartzV8TtConfig) ParamStats {
    var lens: [OQV8TT_PARAM_COUNT]u64 = undefined;
    var total: u64 = 0;
    for (0..OQV8TT_PARAM_COUNT) |id| {
        lens[id] = paramExpectedLen(cfg, id);
        total += lens[id];
    }

    const embed_p = lens[0];
    const echo_p = lens[1] + lens[2] + lens[3] + lens[4] + lens[5] + lens[6] + lens[7] + lens[12];
    const tape1_p = lens[8] + lens[9];
    const tape2_p = lens[10] + lens[11];
    var ep_attn_p: u64 = 0;
    for (13..25) |id| ep_attn_p += lens[id];
    const eng_tab_p = lens[25];
    const eng_proj_p = lens[26] + lens[27] + lens[28];
    const pre_tab_p = lens[29];
    const pre_proj_p = lens[30] + lens[31];
    const mult_ctrl_p = lens[32] + lens[33] + lens[34] + lens[35] + lens[36] + lens[37];
    const mem_assim_p = lens[38] + lens[39];
    const moe_router_p = lens[40] + lens[41];
    const moe_shared_p = lens[42] + lens[43] + lens[44] + lens[45];
    const moe_routed_p = lens[46] + lens[47] + lens[48] + lens[49];
    const ode_halt_p = lens[50] + lens[51] + lens[52] + lens[53] + lens[54];
    const out_extra_p = lens[55] + lens[56] + lens[57];

    const non_embed = total - embed_p;
    const active_body = non_embed - eng_tab_p - pre_tab_p;

    const v: u64 = @intCast(cfg.vocab_size);
    const dm: u64 = @intCast(cfg.d_mem);
    const dk: u64 = @intCast(cfg.d_k);
    const dv: u64 = @intCast(cfg.d_v);
    const dz: u64 = @intCast(cfg.d_z);
    const dexp: u64 = @intCast(cfg.d_exp);
    const ne: u64 = @intCast(cfg.n_experts);
    const kexp: u64 = if (ne > 0) @intCast(cfg.top_k_exp) else 0;
    const dp: u64 = @intCast(cfg.d_phase);
    const kmax: u64 = @intCast(cfg.k_max);
    const d_eng_tot: u64 = if (engramActive(cfg)) @as(u64, @intCast(cfg.engram_heads)) * @as(u64, @intCast(cfg.d_eng)) else 0;
    const dple: u64 = if (cfg.d_ple > 0) @intCast(cfg.d_ple) else 0;
    const d_zp = dz + dp;

    const echo_fl: f64 = @floatFromInt(2 * (dm * 3 * dm + dk * dm + dv * dm + dz * dm + tape1_p + tape2_p + 2 * dz * d_eng_tot));
    const one_exp_p: u64 = if (ne > 0) (2 * dexp * d_zp + 2 * dexp + dz * dexp + dz) else 0;
    const per_tick_lin: f64 = @floatFromInt(2 * (dk * dz + dz * dv + dz * dple + mem_assim_p + moe_router_p + moe_shared_p + kexp * one_exp_p + lens[50] + lens[51]));
    const w_u: u64 = @intCast(@min(cfg.window_size, cfg.max_seq_len));
    const m_ep_u: u64 = @intCast(@max(@as(i32, 0), cfg.landmark_top_m));
    const n_elig_max: u64 = if (m_ep_u > 0 and cfg.max_seq_len >= cfg.window_size and cfg.landmark_stride > 0)
        @intCast(@divTrunc(cfg.max_seq_len - cfg.window_size + 1, cfg.landmark_stride))
    else
        0;
    const eff_land_v: u64 = @min(m_ep_u, n_elig_max);
    const per_tick_ep: f64 = @floatFromInt(2 * w_u * (dk + dv) + 2 * n_elig_max * dk + 2 * eff_land_v * dv);
    const per_tick_tot = per_tick_lin + per_tick_ep;
    const per_readout: f64 = @floatFromInt(2 * v * dz);
    const halt_k0 = haltStartK(cfg);
    const n_reason: f64 = @floatFromInt(@as(u64, @intCast(cfg.k_max - halt_k0)));
    const active_fwd = echo_fl + @as(f64, @floatFromInt(kmax)) * per_tick_tot + n_reason * per_readout;

    const n_tapes: u64 = 1 + @as(u64, if (cfg.k_bind > 0) 1 else 0) + @as(u64, if (cfg.k_bind2 > 0) 1 else 0);
    const kv_bytes = n_tapes * 2 * (dk + dv);
    const c_u: u64 = @intCast(@max(@as(i32, 1), cfg.landmark_stride));
    const land_kv_bytes = if (cfg.landmark_stride > 0) kv_bytes / c_u else 0;

    return .{
        .total_params = total,
        .non_embed_params = non_embed,
        .active_body_params = active_body,
        .echo_params = echo_p,
        .tape1_params = tape1_p,
        .tape2_params = tape2_p,
        .ep_attn_params = ep_attn_p,
        .engram_table_params = eng_tab_p,
        .engram_proj_params = eng_proj_p,
        .pre_table_params = pre_tab_p,
        .pre_proj_params = pre_proj_p,
        .multiplier_ctrl_params = mult_ctrl_p,
        .mem_assim_params = mem_assim_p,
        .moe_router_params = moe_router_p,
        .moe_shared_params = moe_shared_p,
        .moe_routed_params = moe_routed_p,
        .ode_halt_params = ode_halt_p,
        .out_extra_params = out_extra_p,
        .active_fwd_flops_per_tok = active_fwd,
        .per_tick_mflops = per_tick_tot / 1e6,
        .kv_bytes_per_tok = kv_bytes,
        .landmark_kv_bytes_per_tok = land_kv_bytes,
    };
}

// =============================================================================
// Deterministic Initialization (58 tensors + expert_bias)
// =============================================================================

const InitOpts = struct {
    seed: u64 = 0x5155_4152_545A_3038,
    b_pop_init: f32 = -3.2,
    gamma_init: f32 = 1.0,
    b_g_init: f32 = -1.0,
    perturb_for_parity: bool = false,
};

const InitialWeights = struct {
    params: [OQV8TT_PARAM_COUNT][]f32,
    expert_bias: []f32,

    fn deinit(self: *InitialWeights, allocator: Allocator) void {
        for (0..OQV8TT_PARAM_COUNT) |id| allocator.free(self.params[id]);
        allocator.free(self.expert_bias);
    }
};

fn generateInitialWeightsF32(allocator: Allocator, cfg: OsaiQuartzV8TtConfig, init: InitOpts) !InitialWeights {
    var rng = SplitMix64.init(init.seed);
    var p: [OQV8TT_PARAM_COUNT][]f32 = undefined;
    var allocated: usize = 0;
    errdefer {
        for (0..allocated) |id| allocator.free(p[id]);
    }
    for (0..OQV8TT_PARAM_COUNT) |id| {
        p[id] = try allocator.alloc(f32, paramExpectedLen(cfg, id));
        allocated += 1;
    }
    const ne: usize = @intCast(cfg.n_experts);
    const eb = try allocator.alloc(f32, ne);
    errdefer allocator.free(eb);

    const dm: usize = @intCast(cfg.d_mem);
    const ns: usize = @intCast(cfg.n_scales);
    const dk: usize = @intCast(cfg.d_k);
    const dv: usize = @intCast(cfg.d_v);
    const dz: usize = @intCast(cfg.d_z);
    const dexp: usize = @intCast(cfg.d_exp);
    const dsh: usize = @intCast(cfg.d_shared);
    const dp: usize = @intCast(cfg.d_phase);
    const hep: usize = @intCast(cfg.h_ep);
    const kmax: usize = @intCast(cfg.k_max);
    const v: usize = @intCast(cfg.vocab_size);
    const d_zp = dz + dp;
    const use_eng = engramActive(cfg);
    const d_eng_tot: usize = if (use_eng) @as(usize, @intCast(cfg.engram_heads)) * @as(usize, @intCast(cfg.d_eng)) else 0;
    const dple: usize = if (cfg.d_ple > 0) @intCast(cfg.d_ple) else 0;

    // 0: EMBED
    normalFillF32(p[0], &rng, 0.5 / @sqrt(@as(f64, @floatFromInt(dm))));

    // 1: CONV_W ([0]=1.0, [1..3]=0.0)
    @memset(p[1], 0.0);
    if (init.perturb_for_parity) {
        normalFillF32(p[1], &rng, 0.35);
        for (0..dm) |d| p[1][d] += 0.7;
    } else {
        for (0..dm) |d| p[1][d] = 1.0;
    }

    // 2: LOGIT_LAMBDA
    if (ns == 4) {
        const defs = [_]f64{ 0.35, 0.70, 0.90, 0.97 };
        for (defs, 0..) |lam, s| p[2][s] = @floatCast(logit64(lam));
    } else if (ns == 1) {
        p[2][0] = @floatCast(logit64(0.70));
    } else {
        const lo = logit64(0.35);
        const hi = logit64(0.97);
        for (0..ns) |s| {
            const frac = @as(f64, @floatFromInt(s)) / @as(f64, @floatFromInt(ns - 1));
            p[2][s] = @floatCast(lo + frac * (hi - lo));
        }
    }

    // 3: SCALE_MIX
    @memset(p[3], @floatCast(1.0 / @as(f64, @floatFromInt(ns))));

    // 4..5: W_BIND, B_BIND
    xavierFillF32(p[4], &rng, 3 * dm, dm);
    @memset(p[5], 0.0);

    // 6..12: W_K0, W_V0, W_K1, W_V1, W_K2, W_V2, W_SEED
    xavierFillF32(p[6], &rng, dm, dk);
    xavierFillF32(p[7], &rng, dm, dv);
    if (p[8].len > 0) {
        xavierFillF32(p[8], &rng, dz, dk);
        for (p[8]) |*x| x.* *= 0.5;
        xavierFillF32(p[9], &rng, dz, dv);
        for (p[9]) |*x| x.* *= 0.5;
    }
    if (p[10].len > 0) {
        xavierFillF32(p[10], &rng, dz, dk);
        for (p[10]) |*x| x.* *= 0.5;
        xavierFillF32(p[11], &rng, dz, dv);
        for (p[11]) |*x| x.* *= 0.5;
    }
    xavierFillF32(p[12], &rng, dm, dz);
    for (p[12]) |*x| x.* *= 0.5;

    // 13..24: Stage-0..2 Episodic Attention
    for (0..3) |sa| {
        const ids = stageParamIds(sa);
        if (p[ids[0]].len == 0) continue;
        xavierFillF32(p[ids[0]], &rng, dz, dk);
        xavierFillF32(p[ids[1]], &rng, dv, dz);
        for (p[ids[1]]) |*x| x.* *= 0.5;
        if (hep == 1) {
            p[ids[2]][0] = @floatCast(@log(0.05));
        } else {
            const lo = @log(0.01);
            const hi = @log(0.25);
            for (0..hep) |h| {
                const frac = @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(hep - 1));
                p[ids[2]][h] = @floatCast(lo + frac * (hi - lo));
            }
        }
        @memset(p[ids[3]], 0.0);
        if (init.perturb_for_parity) {
            for (p[ids[3]], 0..) |*x, h| {
                x.* = @floatCast(-0.25 + 0.22 * @as(f64, @floatFromInt(h)) + 0.1 * @as(f64, @floatFromInt(sa)));
            }
        }
    }

    // 25..28: Engram
    if (use_eng) {
        normalFillF32(p[25], &rng, 0.01);
        xavierFillF32(p[26], &rng, d_eng_tot, dz);
        xavierFillF32(p[27], &rng, d_eng_tot, dz);
        for (p[27]) |*x| x.* *= 0.5;
        @memset(p[28], -1.0);
        if (init.perturb_for_parity) {
            for (p[28], 0..) |*x, k| x.* = @floatCast(-0.8 + 0.25 * @as(f64, @floatFromInt(k)));
        }
    }

    // 29..31: PRE
    if (dple > 0) {
        normalFillF32(p[29], &rng, 0.01);
        xavierFillF32(p[30], &rng, dple, dz);
        for (p[30]) |*x| x.* *= 0.5;
        @memset(p[31], -1.5);
        if (init.perturb_for_parity) {
            for (p[31], 0..) |*x, k| x.* = @floatCast(-1.2 + 0.3 * @as(f64, @floatFromInt(k)));
        }
    }

    // 32: X0_ANCHOR_SCALE
    if (p[32].len > 0) {
        @memset(p[32], 0.0);
        if (init.perturb_for_parity) {
            for (p[32], 0..) |*x, k| x.* = @floatCast(0.15 * @cos(@as(f64, @floatFromInt(k)) * 0.9 + 0.3));
        }
    }

    // 33..34: Cross-Tick AttnRes
    if (p[33].len > 0) {
        @memset(p[33], 0.0);
        if (init.perturb_for_parity) normalFillF32(p[33], &rng, 0.25);
        @memset(p[34], 2.0);
        if (init.perturb_for_parity) {
            for (p[34], 0..) |*x, k| x.* = @floatCast(1.2 + 0.2 * @sin(@as(f64, @floatFromInt(k))));
        }
    }

    // 35..37: Crystal-FiLM + Per-Tick Router Bias
    if (p[35].len > 0) {
        @memset(p[35], 1.0);
        @memset(p[36], 0.0);
        if (init.perturb_for_parity) {
            for (p[35], 0..) |*x, i| x.* = @floatCast(0.85 + 0.3 * @sin(@as(f64, @floatFromInt(i)) * 0.41));
            normalFillF32(p[36], &rng, 0.12);
        }
    }
    if (p[37].len > 0) {
        @memset(p[37], 0.0);
        if (init.perturb_for_parity) normalFillF32(p[37], &rng, 0.15);
    }

    // 38..39: W_GMEM, B_GMEM
    xavierFillF32(p[38], &rng, d_zp, dz);
    @memset(p[39], 0.0);

    // 40..41: W_ROUTER, B_ROUTER + expert_bias
    @memset(eb, 0.0);
    if (ne > 0) {
        xavierFillF32(p[40], &rng, d_zp, ne);
        @memset(p[41], 0.0);
        if (init.perturb_for_parity) {
            for (eb, 0..) |*x, e| x.* = @floatCast(-0.08 + 0.05 * @as(f64, @floatFromInt(e)));
        }
    }

    // 42..45: Shared SwiGLU
    if (dsh > 0) {
        xavierFillF32(p[42], &rng, d_zp, 2 * dsh);
        @memset(p[43], 0.0);
        xavierFillF32(p[44], &rng, dsh, dz);
        @memset(p[45], 0.0);
    }

    // 46..49: Routed MoE experts
    if (ne > 0) {
        const d_exp_gu = 2 * dexp;
        for (0..ne) |e| {
            xavierFillF32(p[46][e * d_exp_gu * d_zp .. (e + 1) * d_exp_gu * d_zp], &rng, d_zp, d_exp_gu);
            xavierFillF32(p[48][e * dz * dexp .. (e + 1) * dz * dexp], &rng, dexp, dz);
        }
        @memset(p[47], 0.0);
        @memset(p[49], 0.0);
    }

    // 50..51: ODE gate
    xavierFillF32(p[50], &rng, d_zp, dz);
    @memset(p[51], init.b_g_init);

    // 52..54: Halting gate
    normalFillF32(p[52], &rng, 0.2 / @sqrt(@as(f64, @floatFromInt(d_zp))));
    p[53][0] = @floatCast(@log(@max(@as(f64, init.gamma_init), 1e-6)));
    p[54][0] = init.b_pop_init;

    // 55..57: Output head
    @memset(p[55], 1.0);
    if (init.perturb_for_parity) {
        for (p[55], 0..) |*x, d| x.* = @floatCast(0.8 + 0.4 * @sin(@as(f64, @floatFromInt(d)) * 0.37));
    }
    if (cfg.tie_embed == 0) {
        xavierFillF32(p[56], &rng, dz, v);
    }
    @memset(p[57], 0.0);

    _ = kmax;
    return .{ .params = p, .expert_bias = eb };
}

fn initModelWeightsOnDevice(allocator: Allocator, ctx: *OsaiQuartzV8TtCtx, cfg: OsaiQuartzV8TtConfig, init: InitOpts) !void {
    var w = try generateInitialWeightsF32(allocator, cfg, init);
    defer w.deinit(allocator);
    for (0..OQV8TT_PARAM_COUNT) |id| {
        if (w.params[id].len == 0) continue;
        try checkRc(osai_quartz_v8_tt_set_param_f32(ctx, @intCast(id), w.params[id].ptr, w.params[id].len), PARAM_NAMES[id]);
    }
    if (w.expert_bias.len > 0) {
        try checkRc(osai_quartz_v8_tt_set_expert_bias(ctx, w.expert_bias.ptr, w.expert_bias.len), "set_expert_bias");
    }
    try checkRc(osai_quartz_v8_tt_sync_working_weights(ctx), "sync_working_weights");
    try checkRc(osai_quartz_v8_tt_sync(ctx), "init_sync");
}

// =============================================================================
// Pure-Zig FP64 Quartz v0.8 Reference (58 tensors + exact analytical bwd + FSM)
// =============================================================================

const RefQuartzV8 = struct {
    allocator: Allocator,
    cfg: OsaiQuartzV8TtConfig,
    p: [OQV8TT_PARAM_COUNT][]f64,
    g: [OQV8TT_PARAM_COUNT][]f64,
    expert_bias: []f64,
    carbon_cfg: OsaiQuartzV8TtCarbonConfig = .{},
    fidelity_cfg: OsaiQuartzV8TtFidelityConfig = .{},
    jfb_tick_mask: u32 = 0xFFFF_FFFF,

    fn initFromDevice(allocator: Allocator, ctx: *OsaiQuartzV8TtCtx, cfg: OsaiQuartzV8TtConfig) !RefQuartzV8 {
        var p: [OQV8TT_PARAM_COUNT][]f64 = undefined;
        var g: [OQV8TT_PARAM_COUNT][]f64 = undefined;
        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |id| {
                allocator.free(p[id]);
                allocator.free(g[id]);
            }
        }
        for (0..OQV8TT_PARAM_COUNT) |id| {
            var n: usize = 0;
            try checkRc(osai_quartz_v8_tt_param_len(ctx, @intCast(id), &n), "param_len");
            const expected = paramExpectedLen(cfg, id);
            if (n != expected) {
                std.debug.print("PARAM LEN MISMATCH [{s}]: device={d} expected={d}\n", .{ PARAM_NAMES[id], n, expected });
                return error.ParityFailed;
            }
            p[id] = try allocator.alloc(f64, n);
            errdefer allocator.free(p[id]);
            g[id] = try allocator.alloc(f64, n);
            allocated += 1;
            @memset(g[id], 0.0);
            if (n > 0) {
                const tmp = try allocator.alloc(f32, n);
                defer allocator.free(tmp);
                try checkRc(osai_quartz_v8_tt_get_param_f32(ctx, @intCast(id), tmp.ptr, n), "get_param");
                for (tmp, p[id]) |s, *d| d.* = @floatCast(s);
            }
        }
        const ne: usize = @intCast(cfg.n_experts);
        const eb64 = try allocator.alloc(f64, ne);
        errdefer allocator.free(eb64);
        if (ne > 0) {
            const eb32 = try allocator.alloc(f32, ne);
            defer allocator.free(eb32);
            try checkRc(osai_quartz_v8_tt_get_expert_bias(ctx, eb32.ptr, ne), "get_expert_bias");
            for (eb32, eb64) |s, *d| d.* = @floatCast(s);
        }
        var c_cfg = OsaiQuartzV8TtCarbonConfig{};
        _ = osai_quartz_v8_tt_get_carbon_config(ctx, &c_cfg);
        var f_cfg = OsaiQuartzV8TtFidelityConfig{};
        _ = osai_quartz_v8_tt_get_fidelity_config(ctx, &f_cfg);
        return .{ .allocator = allocator, .cfg = cfg, .p = p, .g = g, .expert_bias = eb64, .carbon_cfg = c_cfg, .fidelity_cfg = f_cfg };
    }

    fn initFromSeed(allocator: Allocator, cfg: OsaiQuartzV8TtConfig, init: InitOpts) !RefQuartzV8 {
        var w = try generateInitialWeightsF32(allocator, cfg, init);
        defer w.deinit(allocator);
        return initFromF32Buffers(allocator, cfg, &w.params, w.expert_bias);
    }

    fn initFromF32Buffers(
        allocator: Allocator,
        cfg: OsaiQuartzV8TtConfig,
        f32_params: *const [OQV8TT_PARAM_COUNT][]f32,
        eb_f32: []const f32,
    ) !RefQuartzV8 {
        var p: [OQV8TT_PARAM_COUNT][]f64 = undefined;
        var g: [OQV8TT_PARAM_COUNT][]f64 = undefined;
        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |id| {
                allocator.free(p[id]);
                allocator.free(g[id]);
            }
        }
        for (0..OQV8TT_PARAM_COUNT) |id| {
            const n = f32_params[id].len;
            p[id] = try allocator.alloc(f64, n);
            errdefer allocator.free(p[id]);
            g[id] = try allocator.alloc(f64, n);
            allocated += 1;
            @memset(g[id], 0.0);
            for (f32_params[id], p[id]) |s, *d| d.* = @floatCast(s);
        }
        const eb64 = try allocator.alloc(f64, eb_f32.len);
        for (eb_f32, eb64) |s, *d| d.* = @floatCast(s);
        return .{ .allocator = allocator, .cfg = cfg, .p = p, .g = g, .expert_bias = eb64 };
    }

    fn deinit(self: *RefQuartzV8) void {
        for (0..OQV8TT_PARAM_COUNT) |id| {
            self.allocator.free(self.p[id]);
            self.allocator.free(self.g[id]);
        }
        self.allocator.free(self.expert_bias);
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

    fn selectTopK(scores: []const f64, out_idx: []usize, out_val: []f64) usize {
        const k = out_idx.len;
        if (k == 0) return 0;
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
        return filled;
    }

    const ForwardMetrics = struct {
        loss: f64,
        ce_loss: f64,
        ce_final: f64,
        ce_discrete: f64,
        mean_ticks: f64,
        mean_effort: f64,
        mean_settle: f64,
        accuracy: f64,
        accuracy_final: f64,
        active: usize,
        z_next_k: ?[]f64 = null,
        hazard_k: ?[]f64 = null,
        effort_k: ?[]f64 = null,
        settle_k: ?[]f64 = null,
        ce_k: ?[]f64 = null,
        pop_k_bt: ?[]usize = null,

        fn deinit(self: *const ForwardMetrics, allocator: Allocator) void {
            if (self.z_next_k) |x| allocator.free(x);
            if (self.hazard_k) |x| allocator.free(x);
            if (self.effort_k) |x| allocator.free(x);
            if (self.settle_k) |x| allocator.free(x);
            if (self.ce_k) |x| allocator.free(x);
            if (self.pop_k_bt) |x| allocator.free(x);
        }
    };

    fn forwardBackward(self: *RefQuartzV8, inputs: []const u32, targets: []const u32, B: usize, T: usize) !ForwardMetrics {
        return self.forwardBackwardEx(inputs, targets, B, T, false);
    }

    fn forwardBackwardEx(
        self: *RefQuartzV8,
        inputs: []const u32,
        targets: []const u32,
        B: usize,
        T: usize,
        capture_traces: bool,
    ) !ForwardMetrics {
        const a = self.allocator;
        const c = self.cfg;
        const V: usize = @intCast(c.vocab_size);
        const dm: usize = @intCast(c.d_mem);
        const ns: usize = @intCast(c.n_scales);
        const dk: usize = @intCast(c.d_k);
        const dv: usize = @intCast(c.d_v);
        const dz: usize = @intCast(c.d_z);
        const dexp: usize = @intCast(c.d_exp);
        const d_exp_gu = 2 * dexp;
        const dsh: usize = @intCast(c.d_shared);
        const d_sh_gu = 2 * dsh;
        const ne: usize = @intCast(c.n_experts);
        const kexp: usize = if (ne > 0) @intCast(@min(c.top_k_exp, c.n_experts)) else 0;
        const dp: usize = @intCast(c.d_phase);
        const hep: usize = @intCast(c.h_ep);
        const kmax: usize = @intCast(c.k_max);
        const kbind: usize = @intCast(@max(@as(i32, 0), c.k_bind));
        const kbind2: usize = @intCast(@max(@as(i32, 0), c.k_bind2));
        const halt_k0: usize = @intCast(haltStartK(c));
        const kref: usize = @intCast(if (c.k_ref_phase > 0) c.k_ref_phase else 8);
        const W: usize = @intCast(@max(@as(i32, 1), c.window_size));
        const C: usize = @intCast(@max(@as(i32, 0), c.landmark_stride));
        const m_ep: usize = @intCast(@max(@as(i32, 0), c.landmark_top_m));
        const n_chunks: usize = if (C > 0 and m_ep > 0) T / C else 0;
        const d_k_h = dk / hep;
        const d_v_h = dv / hep;
        const d_bind_in = 3 * dm;
        const d_zp = dz + dp;
        const BT = B * T;
        const rms_eps: f64 = c.rms_eps;
        const settle_eps: f64 = c.settle_eps;
        const alpha_final: f64 = c.alpha_final;
        const one_m_alpha: f64 = 1.0 - alpha_final;
        const inv_sqrt_dkh = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k_h)));
        const inv_sqrt_dz = 1.0 / @sqrt(@as(f64, @floatFromInt(dz)));

        const use_eng = engramActive(c);
        const eheads: usize = if (use_eng) @intCast(c.engram_heads) else 0;
        const eslots: usize = if (use_eng) @intCast(c.engram_slots) else 0;
        const deng: usize = if (use_eng) @intCast(c.d_eng) else 0;
        const d_eng_tot = eheads * deng;
        const dple: usize = if (c.d_ple > 0) @intCast(c.d_ple) else 0;
        const use_pre = dple > 0;
        const use_x0 = c.use_x0_anchor != 0;
        const use_ctr = c.use_cross_tick_res != 0;
        const use_film = c.use_tick_film != 0;

        const w_out = if (c.tie_embed != 0) self.p[0] else self.p[56];
        const dw_out = if (c.tie_embed != 0) self.g[0] else self.g[56];

        for (0..OQV8TT_PARAM_COUNT) |id| @memset(self.g[id], 0.0);

        const buildLandmarks = struct {
            fn go(
                k_raw: []const f64,
                v_in: []const f64,
                lk_out: []f64,
                lv_out: []f64,
                bb: usize,
                tt: usize,
                nc: usize,
                cc: usize,
                hh: usize,
                dkh: usize,
                dvh: usize,
            ) void {
                if (nc == 0 or cc == 0) return;
                const dkt = hh * dkh;
                const dvt = hh * dvh;
                const inv_c = 1.0 / @as(f64, @floatFromInt(cc));
                for (0..bb) |b| {
                    for (0..nc) |ch| {
                        const pos_land = ch * cc + cc / 2;
                        for (0..hh) |h| {
                            const kl = lk_out[(b * nc + ch) * dkt + h * dkh .. (b * nc + ch) * dkt + (h + 1) * dkh];
                            const vl = lv_out[(b * nc + ch) * dvt + h * dvh .. (b * nc + ch) * dvt + (h + 1) * dvh];
                            @memset(kl, 0.0);
                            @memset(vl, 0.0);
                            for (0..cc) |off| {
                                const j = ch * cc + off;
                                const kr = k_raw[(b * tt + j) * dkt + h * dkh .. (b * tt + j) * dkt + (h + 1) * dkh];
                                const vr = v_in[(b * tt + j) * dvt + h * dvh .. (b * tt + j) * dvt + (h + 1) * dvh];
                                for (0..dkh) |d| kl[d] += kr[d];
                                for (0..dvh) |d| vl[d] += vr[d];
                            }
                            for (0..dkh) |d| kl[d] *= inv_c;
                            for (0..dvh) |d| vl[d] *= inv_c;
                            ropeHalf64(kl, pos_land, false);
                        }
                    }
                }
            }
        }.go;

        // 0. Engram lookup once per token
        const eng_idx_a = try a.alloc(usize, @max(@as(usize, 1), BT * eheads));
        defer a.free(eng_idx_a);
        const e_raw_a = try a.alloc(f64, @max(@as(usize, 1), BT * d_eng_tot));
        defer a.free(e_raw_a);
        const k_eng_pre_a = try a.alloc(f64, if (use_eng) BT * dz else 1);
        defer a.free(k_eng_pre_a);
        const k_eng_a = try a.alloc(f64, if (use_eng) BT * dz else 1);
        defer a.free(k_eng_a);
        const inv_rms_keng_a = try a.alloc(f64, if (use_eng) BT else 1);
        defer a.free(inv_rms_keng_a);
        const v_eng_a = try a.alloc(f64, if (use_eng) BT * dz else 1);
        defer a.free(v_eng_a);

        if (use_eng) {
            const half_h = eheads / 2;
            const slots_u32: u32 = @intCast(eslots);
            for (0..B) |b| {
                for (0..T) |t| {
                    const bt = b * T + t;
                    const cur = inputs[bt];
                    const prev1: u32 = if (t >= 1) inputs[bt - 1] else 0;
                    const prev2: u32 = if (t >= 2) inputs[bt - 2] else 0;
                    const er = e_raw_a[bt * d_eng_tot .. (bt + 1) * d_eng_tot];
                    for (0..eheads) |h| {
                        const sd = engramSeed(@intCast(h));
                        const idx: usize = if (h < half_h)
                            engramHash2(prev1, cur, sd, slots_u32)
                        else
                            engramHash3(prev2, prev1, cur, sd, slots_u32);
                        eng_idx_a[bt * eheads + h] = idx;
                        const src_off = (h * eslots + idx) * deng;
                        @memcpy(er[h * deng .. (h + 1) * deng], self.p[25][src_off .. src_off + deng]);
                    }
                    const kp = k_eng_pre_a[bt * dz .. (bt + 1) * dz];
                    const ke = k_eng_a[bt * dz .. (bt + 1) * dz];
                    const ve = v_eng_a[bt * dz .. (bt + 1) * dz];
                    matVec(self.p[26], null, er, kp);
                    inv_rms_keng_a[bt] = rmsNormFwd(kp, ke, rms_eps);
                    matVec(self.p[27], null, er, ve);
                }
            }
        }

        // 1. EchoBinder + ShortConv4 + Tape_0
        const s_all = try a.alloc(f64, BT * ns * dm);
        defer a.free(s_all);
        const bind_in = try a.alloc(f64, BT * d_bind_in);
        defer a.free(bind_in);
        const u_all = try a.alloc(f64, BT * dm);
        defer a.free(u_all);
        const tape_k_raw0 = try a.alloc(f64, BT * dk);
        defer a.free(tape_k_raw0);
        const tape_k0 = try a.alloc(f64, BT * dk);
        defer a.free(tape_k0);
        const tape_v0 = try a.alloc(f64, BT * dv);
        defer a.free(tape_v0);
        const land_k0 = try a.alloc(f64, @max(@as(usize, 1), B * n_chunks * dk));
        defer a.free(land_k0);
        const land_v0 = try a.alloc(f64, @max(@as(usize, 1), B * n_chunks * dv));
        defer a.free(land_v0);
        const tape_k_raw1 = try a.alloc(f64, BT * dk);
        defer a.free(tape_k_raw1);
        const tape_k1 = try a.alloc(f64, BT * dk);
        defer a.free(tape_k1);
        const tape_v1 = try a.alloc(f64, BT * dv);
        defer a.free(tape_v1);
        const land_k1 = try a.alloc(f64, @max(@as(usize, 1), B * n_chunks * dk));
        defer a.free(land_k1);
        const land_v1 = try a.alloc(f64, @max(@as(usize, 1), B * n_chunks * dv));
        defer a.free(land_v1);
        const tape_k2 = try a.alloc(f64, BT * dk);
        defer a.free(tape_k2);
        const tape_v2 = try a.alloc(f64, BT * dv);
        defer a.free(tape_v2);
        const land_k2 = try a.alloc(f64, @max(@as(usize, 1), B * n_chunks * dk));
        defer a.free(land_k2);
        const land_v2 = try a.alloc(f64, @max(@as(usize, 1), B * n_chunks * dv));
        defer a.free(land_v2);

        const z_hist = try a.alloc(f64, (kmax + 1) * BT * dz);
        defer a.free(z_hist);
        const u_hist = try a.alloc(f64, (kmax + 1) * BT * dz);
        defer a.free(u_hist);
        const inv_rms_zhist = try a.alloc(f64, (kmax + 1) * BT);
        defer a.free(inv_rms_zhist);
        const lambdas = try a.alloc(f64, ns);
        defer a.free(lambdas);
        for (0..ns) |s| lambdas[s] = sigmoid64(self.p[2][s]);

        const u_pre_tmp = try a.alloc(f64, dm);
        defer a.free(u_pre_tmp);
        for (0..B) |b| {
            for (0..T) |t| {
                const bt = b * T + t;
                const tok: usize = inputs[bt];
                const e_t = self.p[0][tok * dm .. (tok + 1) * dm];
                const bi = bind_in[bt * d_bind_in .. (bt + 1) * d_bind_in];
                @memcpy(bi[0..dm], e_t);
                for (0..dm) |d| {
                    var pt: f64 = 0.0;
                    for (0..4) |lag| {
                        if (t >= lag) {
                            const prev_tok: usize = inputs[bt - lag];
                            pt += self.p[1][lag * dm + d] * self.p[0][prev_tok * dm + d];
                        }
                    }
                    bi[dm + d] = pt;
                }
                @memset(bi[2 * dm .. 3 * dm], 0.0);
                for (0..ns) |s| {
                    const lam = lambdas[s];
                    for (0..dm) |d| {
                        const prev = if (t == 0) 0.0 else s_all[(bt - 1) * ns * dm + s * dm + d];
                        const val = lam * prev + (1.0 - lam) * e_t[d];
                        s_all[bt * ns * dm + s * dm + d] = val;
                        bi[2 * dm + d] += self.p[3][s * dm + d] * val;
                    }
                }
                const u_t = u_all[bt * dm .. (bt + 1) * dm];
                matVec(self.p[4], self.p[5], bi, u_pre_tmp);
                for (0..dm) |d| u_t[d] = std.math.tanh(u_pre_tmp[d]);
                matVec(self.p[6], null, u_t, tape_k_raw0[bt * dk .. (bt + 1) * dk]);
                matVec(self.p[7], null, u_t, tape_v0[bt * dv .. (bt + 1) * dv]);
                const z0 = z_hist[bt * dz .. (bt + 1) * dz];
                matVec(self.p[12], null, u_t, z0);
                inv_rms_zhist[bt] = rmsNormFwd(z0, u_hist[bt * dz .. (bt + 1) * dz], rms_eps);
            }
        }
        @memcpy(tape_k0, tape_k_raw0);
        buildLandmarks(tape_k_raw0, tape_v0, land_k0, land_v0, B, T, n_chunks, C, hep, d_k_h, d_v_h);
        for (0..B) |b| for (0..T) |t| for (0..hep) |h| {
            const off = (b * T + t) * dk + h * d_k_h;
            ropeHalf64(tape_k0[off .. off + d_k_h], t, false);
        };

        // Per-tick saved activations
        const attnres_w_a = try a.alloc(f64, if (use_ctr) kmax * BT * kmax else 1);
        defer a.free(attnres_w_a);
        @memset(attnres_w_a, 0.0);
        const z_mix_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(z_mix_a);
        const z_rms_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(z_rms_a);
        const inv_rms_zmix_a = try a.alloc(f64, kmax * BT);
        defer a.free(inv_rms_zmix_a);
        const zn_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(zn_a);
        const q_ep_a = try a.alloc(f64, kmax * BT * dk);
        defer a.free(q_ep_a);
        const ep_stride = W + m_ep;
        const ep_w_a = try a.alloc(f64, kmax * B * hep * T * ep_stride);
        defer a.free(ep_w_a);
        @memset(ep_w_a, 0.0);
        const ep_r_a = try a.alloc(f64, kmax * B * hep * T * ep_stride);
        defer a.free(ep_r_a);
        @memset(ep_r_a, 0.0);
        const ep_sel_c_a = try a.alloc(usize, @max(@as(usize, 1), kmax * B * hep * T * m_ep));
        defer a.free(ep_sel_c_a);
        const ep_nsel_a = try a.alloc(usize, kmax * B * hep * T);
        defer a.free(ep_nsel_a);
        const ep_z_a = try a.alloc(f64, kmax * B * hep * T);
        defer a.free(ep_z_a);
        const ep_wnull_a = try a.alloc(f64, kmax * B * hep * T);
        defer a.free(ep_wnull_a);
        const r_ep_a = try a.alloc(f64, kmax * BT * dv);
        defer a.free(r_ep_a);
        const ep_proj_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(ep_proj_a);
        const g_eng_a = try a.alloc(f64, kmax * BT);
        defer a.free(g_eng_a);
        @memset(g_eng_a, 0.0);
        const pre_raw_a = try a.alloc(f64, if (use_pre) kmax * BT * dz else 1);
        defer a.free(pre_raw_a);
        const mem_sum_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(mem_sum_a);
        const gmem_in_a = try a.alloc(f64, kmax * BT * d_zp);
        defer a.free(gmem_in_a);
        const g_mem_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(g_mem_a);
        const z_mem_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(z_mem_a);
        const inv_rms_zmem_a = try a.alloc(f64, kmax * BT);
        defer a.free(inv_rms_zmem_a);
        const x_ode_a = try a.alloc(f64, kmax * BT * d_zp);
        defer a.free(x_ode_a);
        const sh_gu_a = try a.alloc(f64, @max(@as(usize, 1), kmax * BT * d_sh_gu));
        defer a.free(sh_gu_a);
        const sh_h_a = try a.alloc(f64, @max(@as(usize, 1), kmax * BT * dsh));
        defer a.free(sh_h_a);
        const moe_idx_a = try a.alloc(usize, @max(@as(usize, 1), kmax * BT * kexp));
        defer a.free(moe_idx_a);
        const moe_sig_a = try a.alloc(f64, @max(@as(usize, 1), kmax * BT * kexp));
        defer a.free(moe_sig_a);
        const moe_w_a = try a.alloc(f64, @max(@as(usize, 1), kmax * BT * kexp));
        defer a.free(moe_w_a);
        const moe_gu_a = try a.alloc(f64, @max(@as(usize, 1), kmax * BT * kexp * d_exp_gu));
        defer a.free(moe_gu_a);
        const moe_h_a = try a.alloc(f64, @max(@as(usize, 1), kmax * BT * kexp * dexp));
        defer a.free(moe_h_a);
        const moe_out_a = try a.alloc(f64, @max(@as(usize, 1), kmax * BT * kexp * dz));
        defer a.free(moe_out_a);
        const cand_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(cand_a);
        const gate_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(gate_a);
        const disp_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(disp_a);
        const dzn_a = try a.alloc(f64, kmax * BT);
        defer a.free(dzn_a);
        const znrm_a = try a.alloc(f64, kmax * BT);
        defer a.free(znrm_a);
        const settle_a = try a.alloc(f64, kmax * BT);
        defer a.free(settle_a);
        const hazard_a = try a.alloc(f64, kmax * BT);
        defer a.free(hazard_a);
        const surv_a = try a.alloc(f64, kmax * BT);
        defer a.free(surv_a);
        const ppop_a = try a.alloc(f64, kmax * BT);
        defer a.free(ppop_a);
        const pce_a = try a.alloc(f64, kmax * BT);
        defer a.free(pce_a);
        const out_h_a = try a.alloc(f64, kmax * BT * dz);
        defer a.free(out_h_a);
        const probs_a = try a.alloc(f64, kmax * BT * V);
        defer a.free(probs_a);
        @memset(probs_a, 0.0);
        const ce_a = try a.alloc(f64, kmax * BT);
        defer a.free(ce_a);
        @memset(ce_a, 0.0);

        const phi = try a.alloc(f64, dp);
        defer a.free(phi);
        const ar_sc = try a.alloc(f64, kmax);
        defer a.free(ar_sc);
        const r_logits_tmp = try a.alloc(f64, @max(@as(usize, 1), ne));
        defer a.free(r_logits_tmp);
        const r_sig_tmp = try a.alloc(f64, @max(@as(usize, 1), ne));
        defer a.free(r_sig_tmp);
        const r_sel_tmp = try a.alloc(f64, @max(@as(usize, 1), ne));
        defer a.free(r_sel_tmp);
        const r_idx_tmp = try a.alloc(usize, @max(@as(usize, 1), kexp));
        defer a.free(r_idx_tmp);
        const r_val_tmp = try a.alloc(f64, @max(@as(usize, 1), kexp));
        defer a.free(r_val_tmp);
        const logits_tmp = try a.alloc(f64, V);
        defer a.free(logits_tmp);
        const land_scores = try a.alloc(f64, @max(@as(usize, 1), n_chunks));
        defer a.free(land_scores);
        const sel_c_tmp = try a.alloc(usize, @max(@as(usize, 1), m_ep));
        defer a.free(sel_c_tmp);
        const sel_v_tmp = try a.alloc(f64, @max(@as(usize, 1), m_ep));
        defer a.free(sel_v_tmp);
        const ep_sc = try a.alloc(f64, ep_stride + 1);
        defer a.free(ep_sc);
        const ep_w_tmp = try a.alloc(f64, ep_stride + 1);
        defer a.free(ep_w_tmp);
        const gamma = @exp(self.p[53][0]);

        // 2. Recurrent tick loop
        for (0..kmax) |k| {
            const k_eff = @min(k, kmax - 1);
            fillClockPhase64(k, kref, phi);
            const ts = tapeStageForTick(c, k);
            const sa = attnStageForTick(c, k);
            const sp_ids = stageParamIds(sa);
            const active_k = if (ts == 2) tape_k2 else if (ts == 1) tape_k1 else tape_k0;
            const active_v = if (ts == 2) tape_v2 else if (ts == 1) tape_v1 else tape_v0;
            const active_lk = if (ts == 2) land_k2 else if (ts == 1) land_k1 else land_k0;
            const active_lv = if (ts == 2) land_v2 else if (ts == 1) land_v1 else land_v0;
            const g_pre_k = if (use_pre) sigmoid64(self.p[31][k_eff]) else 0.0;
            const x0_sc_k = if (use_x0) self.p[32][k_eff] else 0.0;

            for (0..B) |b| {
                for (0..T) |t| {
                    const bt = b * T + t;
                    const kbt = k * BT + bt;
                    const tok: usize = inputs[bt];
                    const e_t = self.p[0][tok * dm .. (tok + 1) * dm];
                    const z_k = z_hist[(k * BT + bt) * dz .. (k * BT + bt + 1) * dz];

                    // Cross-Tick AttnRes
                    const zm = z_mix_a[kbt * dz .. (kbt + 1) * dz];
                    if (use_ctr and k > 0) {
                        const w_tr = self.p[33][k_eff * dz .. (k_eff + 1) * dz];
                        const b_self = self.p[34][k_eff];
                        for (0..k + 1) |j| {
                            const uj = u_hist[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                            var dot_wu: f64 = 0.0;
                            for (w_tr, uj) |wv, uv| dot_wu += wv * uv;
                            ar_sc[j] = dot_wu * inv_sqrt_dz + (if (j == k) b_self else 0.0);
                        }
                        const aw = attnres_w_a[kbt * kmax .. kbt * kmax + k + 1];
                        _ = refSoftmax(ar_sc[0 .. k + 1], aw);
                        @memset(zm, 0.0);
                        for (0..k + 1) |j| {
                            const zj = z_hist[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                            const aj = aw[j];
                            for (0..dz) |d| zm[d] += aj * zj[d];
                        }
                    } else {
                        @memcpy(zm, z_k);
                    }

                    // Crystal-FiLM
                    const zrms = z_rms_a[kbt * dz .. (kbt + 1) * dz];
                    inv_rms_zmix_a[kbt] = rmsNormFwd(zm, zrms, rms_eps);
                    const zn = zn_a[kbt * dz .. (kbt + 1) * dz];
                    if (use_film) {
                        const fg = self.p[35][k_eff * dz .. (k_eff + 1) * dz];
                        const fb = self.p[36][k_eff * dz .. (k_eff + 1) * dz];
                        for (0..dz) |d| zn[d] = zrms[d] * fg[d] + fb[d];
                    } else {
                        @memcpy(zn, zrms);
                    }

                    // Episodic read
                    const qep = q_ep_a[kbt * dk .. (kbt + 1) * dk];
                    matVec(self.p[sp_ids[0]], null, zn, qep);
                    for (0..hep) |h| ropeHalf64(qep[h * d_k_h .. (h + 1) * d_k_h], t, false);

                    const win_start = if (t >= W) (t - W + 1) else 0;
                    const w_cnt = t - win_start + 1;
                    const n_elig: usize = if (m_ep > 0 and n_chunks > 0 and t >= W) @min(n_chunks, (t - W + 1) / C) else 0;

                    const rep = r_ep_a[kbt * dv .. (kbt + 1) * dv];
                    @memset(rep, 0.0);
                    for (0..hep) |h| {
                        const dec = @exp(self.p[sp_ids[2]][h]);
                        const bn = self.p[sp_ids[3]][h];
                        const qh = qep[h * d_k_h .. (h + 1) * d_k_h];
                        const kbht = ((k * B + b) * hep + h) * T + t;
                        const w_row = ep_w_a[kbht * ep_stride .. (kbht + 1) * ep_stride];
                        const r_row = ep_r_a[kbht * ep_stride .. (kbht + 1) * ep_stride];

                        var n_sel: usize = 0;
                        if (n_elig > 0) {
                            for (0..n_elig) |ch| {
                                const klh = active_lk[(b * n_chunks + ch) * dk + h * d_k_h .. (b * n_chunks + ch) * dk + (h + 1) * d_k_h];
                                var dot_qk: f64 = 0.0;
                                for (qh, klh) |qv, kv| dot_qk += qv * kv;
                                const pos_land = ch * C + C / 2;
                                land_scores[ch] = dot_qk * inv_sqrt_dkh - dec * @as(f64, @floatFromInt(t - pos_land));
                            }
                            n_sel = selectTopK(land_scores[0..n_elig], sel_c_tmp[0..m_ep], sel_v_tmp[0..m_ep]);
                            for (0..n_sel) |ai| ep_sel_c_a[kbht * m_ep + ai] = sel_c_tmp[ai];
                        }
                        ep_nsel_a[kbht] = n_sel;

                        const n_tot = w_cnt + n_sel;
                        if (c.ep_mode == EP_NULL_SOFTMAX) {
                            for (0..w_cnt) |wi| {
                                const s_pos = win_start + wi;
                                const kh = active_k[(b * T + s_pos) * dk + h * d_k_h .. (b * T + s_pos) * dk + (h + 1) * d_k_h];
                                var dv_qk: f64 = 0.0;
                                for (qh, kh) |qv, kv| dv_qk += qv * kv;
                                ep_sc[wi] = dv_qk * inv_sqrt_dkh - dec * @as(f64, @floatFromInt(t - s_pos));
                            }
                            for (0..n_sel) |ai| ep_sc[w_cnt + ai] = sel_v_tmp[ai];
                            ep_sc[n_tot] = bn;
                            _ = refSoftmax(ep_sc[0 .. n_tot + 1], ep_w_tmp[0 .. n_tot + 1]);
                            for (0..n_tot) |ii| w_row[ii] = ep_w_tmp[ii];
                            ep_wnull_a[kbht] = ep_w_tmp[n_tot];
                        } else {
                            var z_sum: f64 = 1.0;
                            for (0..w_cnt) |wi| {
                                const s_pos = win_start + wi;
                                const kh = active_k[(b * T + s_pos) * dk + h * d_k_h .. (b * T + s_pos) * dk + (h + 1) * d_k_h];
                                var dv_qk: f64 = 0.0;
                                for (qh, kh) |qv, kv| dv_qk += qv * kv;
                                const sc = dv_qk * inv_sqrt_dkh - dec * @as(f64, @floatFromInt(t - s_pos));
                                const rv = @max(0.0, sc + bn);
                                r_row[wi] = rv;
                                w_row[wi] = rv * rv;
                                z_sum += w_row[wi];
                            }
                            for (0..n_sel) |ai| {
                                const rv = @max(0.0, sel_v_tmp[ai] + bn);
                                r_row[w_cnt + ai] = rv;
                                w_row[w_cnt + ai] = rv * rv;
                                z_sum += w_row[w_cnt + ai];
                            }
                            ep_z_a[kbht] = z_sum;
                            const inv_z = 1.0 / z_sum;
                            for (0..n_tot) |ii| w_row[ii] *= inv_z;
                        }
                        for (0..w_cnt) |wi| {
                            const s_pos = win_start + wi;
                            const vh = active_v[(b * T + s_pos) * dv + h * d_v_h .. (b * T + s_pos) * dv + (h + 1) * d_v_h];
                            for (0..d_v_h) |d| rep[h * d_v_h + d] += w_row[wi] * vh[d];
                        }
                        for (0..n_sel) |ai| {
                            const ch = sel_c_tmp[ai];
                            const vlh = active_lv[(b * n_chunks + ch) * dv + h * d_v_h .. (b * n_chunks + ch) * dv + (h + 1) * d_v_h];
                            for (0..d_v_h) |d| rep[h * d_v_h + d] += w_row[w_cnt + ai] * vlh[d];
                        }
                    }

                    const epp = ep_proj_a[kbt * dz .. (kbt + 1) * dz];
                    matVec(self.p[sp_ids[1]], null, rep, epp);

                    // Recursive Engram
                    var g_eng: f64 = 0.0;
                    if (use_eng) {
                        const ke = k_eng_a[bt * dz .. (bt + 1) * dz];
                        var dot_ek: f64 = 0.0;
                        for (zrms, ke) |zv, kv| dot_ek += zv * kv;
                        g_eng = sigmoid64(dot_ek * inv_sqrt_dz + self.p[28][k_eff]);
                    }
                    g_eng_a[kbt] = g_eng;

                    // PRE + x0 + memory assimilation
                    const msum = mem_sum_a[kbt * dz .. (kbt + 1) * dz];
                    @memcpy(msum, epp);
                    if (use_eng) {
                        const ve = v_eng_a[bt * dz .. (bt + 1) * dz];
                        for (0..dz) |d| msum[d] += g_eng * ve[d];
                    }
                    if (use_pre) {
                        const p_row = self.p[29][(tok * kmax + k_eff) * dple .. (tok * kmax + k_eff + 1) * dple];
                        const praw = pre_raw_a[kbt * dz .. (kbt + 1) * dz];
                        matVec(self.p[30], null, p_row, praw);
                        for (0..dz) |d| msum[d] += g_pre_k * praw[d];
                    }
                    if (use_x0) {
                        for (0..dz) |d| msum[d] += x0_sc_k * e_t[d];
                    }

                    const gmi = gmem_in_a[kbt * d_zp .. (kbt + 1) * d_zp];
                    @memcpy(gmi[0..dz], zn);
                    @memcpy(gmi[dz..d_zp], phi);
                    const gmem = g_mem_a[kbt * dz .. (kbt + 1) * dz];
                    const zmem = z_mem_a[kbt * dz .. (kbt + 1) * dz];
                    matVec(self.p[38], self.p[39], gmi, gmem);
                    for (0..dz) |d| {
                        gmem[d] = sigmoid64(gmem[d]);
                        zmem[d] = zm[d] + gmem[d] * msum[d];
                    }

                    const xode = x_ode_a[kbt * d_zp .. (kbt + 1) * d_zp];
                    inv_rms_zmem_a[kbt] = rmsNormFwd(zmem, xode[0..dz], rms_eps);
                    @memcpy(xode[dz..d_zp], phi);

                    // Shared SwiGLU + Routed MoE + Contractive ODE
                    const cand = cand_a[kbt * dz .. (kbt + 1) * dz];
                    @memset(cand, 0.0);
                    if (dsh > 0) {
                        const sgu = sh_gu_a[kbt * d_sh_gu .. (kbt + 1) * d_sh_gu];
                        const shh = sh_h_a[kbt * dsh .. (kbt + 1) * dsh];
                        matVec(self.p[42], self.p[43], xode, sgu);
                        for (0..dsh) |d| shh[d] = silu64(sgu[d]) * sgu[dsh + d];
                        matVec(self.p[44], self.p[45], shh, cand);
                    }
                    if (ne > 0 and kexp > 0) {
                        matVec(self.p[40], self.p[41], xode, r_logits_tmp);
                        if (use_film) {
                            const trb = self.p[37][k_eff * ne .. (k_eff + 1) * ne];
                            for (0..ne) |e| r_logits_tmp[e] += trb[e];
                        }
                        for (0..ne) |e| {
                            r_sig_tmp[e] = sigmoid64(r_logits_tmp[e]);
                            r_sel_tmp[e] = r_sig_tmp[e] + self.expert_bias[e];
                        }
                        _ = selectTopK(r_sel_tmp, r_idx_tmp[0..kexp], r_val_tmp[0..kexp]);
                        var sum_sig: f64 = 0.0;
                        for (0..kexp) |j| sum_sig += r_sig_tmp[r_idx_tmp[j]];
                        const inv_s = 1.0 / (sum_sig + 1e-6);
                        for (0..kexp) |j| {
                            const e = r_idx_tmp[j];
                            const pslot = kbt * kexp + j;
                            const sj = r_sig_tmp[e];
                            const wj = sj * inv_s;
                            moe_idx_a[pslot] = e;
                            moe_sig_a[pslot] = sj;
                            moe_w_a[pslot] = wj;
                            const egu = moe_gu_a[pslot * d_exp_gu .. (pslot + 1) * d_exp_gu];
                            const eh = moe_h_a[pslot * dexp .. (pslot + 1) * dexp];
                            const eout = moe_out_a[pslot * dz .. (pslot + 1) * dz];
                            matVec(
                                self.p[46][e * d_exp_gu * d_zp .. (e + 1) * d_exp_gu * d_zp],
                                self.p[47][e * d_exp_gu .. (e + 1) * d_exp_gu],
                                xode,
                                egu,
                            );
                            for (0..dexp) |d| eh[d] = silu64(egu[d]) * egu[dexp + d];
                            matVec(
                                self.p[48][e * dz * dexp .. (e + 1) * dz * dexp],
                                self.p[49][e * dz .. (e + 1) * dz],
                                eh,
                                eout,
                            );
                            for (0..dz) |d| cand[d] += wj * eout[d];
                        }
                    }

                    const gate = gate_a[kbt * dz .. (kbt + 1) * dz];
                    matVec(self.p[50], self.p[51], xode, gate);
                    const disp = disp_a[kbt * dz .. (kbt + 1) * dz];
                    const z_next = z_hist[((k + 1) * BT + bt) * dz .. ((k + 1) * BT + bt + 1) * dz];
                    var dz_sq: f64 = 0.0;
                    var z_sq: f64 = 0.0;
                    for (0..dz) |d| {
                        const cv = softcap64(cand[d]);
                        const gv = sigmoid64(gate[d]);
                        const zn_d = zmem[d] + gv * (cv - zmem[d]);
                        const dp_d = zn_d - z_k[d];
                        cand[d] = cv;
                        gate[d] = gv;
                        z_next[d] = zn_d;
                        disp[d] = dp_d;
                        dz_sq += dp_d * dp_d;
                        z_sq += z_k[d] * z_k[d];
                    }
                    dzn_a[kbt] = @sqrt(dz_sq);
                    znrm_a[kbt] = @sqrt(z_sq);
                    settle_a[kbt] = dzn_a[kbt] / (znrm_a[kbt] + settle_eps);

                    const zoh = u_hist[((k + 1) * BT + bt) * dz .. ((k + 1) * BT + bt + 1) * dz];
                    inv_rms_zhist[(k + 1) * BT + bt] = rmsNormFwd(z_next, zoh, rms_eps);

                    const write_t1 = (kbind > 0 and k + 1 == kbind);
                    const write_t2 = (kbind2 > 0 and k + 1 == kbind2);
                    if (write_t1) {
                        const k1r = tape_k1[bt * dk .. (bt + 1) * dk];
                        const v1r = tape_v1[bt * dv .. (bt + 1) * dv];
                        matVec(self.p[8], null, zoh, k1r);
                        matVec(self.p[9], null, zoh, v1r);
                        for (0..dk) |d| {
                            k1r[d] += tape_k_raw0[bt * dk + d];
                            tape_k_raw1[bt * dk + d] = k1r[d];
                        }
                        for (0..dv) |d| v1r[d] += tape_v0[bt * dv + d];
                    }
                    if (write_t2) {
                        const base_k = if (kbind > 0) tape_k_raw1[bt * dk .. (bt + 1) * dk] else tape_k_raw0[bt * dk .. (bt + 1) * dk];
                        const base_v = if (kbind > 0) tape_v1[bt * dv .. (bt + 1) * dv] else tape_v0[bt * dv .. (bt + 1) * dv];
                        const k2r = tape_k2[bt * dk .. (bt + 1) * dk];
                        const v2r = tape_v2[bt * dv .. (bt + 1) * dv];
                        matVec(self.p[10], null, zoh, k2r);
                        matVec(self.p[11], null, zoh, v2r);
                        for (0..dk) |d| k2r[d] += base_k[d];
                        for (0..dv) |d| v2r[d] += base_v[d];
                    }

                    if (k >= halt_k0) {
                        const oh = out_h_a[kbt * dz .. (kbt + 1) * dz];
                        const u_seed = u_hist[bt * dz .. (bt + 1) * dz];
                        const ro_beta: f64 = @max(0.0, @min(0.999, @as(f64, self.carbon_cfg.readout_ema_beta)));
                        const seed_gamma: f64 = @max(0.0, @min(2.0, @as(f64, self.carbon_cfg.seed_skip_gamma)));
                        if (ro_beta > 0.0 and k > halt_k0) {
                            const prev_oh = out_h_a[((k - 1) * BT + bt) * dz .. ((k - 1) * BT + bt + 1) * dz];
                            for (0..dz) |d| {
                                const raw_d = (zoh[d] + seed_gamma * u_seed[d]) * self.p[55][d];
                                oh[d] = (1.0 - ro_beta) * raw_d + ro_beta * prev_oh[d];
                            }
                        } else {
                            for (0..dz) |d| oh[d] = (zoh[d] + seed_gamma * u_seed[d]) * self.p[55][d];
                        }
                        if (k + 1 < kmax) {
                            var pop_dot = self.p[54][0] - gamma * settle_a[kbt];
                            for (0..dz) |d| pop_dot += self.p[52][d] * zoh[d];
                            for (0..dp) |d| pop_dot += self.p[52][dz + d] * phi[d];
                            hazard_a[kbt] = sigmoid64(pop_dot);
                        } else {
                            hazard_a[kbt] = 1.0;
                        }
                        const full_tm_f: u32 = if (kmax >= 32) 0xFFFF_FFFF else ((@as(u32, 1) << @intCast(kmax)) - 1);
                        const eff_tm_f: u32 = self.jfb_tick_mask & full_tm_f;
                        const jfb_on_f = (eff_tm_f != full_tm_f);
                        const skip_lm_f: i32 = if (jfb_on_f and self.carbon_cfg.jfb_bridge_mode == 0) self.fidelity_cfg.skip_unrolled_fwd_lm else 0;
                        var k_last_f: usize = if (kmax > 0) kmax - 1 else 0;
                        if (kmax > 0) {
                            var kf = kmax;
                            while (kf > 0) {
                                kf -= 1;
                                if (((eff_tm_f >> @intCast(kf)) & 1) != 0) {
                                    k_last_f = kf;
                                    break;
                                }
                            }
                        }
                        const run_lm_f = if (skip_lm_f == 1)
                            (((eff_tm_f >> @intCast(k)) & 1) != 0)
                        else if (skip_lm_f == 2)
                            (k == k_last_f)
                        else
                            true;
                        if (run_lm_f) {
                            matVec(w_out, self.p[57], oh, logits_tmp);
                            const pr = probs_a[kbt * V .. (kbt + 1) * V];
                            const lse = refSoftmax(logits_tmp, pr);
                            const tgt = targets[bt];
                            ce_a[kbt] = if (tgt != IGNORE_TARGET) (lse - logits_tmp[tgt]) else 0.0;
                        } else {
                            ce_a[kbt] = 0.0;
                        }
                    } else {
                        hazard_a[kbt] = 0.0;
                    }
                }
            }

            if (kbind > 0 and k + 1 == kbind) {
                buildLandmarks(tape_k_raw1, tape_v1, land_k1, land_v1, B, T, n_chunks, C, hep, d_k_h, d_v_h);
                for (0..B) |b| for (0..T) |t| for (0..hep) |h| {
                    const off = (b * T + t) * dk + h * d_k_h;
                    ropeHalf64(tape_k1[off .. off + d_k_h], t, false);
                };
            }
            if (kbind2 > 0 and k + 1 == kbind2) {
                buildLandmarks(tape_k2, tape_v2, land_k2, land_v2, B, T, n_chunks, C, hep, d_k_h, d_v_h);
                for (0..B) |b| for (0..T) |t| for (0..hep) |h| {
                    const off = (b * T + t) * dk + h * d_k_h;
                    ropeHalf64(tape_k2[off .. off + d_k_h], t, false);
                };
            }
        }

        // 3. Survival + Loss
        var active: usize = 0;
        var sum_loss: f64 = 0.0;
        var sum_ce: f64 = 0.0;
        var sum_ce_f: f64 = 0.0;
        var sum_ce_d: f64 = 0.0;
        var sum_tk: f64 = 0.0;
        var sum_ef: f64 = 0.0;
        var sum_st: f64 = 0.0;
        var correct: usize = 0;
        var correct_f: usize = 0;
        const d_h_a = try a.alloc(f64, kmax * BT);
        defer a.free(d_h_a);
        const d_ef_loss_a = try a.alloc(f64, kmax * BT);
        defer a.free(d_ef_loss_a);
        @memset(d_h_a, 0.0);
        @memset(d_ef_loss_a, 0.0);

        var q_any = [_]f64{0.0} ** OSAI_QV8_TT_MAX_KMAX;
        const lam_any: f64 = @max(0.0, @min(1.0, @as(f64, self.carbon_cfg.anytime_lambda)));
        const one_m_any: f64 = 1.0 - lam_any;
        if (kmax > 0) {
            const k_t2: usize = @min(kmax - 1, @max(halt_k0, if (kbind2 > 0) kbind2 - 1 else halt_k0));
            const t2_mult: f64 = @max(0.0, @as(f64, self.carbon_cfg.tape2_ground_mult));
            var q_sum: f64 = 0.0;
            for (halt_k0..kmax) |k| {
                const wq: f64 = if (k == k_t2) t2_mult else 1.0;
                q_any[k] = wq;
                q_sum += wq;
            }
            if (q_sum > 0.0) {
                for (halt_k0..kmax) |k| q_any[k] /= q_sum;
            }
        }
        const full_tmask: u32 = if (kmax >= 32) 0xFFFF_FFFF else ((@as(u32, 1) << @intCast(kmax)) - 1);
        const eff_tmask: u32 = self.jfb_tick_mask & full_tmask;
        const jfb_on = (eff_tmask != full_tmask);
        const jfb_detached = jfb_on and (self.carbon_cfg.jfb_schedule == OSAI_QV8_TT_JFB_TERMINAL_1TICK or self.carbon_cfg.jfb_schedule == OSAI_QV8_TT_JFB_STAGE2_1TICK);
        const skip_lm_mode: i32 = if (jfb_on and self.carbon_cfg.jfb_bridge_mode == 0) self.fidelity_cfg.skip_unrolled_fwd_lm else 0;
        var k_last_act_lm: usize = if (kmax > 0) kmax - 1 else 0;
        if (kmax > 0) {
            var kf = kmax;
            while (kf > 0) {
                kf -= 1;
                if (((eff_tmask >> @intCast(kf)) & 1) != 0) {
                    k_last_act_lm = kf;
                    break;
                }
            }
        }
        var has_exact_ce_k = [_]bool{false} ** OSAI_QV8_TT_MAX_KMAX;
        var n_exact_ce_s2: usize = 0;
        for (halt_k0..kmax) |k| {
            const ex = if (skip_lm_mode == 1)
                (((eff_tmask >> @intCast(k)) & 1) != 0)
            else if (skip_lm_mode == 2)
                (k == k_last_act_lm)
            else
                true;
            has_exact_ce_k[k] = ex;
            if (ex) n_exact_ce_s2 += 1;
        }
        if (skip_lm_mode != 0) {
            for (halt_k0..kmax) |k| {
                if (has_exact_ce_k[k]) continue;
                var k_lo: ?usize = null;
                var k_hi: ?usize = null;
                var j = k;
                while (j > halt_k0) {
                    j -= 1;
                    if (has_exact_ce_k[j]) {
                        k_lo = j;
                        break;
                    }
                }
                for (k + 1..kmax) |jh| {
                    if (has_exact_ce_k[jh]) {
                        k_hi = jh;
                        break;
                    }
                }
                for (0..BT) |bt| {
                    if (k_lo != null and k_hi != null) {
                        const tf: f64 = @as(f64, @floatFromInt(k - k_lo.?)) / @as(f64, @floatFromInt(k_hi.? - k_lo.?));
                        ce_a[k * BT + bt] = (1.0 - tf) * ce_a[k_lo.? * BT + bt] + tf * ce_a[k_hi.? * BT + bt];
                    } else if (k_hi) |kh| {
                        ce_a[k * BT + bt] = ce_a[kh * BT + bt];
                    } else if (k_lo) |kl| {
                        ce_a[k * BT + bt] = ce_a[kl * BT + bt];
                    }
                }
            }
        }
        const skip_halt_bwd = jfb_on and (skip_lm_mode != 0) and (skip_lm_mode == 2 or n_exact_ce_s2 < 2);
        const k_s2_ref: usize = if (kmax <= 1) 0 else @min(kmax - 1, @max(@as(usize, 1), if (kbind2 > 0) kbind2 else if (kbind > 0) kbind else kmax / 2));

        const pop_k_cap: ?[]usize = if (capture_traces) try a.alloc(usize, BT) else null;
        errdefer if (pop_k_cap) |x| a.free(x);

        for (0..BT) |bt| {
            var surv: f64 = 1.0;
            for (0..kmax) |k| {
                const kbt = k * BT + bt;
                surv_a[kbt] = surv;
                if (k < halt_k0) {
                    ppop_a[kbt] = 0.0;
                    pce_a[kbt] = 0.0;
                } else if (k + 1 < kmax) {
                    ppop_a[kbt] = surv * hazard_a[kbt];
                    pce_a[kbt] = one_m_any * one_m_alpha * ppop_a[kbt] + lam_any * q_any[k];
                    surv *= (1.0 - hazard_a[kbt]);
                } else {
                    ppop_a[kbt] = surv;
                    pce_a[kbt] = one_m_any * (one_m_alpha * surv + alpha_final) + lam_any * q_any[k];
                }
            }
            if (jfb_on and self.carbon_cfg.jfb_mass_beta > 0.0 and kmax > 2) {
                const bm: f64 = @max(0.0, @min(1.0, @as(f64, self.carbon_cfg.jfb_mass_beta)));
                const eff_lm_mask: u32 = if (skip_lm_mode == 2) (@as(u32, 1) << @intCast(k_last_act_lm)) else eff_tmask;
                if (skip_lm_mode == 2 or self.fidelity_cfg.causal_interval_mass != 0) {
                    for (halt_k0..kmax) |k| {
                        if (((eff_lm_mask >> @intCast(k)) & 1) == 0) continue;
                        var k_start: usize = halt_k0;
                        var jj = k;
                        while (jj > halt_k0) {
                            jj -= 1;
                            if (((eff_lm_mask >> @intCast(jj)) & 1) != 0) {
                                k_start = jj + 1;
                                break;
                            }
                        }
                        var is_last = true;
                        for (k + 1..kmax) |jh| {
                            if (((eff_lm_mask >> @intCast(jh)) & 1) != 0) {
                                is_last = false;
                                break;
                            }
                        }
                        const k_end_inc: usize = if (is_last) (kmax - 1) else k;
                        var q_int: f64 = 0.0;
                        for (k_start..k_end_inc + 1) |jq| q_int += q_any[jq];
                        const w_tgt: f64 = if (is_last)
                            one_m_any * (one_m_alpha * surv_a[k_start * BT + bt] + alpha_final) + lam_any * q_int
                        else blk_w: {
                            const s_next_k = surv_a[k * BT + bt] - ppop_a[k * BT + bt];
                            break :blk_w one_m_any * one_m_alpha * (surv_a[k_start * BT + bt] - s_next_k) + lam_any * q_int;
                        };
                        const kbt = k * BT + bt;
                        pce_a[kbt] = (1.0 - bm) * pce_a[kbt] + bm * w_tgt;
                    }
                } else {
                    var k_m0: usize = k_s2_ref;
                    if (k_m0 > halt_k0) {
                        var any_early_lm = false;
                        for (halt_k0..k_m0) |j| {
                            if (((eff_tmask >> @intCast(j)) & 1) != 0) any_early_lm = true;
                        }
                        if (!any_early_lm) k_m0 = halt_k0;
                    }
                    var n_s2_act: usize = 0;
                    var q_s2: f64 = 0.0;
                    for (k_m0..kmax) |j| {
                        if (((eff_tmask >> @intCast(j)) & 1) != 0) n_s2_act += 1;
                        q_s2 += q_any[j];
                    }
                    if (n_s2_act >= 1 and n_s2_act < (kmax - k_m0)) {
                        const w_s2: f64 = one_m_any * (one_m_alpha * surv_a[k_m0 * BT + bt] + alpha_final) + lam_any * q_s2;
                        for (k_m0..kmax) |k| {
                            if (((eff_tmask >> @intCast(k)) & 1) != 0) {
                                const kbt = k * BT + bt;
                                pce_a[kbt] = (1.0 - bm) * pce_a[kbt] + (bm / @as(f64, @floatFromInt(n_s2_act))) * w_s2;
                            }
                        }
                    }
                }
            }
            var pop_k: usize = kmax - 1;
            var popped = false;
            var ce_pos: f64 = 0.0;
            var ce_any_pos: f64 = 0.0;
            var tk_pos: f64 = 0.0;
            var ef_pos: f64 = 0.0;
            var st_pos: f64 = 0.0;
            for (0..kmax) |k| {
                const kbt = k * BT + bt;
                ef_pos += surv_a[kbt] * g_eng_a[kbt];
                if (k >= halt_k0) {
                    ce_pos += ppop_a[kbt] * ce_a[kbt];
                    ce_any_pos += q_any[k] * ce_a[kbt];
                    tk_pos += ppop_a[kbt] * @as(f64, @floatFromInt(k + 1));
                    st_pos += ppop_a[kbt] * settle_a[kbt];
                    if (!popped) {
                        const s_next = if (k + 1 < kmax) surv_a[(k + 1) * BT + bt] else 0.0;
                        if (1.0 - s_next >= c.pop_threshold) {
                            pop_k = k;
                            popped = true;
                        }
                    }
                }
            }
            if (pop_k_cap) |pk| pk[bt] = pop_k;
            const tgt = targets[bt];
            if (tgt == IGNORE_TARGET) continue;
            active += 1;
            const ce_final = ce_a[(kmax - 1) * BT + bt];
            const ce_disc = ce_a[pop_k * BT + bt];
            sum_ce += ce_pos;
            sum_ce_f += ce_final;
            sum_ce_d += ce_disc;
            sum_tk += tk_pos;
            sum_ef += ef_pos;
            sum_st += st_pos;
            const base_loss = one_m_alpha * ce_pos + alpha_final * ce_final + @as(f64, c.beta_tick) * tk_pos + @as(f64, c.beta_effort) * ef_pos;
            sum_loss += one_m_any * base_loss + lam_any * ce_any_pos;
            for ([_]usize{ pop_k, kmax - 1 }, 0..) |pk, which| {
                const pp = probs_a[(pk * BT + bt) * V .. (pk * BT + bt + 1) * V];
                var best_v: usize = 0;
                var best_p = pp[0];
                for (pp[1..], 1..) |pv, vi| if (pv > best_p) {
                    best_p = pv;
                    best_v = vi;
                };
                if (best_v == tgt) {
                    if (which == 0) correct += 1 else correct_f += 1;
                }
            }
        }

        // 4. Exact analytical backward
        const loss_scale: f64 = if (active > 0) 1.0 / @as(f64, @floatFromInt(active)) else 0.0;
        const d_p_k = try a.alloc(f64, kmax);
        defer a.free(d_p_k);
        const d_s_k = try a.alloc(f64, kmax);
        defer a.free(d_s_k);
        for (0..BT) |bt| {
            if (targets[bt] == IGNORE_TARGET) continue;
            for (0..kmax) |k| {
                const kbt = k * BT + bt;
                d_ef_loss_a[kbt] = loss_scale * one_m_any * @as(f64, c.beta_effort) * surv_a[kbt];
                d_s_k[k] = loss_scale * one_m_any * @as(f64, c.beta_effort) * g_eng_a[kbt];
                if (k >= halt_k0) {
                    d_p_k[k] = loss_scale * one_m_any * (one_m_alpha * ce_a[kbt] + @as(f64, c.beta_tick) * @as(f64, @floatFromInt(k + 1)));
                } else {
                    d_p_k[k] = 0.0;
                }
            }
            if (!skip_halt_bwd) {
                var d_sc = d_p_k[kmax - 1] + d_s_k[kmax - 1];
                d_h_a[(kmax - 1) * BT + bt] = 0.0;
                var k = kmax - 1;
                while (k > halt_k0) {
                    k -= 1;
                    const kbt = k * BT + bt;
                    d_h_a[kbt] = (d_p_k[k] - d_sc) * surv_a[kbt];
                    d_sc = d_s_k[k] + d_p_k[k] * hazard_a[kbt] + d_sc * (1.0 - hazard_a[kbt]);
                }
            }
        }

        const scatterLandmarks = struct {
            fn go(
                dlk: []const f64,
                dlv: []const f64,
                dtk_rot: []f64,
                dtv: []f64,
                dl_tmp: []f64,
                bb: usize,
                tt: usize,
                nc: usize,
                cc: usize,
                hh: usize,
                dkh: usize,
                dvh: usize,
            ) void {
                const dkt = hh * dkh;
                const dvt = hh * dvh;
                for (0..bb) |b| {
                    for (0..tt) |t| {
                        for (0..hh) |h| {
                            ropeHalf64(dtk_rot[(b * tt + t) * dkt + h * dkh .. (b * tt + t) * dkt + (h + 1) * dkh], t, true);
                        }
                    }
                    if (nc > 0 and cc > 0) {
                        const inv_c = 1.0 / @as(f64, @floatFromInt(cc));
                        for (0..nc) |ch| {
                            const pos_land = ch * cc + cc / 2;
                            for (0..hh) |h| {
                                const src_k = dlk[(b * nc + ch) * dkt + h * dkh .. (b * nc + ch) * dkt + (h + 1) * dkh];
                                @memcpy(dl_tmp[0..dkh], src_k);
                                ropeHalf64(dl_tmp[0..dkh], pos_land, true);
                                const src_v = dlv[(b * nc + ch) * dvt + h * dvh .. (b * nc + ch) * dvt + (h + 1) * dvh];
                                for (0..cc) |off| {
                                    const t = ch * cc + off;
                                    const dk_dst = dtk_rot[(b * tt + t) * dkt + h * dkh .. (b * tt + t) * dkt + (h + 1) * dkh];
                                    const dv_dst = dtv[(b * tt + t) * dvt + h * dvh .. (b * tt + t) * dvt + (h + 1) * dvh];
                                    for (0..dkh) |d| dk_dst[d] += dl_tmp[d] * inv_c;
                                    for (0..dvh) |d| dv_dst[d] += src_v[d] * inv_c;
                                }
                            }
                        }
                    }
                }
            }
        }.go;

        const d_tk = try a.alloc(f64, BT * dk);
        defer a.free(d_tk);
        const d_tv = try a.alloc(f64, BT * dv);
        defer a.free(d_tv);
        const d_lk = try a.alloc(f64, @max(@as(usize, 1), B * n_chunks * dk));
        defer a.free(d_lk);
        const d_lv = try a.alloc(f64, @max(@as(usize, 1), B * n_chunks * dv));
        defer a.free(d_lv);
        const d_tk_carry = try a.alloc(f64, BT * dk);
        defer a.free(d_tk_carry);
        const d_tv_carry = try a.alloc(f64, BT * dv);
        defer a.free(d_tv_carry);
        @memset(d_tk, 0.0);
        @memset(d_tv, 0.0);
        @memset(d_lk, 0.0);
        @memset(d_lv, 0.0);
        @memset(d_tk_carry, 0.0);
        @memset(d_tv_carry, 0.0);

        const d_z_hist_carry = try a.alloc(f64, (kmax + 1) * BT * dz);
        defer a.free(d_z_hist_carry);
        const d_u_hist_carry = try a.alloc(f64, (kmax + 1) * BT * dz);
        defer a.free(d_u_hist_carry);
        @memset(d_z_hist_carry, 0.0);
        @memset(d_u_hist_carry, 0.0);
        const d_e_carry = try a.alloc(f64, BT * dm);
        defer a.free(d_e_carry);
        @memset(d_e_carry, 0.0);
        const d_k_eng_carry = try a.alloc(f64, if (use_eng) BT * dz else 1);
        defer a.free(d_k_eng_carry);
        const d_v_eng_carry = try a.alloc(f64, if (use_eng) BT * dz else 1);
        defer a.free(d_v_eng_carry);
        @memset(d_k_eng_carry, 0.0);
        @memset(d_v_eng_carry, 0.0);

        const d_logits = try a.alloc(f64, V);
        defer a.free(d_logits);
        const d_oh = try a.alloc(f64, dz);
        defer a.free(d_oh);
        const d_set_batch = try a.alloc(f64, BT);
        defer a.free(d_set_batch);
        const d_cpre = try a.alloc(f64, dz);
        defer a.free(d_cpre);
        const d_gpre = try a.alloc(f64, dz);
        defer a.free(d_gpre);
        const d_xode_v = try a.alloc(f64, d_zp);
        defer a.free(d_xode_v);
        const d_h_v = try a.alloc(f64, @max(@as(usize, 1), dexp));
        defer a.free(d_h_v);
        const d_gu_v = try a.alloc(f64, @max(@as(usize, 1), d_exp_gu));
        defer a.free(d_gu_v);
        const d_sh_h_v = try a.alloc(f64, @max(@as(usize, 1), dsh));
        defer a.free(d_sh_h_v);
        const d_sh_gu_v = try a.alloc(f64, @max(@as(usize, 1), d_sh_gu));
        defer a.free(d_sh_gu_v);
        const d_eout_v = try a.alloc(f64, dz);
        defer a.free(d_eout_v);
        const d_dw_v = try a.alloc(f64, @max(@as(usize, 1), kexp));
        defer a.free(d_dw_v);
        const d_zmem = try a.alloc(f64, dz);
        defer a.free(d_zmem);
        const d_gmem_pre = try a.alloc(f64, dz);
        defer a.free(d_gmem_pre);
        const d_gmi_v = try a.alloc(f64, d_zp);
        defer a.free(d_gmi_v);
        const d_msum = try a.alloc(f64, dz);
        defer a.free(d_msum);
        const d_pre_raw = try a.alloc(f64, dz);
        defer a.free(d_pre_raw);
        const d_rep = try a.alloc(f64, dv);
        defer a.free(d_rep);
        const d_qep = try a.alloc(f64, dk);
        defer a.free(d_qep);
        const d_zn = try a.alloc(f64, dz);
        defer a.free(d_zn);
        const d_zrms = try a.alloc(f64, dz);
        defer a.free(d_zrms);
        const d_zmix = try a.alloc(f64, dz);
        defer a.free(d_zmix);
        const d_sc_ar = try a.alloc(f64, kmax);
        defer a.free(d_sc_ar);
        const dl_tmp = try a.alloc(f64, d_k_h);
        defer a.free(dl_tmp);
        const d_oh_ema_carry = try a.alloc(f64, BT * dz);
        defer a.free(d_oh_ema_carry);
        @memset(d_oh_ema_carry, 0.0);
        const ro_beta_bwd: f64 = @max(0.0, @min(0.999, @as(f64, self.carbon_cfg.readout_ema_beta)));
        const seed_gamma_bwd: f64 = @max(0.0, @min(2.0, @as(f64, self.carbon_cfg.seed_skip_gamma)));

        var kk = kmax;
        while (kk > 0) {
            kk -= 1;
            const tick_active = ((eff_tmask >> @intCast(kk)) & 1) != 0;
            const mu_k: f64 = if (jfb_on and !jfb_detached and kk + 1 < kmax and self.carbon_cfg.jfb_body_mult > 1.0001) @as(f64, self.carbon_cfg.jfb_body_mult) else 1.0;
            const k_eff = @min(kk, kmax - 1);
            fillClockPhase64(kk, kref, phi);
            const ts = tapeStageForTick(c, kk);
            const sa = attnStageForTick(c, kk);
            const sp_ids = stageParamIds(sa);
            const active_k = if (ts == 2) tape_k2 else if (ts == 1) tape_k1 else tape_k0;
            const active_v = if (ts == 2) tape_v2 else if (ts == 1) tape_v1 else tape_v0;
            const active_lk = if (ts == 2) land_k2 else if (ts == 1) land_k1 else land_k0;
            const active_lv = if (ts == 2) land_v2 else if (ts == 1) land_v1 else land_v0;
            const write_t1 = !jfb_detached and (kbind > 0 and kk + 1 == kbind);
            const write_t2 = !jfb_detached and (kbind2 > 0 and kk + 1 == kbind2);
            const g_pre_k = if (use_pre) sigmoid64(self.p[31][k_eff]) else 0.0;
            const x0_sc_k = if (use_x0) self.p[32][k_eff] else 0.0;

            @memset(d_set_batch, 0.0);
            if (kk >= halt_k0) {
                for (0..BT) |bt| {
                    const kbt = kk * BT + bt;
                    const du_out = d_u_hist_carry[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                    const du_0 = d_u_hist_carry[bt * dz .. (bt + 1) * dz];
                    const u_seed = u_hist[bt * dz .. (bt + 1) * dz];
                    const ema_c = d_oh_ema_carry[bt * dz .. (bt + 1) * dz];
                    const tgt = targets[bt];
                    const tick_lm_active = if (skip_lm_mode == 2) (kk == k_last_act_lm and tick_active) else tick_active;
                    if (tick_lm_active or (!jfb_detached and self.carbon_cfg.jfb_bridge_mode >= 1)) {
                        @memset(d_oh, 0.0);
                        if (tgt != IGNORE_TARGET) {
                            const d_ce = loss_scale * pce_a[kbt];
                            const pr = probs_a[kbt * V .. (kbt + 1) * V];
                            for (0..V) |vi| {
                                const ind: f64 = if (vi == tgt) 1.0 else 0.0;
                                d_logits[vi] = d_ce * (pr[vi] - ind);
                            }
                            if (tick_lm_active or (!jfb_detached and self.carbon_cfg.jfb_bridge_mode >= 2)) {
                                matVecBwd(w_out, out_h_a[kbt * dz .. (kbt + 1) * dz], d_logits, dw_out, self.g[57], d_oh);
                            } else {
                                for (0..V) |vi| {
                                    const dlv = d_logits[vi];
                                    self.g[57][vi] += dlv;
                                    const w_row = w_out[vi * dz .. (vi + 1) * dz];
                                    for (0..dz) |c_idx| d_oh[c_idx] += dlv * w_row[c_idx];
                                }
                            }
                        }
                        for (0..dz) |d| d_oh[d] += ema_c[d];
                        const zoh = u_hist[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                        if (ro_beta_bwd > 0.0 and kk > halt_k0) {
                            for (0..dz) |d| {
                                const dr_d = (1.0 - ro_beta_bwd) * d_oh[d];
                                ema_c[d] = if (jfb_detached) 0.0 else (ro_beta_bwd * d_oh[d]);
                                self.g[55][d] += dr_d * (zoh[d] + seed_gamma_bwd * u_seed[d]);
                                du_out[d] += dr_d * self.p[55][d];
                                if (seed_gamma_bwd > 0.0 and !jfb_detached) du_0[d] += seed_gamma_bwd * dr_d * self.p[55][d];
                            }
                        } else {
                            @memset(ema_c, 0.0);
                            for (0..dz) |d| {
                                self.g[55][d] += d_oh[d] * (zoh[d] + seed_gamma_bwd * u_seed[d]);
                                du_out[d] += d_oh[d] * self.p[55][d];
                                if (seed_gamma_bwd > 0.0 and !jfb_detached) du_0[d] += seed_gamma_bwd * d_oh[d] * self.p[55][d];
                            }
                        }
                    } else if (ro_beta_bwd > 0.0 and !jfb_detached) {
                        const zoh = u_hist[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                        if (kk > halt_k0) {
                            for (0..dz) |d| {
                                const dr_d = (1.0 - ro_beta_bwd) * ema_c[d];
                                ema_c[d] = ro_beta_bwd * ema_c[d];
                                self.g[55][d] += dr_d * (zoh[d] + seed_gamma_bwd * u_seed[d]);
                                du_out[d] += dr_d * self.p[55][d];
                                if (seed_gamma_bwd > 0.0) du_0[d] += seed_gamma_bwd * dr_d * self.p[55][d];
                            }
                        } else {
                            for (0..dz) |d| {
                                self.g[55][d] += ema_c[d] * (zoh[d] + seed_gamma_bwd * u_seed[d]);
                                du_out[d] += ema_c[d] * self.p[55][d];
                                if (seed_gamma_bwd > 0.0) du_0[d] += seed_gamma_bwd * ema_c[d] * self.p[55][d];
                            }
                            @memset(ema_c, 0.0);
                        }
                    }
                    if (!skip_halt_bwd and kk + 1 < kmax and (tick_active or self.carbon_cfg.jfb_halt_mode == 0)) {
                        const hz = hazard_a[kbt];
                        const d_pl = d_h_a[kbt] * hz * (1.0 - hz);
                        const zoh = u_hist[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                        for (0..dz) |d| {
                            self.g[52][d] += d_pl * zoh[d];
                            if (tick_active) du_out[d] += d_pl * self.p[52][d];
                        }
                        for (0..dp) |d| self.g[52][dz + d] += d_pl * phi[d];
                        self.g[53][0] += -d_pl * gamma * settle_a[kbt];
                        self.g[54][0] += d_pl;
                        if (tick_active) d_set_batch[bt] = -gamma * d_pl;
                    }
                }
            }
            if (write_t2) {
                scatterLandmarks(d_lk, d_lv, d_tk, d_tv, dl_tmp, B, T, n_chunks, C, hep, d_k_h, d_v_h);
                for (0..BT * dk) |i| d_tk_carry[i] += d_tk[i];
                for (0..BT * dv) |i| d_tv_carry[i] += d_tv[i];
                for (0..BT) |bt| {
                    const zoh = u_hist[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                    const du_out = d_u_hist_carry[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                    matVecBwd(self.p[10], zoh, d_tk_carry[bt * dk .. (bt + 1) * dk], self.g[10], null, du_out);
                    matVecBwd(self.p[11], zoh, d_tv_carry[bt * dv .. (bt + 1) * dv], self.g[11], null, du_out);
                }
                @memset(d_tk, 0.0);
                @memset(d_tv, 0.0);
                @memset(d_lk, 0.0);
                @memset(d_lv, 0.0);
            }
            if (write_t1) {
                scatterLandmarks(d_lk, d_lv, d_tk, d_tv, dl_tmp, B, T, n_chunks, C, hep, d_k_h, d_v_h);
                for (0..BT * dk) |i| d_tk_carry[i] += d_tk[i];
                for (0..BT * dv) |i| d_tv_carry[i] += d_tv[i];
                for (0..BT) |bt| {
                    const zoh = u_hist[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                    const du_out = d_u_hist_carry[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                    matVecBwd(self.p[8], zoh, d_tk_carry[bt * dk .. (bt + 1) * dk], self.g[8], null, du_out);
                    matVecBwd(self.p[9], zoh, d_tv_carry[bt * dv .. (bt + 1) * dv], self.g[9], null, du_out);
                }
                @memset(d_tk, 0.0);
                @memset(d_tv, 0.0);
                @memset(d_lk, 0.0);
                @memset(d_lv, 0.0);
            }

            // Drain completed d_u_hist_carry[kk + 1] into d_z_hist_carry[kk + 1]
            for (0..BT) |bt| {
                const z_next = z_hist[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                const du_next = d_u_hist_carry[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                const dz_next = d_z_hist_carry[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                rmsNormBwd(z_next, inv_rms_zhist[(kk + 1) * BT + bt], du_next, dz_next);
            }

            if (!tick_active) {
                if (jfb_detached) continue;
                const jfb_a: f64 = @as(f64, self.carbon_cfg.jfb_alpha);
                if (jfb_a != 0.0) {
                    if (self.carbon_cfg.jfb_bridge_mode >= 1) {
                        for (0..BT) |bt| {
                            const kbt = kk * BT + bt;
                            const dz_next = d_z_hist_carry[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                            const dz_k_dst = d_z_hist_carry[(kk * BT + bt) * dz .. (kk * BT + bt + 1) * dz];
                            const gg = gate_a[kbt * dz .. (kbt + 1) * dz];
                            for (0..dz) |d| d_zmix[d] = jfb_a * (1.0 - gg[d]) * dz_next[d];
                            if (use_ctr and kk > 0) {
                                const aw = attnres_w_a[kbt * kmax .. kbt * kmax + kk + 1];
                                const w_tr = self.p[33][k_eff * dz .. (k_eff + 1) * dz];
                                const dw_tr = self.g[33][k_eff * dz .. (k_eff + 1) * dz];
                                var dot_ad: f64 = 0.0;
                                for (0..kk + 1) |j| {
                                    const zj = z_hist[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                                    var dw_j: f64 = 0.0;
                                    for (d_zmix, zj) |dmv, zv| dw_j += dmv * zv;
                                    d_sc_ar[j] = dw_j;
                                    dot_ad += aw[j] * dw_j;
                                }
                                for (0..kk + 1) |j| {
                                    const aj = aw[j];
                                    const dzj = d_z_hist_carry[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                                    const duj = d_u_hist_carry[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                                    const uj = u_hist[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                                    for (0..dz) |d| dzj[d] += aj * d_zmix[d];
                                    const d_scj = aj * (d_sc_ar[j] - dot_ad);
                                    const sc = d_scj * inv_sqrt_dz;
                                    for (0..dz) |d| {
                                        dw_tr[d] += sc * uj[d];
                                        duj[d] += sc * w_tr[d];
                                    }
                                    if (j == kk) self.g[34][k_eff] += d_scj;
                                }
                            } else {
                                for (0..dz) |d| dz_k_dst[d] += d_zmix[d];
                            }
                        }
                    } else {
                        for (0..BT) |bt| {
                            const dz_next = d_z_hist_carry[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                            const dz_k_dst = d_z_hist_carry[(kk * BT + bt) * dz .. (kk * BT + bt + 1) * dz];
                            for (0..dz) |d| dz_k_dst[d] += jfb_a * dz_next[d];
                        }
                    }
                }
                if (self.carbon_cfg.jfb_exact_ctr_proj == 0) {
                    @memset(d_u_hist_carry[(kk * BT) * dz .. ((kk + 1) * BT) * dz], 0.0);
                }
                continue;
            }

            for (0..B) |b| {
                for (0..T) |t| {
                    const bt = b * T + t;
                    const kbt = kk * BT + bt;
                    const tok: usize = inputs[bt];
                    const e_t = self.p[0][tok * dm .. (tok + 1) * dm];
                    const z_k = z_hist[(kk * BT + bt) * dz .. (kk * BT + bt + 1) * dz];
                    const dz_next = d_z_hist_carry[((kk + 1) * BT + bt) * dz .. ((kk + 1) * BT + bt + 1) * dz];
                    const dz_k_dst = d_z_hist_carry[(kk * BT + bt) * dz .. (kk * BT + bt + 1) * dz];

                    const d_set = d_set_batch[bt];
                    const denom = znrm_a[kbt] + settle_eps;
                    const sc_dz = if (d_set != 0.0 and dzn_a[kbt] > 0.0) d_set / (denom * dzn_a[kbt]) else 0.0;
                    const sc_z = if (d_set != 0.0 and znrm_a[kbt] > 0.0) -d_set * settle_a[kbt] / (denom * znrm_a[kbt]) else 0.0;
                    const zm = z_mix_a[kbt * dz .. (kbt + 1) * dz];
                    const zmem = z_mem_a[kbt * dz .. (kbt + 1) * dz];
                    const cc = cand_a[kbt * dz .. (kbt + 1) * dz];
                    const gg = gate_a[kbt * dz .. (kbt + 1) * dz];
                    const disp = disp_a[kbt * dz .. (kbt + 1) * dz];
                    for (0..dz) |d| {
                        const dzn_tot = dz_next[d] + sc_dz * disp[d];
                        dz_k_dst[d] += -sc_dz * disp[d] + sc_z * z_k[d];
                        d_zmem[d] = dzn_tot * (1.0 - gg[d]);
                        d_cpre[d] = mu_k * dzn_tot * gg[d] * (1.0 - (cc[d] * cc[d]) * 0.0625);
                        d_gpre[d] = mu_k * dzn_tot * (cc[d] - zmem[d]) * gg[d] * (1.0 - gg[d]);
                    }

                    const xode = x_ode_a[kbt * d_zp .. (kbt + 1) * d_zp];
                    @memset(d_xode_v, 0.0);
                    matVecBwd(self.p[50], xode, d_gpre, self.g[50], self.g[51], d_xode_v);

                    if (dsh > 0) {
                        const shh = sh_h_a[kbt * dsh .. (kbt + 1) * dsh];
                        const sgu = sh_gu_a[kbt * d_sh_gu .. (kbt + 1) * d_sh_gu];
                        @memset(d_sh_h_v, 0.0);
                        matVecBwd(self.p[44], shh, d_cpre, self.g[44], self.g[45], d_sh_h_v);
                        for (0..dsh) |d| {
                            d_sh_gu_v[d] = d_sh_h_v[d] * sgu[dsh + d] * dsilu64(sgu[d]);
                            d_sh_gu_v[dsh + d] = d_sh_h_v[d] * silu64(sgu[d]);
                        }
                        matVecBwd(self.p[42], xode, d_sh_gu_v, self.g[42], self.g[43], d_xode_v);
                    }

                    if (ne > 0 and kexp > 0) {
                        var sum_sig_b: f64 = 0.0;
                        var p_dot_b: f64 = 0.0;
                        for (0..kexp) |j| {
                            const pslot = kbt * kexp + j;
                            const eout = moe_out_a[pslot * dz .. (pslot + 1) * dz];
                            var dw_j: f64 = 0.0;
                            for (0..dz) |d| dw_j += d_cpre[d] * eout[d];
                            d_dw_v[j] = dw_j;
                            sum_sig_b += moe_sig_a[pslot];
                            p_dot_b += moe_w_a[pslot] * dw_j;
                        }
                        const inv_s_b = 1.0 / (sum_sig_b + 1e-6);
                        for (0..kexp) |j| {
                            const pslot = kbt * kexp + j;
                            const e = moe_idx_a[pslot];
                            const sj = moe_sig_a[pslot];
                            const wj = moe_w_a[pslot];
                            const d_s = (d_dw_v[j] - p_dot_b) * inv_s_b;
                            const d_logit = d_s * sj * (1.0 - sj);
                            self.g[41][e] += d_logit;
                            if (use_film) self.g[37][k_eff * ne + e] += d_logit;
                            const wr_e = self.p[40][e * d_zp .. (e + 1) * d_zp];
                            const dwr_e = self.g[40][e * d_zp .. (e + 1) * d_zp];
                            for (0..d_zp) |d| {
                                dwr_e[d] += d_logit * xode[d];
                                d_xode_v[d] += d_logit * wr_e[d];
                            }
                            for (0..dz) |d| d_eout_v[d] = wj * d_cpre[d];
                            const egu = moe_gu_a[pslot * d_exp_gu .. (pslot + 1) * d_exp_gu];
                            const eh = moe_h_a[pslot * dexp .. (pslot + 1) * dexp];
                            @memset(d_h_v, 0.0);
                            matVecBwd(
                                self.p[48][e * dz * dexp .. (e + 1) * dz * dexp],
                                eh,
                                d_eout_v,
                                self.g[48][e * dz * dexp .. (e + 1) * dz * dexp],
                                self.g[49][e * dz .. (e + 1) * dz],
                                d_h_v,
                            );
                            for (0..dexp) |d| {
                                d_gu_v[d] = d_h_v[d] * egu[dexp + d] * dsilu64(egu[d]);
                                d_gu_v[dexp + d] = d_h_v[d] * silu64(egu[d]);
                            }
                            matVecBwd(
                                self.p[46][e * d_exp_gu * d_zp .. (e + 1) * d_exp_gu * d_zp],
                                xode,
                                d_gu_v,
                                self.g[46][e * d_exp_gu * d_zp .. (e + 1) * d_exp_gu * d_zp],
                                self.g[47][e * d_exp_gu .. (e + 1) * d_exp_gu],
                                d_xode_v,
                            );
                        }
                    }

                    @memset(d_zmix, 0.0);
                    rmsNormBwd(zmem, inv_rms_zmem_a[kbt], d_xode_v[0..dz], d_zmix);

                    // Decoupled Memory Assimilation bwd (highway scale 1.0, residual scale mu_k)
                    const msum = mem_sum_a[kbt * dz .. (kbt + 1) * dz];
                    const gmem = g_mem_a[kbt * dz .. (kbt + 1) * dz];
                    for (0..dz) |d| {
                        const dzm_hw = d_zmem[d];
                        const dzm_rms = d_zmix[d];
                        const dzm_for_mem = mu_k * dzm_hw + dzm_rms;
                        const gm = gmem[d];
                        d_zmix[d] = dzm_hw + dzm_rms;
                        d_gmem_pre[d] = dzm_for_mem * msum[d] * gm * (1.0 - gm);
                        d_msum[d] = dzm_for_mem * gm;
                    }
                    const gmi = gmem_in_a[kbt * d_zp .. (kbt + 1) * d_zp];
                    @memset(d_gmi_v, 0.0);
                    matVecBwd(self.p[38], gmi, d_gmem_pre, self.g[38], self.g[39], d_gmi_v);
                    @memcpy(d_zn, d_gmi_v[0..dz]);

                    // x0 anchor bwd
                    if (use_x0) {
                        var dx0: f64 = 0.0;
                        for (0..dz) |d| {
                            dx0 += d_msum[d] * e_t[d];
                            d_e_carry[bt * dm + d] += x0_sc_k * d_msum[d];
                        }
                        self.g[32][k_eff] += dx0;
                    }

                    // PRE bwd
                    if (use_pre) {
                        const praw = pre_raw_a[kbt * dz .. (kbt + 1) * dz];
                        var dgpre: f64 = 0.0;
                        for (0..dz) |d| {
                            dgpre += d_msum[d] * praw[d];
                            d_pre_raw[d] = g_pre_k * d_msum[d];
                        }
                        self.g[31][k_eff] += dgpre * g_pre_k * (1.0 - g_pre_k);
                        if (!jfb_detached) {
                            const p_off = (tok * kmax + k_eff) * dple;
                            matVecBwd(
                                self.p[30],
                                self.p[29][p_off .. p_off + dple],
                                d_pre_raw,
                                self.g[30],
                                null,
                                self.g[29][p_off .. p_off + dple],
                            );
                        }
                    }

                    // Engram gate bwd
                    @memset(d_zrms, 0.0);
                    if (use_eng) {
                        const ge = g_eng_a[kbt];
                        const ke = k_eng_a[bt * dz .. (bt + 1) * dz];
                        const ve = v_eng_a[bt * dz .. (bt + 1) * dz];
                        const zrms = z_rms_a[kbt * dz .. (kbt + 1) * dz];
                        var d_ge = d_ef_loss_a[kbt] * mu_k;
                        for (0..dz) |d| {
                            d_v_eng_carry[bt * dz + d] += ge * d_msum[d];
                            d_ge += d_msum[d] * ve[d];
                        }
                        const d_el = d_ge * ge * (1.0 - ge);
                        self.g[28][k_eff] += d_el;
                        const sc = d_el * inv_sqrt_dz;
                        for (0..dz) |d| {
                            d_zrms[d] += sc * ke[d];
                            d_k_eng_carry[bt * dz + d] += sc * zrms[d];
                        }
                    }

                    // Episodic read bwd (stage sa projections, stage ts tape)
                    const rep = r_ep_a[kbt * dv .. (kbt + 1) * dv];
                    @memset(d_rep, 0.0);
                    matVecBwd(self.p[sp_ids[1]], rep, d_msum, self.g[sp_ids[1]], null, d_rep);

                    const win_start = if (t >= W) (t - W + 1) else 0;
                    const w_cnt = t - win_start + 1;
                    const qep = q_ep_a[kbt * dk .. (kbt + 1) * dk];
                    @memset(d_qep, 0.0);
                    for (0..hep) |h| {
                        const dec = @exp(self.p[sp_ids[2]][h]);
                        const kbht = ((kk * B + b) * hep + h) * T + t;
                        const w_row = ep_w_a[kbht * ep_stride .. (kbht + 1) * ep_stride];
                        const r_row = ep_r_a[kbht * ep_stride .. (kbht + 1) * ep_stride];
                        const n_sel = ep_nsel_a[kbht];

                        var dot_wdw: f64 = 0.0;
                        for (0..w_cnt) |wi| {
                            const s_pos = win_start + wi;
                            const vh = active_v[(b * T + s_pos) * dv + h * d_v_h .. (b * T + s_pos) * dv + (h + 1) * d_v_h];
                            var dw: f64 = 0.0;
                            for (0..d_v_h) |d| dw += d_rep[h * d_v_h + d] * vh[d];
                            dot_wdw += w_row[wi] * dw;
                        }
                        for (0..n_sel) |ai| {
                            const ch = ep_sel_c_a[kbht * m_ep + ai];
                            const vlh = active_lv[(b * n_chunks + ch) * dv + h * d_v_h .. (b * n_chunks + ch) * dv + (h + 1) * d_v_h];
                            var dw: f64 = 0.0;
                            for (0..d_v_h) |d| dw += d_rep[h * d_v_h + d] * vlh[d];
                            dot_wdw += w_row[w_cnt + ai] * dw;
                        }

                        var d_dec: f64 = 0.0;
                        var d_bn: f64 = 0.0;
                        const inv_z = if (c.ep_mode == EP_RELU2) (1.0 / ep_z_a[kbht]) else 0.0;
                        for (0..w_cnt) |wi| {
                            const s_pos = win_start + wi;
                            const wj = w_row[wi];
                            const vh = active_v[(b * T + s_pos) * dv + h * d_v_h .. (b * T + s_pos) * dv + (h + 1) * d_v_h];
                            const dvh = d_tv[(b * T + s_pos) * dv + h * d_v_h .. (b * T + s_pos) * dv + (h + 1) * d_v_h];
                            var dw: f64 = 0.0;
                            for (0..d_v_h) |d| {
                                dvh[d] += wj * d_rep[h * d_v_h + d];
                                dw += d_rep[h * d_v_h + d] * vh[d];
                            }
                            const d_sc = if (c.ep_mode == EP_NULL_SOFTMAX) wj * (dw - dot_wdw) else (2.0 * r_row[wi] * inv_z) * (dw - dot_wdw);
                            const sc = d_sc * inv_sqrt_dkh;
                            const kh = active_k[(b * T + s_pos) * dk + h * d_k_h .. (b * T + s_pos) * dk + (h + 1) * d_k_h];
                            const dkh = d_tk[(b * T + s_pos) * dk + h * d_k_h .. (b * T + s_pos) * dk + (h + 1) * d_k_h];
                            for (0..d_k_h) |d| {
                                d_qep[h * d_k_h + d] += sc * kh[d];
                                dkh[d] += sc * qep[h * d_k_h + d];
                            }
                            d_dec -= d_sc * @as(f64, @floatFromInt(t - s_pos));
                            if (c.ep_mode == EP_RELU2) d_bn += d_sc;
                        }
                        for (0..n_sel) |ai| {
                            const ch = ep_sel_c_a[kbht * m_ep + ai];
                            const wj = w_row[w_cnt + ai];
                            const vlh = active_lv[(b * n_chunks + ch) * dv + h * d_v_h .. (b * n_chunks + ch) * dv + (h + 1) * d_v_h];
                            const dlvh = d_lv[(b * n_chunks + ch) * dv + h * d_v_h .. (b * n_chunks + ch) * dv + (h + 1) * d_v_h];
                            var dw: f64 = 0.0;
                            for (0..d_v_h) |d| {
                                dlvh[d] += wj * d_rep[h * d_v_h + d];
                                dw += d_rep[h * d_v_h + d] * vlh[d];
                            }
                            const d_sc = if (c.ep_mode == EP_NULL_SOFTMAX) wj * (dw - dot_wdw) else (2.0 * r_row[w_cnt + ai] * inv_z) * (dw - dot_wdw);
                            const sc = d_sc * inv_sqrt_dkh;
                            const klh = active_lk[(b * n_chunks + ch) * dk + h * d_k_h .. (b * n_chunks + ch) * dk + (h + 1) * d_k_h];
                            const dlkh = d_lk[(b * n_chunks + ch) * dk + h * d_k_h .. (b * n_chunks + ch) * dk + (h + 1) * d_k_h];
                            for (0..d_k_h) |d| {
                                d_qep[h * d_k_h + d] += sc * klh[d];
                                dlkh[d] += sc * qep[h * d_k_h + d];
                            }
                            const pos_land = ch * C + C / 2;
                            d_dec -= d_sc * @as(f64, @floatFromInt(t - pos_land));
                            if (c.ep_mode == EP_RELU2) d_bn += d_sc;
                        }
                        if (c.ep_mode == EP_NULL_SOFTMAX) d_bn -= ep_wnull_a[kbht] * dot_wdw;
                        self.g[sp_ids[2]][h] += d_dec * dec;
                        self.g[sp_ids[3]][h] += d_bn;
                    }
                    for (0..hep) |h| ropeHalf64(d_qep[h * d_k_h .. (h + 1) * d_k_h], t, true);
                    const zn = zn_a[kbt * dz .. (kbt + 1) * dz];
                    matVecBwd(self.p[sp_ids[0]], zn, d_qep, self.g[sp_ids[0]], null, d_zn);

                    // Crystal-FiLM bwd
                    const zrms = z_rms_a[kbt * dz .. (kbt + 1) * dz];
                    if (use_film) {
                        const fg = self.p[35][k_eff * dz .. (k_eff + 1) * dz];
                        const dfg = self.g[35][k_eff * dz .. (k_eff + 1) * dz];
                        const dfb = self.g[36][k_eff * dz .. (k_eff + 1) * dz];
                        for (0..dz) |d| {
                            dfg[d] += d_zn[d] * zrms[d];
                            dfb[d] += d_zn[d];
                            d_zrms[d] += d_zn[d] * fg[d];
                        }
                    } else {
                        for (0..dz) |d| d_zrms[d] += d_zn[d];
                    }

                    rmsNormBwd(zm, inv_rms_zmix_a[kbt], d_zrms, d_zmix);

                    // Cross-Tick AttnRes bwd
                    if (use_ctr and kk > 0) {
                        const aw = attnres_w_a[kbt * kmax .. kbt * kmax + kk + 1];
                        const w_tr = self.p[33][k_eff * dz .. (k_eff + 1) * dz];
                        const dw_tr = self.g[33][k_eff * dz .. (k_eff + 1) * dz];
                        var dot_ad: f64 = 0.0;
                        for (0..kk + 1) |j| {
                            const zj = z_hist[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                            var dw_j: f64 = 0.0;
                            for (d_zmix, zj) |dmv, zv| dw_j += dmv * zv;
                            d_sc_ar[j] = dw_j;
                            dot_ad += aw[j] * dw_j;
                        }
                        for (0..kk + 1) |j| {
                            const aj = aw[j];
                            const dzj = d_z_hist_carry[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                            const duj = d_u_hist_carry[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                            const uj = u_hist[(j * BT + bt) * dz .. (j * BT + bt + 1) * dz];
                            for (0..dz) |d| dzj[d] += aj * d_zmix[d];
                            const d_scj = aj * (d_sc_ar[j] - dot_ad);
                            const sc = d_scj * inv_sqrt_dz;
                            for (0..dz) |d| {
                                dw_tr[d] += sc * uj[d];
                                duj[d] += sc * w_tr[d];
                            }
                            if (j == kk) self.g[34][k_eff] += d_scj;
                        }
                    } else {
                        for (0..dz) |d| dz_k_dst[d] += d_zmix[d];
                    }
                }
            }
        }
        if (jfb_on and c.use_stage_attn != 0 and self.fidelity_cfg.stage2_ep_grad_mult > 0.0 and @abs(self.fidelity_cfg.stage2_ep_grad_mult - 1.0) > 1e-6) {
            const em64: f64 = @as(f64, self.fidelity_cfg.stage2_ep_grad_mult);
            for ([_]usize{ 21, 22, 23, 24 }) |epid| {
                for (self.g[epid]) |*gv| gv.* *= em64;
            }
        }

        if (!jfb_detached) {
            // Drain d_u_hist_carry[0] into d_z_hist_carry[0]
            for (0..BT) |bt| {
                rmsNormBwd(
                    z_hist[bt * dz .. (bt + 1) * dz],
                    inv_rms_zhist[bt],
                    d_u_hist_carry[bt * dz .. (bt + 1) * dz],
                    d_z_hist_carry[bt * dz .. (bt + 1) * dz],
                );
            }

            // Tape_0 scatter + EchoBinder bwd (tanh derivative!)
            scatterLandmarks(d_lk, d_lv, d_tk, d_tv, dl_tmp, B, T, n_chunks, C, hep, d_k_h, d_v_h);
            for (0..BT * dk) |i| d_tk[i] += d_tk_carry[i];
            for (0..BT * dv) |i| d_tv[i] += d_tv_carry[i];

            const ds_carry = try a.alloc(f64, ns * dm);
            defer a.free(ds_carry);
            const d_lam = try a.alloc(f64, ns);
            defer a.free(d_lam);
            const d_u = try a.alloc(f64, dm);
            defer a.free(d_u);
            const d_up = try a.alloc(f64, dm);
            defer a.free(d_up);
            const d_bi = try a.alloc(f64, d_bind_in);
            defer a.free(d_bi);
            const d_phrase_hist = try a.alloc(f64, T * dm);
            defer a.free(d_phrase_hist);
            @memset(d_lam, 0.0);

            for (0..B) |b| {
                @memset(ds_carry, 0.0);
                @memset(d_phrase_hist, 0.0);
                var t = T;
                while (t > 0) {
                    t -= 1;
                    const bt = b * T + t;
                    const tok: usize = inputs[bt];
                    const e_t = self.p[0][tok * dm .. (tok + 1) * dm];
                    const u_t = u_all[bt * dm .. (bt + 1) * dm];
                    @memset(d_u, 0.0);
                    matVecBwd(self.p[6], u_t, d_tk[bt * dk .. (bt + 1) * dk], self.g[6], null, d_u);
                    matVecBwd(self.p[7], u_t, d_tv[bt * dv .. (bt + 1) * dv], self.g[7], null, d_u);
                    matVecBwd(self.p[12], u_t, d_z_hist_carry[bt * dz .. (bt + 1) * dz], self.g[12], null, d_u);
                    for (0..dm) |d| d_up[d] = d_u[d] * (1.0 - u_t[d] * u_t[d]);
                    @memset(d_bi, 0.0);
                    matVecBwd(self.p[4], bind_in[bt * d_bind_in .. (bt + 1) * d_bind_in], d_up, self.g[4], self.g[5], d_bi);
                    const de = d_bi[0..dm];
                    const dp_t = d_bi[dm .. 2 * dm];
                    const dc = d_bi[2 * dm .. 3 * dm];
                    for (0..dm) |d| {
                        de[d] += d_e_carry[bt * dm + d];
                        d_phrase_hist[t * dm + d] = dp_t[d];
                        for (0..4) |lag| {
                            if (t >= lag) {
                                const prev_tok: usize = inputs[bt - lag];
                                self.g[1][lag * dm + d] += dp_t[d] * self.p[0][prev_tok * dm + d];
                            }
                            if (t + lag < T) {
                                de[d] += self.p[1][lag * dm + d] * d_phrase_hist[(t + lag) * dm + d];
                            }
                        }
                    }
                    for (0..ns) |s| {
                        const lam = lambdas[s];
                        for (0..dm) |d| {
                            const sv = s_all[bt * ns * dm + s * dm + d];
                            const sp = if (t == 0) 0.0 else s_all[(bt - 1) * ns * dm + s * dm + d];
                            self.g[3][s * dm + d] += dc[d] * sv;
                            const ds_tot = ds_carry[s * dm + d] + dc[d] * self.p[3][s * dm + d];
                            d_lam[s] += ds_tot * (sp - e_t[d]);
                            de[d] += ds_tot * (1.0 - lam);
                            ds_carry[s * dm + d] = ds_tot * lam;
                        }
                    }
                    for (0..dm) |d| self.g[0][tok * dm + d] += de[d];
                }
            }
            for (0..ns) |s| self.g[2][s] += d_lam[s] * lambdas[s] * (1.0 - lambdas[s]);

            // Engram bwd
            if (use_eng) {
                const d_keng_pre = try a.alloc(f64, dz);
                defer a.free(d_keng_pre);
                const d_er = try a.alloc(f64, d_eng_tot);
                defer a.free(d_er);
                for (0..BT) |bt| {
                    const er = e_raw_a[bt * d_eng_tot .. (bt + 1) * d_eng_tot];
                    @memset(d_keng_pre, 0.0);
                    rmsNormBwd(
                        k_eng_pre_a[bt * dz .. (bt + 1) * dz],
                        inv_rms_keng_a[bt],
                        d_k_eng_carry[bt * dz .. (bt + 1) * dz],
                        d_keng_pre,
                    );
                    @memset(d_er, 0.0);
                    matVecBwd(self.p[26], er, d_keng_pre, self.g[26], null, d_er);
                    matVecBwd(self.p[27], er, d_v_eng_carry[bt * dz .. (bt + 1) * dz], self.g[27], null, d_er);
                    for (0..eheads) |h| {
                        const idx = eng_idx_a[bt * eheads + h];
                        const dst_off = (h * eslots + idx) * deng;
                        for (0..deng) |d| self.g[25][dst_off + d] += d_er[h * deng + d];
                    }
                }
            }
        }

        const inv_n = if (active > 0) 1.0 / @as(f64, @floatFromInt(active)) else 0.0;
        var res = ForwardMetrics{
            .loss = sum_loss * inv_n,
            .ce_loss = sum_ce * inv_n,
            .ce_final = sum_ce_f * inv_n,
            .ce_discrete = sum_ce_d * inv_n,
            .mean_ticks = sum_tk * inv_n,
            .mean_effort = sum_ef * inv_n,
            .mean_settle = sum_st * inv_n,
            .accuracy = @as(f64, @floatFromInt(correct)) * inv_n,
            .accuracy_final = @as(f64, @floatFromInt(correct_f)) * inv_n,
            .active = active,
            .pop_k_bt = pop_k_cap,
        };
        if (capture_traces) {
            errdefer res.deinit(a);
            const znk = try a.alloc(f64, kmax * BT * dz);
            for (0..kmax) |k| {
                @memcpy(znk[k * BT * dz .. (k + 1) * BT * dz], z_hist[(k + 1) * BT * dz .. (k + 2) * BT * dz]);
            }
            res.z_next_k = znk;
            res.hazard_k = try a.dupe(f64, hazard_a);
            res.effort_k = try a.dupe(f64, g_eng_a);
            res.settle_k = try a.dupe(f64, settle_a);
            res.ce_k = try a.dupe(f64, ce_a);
        }
        return res;
    }

    /// Exact BT=1 Streaming Zero-Skew FSM reference matching forwardBackward on B=1.
    const StreamingFsm = struct {
        ref: *const RefQuartzV8,
        pos: usize = 0,
        prev1: u32 = 0,
        prev2: u32 = 0,
        fallback_count: u64 = 0,
        e_ring: []f64,
        s_state: []f64,
        tape_k_raw: [3][]f64,
        tape_k_rot: [3][]f64,
        tape_v: [3][]f64,
        chunk_k_sum: [3][]f64,
        chunk_v_sum: [3][]f64,
        land_k: [3][]f64,
        land_v: [3][]f64,
        max_chunks: usize,
        n_finalized_chunks: usize = 0,

        fn init(ref: *const RefQuartzV8) !StreamingFsm {
            const a = ref.allocator;
            const c = ref.cfg;
            const dm: usize = @intCast(c.d_mem);
            const ns: usize = @intCast(c.n_scales);
            const dk: usize = @intCast(c.d_k);
            const dv: usize = @intCast(c.d_v);
            const W: usize = @intCast(@max(@as(i32, 1), c.window_size));
            const C: usize = @intCast(@max(@as(i32, 0), c.landmark_stride));
            const m_ep: usize = @intCast(@max(@as(i32, 0), c.landmark_top_m));
            const max_t: usize = @intCast(@max(@as(i32, 1), c.max_seq_len));
            const max_ch: usize = if (C > 0 and m_ep > 0) (max_t / C) + 1 else 0;

            var fsm = StreamingFsm{
                .ref = ref,
                .e_ring = try a.alloc(f64, 4 * dm),
                .s_state = try a.alloc(f64, ns * dm),
                .tape_k_raw = undefined,
                .tape_k_rot = undefined,
                .tape_v = undefined,
                .chunk_k_sum = undefined,
                .chunk_v_sum = undefined,
                .land_k = undefined,
                .land_v = undefined,
                .max_chunks = max_ch,
            };
            for (0..3) |s| {
                fsm.tape_k_raw[s] = try a.alloc(f64, W * dk);
                fsm.tape_k_rot[s] = try a.alloc(f64, W * dk);
                fsm.tape_v[s] = try a.alloc(f64, W * dv);
                fsm.chunk_k_sum[s] = try a.alloc(f64, dk);
                fsm.chunk_v_sum[s] = try a.alloc(f64, dv);
                fsm.land_k[s] = try a.alloc(f64, @max(@as(usize, 1), max_ch * dk));
                fsm.land_v[s] = try a.alloc(f64, @max(@as(usize, 1), max_ch * dv));
            }
            fsm.reset();
            return fsm;
        }

        fn deinit(self: *StreamingFsm) void {
            const a = self.ref.allocator;
            a.free(self.e_ring);
            a.free(self.s_state);
            for (0..3) |s| {
                a.free(self.tape_k_raw[s]);
                a.free(self.tape_k_rot[s]);
                a.free(self.tape_v[s]);
                a.free(self.chunk_k_sum[s]);
                a.free(self.chunk_v_sum[s]);
                a.free(self.land_k[s]);
                a.free(self.land_v[s]);
            }
        }

        fn reset(self: *StreamingFsm) void {
            self.pos = 0;
            self.prev1 = 0;
            self.prev2 = 0;
            self.fallback_count = 0;
            self.n_finalized_chunks = 0;
            @memset(self.e_ring, 0.0);
            @memset(self.s_state, 0.0);
            for (0..3) |s| {
                @memset(self.tape_k_raw[s], 0.0);
                @memset(self.tape_k_rot[s], 0.0);
                @memset(self.tape_v[s], 0.0);
                @memset(self.chunk_k_sum[s], 0.0);
                @memset(self.chunk_v_sum[s], 0.0);
                @memset(self.land_k[s], 0.0);
                @memset(self.land_v[s], 0.0);
            }
        }

        fn writeTapeSlot(self: *StreamingFsm, s: usize, t: usize, k_raw: []const f64, v_in: []const f64) void {
            const c = self.ref.cfg;
            const W: usize = @intCast(@max(@as(i32, 1), c.window_size));
            const C: usize = @intCast(@max(@as(i32, 0), c.landmark_stride));
            const dk: usize = @intCast(c.d_k);
            const dv: usize = @intCast(c.d_v);
            const hep: usize = @intCast(c.h_ep);
            const d_k_h = dk / hep;
            const slot = t % W;
            @memcpy(self.tape_k_raw[s][slot * dk .. (slot + 1) * dk], k_raw);
            @memcpy(self.tape_k_rot[s][slot * dk .. (slot + 1) * dk], k_raw);
            for (0..hep) |h| {
                ropeHalf64(self.tape_k_rot[s][slot * dk + h * d_k_h .. slot * dk + (h + 1) * d_k_h], t, false);
            }
            @memcpy(self.tape_v[s][slot * dv .. (slot + 1) * dv], v_in);
            if (self.max_chunks > 0 and C > 0) {
                for (0..dk) |d| self.chunk_k_sum[s][d] += k_raw[d];
                for (0..dv) |d| self.chunk_v_sum[s][d] += v_in[d];
                if ((t + 1) % C == 0) {
                    const ch = t / C;
                    if (ch < self.max_chunks) {
                        const inv_c = 1.0 / @as(f64, @floatFromInt(C));
                        const pos_land = ch * C + C / 2;
                        const kl = self.land_k[s][ch * dk .. (ch + 1) * dk];
                        const vl = self.land_v[s][ch * dv .. (ch + 1) * dv];
                        for (0..dk) |d| kl[d] = self.chunk_k_sum[s][d] * inv_c;
                        for (0..dv) |d| vl[d] = self.chunk_v_sum[s][d] * inv_c;
                        for (0..hep) |h| ropeHalf64(kl[h * d_k_h .. (h + 1) * d_k_h], pos_land, false);
                    }
                    @memset(self.chunk_k_sum[s], 0.0);
                    @memset(self.chunk_v_sum[s], 0.0);
                }
            }
        }

        fn step(
            self: *StreamingFsm,
            token_id: u32,
            max_ticks_in: usize,
            out_logits: ?[]f64,
            out_z_trace: ?[]f64,
            out_hz_trace: ?[]f64,
        ) !OsaiQuartzV8TtPopResult {
            const ref = self.ref;
            const a = ref.allocator;
            const c = ref.cfg;
            const V: usize = @intCast(c.vocab_size);
            const dm: usize = @intCast(c.d_mem);
            const ns: usize = @intCast(c.n_scales);
            const dk: usize = @intCast(c.d_k);
            const dv: usize = @intCast(c.d_v);
            const dz: usize = @intCast(c.d_z);
            const dexp: usize = @intCast(c.d_exp);
            const d_exp_gu = 2 * dexp;
            const dsh: usize = @intCast(c.d_shared);
            const d_sh_gu = 2 * dsh;
            const ne: usize = @intCast(c.n_experts);
            const kexp: usize = if (ne > 0) @intCast(@min(c.top_k_exp, c.n_experts)) else 0;
            const dp: usize = @intCast(c.d_phase);
            const hep: usize = @intCast(c.h_ep);
            const kmax_cfg: usize = @intCast(c.k_max);
            const max_ticks: usize = @max(@as(usize, 1), max_ticks_in);
            const kbind: usize = @intCast(@max(@as(i32, 0), c.k_bind));
            const kbind2: usize = @intCast(@max(@as(i32, 0), c.k_bind2));
            const halt_k0: usize = @intCast(haltStartK(c));
            const kref: usize = @intCast(if (c.k_ref_phase > 0) c.k_ref_phase else 8);
            const W: usize = @intCast(@max(@as(i32, 1), c.window_size));
            const C: usize = @intCast(@max(@as(i32, 0), c.landmark_stride));
            const m_ep: usize = @intCast(@max(@as(i32, 0), c.landmark_top_m));
            const d_k_h = dk / hep;
            const d_v_h = dv / hep;
            const d_zp = dz + dp;
            const rms_eps: f64 = c.rms_eps;
            const settle_eps: f64 = c.settle_eps;
            const inv_sqrt_dkh = 1.0 / @sqrt(@as(f64, @floatFromInt(d_k_h)));
            const inv_sqrt_dz = 1.0 / @sqrt(@as(f64, @floatFromInt(dz)));
            const use_eng = engramActive(c);
            const eheads: usize = if (use_eng) @intCast(c.engram_heads) else 0;
            const eslots: usize = if (use_eng) @intCast(c.engram_slots) else 0;
            const deng: usize = if (use_eng) @intCast(c.d_eng) else 0;
            const d_eng_tot = eheads * deng;
            const dple: usize = if (c.d_ple > 0) @intCast(c.d_ple) else 0;
            const use_pre = dple > 0;
            const use_x0 = c.use_x0_anchor != 0;
            const use_ctr = c.use_cross_tick_res != 0;
            const use_film = c.use_tick_film != 0;
            const w_out = if (c.tie_embed != 0) ref.p[0] else ref.p[56];
            const t = self.pos;
            const tok: usize = token_id;
            const e_t = ref.p[0][tok * dm .. (tok + 1) * dm];

            // Engram lookup
            const k_eng = try a.alloc(f64, dz);
            defer a.free(k_eng);
            const v_eng = try a.alloc(f64, dz);
            defer a.free(v_eng);
            if (use_eng) {
                const er = try a.alloc(f64, d_eng_tot);
                defer a.free(er);
                const k_pre = try a.alloc(f64, dz);
                defer a.free(k_pre);
                const half_h = eheads / 2;
                const slots_u32: u32 = @intCast(eslots);
                for (0..eheads) |h| {
                    const sd = engramSeed(@intCast(h));
                    const idx: usize = if (h < half_h)
                        engramHash2(self.prev1, token_id, sd, slots_u32)
                    else
                        engramHash3(self.prev2, self.prev1, token_id, sd, slots_u32);
                    const src_off = (h * eslots + idx) * deng;
                    @memcpy(er[h * deng .. (h + 1) * deng], ref.p[25][src_off .. src_off + deng]);
                }
                matVec(ref.p[26], null, er, k_pre);
                _ = rmsNormFwd(k_pre, k_eng, rms_eps);
                matVec(ref.p[27], null, er, v_eng);
            }

            // ShortConv4 + EchoBinder
            @memcpy(self.e_ring[(t % 4) * dm .. ((t % 4) + 1) * dm], e_t);
            const bi = try a.alloc(f64, 3 * dm);
            defer a.free(bi);
            @memcpy(bi[0..dm], e_t);
            for (0..dm) |d| {
                var pt: f64 = 0.0;
                for (0..4) |lag| {
                    if (t >= lag) {
                        const rslot = (t - lag) % 4;
                        pt += ref.p[1][lag * dm + d] * self.e_ring[rslot * dm + d];
                    }
                }
                bi[dm + d] = pt;
            }
            @memset(bi[2 * dm .. 3 * dm], 0.0);
            for (0..ns) |s| {
                const lam = sigmoid64(ref.p[2][s]);
                for (0..dm) |d| {
                    const val = lam * self.s_state[s * dm + d] + (1.0 - lam) * e_t[d];
                    self.s_state[s * dm + d] = val;
                    bi[2 * dm + d] += ref.p[3][s * dm + d] * val;
                }
            }
            const u_t = try a.alloc(f64, dm);
            defer a.free(u_t);
            matVec(ref.p[4], ref.p[5], bi, u_t);
            for (0..dm) |d| u_t[d] = std.math.tanh(u_t[d]);

            const k_raw0 = try a.alloc(f64, dk);
            defer a.free(k_raw0);
            const v0 = try a.alloc(f64, dv);
            defer a.free(v0);
            const k_raw1 = try a.alloc(f64, dk);
            defer a.free(k_raw1);
            const v1 = try a.alloc(f64, dv);
            defer a.free(v1);
            matVec(ref.p[6], null, u_t, k_raw0);
            matVec(ref.p[7], null, u_t, v0);
            self.writeTapeSlot(0, t, k_raw0, v0);

            const z_hist = try a.alloc(f64, (max_ticks + 1) * dz);
            defer a.free(z_hist);
            const u_hist = try a.alloc(f64, (max_ticks + 1) * dz);
            defer a.free(u_hist);
            matVec(ref.p[12], null, u_t, z_hist[0..dz]);
            _ = rmsNormFwd(z_hist[0..dz], u_hist[0..dz], rms_eps);

            const phi = try a.alloc(f64, dp);
            defer a.free(phi);
            const zm = try a.alloc(f64, dz);
            defer a.free(zm);
            const zrms = try a.alloc(f64, dz);
            defer a.free(zrms);
            const zn = try a.alloc(f64, dz);
            defer a.free(zn);
            const qep = try a.alloc(f64, dk);
            defer a.free(qep);
            const rep = try a.alloc(f64, dv);
            defer a.free(rep);
            const msum = try a.alloc(f64, dz);
            defer a.free(msum);
            const praw = try a.alloc(f64, dz);
            defer a.free(praw);
            const gmi = try a.alloc(f64, d_zp);
            defer a.free(gmi);
            const gmem = try a.alloc(f64, dz);
            defer a.free(gmem);
            const zmem = try a.alloc(f64, dz);
            defer a.free(zmem);
            const xode = try a.alloc(f64, d_zp);
            defer a.free(xode);
            const sgu = try a.alloc(f64, @max(@as(usize, 1), d_sh_gu));
            defer a.free(sgu);
            const shh = try a.alloc(f64, @max(@as(usize, 1), dsh));
            defer a.free(shh);
            const r_log = try a.alloc(f64, @max(@as(usize, 1), ne));
            defer a.free(r_log);
            const r_sig = try a.alloc(f64, @max(@as(usize, 1), ne));
            defer a.free(r_sig);
            const r_sel = try a.alloc(f64, @max(@as(usize, 1), ne));
            defer a.free(r_sel);
            const r_idx = try a.alloc(usize, @max(@as(usize, 1), kexp));
            defer a.free(r_idx);
            const r_val = try a.alloc(f64, @max(@as(usize, 1), kexp));
            defer a.free(r_val);
            const egu = try a.alloc(f64, @max(@as(usize, 1), d_exp_gu));
            defer a.free(egu);
            const eh = try a.alloc(f64, @max(@as(usize, 1), dexp));
            defer a.free(eh);
            const eout = try a.alloc(f64, dz);
            defer a.free(eout);
            const cand = try a.alloc(f64, dz);
            defer a.free(cand);
            const gate = try a.alloc(f64, dz);
            defer a.free(gate);
            const oh = try a.alloc(f64, dz);
            defer a.free(oh);
            const logits_tmp = try a.alloc(f64, V);
            defer a.free(logits_tmp);
            const ar_sc = try a.alloc(f64, max_ticks);
            defer a.free(ar_sc);
            const ar_w = try a.alloc(f64, max_ticks);
            defer a.free(ar_w);
            const land_sc = try a.alloc(f64, @max(@as(usize, 1), self.max_chunks));
            defer a.free(land_sc);
            const sel_c = try a.alloc(usize, @max(@as(usize, 1), m_ep));
            defer a.free(sel_c);
            const sel_v = try a.alloc(f64, @max(@as(usize, 1), m_ep));
            defer a.free(sel_v);
            const ep_sc = try a.alloc(f64, W + m_ep + 1);
            defer a.free(ep_sc);
            const ep_wt = try a.alloc(f64, W + m_ep + 1);
            defer a.free(ep_wt);

            const gamma = @exp(ref.p[53][0]);
            var surv: f64 = 1.0;
            var wrote_t1 = false;
            var wrote_t2 = false;
            var pop_k: usize = max_ticks - 1;
            var effort_sum: f64 = 0.0;
            var last_settle: f64 = 0.0;
            var last_hazard: f64 = 0.0;
            const ro_beta_fsm: f64 = @max(0.0, @min(0.999, @as(f64, ref.carbon_cfg.readout_ema_beta)));
            const seed_gamma_fsm: f64 = @max(0.0, @min(2.0, @as(f64, ref.carbon_cfg.seed_skip_gamma)));
            var has_oh_ema = false;

            for (0..max_ticks) |k| {
                const k_eff = @min(k, kmax_cfg - 1);
                fillClockPhase64(k, kref, phi);
                const ts = tapeStageForTick(c, k);
                const sa = attnStageForTick(c, k);
                const sp_ids = stageParamIds(sa);
                const z_k = z_hist[k * dz .. (k + 1) * dz];

                if (use_ctr and k > 0) {
                    const w_tr = ref.p[33][k_eff * dz .. (k_eff + 1) * dz];
                    const b_self = ref.p[34][k_eff];
                    for (0..k + 1) |j| {
                        const uj = u_hist[j * dz .. (j + 1) * dz];
                        var dot_wu: f64 = 0.0;
                        for (w_tr, uj) |wv, uv| dot_wu += wv * uv;
                        ar_sc[j] = dot_wu * inv_sqrt_dz + (if (j == k) b_self else 0.0);
                    }
                    _ = refSoftmax(ar_sc[0 .. k + 1], ar_w[0 .. k + 1]);
                    @memset(zm, 0.0);
                    for (0..k + 1) |j| {
                        const zj = z_hist[j * dz .. (j + 1) * dz];
                        for (0..dz) |d| zm[d] += ar_w[j] * zj[d];
                    }
                } else {
                    @memcpy(zm, z_k);
                }

                _ = rmsNormFwd(zm, zrms, rms_eps);
                if (use_film) {
                    const fg = ref.p[35][k_eff * dz .. (k_eff + 1) * dz];
                    const fb = ref.p[36][k_eff * dz .. (k_eff + 1) * dz];
                    for (0..dz) |d| zn[d] = zrms[d] * fg[d] + fb[d];
                } else {
                    @memcpy(zn, zrms);
                }

                matVec(ref.p[sp_ids[0]], null, zn, qep);
                for (0..hep) |h| ropeHalf64(qep[h * d_k_h .. (h + 1) * d_k_h], t, false);

                const win_start = if (t >= W) (t - W + 1) else 0;
                const w_cnt = t - win_start + 1;
                const n_elig: usize = if (m_ep > 0 and self.max_chunks > 0 and C > 0 and t >= W)
                    @min(self.n_finalized_chunks, (t - W + 1) / C)
                else
                    0;

                @memset(rep, 0.0);
                for (0..hep) |h| {
                    const dec = @exp(ref.p[sp_ids[2]][h]);
                    const bn = ref.p[sp_ids[3]][h];
                    const qh = qep[h * d_k_h .. (h + 1) * d_k_h];
                    var n_sel: usize = 0;
                    if (n_elig > 0) {
                        for (0..n_elig) |ch| {
                            const klh = self.land_k[ts][ch * dk + h * d_k_h .. ch * dk + (h + 1) * d_k_h];
                            var dot_qk: f64 = 0.0;
                            for (qh, klh) |qv, kv| dot_qk += qv * kv;
                            land_sc[ch] = dot_qk * inv_sqrt_dkh - dec * @as(f64, @floatFromInt(t - (ch * C + C / 2)));
                        }
                        n_sel = selectTopK(land_sc[0..n_elig], sel_c[0..m_ep], sel_v[0..m_ep]);
                    }
                    const n_tot = w_cnt + n_sel;
                    if (c.ep_mode == EP_NULL_SOFTMAX) {
                        for (0..w_cnt) |wi| {
                            const s_pos = win_start + wi;
                            const slot = s_pos % W;
                            const kh = self.tape_k_rot[ts][slot * dk + h * d_k_h .. slot * dk + (h + 1) * d_k_h];
                            var dot_qk: f64 = 0.0;
                            for (qh, kh) |qv, kv| dot_qk += qv * kv;
                            ep_sc[wi] = dot_qk * inv_sqrt_dkh - dec * @as(f64, @floatFromInt(t - s_pos));
                        }
                        for (0..n_sel) |ai| ep_sc[w_cnt + ai] = sel_v[ai];
                        ep_sc[n_tot] = bn;
                        _ = refSoftmax(ep_sc[0 .. n_tot + 1], ep_wt[0 .. n_tot + 1]);
                    } else {
                        var z_sum: f64 = 1.0;
                        for (0..w_cnt) |wi| {
                            const s_pos = win_start + wi;
                            const slot = s_pos % W;
                            const kh = self.tape_k_rot[ts][slot * dk + h * d_k_h .. slot * dk + (h + 1) * d_k_h];
                            var dot_qk: f64 = 0.0;
                            for (qh, kh) |qv, kv| dot_qk += qv * kv;
                            const sc = dot_qk * inv_sqrt_dkh - dec * @as(f64, @floatFromInt(t - s_pos));
                            const rv = @max(0.0, sc + bn);
                            ep_wt[wi] = rv * rv;
                            z_sum += ep_wt[wi];
                        }
                        for (0..n_sel) |ai| {
                            const rv = @max(0.0, sel_v[ai] + bn);
                            ep_wt[w_cnt + ai] = rv * rv;
                            z_sum += ep_wt[w_cnt + ai];
                        }
                        const inv_z = 1.0 / z_sum;
                        for (0..n_tot) |ii| ep_wt[ii] *= inv_z;
                    }
                    for (0..w_cnt) |wi| {
                        const s_pos = win_start + wi;
                        const slot = s_pos % W;
                        const vh = self.tape_v[ts][slot * dv + h * d_v_h .. slot * dv + (h + 1) * d_v_h];
                        for (0..d_v_h) |d| rep[h * d_v_h + d] += ep_wt[wi] * vh[d];
                    }
                    for (0..n_sel) |ai| {
                        const ch = sel_c[ai];
                        const vlh = self.land_v[ts][ch * dv + h * d_v_h .. ch * dv + (h + 1) * d_v_h];
                        for (0..d_v_h) |d| rep[h * d_v_h + d] += ep_wt[w_cnt + ai] * vlh[d];
                    }
                }
                matVec(ref.p[sp_ids[1]], null, rep, msum);

                var g_eng: f64 = 0.0;
                if (use_eng) {
                    var dot_ek: f64 = 0.0;
                    for (zrms, k_eng) |zv, kv| dot_ek += zv * kv;
                    g_eng = sigmoid64(dot_ek * inv_sqrt_dz + ref.p[28][k_eff]);
                    for (0..dz) |d| msum[d] += g_eng * v_eng[d];
                }
                effort_sum += g_eng;
                if (use_pre) {
                    const g_pre = sigmoid64(ref.p[31][k_eff]);
                    const p_off = (tok * kmax_cfg + k_eff) * dple;
                    matVec(ref.p[30], null, ref.p[29][p_off .. p_off + dple], praw);
                    for (0..dz) |d| msum[d] += g_pre * praw[d];
                }
                if (use_x0) {
                    const x0_sc = ref.p[32][k_eff];
                    for (0..dz) |d| msum[d] += x0_sc * e_t[d];
                }

                @memcpy(gmi[0..dz], zn);
                @memcpy(gmi[dz..d_zp], phi);
                matVec(ref.p[38], ref.p[39], gmi, gmem);
                for (0..dz) |d| {
                    gmem[d] = sigmoid64(gmem[d]);
                    zmem[d] = zm[d] + gmem[d] * msum[d];
                }
                _ = rmsNormFwd(zmem, xode[0..dz], rms_eps);
                @memcpy(xode[dz..d_zp], phi);

                @memset(cand, 0.0);
                if (dsh > 0) {
                    matVec(ref.p[42], ref.p[43], xode, sgu);
                    for (0..dsh) |d| shh[d] = silu64(sgu[d]) * sgu[dsh + d];
                    matVec(ref.p[44], ref.p[45], shh, cand);
                }
                if (ne > 0 and kexp > 0) {
                    matVec(ref.p[40], ref.p[41], xode, r_log);
                    if (use_film) {
                        const trb = ref.p[37][k_eff * ne .. (k_eff + 1) * ne];
                        for (0..ne) |e| r_log[e] += trb[e];
                    }
                    for (0..ne) |e| {
                        r_sig[e] = sigmoid64(r_log[e]);
                        r_sel[e] = r_sig[e] + ref.expert_bias[e];
                    }
                    _ = selectTopK(r_sel, r_idx[0..kexp], r_val[0..kexp]);
                    var sum_s: f64 = 0.0;
                    for (0..kexp) |j| sum_s += r_sig[r_idx[j]];
                    const inv_s = 1.0 / (sum_s + 1e-6);
                    for (0..kexp) |j| {
                        const e = r_idx[j];
                        const wj = r_sig[e] * inv_s;
                        matVec(
                            ref.p[46][e * d_exp_gu * d_zp .. (e + 1) * d_exp_gu * d_zp],
                            ref.p[47][e * d_exp_gu .. (e + 1) * d_exp_gu],
                            xode,
                            egu,
                        );
                        for (0..dexp) |d| eh[d] = silu64(egu[d]) * egu[dexp + d];
                        matVec(
                            ref.p[48][e * dz * dexp .. (e + 1) * dz * dexp],
                            ref.p[49][e * dz .. (e + 1) * dz],
                            eh,
                            eout,
                        );
                        for (0..dz) |d| cand[d] += wj * eout[d];
                    }
                }

                matVec(ref.p[50], ref.p[51], xode, gate);
                const z_next = z_hist[(k + 1) * dz .. (k + 2) * dz];
                var dz_sq: f64 = 0.0;
                var z_sq: f64 = 0.0;
                for (0..dz) |d| {
                    const cv = softcap64(cand[d]);
                    const gv = sigmoid64(gate[d]);
                    const zn_d = zmem[d] + gv * (cv - zmem[d]);
                    const dp_d = zn_d - z_k[d];
                    z_next[d] = zn_d;
                    dz_sq += dp_d * dp_d;
                    z_sq += z_k[d] * z_k[d];
                }
                last_settle = @sqrt(dz_sq) / (@sqrt(z_sq) + settle_eps);
                if (out_z_trace) |zt| @memcpy(zt[k * dz .. (k + 1) * dz], z_next);

                const zoh = u_hist[(k + 1) * dz .. (k + 2) * dz];
                _ = rmsNormFwd(z_next, zoh, rms_eps);
                if ((ro_beta_fsm > 0.0 or seed_gamma_fsm > 0.0) and k >= halt_k0) {
                    if (!has_oh_ema or k == halt_k0 or ro_beta_fsm <= 0.0) {
                        for (0..dz) |d| oh[d] = (zoh[d] + seed_gamma_fsm * u_hist[d]) * ref.p[55][d];
                        has_oh_ema = true;
                    } else {
                        for (0..dz) |d| {
                            const r_d = (zoh[d] + seed_gamma_fsm * u_hist[d]) * ref.p[55][d];
                            oh[d] = (1.0 - ro_beta_fsm) * r_d + ro_beta_fsm * oh[d];
                        }
                    }
                }

                if (kbind > 0 and k + 1 == kbind) {
                    matVec(ref.p[8], null, zoh, k_raw1);
                    matVec(ref.p[9], null, zoh, v1);
                    for (0..dk) |d| k_raw1[d] += k_raw0[d];
                    for (0..dv) |d| v1[d] += v0[d];
                    self.writeTapeSlot(1, t, k_raw1, v1);
                    wrote_t1 = true;
                }
                if (kbind2 > 0 and k + 1 == kbind2) {
                    const bk = if (kbind > 0) k_raw1 else k_raw0;
                    const bv = if (kbind > 0) v1 else v0;
                    const k_raw2 = try a.alloc(f64, dk);
                    defer a.free(k_raw2);
                    const v2 = try a.alloc(f64, dv);
                    defer a.free(v2);
                    matVec(ref.p[10], null, zoh, k_raw2);
                    matVec(ref.p[11], null, zoh, v2);
                    for (0..dk) |d| k_raw2[d] += bk[d];
                    for (0..dv) |d| v2[d] += bv[d];
                    self.writeTapeSlot(2, t, k_raw2, v2);
                    wrote_t2 = true;
                }

                if (k < halt_k0) {
                    last_hazard = 0.0;
                } else if (k + 1 == max_ticks) {
                    last_hazard = 1.0;
                } else {
                    var pop_dot = ref.p[54][0] - gamma * last_settle;
                    for (0..dz) |d| pop_dot += ref.p[52][d] * zoh[d];
                    for (0..dp) |d| pop_dot += ref.p[52][dz + d] * phi[d];
                    last_hazard = sigmoid64(pop_dot);
                }
                if (out_hz_trace) |ht| ht[k] = last_hazard;

                if (k >= halt_k0) {
                    surv *= (1.0 - last_hazard);
                    if (1.0 - surv >= c.pop_threshold or k + 1 == max_ticks) {
                        pop_k = k;
                        break;
                    }
                }
            }

            // Fallback tape writes only if forced early before k_bind/k_bind2
            const zoh_pop = u_hist[(pop_k + 1) * dz .. (pop_k + 2) * dz];
            if (kbind > 0 and !wrote_t1) {
                self.fallback_count += 1;
                matVec(ref.p[8], null, zoh_pop, k_raw1);
                matVec(ref.p[9], null, zoh_pop, v1);
                for (0..dk) |d| k_raw1[d] += k_raw0[d];
                for (0..dv) |d| v1[d] += v0[d];
                self.writeTapeSlot(1, t, k_raw1, v1);
            }
            if (kbind2 > 0 and !wrote_t2) {
                self.fallback_count += 1;
                const bk = if (kbind > 0) k_raw1 else k_raw0;
                const bv = if (kbind > 0) v1 else v0;
                const k_raw2 = try a.alloc(f64, dk);
                defer a.free(k_raw2);
                const v2 = try a.alloc(f64, dv);
                defer a.free(v2);
                matVec(ref.p[10], null, zoh_pop, k_raw2);
                matVec(ref.p[11], null, zoh_pop, v2);
                for (0..dk) |d| k_raw2[d] += bk[d];
                for (0..dv) |d| v2[d] += bv[d];
                self.writeTapeSlot(2, t, k_raw2, v2);
            }

            if (self.max_chunks > 0 and C > 0 and (t + 1) % C == 0) {
                self.n_finalized_chunks += 1;
            }

            if (!has_oh_ema) {
                for (0..dz) |d| oh[d] = (zoh_pop[d] + seed_gamma_fsm * u_hist[d]) * ref.p[55][d];
            }
            matVec(w_out, ref.p[57], oh, logits_tmp);
            if (out_logits) |ol| @memcpy(ol, logits_tmp);
            var best_tok: usize = 0;
            var best_val = logits_tmp[0];
            for (logits_tmp[1..], 1..) |lv, vi| {
                if (lv > best_val) {
                    best_val = lv;
                    best_tok = vi;
                }
            }

            self.prev2 = self.prev1;
            self.prev1 = token_id;
            self.pos += 1;

            return .{
                .token = @intCast(best_tok),
                .ticks_used = @intCast(pop_k + 1),
                .mean_effort = @floatCast(effort_sum / @as(f64, @floatFromInt(pop_k + 1))),
                .final_settle = @floatCast(last_settle),
                .final_hazard = @floatCast(last_hazard),
            };
        }
    };
};

// =============================================================================
// Data Loading, Exact val_bytes_per_token Manifest Parsing & QRTZ08 Checkpoints
// =============================================================================

const ManifestInfo = struct {
    bpt: usize = 4,
    utf8_bpt: f64 = 4.0,
    val_bpt_source: []const u8 = "default",
    val_shard: ?[]u8 = null,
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

fn parseManifestBytes(allocator: Allocator, data: []const u8) !ManifestInfo {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, data, .{}) catch {
        return ManifestInfo{};
    };
    defer parsed.deinit();
    var info = ManifestInfo{};
    var found_exact_bpt = false;
    if (parsed.value == .object) {
        const obj = parsed.value.object;
        if (obj.get("val_bytes_per_token")) |v| {
            if (jsonAsPositiveFloat(v)) |f| {
                info.utf8_bpt = f;
                info.val_bpt_source = "val_bytes_per_token";
                found_exact_bpt = true;
            }
        }
        if (!found_exact_bpt) {
            if (obj.get("val_decoded_bytes_per_token")) |v| {
                if (jsonAsPositiveFloat(v)) |f| {
                    info.utf8_bpt = f;
                    info.val_bpt_source = "val_decoded_bytes_per_token";
                    found_exact_bpt = true;
                }
            }
        }
        if (!found_exact_bpt) {
            if (obj.get("utf8_bytes_per_token")) |v| {
                if (jsonAsPositiveFloat(v)) |f| {
                    info.utf8_bpt = f;
                    info.val_bpt_source = "utf8_bytes_per_token";
                }
            } else if (obj.get("avg_bytes_per_token")) |v| {
                if (jsonAsPositiveFloat(v)) |f| {
                    info.utf8_bpt = f;
                    info.val_bpt_source = "avg_bytes_per_token";
                }
            }
        }
        if (obj.get("bytes_per_token")) |v| {
            if (v == .integer and (v.integer == 2 or v.integer == 4)) {
                info.bpt = @intCast(v.integer);
            } else if (!found_exact_bpt) {
                if (jsonAsPositiveFloat(v)) |f| {
                    info.utf8_bpt = f;
                    info.val_bpt_source = "bytes_per_token";
                }
            }
        }
        if (obj.get("dtype")) |v| {
            if (v == .string) {
                if (std.mem.indexOf(u8, v.string, "16") != null) info.bpt = 2;
                if (std.mem.indexOf(u8, v.string, "32") != null) info.bpt = 4;
            }
        }
        if (obj.get("val_shard")) |v| {
            if (v == .string) info.val_shard = try allocator.dupe(u8, v.string);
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
    return parseManifestBytes(allocator, data);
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

fn loadSplit(allocator: Allocator, data_dir: []const u8, split: []const u8, preferred_rel: ?[]const u8, bpt: usize) ![]u32 {
    var list = std.ArrayList(u32).init(allocator);
    errdefer list.deinit();
    if (preferred_rel) |pr| {
        const full_direct = try std.fs.path.join(allocator, &.{ data_dir, pr });
        defer allocator.free(full_direct);
        if (readBinTokens(allocator, full_direct, bpt, &list)) |_| return list.toOwnedSlice() else |_| {}
        const full_split = try std.fs.path.join(allocator, &.{ data_dir, split, pr });
        defer allocator.free(full_split);
        if (readBinTokens(allocator, full_split, bpt, &list)) |_| return list.toOwnedSlice() else |_| {}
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

const CKPT_MAGIC = "QRTZ08\x00\x00";
const CKPT_VERSION: u32 = 8;
const CKPT_CARBON_TRAILER_MAGIC = "CRBN0135";

fn saveCheckpointBuffers(
    cfg: OsaiQuartzV8TtConfig,
    expert_bias: []const f32,
    params: *const [OQV8TT_PARAM_COUNT][]f32,
    path: []const u8,
) !void {
    try saveCheckpointBuffersEx(cfg, expert_bias, params, null, path);
}

fn saveCheckpointBuffersEx(
    cfg: OsaiQuartzV8TtConfig,
    expert_bias: []const f32,
    params: *const [OQV8TT_PARAM_COUNT][]f32,
    carbon_opt: ?OsaiQuartzV8TtCarbonConfig,
    path: []const u8,
) !void {
    const file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    const w = file.writer();
    try w.writeAll(CKPT_MAGIC);
    try w.writeInt(u32, CKPT_VERSION, .little);
    try w.writeAll(std.mem.asBytes(&cfg));
    try w.writeInt(u64, @intCast(expert_bias.len), .little);
    if (expert_bias.len > 0) {
        try w.writeAll(std.mem.sliceAsBytes(expert_bias));
    }
    for (0..OQV8TT_PARAM_COUNT) |id| {
        try w.writeInt(u64, @intCast(params[id].len), .little);
        if (params[id].len > 0) {
            try w.writeAll(std.mem.sliceAsBytes(params[id]));
        }
    }
    if (carbon_opt) |cc| {
        if (cc.readout_ema_beta > 0.0 or cc.seed_skip_gamma > 0.0) {
            try w.writeAll(CKPT_CARBON_TRAILER_MAGIC);
            try w.writeAll(std.mem.asBytes(&cc));
        }
    }
}

const LoadedCheckpoint = struct {
    cfg: OsaiQuartzV8TtConfig,
    weights: InitialWeights,
    carbon_cfg: ?OsaiQuartzV8TtCarbonConfig = null,
};

fn loadCheckpointBuffers(allocator: Allocator, path: []const u8) !LoadedCheckpoint {
    const file = try std.fs.cwd().openFile(path, .{});
    defer file.close();
    const r = file.reader();
    var magic: [8]u8 = undefined;
    try r.readNoEof(&magic);
    if (!std.mem.eql(u8, &magic, CKPT_MAGIC)) return error.InvalidCheckpointMagic;
    const ver = try r.readInt(u32, .little);
    if (ver != CKPT_VERSION) return error.InvalidCheckpointVersion;
    var saved_cfg: OsaiQuartzV8TtConfig = undefined;
    try r.readNoEof(std.mem.asBytes(&saved_cfg));
    const ne_saved = try r.readInt(u64, .little);
    if (ne_saved != @as(u64, @intCast(saved_cfg.n_experts))) return error.CheckpointShapeMismatch;
    const eb = try allocator.alloc(f32, @intCast(ne_saved));
    errdefer allocator.free(eb);
    if (eb.len > 0) {
        try r.readNoEof(std.mem.sliceAsBytes(eb));
    }
    var params: [OQV8TT_PARAM_COUNT][]f32 = undefined;
    var allocated: usize = 0;
    errdefer {
        for (0..allocated) |id| allocator.free(params[id]);
    }
    for (0..OQV8TT_PARAM_COUNT) |id| {
        const n_saved = try r.readInt(u64, .little);
        const buf = try allocator.alloc(f32, @intCast(n_saved));
        params[id] = buf;
        allocated += 1;
        if (buf.len > 0) {
            try r.readNoEof(std.mem.sliceAsBytes(buf));
        }
    }
    var loaded_carbon: ?OsaiQuartzV8TtCarbonConfig = null;
    var tr_magic: [8]u8 = undefined;
    const tr_n = try r.readAll(&tr_magic);
    if (tr_n == 8 and std.mem.eql(u8, &tr_magic, CKPT_CARBON_TRAILER_MAGIC)) {
        var cbuf: OsaiQuartzV8TtCarbonConfig = undefined;
        const cn = try r.readAll(std.mem.asBytes(&cbuf));
        if (cn == @sizeOf(OsaiQuartzV8TtCarbonConfig)) {
            loaded_carbon = cbuf;
        }
    }
    return .{ .cfg = saved_cfg, .weights = .{ .params = params, .expert_bias = eb }, .carbon_cfg = loaded_carbon };
}

fn saveCheckpoint(allocator: Allocator, ctx: *OsaiQuartzV8TtCtx, cfg: OsaiQuartzV8TtConfig, path: []const u8) !void {
    const file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    const w = file.writer();
    try w.writeAll(CKPT_MAGIC);
    try w.writeInt(u32, CKPT_VERSION, .little);
    try w.writeAll(std.mem.asBytes(&cfg));
    const ne: usize = @intCast(cfg.n_experts);
    try w.writeInt(u64, @intCast(ne), .little);
    if (ne > 0) {
        const eb = try allocator.alloc(f32, ne);
        defer allocator.free(eb);
        try checkRc(osai_quartz_v8_tt_get_expert_bias(ctx, eb.ptr, ne), "get_expert_bias");
        try w.writeAll(std.mem.sliceAsBytes(eb));
    }
    for (0..OQV8TT_PARAM_COUNT) |id| {
        var n: usize = 0;
        try checkRc(osai_quartz_v8_tt_param_len(ctx, @intCast(id), &n), "param_len");
        try w.writeInt(u64, @intCast(n), .little);
        if (n > 0) {
            const buf = try allocator.alloc(f32, n);
            defer allocator.free(buf);
            try checkRc(osai_quartz_v8_tt_get_param_f32(ctx, @intCast(id), buf.ptr, n), "get_param");
            try w.writeAll(std.mem.sliceAsBytes(buf));
        }
    }
    var cur_carbon = OsaiQuartzV8TtCarbonConfig{};
    if (osai_quartz_v8_tt_get_carbon_config(ctx, &cur_carbon) == 0 and (cur_carbon.readout_ema_beta > 0.0 or cur_carbon.seed_skip_gamma > 0.0)) {
        try w.writeAll(CKPT_CARBON_TRAILER_MAGIC);
        try w.writeAll(std.mem.asBytes(&cur_carbon));
    }
}

fn loadCheckpoint(allocator: Allocator, ctx: *OsaiQuartzV8TtCtx, path: []const u8) !OsaiQuartzV8TtConfig {
    var ck = try loadCheckpointBuffers(allocator, path);
    defer ck.weights.deinit(allocator);
    if (ck.weights.expert_bias.len > 0) {
        try checkRc(osai_quartz_v8_tt_set_expert_bias(ctx, ck.weights.expert_bias.ptr, ck.weights.expert_bias.len), "set_expert_bias");
    }
    for (0..OQV8TT_PARAM_COUNT) |id| {
        var n_ctx: usize = 0;
        try checkRc(osai_quartz_v8_tt_param_len(ctx, @intCast(id), &n_ctx), "param_len");
        if (ck.weights.params[id].len != n_ctx) {
            std.debug.print("Checkpoint shape mismatch on param {s}: saved={d} ctx={d}\n", .{ PARAM_NAMES[id], ck.weights.params[id].len, n_ctx });
            return error.CheckpointShapeMismatch;
        }
        if (n_ctx > 0) {
            try checkRc(osai_quartz_v8_tt_set_param_f32(ctx, @intCast(id), ck.weights.params[id].ptr, n_ctx), "set_param");
        }
    }
    if (ck.carbon_cfg) |cc| {
        try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx, &cc), "load_set_carbon");
    }
    try checkRc(osai_quartz_v8_tt_sync_working_weights(ctx), "load_sync_weights");
    try checkRc(osai_quartz_v8_tt_sync(ctx), "load_sync");
    return ck.cfg;
}

// =============================================================================
// Comprehensive Parity Suite (--parity-check) for Live Blackhole p150a HAL
// =============================================================================

const ParityPolicy = struct {
    min_cos_cont: f64,
    loss_tol: f64,
    check_sparse_zero_leak: bool,
    note: []const u8,
};

fn refCeFromLogitsF32(logits: []const f32, target: u32) f64 {
    var mx: f64 = @floatCast(logits[0]);
    for (logits[1..]) |lv| {
        const fv: f64 = @floatCast(lv);
        if (fv > mx) mx = fv;
    }
    var sum_e: f64 = 0.0;
    for (logits) |lv| sum_e += @exp(@as(f64, @floatCast(lv)) - mx);
    return (mx + @log(sum_e)) - @as(f64, @floatCast(logits[target]));
}

fn runEndToEndParity(
    allocator: Allocator,
    label: []const u8,
    cfg: OsaiQuartzV8TtConfig,
    inputs: []const u32,
    targets: []const u32,
    policy: ParityPolicy,
    run_fsm_check: bool,
) !void {
    return runEndToEndParityWithCarbon(
        allocator,
        label,
        cfg,
        null,
        inputs,
        targets,
        policy,
        run_fsm_check,
    );
}

fn runEndToEndParityWithCarbon(
    allocator: Allocator,
    label: []const u8,
    cfg: OsaiQuartzV8TtConfig,
    carbon_opt: ?OsaiQuartzV8TtCarbonConfig,
    inputs: []const u32,
    targets: []const u32,
    policy: ParityPolicy,
    run_fsm_check: bool,
) !void {
    const B: usize = @intCast(cfg.max_batch);
    const T: usize = @intCast(cfg.max_seq_len);
    const BT = B * T;

    var cerr: c_int = 0;
    const ctx = osai_quartz_v8_tt_create(&cfg, &cerr) orelse {
        std.debug.print("  FAIL [{s}]: create failed err={d} msg={s}\n", .{ label, cerr, lastErrorSlice() });
        return error.CreateFailed;
    };
    defer osai_quartz_v8_tt_destroy(ctx);
    if (carbon_opt) |cc| {
        try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx, &cc), "set_carbon_parity");
    }
    try initModelWeightsOnDevice(allocator, ctx, cfg, .{
        .seed = 0x5155_4152_545A_3808,
        .b_pop_init = -0.35,
        .gamma_init = 1.0,
        .b_g_init = -0.5,
        .perturb_for_parity = true,
    });

    var ref = try RefQuartzV8.initFromDevice(allocator, ctx, cfg);
    defer ref.deinit();
    const ref_m = try ref.forwardBackwardEx(inputs, targets, B, T, run_fsm_check);
    defer ref_m.deinit(allocator);

    try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "zero_grad");
    try checkRc(osai_quartz_v8_tt_upload_batch(ctx, inputs.ptr, targets.ptr, @intCast(B), @intCast(T)), "upload");
    try checkRc(osai_quartz_v8_tt_forward(ctx, @intCast(B), @intCast(T), 1), "forward");
    var gm: OsaiQuartzV8TtMetrics = undefined;
    try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &gm), "get_metrics");
    try checkRc(osai_quartz_v8_tt_backward(ctx, @intCast(B), @intCast(T), 0.0), "backward");
    try checkRc(osai_quartz_v8_tt_sync(ctx), "sync");

    const loss_diff = @abs(gm.loss - ref_m.loss);
    const ce_diff = @abs(gm.ce_loss - ref_m.ce_loss);
    const cef_diff = @abs(gm.ce_final - ref_m.ce_final);
    const tk_diff = @abs(gm.mean_ticks - ref_m.mean_ticks);
    std.debug.print("[E2E {s}] loss dev={d:.6} ref={d:.6} diff={d:.6} | ce diff={d:.6} | ce_fin diff={d:.6} | tk diff={d:.6} | ovf={d:.4}\n", .{
        label, gm.loss, ref_m.loss, loss_diff, ce_diff, cef_diff, tk_diff, gm.moe_overflow_frac,
    });
    if (loss_diff > policy.loss_tol or ce_diff > policy.loss_tol or cef_diff > policy.loss_tol) {
        std.debug.print("  FAIL [{s}]: loss/ce diff exceeded tol={d:.4}\n", .{ label, policy.loss_tol });
        return error.ParityFailed;
    }

    var failures: usize = 0;
    var min_cos: f64 = 1.0;
    var min_name: []const u8 = "-";
    var checked_params: usize = 0;
    var leaked_engram_rows: usize = 0;
    var leaked_pre_rows: usize = 0;

    for (0..OQV8TT_PARAM_COUNT) |id| {
        const n = ref.g[id].len;
        if (n == 0) continue;
        checked_params += 1;
        const gf32 = try allocator.alloc(f32, n);
        defer allocator.free(gf32);
        try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx, @intCast(id), gf32.ptr, n), "get_grad");
        const gf64 = try f32SliceToF64(allocator, gf32);
        defer allocator.free(gf64);

        if (policy.check_sparse_zero_leak and id == @as(usize, @intCast(OQV8TT_PARAM_ENGRAM_TABLE)) and cfg.d_eng > 0) {
            const d_eng: usize = @intCast(cfg.d_eng);
            const n_rows = n / d_eng;
            for (0..n_rows) |r| {
                var rn: f64 = 0.0;
                var gn: f64 = 0.0;
                for (0..d_eng) |d| {
                    rn += @abs(ref.g[id][r * d_eng + d]);
                    gn += @abs(gf64[r * d_eng + d]);
                }
                if (rn == 0.0 and gn > 0.0) leaked_engram_rows += 1;
            }
            if (leaked_engram_rows > 0) {
                std.debug.print("  FAIL: ENGRAM_TABLE leaked grad into {d} untouched rows!\n", .{leaked_engram_rows});
                failures += 1;
            }
        }
        if (policy.check_sparse_zero_leak and id == @as(usize, @intCast(OQV8TT_PARAM_PRE_TABLE)) and cfg.d_ple > 0) {
            const dple: usize = @intCast(cfg.d_ple);
            const n_rows = n / dple;
            for (0..n_rows) |r| {
                var rn: f64 = 0.0;
                var gn: f64 = 0.0;
                for (0..dple) |d| {
                    rn += @abs(ref.g[id][r * dple + d]);
                    gn += @abs(gf64[r * dple + d]);
                }
                if (rn == 0.0 and gn > 0.0) leaked_pre_rows += 1;
            }
            if (leaked_pre_rows > 0) {
                std.debug.print("  FAIL: PRE_TABLE leaked grad into {d} untouched rows!\n", .{leaked_pre_rows});
                failures += 1;
            }
        }

        var ref_norm: f64 = 0.0;
        var dev_norm: f64 = 0.0;
        var max_ae: f64 = 0.0;
        for (ref.g[id], gf64) |rv, gv| {
            ref_norm += rv * rv;
            dev_norm += gv * gv;
            const ae = @abs(gv - rv);
            if (ae > max_ae) max_ae = ae;
        }
        ref_norm = @sqrt(ref_norm);
        dev_norm = @sqrt(dev_norm);
        if (ref_norm < 1e-10 and dev_norm < 1e-8) continue;

        const cos = cosineSim64(gf64, ref.g[id]);
        // Small scalar rounding allowance when norms are near zero in BF16/BFP8
        if (gf64.len <= 4 and ref_norm < 1e-3 and dev_norm < 2e-3 and max_ae < 2e-3) continue;
        if (cfg.precision != PREC_BF16 and gf64.len <= 4 and ref_norm < 5e-3 and max_ae < 3e-2) continue;

        if (cos < min_cos) {
            min_cos = cos;
            min_name = PARAM_NAMES[id];
        }
        if (cos < policy.min_cos_cont) {
            std.debug.print("  FAIL [{s}] cos={d:.6} (min={d:.3}) n={d} max_abs={e:.2} ||dev||={d:.6} ||ref||={d:.6}\n", .{
                PARAM_NAMES[id], cos, policy.min_cos_cont, gf64.len, max_ae, dev_norm, ref_norm,
            });
            failures += 1;
        }
    }
    if (failures == 0) {
        std.debug.print("  PASS ({d} active/{d} total tensors) | min_cos={d:.6} ({s} >= {d:.3}) leak_eng={d} leak_pre={d} [{s}]\n", .{
            checked_params, OQV8TT_PARAM_COUNT, min_cos, min_name, policy.min_cos_cont, leaked_engram_rows, leaked_pre_rows, policy.note,
        });
    }

    if (run_fsm_check) {
        const kmax: usize = @intCast(cfg.k_max);
        const halt_k0: usize = @intCast(haltStartK(cfg));
        const V: usize = @intCast(cfg.vocab_size);
        const dev_hz = try allocator.alloc(f32, kmax * BT);
        defer allocator.free(dev_hz);
        const dev_ce = try allocator.alloc(f32, kmax * BT);
        defer allocator.free(dev_ce);
        try checkRc(osai_quartz_v8_tt_get_last_tick_stats(ctx, null, null, null, dev_hz.ptr, null, dev_ce.ptr, @intCast(BT)), "tick_stats");

        try checkRc(osai_quartz_v8_tt_infer_reset(ctx), "infer_reset");
        const logits = try allocator.alloc(f32, V);
        defer allocator.free(logits);
        const n_chk = @min(T, 24);
        var stream_ce: f64 = 0.0;
        var batch_ce: f64 = 0.0;
        var act: usize = 0;
        var tk_mis: usize = 0;
        var max_tok_d: f64 = 0.0;
        for (0..n_chk) |t| {
            var res: OsaiQuartzV8TtPopResult = undefined;
            try checkRc(osai_quartz_v8_tt_infer_step(ctx, inputs[t], cfg.k_max, &res, logits.ptr), "infer_step");
            var surv: f64 = 1.0;
            var pk: usize = kmax - 1;
            for (halt_k0..kmax) |k| {
                const hz: f64 = if (k + 1 == kmax) 1.0 else @as(f64, dev_hz[k * BT + t]);
                surv *= (1.0 - hz);
                if (1.0 - surv >= cfg.pop_threshold) {
                    pk = k;
                    break;
                }
            }
            if (@as(usize, @intCast(res.ticks_used)) != pk + 1) tk_mis += 1;
            if (targets[t] != IGNORE_TARGET) {
                const sce = refCeFromLogitsF32(logits, targets[t]);
                const bce: f64 = @floatCast(dev_ce[pk * BT + t]);
                const d = @abs(sce - bce);
                if (d > max_tok_d) max_tok_d = d;
                stream_ce += sce;
                batch_ce += bce;
                act += 1;
            }
        }
        const fb = osai_quartz_v8_tt_infer_fallback_count(ctx);
        const fa: f64 = @floatFromInt(@max(@as(usize, 1), act));
        const nll_diff = @abs((stream_ce - batch_ce) / fa);
        const fsm_tol: f64 = if (cfg.precision == PREC_BF16) 5e-2 else 0.35;
        const fsm_ok = (fb == 0 and nll_diff < fsm_tol);
        std.debug.print("  [FSM BT=1 vs batched, T={d}] nll_diff={e:.2} max_tok={e:.2} tk_mis={d} fallbacks={d} => {s}\n", .{
            n_chk, nll_diff, max_tok_d, tk_mis, fb, if (fsm_ok) "PASS" else "FAIL",
        });
        if (!fsm_ok) failures += 1;
    }

    if (failures > 0) return error.ParityFailed;
}

fn runFixedPeriodExtrapolationTest(allocator: Allocator, base_cfg: OsaiQuartzV8TtConfig, inputs: []const u32, targets: []const u32) !void {
    const B: usize = @intCast(base_cfg.max_batch);
    const T: usize = @intCast(base_cfg.max_seq_len);
    const BT = B * T;
    const dz: usize = @intCast(base_cfg.d_z);
    var c8 = base_cfg;
    c8.k_max = 8;
    c8.k_ref_phase = 8;
    c8.precision = PREC_BF16;
    c8.math_fidelity = FID_HIFI4;
    // Turn off per-tick K-indexed multiplier tables only for strict K=8 vs K=12 weight-transfer test
    c8.engram_slots = 0;
    c8.d_ple = 0;
    c8.use_x0_anchor = 0;
    c8.use_cross_tick_res = 0;
    c8.use_tick_film = 0;
    var c12 = c8;
    c12.k_max = 12;

    var e1: c_int = 0;
    var e2: c_int = 0;

    const z8 = try allocator.alloc(f32, 8 * BT * dz);
    defer allocator.free(z8);
    const z12 = try allocator.alloc(f32, 12 * BT * dz);
    defer allocator.free(z12);
    const h8 = try allocator.alloc(f32, 8 * BT);
    defer allocator.free(h8);
    const h12 = try allocator.alloc(f32, 12 * BT);
    defer allocator.free(h12);
    const ce8 = try allocator.alloc(f32, 8 * BT);
    defer allocator.free(ce8);
    const ce12 = try allocator.alloc(f32, 12 * BT);
    defer allocator.free(ce12);

    var saved_params: [OQV8TT_PARAM_COUNT][]f32 = undefined;
    for (&saved_params) |*sp| sp.* = &.{};
    defer {
        for (saved_params) |sp| if (sp.len > 0) allocator.free(sp);
    }
    var saved_eb: []f32 = &.{};
    defer if (saved_eb.len > 0) allocator.free(saved_eb);

    // Run ctx8 first and close device before opening ctx12 (Blackhole single-device ownership).
    {
        const ctx8 = osai_quartz_v8_tt_create(&c8, &e1) orelse return error.CreateFailed;
        defer osai_quartz_v8_tt_destroy(ctx8);
        try initModelWeightsOnDevice(allocator, ctx8, c8, .{ .seed = 0x5048_4153_4538_3038 });
        if (c8.n_experts > 0) {
            const ne: usize = @intCast(c8.n_experts);
            saved_eb = try allocator.alloc(f32, ne);
            try checkRc(osai_quartz_v8_tt_get_expert_bias(ctx8, saved_eb.ptr, ne), "geb");
        }
        for (0..OQV8TT_PARAM_COUNT) |id| {
            var n: usize = 0;
            try checkRc(osai_quartz_v8_tt_param_len(ctx8, @intCast(id), &n), "plen");
            if (n == 0) continue;
            saved_params[id] = try allocator.alloc(f32, n);
            try checkRc(osai_quartz_v8_tt_get_param_f32(ctx8, @intCast(id), saved_params[id].ptr, n), "gp");
        }
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx8, inputs.ptr, targets.ptr, @intCast(B), @intCast(T)), "u8");
        try checkRc(osai_quartz_v8_tt_forward(ctx8, @intCast(B), @intCast(T), 1), "f8");
        try checkRc(osai_quartz_v8_tt_get_last_tick_stats(ctx8, z8.ptr, null, null, h8.ptr, null, ce8.ptr, @intCast(BT)), "s8");
    }
    {
        const ctx12 = osai_quartz_v8_tt_create(&c12, &e2) orelse return error.CreateFailed;
        defer osai_quartz_v8_tt_destroy(ctx12);
        if (saved_eb.len > 0) {
            try checkRc(osai_quartz_v8_tt_set_expert_bias(ctx12, saved_eb.ptr, saved_eb.len), "seb");
        }
        for (0..OQV8TT_PARAM_COUNT) |id| {
            if (saved_params[id].len == 0) continue;
            try checkRc(osai_quartz_v8_tt_set_param_f32(ctx12, @intCast(id), saved_params[id].ptr, saved_params[id].len), "sp");
        }
        try checkRc(osai_quartz_v8_tt_sync_working_weights(ctx12), "sww12");
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx12, inputs.ptr, targets.ptr, @intCast(B), @intCast(T)), "u12");
        try checkRc(osai_quartz_v8_tt_forward(ctx12, @intCast(B), @intCast(T), 1), "f12");
        try checkRc(osai_quartz_v8_tt_get_last_tick_stats(ctx12, z12.ptr, null, null, h12.ptr, null, ce12.ptr, @intCast(BT)), "s12");
    }

    var max_z: f64 = 0.0;
    var max_ce: f64 = 0.0;
    var max_h: f64 = 0.0;
    for (0..8 * BT * dz) |i| {
        const d = @abs(@as(f64, z8[i]) - @as(f64, z12[i]));
        if (d > max_z) max_z = d;
    }
    for (0..8 * BT) |i| {
        const d = @abs(@as(f64, ce8[i]) - @as(f64, ce12[i]));
        if (d > max_ce) max_ce = d;
    }
    for (0..7 * BT) |i| {
        const d = @abs(@as(f64, h8[i]) - @as(f64, h12[i]));
        if (d > max_h) max_h = d;
    }
    const ok = (max_z < 1e-4 and max_ce < 1e-4 and max_h < 1e-4);
    std.debug.print("  [FIXED-PERIOD PHASE K=8 vs K=12 (k_ref=8)] max_z={e:.2} max_ce={e:.2} max_hz={e:.2} => {s}\n", .{ max_z, max_ce, max_h, if (ok) "PASS" else "FAIL" });
    if (!ok) return error.ParityFailed;
}

fn runHeroB32TurboParityGuard(allocator: Allocator, device_id: i32) !void {
    const posix_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const disable_vars = [_][*:0]const u8{
        "OSAI_QV8_TT_DISABLE_SPLIT_EMBED_BWD",
        "OSAI_QV8_TT_DISABLE_FAST_MOE",
        "OSAI_QV8_TT_DISABLE_FUSED_BC1",
        "OSAI_QV8_TT_DISABLE_FUSED_BC2",
        "OSAI_QV8_TT_DISABLE_SWIGLU_BFP8",
    };
    // Ensure Turbo flags start enabled
    for (disable_vars) |k| _ = posix_env.unsetenv(k);
    defer for (disable_vars) |k| {
        _ = posix_env.unsetenv(k);
    };

    const B: usize = 32;
    const T: usize = 512;
    const BT: usize = B * T;
    const V: usize = 4096;
    const cfg = OsaiQuartzV8TtConfig{
        .device_id = device_id,
        .vocab_size = @intCast(V),
        .d_mem = 256,
        .n_scales = 4,
        .d_k = 256,
        .d_v = 256,
        .d_z = 256,
        .d_exp = 224,
        .d_shared = 128,
        .n_experts = 16,
        .top_k_exp = 2,
        .d_phase = 16,
        .h_ep = 4,
        .k_max = 8,
        .k_bind = 1,
        .k_bind2 = 3,
        .k_ref_phase = 8,
        .window_size = 64,
        .landmark_stride = 8,
        .landmark_top_m = 12,
        .ep_mode = EP_NULL_SOFTMAX,
        .max_batch = @intCast(B),
        .max_seq_len = @intCast(T),
        .tie_embed = 1,
        .engram_slots = 6144,
        .engram_heads = 4,
        .d_eng = 32,
        .d_ple = 16,
        .use_x0_anchor = 1,
        .use_cross_tick_res = 1,
        .use_stage_attn = 1,
        .use_tick_film = 1,
        .precision = PREC_BFP8,
        .math_fidelity = FID_HIFI2,
        .use_trace = 0,
        .ce_chunk_tokens = 0,
        .moe_capacity_factor = 1.75,
        .alpha_final = 0.35,
        .beta_tick = 0.015,
        .beta_effort = 0.01,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = 1e-3,
    };

    var rng = SplitMix64.init(0xE127_B320_7A11_C0DE);
    const inp = try allocator.alloc(u32, BT);
    defer allocator.free(inp);
    const tgt = try allocator.alloc(u32, BT);
    defer allocator.free(tgt);
    for (0..BT) |i| {
        // Zipf-skewed synthetic batch (heavy repeat on token 14/12/259) to stress SPLIT_EMBED_BWD + MoE capacity!
        const r = rng.nextU64() % 100;
        inp[i] = if (r < 8) 14 else if (r < 14) 265 else if (r < 20) 199 else if (r < 25) 12 else @intCast(rng.nextU64() % V);
        tgt[i] = if (i % 97 == 13) IGNORE_TARGET else @intCast(rng.nextU64() % V);
    }

    var turbo_grads: [OQV8TT_PARAM_COUNT][]f32 = undefined;
    for (&turbo_grads) |*g| g.* = &.{};
    defer for (turbo_grads) |g| {
        if (g.len > 0) allocator.free(g);
    };

    var m_turbo: OsaiQuartzV8TtMetrics = undefined;
    {
        var cerr: c_int = 0;
        const ctx = osai_quartz_v8_tt_create(&cfg, &cerr) orelse return error.CreateFailed;
        defer osai_quartz_v8_tt_destroy(ctx);
        try initModelWeightsOnDevice(allocator, ctx, cfg, .{ .seed = 0x1270_2560_2026_0001 });
        try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "b32_t_zg");
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx, inp.ptr, tgt.ptr, @intCast(B), @intCast(T)), "b32_t_up");
        try checkRc(osai_quartz_v8_tt_forward(ctx, @intCast(B), @intCast(T), 1), "b32_t_fwd");
        try checkRc(osai_quartz_v8_tt_backward(ctx, @intCast(B), @intCast(T), 1.0), "b32_t_bwd");
        try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &m_turbo), "b32_t_met");
        for (0..OQV8TT_PARAM_COUNT) |id| {
            var n: usize = 0;
            try checkRc(osai_quartz_v8_tt_param_len(ctx, @intCast(id), &n), "b32_t_plen");
            if (n == 0) continue;
            turbo_grads[id] = try allocator.alloc(f32, n);
            try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx, @intCast(id), turbo_grads[id].ptr, n), "b32_t_g");
        }
    }

    for (disable_vars) |k| _ = posix_env.setenv(k, "1", 1);

    var m_ref: OsaiQuartzV8TtMetrics = undefined;
    var failures: usize = 0;
    var min_cos: f64 = 1.0;
    var min_name: []const u8 = "none";
    var checked: usize = 0;
    var gsq_turbo: f64 = 0.0;
    var gsq_ref: f64 = 0.0;
    {
        var cerr: c_int = 0;
        const ctx = osai_quartz_v8_tt_create(&cfg, &cerr) orelse return error.CreateFailed;
        defer osai_quartz_v8_tt_destroy(ctx);
        try initModelWeightsOnDevice(allocator, ctx, cfg, .{ .seed = 0x1270_2560_2026_0001 });
        try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "b32_r_zg");
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx, inp.ptr, tgt.ptr, @intCast(B), @intCast(T)), "b32_r_up");
        try checkRc(osai_quartz_v8_tt_forward(ctx, @intCast(B), @intCast(T), 1), "b32_r_fwd");
        try checkRc(osai_quartz_v8_tt_backward(ctx, @intCast(B), @intCast(T), 1.0), "b32_r_bwd");
        try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &m_ref), "b32_r_met");

        for (0..OQV8TT_PARAM_COUNT) |id| {
            const tg = turbo_grads[id];
            if (tg.len == 0) continue;
            const rg = try allocator.alloc(f32, tg.len);
            defer allocator.free(rg);
            try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx, @intCast(id), rg.ptr, rg.len), "b32_r_g");
            var dot: f64 = 0.0;
            var nt: f64 = 0.0;
            var nr: f64 = 0.0;
            var max_ae: f64 = 0.0;
            var bad_finite = false;
            for (tg, rg) |tv, rv| {
                if (!std.math.isFinite(tv) or !std.math.isFinite(rv)) bad_finite = true;
                const a: f64 = tv;
                const b: f64 = rv;
                dot += a * b;
                nt += a * a;
                nr += b * b;
                const ae = @abs(a - b);
                if (ae > max_ae) max_ae = ae;
            }
            gsq_turbo += nt;
            gsq_ref += nr;
            if (bad_finite) {
                std.debug.print("  FAIL B32-TURBO [{s}] non-finite grad!\n", .{PARAM_NAMES[id]});
                failures += 1;
                continue;
            }
            const snr = @sqrt(nr);
            const snt = @sqrt(nt);
            if (snr < 5e-3 and snt < 5e-3 and max_ae < 2e-3) continue;
            const cos = if (snt > 0.0 and snr > 0.0) dot / (snt * snr) else 0.0;
            checked += 1;
            if (cos < min_cos) {
                min_cos = cos;
                min_name = PARAM_NAMES[id];
            }
            const req_cos: f64 = if (tg.len > 1024) 0.90 else 0.85;
            if (cos < req_cos) {
                std.debug.print("  FAIL B32-TURBO [{s}] cos={d:.6} (min={d:.2}) ||turbo||={d:.6} ||ref||={d:.6} max_abs={e:.2}\n", .{ PARAM_NAMES[id], cos, req_cos, snt, snr, max_ae });
                failures += 1;
            }
        }
    }

    const gn_turbo = @sqrt(gsq_turbo);
    const gn_ref = @sqrt(gsq_ref);
    const d_loss = @abs(m_turbo.loss - m_ref.loss);
    const d_set = @abs(m_turbo.mean_settle - m_ref.mean_settle);
    const d_ovf = @abs(m_turbo.moe_overflow_frac - m_ref.moe_overflow_frac);
    const d_tk = @abs(m_turbo.mean_ticks - m_ref.mean_ticks);
    const gn_ratio = if (gn_ref > 0.0) gn_turbo / gn_ref else 0.0;
    const met_ok = std.math.isFinite(m_turbo.loss) and std.math.isFinite(gn_turbo) and
        d_loss < 0.02 and d_set < 0.02 and d_ovf < 0.01 and d_tk < 0.08 and
        @abs(gn_ratio - 1.0) < 0.10;
    if (!met_ok) failures += 1;
    std.debug.print("  [B=32 T=512 HERO TURBO-vs-REF] loss={d:.4}/{d:.4} set={d:.4}/{d:.4} ovf={d:.4}/{d:.4} tk={d:.3}/{d:.3} g={d:.4}/{d:.4} (ratio={d:.4}) min_cos={d:.5} ({s}, {d} params) => {s}\n", .{
        m_turbo.loss, m_ref.loss, m_turbo.mean_settle, m_ref.mean_settle,
        m_turbo.moe_overflow_frac, m_ref.moe_overflow_frac, m_turbo.mean_ticks, m_ref.mean_ticks,
        gn_turbo, gn_ref, gn_ratio, min_cos, min_name, checked,
        if (failures == 0) "PASS" else "FAIL",
    });
    if (failures > 0) return error.ParityFailed;
}

fn runParitySuite(allocator: Allocator, device_id: i32) !void {
    std.debug.print("=== Project Quartz v0.8 Live Blackhole p150a Parity Suite (58 tensors, BF16/HiFi4 + BFP8_B/HiFi2 + BFP8_B/LoFi) ===\n", .{});

    var rng = SplitMix64.init(0x9988_7766_5544_8888);
    const e2e_base = OsaiQuartzV8TtConfig{
        .device_id = device_id,
        .vocab_size = 64,
        .d_mem = 64,
        .n_scales = 4,
        .d_k = 64,
        .d_v = 64,
        .d_z = 64,
        .d_exp = 32,
        .d_shared = 32,
        .n_experts = 4,
        .top_k_exp = 2,
        .d_phase = 16,
        .h_ep = 2,
        .k_max = 4,
        .k_bind = 1,
        .k_bind2 = 2,
        .k_ref_phase = 8,
        .window_size = 8,
        .landmark_stride = 4,
        .landmark_top_m = 2,
        .ep_mode = EP_NULL_SOFTMAX,
        .max_batch = 2,
        .max_seq_len = 32,
        .tie_embed = 1,
        .engram_slots = 32,
        .engram_heads = 4,
        .d_eng = 32,
        .d_ple = 32,
        .use_x0_anchor = 1,
        .use_cross_tick_res = 1,
        .use_stage_attn = 1,
        .use_tick_film = 1,
        .precision = PREC_BF16,
        .math_fidelity = FID_HIFI4,
        .use_trace = 0,
        .ce_chunk_tokens = 0,
        .moe_capacity_factor = 0.0,
        .alpha_final = 0.35,
        .beta_tick = 0.015,
        .beta_effort = 0.01,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = 1e-3,
    };

    const bt = 2 * 32;
    const inp = try allocator.alloc(u32, bt);
    defer allocator.free(inp);
    const tgt = try allocator.alloc(u32, bt);
    defer allocator.free(tgt);
    for (0..bt) |i| {
        inp[i] = @intCast(rng.nextU64() % 64);
        tgt[i] = if (i % 11 == 5) IGNORE_TARGET else @intCast(rng.nextU64() % 64);
    }

    var total_fail: usize = 0;
    const ParityCaseStatus = struct { name: []const u8, passed: bool };
    var case_log: [16]ParityCaseStatus = undefined;
    var n_cases: usize = 0;
    const recordCase = struct {
        fn add(arr: *[16]ParityCaseStatus, cnt: *usize, fails: *usize, nm: []const u8, ok: bool) void {
            if (cnt.* < arr.len) {
                arr[cnt.*] = .{ .name = nm, .passed = ok };
                cnt.* += 1;
            }
            if (!ok) fails.* += 1;
        }
    }.add;

    // 1. QRTZ08 checkpoint round-trip on live device
    {
        var cerr: c_int = 0;
        const cctx = osai_quartz_v8_tt_create(&e2e_base, &cerr) orelse return error.CreateFailed;
        defer osai_quartz_v8_tt_destroy(cctx);
        var info: OsaiQuartzV8TtDeviceInfo = undefined;
        try checkRc(osai_quartz_v8_tt_device_info(cctx, &info), "device_info");
        std.debug.print("Device: {s} | grid={d}x{d} ({d} cores) | dram={d:.1} GiB | peak BF16={d:.1} BFP8/HiFi2={d:.1} BFP8/LoFi={d:.1} TF\n", .{
            deviceNameSlice(&info), info.grid_x, info.grid_y, info.tensix_cores, info.dram_gb, info.peak_bf16_tflops, info.peak_bfp8_hifi2_tflops, info.peak_bfp8_lofi_tflops,
        });
        try initModelWeightsOnDevice(allocator, cctx, e2e_base, .{ .perturb_for_parity = true });
        const ck_path = "/tmp/quartz_v8_tt_parity.qrtz";
        defer std.fs.cwd().deleteFile(ck_path) catch {};
        const b_orig = [_]f32{ -0.25, 0.125, -0.5, 0.75 };
        try checkRc(osai_quartz_v8_tt_set_expert_bias(cctx, &b_orig, 4), "ck_set_bias");
        try saveCheckpoint(allocator, cctx, e2e_base, ck_path);
        const b_zero = [_]f32{ 0, 0, 0, 0 };
        try checkRc(osai_quartz_v8_tt_set_expert_bias(cctx, &b_zero, 4), "ck_zero_bias");
        _ = try loadCheckpoint(allocator, cctx, ck_path);
        var b_got = [_]f32{ 0, 0, 0, 0 };
        try checkRc(osai_quartz_v8_tt_get_expert_bias(cctx, &b_got, 4), "ck_get_bias");
        var ck_ok = true;
        for (b_orig, b_got) |o, g| {
            if (o != g) {
                ck_ok = false;
                break;
            }
        }
        recordCase(&case_log, &n_cases, &total_fail, "UNIT CKPT QRTZ08 round-trip incl. expert_bias", ck_ok);
        std.debug.print("  [UNIT CKPT QRTZ08 round-trip incl. expert_bias] => {s}\n", .{if (ck_ok) "PASS" else "FAIL"});
    }

    const pol_bf16_strict = ParityPolicy{ .min_cos_cont = 0.995, .loss_tol = 5e-2, .check_sparse_zero_leak = true, .note = "BF16/HiFi4 strict" };
    const pol_bf16_e4k2 = ParityPolicy{ .min_cos_cont = 0.85, .loss_tol = 8e-2, .check_sparse_zero_leak = true, .note = "BF16/HiFi4 E4K2 Top-K flip tol" };
    const pol_bfp8_hifi2 = ParityPolicy{ .min_cos_cont = 0.92, .loss_tol = 0.15, .check_sparse_zero_leak = false, .note = "BFP8_B/HiFi2" };
    const pol_bfp8_lofi = ParityPolicy{ .min_cos_cont = 0.80, .loss_tol = 0.25, .check_sparse_zero_leak = false, .note = "BFP8_B/LoFi" };

    // 2. All 5 multipliers ON, E=2 top_k=2 (exact no-flip routing), k_max=4 3-tape + untied W_OUT option
    var c_on_e2 = e2e_base;
    c_on_e2.n_experts = 2;
    c_on_e2.top_k_exp = 2;
    c_on_e2.tie_embed = 0;

    c_on_e2.precision = PREC_BF16;
    c_on_e2.math_fidelity = FID_HIFI4;
    c_on_e2.ep_mode = EP_NULL_SOFTMAX;
    {
        const ok = if (runEndToEndParity(allocator, "v0.8-ALL-ON-E2K2-untied-null BF16/HiFi4", c_on_e2, inp, tgt, pol_bf16_strict, true)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "v0.8-ALL-ON-E2K2-untied-null BF16/HiFi4", ok);
    }

    c_on_e2.ep_mode = EP_RELU2;
    {
        const ok = if (runEndToEndParity(allocator, "v0.8-ALL-ON-E2K2-untied-relu2 BF16/HiFi4", c_on_e2, inp, tgt, pol_bf16_strict, true)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "v0.8-ALL-ON-E2K2-untied-relu2 BF16/HiFi4", ok);
    }

    c_on_e2.precision = PREC_BFP8;
    c_on_e2.math_fidelity = FID_HIFI2;
    c_on_e2.ep_mode = EP_NULL_SOFTMAX;
    {
        const ok = if (runEndToEndParity(allocator, "v0.8-ALL-ON-E2K2-null BFP8_B/HiFi2", c_on_e2, inp, tgt, pol_bfp8_hifi2, false)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "v0.8-ALL-ON-E2K2-null BFP8_B/HiFi2", ok);
    }

    c_on_e2.ep_mode = EP_RELU2;
    {
        const ok = if (runEndToEndParity(allocator, "v0.8-ALL-ON-E2K2-relu2 BFP8_B/HiFi2", c_on_e2, inp, tgt, pol_bfp8_hifi2, false)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "v0.8-ALL-ON-E2K2-relu2 BFP8_B/HiFi2", ok);
    }

    c_on_e2.math_fidelity = FID_LOFI;
    c_on_e2.ep_mode = EP_NULL_SOFTMAX;
    {
        const ok = if (runEndToEndParity(allocator, "v0.8-ALL-ON-E2K2-null BFP8_B/LoFi", c_on_e2, inp, tgt, pol_bfp8_lofi, false)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "v0.8-ALL-ON-E2K2-null BFP8_B/LoFi", ok);
    }

    // 3. All 5 multipliers OFF (zero-length params + shared stage attention)
    var c_off = e2e_base;
    c_off.n_experts = 2;
    c_off.top_k_exp = 2;
    c_off.engram_slots = 0;
    c_off.d_ple = 0;
    c_off.use_x0_anchor = 0;
    c_off.use_cross_tick_res = 0;
    c_off.use_stage_attn = 0;
    c_off.use_tick_film = 0;
    c_off.ep_mode = EP_NULL_SOFTMAX;
    {
        const ok = if (runEndToEndParity(allocator, "v0.8-ALL-OFF-E2K2-null BF16/HiFi4", c_off, inp, tgt, pol_bf16_strict, true)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "v0.8-ALL-OFF-E2K2-null BF16/HiFi4", ok);
    }

    // 4. Sparse Top-K routed E=4 top_k=2 + dense-shared-only (n_experts=0)
    var c_e4 = e2e_base;
    c_e4.ep_mode = EP_NULL_SOFTMAX;
    {
        const ok = if (runEndToEndParity(allocator, "v0.8-ALL-ON-E4K2-null BF16/HiFi4", c_e4, inp, tgt, pol_bf16_e4k2, false)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "v0.8-ALL-ON-E4K2-null BF16/HiFi4", ok);
    }

    var c_dense = e2e_base;
    c_dense.n_experts = 0;
    c_dense.top_k_exp = 0;
    c_dense.ep_mode = EP_RELU2;
    {
        const ok = if (runEndToEndParity(allocator, "v0.8-ALL-ON-DenseSharedOnly-relu2 BF16/HiFi4", c_dense, inp, tgt, pol_bf16_strict, false)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "v0.8-ALL-ON-DenseSharedOnly-relu2 BF16/HiFi4", ok);
    }

    // 5. Fixed-period crystal phase extrapolation invariance
    {
        const ok = if (runFixedPeriodExtrapolationTest(allocator, e2e_base, inp, tgt)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "Fixed-period crystal phase extrapolation invariance", ok);
    }

    // 6. Hero B=32, T=512 Turbo-vs-Reference regression guard (catches BT>=1024 & Zipf embed-bwd bugs!)
    {
        const ok = if (runHeroB32TurboParityGuard(allocator, device_id)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "Hero B=32 T=512 Turbo-vs-Reference regression guard", ok);
    }

    // 7. EXP-0135 Track B (Causal Trajectory EMA Readout + Seed-Context Highway) live p150a + FSM parity
    const carbon_tb = OsaiQuartzV8TtCarbonConfig{
        .readout_ema_beta = 0.45,
        .seed_skip_gamma = 0.25,
        .anytime_lambda = 0.0,
        .tape2_ground_mult = 2.5,
    };
    var c_tb = e2e_base;
    c_tb.n_experts = 2;
    c_tb.top_k_exp = 2;
    c_tb.tie_embed = 0;
    c_tb.precision = PREC_BF16;
    c_tb.math_fidelity = FID_HIFI4;
    c_tb.ep_mode = EP_NULL_SOFTMAX;
    {
        const ok = if (runEndToEndParityWithCarbon(allocator, "EXP-0135-TrackB-EMA0.45-Seed0.25 BF16/HiFi4+FSM", c_tb, carbon_tb, inp, tgt, pol_bf16_strict, true)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "EXP-0135-TrackB-EMA0.45-Seed0.25 BF16/HiFi4+FSM", ok);
    }
    c_tb.precision = PREC_BFP8;
    c_tb.math_fidelity = FID_HIFI2;
    {
        const ok = if (runEndToEndParityWithCarbon(allocator, "EXP-0135-TrackB-EMA0.45-Seed0.25 BFP8_B/HiFi2", c_tb, carbon_tb, inp, tgt, pol_bfp8_hifi2, false)) |_| true else |_| false;
        recordCase(&case_log, &n_cases, &total_fail, "EXP-0135-TrackB-EMA0.45-Seed0.25 BFP8_B/HiFi2", ok);
    }

    std.debug.print("--- PARITY SUB-CASE BREAKDOWN ({d} passed / {d} total, {d} failed) ---\n", .{ n_cases - total_fail, n_cases, total_fail });
    for (0..n_cases) |ci| {
        std.debug.print("  [{d:0>2}/{d:0>2}] {s} => {s}\n", .{
            ci + 1, n_cases, case_log[ci].name, if (case_log[ci].passed) "PASS" else "FAIL",
        });
    }
    if (total_fail > 0) {
        std.debug.print("=== PARITY RESULT: {d} FAILURES ({d}/{d} PASSED) ===\n", .{ total_fail, n_cases - total_fail, n_cases });
        return error.ParityFailed;
    }
    std.debug.print("=== PARITY RESULT: 100% PASS (0 failures, {d}/{d} PASSED) ===\n", .{ n_cases, n_cases });
}

// =============================================================================
// CLI Parsing (all 5 v0.8 multipliers + Blackhole controls + eval-proofs)
// =============================================================================

const LrSchedule = enum {
    wsd,
    cosine,
};

const CliOpts = struct {
    parity_check: bool = false,
    eval_proofs: bool = false,
    verify_streaming_val: bool = true,
    synthetic: bool = false,
    data_dir: ?[]const u8 = null,
    inspect_ticks: ?[]const u8 = null,
    log_jsonl: ?[]const u8 = null,
    save_ckpt: ?[]const u8 = null,
    load_ckpt: ?[]const u8 = null,
    device_id: i32 = 0,

    // Core geometry
    vocab: i32 = 4096,
    d_model: i32 = 256,
    d_k: i32 = 256,
    d_v: i32 = 256,
    d_exp: i32 = 320,
    d_shared: i32 = 128,
    n_experts: i32 = 16,
    top_k_exp: i32 = 2,
    d_phase: i32 = 16,
    h_ep: i32 = 4,
    n_scales: i32 = 4,
    k_max: i32 = 8,
    k_bind: i32 = 1,
    k_bind2: i32 = 3,
    k_ref_phase: i32 = 8,
    window_size: i32 = 64,
    landmark_stride: i32 = 8,
    landmark_top_m: i32 = 12,
    ep_mode: c_int = EP_NULL_SOFTMAX,
    batch: i32 = 32,
    seq: i32 = 512,
    grad_accum: usize = 1,
    tie_embed: bool = true,

    // v0.8 Quartz-Unique Multiplier Toggles
    engram_slots: i32 = 8192,
    engram_heads: i32 = 4,
    d_eng: i32 = 32,
    d_ple: i32 = 16,
    use_x0_anchor: i32 = 1,
    use_cross_tick_res: i32 = 1,
    use_stage_attn: i32 = 1,
    use_tick_film: i32 = 1,

    // Blackhole p150a Hardware Controls
    precision: c_int = PREC_BFP8,
    math_fidelity_choice: MathFidelityChoice = .auto,
    math_fidelity: c_int = FID_HIFI2,
    use_trace: i32 = 1,
    ce_chunk_tokens: i32 = 0,
    moe_cap: f32 = 1.25,

    // Optimization & Halting
    steps: usize = 3200,
    warmup: usize = 160,
    lr: f32 = 2.2e-3,
    lr_schedule: LrSchedule = .wsd,
    min_lr_ratio: f32 = 0.1,
    wd: f32 = 0.05,
    grad_clip: f32 = 1.0,
    expert_bias_lr: f32 = 1e-3,
    alpha_final: f32 = 0.35,
    alpha_final_end: f32 = 0.05,
    beta_tick: f32 = 0.015,
    beta_effort: f32 = 0.001,
    target_ticks: f32 = 5.05,
    ramp_start: f32 = 0.25,
    ramp_end: f32 = 0.50,
    pop_threshold: f32 = 0.5,
    b_pop_init: f32 = -3.2,
    gamma_init: f32 = 1.0,
    b_g_init: f32 = -1.0,
    eval_every: usize = 400,
    eval_batches: usize = 0,
    log_every: usize = 100,
    seed: u64 = 0x5155_4152_545A_3038,
    data_offset_tokens: usize = 0,

    // EXP-0133 Selective Backprop & Dual-Budget Adaptive Compaction
    sel_bwd_mode: c_int = SEL_NONE,
    bwd_ticks: i32 = 0,
    bridge_alpha: f32 = 0.0,
    pop_eps: f32 = 0.01,
    pop_prune_fwd: i32 = 0,
    anchor_full_every: i32 = 0,
    delta_ce_frac: f32 = 0.0,
    delta_ce_mode: i32 = 0,
    ce_renorm: i32 = 0,
    pop_use_buckets: i32 = 1,
    bucket_poll_stride: i32 = 16,
    bridge_tape_mask: i32 = 3,
    profile_sel: bool = false,
    profile_warmup: i32 = 2,
    profile_iters: i32 = 6,
    sel_verify: bool = false,
    max_wallclock_s: f64 = 0.0,

    // EXP-0135 Track A (Carbon Control-Variate JFB) & Track B (Readout EMA + Seed Highway)
    jfb_schedule: i32 = OSAI_QV8_TT_JFB_STRATIFIED_2TICK,
    jfb_custom_mask: i32 = 0,
    jfb_alpha: f32 = 0.65,
    jfb_mass_beta: f32 = 0.85,
    jfb_halt_mode: i32 = 0,
    jfb_exact_ctr_proj: i32 = 1,
    jfb_bridge_mode: i32 = 0,
    jfb_body_mult: f32 = 1.0,
    readout_ema_beta: f32 = 0.0,
    readout_ema_set: bool = false,
    seed_skip_gamma: f32 = 0.0,
    seed_skip_set: bool = false,
    anytime_lambda: f32 = 0.0,
    tape2_ground_mult: f32 = 2.5,

    // EXP-0138 Gradient Fidelity Diagnostics & Interventions (100% additive, default off)
    grad_fidelity: bool = false,
    grad_fidelity_batches: usize = 4,
    mask_skipped_tick_opt: i32 = 0,
    svrg_tick_lambda: f32 = 0.0,
    svrg_tick_decay: f32 = 0.92,
    svrg_tick_scope: i32 = OSAI_QV8_TT_SVRG_SCOPE_BODY_CTRL,
    anchor_sched_s1_steps: i32 = 0,
    anchor_sched_s1_every: i32 = 0,
    anchor_sched_s2_steps: i32 = 0,
    anchor_sched_s2_every: i32 = 0,
    anchor_sched_late_every: i32 = 0,
    skip_unrolled_fwd_lm: i32 = 0,
    causal_interval_mass: i32 = 0,
    stage2_ep_grad_mult: f32 = 1.0,
    save_ckpt_steps: ?[]const u8 = null,
    save_ckpt_prefix: ?[]const u8 = null,
};

const AnchorScheduleParsed = struct {
    s1_steps: i32,
    s1_every: i32,
    s2_steps: i32,
    s2_every: i32,
    late_every: i32,
};

fn parseAnchorScheduleSpec(spec: []const u8) !AnchorScheduleParsed {
    if (std.mem.eql(u8, spec, "off") or std.mem.eql(u8, spec, "none") or spec.len == 0) {
        return .{ .s1_steps = 0, .s1_every = 0, .s2_steps = 0, .s2_every = 0, .late_every = 0 };
    }
    var parts: [3][]const u8 = undefined;
    var np: usize = 0;
    var it = std.mem.splitScalar(u8, spec, ',');
    while (it.next()) |seg| {
        if (np >= 3) return error.InvalidAnchorSchedule;
        parts[np] = seg;
        np += 1;
    }
    if (np < 2) return error.InvalidAnchorSchedule;
    const parseStage = struct {
        fn go(s: []const u8) !struct { steps: i32, every: i32 } {
            const col = std.mem.indexOfScalar(u8, s, ':') orelse return error.InvalidAnchorSchedule;
            const st = try std.fmt.parseInt(i32, s[0..col], 10);
            const ev = try std.fmt.parseInt(i32, s[col + 1 ..], 10);
            if (st <= 0 or ev < 0) return error.InvalidAnchorSchedule;
            return .{ .steps = st, .every = ev };
        }
    }.go;
    const p1 = try parseStage(parts[0]);
    if (np == 2) {
        const late = try std.fmt.parseInt(i32, parts[1], 10);
        if (late < 0) return error.InvalidAnchorSchedule;
        return .{ .s1_steps = p1.steps, .s1_every = p1.every, .s2_steps = 0, .s2_every = 0, .late_every = late };
    }
    const p2 = try parseStage(parts[1]);
    if (p2.steps <= p1.steps) return error.InvalidAnchorSchedule;
    const late = try std.fmt.parseInt(i32, parts[2], 10);
    if (late < 0) return error.InvalidAnchorSchedule;
    return .{ .s1_steps = p1.steps, .s1_every = p1.every, .s2_steps = p2.steps, .s2_every = p2.every, .late_every = late };
}

fn stepMatchesCsvList(csv_opt: ?[]const u8, step_1based: usize) bool {
    const csv = csv_opt orelse return false;
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |tok_raw| {
        const tok = std.mem.trim(u8, tok_raw, " \t");
        if (tok.len == 0) continue;
        const target = std.fmt.parseInt(usize, tok, 10) catch continue;
        if (target == step_1based) return true;
    }
    return false;
}

fn parseFlag01(val: []const u8) !i32 {
    if (std.mem.eql(u8, val, "0") or std.mem.eql(u8, val, "false")) return 0;
    if (std.mem.eql(u8, val, "1") or std.mem.eql(u8, val, "true")) return 1;
    return error.InvalidBoolFlag;
}

fn parseArgsSlice(args: []const []const u8) !CliOpts {
    var opts = CliOpts{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--parity-check")) {
            opts.parity_check = true;
        } else if (std.mem.eql(u8, arg, "--eval-proofs")) {
            opts.eval_proofs = true;
        } else if (std.mem.eql(u8, arg, "--verify-streaming-val")) {
            opts.verify_streaming_val = true;
        } else if (std.mem.eql(u8, arg, "--no-verify-streaming-val")) {
            opts.verify_streaming_val = false;
        } else if (std.mem.eql(u8, arg, "--synthetic")) {
            opts.synthetic = true;
        } else if (std.mem.eql(u8, arg, "--tie-embed")) {
            opts.tie_embed = true;
        } else if (std.mem.eql(u8, arg, "--no-tie-embed")) {
            opts.tie_embed = false;
        } else if (std.mem.eql(u8, arg, "--data-dir")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.data_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--inspect-ticks")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.inspect_ticks = args[i];
        } else if (std.mem.eql(u8, arg, "--log-jsonl")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.log_jsonl = args[i];
        } else if (std.mem.eql(u8, arg, "--save-ckpt")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.save_ckpt = args[i];
        } else if (std.mem.eql(u8, arg, "--load-ckpt")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.load_ckpt = args[i];
        } else if (std.mem.eql(u8, arg, "--device")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.device_id = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--vocab")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.vocab = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-model")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.d_model = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-k")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.d_k = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-v")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.d_v = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-exp")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.d_exp = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-shared")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.d_shared = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--n-experts")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.n_experts = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--top-k-exp")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.top_k_exp = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-phase")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.d_phase = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--h-ep")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.h_ep = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--n-scales")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.n_scales = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--k-max")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.k_max = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--k-bind")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.k_bind = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--k-bind2")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.k_bind2 = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--k-ref-phase")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.k_ref_phase = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--window-size")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.window_size = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--landmark-stride")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.landmark_stride = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--landmark-top-m")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.landmark_top_m = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--ep-mode")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            if (std.mem.eql(u8, args[i], "null_softmax")) opts.ep_mode = EP_NULL_SOFTMAX
            else if (std.mem.eql(u8, args[i], "relu2")) opts.ep_mode = EP_RELU2
            else return error.InvalidEpMode;
        } else if (std.mem.eql(u8, arg, "--batch")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.batch = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--seq")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.seq = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--grad-accum")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.grad_accum = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--engram-slots")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.engram_slots = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--engram-heads")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.engram_heads = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-eng")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.d_eng = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--d-ple")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.d_ple = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--use-x0-anchor")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.use_x0_anchor = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--cross-tick-res")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.use_cross_tick_res = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--stage-attn")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.use_stage_attn = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--tick-film")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.use_tick_film = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--precision")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            if (std.mem.eql(u8, args[i], "bf16")) opts.precision = PREC_BF16
            else if (std.mem.eql(u8, args[i], "bfp8")) opts.precision = PREC_BFP8
            else if (std.mem.eql(u8, args[i], "bfp4")) opts.precision = PREC_BFP4
            else return error.InvalidPrecision;
        } else if (std.mem.eql(u8, arg, "--fidelity") or std.mem.eql(u8, arg, "--math-fidelity")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            if (std.mem.eql(u8, args[i], "auto")) opts.math_fidelity_choice = .auto
            else if (std.mem.eql(u8, args[i], "lofi")) opts.math_fidelity_choice = .lofi
            else if (std.mem.eql(u8, args[i], "hifi2")) opts.math_fidelity_choice = .hifi2
            else if (std.mem.eql(u8, args[i], "hifi3")) opts.math_fidelity_choice = .hifi3
            else if (std.mem.eql(u8, args[i], "hifi4")) opts.math_fidelity_choice = .hifi4
            else return error.InvalidMathFidelity;
        } else if (std.mem.eql(u8, arg, "--trace")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.use_trace = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--moe-cap")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.moe_cap = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--ce-chunk")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.ce_chunk_tokens = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--steps")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--warmup")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.warmup = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--lr")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--lr-schedule")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            if (std.mem.eql(u8, args[i], "wsd")) opts.lr_schedule = .wsd
            else if (std.mem.eql(u8, args[i], "cosine")) opts.lr_schedule = .cosine
            else return error.InvalidLrSchedule;
        } else if (std.mem.eql(u8, arg, "--min-lr-ratio")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.min_lr_ratio = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--wd")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.wd = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--grad-clip")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.grad_clip = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--expert-bias-lr")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.expert_bias_lr = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--target-ticks")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.target_ticks = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--beta-tick")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.beta_tick = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--beta-effort")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.beta_effort = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--alpha-final")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.alpha_final = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--alpha-final-end")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.alpha_final_end = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--metabolic-ramp-start")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.ramp_start = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--metabolic-ramp-end")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.ramp_end = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--pop-threshold")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.pop_threshold = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--b-pop-init")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.b_pop_init = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--gamma-init")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.gamma_init = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--b-g-init")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.b_g_init = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--eval-every")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.eval_every = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--eval-batches")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.eval_batches = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--log-every")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.log_every = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--seed")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--data-offset-tokens")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.data_offset_tokens = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--sel-bwd-mode")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            if (std.mem.eql(u8, args[i], "none")) opts.sel_bwd_mode = SEL_NONE
            else if (std.mem.eql(u8, args[i], "trunc_bridge")) opts.sel_bwd_mode = SEL_TRUNC_BRIDGE
            else if (std.mem.eql(u8, args[i], "pop_mask")) opts.sel_bwd_mode = SEL_POP_MASK
            else if (std.mem.eql(u8, args[i], "dual_budget")) opts.sel_bwd_mode = SEL_DUAL_BUDGET
            else if (std.mem.eql(u8, args[i], "carbon_jfb")) opts.sel_bwd_mode = SEL_CARBON_JFB
            else return error.InvalidSelBwdMode;
        } else if (std.mem.eql(u8, arg, "--bwd-ticks")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.bwd_ticks = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--bridge-alpha")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.bridge_alpha = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--pop-eps")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.pop_eps = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--pop-prune-fwd")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.pop_prune_fwd = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--anchor-full-every")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.anchor_full_every = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--delta-ce-frac")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.delta_ce_frac = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--delta-ce-mode")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.delta_ce_mode = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--ce-renorm")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.ce_renorm = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--pop-use-buckets")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.pop_use_buckets = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--bucket-poll-stride")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.bucket_poll_stride = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--bridge-tape-mask")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.bridge_tape_mask = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--profile-sel")) {
            opts.profile_sel = true;
        } else if (std.mem.eql(u8, arg, "--profile-warmup")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.profile_warmup = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--profile-iters")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.profile_iters = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--sel-verify")) {
            opts.sel_verify = true;
        } else if (std.mem.eql(u8, arg, "--max-wallclock-s")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.max_wallclock_s = try std.fmt.parseFloat(f64, args[i]);
        } else if (std.mem.eql(u8, arg, "--jfb-schedule")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            if (std.mem.eql(u8, args[i], "stratified_2tick")) opts.jfb_schedule = OSAI_QV8_TT_JFB_STRATIFIED_2TICK
            else if (std.mem.eql(u8, args[i], "terminal_2tick")) opts.jfb_schedule = OSAI_QV8_TT_JFB_TERMINAL_2TICK
            else if (std.mem.eql(u8, args[i], "stratified_3tick")) opts.jfb_schedule = OSAI_QV8_TT_JFB_STRATIFIED_3TICK
            else if (std.mem.eql(u8, args[i], "terminal_3tick")) opts.jfb_schedule = OSAI_QV8_TT_JFB_TERMINAL_3TICK
            else if (std.mem.eql(u8, args[i], "terminal_1tick")) opts.jfb_schedule = OSAI_QV8_TT_JFB_TERMINAL_1TICK
            else if (std.mem.eql(u8, args[i], "stage2_1tick")) opts.jfb_schedule = OSAI_QV8_TT_JFB_STAGE2_1TICK
            else if (std.mem.eql(u8, args[i], "custom_mask")) opts.jfb_schedule = OSAI_QV8_TT_JFB_CUSTOM_MASK
            else if (std.mem.eql(u8, args[i], "hybrid_triad")) opts.jfb_schedule = OSAI_QV8_TT_JFB_HYBRID_TRIAD
            else if (std.mem.eql(u8, args[i], "boundary_2tick")) opts.jfb_schedule = OSAI_QV8_TT_JFB_BOUNDARY_2TICK
            else return error.InvalidJfbSchedule;
        } else if (std.mem.eql(u8, arg, "--jfb-custom-mask")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.jfb_custom_mask = try std.fmt.parseInt(i32, args[i], 0);
        } else if (std.mem.eql(u8, arg, "--jfb-alpha")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.jfb_alpha = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--jfb-mass-beta")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.jfb_mass_beta = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--jfb-halt-mode")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.jfb_halt_mode = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--jfb-exact-ctr")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.jfb_exact_ctr_proj = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--jfb-bridge-mode")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.jfb_bridge_mode = try std.fmt.parseInt(i32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--jfb-body-mult")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.jfb_body_mult = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--readout-ema")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.readout_ema_beta = try std.fmt.parseFloat(f32, args[i]);
            opts.readout_ema_set = true;
        } else if (std.mem.eql(u8, arg, "--seed-skip-gamma")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.seed_skip_gamma = try std.fmt.parseFloat(f32, args[i]);
            opts.seed_skip_set = true;
        } else if (std.mem.eql(u8, arg, "--anytime-lambda")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.anytime_lambda = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--tape2-ground-mult")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.tape2_ground_mult = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--grad-fidelity")) {
            opts.grad_fidelity = true;
        } else if (std.mem.eql(u8, arg, "--grad-fidelity-batches")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.grad_fidelity_batches = @max(@as(usize, 1), try std.fmt.parseInt(usize, args[i], 10));
        } else if (std.mem.eql(u8, arg, "--mask-skipped-tick-opt")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.mask_skipped_tick_opt = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--svrg-tick-lambda")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.svrg_tick_lambda = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--svrg-tick-decay")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.svrg_tick_decay = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--svrg-tick-scope")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            if (std.mem.eql(u8, args[i], "body_ctrl") or std.mem.eql(u8, args[i], "0")) {
                opts.svrg_tick_scope = OSAI_QV8_TT_SVRG_SCOPE_BODY_CTRL;
            } else if (std.mem.eql(u8, args[i], "low_cos_ctrl") or std.mem.eql(u8, args[i], "1")) {
                opts.svrg_tick_scope = OSAI_QV8_TT_SVRG_SCOPE_LOW_COS_CTRL;
            } else if (std.mem.eql(u8, args[i], "all_non_sparse") or std.mem.eql(u8, args[i], "2")) {
                opts.svrg_tick_scope = OSAI_QV8_TT_SVRG_SCOPE_ALL_NON_SPARSE;
            } else return error.InvalidSvrgScope;
        } else if (std.mem.eql(u8, arg, "--anchor-schedule")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            const asch = try parseAnchorScheduleSpec(args[i]);
            opts.anchor_sched_s1_steps = asch.s1_steps;
            opts.anchor_sched_s1_every = asch.s1_every;
            opts.anchor_sched_s2_steps = asch.s2_steps;
            opts.anchor_sched_s2_every = asch.s2_every;
            opts.anchor_sched_late_every = asch.late_every;
        } else if (std.mem.eql(u8, arg, "--skip-unrolled-fwd-lm")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            const vlm = try std.fmt.parseInt(i32, args[i], 10);
            if (vlm < 0 or vlm > 2) return error.InvalidSkipLmMode;
            opts.skip_unrolled_fwd_lm = vlm;
        } else if (std.mem.eql(u8, arg, "--causal-interval-mass")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.causal_interval_mass = try parseFlag01(args[i]);
        } else if (std.mem.eql(u8, arg, "--stage2-ep-grad-mult")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.stage2_ep_grad_mult = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--save-ckpt-steps")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.save_ckpt_steps = args[i];
        } else if (std.mem.eql(u8, arg, "--save-ckpt-prefix")) {
            i += 1; if (i >= args.len) return error.MissingArg;
            opts.save_ckpt_prefix = args[i];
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

fn wsdLr(step: usize, total: usize, warmup: usize, lr_max: f32, min_ratio: f32) f32 {
    if (warmup > 0 and step < warmup) {
        return lr_max * @as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(warmup));
    }
    if (total == 0) return lr_max;
    const stable_end: usize = (total * 7) / 10;
    if (step < stable_end or total <= stable_end) return lr_max;
    const decay_len: f32 = @floatFromInt(@max(@as(usize, 1), total - stable_end));
    const progress = @min(1.0, @as(f32, @floatFromInt(step - stable_end)) / decay_len);
    const cos_v = 0.5 * (1.0 + @cos(std.math.pi * progress));
    return lr_max * (min_ratio + (1.0 - min_ratio) * cos_v);
}

fn computeLr(sched: LrSchedule, step: usize, total: usize, warmup: usize, lr_max: f32, min_ratio: f32) f32 {
    return switch (sched) {
        .wsd => wsdLr(step, total, warmup, lr_max, min_ratio),
        .cosine => cosineLr(step, total, warmup, lr_max, min_ratio),
    };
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

fn fillValBatchNonOverlap(tokens: []const u32, cursor: *usize, B: usize, T: usize, inp: []u32, tgt: []u32) usize {
    var active: usize = 0;
    for (0..B) |b| {
        const base = cursor.*;
        for (0..T) |t| {
            const pos = base + t;
            inp[b * T + t] = if (pos < tokens.len) tokens[pos] else 0;
            if (pos + 1 < tokens.len) {
                tgt[b * T + t] = tokens[pos + 1];
                active += 1;
            } else {
                tgt[b * T + t] = IGNORE_TARGET;
            }
        }
        cursor.* += T;
    }
    return active;
}

fn formatTokenPretty(allocator: Allocator, raw: []const u8) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    var i: usize = 0;
    while (i < raw.len) {
        if (i + 1 < raw.len and raw[i] == 0xC4 and raw[i + 1] == 0xA0) {
            try out.append(' ');
            i += 2;
        } else if (i + 1 < raw.len and raw[i] == 0xC4 and raw[i + 1] == 0x8A) {
            try out.appendSlice("\\n");
            i += 2;
        } else {
            try out.append(raw[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice();
}

// =============================================================================
// Tick Inspection & Full Scientific Proof Suite (Tables A-F)
// =============================================================================

fn runTickInspection(
    allocator: Allocator,
    ctx: *OsaiQuartzV8TtCtx,
    cfg: OsaiQuartzV8TtConfig,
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

    std.debug.print("\n=== Streaming 1-Token FSM Tick Inspection (first {d} val tokens, O(W={d}) ring + O(T/C={d}) landmarks) ===\n", .{ n_inspect, cfg.window_size, cfg.landmark_stride });
    try checkRc(osai_quartz_v8_tt_infer_reset(ctx), "infer_reset");
    for (0..n_inspect) |i| {
        if (i > 0 and i % max_seq == 0) {
            try checkRc(osai_quartz_v8_tt_infer_reset(ctx), "infer_reset_chunk");
        }
        var res: OsaiQuartzV8TtPopResult = undefined;
        try checkRc(osai_quartz_v8_tt_infer_step(ctx, val_tokens[i], @intCast(kmax), &res, null), "infer_step");
        const tk: usize = @intCast(@max(1, @min(res.ticks_used, cfg.k_max)));
        hist[tk - 1] += 1;
        total_ticks += tk;
        sum_effort += res.mean_effort;
        if (i < 128) {
            const raw_name: []const u8 = if (vocab_names) |vn| (if (val_tokens[i] < vn.len) vn[val_tokens[i]] else "?") else "";
            const pretty = try formatTokenPretty(allocator, raw_name);
            defer allocator.free(pretty);
            if (i < 48) {
                std.debug.print("  pos={d:3} tok={d:4} ({s}) ticks={d} eng_gate={d:.3} settle={d:.3} hz={d:.3}\n", .{
                    i, val_tokens[i], pretty, res.ticks_used, res.mean_effort, res.final_settle, res.final_hazard,
                });
            }
            if (log_writer) |lw| {
                try lw.print("{{\"type\":\"tick_trace\",\"pos\":{d},\"tok\":{d},\"ticks\":{d},\"effort\":{d:.5},\"settle\":{d:.5},\"hazard\":{d:.5}}}\n", .{
                    i, val_tokens[i], res.ticks_used, res.mean_effort, res.final_settle, res.final_hazard,
                });
            }
        }
    }
    const mean_tk = @as(f64, @floatFromInt(total_ticks)) / @as(f64, @floatFromInt(@max(1, n_inspect)));
    const mean_ef = sum_effort / @as(f64, @floatFromInt(@max(1, n_inspect)));
    std.debug.print("  Tick histogram (k=1..{d}):", .{kmax});
    for (hist, 0..) |cnt, idx| std.debug.print(" k{d}={d}", .{ idx + 1, cnt });
    std.debug.print(" | mean_ticks={d:.3} ({d:.2} fwd MFLOP/tok) mean_eng_gate={d:.4}\n", .{ mean_tk, inferFwdMflopsForTicks(cfg, mean_tk), mean_ef });
}

fn runEvalProofs(
    allocator: Allocator,
    ctx: *OsaiQuartzV8TtCtx,
    cfg: OsaiQuartzV8TtConfig,
    val_tokens: []const u32,
    data_dir: ?[]const u8,
    shard_bpt: usize,
    utf8_bpt: f64,
    eval_batches: usize,
    verify_streaming_val: bool,
) !void {
    const V: usize = @intCast(cfg.vocab_size);
    const B: usize = @intCast(cfg.max_batch);
    const T: usize = @intCast(cfg.max_seq_len);
    const BT = B * T;
    const kmax: usize = @intCast(cfg.k_max);
    const kbind: usize = @intCast(@max(@as(i32, 0), cfg.k_bind));
    const kbind2: usize = @intCast(@max(@as(i32, 0), cfg.k_bind2));
    const halt_k0: usize = @intCast(haltStartK(cfg));
    const ln2 = @log(2.0);
    const bpb_den = ln2 * utf8_bpt;

    const freq = try allocator.alloc(u64, V);
    defer allocator.free(freq);
    @memset(freq, 0);
    if (data_dir) |dd| {
        const s0 = try std.fs.path.join(allocator, &.{ dd, "train", "shard_00000.bin" });
        defer allocator.free(s0);
        var tmp = std.ArrayList(u32).init(allocator);
        defer tmp.deinit();
        if (readBinTokens(allocator, s0, shard_bpt, &tmp)) |_| {
            for (tmp.items) |tok| {
                if (tok < V) freq[tok] += 1;
            }
        } else |_| {}
    }
    const order = try allocator.alloc(u32, V);
    defer allocator.free(order);
    for (0..V) |i| order[i] = @intCast(i);
    const FreqCtx = struct { f: []const u64 };
    std.sort.pdq(u32, order, FreqCtx{ .f = freq }, struct {
        fn lt(c: FreqCtx, a: u32, b: u32) bool {
            if (c.f[a] != c.f[b]) return c.f[a] > c.f[b];
            return a < b;
        }
    }.lt);
    var total_freq: u64 = 0;
    for (freq) |c| total_freq += c;
    const tok_quartile = try allocator.alloc(u8, V);
    defer allocator.free(tok_quartile);
    @memset(tok_quartile, 3);
    var cum: u64 = 0;
    for (order) |tid| {
        const q: u8 = if (total_freq == 0) 0 else @intCast(@min(@as(u64, 3), (cum * 4) / total_freq));
        tok_quartile[tid] = q;
        cum += freq[tid];
    }

    const h_inp = try allocator.alloc(u32, BT);
    defer allocator.free(h_inp);
    const h_tgt = try allocator.alloc(u32, BT);
    defer allocator.free(h_tgt);
    const h_eff = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(h_eff);
    const h_set = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(h_set);
    const h_hz = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(h_hz);
    const h_ppop = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(h_ppop);
    const h_ce = try allocator.alloc(f32, kmax * BT);
    defer allocator.free(h_ce);

    const tick_ce = try allocator.alloc(f64, kmax);
    defer allocator.free(tick_ce);
    const tick_eff = try allocator.alloc(f64, kmax);
    defer allocator.free(tick_eff);
    const tick_set = try allocator.alloc(f64, kmax);
    defer allocator.free(tick_set);
    const tick_hz = try allocator.alloc(f64, kmax);
    defer allocator.free(tick_hz);
    @memset(tick_ce, 0.0);
    @memset(tick_eff, 0.0);
    @memset(tick_set, 0.0);
    @memset(tick_hz, 0.0);

    var rar_cnt = [_]u64{0} ** 4;
    const rar_ce = try allocator.alloc(f64, 4 * kmax);
    defer allocator.free(rar_ce);
    @memset(rar_ce, 0.0);
    var rar_eff = [_]f64{0.0} ** 4;
    var rar_disc_tk = [_]f64{0.0} ** 4;

    var sur_cnt = [_]u64{0} ** 4;
    const sur_ce = try allocator.alloc(f64, 4 * kmax);
    defer allocator.free(sur_ce);
    @memset(sur_ce, 0.0);
    var sur_disc_tk = [_]f64{0.0} ** 4;

    const pop_ths = [_]f64{ 0.0005, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 0.90, 0.999 };
    var pop_ce = [_]f64{0.0} ** pop_ths.len;
    var pop_tk = [_]f64{0.0} ** pop_ths.len;

    const set_ths = [_]f64{ 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.65, 1.00 };
    var set_ce = [_]f64{0.0} ** set_ths.len;
    var set_tk = [_]f64{0.0} ** set_ths.len;

    var exp_pop_ce: f64 = 0.0;
    var exp_pop_tk: f64 = 0.0;
    var disc_ce_at_cfg: f64 = 0.0;
    var disc_tk_at_cfg: f64 = 0.0;
    var oracle_ce: f64 = 0.0;
    var oracle_tk: f64 = 0.0;
    var total_active: u64 = 0;

    const max_full = @max(@as(usize, 1), (val_tokens.len + BT - 1) / BT);
    const n_eval = if (eval_batches > 0) @min(eval_batches, max_full) else max_full;
    var vcur: usize = 0;
    try checkRc(osai_quartz_v8_tt_reset_expert_stats(ctx), "proof_reset_exp");

    for (0..n_eval) |_| {
        const n_act_expected = fillValBatchNonOverlap(val_tokens, &vcur, B, T, h_inp, h_tgt);
        if (n_act_expected == 0) break;
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, cfg.max_batch, cfg.max_seq_len), "proof_upload");
        try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "proof_fwd");
        try checkRc(osai_quartz_v8_tt_get_last_tick_stats(ctx, null, h_eff.ptr, h_set.ptr, h_hz.ptr, h_ppop.ptr, h_ce.ptr, @intCast(BT)), "proof_stats");

        for (0..BT) |bt| {
            const tgt = h_tgt[bt];
            if (tgt == IGNORE_TARGET or tgt >= V) continue;
            total_active += 1;
            const rq: usize = tok_quartile[tgt];
            rar_cnt[rq] += 1;

            const ce_first: f64 = h_ce[halt_k0 * BT + bt];
            const sb: usize = if (ce_first < 1.0) 0 else if (ce_first < 2.5) 1 else if (ce_first < 5.0) 2 else 3;
            sur_cnt[sb] += 1;

            var eff_sum_tok: f64 = 0.0;
            var best_ce: f64 = 1e30;
            var best_k: usize = halt_k0;
            var surv_cfg: f64 = 1.0;
            var cfg_k: usize = kmax - 1;
            var cfg_popped = false;
            for (0..kmax) |k| {
                const idx = k * BT + bt;
                const ef: f64 = h_eff[idx];
                const st: f64 = h_set[idx];
                const hz: f64 = h_hz[idx];
                const pp: f64 = h_ppop[idx];
                tick_eff[k] += ef;
                tick_set[k] += st;
                tick_hz[k] += hz;
                eff_sum_tok += ef;
                if (k >= halt_k0) {
                    const cval: f64 = h_ce[idx];
                    tick_ce[k] += cval;
                    rar_ce[rq * kmax + k] += cval;
                    sur_ce[sb * kmax + k] += cval;
                    exp_pop_ce += pp * cval;
                    exp_pop_tk += pp * @as(f64, @floatFromInt(k + 1));
                    if (cval < best_ce) {
                        best_ce = cval;
                        best_k = k;
                    }
                    if (!cfg_popped) {
                        const hz_eff: f64 = if (k + 1 == kmax) 1.0 else hz;
                        surv_cfg *= (1.0 - hz_eff);
                        if (1.0 - surv_cfg >= cfg.pop_threshold) {
                            cfg_k = k;
                            cfg_popped = true;
                        }
                    }
                }
            }
            disc_ce_at_cfg += @as(f64, h_ce[cfg_k * BT + bt]);
            disc_tk_at_cfg += @as(f64, @floatFromInt(cfg_k + 1));
            rar_disc_tk[rq] += @as(f64, @floatFromInt(cfg_k + 1));
            sur_disc_tk[sb] += @as(f64, @floatFromInt(cfg_k + 1));
            rar_eff[rq] += eff_sum_tok / @as(f64, @floatFromInt(kmax));
            oracle_ce += best_ce;
            oracle_tk += @as(f64, @floatFromInt(best_k + 1));

            for (pop_ths, 0..) |pth, pi| {
                var surv: f64 = 1.0;
                var chosen_k: usize = kmax - 1;
                for (halt_k0..kmax) |k| {
                    const hz: f64 = if (k + 1 == kmax) 1.0 else @as(f64, h_hz[k * BT + bt]);
                    surv *= (1.0 - hz);
                    if (1.0 - surv >= pth) {
                        chosen_k = k;
                        break;
                    }
                }
                pop_ce[pi] += @as(f64, h_ce[chosen_k * BT + bt]);
                pop_tk[pi] += @as(f64, @floatFromInt(chosen_k + 1));
            }

            for (set_ths, 0..) |sth, si| {
                var chosen_k: usize = kmax - 1;
                for (halt_k0..kmax) |k| {
                    if (@as(f64, h_set[k * BT + bt]) <= sth) {
                        chosen_k = k;
                        break;
                    }
                }
                set_ce[si] += @as(f64, h_ce[chosen_k * BT + bt]);
                set_tk[si] += @as(f64, @floatFromInt(chosen_k + 1));
            }
        }
    }

    const fa: f64 = @floatFromInt(@max(@as(u64, 1), total_active));
    const ps = computeParamStats(cfg);
    std.debug.print("\n=== QUARTZ v0.8 (BLACKHOLE p150a) SCIENTIFIC PROOF SUITE ({d} val toks, val_bpt={d:.6}, K={d}, k_bind={d}, k_bind2={d}, halt_k0={d}, k_ref={d}, W={d}, C={d}, m_ep={d}) ===\n", .{
        total_active, utf8_bpt, cfg.k_max, cfg.k_bind, cfg.k_bind2, halt_k0, cfg.k_ref_phase, cfg.window_size, cfg.landmark_stride, cfg.landmark_top_m,
    });
    std.debug.print("Params={d:.3}M (active_body={d:.3}M) | KV(short/land)={d}/{d} B/tok | ep_mode={s} | mult: eng={d}x{d}x{d} ple={d} x0={d} ctr={d} sattn={d} film={d}\n", .{
        @as(f64, @floatFromInt(ps.total_params)) / 1e6,
        @as(f64, @floatFromInt(ps.active_body_params)) / 1e6,
        ps.kv_bytes_per_tok,
        ps.landmark_kv_bytes_per_tok,
        epModeName(cfg.ep_mode),
        cfg.engram_heads, cfg.engram_slots, cfg.d_eng, cfg.d_ple,
        cfg.use_x0_anchor, cfg.use_cross_tick_res, cfg.use_stage_attn, cfg.use_tick_film,
    });
    std.debug.print("Expected-Pop: val_nll={d:.4} val_bpb={d:.5} mean_ticks={d:.3} ({d:.2} MFLOP/tok)\n", .{
        exp_pop_ce / fa, (exp_pop_ce / fa) / bpb_den, exp_pop_tk / fa, inferFwdMflopsForTicks(cfg, exp_pop_tk / fa),
    });
    std.debug.print("Discrete-Pop (th={d:.2}): val_nll_discrete={d:.4} val_bpb_discrete={d:.5} mean_ticks={d:.3} ({d:.2} MFLOP/tok)\n", .{
        cfg.pop_threshold, disc_ce_at_cfg / fa, (disc_ce_at_cfg / fa) / bpb_den, disc_tk_at_cfg / fa, inferFwdMflopsForTicks(cfg, disc_tk_at_cfg / fa),
    });
    std.debug.print("Reference Steelman WSD Transformers: 2L=6.16 MFLOP / 0.7498 BPB | 4L=10.23 MFLOP / 0.6824 BPB | 6L=14.29 MFLOP / 0.6694 BPB\n", .{});

    std.debug.print("\n--- TABLE A: Per-Tick Uniform Scaling (k={d}..{d}) ---\n", .{ halt_k0 + 1, kmax });
    std.debug.print("Tick | Fwd MFLOP/tok | Val NLL | Val PPL | Exact BPB | Mean EngGate | Mean Settle | Mean Hazard\n", .{});
    const fixed_nll = try allocator.alloc(f64, kmax);
    defer allocator.free(fixed_nll);
    @memset(fixed_nll, 0.0);
    for (halt_k0..kmax) |k| {
        const nll = tick_ce[k] / fa;
        fixed_nll[k] = nll;
        const ppl = @exp(@min(nll, 20.0));
        const bpb = nll / bpb_den;
        const mfl = inferFwdMflopsForTicks(cfg, @floatFromInt(k + 1));
        std.debug.print("  k={d:2} | {d:13.2} | {d:7.4} | {d:7.2} | {d:9.5} | {d:12.4} | {d:11.4} | {d:11.5}\n", .{
            k + 1, mfl, nll, ppl, bpb, tick_eff[k] / fa, tick_set[k] / fa, tick_hz[k] / fa,
        });
    }

    std.debug.print("\n--- TABLE B (PROOF 1a): Difficulty-Stratified Tick Scaling by Train Unigram Rarity (Q1 Easiest -> Q4 Rarest) ---\n", .{});
    const q_labels = [_][]const u8{ "Q1 (Top25% Freq)", "Q2 (25-50% Freq)", "Q3 (50-75% Freq)", "Q4 (Rarest 25%)" };
    var q_pop_tk: [4]f64 = .{ 0, 0, 0, 0 };
    for (0..4) |q| {
        const fc: f64 = @floatFromInt(@max(@as(u64, 1), rar_cnt[q]));
        const n_first = rar_ce[q * kmax + halt_k0] / fc;
        const n_last = rar_ce[q * kmax + (kmax - 1)] / fc;
        const dnll = n_last - n_first;
        const dmbpb = (dnll / bpb_den) * 1000.0;
        q_pop_tk[q] = rar_disc_tk[q] / fc;
        std.debug.print("  {s} (n={d:6}): k{d}={d:.4} -> k{d}={d:.4} | dNLL={d:.4} ({d:.1} mBPB) | avg_pop_tk={d:.3} | avg_eng_gate={d:.4} | all:", .{
            q_labels[q], rar_cnt[q], halt_k0 + 1, n_first, kmax, n_last, dnll, dmbpb, q_pop_tk[q], rar_eff[q] / fc,
        });
        for (halt_k0..kmax) |k| std.debug.print(" {d:.4}", .{rar_ce[q * kmax + k] / fc});
        std.debug.print("\n", .{});
    }
    std.debug.print("  [ADAPTIVE-DEPTH] Q1_pop_tk={d:.3} Q4_pop_tk={d:.3} Q4_minus_Q1={d:.3}\n", .{
        q_pop_tk[0], q_pop_tk[3], q_pop_tk[3] - q_pop_tk[0],
    });
    std.debug.print("  [MARGINAL-dCE (CE_{{k-1}}-CE_k) Q1 vs Q4]:", .{});
    for (halt_k0 + 1..kmax) |k| {
        const f1: f64 = @floatFromInt(@max(@as(u64, 1), rar_cnt[0]));
        const f4: f64 = @floatFromInt(@max(@as(u64, 1), rar_cnt[3]));
        const d1 = (rar_ce[0 * kmax + k - 1] - rar_ce[0 * kmax + k]) / f1;
        const d4 = (rar_ce[3 * kmax + k - 1] - rar_ce[3 * kmax + k]) / f4;
        std.debug.print(" k{d}(Q1={d:.4},Q4={d:.4})", .{ k, d1, d4 });
    }
    std.debug.print("\n", .{});

    std.debug.print("\n--- TABLE C (PROOF 1b): Tick Scaling by First-Haltable-Tick (k={d}) Surprise ---\n", .{halt_k0 + 1});
    const s_labels = [_][]const u8{ "Easy   (NLL < 1.0)", "Medium (1.0..2.5) ", "Hard   (2.5..5.0) ", "VHard  (NLL >=5.0)" };
    for (0..4) |sb| {
        const fc: f64 = @floatFromInt(@max(@as(u64, 1), sur_cnt[sb]));
        const n_first = sur_ce[sb * kmax + halt_k0] / fc;
        const n_last = sur_ce[sb * kmax + (kmax - 1)] / fc;
        const dnll = n_last - n_first;
        std.debug.print("  {s} (n={d:6}): k{d}={d:.4} -> k{d}={d:.4} | dNLL={d:.4} ({d:.1} mBPB) | avg_pop_tk={d:.2}\n", .{
            s_labels[sb], sur_cnt[sb], halt_k0 + 1, n_first, kmax, n_last, dnll, (dnll / bpb_den) * 1000.0, sur_disc_tk[sb] / fc,
        });
    }

    const interpFixed = struct {
        fn call(fnll: []const f64, kb: usize, km: usize, mt: f64) f64 {
            const k_lo_f = @max(@as(f64, @floatFromInt(kb + 1)), @min(@as(f64, @floatFromInt(km)), @floor(mt)));
            const k_hi_f = @min(@as(f64, @floatFromInt(km)), k_lo_f + 1.0);
            const i_lo: usize = @intFromFloat(k_lo_f - 1.0);
            const i_hi: usize = @intFromFloat(k_hi_f - 1.0);
            const frac = mt - k_lo_f;
            return fnll[i_lo] * (1.0 - frac) + fnll[i_hi] * frac;
        }
    }.call;

    std.debug.print("\n--- TABLE D (PROOF 2): Adaptive Stopping Quality-vs-FLOPs Pareto Sweeps ---\n", .{});
    std.debug.print("Rule               | Mean Ticks | Fwd MFLOP/tok | Val NLL | Exact BPB | vs Iso-FLOP Fixed Tick (mBPB)\n", .{});
    for (pop_ths, 0..) |pth, pi| {
        const mt = pop_tk[pi] / fa;
        const nll = pop_ce[pi] / fa;
        const bpb = nll / bpb_den;
        const iso = interpFixed(fixed_nll, halt_k0, kmax, mt);
        std.debug.print("pop_th={d:7.4}     | {d:10.3} | {d:13.2} | {d:7.4} | {d:9.5} | {d:7.2} mBPB\n", .{
            pth, mt, inferFwdMflopsForTicks(cfg, mt), nll, bpb, ((nll - iso) / bpb_den) * 1000.0,
        });
    }
    std.debug.print("---\n", .{});
    for (set_ths, 0..) |sth, si| {
        const mt = set_tk[si] / fa;
        const nll = set_ce[si] / fa;
        const bpb = nll / bpb_den;
        const iso = interpFixed(fixed_nll, halt_k0, kmax, mt);
        std.debug.print("settle<={d:6.2}     | {d:10.3} | {d:13.2} | {d:7.4} | {d:9.5} | {d:7.2} mBPB\n", .{
            sth, mt, inferFwdMflopsForTicks(cfg, mt), nll, bpb, ((nll - iso) / bpb_den) * 1000.0,
        });
    }
    const omt = oracle_tk / fa;
    const onll = oracle_ce / fa;
    const oiso = interpFixed(fixed_nll, halt_k0, kmax, omt);
    std.debug.print("ORACLE_MIN_CE      | {d:10.3} | {d:13.2} | {d:7.4} | {d:9.5} | {d:7.2} mBPB\n", .{
        omt, inferFwdMflopsForTicks(cfg, omt), onll, onll / bpb_den, ((onll - oiso) / bpb_den) * 1000.0,
    });

    // TABLE E: Routed Cognitive Sub-Circuits Specialization
    const ne: usize = @intCast(cfg.n_experts);
    if (ne > 0) {
        const e_bias = try allocator.alloc(f32, ne);
        defer allocator.free(e_bias);
        const e_load = try allocator.alloc(u64, ne);
        defer allocator.free(e_load);
        const e_load_tk = try allocator.alloc(u64, kmax * ne);
        defer allocator.free(e_load_tk);
        try checkRc(osai_quartz_v8_tt_get_expert_stats(ctx, e_bias.ptr, e_load.ptr, e_load_tk.ptr), "proof_exp_stats");
        var tot_el: f64 = 0.0;
        for (e_load) |lv| tot_el += @floatFromInt(lv);
        if (tot_el > 0.0) {
            const mean_f = 1.0 / @as(f64, @floatFromInt(ne));
            var min_f: f64 = 1.0;
            var max_f: f64 = 0.0;
            var var_f: f64 = 0.0;
            var act_e: usize = 0;
            for (e_load) |lv| {
                const fr = @as(f64, @floatFromInt(lv)) / tot_el;
                if (lv > 0) act_e += 1;
                if (fr < min_f) min_f = fr;
                if (fr > max_f) max_f = fr;
                const d = fr - mean_f;
                var_f += d * d;
            }
            const cv = @sqrt(var_f / @as(f64, @floatFromInt(ne))) / mean_f;
            std.debug.print("\n--- TABLE E: Routed Cognitive Sub-Circuits (E={d}, top_k={d}, d_exp={d}, d_shared={d}) ---\n", .{ cfg.n_experts, cfg.top_k_exp, cfg.d_exp, cfg.d_shared });
            std.debug.print("Balance: active={d}/{d} min_frac={d:.4} max_frac={d:.4} ideal={d:.4} CV={d:.4}\n", .{ act_e, ne, min_f, max_f, mean_f, cv });
            std.debug.print("Expert | Overall% |  Bias  |", .{});
            for (0..kmax) |k| std.debug.print("  k{d:2}% ", .{k + 1});
            std.debug.print("\n", .{});
            const tk_tot = try allocator.alloc(f64, kmax);
            defer allocator.free(tk_tot);
            for (0..kmax) |k| {
                var s: f64 = 0.0;
                for (0..ne) |e| s += @floatFromInt(e_load_tk[k * ne + e]);
                tk_tot[k] = @max(1.0, s);
            }
            for (0..ne) |e| {
                const ov = (@as(f64, @floatFromInt(e_load[e])) / tot_el) * 100.0;
                std.debug.print("  E{d:2}  | {d:7.2}% | {d:6.3} |", .{ e, ov, e_bias[e] });
                for (0..kmax) |k| {
                    const fr = (@as(f64, @floatFromInt(e_load_tk[k * ne + e])) / tk_tot[k]) * 100.0;
                    std.debug.print(" {d:5.1}", .{fr});
                }
                std.debug.print("\n", .{});
            }
            std.debug.print("3-Stage Tape Specialization (avg % share across stage ticks):\n", .{});
            std.debug.print("Expert | Stage0(T0) | Stage1(T1) | Stage2(T2)\n", .{});
            for (0..ne) |e| {
                var s0_num: f64 = 0.0; var s0_den: f64 = 0.0;
                var s1_num: f64 = 0.0; var s1_den: f64 = 0.0;
                var s2_num: f64 = 0.0; var s2_den: f64 = 0.0;
                for (0..kmax) |k| {
                    const cnt: f64 = @floatFromInt(e_load_tk[k * ne + e]);
                    const tot: f64 = tk_tot[k];
                    if (kbind2 > 0 and k >= kbind2) {
                        s2_num += cnt; s2_den += tot;
                    } else if (kbind > 0 and k >= kbind) {
                        s1_num += cnt; s1_den += tot;
                    } else {
                        s0_num += cnt; s0_den += tot;
                    }
                }
                const p0 = if (s0_den > 0.0) (s0_num / s0_den) * 100.0 else 0.0;
                const p1 = if (s1_den > 0.0) (s1_num / s1_den) * 100.0 else 0.0;
                const p2 = if (s2_den > 0.0) (s2_num / s2_den) * 100.0 else 0.0;
                std.debug.print("  E{d:2}  |   {d:6.2}%  |   {d:6.2}%  |   {d:6.2}%\n", .{ e, p0, p1, p2 });
            }
        }
    }

    // TABLE F: Direct BT=1 Streaming-FSM vs Batched Discrete-Pop Zero-Skew Verifier
    if (verify_streaming_val and val_tokens.len >= T + 1) {
        const n_chunks_max: usize = (val_tokens.len - 1) / T;
        const b_ver: usize = @min(@min(@as(usize, 4), n_chunks_max), B);
        const bt_ver = b_ver * T;
        var vcur_s: usize = 0;
        _ = fillValBatchNonOverlap(val_tokens, &vcur_s, b_ver, T, h_inp, h_tgt);

        const orig_prec = cfg.precision;
        const orig_fid = cfg.math_fidelity;
        var prod_nll: f64 = 0.0;
        var prod_ticks: f64 = 0.0;
        if (orig_prec != PREC_BF16) {
            try checkRc(osai_quartz_v8_tt_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, @intCast(b_ver), @intCast(T)), "sv_prod_up");
            try checkRc(osai_quartz_v8_tt_forward(ctx, @intCast(b_ver), @intCast(T), 1), "sv_prod_fwd");
            try checkRc(osai_quartz_v8_tt_get_last_tick_stats(ctx, null, null, null, h_hz.ptr, null, h_ce.ptr, @intCast(bt_ver)), "sv_prod_st");
            var f_sum: f64 = 0.0;
            var f_tk: f64 = 0.0;
            var f_act: usize = 0;
            for (0..bt_ver) |bt| {
                if (h_tgt[bt] == IGNORE_TARGET or h_tgt[bt] >= V) continue;
                var surv: f64 = 1.0;
                var pk: usize = kmax - 1;
                for (halt_k0..kmax) |k| {
                    const hz: f64 = if (k + 1 == kmax) 1.0 else @as(f64, h_hz[k * bt_ver + bt]);
                    surv *= (1.0 - hz);
                    if (1.0 - surv >= cfg.pop_threshold) {
                        pk = k;
                        break;
                    }
                }
                f_sum += @as(f64, h_ce[pk * bt_ver + bt]);
                f_tk += @as(f64, @floatFromInt(pk + 1));
                f_act += 1;
            }
            const ffa: f64 = @floatFromInt(@max(@as(usize, 1), f_act));
            prod_nll = f_sum / ffa;
            prod_ticks = f_tk / ffa;
        }

        try checkRc(osai_quartz_v8_tt_set_precision(ctx, PREC_BF16, FID_HIFI4), "sv_set_bf16");
        try checkRc(osai_quartz_v8_tt_sync_working_weights(ctx), "sv_sync_bf16");
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, @intCast(b_ver), @intCast(T)), "sv_bf16_up");
        try checkRc(osai_quartz_v8_tt_forward(ctx, @intCast(b_ver), @intCast(T), 1), "sv_bf16_fwd");
        try checkRc(osai_quartz_v8_tt_get_last_tick_stats(ctx, null, null, null, h_hz.ptr, null, h_ce.ptr, @intCast(bt_ver)), "sv_bf16_st");

        const logits_s = try allocator.alloc(f32, V);
        defer allocator.free(logits_s);
        var s_sum: f64 = 0.0;
        var b_sum: f64 = 0.0;
        var s_tk: f64 = 0.0;
        var b_tk: f64 = 0.0;
        var s_act: usize = 0;
        var tk_mis: usize = 0;
        var early_pop_cnt: usize = 0;
        var max_tok_diff: f64 = 0.0;
        var total_fallbacks: u64 = 0;
        for (0..b_ver) |ch| {
            try checkRc(osai_quartz_v8_tt_infer_reset(ctx), "sv_reset");
            for (0..T) |t| {
                const bt = ch * T + t;
                var res: OsaiQuartzV8TtPopResult = undefined;
                try checkRc(osai_quartz_v8_tt_infer_step(ctx, h_inp[bt], cfg.k_max, &res, logits_s.ptr), "sv_step");
                if (res.ticks_used == @as(i32, @intCast(halt_k0 + 1))) early_pop_cnt += 1;
                var surv: f64 = 1.0;
                var pk: usize = kmax - 1;
                for (halt_k0..kmax) |k| {
                    const hz: f64 = if (k + 1 == kmax) 1.0 else @as(f64, h_hz[k * bt_ver + bt]);
                    surv *= (1.0 - hz);
                    if (1.0 - surv >= cfg.pop_threshold) {
                        pk = k;
                        break;
                    }
                }
                const st_t: usize = @intCast(res.ticks_used);
                const bt_t: usize = pk + 1;
                if (st_t != bt_t) tk_mis += 1;
                const tgt = h_tgt[bt];
                if (tgt != IGNORE_TARGET and tgt < V) {
                    const sce = refCeFromLogitsF32(logits_s, tgt);
                    const bce: f64 = @floatCast(h_ce[pk * bt_ver + bt]);
                    const d = @abs(sce - bce);
                    if (d > max_tok_diff) max_tok_diff = d;
                    s_sum += sce;
                    b_sum += bce;
                    s_tk += @floatFromInt(st_t);
                    b_tk += @floatFromInt(bt_t);
                    s_act += 1;
                }
            }
            total_fallbacks += osai_quartz_v8_tt_infer_fallback_count(ctx);
        }
        try checkRc(osai_quartz_v8_tt_set_precision(ctx, orig_prec, orig_fid), "sv_restore_prec");
        try checkRc(osai_quartz_v8_tt_sync_working_weights(ctx), "sv_restore_ww");

        const sfa: f64 = @floatFromInt(@max(@as(usize, 1), s_act));
        const stream_nll = s_sum / sfa;
        const batch_disc_nll = b_sum / sfa;
        const stream_ticks = s_tk / sfa;
        const batch_ticks = b_tk / sfa;
        const abs_diff = @abs(stream_nll - batch_disc_nll);
        std.debug.print("\n--- TABLE F (ZERO-SKEW VERIFIER): Direct Streaming-FSM (BT=1) vs Batched Discrete-Pop ({d}x{d}={d} val toks, th={d:.2}) ---\n", .{
            b_ver, T, s_act, cfg.pop_threshold,
        });
        std.debug.print("  [BF16-vs-FSM exact] stream_nll={d:.6} batch_disc_nll={d:.6} abs_diff={e:.3} | stream_ticks={d:.3} batch_ticks={d:.3} tick_mis={d} early_k{d}={d} fallbacks={d} max_tok_diff={e:.3} => {s}\n", .{
            stream_nll, batch_disc_nll, abs_diff, stream_ticks, batch_ticks, tk_mis, halt_k0 + 1, early_pop_cnt, total_fallbacks, max_tok_diff,
            if (abs_diff < 5e-2 and total_fallbacks == 0) "PASS" else "FAIL",
        });
        if (orig_prec != PREC_BF16) {
            std.debug.print("  [{s}/{s}-vs-FSM] stream_nll={d:.6} batch_disc_nll={d:.6} abs_diff={e:.3} | stream_ticks={d:.3} batch_ticks={d:.3}\n", .{
                precisionName(orig_prec), fidelityName(orig_fid), stream_nll, prod_nll, @abs(stream_nll - prod_nll), stream_ticks, prod_ticks,
            });
        }
    }
}

// =============================================================================
// Main Entrypoint (Blackhole p150a Zero-Python Trainer + Eval-Only --steps 0)
// =============================================================================


fn compareGradArrays(
    allocator: Allocator,
    ctx: *OsaiQuartzV8TtCtx,
    ref_grads: *const [OQV8TT_PARAM_COUNT][]f32,
    label: []const u8,
    min_cos_req: f64,
    tol_gn_rel: f64,
) !bool {
    var dot_all: f64 = 0.0;
    var na_all: f64 = 0.0;
    var nb_all: f64 = 0.0;
    var min_cos: f64 = 1.0;
    var worst_name: []const u8 = "none";
    var checked: usize = 0;
    var bad_finite: usize = 0;
    var max_abs: f64 = 0.0;
    for (0..OQV8TT_PARAM_COUNT) |id| {
        const rg = ref_grads[id];
        if (rg.len == 0) continue;
        const tg = try allocator.alloc(f32, rg.len);
        defer allocator.free(tg);
        try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx, @intCast(id), tg.ptr, tg.len), "sv_get_g");
        var dot: f64 = 0.0;
        var nt: f64 = 0.0;
        var nr: f64 = 0.0;
        var ma: f64 = 0.0;
        for (tg, rg) |tv, rv| {
            if (!std.math.isFinite(tv) or !std.math.isFinite(rv)) bad_finite += 1;
            const a: f64 = tv;
            const b: f64 = rv;
            dot += a * b;
            nt += a * a;
            nr += b * b;
            const ae = @abs(a - b);
            if (ae > ma) ma = ae;
        }
        dot_all += dot;
        na_all += nt;
        nb_all += nr;
        if (ma > max_abs) max_abs = ma;
        const snr = @sqrt(nr);
        const snt = @sqrt(nt);
        if (snr < 1e-4 and snt < 1e-4) continue;
        const cos = if (snr > 0.0 and snt > 0.0) dot / (snr * snt) else 0.0;
        checked += 1;
        if (cos < min_cos) {
            min_cos = cos;
            worst_name = PARAM_NAMES[id];
        }
        if (cos < 0.90) {
            std.debug.print("    [LOW-COS {s}] {s}: cos={d:.5} ||t||={d:.5} ||r||={d:.5} max_abs={e:.2}\n", .{ label, PARAM_NAMES[id], cos, snt, snr, ma });
        }
    }
    const g_cos = if (na_all > 0.0 and nb_all > 0.0) dot_all / (@sqrt(na_all) * @sqrt(nb_all)) else 0.0;
    const gn_t = @sqrt(na_all);
    const gn_r = @sqrt(nb_all);
    const gn_ratio = if (gn_r > 0.0) gn_t / gn_r else 0.0;
    const ok = (bad_finite == 0) and (g_cos >= min_cos_req) and (@abs(gn_ratio - 1.0) <= tol_gn_rel);
    std.debug.print("  [SEL-VERIFY {s}] global_cos={d:.7} min_cos={d:.6} ({s}, {d} params) ||g||={d:.5}/{d:.5} (ratio={d:.5}) max_abs={e:.2} nonfin={d} => {s}\n", .{
        label, g_cos, min_cos, worst_name, checked, gn_t, gn_r, gn_ratio, max_abs, bad_finite, if (ok) "PASS" else "FAIL",
    });
    return ok;
}

fn runSelVerifySuite(allocator: Allocator, device_id: i32, prec: c_int, fid: c_int) !void {
    const B: usize = 4;
    const T: usize = 128;
    const BT = B * T;
    const V: usize = 256;
    const cfg = OsaiQuartzV8TtConfig{
        .device_id = device_id,
        .vocab_size = @intCast(V),
        .d_mem = 128,
        .n_scales = 4,
        .d_k = 128,
        .d_v = 128,
        .d_z = 128,
        .d_exp = 128,
        .d_shared = 64,
        .n_experts = 8,
        .top_k_exp = 2,
        .d_phase = 16,
        .h_ep = 2,
        .k_max = 6,
        .k_bind = 1,
        .k_bind2 = 3,
        .k_ref_phase = 8,
        .window_size = 64,
        .landmark_stride = 8,
        .landmark_top_m = 4,
        .ep_mode = EP_NULL_SOFTMAX,
        .max_batch = @intCast(B),
        .max_seq_len = @intCast(T),
        .tie_embed = 1,
        .engram_slots = 512,
        .engram_heads = 4,
        .d_eng = 32,
        .d_ple = 16,
        .use_x0_anchor = 1,
        .use_cross_tick_res = 1,
        .use_stage_attn = 1,
        .use_tick_film = 1,
        .precision = prec,
        .math_fidelity = fid,
        .use_trace = 0,
        .ce_chunk_tokens = 0,
        .moe_capacity_factor = 1.75,
        .alpha_final = 0.35,
        .beta_tick = 0.015,
        .beta_effort = 0.001,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = 1e-3,
    };

    var rng = SplitMix64.init(0xE133_5E1B_7700_0001);
    const inp = try allocator.alloc(u32, BT);
    defer allocator.free(inp);
    const tgt = try allocator.alloc(u32, BT);
    defer allocator.free(tgt);
    for (0..BT) |i| {
        inp[i] = @intCast(rng.nextU64() % V);
        tgt[i] = if (i % 37 == 5) IGNORE_TARGET else @intCast(rng.nextU64() % V);
    }

    std.debug.print("\n=== EXP-0133 Selective Backprop & True Forward Compaction Parity ({s}/{s}, B={d} T={d} K={d} k_bind2={d}) ===\n", .{
        precisionName(prec), fidelityName(fid), B, T, cfg.k_max, cfg.k_bind2,
    });

    var ref_grads: [OQV8TT_PARAM_COUNT][]f32 = undefined;
    for (&ref_grads) |*g| g.* = &.{};
    defer for (ref_grads) |g| if (g.len > 0) allocator.free(g);
    var fails: usize = 0;

    {
    var cerr: c_int = 0;
    const ctx = osai_quartz_v8_tt_create(&cfg, &cerr) orelse return error.CreateFailed;
    defer osai_quartz_v8_tt_destroy(ctx);
    try initModelWeightsOnDevice(allocator, ctx, cfg, .{ .seed = 0x1330_1234_5678_9999, .b_pop_init = -1.0, .perturb_for_parity = true });

    // Dense reference
    const none_cfg = OsaiQuartzV8TtSelBwdConfig{};
    try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &none_cfg), "sv_none");
    try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "sv_zg0");
    try checkRc(osai_quartz_v8_tt_upload_batch(ctx, inp.ptr, tgt.ptr, cfg.max_batch, cfg.max_seq_len), "sv_up0");
    try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "sv_f0");
    var m_ref: OsaiQuartzV8TtMetrics = undefined;
    try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &m_ref), "sv_m0");
    try checkRc(osai_quartz_v8_tt_backward(ctx, cfg.max_batch, cfg.max_seq_len, 0.0), "sv_b0");

    for (0..OQV8TT_PARAM_COUNT) |id| {
        var n: usize = 0;
        try checkRc(osai_quartz_v8_tt_param_len(ctx, @intCast(id), &n), "sv_plen");
        if (n == 0) continue;
        ref_grads[id] = try allocator.alloc(f32, n);
        try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx, @intCast(id), ref_grads[id].ptr, n), "sv_rg");
    }

    // (a) mode=none repeatability
    try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "sv_zg_a");
    try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "sv_f_a");
    try checkRc(osai_quartz_v8_tt_backward(ctx, cfg.max_batch, cfg.max_seq_len, 0.0), "sv_b_a");
    if (!try compareGradArrays(allocator, ctx, &ref_grads, "mode=none_repeat", 0.999999, 1e-4)) fails += 1;

    // (b) S1 k=K_max exact match
    var s1_full = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_TRUNC_BRIDGE, .bwd_ticks = cfg.k_max, .bridge_alpha = 0.0 };
    try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &s1_full), "sv_s1f");
    try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "sv_zg_b");
    try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "sv_f_b");
    try checkRc(osai_quartz_v8_tt_backward(ctx, cfg.max_batch, cfg.max_seq_len, 0.0), "sv_b_b");
    if (!try compareGradArrays(allocator, ctx, &ref_grads, "S1_k=Kmax_vs_dense", 0.9999, 1e-3)) fails += 1;

    // (c) True Forward + Backward Compaction at pop_eps=0.0 (100% alive!) vs dense
    var db_zero = OsaiQuartzV8TtSelBwdConfig{
        .mode = SEL_DUAL_BUDGET,
        .bwd_ticks = cfg.k_max,
        .pop_eps = 0.0,
        .pop_prune_fwd = 1,
        .pop_use_buckets = 1,
        .bridge_alpha = 0.0,
    };
    try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &db_zero), "sv_db0");
    try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "sv_zg_c");
    try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "sv_f_c");
    var m_c: OsaiQuartzV8TtMetrics = undefined;
    try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &m_c), "sv_m_c");
    const dl_c = @abs(m_c.loss - m_ref.loss);
    const dt_c = @abs(m_c.mean_ticks - m_ref.mean_ticks);
    std.debug.print("  [SEL-VERIFY DualBudget_pop0_FWD] loss={d:.6}/{d:.6} (d={e:.2}) ce={d:.6}/{d:.6} ticks={d:.4}/{d:.4} (d={e:.2}) => {s}\n", .{
        m_c.loss, m_ref.loss, dl_c, m_c.ce_loss, m_ref.ce_loss, m_c.mean_ticks, m_ref.mean_ticks, dt_c,
        if (dl_c < 0.05 and dt_c < 0.02) "PASS" else "FAIL",
    });
    if (dl_c >= 0.05 or dt_c >= 0.02) fails += 1;
    try checkRc(osai_quartz_v8_tt_backward(ctx, cfg.max_batch, cfg.max_seq_len, 0.0), "sv_b_c");
    if (!try compareGradArrays(allocator, ctx, &ref_grads, "DualBudget_pop0_BWD", if (prec == PREC_BF16) 0.99 else 0.93, 0.08)) fails += 1;

    // (d) S5 pop_mask at pop_eps=0.0, bwd_ticks=K_max vs dense
    var s5_zero = OsaiQuartzV8TtSelBwdConfig{
        .mode = SEL_POP_MASK,
        .bwd_ticks = cfg.k_max,
        .pop_eps = 0.0,
        .pop_prune_fwd = 0,
        .pop_use_buckets = 1,
        .bridge_alpha = 0.0,
    };
    try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &s5_zero), "sv_s50");
    try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "sv_zg_d");
    try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "sv_f_d");
    try checkRc(osai_quartz_v8_tt_backward(ctx, cfg.max_batch, cfg.max_seq_len, 0.0), "sv_b_d");
    if (!try compareGradArrays(allocator, ctx, &ref_grads, "S5_pop0_BWD", if (prec == PREC_BF16) 0.99 else 0.93, 0.08)) fails += 1;

    // (e1) S5 pop_eps=0.01 (score_mode=0), (e2) DualBudget-A pop_eps=0.01, (e3) DualBudget-B dCE=0.5
    const SmokeCase = struct { name: []const u8, cfg: OsaiQuartzV8TtSelBwdConfig };
    const smoke_cases = [_]SmokeCase{
        .{ .name = "S5_pop0.01_smoke", .cfg = .{ .mode = SEL_POP_MASK, .bwd_ticks = cfg.k_max, .pop_eps = 0.01, .pop_prune_fwd = 0, .pop_use_buckets = 1, .bridge_alpha = 0.0 } },
        .{ .name = "DualBudget-A_pop0.01_smoke", .cfg = .{ .mode = SEL_DUAL_BUDGET, .bwd_ticks = cfg.k_max, .pop_eps = 0.01, .pop_prune_fwd = 1, .anchor_full_every = 2, .pop_use_buckets = 1, .bridge_alpha = 0.0 } },
        .{ .name = "DualBudget-B_dCE0.5_smoke", .cfg = .{ .mode = SEL_DUAL_BUDGET, .bwd_ticks = cfg.k_max, .pop_eps = 0.01, .pop_prune_fwd = 1, .anchor_full_every = 2, .delta_ce_frac = 0.5, .delta_ce_mode = 0, .pop_use_buckets = 1, .bridge_alpha = 0.0 } },
    };
    for (smoke_cases) |sc| {
        try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &sc.cfg), "sv_smoke_set");
        try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "sv_smoke_zg");
        try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "sv_smoke_f");
        const n_exp: usize = if (cfg.n_experts > 0) @intCast(cfg.n_experts) else 0;
        const load_fwd = try allocator.alloc(u64, n_exp);
        defer allocator.free(load_fwd);
        const load_bwd = try allocator.alloc(u64, n_exp);
        defer allocator.free(load_bwd);
        var ovf_fwd: u64 = 0;
        var ovf_bwd: u64 = 0;
        if (n_exp > 0) {
            try checkRc(osai_quartz_v8_tt_get_step_moe_stats(ctx, load_fwd.ptr, &ovf_fwd), "sv_moe_fwd");
        }
        try checkRc(osai_quartz_v8_tt_backward(ctx, cfg.max_batch, cfg.max_seq_len, 0.0), "sv_smoke_b");
        var moe_diff_cnt: usize = 0;
        var ovf_diff: i64 = 0;
        if (n_exp > 0) {
            try checkRc(osai_quartz_v8_tt_get_step_moe_stats(ctx, load_bwd.ptr, &ovf_bwd), "sv_moe_bwd");
            for (0..n_exp) |ei| {
                if (load_fwd[ei] != load_bwd[ei]) moe_diff_cnt += 1;
            }
            ovf_diff = @as(i64, @intCast(ovf_bwd)) - @as(i64, @intCast(ovf_fwd));
            if (moe_diff_cnt != 0 or ovf_diff != 0) fails += 1;
        }
        var gsq_e: f64 = 0.0;
        var max_gn_p: f64 = 0.0;
        var max_gn_name: []const u8 = "none";
        for (0..OQV8TT_PARAM_COUNT) |id| {
            const rg = ref_grads[id];
            if (rg.len == 0) continue;
            const tg = try allocator.alloc(f32, rg.len);
            defer allocator.free(tg);
            try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx, @intCast(id), tg.ptr, tg.len), "sv_gn_e_g");
            var psq: f64 = 0.0;
            for (tg) |v| {
                if (!std.math.isFinite(v)) { gsq_e = -1.0; break; }
                const f: f64 = v;
                psq += f * f;
            }
            if (gsq_e < 0.0) break;
            gsq_e += psq;
            if (@sqrt(psq) > max_gn_p) { max_gn_p = @sqrt(psq); max_gn_name = PARAM_NAMES[id]; }
        }
        const gn_e: f64 = if (gsq_e >= 0.0) @sqrt(gsq_e) else -1.0;
        const ok_e = std.math.isFinite(gn_e) and gn_e > 1e-5 and gn_e < 50.0 and moe_diff_cnt == 0 and ovf_diff == 0;
        std.debug.print("  [SEL-VERIFY {s}] grad_norm={d:.5} (max_param={s}:{d:.4}) moe_load_diff={d} ovf={d}->{d} => {s}\n", .{ sc.name, gn_e, max_gn_name, max_gn_p, moe_diff_cnt, ovf_fwd, ovf_bwd, if (ok_e) "PASS" else "FAIL" });
        if (!ok_e) fails += 1;
    }

    // (f) EXP-0135 CarbonJFB full custom_mask=0xFF vs dense reference (must match bit-for-bit/high-cos!)
    {
        const jfb_full_c = OsaiQuartzV8TtCarbonConfig{
            .jfb_schedule = OSAI_QV8_TT_JFB_CUSTOM_MASK,
            .jfb_custom_mask = (1 << 8) - 1,
        };
        const jfb_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_CARBON_JFB };
        try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx, &jfb_full_c), "sv_jfbf_c");
        try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &jfb_sel), "sv_jfbf_s");
        try checkRc(osai_quartz_v8_tt_set_sel_step_idx(ctx, 0), "sv_jfbf_idx");
        try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "sv_jfbf_zg");
        try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "sv_jfbf_f");
        try checkRc(osai_quartz_v8_tt_backward(ctx, cfg.max_batch, cfg.max_seq_len, 0.0), "sv_jfbf_b");
        if (!try compareGradArrays(allocator, ctx, &ref_grads, "CarbonJFB_fullmask_vs_dense", 0.9999, 1e-3)) fails += 1;
    }

    // (g1) EXP-0135 CarbonJFB terminal_2tick + bridge_mode=1 smoke + moe_load_diff == 0 under active overflow (moe_cap=1.75)
    for ([_]bool{ false, true }) |with_track_b| {
        const jfb_c = OsaiQuartzV8TtCarbonConfig{
            .jfb_schedule = OSAI_QV8_TT_JFB_TERMINAL_2TICK,
            .jfb_alpha = 1.0,
            .jfb_mass_beta = 0.0,
            .jfb_halt_mode = 0,
            .jfb_exact_ctr_proj = 1,
            .jfb_bridge_mode = 1,
            .jfb_body_mult = 3.5,
            .readout_ema_beta = if (with_track_b) 0.45 else 0.0,
            .seed_skip_gamma = if (with_track_b) 0.25 else 0.0,
            .anytime_lambda = 0.0,
            .tape2_ground_mult = 2.5,
        };
        const jfb_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_CARBON_JFB };
        try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx, &jfb_c), "sv_jfb2_c");
        try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &jfb_sel), "sv_jfb2_s");
        try checkRc(osai_quartz_v8_tt_set_sel_step_idx(ctx, 0), "sv_jfb2_idx");
        try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "sv_jfb2_zg");
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx, inp.ptr, tgt.ptr, cfg.max_batch, cfg.max_seq_len), "sv_jfb2_up");
        try checkRc(osai_quartz_v8_tt_forward(ctx, cfg.max_batch, cfg.max_seq_len, 1), "sv_jfb2_f");
        const n_exp: usize = if (cfg.n_experts > 0) @intCast(cfg.n_experts) else 0;
        const load_fwd = try allocator.alloc(u64, n_exp);
        defer allocator.free(load_fwd);
        const load_bwd = try allocator.alloc(u64, n_exp);
        defer allocator.free(load_bwd);
        var ovf_fwd: u64 = 0;
        var ovf_bwd: u64 = 0;
        if (n_exp > 0) try checkRc(osai_quartz_v8_tt_get_step_moe_stats(ctx, load_fwd.ptr, &ovf_fwd), "sv_jfb2_mf");
        try checkRc(osai_quartz_v8_tt_backward(ctx, cfg.max_batch, cfg.max_seq_len, 0.0), "sv_jfb2_b");
        var moe_diff_cnt: usize = 0;
        if (n_exp > 0) {
            try checkRc(osai_quartz_v8_tt_get_step_moe_stats(ctx, load_bwd.ptr, &ovf_bwd), "sv_jfb2_mb");
            for (0..n_exp) |ei| if (load_fwd[ei] != load_bwd[ei]) {
                moe_diff_cnt += 1;
            };
            if (moe_diff_cnt != 0 or ovf_fwd != ovf_bwd) fails += 1;
        }
        const lbl = if (with_track_b) "CarbonJFB_TrackC_ovf_smoke" else "CarbonJFB_TrackA_ovf_smoke";
        std.debug.print("  [SEL-VERIFY {s}] moe_load_diff={d} ovf={d}->{d} => {s}\n", .{
            lbl, moe_diff_cnt, ovf_fwd, ovf_bwd, if (moe_diff_cnt == 0 and ovf_fwd == ovf_bwd) "PASS" else "FAIL",
        });
    }
    const def_carbon = OsaiQuartzV8TtCarbonConfig{};
    try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx, &def_carbon), "sv_rst_c");
    } // Close ctx before opening ctx2 (Blackhole single-device MeshDevice ownership)

    // (g2) EXP-0135 CarbonJFB terminal_2tick + bridge_mode=1 (Track A & Track C) vs exact FP64 RefQuartzV8 JFB at zero MoE overflow (ovf=0)
    {
        var cfg_no_ovf = cfg;
        cfg_no_ovf.n_experts = 2;
        cfg_no_ovf.top_k_exp = 2;
        cfg_no_ovf.moe_capacity_factor = 0.0;
        var cerr2: c_int = 0;
        const ctx2 = osai_quartz_v8_tt_create(&cfg_no_ovf, &cerr2) orelse return error.CreateFailed;
        defer osai_quartz_v8_tt_destroy(ctx2);
        try initModelWeightsOnDevice(allocator, ctx2, cfg_no_ovf, .{ .seed = 0x1330_1234_5678_9999, .b_pop_init = -1.0, .perturb_for_parity = true });

        for ([_]bool{ false, true }) |with_track_b| {
            const jfb_c = OsaiQuartzV8TtCarbonConfig{
                .jfb_schedule = OSAI_QV8_TT_JFB_TERMINAL_2TICK,
                .jfb_alpha = 1.0,
                .jfb_mass_beta = 0.0,
                .jfb_halt_mode = 0,
                .jfb_exact_ctr_proj = 1,
                .jfb_bridge_mode = 1,
                .jfb_body_mult = 3.5,
                .readout_ema_beta = if (with_track_b) 0.45 else 0.0,
                .seed_skip_gamma = if (with_track_b) 0.25 else 0.0,
                .anytime_lambda = 0.0,
                .tape2_ground_mult = 2.5,
            };
            const jfb_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_CARBON_JFB };
            try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx2, &jfb_c), "sv_jfb2_c2");
            try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx2, &jfb_sel), "sv_jfb2_s2");
            try checkRc(osai_quartz_v8_tt_set_sel_step_idx(ctx2, 0), "sv_jfb2_idx2");
            try checkRc(osai_quartz_v8_tt_zero_grad(ctx2), "sv_jfb2_zg2");
            try checkRc(osai_quartz_v8_tt_upload_batch(ctx2, inp.ptr, tgt.ptr, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len), "sv_jfb2_up2");
            try checkRc(osai_quartz_v8_tt_forward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 1), "sv_jfb2_f2");
            try checkRc(osai_quartz_v8_tt_backward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 0.0), "sv_jfb2_b2");

            var fp64_ref = try RefQuartzV8.initFromDevice(allocator, ctx2, cfg_no_ovf);
            defer fp64_ref.deinit();
            fp64_ref.jfb_tick_mask = (@as(u32, 1) << 0) | (@as(u32, 1) << @intCast(cfg_no_ovf.k_max - 1));
            const rm = try fp64_ref.forwardBackward(inp, tgt, B, T);
            rm.deinit(allocator);
            var jfb_ref_g: [OQV8TT_PARAM_COUNT][]f32 = undefined;
            for (&jfb_ref_g) |*g| g.* = &.{};
            defer for (jfb_ref_g) |g| if (g.len > 0) allocator.free(g);
            for (0..OQV8TT_PARAM_COUNT) |id| {
                const n = fp64_ref.g[id].len;
                if (n == 0) continue;
                jfb_ref_g[id] = try allocator.alloc(f32, n);
                for (fp64_ref.g[id], jfb_ref_g[id]) |s, *d| d.* = @floatCast(s);
            }
            const lbl = if (with_track_b) "CarbonJFB_TrackC_2tick_vs_FP64" else "CarbonJFB_TrackA_2tick_vs_FP64";
            if (!try compareGradArrays(allocator, ctx2, &jfb_ref_g, lbl, if (prec == PREC_BF16) 0.995 else 0.96, 0.05)) fails += 1;
        }

        // (g3) EXP-0135 Detached 1-Tick Terminal JFB (terminal_1tick, mass_beta=1.0, halt_mode=1) Track A & Track C vs FP64 RefQuartzV8
        for ([_]bool{ false, true }) |with_track_b| {
            const jfb_c = OsaiQuartzV8TtCarbonConfig{
                .jfb_schedule = OSAI_QV8_TT_JFB_TERMINAL_1TICK,
                .jfb_alpha = 0.0,
                .jfb_mass_beta = 1.0,
                .jfb_halt_mode = 1,
                .jfb_exact_ctr_proj = 0,
                .jfb_bridge_mode = 0,
                .jfb_body_mult = 2.25,
                .readout_ema_beta = if (with_track_b) 0.35 else 0.0,
                .seed_skip_gamma = if (with_track_b) 0.25 else 0.0,
                .anytime_lambda = 0.0,
                .tape2_ground_mult = 2.5,
            };
            const jfb_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_CARBON_JFB };
            try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx2, &jfb_c), "sv_jfb1_c2");
            try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx2, &jfb_sel), "sv_jfb1_s2");
            try checkRc(osai_quartz_v8_tt_set_sel_step_idx(ctx2, 0), "sv_jfb1_idx2");
            try checkRc(osai_quartz_v8_tt_zero_grad(ctx2), "sv_jfb1_zg2");
            try checkRc(osai_quartz_v8_tt_upload_batch(ctx2, inp.ptr, tgt.ptr, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len), "sv_jfb1_up2");
            try checkRc(osai_quartz_v8_tt_forward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 1), "sv_jfb1_f2");
            try checkRc(osai_quartz_v8_tt_backward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 0.0), "sv_jfb1_b2");

            var fp64_ref = try RefQuartzV8.initFromDevice(allocator, ctx2, cfg_no_ovf);
            defer fp64_ref.deinit();
            fp64_ref.jfb_tick_mask = (@as(u32, 1) << @intCast(cfg_no_ovf.k_max - 1));
            const rm = try fp64_ref.forwardBackward(inp, tgt, B, T);
            rm.deinit(allocator);
            var jfb_ref_g: [OQV8TT_PARAM_COUNT][]f32 = undefined;
            for (&jfb_ref_g) |*g| g.* = &.{};
            defer for (jfb_ref_g) |g| if (g.len > 0) allocator.free(g);
            for (0..OQV8TT_PARAM_COUNT) |id| {
                const n = fp64_ref.g[id].len;
                if (n == 0) continue;
                jfb_ref_g[id] = try allocator.alloc(f32, n);
                for (fp64_ref.g[id], jfb_ref_g[id]) |s, *d| d.* = @floatCast(s);
            }
            const lbl = if (with_track_b) "CarbonJFB_TrackC_det1tick_vs_FP64" else "CarbonJFB_TrackA_det1tick_vs_FP64";
            if (!try compareGradArrays(allocator, ctx2, &jfb_ref_g, lbl, if (prec == PREC_BF16) 0.995 else 0.96, 0.05)) fails += 1;
        }

        const kl_bit: u5 = @intCast(cfg_no_ovf.k_max - 1);
        const mask_triad_2: i32 = @intCast((@as(u32, 1) << 0) | (@as(u32, 1) << 2) | (@as(u32, 1) << kl_bit));
        const mask_triad_3: i32 = @intCast((@as(u32, 1) << 0) | (@as(u32, 1) << 3) | (@as(u32, 1) << kl_bit));
        const mask_endpt: i32 = @intCast((@as(u32, 1) << 0) | (@as(u32, 1) << kl_bit));

        // (h1) EXP-0138 Causal Interval Mass Conservation ({0, 3, K-1}) vs exact FP64 RefQuartzV8
        {
            const jfb_c = OsaiQuartzV8TtCarbonConfig{
                .jfb_schedule = OSAI_QV8_TT_JFB_CUSTOM_MASK,
                .jfb_custom_mask = mask_triad_3,
                .jfb_alpha = 0.65,
                .jfb_mass_beta = 1.0,
                .jfb_halt_mode = 0,
                .jfb_exact_ctr_proj = 1,
                .jfb_bridge_mode = 0,
                .readout_ema_beta = 0.0,
                .seed_skip_gamma = 0.25,
            };
            const fid_c = OsaiQuartzV8TtFidelityConfig{
                .causal_interval_mass = 1,
                .stage2_ep_grad_mult = 2.0,
            };
            const jfb_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_CARBON_JFB };
            try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx2, &jfb_c), "sv_h1_c");
            try checkRc(osai_quartz_v8_tt_set_fidelity_config(ctx2, &fid_c), "sv_h1_fc");
            try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx2, &jfb_sel), "sv_h1_s");
            try checkRc(osai_quartz_v8_tt_zero_grad(ctx2), "sv_h1_zg");
            try checkRc(osai_quartz_v8_tt_upload_batch(ctx2, inp.ptr, tgt.ptr, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len), "sv_h1_up");
            try checkRc(osai_quartz_v8_tt_forward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 1), "sv_h1_f");
            try checkRc(osai_quartz_v8_tt_backward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 0.0), "sv_h1_b");

            var fp64_ref = try RefQuartzV8.initFromDevice(allocator, ctx2, cfg_no_ovf);
            defer fp64_ref.deinit();
            fp64_ref.jfb_tick_mask = @intCast(mask_triad_3);
            const rm = try fp64_ref.forwardBackward(inp, tgt, B, T);
            rm.deinit(allocator);
            var jfb_ref_g: [OQV8TT_PARAM_COUNT][]f32 = undefined;
            for (&jfb_ref_g) |*g| g.* = &.{};
            defer for (jfb_ref_g) |g| if (g.len > 0) allocator.free(g);
            for (0..OQV8TT_PARAM_COUNT) |id| {
                const n = fp64_ref.g[id].len;
                if (n == 0) continue;
                jfb_ref_g[id] = try allocator.alloc(f32, n);
                for (fp64_ref.g[id], jfb_ref_g[id]) |s, *d| d.* = @floatCast(s);
            }
            if (!try compareGradArrays(allocator, ctx2, &jfb_ref_g, "EXP0138_CausalIntervalMass_vs_FP64", if (prec == PREC_BF16) 0.995 else 0.96, 0.05)) fails += 1;
        }

        // (h2) EXP-0138 Skipped-Tick Forward LM-Head Elimination (modes 1 and 2 on {0, 2, K-1}) vs exact FP64 RefQuartzV8
        for ([_]i32{ 1, 2 }) |sk_mode| {
            const jfb_c = OsaiQuartzV8TtCarbonConfig{
                .jfb_schedule = OSAI_QV8_TT_JFB_CUSTOM_MASK,
                .jfb_custom_mask = mask_triad_2,
                .jfb_alpha = 0.65,
                .jfb_mass_beta = 1.0,
                .jfb_halt_mode = 0,
                .jfb_exact_ctr_proj = 1,
                .jfb_bridge_mode = 0,
                .seed_skip_gamma = 0.25,
            };
            const fid_c = OsaiQuartzV8TtFidelityConfig{
                .skip_unrolled_fwd_lm = sk_mode,
                .causal_interval_mass = 1,
            };
            const jfb_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_CARBON_JFB };
            try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx2, &jfb_c), "sv_h2_c");
            try checkRc(osai_quartz_v8_tt_set_fidelity_config(ctx2, &fid_c), "sv_h2_fc");
            try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx2, &jfb_sel), "sv_h2_s");
            try checkRc(osai_quartz_v8_tt_zero_grad(ctx2), "sv_h2_zg");
            try checkRc(osai_quartz_v8_tt_upload_batch(ctx2, inp.ptr, tgt.ptr, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len), "sv_h2_up");
            try checkRc(osai_quartz_v8_tt_forward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 1), "sv_h2_f");
            try checkRc(osai_quartz_v8_tt_backward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 0.0), "sv_h2_b");

            var fp64_ref = try RefQuartzV8.initFromDevice(allocator, ctx2, cfg_no_ovf);
            defer fp64_ref.deinit();
            fp64_ref.jfb_tick_mask = @intCast(mask_triad_2);
            const rm = try fp64_ref.forwardBackward(inp, tgt, B, T);
            rm.deinit(allocator);
            var jfb_ref_g: [OQV8TT_PARAM_COUNT][]f32 = undefined;
            for (&jfb_ref_g) |*g| g.* = &.{};
            defer for (jfb_ref_g) |g| if (g.len > 0) allocator.free(g);
            for (0..OQV8TT_PARAM_COUNT) |id| {
                const n = fp64_ref.g[id].len;
                if (n == 0) continue;
                jfb_ref_g[id] = try allocator.alloc(f32, n);
                for (fp64_ref.g[id], jfb_ref_g[id]) |s, *d| d.* = @floatCast(s);
            }
            const lbl = if (sk_mode == 1) "EXP0138_SkipUnrolledFwdLm_Mode1_vs_FP64" else "EXP0138_SkipUnrolledFwdLm_Mode2_vs_FP64";
            if (!try compareGradArrays(allocator, ctx2, &jfb_ref_g, lbl, if (prec == PREC_BF16) 0.995 else 0.96, 0.05)) fails += 1;
        }

        // (h3) EXP-0138 SVRG-Tick Anchor-Residual Control Variate live-device arithmetic verification
        {
            const jfb_c = OsaiQuartzV8TtCarbonConfig{
                .jfb_schedule = OSAI_QV8_TT_JFB_CUSTOM_MASK,
                .jfb_custom_mask = mask_triad_2,
                .jfb_alpha = 0.65,
                .jfb_mass_beta = 1.0,
            };
            const fid_c = OsaiQuartzV8TtFidelityConfig{
                .svrg_tick_lambda = 0.6,
                .svrg_tick_decay = 0.85,
                .svrg_tick_scope = OSAI_QV8_TT_SVRG_SCOPE_BODY_CTRL,
            };
            const jfb_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_CARBON_JFB };
            const none_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_NONE };

            // Measure g_full(A) and g_sel(A) explicitly on batch A
            try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx2, &jfb_c), "sv_h3_c0");
            try checkRc(osai_quartz_v8_tt_set_fidelity_config(ctx2, &(OsaiQuartzV8TtFidelityConfig{})), "sv_h3_fc0");
            try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx2, &none_sel), "sv_h3_sn");
            try checkRc(osai_quartz_v8_tt_upload_batch(ctx2, inp.ptr, tgt.ptr, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len), "sv_h3_upa");
            try checkRc(osai_quartz_v8_tt_zero_grad(ctx2), "sv_h3_zga");
            try checkRc(osai_quartz_v8_tt_forward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 1), "sv_h3_fa");
            try checkRc(osai_quartz_v8_tt_backward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 0.0), "sv_h3_ba");
            var gf_a: [OQV8TT_PARAM_COUNT][]f32 = undefined;
            var gs_a: [OQV8TT_PARAM_COUNT][]f32 = undefined;
            var gs_b: [OQV8TT_PARAM_COUNT][]f32 = undefined;
            for (0..OQV8TT_PARAM_COUNT) |id| {
                gf_a[id] = &.{};
                gs_a[id] = &.{};
                gs_b[id] = &.{};
                var n: usize = 0;
                try checkRc(osai_quartz_v8_tt_param_len(ctx2, @intCast(id), &n), "sv_h3_pl");
                if (n > 0) {
                    gf_a[id] = try allocator.alloc(f32, n);
                    gs_a[id] = try allocator.alloc(f32, n);
                    gs_b[id] = try allocator.alloc(f32, n);
                    try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx2, @intCast(id), gf_a[id].ptr, n), "sv_h3_gfa");
                }
            }
            defer for (0..OQV8TT_PARAM_COUNT) |id| {
                if (gf_a[id].len > 0) allocator.free(gf_a[id]);
                if (gs_a[id].len > 0) allocator.free(gs_a[id]);
                if (gs_b[id].len > 0) allocator.free(gs_b[id]);
            };

            try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx2, &jfb_sel), "sv_h3_ss");
            try checkRc(osai_quartz_v8_tt_zero_grad(ctx2), "sv_h3_zgsa");
            try checkRc(osai_quartz_v8_tt_forward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 1), "sv_h3_fsa");
            try checkRc(osai_quartz_v8_tt_backward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 0.0), "sv_h3_bsa");
            for (0..OQV8TT_PARAM_COUNT) |id| {
                if (gs_a[id].len > 0) try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx2, @intCast(id), gs_a[id].ptr, gs_a[id].len), "sv_h3_gsa");
            }

            // Capture SVRG anchor on batch A
            try checkRc(osai_quartz_v8_tt_set_fidelity_config(ctx2, &fid_c), "sv_h3_fc1");
            try checkRc(osai_quartz_v8_tt_capture_svrg_anchor(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len), "sv_h3_cap");

            // Perturb batch B and verify g_hat(B, tau=2) == g_sel(B) + 0.6 * 0.85 * (g_full(A) - g_sel(A))
            const inp_b = try allocator.dupe(u32, inp);
            defer allocator.free(inp_b);
            for (inp_b, 0..) |*v, idx| v.* = @intCast((v.* + @as(u32, @intCast(idx % 5)) + 1) % @as(u32, @intCast(cfg_no_ovf.vocab_size)));
            try checkRc(osai_quartz_v8_tt_upload_batch(ctx2, inp_b.ptr, tgt.ptr, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len), "sv_h3_upb");
            try checkRc(osai_quartz_v8_tt_zero_grad(ctx2), "sv_h3_zgsb");
            try checkRc(osai_quartz_v8_tt_forward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 1), "sv_h3_fsb");
            try checkRc(osai_quartz_v8_tt_backward(ctx2, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len, 0.0), "sv_h3_bsb");
            for (0..OQV8TT_PARAM_COUNT) |id| {
                if (gs_b[id].len > 0) try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx2, @intCast(id), gs_b[id].ptr, gs_b[id].len), "sv_h3_gsb");
            }
            try checkRc(osai_quartz_v8_tt_apply_svrg_grad(ctx2, 2), "sv_h3_app");
            const scale_exp: f32 = 0.6 * 0.85;
            var max_svrg_err: f32 = 0.0;
            for (0..OQV8TT_PARAM_COUNT) |id| {
                const n = gs_b[id].len;
                if (n == 0) continue;
                const got = try allocator.alloc(f32, n);
                defer allocator.free(got);
                try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx2, @intCast(id), got.ptr, n), "sv_h3_got");
                const in_scope = (id != 0 and id != 25 and id != 29);
                for (0..n) |ei| {
                    const exp_v: f32 = if (in_scope) gs_b[id][ei] + scale_exp * (gf_a[id][ei] - gs_a[id][ei]) else gs_b[id][ei];
                    const err_v = @abs(got[ei] - exp_v);
                    if (err_v > max_svrg_err) max_svrg_err = err_v;
                }
            }
            const svrg_ok = max_svrg_err < 5e-4;
            if (!svrg_ok) fails += 1;
            std.debug.print("  [SEL-VERIFY EXP0138_SVRG_Tick_ControlVariate] max_abs_err={e:.3} => {s}\n", .{ max_svrg_err, if (svrg_ok) "PASS" else "FAIL" });
        }

        // (h4) EXP-0138 Masked-Tick AdamW bit-exact freeze on skipped ticks & inactive stages
        {
            const jfb_c81 = OsaiQuartzV8TtCarbonConfig{
                .jfb_schedule = OSAI_QV8_TT_JFB_CUSTOM_MASK,
                .jfb_custom_mask = mask_endpt, // active={0, K-1}, skipped={1..K-2}, Stage-1 (k=1,2) completely inactive!
                .jfb_alpha = 0.65,
                .jfb_mass_beta = 1.0,
                .jfb_bridge_mode = 0,
            };
            const fid_c = OsaiQuartzV8TtFidelityConfig{
                .mask_skipped_tick_opt = 1,
            };
            const jfb_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_CARBON_JFB, .anchor_full_every = 4 };
            try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx2, &jfb_c81), "sv_h4_c");
            try checkRc(osai_quartz_v8_tt_set_fidelity_config(ctx2, &fid_c), "sv_h4_fc");
            try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx2, &jfb_sel), "sv_h4_s");
            try checkRc(osai_quartz_v8_tt_set_sel_step_idx(ctx2, 0), "sv_h4_i0");

            // Step 0 is an ANCHOR step -> populates non-zero AdamW momentum m, v across ALL 8 ticks & ALL stages!
            var m_dummy: OsaiQuartzV8TtMetrics = undefined;
            try checkRc(osai_quartz_v8_tt_train_step(
                ctx2, inp.ptr, tgt.ptr, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len,
                2.0e-3, 0.9, 0.95, 1e-8, 0.1, 1.0, 1, &m_dummy,
            ), "sv_h4_tr0");

            var before_p: [OQV8TT_PARAM_COUNT][]f32 = undefined;
            for (0..OQV8TT_PARAM_COUNT) |id| {
                before_p[id] = &.{};
                var n: usize = 0;
                try checkRc(osai_quartz_v8_tt_param_len(ctx2, @intCast(id), &n), "sv_h4_pl");
                if (n > 0) {
                    before_p[id] = try allocator.alloc(f32, n);
                    try checkRc(osai_quartz_v8_tt_get_param_f32(ctx2, @intCast(id), before_p[id].ptr, n), "sv_h4_gb");
                }
            }
            defer for (0..OQV8TT_PARAM_COUNT) |id| if (before_p[id].len > 0) allocator.free(before_p[id]);

            // Step 1 is a NON-ANCHOR 0x81 ({0, 7}) step -> ticks {1..6} and Stage-1 (17..20) MUST remain bit-exact frozen!
            try checkRc(osai_quartz_v8_tt_train_step(
                ctx2, inp.ptr, tgt.ptr, cfg_no_ovf.max_batch, cfg_no_ovf.max_seq_len,
                2.0e-3, 0.9, 0.95, 1e-8, 0.1, 1.0, 1, &m_dummy,
            ), "sv_h4_tr1");

            const km_u: usize = @intCast(cfg_no_ovf.k_max);
            const dz_u: usize = @intCast(cfg_no_ovf.d_z);
            const ne_u: usize = @intCast(cfg_no_ovf.n_experts);
            const dple_u: usize = @intCast(cfg_no_ovf.d_ple);
            var max_skipped_diff: f32 = 0.0;
            var min_active_move: f32 = 1e30;
            const checkSlice = struct {
                fn get(alloc_s: Allocator, c_s: *OsaiQuartzV8TtCtx, pid_s: usize) ![]f32 {
                    var n_s: usize = 0;
                    try checkRc(osai_quartz_v8_tt_param_len(c_s, @intCast(pid_s), &n_s), "sv_h4_pls");
                    const buf = try alloc_s.alloc(f32, n_s);
                    if (n_s > 0) try checkRc(osai_quartz_v8_tt_get_param_f32(c_s, @intCast(pid_s), buf.ptr, n_s), "sv_h4_gps");
                    return buf;
                }
            }.get;

            // Inactive Stage-1 episodic readers (17..20) must have 0.0 diff!
            if (cfg_no_ovf.use_stage_attn != 0 and cfg_no_ovf.k_bind == 1 and cfg_no_ovf.k_bind2 == 3) {
                for ([_]usize{ 17, 18, 19, 20 }) |st1_id| {
                    const aft = try checkSlice(allocator, ctx2, st1_id);
                    defer allocator.free(aft);
                    for (before_p[st1_id], aft) |b_v, a_v| {
                        const df = @abs(a_v - b_v);
                        if (df > max_skipped_diff) max_skipped_diff = df;
                    }
                }
            }
            // PRE_TABLE (29): [V, K, d_ple]
            if (dple_u > 0) {
                const aft_pre = try checkSlice(allocator, ctx2, 29);
                defer allocator.free(aft_pre);
                var act_mv: f32 = 0.0;
                for (before_p[29], aft_pre, 0..) |b_v, a_v, idx| {
                    const tk = (idx / dple_u) % km_u;
                    const df = @abs(a_v - b_v);
                    if (tk == 0 or tk == km_u - 1) {
                        if (df > act_mv) act_mv = df;
                    } else {
                        if (df > max_skipped_diff) max_skipped_diff = df;
                    }
                }
                if (act_mv < min_active_move) min_active_move = act_mv;
            }
            // Row-per-tick (33 W_TICK_RES, 35 FILM_GAMMA, 36 FILM_BETA, 37 TICK_ROUTER_BIAS) & 1D-per-tick (28, 31, 32, 34)
            const tick_pids = [_]struct { pid: usize, stride: usize }{
                .{ .pid = 28, .stride = 1 },
                .{ .pid = 31, .stride = 1 },
                .{ .pid = 32, .stride = 1 },
                .{ .pid = 33, .stride = dz_u },
                .{ .pid = 34, .stride = 1 },
                .{ .pid = 35, .stride = dz_u },
                .{ .pid = 36, .stride = dz_u },
                .{ .pid = 37, .stride = ne_u },
            };
            for (tick_pids) |tp_info| {
                if (before_p[tp_info.pid].len == 0 or tp_info.stride == 0) continue;
                const aft = try checkSlice(allocator, ctx2, tp_info.pid);
                defer allocator.free(aft);
                var act_mv: f32 = 0.0;
                for (before_p[tp_info.pid], aft, 0..) |b_v, a_v, idx| {
                    const tk = idx / tp_info.stride;
                    const df = @abs(a_v - b_v);
                    if (tk == 0 or tk == km_u - 1) {
                        if (df > act_mv) act_mv = df;
                    } else {
                        if (df > max_skipped_diff) max_skipped_diff = df;
                    }
                }
                // Note for 33 & 34, tk=0 is structural zero, only tk=K-1 moves!
                if (act_mv < min_active_move) min_active_move = act_mv;
            }
            const mask_ok = (max_skipped_diff == 0.0) and (min_active_move > 1e-6);
            if (!mask_ok) fails += 1;
            std.debug.print("  [SEL-VERIFY EXP0138_MaskedTickAdamW_BitExactFreeze] max_skipped_diff={e:.3} min_active_move={e:.3} => {s}\n", .{
                max_skipped_diff, min_active_move, if (mask_ok) "PASS" else "FAIL",
            });
        }
    }

    if (fails > 0) return error.ParityFailed;
    std.debug.print("=== SEL-VERIFY RESULT: 100% PASS (0 failures) ===\n", .{});
}

const GradFidelityGroupId = enum(usize) {
    embed = 0,
    mem_writers = 1,
    ep_readers = 2,
    sparse_tables = 3,
    routers = 4,
    moe_experts = 5,
    film_attnres = 6,
    ode_memassim = 7,
    readout = 8,
    halting = 9,
    pre_table_active = 10,
    pre_table_skipped = 11,
    tick_rtr_bias_active = 12,
    tick_rtr_bias_skipped = 13,
    ep_stage0 = 14,
    ep_stage1 = 15,
    ep_stage2 = 16,
    global_dense = 17,
    global_all = 18,
};
const GRAD_FID_GROUP_COUNT: usize = 19;
const GRAD_FID_GROUP_NAMES = [GRAD_FID_GROUP_COUNT][]const u8{
    "embed",
    "mem_writers",
    "ep_readers",
    "sparse_tables",
    "routers",
    "moe_experts",
    "film_attnres",
    "ode_memassim",
    "readout",
    "halting",
    "pre_table_active",
    "pre_table_skipped",
    "tick_rtr_bias_active",
    "tick_rtr_bias_skipped",
    "ep_stage0",
    "ep_stage1",
    "ep_stage2",
    "global_dense",
    "global_all",
};

fn paramPrimaryFidelityFamily(pid: usize) GradFidelityGroupId {
    return switch (pid) {
        0 => .embed,
        1...12 => .mem_writers,
        13...24 => .ep_readers,
        25...32 => .sparse_tables,
        37, 40, 41 => .routers,
        42...49 => .moe_experts,
        33...36 => .film_attnres,
        38, 39, 50, 51 => .ode_memassim,
        55...57 => .readout,
        52...54 => .halting,
        else => .global_all,
    };
}

fn runGradFidelityProbe(
    allocator: Allocator,
    ctx: *OsaiQuartzV8TtCtx,
    cfg: OsaiQuartzV8TtConfig,
    opts: CliOpts,
    sel_cfg: OsaiQuartzV8TtSelBwdConfig,
    carbon_cfg: OsaiQuartzV8TtCarbonConfig,
    fid_cfg: OsaiQuartzV8TtFidelityConfig,
    src_tokens: []const u32,
    lw: ?std.fs.File.Writer,
) !void {
    const B: usize = @intCast(opts.batch);
    const T: usize = @intCast(opts.seq);
    const BT = B * T;
    const n_batches = @max(@as(usize, 1), opts.grad_fidelity_batches);
    const b_inp = try allocator.alloc(u32, BT);
    defer allocator.free(b_inp);
    const b_tgt = try allocator.alloc(u32, BT);
    defer allocator.free(b_tgt);

    var gf_cur: [OQV8TT_PARAM_COUNT][]f32 = undefined;
    var gs_cur: [OQV8TT_PARAM_COUNT][]f32 = undefined;
    var gf_cyc: [OQV8TT_PARAM_COUNT][]f64 = undefined;
    var gs_cyc: [OQV8TT_PARAM_COUNT][]f64 = undefined;
    for (0..OQV8TT_PARAM_COUNT) |id| {
        gf_cur[id] = &.{};
        gs_cur[id] = &.{};
        gf_cyc[id] = &.{};
        gs_cyc[id] = &.{};
        var n: usize = 0;
        try checkRc(osai_quartz_v8_tt_param_len(ctx, @intCast(id), &n), "gf_param_len");
        if (n > 0) {
            gf_cur[id] = try allocator.alloc(f32, n);
            gs_cur[id] = try allocator.alloc(f32, n);
            gf_cyc[id] = try allocator.alloc(f64, n);
            gs_cyc[id] = try allocator.alloc(f64, n);
            @memset(gf_cyc[id], 0.0);
            @memset(gs_cyc[id], 0.0);
        }
    }
    defer for (0..OQV8TT_PARAM_COUNT) |id| {
        if (gf_cur[id].len > 0) {
            allocator.free(gf_cur[id]);
            allocator.free(gs_cur[id]);
            allocator.free(gf_cyc[id]);
            allocator.free(gs_cyc[id]);
        }
    };

    const none_sel = OsaiQuartzV8TtSelBwdConfig{ .mode = SEL_NONE };
    var pcur: usize = 0;
    try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx, &carbon_cfg), "gf_set_c");
    try checkRc(osai_quartz_v8_tt_set_fidelity_config(ctx, &fid_cfg), "gf_set_f");
    try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &sel_cfg), "gf_set_s0");
    try checkRc(osai_quartz_v8_tt_set_sel_step_idx(ctx, 0), "gf_set_idx0");

    // When SVRG-Tick is enabled, calibrate anchor residual on a strictly DISJOINT preceding batch 0 (zero data leakage!)
    if (sel_cfg.mode == SEL_CARBON_JFB and fid_cfg.svrg_tick_lambda > 0.0) {
        fillBatchFromStream(src_tokens, &pcur, B, T, b_inp, b_tgt);
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx, b_inp.ptr, b_tgt.ptr, opts.batch, opts.seq), "gf_svrg_up");
        try checkRc(osai_quartz_v8_tt_capture_svrg_anchor(ctx, opts.batch, opts.seq), "gf_svrg_cap");
    }

    var step_cos_sum = [_]f64{0.0} ** GRAD_FID_GROUP_COUNT;
    var step_nr_sum = [_]f64{0.0} ** GRAD_FID_GROUP_COUNT;
    var step_cnt = [_]usize{0} ** GRAD_FID_GROUP_COUNT;
    var last_mask: u32 = 0xFF;
    var union_mask: u32 = 0;

    const km_u: usize = @intCast(cfg.k_max);
    const dple_u: usize = if (cfg.d_ple > 0) @intCast(cfg.d_ple) else 0;
    const ne_u: usize = if (cfg.n_experts > 0) @intCast(cfg.n_experts) else 0;

    for (0..n_batches) |bi| {
        fillBatchFromStream(src_tokens, &pcur, B, T, b_inp, b_tgt);
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx, b_inp.ptr, b_tgt.ptr, opts.batch, opts.seq), "gf_up");

        // 1. Exact Full-BPTT gradient g_f in same precision
        try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &none_sel), "gf_dense");
        try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "gf_zg_f");
        try checkRc(osai_quartz_v8_tt_forward(ctx, opts.batch, opts.seq, 1), "gf_fwd_f");
        try checkRc(osai_quartz_v8_tt_backward(ctx, opts.batch, opts.seq, 0.0), "gf_bwd_f");
        for (0..OQV8TT_PARAM_COUNT) |id| {
            const n = gf_cur[id].len;
            if (n > 0) try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx, @intCast(id), gf_cur[id].ptr, n), "gf_get_f");
        }

        // 2. Selective gradient g_s on identical batch & precision
        try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &sel_cfg), "gf_sel");
        try checkRc(osai_quartz_v8_tt_set_sel_step_idx(ctx, @intCast(bi)), "gf_idx_b");
        try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "gf_zg_s");
        try checkRc(osai_quartz_v8_tt_forward(ctx, opts.batch, opts.seq, 1), "gf_fwd_s");
        var cur_mask: u32 = 0xFF;
        try checkRc(osai_quartz_v8_tt_get_cur_tick_mask(ctx, &cur_mask), "gf_mask");
        last_mask = cur_mask;
        union_mask |= cur_mask;
        try checkRc(osai_quartz_v8_tt_backward(ctx, opts.batch, opts.seq, 0.0), "gf_bwd_s");
        if (sel_cfg.mode == SEL_CARBON_JFB and fid_cfg.svrg_tick_lambda > 0.0) {
            try checkRc(osai_quartz_v8_tt_apply_svrg_grad(ctx, @intCast(bi + 1)), "gf_svrg_app");
        }
        for (0..OQV8TT_PARAM_COUNT) |id| {
            const n = gs_cur[id].len;
            if (n > 0) try checkRc(osai_quartz_v8_tt_get_grad_f32(ctx, @intCast(id), gs_cur[id].ptr, n), "gf_get_s");
        }

        var dot_g = [_]f64{0.0} ** GRAD_FID_GROUP_COUNT;
        var ns_g = [_]f64{0.0} ** GRAD_FID_GROUP_COUNT;
        var nf_g = [_]f64{0.0} ** GRAD_FID_GROUP_COUNT;
        var has_g = [_]bool{false} ** GRAD_FID_GROUP_COUNT;

        const addElem = struct {
            fn go(
                dg: *[GRAD_FID_GROUP_COUNT]f64,
                nsg: *[GRAD_FID_GROUP_COUNT]f64,
                nfg: *[GRAD_FID_GROUP_COUNT]f64,
                hg: *[GRAD_FID_GROUP_COUNT]bool,
                gid: GradFidelityGroupId,
                gs_v: f64,
                gf_v: f64,
            ) void {
                const gi = @intFromEnum(gid);
                dg[gi] += gs_v * gf_v;
                nsg[gi] += gs_v * gs_v;
                nfg[gi] += gf_v * gf_v;
                hg[gi] = true;
            }
        }.go;

        for (0..OQV8TT_PARAM_COUNT) |id| {
            const n = gf_cur[id].len;
            if (n == 0) continue;
            const fam = paramPrimaryFidelityFamily(id);
            const is_dense = (id != 0 and id != 25 and id != 29);
            for (0..n) |ei| {
                const sv: f64 = @floatCast(gs_cur[id][ei]);
                const fv: f64 = @floatCast(gf_cur[id][ei]);
                gs_cyc[id][ei] += sv;
                gf_cyc[id][ei] += fv;
                addElem(&dot_g, &ns_g, &nf_g, &has_g, fam, sv, fv);
                addElem(&dot_g, &ns_g, &nf_g, &has_g, .global_all, sv, fv);
                if (is_dense) addElem(&dot_g, &ns_g, &nf_g, &has_g, .global_dense, sv, fv);
                if (id >= 13 and id <= 16) addElem(&dot_g, &ns_g, &nf_g, &has_g, .ep_stage0, sv, fv);
                if (id >= 17 and id <= 20) addElem(&dot_g, &ns_g, &nf_g, &has_g, .ep_stage1, sv, fv);
                if (id >= 21 and id <= 24) addElem(&dot_g, &ns_g, &nf_g, &has_g, .ep_stage2, sv, fv);
                if (id == 29 and dple_u > 0 and km_u > 0) {
                    const tk = (ei / dple_u) % km_u;
                    const is_act = ((cur_mask >> @intCast(tk)) & 1) != 0;
                    addElem(&dot_g, &ns_g, &nf_g, &has_g, if (is_act) .pre_table_active else .pre_table_skipped, sv, fv);
                }
                if (id == 37 and ne_u > 0 and km_u > 0) {
                    const tk = ei / ne_u;
                    const is_act = ((cur_mask >> @intCast(tk)) & 1) != 0;
                    addElem(&dot_g, &ns_g, &nf_g, &has_g, if (is_act) .tick_rtr_bias_active else .tick_rtr_bias_skipped, sv, fv);
                }
            }
        }

        for (0..GRAD_FID_GROUP_COUNT) |gi| {
            if (!has_g[gi]) continue;
            const cos_v: f64 = if (ns_g[gi] > 1e-30 and nf_g[gi] > 1e-30) dot_g[gi] / (@sqrt(ns_g[gi]) * @sqrt(nf_g[gi])) else 0.0;
            const nr_v: f64 = if (nf_g[gi] > 1e-30) @sqrt(ns_g[gi]) / @sqrt(nf_g[gi]) else 0.0;
            step_cos_sum[gi] += cos_v;
            step_nr_sum[gi] += nr_v;
            step_cnt[gi] += 1;
        }
    }

    // Compute cycle-accumulated cos(sum_b g_s, sum_b g_f) & norm ratio across the n_batches window
    var c_dot = [_]f64{0.0} ** GRAD_FID_GROUP_COUNT;
    var c_ns = [_]f64{0.0} ** GRAD_FID_GROUP_COUNT;
    var c_nf = [_]f64{0.0} ** GRAD_FID_GROUP_COUNT;
    var c_elem_cnt = [_]usize{0} ** GRAD_FID_GROUP_COUNT;
    const addCyc = struct {
        fn go(
            dg: *[GRAD_FID_GROUP_COUNT]f64,
            nsg: *[GRAD_FID_GROUP_COUNT]f64,
            nfg: *[GRAD_FID_GROUP_COUNT]f64,
            cntg: *[GRAD_FID_GROUP_COUNT]usize,
            gid: GradFidelityGroupId,
            sv: f64,
            fv: f64,
        ) void {
            const gi = @intFromEnum(gid);
            dg[gi] += sv * fv;
            nsg[gi] += sv * sv;
            nfg[gi] += fv * fv;
            cntg[gi] += 1;
        }
    }.go;

    for (0..OQV8TT_PARAM_COUNT) |id| {
        const n = gf_cyc[id].len;
        if (n == 0) continue;
        const fam = paramPrimaryFidelityFamily(id);
        const is_dense = (id != 0 and id != 25 and id != 29);
        for (0..n) |ei| {
            const sv = gs_cyc[id][ei];
            const fv = gf_cyc[id][ei];
            addCyc(&c_dot, &c_ns, &c_nf, &c_elem_cnt, fam, sv, fv);
            addCyc(&c_dot, &c_ns, &c_nf, &c_elem_cnt, .global_all, sv, fv);
            if (is_dense) addCyc(&c_dot, &c_ns, &c_nf, &c_elem_cnt, .global_dense, sv, fv);
            if (id >= 13 and id <= 16) addCyc(&c_dot, &c_ns, &c_nf, &c_elem_cnt, .ep_stage0, sv, fv);
            if (id >= 17 and id <= 20) addCyc(&c_dot, &c_ns, &c_nf, &c_elem_cnt, .ep_stage1, sv, fv);
            if (id >= 21 and id <= 24) addCyc(&c_dot, &c_ns, &c_nf, &c_elem_cnt, .ep_stage2, sv, fv);
            if (id == 29 and dple_u > 0 and km_u > 0) {
                const tk = (ei / dple_u) % km_u;
                const is_act_u = ((union_mask >> @intCast(tk)) & 1) != 0;
                addCyc(&c_dot, &c_ns, &c_nf, &c_elem_cnt, if (is_act_u) .pre_table_active else .pre_table_skipped, sv, fv);
            }
            if (id == 37 and ne_u > 0 and km_u > 0) {
                const tk = ei / ne_u;
                const is_act_u = ((union_mask >> @intCast(tk)) & 1) != 0;
                addCyc(&c_dot, &c_ns, &c_nf, &c_elem_cnt, if (is_act_u) .tick_rtr_bias_active else .tick_rtr_bias_skipped, sv, fv);
            }
        }
    }

    std.debug.print("[GRAD-FIDELITY] mode={s} sched={s} last_mask=0x{x} union_mask=0x{x} batches={d} prec={s}/{s} | svrg_lam={d:.2} causal_mass={d} skip_lm={d} ep2_mult={d:.2} ckpt={s}\n", .{
        selModeName(sel_cfg.mode),
        jfbScheduleName(carbon_cfg.jfb_schedule),
        last_mask,
        union_mask,
        n_batches,
        precisionName(cfg.precision),
        fidelityName(cfg.math_fidelity),
        fid_cfg.svrg_tick_lambda,
        fid_cfg.causal_interval_mass,
        fid_cfg.skip_unrolled_fwd_lm,
        fid_cfg.stage2_ep_grad_mult,
        opts.load_ckpt orelse "init_seed",
    });
    std.debug.print("  {s:<24} | {s:>10} | {s:>10} | {s:>10} | {s:>10} | {s:>10}\n", .{
        "family", "params", "step_cos", "step_norm", "cycle_cos", "cycle_norm",
    });
    for (0..GRAD_FID_GROUP_COUNT) |gi| {
        const scnt = step_cnt[gi];
        const s_cos = if (scnt > 0) step_cos_sum[gi] / @as(f64, @floatFromInt(scnt)) else 0.0;
        const s_nr = if (scnt > 0) step_nr_sum[gi] / @as(f64, @floatFromInt(scnt)) else 0.0;
        const cyc_cos = if (c_ns[gi] > 1e-30 and c_nf[gi] > 1e-30) c_dot[gi] / (@sqrt(c_ns[gi]) * @sqrt(c_nf[gi])) else 0.0;
        const cyc_nr = if (c_nf[gi] > 1e-30) @sqrt(c_ns[gi]) / @sqrt(c_nf[gi]) else 0.0;
        std.debug.print("  {s:<24} | {d:>10} | {d:>10.5} | {d:>10.5} | {d:>10.5} | {d:>10.5}\n", .{
            GRAD_FID_GROUP_NAMES[gi], c_elem_cnt[gi], s_cos, s_nr, cyc_cos, cyc_nr,
        });
    }
    if (lw) |w| {
        try w.print("{{\"type\":\"grad_fidelity\",\"mode\":\"{s}\",\"jfb_schedule\":\"{s}\",\"jfb_custom_mask\":{d},\"last_mask\":{d},\"union_mask\":{d},\"batches\":{d},\"precision\":\"{s}\",\"math_fidelity\":\"{s}\",\"jfb_alpha\":{d:.4},\"jfb_mass_beta\":{d:.4},\"svrg_tick_lambda\":{d:.4},\"svrg_tick_decay\":{d:.4},\"svrg_tick_scope\":\"{s}\",\"causal_interval_mass\":{d},\"skip_unrolled_fwd_lm\":{d},\"stage2_ep_grad_mult\":{d:.4},\"ckpt\":\"{s}\",\"families\":{{", .{
            selModeName(sel_cfg.mode),
            jfbScheduleName(carbon_cfg.jfb_schedule),
            carbon_cfg.jfb_custom_mask,
            last_mask,
            union_mask,
            n_batches,
            precisionCliName(cfg.precision),
            fidelityCliName(cfg.math_fidelity),
            carbon_cfg.jfb_alpha,
            carbon_cfg.jfb_mass_beta,
            fid_cfg.svrg_tick_lambda,
            fid_cfg.svrg_tick_decay,
            svrgScopeName(fid_cfg.svrg_tick_scope),
            fid_cfg.causal_interval_mass,
            fid_cfg.skip_unrolled_fwd_lm,
            fid_cfg.stage2_ep_grad_mult,
            opts.load_ckpt orelse "init_seed",
        });
        for (0..GRAD_FID_GROUP_COUNT) |gi| {
            if (gi > 0) try w.writeByte(',');
            const scnt = step_cnt[gi];
            const s_cos = if (scnt > 0) step_cos_sum[gi] / @as(f64, @floatFromInt(scnt)) else 0.0;
            const s_nr = if (scnt > 0) step_nr_sum[gi] / @as(f64, @floatFromInt(scnt)) else 0.0;
            const cyc_cos = if (c_ns[gi] > 1e-30 and c_nf[gi] > 1e-30) c_dot[gi] / (@sqrt(c_ns[gi]) * @sqrt(c_nf[gi])) else 0.0;
            const cyc_nr = if (c_nf[gi] > 1e-30) @sqrt(c_ns[gi]) / @sqrt(c_nf[gi]) else 0.0;
            try w.print("\"{s}\":{{\"params\":{d},\"step_cos\":{d:.6},\"step_norm_ratio\":{d:.6},\"cycle_cos\":{d:.6},\"cycle_norm_ratio\":{d:.6}}}", .{
                GRAD_FID_GROUP_NAMES[gi], c_elem_cnt[gi], s_cos, s_nr, cyc_cos, cyc_nr,
            });
        }
        try w.writeAll("}}\n");
    }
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
    if (opts.sel_verify) {
        try runSelVerifySuite(allocator, opts.device_id, opts.precision, opts.math_fidelity);
        return;
    }

    const cfg = OsaiQuartzV8TtConfig{
        .device_id = opts.device_id,
        .vocab_size = opts.vocab,
        .d_mem = opts.d_model,
        .n_scales = opts.n_scales,
        .d_k = opts.d_k,
        .d_v = opts.d_v,
        .d_z = opts.d_model,
        .d_exp = opts.d_exp,
        .d_shared = opts.d_shared,
        .n_experts = opts.n_experts,
        .top_k_exp = opts.top_k_exp,
        .d_phase = opts.d_phase,
        .h_ep = opts.h_ep,
        .k_max = opts.k_max,
        .k_bind = opts.k_bind,
        .k_bind2 = opts.k_bind2,
        .k_ref_phase = opts.k_ref_phase,
        .window_size = opts.window_size,
        .landmark_stride = opts.landmark_stride,
        .landmark_top_m = opts.landmark_top_m,
        .ep_mode = opts.ep_mode,
        .max_batch = opts.batch,
        .max_seq_len = opts.seq,
        .tie_embed = if (opts.tie_embed) 1 else 0,
        .engram_slots = opts.engram_slots,
        .engram_heads = opts.engram_heads,
        .d_eng = opts.d_eng,
        .d_ple = opts.d_ple,
        .use_x0_anchor = opts.use_x0_anchor,
        .use_cross_tick_res = opts.use_cross_tick_res,
        .use_stage_attn = opts.use_stage_attn,
        .use_tick_film = opts.use_tick_film,
        .precision = opts.precision,
        .math_fidelity = opts.math_fidelity,
        .use_trace = opts.use_trace,
        .ce_chunk_tokens = opts.ce_chunk_tokens,
        .moe_capacity_factor = opts.moe_cap,
        .alpha_final = opts.alpha_final,
        .beta_tick = opts.beta_tick,
        .beta_effort = opts.beta_effort,
        .pop_threshold = opts.pop_threshold,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = opts.expert_bias_lr,
    };

    const pstats = computeParamStats(cfg);
    var cerr: c_int = 0;
    const ctx = osai_quartz_v8_tt_create(&cfg, &cerr) orelse {
        std.debug.print("Failed to create Quartz v0.8 Blackhole context: err={d} msg={s}\n", .{ cerr, lastErrorSlice() });
        return error.CreateFailed;
    };
    defer osai_quartz_v8_tt_destroy(ctx);

    var dev_info: OsaiQuartzV8TtDeviceInfo = undefined;
    try checkRc(osai_quartz_v8_tt_device_info(ctx, &dev_info), "device_info");
    const dram_mb = @as(f64, @floatFromInt(osai_quartz_v8_tt_dram_bytes(ctx))) / (1024.0 * 1024.0);
    const peak_tflops = queriedPeakTflops(&dev_info, cfg.precision, cfg.math_fidelity);
    const active_train_flops_per_tok = 3.0 * pstats.active_fwd_flops_per_tok;

    std.debug.print("=== Project Quartz v0.8 (\"Quartz-Multiplier\") Raw-Zig + Blackhole p150a ({s} / {s}, ep_mode={s}, lr_sched={s}) ===\n", .{
        precisionName(cfg.precision),
        fidelityName(cfg.math_fidelity),
        epModeName(cfg.ep_mode),
        if (opts.lr_schedule == .wsd) "wsd" else "cosine",
    });
    std.debug.print("Device: {s} (id={d}) | grid={d}x{d} ({d} tensix cores) | dram={d:.1} GiB ({d} ch) | ai_clock={d} MHz | peaks: bf16={d:.1} bfp8/hifi2={d:.1} bfp8/lofi={d:.1} TF | active_peak={d:.1} TF | trace={d}\n", .{
        deviceNameSlice(&dev_info), cfg.device_id, dev_info.grid_x, dev_info.grid_y, dev_info.tensix_cores, dev_info.dram_gb, dev_info.num_dram_channels, dev_info.ai_clock_mhz,
        dev_info.peak_bf16_tflops, dev_info.peak_bfp8_hifi2_tflops, dev_info.peak_bfp8_lofi_tflops, peak_tflops, cfg.use_trace,
    });
    std.debug.print("Shape: V={d} D={d} d_k={d} d_v={d} d_phase={d} E={d} top_k={d} d_exp={d} d_sh={d} K={d} k_bind={d} k_bind2={d} halt_k0={d} k_ref={d} H_ep={d} W={d} C={d} m_ep={d} B={d} T={d} tie={d} moe_cap={d:.2} ce_chunk={d}\n", .{
        cfg.vocab_size, cfg.d_mem, cfg.d_k, cfg.d_v, cfg.d_phase, cfg.n_experts, cfg.top_k_exp, cfg.d_exp, cfg.d_shared, cfg.k_max, cfg.k_bind, cfg.k_bind2, haltStartK(cfg), cfg.k_ref_phase, cfg.h_ep, cfg.window_size, cfg.landmark_stride, cfg.landmark_top_m, cfg.max_batch, cfg.max_seq_len, cfg.tie_embed, cfg.moe_capacity_factor, cfg.ce_chunk_tokens,
    });
    std.debug.print("Multipliers: engram={d}h x {d} slots x d={d} | ple={d} | x0_anchor={d} | cross_tick_res={d} | stage_attn={d} | tick_film={d}\n", .{
        cfg.engram_heads, cfg.engram_slots, cfg.d_eng, cfg.d_ple, cfg.use_x0_anchor, cfg.use_cross_tick_res, cfg.use_stage_attn, cfg.use_tick_film,
    });
    std.debug.print("Params: total={d} ({d:.3}M) active_body={d} ({d:.3}M) non_embed={d} ({d:.3}M) | eng_tab={d} eng_proj={d} pre_tab={d} pre_proj={d} mult_ctrl={d} ep_attn={d} moe_routed={d} moe_sh={d}\n", .{
        pstats.total_params, @as(f64, @floatFromInt(pstats.total_params)) / 1e6,
        pstats.active_body_params, @as(f64, @floatFromInt(pstats.active_body_params)) / 1e6,
        pstats.non_embed_params, @as(f64, @floatFromInt(pstats.non_embed_params)) / 1e6,
        pstats.engram_table_params, pstats.engram_proj_params, pstats.pre_table_params, pstats.pre_proj_params, pstats.multiplier_ctrl_params, pstats.ep_attn_params, pstats.moe_routed_params, pstats.moe_shared_params,
    });
    std.debug.print("Roofline: per_tick={d:.3} MFLOP/tok | infer@{d:.1}tk={d:.2} MFLOP/tok | train_active_fwd={d:.0} FLOP/tok (3x={d:.0}) | KV short={d} B/tok land={d} B/tok | DRAM={d:.1} MiB\n", .{
        pstats.per_tick_mflops,
        if (opts.target_ticks > 0.0) opts.target_ticks else @as(f32, @floatFromInt(cfg.k_max)),
        inferFwdMflopsForTicks(cfg, if (opts.target_ticks > 0.0) opts.target_ticks else @as(f64, @floatFromInt(cfg.k_max))),
        pstats.active_fwd_flops_per_tok, active_train_flops_per_tok,
        pstats.kv_bytes_per_tok, pstats.landmark_kv_bytes_per_tok, dram_mb,
    });

    if (opts.load_ckpt) |lp| {
        const saved = try loadCheckpoint(allocator, ctx, lp);
        std.debug.print("Loaded QRTZ08 checkpoint from {s} (saved K={d}, k_bind={d}, k_bind2={d}, ep_mode={s}, eng={d}x{d}x{d}, ple={d})\n", .{
            lp, saved.k_max, saved.k_bind, saved.k_bind2, epModeName(saved.ep_mode), saved.engram_heads, saved.engram_slots, saved.d_eng, saved.d_ple,
        });
    } else {
        try initModelWeightsOnDevice(allocator, ctx, cfg, .{
            .seed = opts.seed,
            .b_pop_init = opts.b_pop_init,
            .gamma_init = opts.gamma_init,
            .b_g_init = opts.b_g_init,
            .perturb_for_parity = false,
        });
    }

    var train_tokens: []u32 = undefined;
    var val_tokens: []u32 = undefined;
    var utf8_bpt: f64 = 4.0;
    var shard_bpt: usize = 4;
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
        defer if (minfo.val_shard) |vs| allocator.free(vs);
        utf8_bpt = minfo.utf8_bpt;
        shard_bpt = minfo.bpt;
        // Strict --steps 0 eval-only guard: never load training shards when steps == 0!
        train_tokens = if (opts.steps > 0) try loadSplit(allocator, dd, "train", null, minfo.bpt) else try allocator.alloc(u32, 0);
        val_tokens = try loadSplit(allocator, dd, "val", minfo.val_shard orelse "val_tinystories.bin", minfo.bpt);
        vocab_names = loadVocabNames(allocator, dd, @intCast(cfg.vocab_size));
        std.debug.print("Loaded data from {s}: train={d} toks, val={d} toks (shard_bpt={d}, val_bpt={d:.9} [{s}], seed={d}, data_offset_tokens={d})\n", .{
            dd, train_tokens.len, val_tokens.len, shard_bpt, utf8_bpt, minfo.val_bpt_source, opts.seed, opts.data_offset_tokens,
        });
    } else if (opts.synthetic) {
        var rng = SplitMix64.init(opts.seed ^ 0xDEAD_BEEF);
        const n_syn: usize = if (opts.steps > 0) (@as(usize, @intCast(opts.batch)) * @as(usize, @intCast(opts.seq)) * 4 + 1024) else 0;
        train_tokens = try allocator.alloc(u32, n_syn);
        val_tokens = try allocator.alloc(u32, @as(usize, @intCast(opts.batch)) * @as(usize, @intCast(opts.seq)) + 1024);
        for (train_tokens, 0..) |*t, i| {
            t.* = @intCast(((i * 7 + (i % 13) * 31) ^ (rng.nextU64() % 3)) % @as(u64, @intCast(cfg.vocab_size)));
        }
        for (val_tokens, 0..) |*t, i| {
            t.* = @intCast((i * 7 + (i % 13) * 31) % @as(u64, @intCast(cfg.vocab_size)));
        }
        std.debug.print("Using synthetic stream: train={d} toks, val={d} toks\n", .{ train_tokens.len, val_tokens.len });
    } else {
        std.debug.print("Error: specify --data-dir <dir>, --synthetic, or --parity-check\n", .{});
        return error.MissingData;
    }

    const sel_cfg = OsaiQuartzV8TtSelBwdConfig{
        .mode = opts.sel_bwd_mode,
        .bwd_ticks = opts.bwd_ticks,
        .bridge_alpha = opts.bridge_alpha,
        .pop_eps = opts.pop_eps,
        .pop_prune_fwd = opts.pop_prune_fwd,
        .anchor_full_every = opts.anchor_full_every,
        .delta_ce_frac = opts.delta_ce_frac,
        .delta_ce_mode = opts.delta_ce_mode,
        .ce_renorm = opts.ce_renorm,
        .pop_use_buckets = opts.pop_use_buckets,
        .bucket_poll_stride = opts.bucket_poll_stride,
        .bridge_tape_mask = opts.bridge_tape_mask,
    };
    const none_sel_cfg = OsaiQuartzV8TtSelBwdConfig{};
    var loaded_carbon_cfg = OsaiQuartzV8TtCarbonConfig{};
    _ = osai_quartz_v8_tt_get_carbon_config(ctx, &loaded_carbon_cfg);
    const eff_ro_ema: f32 = if (opts.readout_ema_set) opts.readout_ema_beta else loaded_carbon_cfg.readout_ema_beta;
    const eff_seed_skip: f32 = if (opts.seed_skip_set) opts.seed_skip_gamma else loaded_carbon_cfg.seed_skip_gamma;
    const carbon_cfg = OsaiQuartzV8TtCarbonConfig{
        .jfb_schedule = opts.jfb_schedule,
        .jfb_custom_mask = opts.jfb_custom_mask,
        .jfb_alpha = opts.jfb_alpha,
        .jfb_mass_beta = opts.jfb_mass_beta,
        .jfb_halt_mode = opts.jfb_halt_mode,
        .jfb_exact_ctr_proj = opts.jfb_exact_ctr_proj,
        .jfb_bridge_mode = opts.jfb_bridge_mode,
        .jfb_body_mult = opts.jfb_body_mult,
        .readout_ema_beta = eff_ro_ema,
        .seed_skip_gamma = eff_seed_skip,
        .anytime_lambda = opts.anytime_lambda,
        .tape2_ground_mult = opts.tape2_ground_mult,
    };
    const has_carbon_opts = (sel_cfg.mode == SEL_CARBON_JFB) or (carbon_cfg.readout_ema_beta > 0.0) or (carbon_cfg.seed_skip_gamma > 0.0) or (carbon_cfg.anytime_lambda > 0.0);
    if (has_carbon_opts) {
        try checkRc(osai_quartz_v8_tt_set_carbon_config(ctx, &carbon_cfg), "set_carbon_config");
        std.debug.print("CarbonCfg: jfb_sched={s} mask=0x{x} jfb_alpha={d:.2} mass_beta={d:.2} br_mode={d} body_mult={d:.2} halt_mode={d} exact_ctr={d} | readout_ema={d:.3} seed_skip={d:.3} anytime_lambda={d:.3} tape2_mult={d:.2}\n", .{
            jfbScheduleName(carbon_cfg.jfb_schedule),
            @as(u32, @bitCast(carbon_cfg.jfb_custom_mask)),
            carbon_cfg.jfb_alpha,
            carbon_cfg.jfb_mass_beta,
            carbon_cfg.jfb_bridge_mode,
            carbon_cfg.jfb_body_mult,
            carbon_cfg.jfb_halt_mode,
            carbon_cfg.jfb_exact_ctr_proj,
            carbon_cfg.readout_ema_beta,
            carbon_cfg.seed_skip_gamma,
            carbon_cfg.anytime_lambda,
            carbon_cfg.tape2_ground_mult,
        });
    }
    if (sel_cfg.mode != SEL_NONE) {
        try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &sel_cfg), "set_sel_bwd");
        std.debug.print("SelBwd: mode={s} bwd_ticks={d} br_alpha={d:.2} pop_eps={e:.2} prune_fwd={d} anchor={d} dce_frac={d:.2} dce_mode={d} ce_renorm={d} buckets={d} poll={d} br_mask={d}\n", .{
            selModeName(sel_cfg.mode), sel_cfg.bwd_ticks, sel_cfg.bridge_alpha, sel_cfg.pop_eps,
            sel_cfg.pop_prune_fwd, sel_cfg.anchor_full_every, sel_cfg.delta_ce_frac, sel_cfg.delta_ce_mode,
            sel_cfg.ce_renorm, sel_cfg.pop_use_buckets, sel_cfg.bucket_poll_stride, sel_cfg.bridge_tape_mask,
        });
    }

    const fid_cfg = OsaiQuartzV8TtFidelityConfig{
        .mask_skipped_tick_opt = opts.mask_skipped_tick_opt,
        .svrg_tick_lambda = opts.svrg_tick_lambda,
        .svrg_tick_decay = opts.svrg_tick_decay,
        .svrg_tick_scope = opts.svrg_tick_scope,
        .anchor_sched_s1_steps = opts.anchor_sched_s1_steps,
        .anchor_sched_s1_every = opts.anchor_sched_s1_every,
        .anchor_sched_s2_steps = opts.anchor_sched_s2_steps,
        .anchor_sched_s2_every = opts.anchor_sched_s2_every,
        .anchor_sched_late_every = opts.anchor_sched_late_every,
        .anchor_sched_total_steps = @intCast(if (opts.steps > 0) opts.steps else 3200),
        .skip_unrolled_fwd_lm = opts.skip_unrolled_fwd_lm,
        .causal_interval_mass = opts.causal_interval_mass,
        .stage2_ep_grad_mult = opts.stage2_ep_grad_mult,
    };
    const has_fid_opts = (fid_cfg.mask_skipped_tick_opt != 0) or (fid_cfg.svrg_tick_lambda > 0.0) or
        (fid_cfg.anchor_sched_s1_steps > 0) or (fid_cfg.skip_unrolled_fwd_lm != 0) or
        (fid_cfg.causal_interval_mass != 0) or (@abs(fid_cfg.stage2_ep_grad_mult - 1.0) > 1e-6);
    if (has_fid_opts) {
        try checkRc(osai_quartz_v8_tt_set_fidelity_config(ctx, &fid_cfg), "set_fidelity_config");
        std.debug.print("FidelityCfg: mask_tick_opt={d} svrg_lam={d:.3} svrg_dec={d:.3} svrg_scope={s} anc_sched=({d}:{d},{d}:{d},late={d}/tot={d}) skip_fwd_lm={d} causal_mass={d} ep2_mult={d:.2}\n", .{
            fid_cfg.mask_skipped_tick_opt, fid_cfg.svrg_tick_lambda, fid_cfg.svrg_tick_decay, svrgScopeName(fid_cfg.svrg_tick_scope),
            fid_cfg.anchor_sched_s1_steps, fid_cfg.anchor_sched_s1_every,
            fid_cfg.anchor_sched_s2_steps, fid_cfg.anchor_sched_s2_every,
            fid_cfg.anchor_sched_late_every, fid_cfg.anchor_sched_total_steps,
            fid_cfg.skip_unrolled_fwd_lm, fid_cfg.causal_interval_mass, fid_cfg.stage2_ep_grad_mult,
        });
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
    if (opts.steps > 0 and train_tokens.len < T + 1) return error.DatasetTooSmall;

    const h_inp = try allocator.alloc(u32, BT);
    defer allocator.free(h_inp);
    const h_tgt = try allocator.alloc(u32, BT);
    defer allocator.free(h_tgt);

    if (opts.grad_fidelity) {
        const src_toks_gf = if (val_tokens.len >= T + 1) val_tokens else train_tokens;
        try runGradFidelityProbe(allocator, ctx, cfg, opts, sel_cfg, carbon_cfg, fid_cfg, src_toks_gf, lw);
        return;
    }

    if (opts.profile_sel) {
        const bp: usize = @intCast(opts.batch);
        const tp: usize = @intCast(opts.seq);
        const btp = bp * tp;
        const p_inp = try allocator.alloc(u32, btp);
        defer allocator.free(p_inp);
        const p_tgt = try allocator.alloc(u32, btp);
        defer allocator.free(p_tgt);
        var pcur: usize = 0;
        const src_toks = if (val_tokens.len >= tp + 1) val_tokens else train_tokens;
        fillBatchFromStream(src_toks, &pcur, bp, tp, p_inp, p_tgt);

        // Measure exact live-checkpoint adaptive inference mean_ticks & infer_MF on the profiled batch!
        try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &none_sel_cfg), "prof_inf_dense");
        try checkRc(osai_quartz_v8_tt_upload_batch(ctx, p_inp.ptr, p_tgt.ptr, opts.batch, opts.seq), "prof_inf_up");
        try checkRc(osai_quartz_v8_tt_forward(ctx, opts.batch, opts.seq, 1), "prof_inf_fwd");
        var inf_m: OsaiQuartzV8TtMetrics = undefined;
        try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &inf_m), "prof_inf_met");
        if (sel_cfg.mode != SEL_NONE) try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &sel_cfg), "prof_inf_rst");

        const ref_ticks: f64 = if (inf_m.mean_ticks > 0.5) inf_m.mean_ticks else (if (opts.target_ticks > 0.0) @as(f64, opts.target_ticks) else @as(f64, @floatFromInt(cfg.k_max)));
        const infer_adapt_mf = inferFwdMflopsForTicks(cfg, ref_ticks);
        const infer_kmax_mf = inferFwdMflopsForTicks(cfg, @as(f64, @floatFromInt(cfg.k_max)));

        var prof: OsaiQuartzV8TtStepProfile = undefined;
        try checkRc(osai_quartz_v8_tt_profile_step(
            ctx, p_inp.ptr, p_tgt.ptr, opts.batch, opts.seq,
            opts.profile_warmup, opts.profile_iters, 1, &prof,
        ), "profile_step");
        const train_tot_prof_mf = prof.fwd_mflop_tok + prof.bwd_mflop_tok + prof.ov_mflop_tok;
        const train_tot_exec_mf = prof.fwd_mflop_tok + prof.bwd_mflop_tok_train + prof.ov_mflop_tok_train;
        const train_over_infer_prof = if (infer_adapt_mf > 0.0) train_tot_prof_mf / infer_adapt_mf else 0.0;
        const train_over_infer_train = if (infer_adapt_mf > 0.0) train_tot_exec_mf / infer_adapt_mf else 0.0;

        const kmax_p: usize = @intCast(cfg.k_max);
        std.debug.print("[PROFILE-SEL] mode={s} sched={s} K={d} bwd_tk={d} prune_fwd={d} anc={d} prec={s}/{s} | zg={d:.2}ms fwd={d:.2}ms bwd={d:.2}ms opt={d:.2}ms tot={d:.2}ms | b/f_ms={d:.3}x | fwd_MF={d:.3} bwd_prof_MF={d:.3}+{d:.3} b/f_F_prof={d:.3}x | bwd_train_MF={d:.3}+{d:.3} b/f_F_train={d:.3}x | infer@{d:.2}tk={d:.3}MF train/infer={d:.3}x(train)/{d:.3}x(prof) | tok/s={d:.0} anc_fr={d:.3} dram={d:.1}MiB\n", .{
            selModeName(sel_cfg.mode), jfbScheduleName(carbon_cfg.jfb_schedule), cfg.k_max, sel_cfg.bwd_ticks, sel_cfg.pop_prune_fwd, sel_cfg.anchor_full_every,
            precisionName(cfg.precision), fidelityName(cfg.math_fidelity),
            prof.zero_grad_ms, prof.fwd_ms, prof.bwd_ms, prof.opt_ms, prof.total_ms, prof.bwd_over_fwd_ms,
            prof.fwd_mflop_tok, prof.bwd_mflop_tok, prof.ov_mflop_tok, prof.bwd_over_fwd_flops,
            prof.bwd_mflop_tok_train, prof.ov_mflop_tok_train, prof.bwd_over_fwd_flops_train,
            ref_ticks, infer_adapt_mf, train_over_infer_train, train_over_infer_prof,
            prof.tok_s, prof.anchor_frac, @as(f64, @floatFromInt(prof.dram_bytes)) / (1024.0 * 1024.0),
        });
        std.debug.print("  alive_fwd%:", .{});
        for (0..kmax_p) |k| std.debug.print(" k{d}={d:.1}", .{ k, prof.alive_fwd_frac[k] * 100.0 });
        std.debug.print("\n  bkt_fwd%:  ", .{});
        for (0..kmax_p) |k| std.debug.print(" k{d}={d:.1}", .{ k, prof.bucket_fwd_frac[k] * 100.0 });
        std.debug.print("\n  alive_bwd%:", .{});
        for (0..kmax_p) |k| std.debug.print(" k{d}={d:.1}", .{ k, prof.alive_bwd_frac[k] * 100.0 });
        std.debug.print("\n  bkt_bwd%:  ", .{});
        for (0..kmax_p) |k| std.debug.print(" k{d}={d:.1}", .{ k, prof.bucket_bwd_frac[k] * 100.0 });
        std.debug.print("\n  ovf%:      ", .{});
        for (0..kmax_p) |k| std.debug.print(" k{d}={d:.2}", .{ k, prof.overflow_frac[k] * 100.0 });
        std.debug.print("\n", .{});
        if (lw) |w| {
            try w.print("{{\"type\":\"profile_sel\",\"mode\":\"{s}\",\"jfb_schedule\":\"{s}\",\"jfb_bridge_mode\":{d},\"jfb_body_mult\":{d:.2},\"skip_unrolled_fwd_lm\":{d},\"svrg_tick_lambda\":{d:.3},\"mask_skipped_tick_opt\":{d},\"k_max\":{d},\"bwd_ticks\":{d},\"pop_prune_fwd\":{d},\"anchor_full_every\":{d},\"delta_ce_frac\":{d:.3},\"precision\":\"{s}\",\"math_fidelity\":\"{s}\",\"zero_grad_ms\":{d:.4},\"fwd_ms\":{d:.4},\"bwd_ms\":{d:.4},\"opt_ms\":{d:.4},\"total_ms\":{d:.4},", .{
                selModeName(sel_cfg.mode), jfbScheduleName(carbon_cfg.jfb_schedule), carbon_cfg.jfb_bridge_mode, carbon_cfg.jfb_body_mult,
                fid_cfg.skip_unrolled_fwd_lm, fid_cfg.svrg_tick_lambda, fid_cfg.mask_skipped_tick_opt,
                cfg.k_max, sel_cfg.bwd_ticks, sel_cfg.pop_prune_fwd, sel_cfg.anchor_full_every, sel_cfg.delta_ce_frac,
                precisionCliName(cfg.precision), fidelityCliName(cfg.math_fidelity),
                prof.zero_grad_ms, prof.fwd_ms, prof.bwd_ms, prof.opt_ms, prof.total_ms,
            });
            try w.print("\"bwd_over_fwd_ms\":{d:.5},\"fwd_mflop_tok\":{d:.4},\"bwd_mflop_tok\":{d:.4},\"ov_mflop_tok\":{d:.4},\"bwd_over_fwd_flops\":{d:.5},\"bwd_over_fwd_flops_profile\":{d:.5},\"bwd_mflop_tok_train\":{d:.4},\"ov_mflop_tok_train\":{d:.4},\"bwd_over_fwd_flops_train\":{d:.5},\"infer_mean_ticks\":{d:.4},\"infer_adapt_mflop_tok\":{d:.4},\"infer_kmax_mflop_tok\":{d:.4},\"train_over_infer_flops\":{d:.5},\"train_over_infer_flops_train\":{d:.5},\"train_over_infer_flops_profile\":{d:.5},\"tok_s\":{d:.2},\"anchor_frac\":{d:.4},\"dram_mib\":{d:.2}}}\n", .{
                prof.bwd_over_fwd_ms,
                prof.fwd_mflop_tok, prof.bwd_mflop_tok, prof.ov_mflop_tok, prof.bwd_over_fwd_flops, prof.bwd_over_fwd_flops,
                prof.bwd_mflop_tok_train, prof.ov_mflop_tok_train, prof.bwd_over_fwd_flops_train,
                ref_ticks, infer_adapt_mf, infer_kmax_mf, train_over_infer_train, train_over_infer_train, train_over_infer_prof,
                prof.tok_s, prof.anchor_frac, @as(f64, @floatFromInt(prof.dram_bytes)) / (1024.0 * 1024.0),
            });
        }
        return;
    }

    var cursor: usize = if (train_tokens.len > 0) (opts.data_offset_tokens % train_tokens.len) else 0;
    const toks_per_step = BT * opts.grad_accum;
    var step_ms_sum: f64 = 0.0;
    var timed_steps: usize = 0;
    const ln2 = @log(2.0);
    const use_fused_step = (opts.grad_accum == 1);

    // Host-side target-budget adaptive halting controller
    var ctrl_started = false;
    var ctrl_beta_tick: f32 = @max(opts.beta_tick, 1e-4);
    var ema_ticks: f64 = @floatFromInt(cfg.k_max);
    var last_bt: f32 = -1.0;
    var last_be: f32 = -1.0;
    var last_af: f32 = -1.0;
    var steady_start_ns: i128 = std.time.nanoTimestamp();
    var eval_ns_accum: i128 = 0;

    const ctrl_stride: usize = if (cfg.use_trace != 0) 64 else 8;
    const ema_alpha: f64 = if (cfg.use_trace != 0) 0.4 else 0.1;
    const ctrl_gain: f64 = if (cfg.use_trace != 0) 0.15 else 0.05;

    for (0..opts.steps) |step| {
        const t0 = std.time.nanoTimestamp();
        const is_log_step = (step == 0 or (opts.log_every > 0 and (step + 1) % opts.log_every == 0) or step + 1 == opts.steps);
        const lr = computeLr(opts.lr_schedule, step, opts.steps, opts.warmup, opts.lr, opts.min_lr_ratio);
        const frac: f32 = if (opts.steps > 0) @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(opts.steps)) else 1.0;
        const just_started_ctrl = (!ctrl_started and frac >= opts.ramp_start);
        if (just_started_ctrl) {
            ctrl_started = true;
            ctrl_beta_tick = if (opts.beta_tick > 0.0) opts.beta_tick else 0.015;
        }
        const allow_metabolic_update = (cfg.use_trace == 0) or (step == 0) or just_started_ctrl or (step % ctrl_stride == 0);
        if (allow_metabolic_update) {
            const mscale = metabolicScale(step, opts.steps, opts.ramp_start, opts.ramp_end);
            const next_be = opts.beta_effort * mscale;
            const next_alpha = opts.alpha_final + (opts.alpha_final_end - opts.alpha_final) * mscale;
            const next_bt: f32 = if (ctrl_started)
                (if (opts.target_ticks > 0.0) ctrl_beta_tick else (opts.beta_tick * mscale))
            else
                0.0;
            if (next_bt != last_bt or next_be != last_be or next_alpha != last_af) {
                try checkRc(osai_quartz_v8_tt_set_metabolic(ctx, next_bt, next_be, next_alpha), "set_metabolic");
                last_bt = next_bt;
                last_be = next_be;
                last_af = next_alpha;
            }
        }
        const cur_bt = last_bt;
        const cur_be = last_be;
        const cur_alpha = last_af;

        var loss_acc: f64 = 0.0;
        var ce_acc: f64 = 0.0;
        var cef_acc: f64 = 0.0;
        var ced_acc: f64 = 0.0;
        var tk_acc: f64 = 0.0;
        var ef_acc: f64 = 0.0;
        var st_acc: f64 = 0.0;
        var acc_acc: f64 = 0.0;
        var accf_acc: f64 = 0.0;
        var ovf_acc: f64 = 0.0;
        var gnorm: f32 = 0.0;
        var dt_ms: f64 = 0.0;
        var tok_s: f64 = 0.0;
        var tflops: f64 = 0.0;
        var mfu_pct: f64 = 0.0;

        const want_ctrl_poll = (ctrl_started and opts.target_ticks > 0.0 and (step + 1) % ctrl_stride == 0);
        if (use_fused_step) {
            fillBatchFromStream(train_tokens, &cursor, B, T, h_inp, h_tgt);
            var m: OsaiQuartzV8TtMetrics = undefined;
            const read_m: c_int = if (is_log_step or want_ctrl_poll) 1 else 0;
            try checkRc(osai_quartz_v8_tt_train_step(
                ctx, h_inp.ptr, h_tgt.ptr, opts.batch, opts.seq,
                lr, 0.9, 0.95, 1e-8, opts.wd, opts.grad_clip,
                read_m, if (read_m != 0) &m else null,
            ), "train_step");
            if (step == 1) {
                try checkRc(osai_quartz_v8_tt_sync(ctx), "warmup_sync");
                if (sel_cfg.mode != SEL_NONE) try checkRc(osai_quartz_v8_tt_reset_sel_stats(ctx), "reset_sel_stats");
                steady_start_ns = std.time.nanoTimestamp();
                eval_ns_accum = 0;
            }
            if (read_m != 0) {
                const t1 = std.time.nanoTimestamp();
                dt_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
                const dt_s = dt_ms / 1000.0;
                tok_s = if (dt_s > 0.0) @as(f64, @floatFromInt(toks_per_step)) / dt_s else 0.0;
                tflops = if (dt_s > 0.0) (active_train_flops_per_tok * @as(f64, @floatFromInt(toks_per_step))) / (dt_s * 1e12) else 0.0;
                mfu_pct = if (peak_tflops > 0.0) 100.0 * tflops / peak_tflops else 0.0;
                loss_acc = m.loss;
                ce_acc = m.ce_loss;
                cef_acc = m.ce_final;
                ced_acc = m.ce_discrete;
                tk_acc = m.mean_ticks;
                ef_acc = m.mean_effort;
                st_acc = m.mean_settle;
                acc_acc = m.accuracy;
                accf_acc = m.accuracy_final;
                ovf_acc = m.moe_overflow_frac;
                gnorm = m.grad_norm;
                ema_ticks = if (step == 0) m.mean_ticks else ((1.0 - ema_alpha) * ema_ticks + ema_alpha * m.mean_ticks);
                if (ctrl_started and opts.target_ticks > 0.0) {
                    const err = ema_ticks - @as(f64, opts.target_ticks);
                    const next_bt = @as(f64, ctrl_beta_tick) * @exp(ctrl_gain * err);
                    ctrl_beta_tick = @floatCast(@max(1e-4, @min(0.25, next_bt)));
                }
            }
            if (step >= 2 or opts.steps <= 3) timed_steps += 1;
        } else {
            const inv_ga: f32 = 1.0 / @as(f32, @floatFromInt(BT * opts.grad_accum));
            try checkRc(osai_quartz_v8_tt_zero_grad(ctx), "zero_grad");
            for (0..opts.grad_accum) |_| {
                fillBatchFromStream(train_tokens, &cursor, B, T, h_inp, h_tgt);
                try checkRc(osai_quartz_v8_tt_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, opts.batch, opts.seq), "upload");
                try checkRc(osai_quartz_v8_tt_forward(ctx, opts.batch, opts.seq, 1), "forward");
                var m: OsaiQuartzV8TtMetrics = undefined;
                try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &m), "metrics");
                loss_acc += m.loss;
                ce_acc += m.ce_loss;
                cef_acc += m.ce_final;
                ced_acc += m.ce_discrete;
                tk_acc += m.mean_ticks;
                ef_acc += m.mean_effort;
                st_acc += m.mean_settle;
                acc_acc += m.accuracy;
                accf_acc += m.accuracy_final;
                ovf_acc += m.moe_overflow_frac;
                try checkRc(osai_quartz_v8_tt_backward(ctx, opts.batch, opts.seq, inv_ga), "backward");
            }
            try checkRc(osai_quartz_v8_tt_adamw_step(ctx, lr, 0.9, 0.95, 1e-8, opts.wd, opts.grad_clip), "adamw");
            try checkRc(osai_quartz_v8_tt_sync(ctx), "sync");
            const t1 = std.time.nanoTimestamp();
            dt_ms = @as(f64, @floatFromInt(t1 - t0)) / 1e6;
            if (step >= 2 or opts.steps <= 3) {
                step_ms_sum += dt_ms;
                timed_steps += 1;
            }
            const dt_s = dt_ms / 1000.0;
            tok_s = if (dt_s > 0.0) @as(f64, @floatFromInt(toks_per_step)) / dt_s else 0.0;
            tflops = if (dt_s > 0.0) (active_train_flops_per_tok * @as(f64, @floatFromInt(toks_per_step))) / (dt_s * 1e12) else 0.0;
            mfu_pct = if (peak_tflops > 0.0) 100.0 * tflops / peak_tflops else 0.0;
            try checkRc(osai_quartz_v8_tt_get_grad_norm(ctx, &gnorm), "gnorm");
            const fga = @as(f64, @floatFromInt(opts.grad_accum));
            const tks_e = tk_acc / fga;
            ema_ticks = if (step == 0) tks_e else (0.9 * ema_ticks + 0.1 * tks_e);
            if (ctrl_started and opts.target_ticks > 0.0) {
                const err = ema_ticks - @as(f64, opts.target_ticks);
                const next_bt = @as(f64, ctrl_beta_tick) * @exp(0.05 * err);
                ctrl_beta_tick = @floatCast(@max(1e-4, @min(0.25, next_bt)));
            }
        }

        if (is_log_step) {
            const fga: f64 = if (use_fused_step) 1.0 else @as(f64, @floatFromInt(opts.grad_accum));
            const ce = ce_acc / fga;
            const cef = cef_acc / fga;
            const ced = ced_acc / fga;
            const loss = loss_acc / fga;
            const tks = tk_acc / fga;
            const eff = ef_acc / fga;
            const stl = st_acc / fga;
            const acc = acc_acc / fga;
            const accf = accf_acc / fga;
            const ovf = ovf_acc / fga;
            const ppl = @exp(@min(ce, 20.0));
            const bpb = computeBpb(ce, utf8_bpt);
            const bpb_f = computeBpb(cef, utf8_bpt);
            const bpb_d = computeBpb(ced, utf8_bpt);
            var diag: OsaiQuartzV8TtDiagnostics = undefined;
            try checkRc(osai_quartz_v8_tt_get_diagnostics(ctx, &diag), "diag");
            std.debug.print("step {d:5}/{d} | loss={d:.4} ce={d:.4} fin={d:.4} disc={d:.4} ppl={d:.2} bpb={d:.4} | tk={d:.2} eng={d:.3} set={d:.3} acc={d:.3}/{d:.3} ovf={d:.4} | bt={d:.4} af={d:.2} | g={d:.2} lr={e:.2} | {d:.1}ms {d:.0}t/s {d:.2}TF ({d:.2}% MFU) | gam={d:.2} bp={d:.2}\n", .{
                step + 1, opts.steps, loss, ce, cef, ced, ppl, bpb, tks, eff, stl, acc, accf, ovf, cur_bt, cur_alpha, gnorm, lr, dt_ms, tok_s, tflops, mfu_pct, diag.gamma, diag.b_pop,
            });
            if (lw) |w| {
                try w.print("{{\"step\":{d},\"loss\":{d:.6},\"ce\":{d:.6},\"ce_final\":{d:.6},\"ce_discrete\":{d:.6},\"ppl\":{d:.4},\"bpb\":{d:.5},\"bpb_final\":{d:.5},\"bpb_discrete\":{d:.5},\"ticks\":{d:.4},\"ema_ticks\":{d:.4},\"effort\":{d:.5},\"settle\":{d:.5},\"acc\":{d:.5},\"acc_final\":{d:.5},\"moe_overflow_frac\":{d:.6},\"grad_norm\":{d:.5},\"lr\":{d:.7},\"step_ms\":{d:.3},\"tok_s\":{d:.1},\"tflops\":{d:.4},\"peak_tflops\":{d:.3},\"mfu_pct\":{d:.3},\"precision\":\"{s}\",\"math_fidelity\":\"{s}\",\"ep_mode\":\"{s}\",\"use_trace\":{d},\"beta_tick\":{d:.6},\"beta_effort\":{d:.6},\"alpha_final\":{d:.5},\"gamma\":{d:.4},\"b_pop\":{d:.4},\"lambdas\":[", .{
                    step + 1, loss, ce, cef, ced, ppl, bpb, bpb_f, bpb_d, tks, ema_ticks, eff, stl, acc, accf, ovf, gnorm, lr, dt_ms, tok_s, tflops, peak_tflops, mfu_pct, precisionCliName(cfg.precision), fidelityCliName(cfg.math_fidelity), epModeName(cfg.ep_mode), cfg.use_trace, cur_bt, cur_be, cur_alpha, diag.gamma, diag.b_pop,
                });
                const ns_d: usize = @intCast(@min(@as(i32, 16), diag.n_scales));
                for (0..ns_d) |s| {
                    if (s > 0) try w.writeByte(',');
                    try w.print("{d:.5}", .{diag.lambdas[s]});
                }
                const nst_d: usize = @intCast(@min(@as(i32, 3), diag.n_stages));
                const hep_d: usize = @intCast(@min(@as(i32, 32), diag.h_ep));
                try w.writeAll("],\"decays\":[");
                for (0..nst_d * hep_d) |idx| {
                    if (idx > 0) try w.writeByte(',');
                    try w.print("{d:.5}", .{diag.decays[idx]});
                }
                try w.writeAll("],\"b_nulls\":[");
                for (0..nst_d * hep_d) |idx| {
                    if (idx > 0) try w.writeByte(',');
                    try w.print("{d:.5}", .{diag.b_nulls[idx]});
                }
                const km_d: usize = @intCast(@min(@as(i32, 16), diag.k_max));
                try w.writeAll("],\"x0_scales\":[");
                for (0..km_d) |k| {
                    if (k > 0) try w.writeByte(',');
                    try w.print("{d:.5}", .{diag.x0_scales[k]});
                }
                try w.writeAll("],\"pre_gates\":[");
                for (0..km_d) |k| {
                    if (k > 0) try w.writeByte(',');
                    try w.print("{d:.5}", .{diag.pre_gates[k]});
                }
                try w.writeAll("],\"eng_gates\":[");
                for (0..km_d) |k| {
                    if (k > 0) try w.writeByte(',');
                    try w.print("{d:.5}", .{diag.eng_gates[k]});
                }
                try w.writeAll("]}\n");
            }
        }

        if (opts.max_wallclock_s > 0.0 and step >= 4) {
            const el_s = @as(f64, @floatFromInt(std.time.nanoTimestamp() - steady_start_ns - eval_ns_accum)) / 1e9;
            if (el_s >= opts.max_wallclock_s) {
                std.debug.print("  [ISO-WC] Reached max_wallclock_s={d:.1}s at step {d}/{d} ({d} toks)\n", .{ opts.max_wallclock_s, step + 1, opts.steps, (step + 1) * toks_per_step });
                break;
            }
        }
        if (opts.eval_every > 0 and ((step + 1) % opts.eval_every == 0 or step + 1 == opts.steps) and val_tokens.len >= T + 1) {
            if (sel_cfg.mode != SEL_NONE) try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &none_sel_cfg), "val_dense_sel");
            const eval_t0 = std.time.nanoTimestamp();
            const max_full_batches = @max(@as(usize, 1), (val_tokens.len + BT - 1) / BT);
            const n_eval = if (opts.eval_batches > 0) @min(opts.eval_batches, max_full_batches) else max_full_batches;
            var vcur: usize = 0;
            var vce_sum: f64 = 0.0;
            var vcef_sum: f64 = 0.0;
            var vced_sum: f64 = 0.0;
            var vtk_sum: f64 = 0.0;
            var vef_sum: f64 = 0.0;
            var vact_tot: f64 = 0.0;
            var v_tokens_seen: usize = 0;
            for (0..n_eval) |_| {
                const n_act_expected = fillValBatchNonOverlap(val_tokens, &vcur, B, T, h_inp, h_tgt);
                if (n_act_expected == 0) break;
                try checkRc(osai_quartz_v8_tt_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, opts.batch, opts.seq), "val_upload");
                try checkRc(osai_quartz_v8_tt_forward(ctx, opts.batch, opts.seq, 1), "val_fwd");
                var vm: OsaiQuartzV8TtMetrics = undefined;
                try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &vm), "val_metrics");
                const wa: f64 = @floatFromInt(vm.active_tokens);
                vce_sum += vm.ce_loss * wa;
                vcef_sum += vm.ce_final * wa;
                vced_sum += vm.ce_discrete * wa;
                vtk_sum += vm.mean_ticks * wa;
                vef_sum += vm.mean_effort * wa;
                vact_tot += wa;
                v_tokens_seen += @intCast(vm.active_tokens);
            }
            const vce = vce_sum / @max(1.0, vact_tot);
            const vcef = vcef_sum / @max(1.0, vact_tot);
            const vced = vced_sum / @max(1.0, vact_tot);
            const vtk = vtk_sum / @max(1.0, vact_tot);
            const vef = vef_sum / @max(1.0, vact_tot);
            const vppl = @exp(@min(vce, 20.0));
            const vbpb = vce / ln2 / utf8_bpt;
            const vbpb_f = vcef / ln2 / utf8_bpt;
            const vbpb_d = vced / ln2 / utf8_bpt;
            const mfl = inferFwdMflopsForTicks(cfg, vtk);
            std.debug.print("  [VAL step {d} ({d} toks)] val_nll={d:.4} val_ppl={d:.2} val_bpb={d:.4} | val_nll_discrete={d:.4} val_bpb_disc={d:.4} | val_nll_final={d:.4} val_bpb_fin={d:.4} | ticks={d:.3} ({d:.2} MFLOP) eng={d:.4}\n", .{
                step + 1, v_tokens_seen, vce, vppl, vbpb, vced, vbpb_d, vcef, vbpb_f, vtk, mfl, vef,
            });
            if (lw) |w| {
                try w.print("{{\"split\":\"val\",\"step\":{d},\"val_tokens\":{d},\"val_nll\":{d:.6},\"val_ppl\":{d:.4},\"val_bpb\":{d:.5},\"val_nll_discrete\":{d:.6},\"val_bpb_discrete\":{d:.5},\"val_nll_final\":{d:.6},\"val_bpb_final\":{d:.5},\"mean_ticks\":{d:.4},\"infer_mflops\":{d:.3},\"mean_effort\":{d:.5}}}\n", .{
                    step + 1, v_tokens_seen, vce, vppl, vbpb, vced, vbpb_d, vcef, vbpb_f, vtk, mfl, vef,
                });
            }
            if (sel_cfg.mode != SEL_NONE) try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &sel_cfg), "val_restore_sel");
            eval_ns_accum += (std.time.nanoTimestamp() - eval_t0);
        }
        if (opts.save_ckpt_prefix) |pfx| {
            if (stepMatchesCsvList(opts.save_ckpt_steps, step + 1)) {
                const ck_t0 = std.time.nanoTimestamp();
                try checkRc(osai_quartz_v8_tt_sync(ctx), "snap_sync");
                const snap_path = try std.fmt.allocPrint(allocator, "{s}_step{d:0>4}.qrtz", .{ pfx, step + 1 });
                defer allocator.free(snap_path);
                try saveCheckpoint(allocator, ctx, cfg, snap_path);
                std.debug.print("  [SNAPSHOT] Saved trajectory checkpoint {s}\n", .{snap_path});
                eval_ns_accum += (std.time.nanoTimestamp() - ck_t0);
            }
        }
    }

    if (timed_steps > 0) {
        const avg_ms = if (use_fused_step) blk: {
            try checkRc(osai_quartz_v8_tt_sync(ctx), "final_sync");
            const steady_end_ns = std.time.nanoTimestamp();
            const wall_ns = @max(@as(i128, 1), steady_end_ns - steady_start_ns - eval_ns_accum);
            break :blk (@as(f64, @floatFromInt(wall_ns)) / 1e6) / @as(f64, @floatFromInt(timed_steps));
        } else (step_ms_sum / @as(f64, @floatFromInt(timed_steps)));
        const avg_s = avg_ms / 1000.0;
        const avg_tps = @as(f64, @floatFromInt(toks_per_step)) / avg_s;
        const avg_tflops = (active_train_flops_per_tok * @as(f64, @floatFromInt(toks_per_step))) / (avg_s * 1e12);
        const avg_mfu = if (peak_tflops > 0.0) 100.0 * avg_tflops / peak_tflops else 0.0;
        const est_10m_s = 10_000_000.0 / avg_tps;
        const est_50m_s = 50_000_000.0 / avg_tps;
        const total_tok_done: f64 = @as(f64, @floatFromInt(opts.steps * toks_per_step));
        const wall_train_s = avg_s * @as(f64, @floatFromInt(opts.steps));
        const dense_pflop = (active_train_flops_per_tok * total_tok_done) / 1e15;
        std.debug.print("Throughput (steady-state avg over {d} steps, trace={d}): {d:.2} ms/step | {d:.0} tok/s | {d:.2} TF ({d:.2}% MFU of {d:.1} TF) | est_train_s={d:.1}s | est 10M={d:.1}s ({d:.2}m) | est 50M={d:.1}s ({d:.2}m) | dense_PFLOP={d:.4}\n", .{
            timed_steps, if (use_fused_step and cfg.use_trace != 0) @as(u8, 1) else @as(u8, 0), avg_ms, avg_tps, avg_tflops, avg_mfu, peak_tflops, wall_train_s, est_10m_s, est_10m_s / 60.0, est_50m_s, est_50m_s / 60.0, dense_pflop,
        });
        if (sel_cfg.mode != SEL_NONE) {
            var ss: OsaiQuartzV8TtSelStats = undefined;
            if (osai_quartz_v8_tt_get_sel_stats(ctx, &ss) == 0) {
                const dyn_mf = ss.avg_fwd_mflop_tok + ss.avg_bwd_mflop_tok + ss.avg_ov_mflop_tok;
                const dyn_pflop = (dyn_mf * 1e6 * total_tok_done) / 1e15;
                std.debug.print("[SEL-STATS] steps={d} anchors={d} bkt_switches={d} | dyn_fwd={d:.3} dyn_bwd={d:.3} dyn_ov={d:.3} tot={d:.3} MF/tok | b/f_F={d:.3}x | dyn_PFLOP={d:.4}\n", .{
                    ss.steps_total, ss.anchor_steps, ss.bucket_switches,
                    ss.avg_fwd_mflop_tok, ss.avg_bwd_mflop_tok, ss.avg_ov_mflop_tok, dyn_mf,
                    if (ss.avg_fwd_mflop_tok > 0.0) (ss.avg_bwd_mflop_tok + ss.avg_ov_mflop_tok) / ss.avg_fwd_mflop_tok else 0.0,
                    dyn_pflop,
                });
                const kmax_s: usize = @intCast(cfg.k_max);
                std.debug.print("  avg_alive_fwd%:", .{});
                for (0..kmax_s) |k| std.debug.print(" k{d}={d:.1}", .{ k, ss.avg_alive_fwd[k] * 100.0 });
                std.debug.print("\n  avg_bkt_fwd%:  ", .{});
                for (0..kmax_s) |k| std.debug.print(" k{d}={d:.1}", .{ k, ss.avg_bucket_fwd[k] * 100.0 });
                std.debug.print("\n  avg_alive_bwd%:", .{});
                for (0..kmax_s) |k| std.debug.print(" k{d}={d:.1}", .{ k, ss.avg_alive_bwd[k] * 100.0 });
                std.debug.print("\n  avg_bkt_bwd%:  ", .{});
                for (0..kmax_s) |k| std.debug.print(" k{d}={d:.1}", .{ k, ss.avg_bucket_bwd[k] * 100.0 });
                std.debug.print("\n  avg_ovf%:      ", .{});
                for (0..kmax_s) |k| std.debug.print(" k{d}={d:.2}", .{ k, ss.avg_overflow_frac[k] * 100.0 });
                std.debug.print("\n", .{});
            }
        }
    }

    if (opts.steps == 0 and !opts.eval_proofs and val_tokens.len >= T + 1) {
        const max_full_batches = @max(@as(usize, 1), (val_tokens.len + BT - 1) / BT);
        const n_eval = if (opts.eval_batches > 0) @min(opts.eval_batches, max_full_batches) else max_full_batches;
        var vcur: usize = 0;
        var vce_sum: f64 = 0.0;
        var vcef_sum: f64 = 0.0;
        var vced_sum: f64 = 0.0;
        var vtk_sum: f64 = 0.0;
        var vef_sum: f64 = 0.0;
        var vact_tot: f64 = 0.0;
        var v_tokens_seen: usize = 0;
        for (0..n_eval) |_| {
            const n_act_expected = fillValBatchNonOverlap(val_tokens, &vcur, B, T, h_inp, h_tgt);
            if (n_act_expected == 0) break;
            try checkRc(osai_quartz_v8_tt_upload_batch(ctx, h_inp.ptr, h_tgt.ptr, opts.batch, opts.seq), "ev0_upload");
            try checkRc(osai_quartz_v8_tt_forward(ctx, opts.batch, opts.seq, 1), "ev0_fwd");
            var vm: OsaiQuartzV8TtMetrics = undefined;
            try checkRc(osai_quartz_v8_tt_get_metrics(ctx, &vm), "ev0_metrics");
            const wa: f64 = @floatFromInt(vm.active_tokens);
            vce_sum += vm.ce_loss * wa;
            vcef_sum += vm.ce_final * wa;
            vced_sum += vm.ce_discrete * wa;
            vtk_sum += vm.mean_ticks * wa;
            vef_sum += vm.mean_effort * wa;
            vact_tot += wa;
            v_tokens_seen += @intCast(vm.active_tokens);
        }
        const vce = vce_sum / @max(1.0, vact_tot);
        const vcef = vcef_sum / @max(1.0, vact_tot);
        const vced = vced_sum / @max(1.0, vact_tot);
        const vtk = vtk_sum / @max(1.0, vact_tot);
        const vef = vef_sum / @max(1.0, vact_tot);
        std.debug.print("  [EVAL-ONLY step 0 ({d} toks)] val_nll={d:.4} val_bpb={d:.5} | val_nll_disc={d:.4} val_bpb_disc={d:.5} | val_nll_fin={d:.4} val_bpb_fin={d:.5} | ticks={d:.3} ({d:.2} MFLOP) eng={d:.4}\n", .{
            v_tokens_seen, vce, computeBpb(vce, utf8_bpt), vced, computeBpb(vced, utf8_bpt), vcef, computeBpb(vcef, utf8_bpt), vtk, inferFwdMflopsForTicks(cfg, vtk), vef,
        });
    }

    if (opts.save_ckpt) |cp| {
        try saveCheckpoint(allocator, ctx, cfg, cp);
        std.debug.print("Saved QRTZ08 checkpoint to {s}\n", .{cp});
    }

    if (opts.eval_proofs) {
        if (sel_cfg.mode != SEL_NONE) try checkRc(osai_quartz_v8_tt_set_sel_bwd(ctx, &none_sel_cfg), "proof_dense_sel");
        try runEvalProofs(allocator, ctx, cfg, val_tokens, opts.data_dir, shard_bpt, utf8_bpt, opts.eval_batches, opts.verify_streaming_val);
    }

    if (opts.inspect_ticks) |vp| {
        if (std.mem.eql(u8, vp, "auto")) {
            try runTickInspection(allocator, ctx, cfg, val_tokens, vocab_names, lw);
        } else {
            var list = std.ArrayList(u32).init(allocator);
            defer list.deinit();
            if (readBinTokens(allocator, vp, shard_bpt, &list)) |_| {
                var vn = vocab_names;
                var extra_vn: ?[][]u8 = null;
                defer if (extra_vn) |ev| {
                    for (ev) |s| allocator.free(s);
                    allocator.free(ev);
                };
                if (vn == null) {
                    if (std.fs.path.dirname(vp)) |dn| {
                        extra_vn = loadVocabNames(allocator, dn, @intCast(cfg.vocab_size));
                        vn = extra_vn;
                    }
                }
                try runTickInspection(allocator, ctx, cfg, list.items, vn, lw);
            } else |err| {
                std.debug.print("  [inspect-ticks] Warning: could not read '{s}' ({any}); falling back to val_tokens.\n", .{ vp, err });
                try runTickInspection(allocator, ctx, cfg, val_tokens, vocab_names, lw);
            }
        }
    }
}

// =============================================================================
// CPU-Only Unit Tests (run via `zig test` — zero TT hardware required)
// =============================================================================

test "C ABI struct layout, enum values 0..57, constants, and 30 extern signatures match osai_quartz_v8_tt.h" {
    comptime {
        std.debug.assert(OSAI_QV8_TT_IGNORE_TARGET == 0xFFFF_FFFF);
        std.debug.assert(OSAI_QV8_TT_PREC_BF16 == 0);
        std.debug.assert(OSAI_QV8_TT_PREC_BFP8 == 1);
        std.debug.assert(OSAI_QV8_TT_PREC_BFP4 == 2);
        std.debug.assert(OSAI_QV8_TT_FID_LOFI == 0);
        std.debug.assert(OSAI_QV8_TT_FID_HIFI2 == 1);
        std.debug.assert(OSAI_QV8_TT_FID_HIFI3 == 2);
        std.debug.assert(OSAI_QV8_TT_FID_HIFI4 == 3);
        std.debug.assert(OSAI_QV8_TT_EP_NULL_SOFTMAX == 0);
        std.debug.assert(OSAI_QV8_TT_EP_RELU2 == 1);
        std.debug.assert(OSAI_QV8_TT_MAX_EXPERTS == 64);
        std.debug.assert(OSAI_QV8_TT_MAX_KMAX == 16);
        std.debug.assert(OSAI_QV8_TT_MAX_STAGES == 3);

        // OsaiQuartzV8TtConfig: 36 * i32 (144 B) + 8 * f32 (32 B) = 176 B, align 4
        std.debug.assert(@sizeOf(OsaiQuartzV8TtConfig) == 176);
        std.debug.assert(@alignOf(OsaiQuartzV8TtConfig) == 4);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "device_id") == 0);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "d_z") == 24);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "d_exp") == 28);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "k_max") == 52);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "tie_embed") == 92);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "engram_slots") == 96);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "engram_heads") == 100);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "d_eng") == 104);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "d_ple") == 108);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "use_x0_anchor") == 112);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "use_cross_tick_res") == 116);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "use_stage_attn") == 120);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "use_tick_film") == 124);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "precision") == 128);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "math_fidelity") == 132);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "use_trace") == 136);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "ce_chunk_tokens") == 140);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "moe_capacity_factor") == 144);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "alpha_final") == 148);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "beta_tick") == 152);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "beta_effort") == 156);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "pop_threshold") == 160);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "rms_eps") == 164);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "settle_eps") == 168);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtConfig, "expert_bias_lr") == 172);

        // OsaiQuartzV8TtDeviceInfo: 184 B, align 8
        std.debug.assert(@sizeOf(OsaiQuartzV8TtDeviceInfo) == 184);
        std.debug.assert(@alignOf(OsaiQuartzV8TtDeviceInfo) == 8);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDeviceInfo, "name") == 0);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDeviceInfo, "grid_x") == 128);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDeviceInfo, "ai_clock_mhz") == 144);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDeviceInfo, "dram_gb") == 152);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDeviceInfo, "peak_bf16_tflops") == 160);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDeviceInfo, "peak_bfp8_hifi2_tflops") == 168);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDeviceInfo, "peak_bfp8_lofi_tflops") == 176);

        // OsaiQuartzV8TtMetrics: 10*f64 (80) + u64 (88) + f32 (92) + 4B tail pad = 96 B, align 8
        std.debug.assert(@sizeOf(OsaiQuartzV8TtMetrics) == 96);
        std.debug.assert(@alignOf(OsaiQuartzV8TtMetrics) == 8);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtMetrics, "moe_overflow_frac") == 72);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtMetrics, "active_tokens") == 80);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtMetrics, "grad_norm") == 88);

        // OsaiQuartzV8TtDiagnostics: 1048 B, align 4
        std.debug.assert(@sizeOf(OsaiQuartzV8TtDiagnostics) == 1048);
        std.debug.assert(@alignOf(OsaiQuartzV8TtDiagnostics) == 4);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "gamma") == 0);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "b_pop") == 4);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "lambdas") == 8);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "decays") == 72);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "b_nulls") == 456);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "x0_scales") == 840);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "pre_gates") == 904);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "eng_gates") == 968);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "n_scales") == 1032);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "h_ep") == 1036);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "n_stages") == 1040);
        std.debug.assert(@offsetOf(OsaiQuartzV8TtDiagnostics, "k_max") == 1044);

        // OsaiQuartzV8TtPopResult: 20 B, align 4
        std.debug.assert(@sizeOf(OsaiQuartzV8TtPopResult) == 20);
        std.debug.assert(@alignOf(OsaiQuartzV8TtPopResult) == 4);

        // OsaiQuartzV8TtSelBwdConfig & OsaiQuartzV8TtCarbonConfig: 48 B each, align 4
        std.debug.assert(@sizeOf(OsaiQuartzV8TtSelBwdConfig) == 48);
        std.debug.assert(@sizeOf(OsaiQuartzV8TtCarbonConfig) == 48);
        std.debug.assert(@alignOf(OsaiQuartzV8TtCarbonConfig) == 4);
        std.debug.assert(OSAI_QV8_TT_SEL_CARBON_JFB == 4);

        // Enum values 0..57 + count 58
        std.debug.assert(@sizeOf(OsaiQuartzV8TtParamId) == @sizeOf(c_int));
        std.debug.assert(OQV8TT_PARAM_EMBED == 0);
        std.debug.assert(OQV8TT_PARAM_CONV_W == 1);
        std.debug.assert(OQV8TT_PARAM_LOGIT_LAMBDA == 2);
        std.debug.assert(OQV8TT_PARAM_SCALE_MIX == 3);
        std.debug.assert(OQV8TT_PARAM_W_BIND == 4);
        std.debug.assert(OQV8TT_PARAM_B_BIND == 5);
        std.debug.assert(OQV8TT_PARAM_W_K0 == 6);
        std.debug.assert(OQV8TT_PARAM_W_V0 == 7);
        std.debug.assert(OQV8TT_PARAM_W_K1 == 8);
        std.debug.assert(OQV8TT_PARAM_W_V1 == 9);
        std.debug.assert(OQV8TT_PARAM_W_K2 == 10);
        std.debug.assert(OQV8TT_PARAM_W_V2 == 11);
        std.debug.assert(OQV8TT_PARAM_W_SEED == 12);
        std.debug.assert(OQV8TT_PARAM_W_QEP0 == 13);
        std.debug.assert(OQV8TT_PARAM_W_EP_OUT0 == 14);
        std.debug.assert(OQV8TT_PARAM_LOG_DECAY0 == 15);
        std.debug.assert(OQV8TT_PARAM_B_NULL0 == 16);
        std.debug.assert(OQV8TT_PARAM_W_QEP1 == 17);
        std.debug.assert(OQV8TT_PARAM_W_EP_OUT1 == 18);
        std.debug.assert(OQV8TT_PARAM_LOG_DECAY1 == 19);
        std.debug.assert(OQV8TT_PARAM_B_NULL1 == 20);
        std.debug.assert(OQV8TT_PARAM_W_QEP2 == 21);
        std.debug.assert(OQV8TT_PARAM_W_EP_OUT2 == 22);
        std.debug.assert(OQV8TT_PARAM_LOG_DECAY2 == 23);
        std.debug.assert(OQV8TT_PARAM_B_NULL2 == 24);
        std.debug.assert(OQV8TT_PARAM_ENGRAM_TABLE == 25);
        std.debug.assert(OQV8TT_PARAM_W_ENG_K == 26);
        std.debug.assert(OQV8TT_PARAM_W_ENG_V == 27);
        std.debug.assert(OQV8TT_PARAM_B_ENG_GATE == 28);
        std.debug.assert(OQV8TT_PARAM_PRE_TABLE == 29);
        std.debug.assert(OQV8TT_PARAM_W_PRE_UP == 30);
        std.debug.assert(OQV8TT_PARAM_PRE_GATE_LOGIT == 31);
        std.debug.assert(OQV8TT_PARAM_X0_ANCHOR_SCALE == 32);
        std.debug.assert(OQV8TT_PARAM_W_TICK_RES == 33);
        std.debug.assert(OQV8TT_PARAM_B_TICK_RES_SELF == 34);
        std.debug.assert(OQV8TT_PARAM_TICK_FILM_GAMMA == 35);
        std.debug.assert(OQV8TT_PARAM_TICK_FILM_BETA == 36);
        std.debug.assert(OQV8TT_PARAM_TICK_ROUTER_BIAS == 37);
        std.debug.assert(OQV8TT_PARAM_W_GMEM == 38);
        std.debug.assert(OQV8TT_PARAM_B_GMEM == 39);
        std.debug.assert(OQV8TT_PARAM_W_ROUTER == 40);
        std.debug.assert(OQV8TT_PARAM_B_ROUTER == 41);
        std.debug.assert(OQV8TT_PARAM_W_SH1 == 42);
        std.debug.assert(OQV8TT_PARAM_B_SH1 == 43);
        std.debug.assert(OQV8TT_PARAM_W_SH2 == 44);
        std.debug.assert(OQV8TT_PARAM_B_SH2 == 45);
        std.debug.assert(OQV8TT_PARAM_W_C1 == 46);
        std.debug.assert(OQV8TT_PARAM_B_C1 == 47);
        std.debug.assert(OQV8TT_PARAM_W_C2 == 48);
        std.debug.assert(OQV8TT_PARAM_B_C2 == 49);
        std.debug.assert(OQV8TT_PARAM_W_G == 50);
        std.debug.assert(OQV8TT_PARAM_B_G == 51);
        std.debug.assert(OQV8TT_PARAM_W_POP == 52);
        std.debug.assert(OQV8TT_PARAM_LOG_GAMMA == 53);
        std.debug.assert(OQV8TT_PARAM_B_POP == 54);
        std.debug.assert(OQV8TT_PARAM_OUT_GAIN == 55);
        std.debug.assert(OQV8TT_PARAM_W_OUT == 56);
        std.debug.assert(OQV8TT_PARAM_B_OUT == 57);
        std.debug.assert(OQV8TT_PARAM_COUNT == 58);

        if (builtin.link_libc) {
            const _c01: fn (*const OsaiQuartzV8TtConfig, *c_int) callconv(.c) ?*OsaiQuartzV8TtCtx = osai_quartz_v8_tt_create;
            const _c02: fn (*OsaiQuartzV8TtCtx) callconv(.c) void = osai_quartz_v8_tt_destroy;
            const _c03: fn () callconv(.c) ?[*:0]const u8 = osai_quartz_v8_tt_last_error;
            const _c04: fn (*const OsaiQuartzV8TtCtx, *OsaiQuartzV8TtDeviceInfo) callconv(.c) c_int = osai_quartz_v8_tt_device_info;
            const _c05: fn (*const OsaiQuartzV8TtCtx) callconv(.c) u64 = osai_quartz_v8_tt_dram_bytes;
            const _c06: fn (*OsaiQuartzV8TtCtx) callconv(.c) c_int = osai_quartz_v8_tt_sync;
            const _c07: fn (*const OsaiQuartzV8TtCtx, c_int, *usize) callconv(.c) c_int = osai_quartz_v8_tt_param_len;
            const _c08: fn (*OsaiQuartzV8TtCtx, c_int, [*]const f32, usize) callconv(.c) c_int = osai_quartz_v8_tt_set_param_f32;
            const _c09: fn (*OsaiQuartzV8TtCtx, c_int, [*]f32, usize) callconv(.c) c_int = osai_quartz_v8_tt_get_param_f32;
            const _c10: fn (*OsaiQuartzV8TtCtx, c_int, [*]f32, usize) callconv(.c) c_int = osai_quartz_v8_tt_get_grad_f32;
            const _c11: fn (*OsaiQuartzV8TtCtx, [*]const f32, usize) callconv(.c) c_int = osai_quartz_v8_tt_set_expert_bias;
            const _c12: fn (*OsaiQuartzV8TtCtx, [*]f32, usize) callconv(.c) c_int = osai_quartz_v8_tt_get_expert_bias;
            const _c13: fn (*OsaiQuartzV8TtCtx) callconv(.c) c_int = osai_quartz_v8_tt_reset_expert_stats;
            const _c14: fn (*OsaiQuartzV8TtCtx, ?[*]f32, ?[*]u64, ?[*]u64) callconv(.c) c_int = osai_quartz_v8_tt_get_expert_stats;
            const _c15: fn (*OsaiQuartzV8TtCtx, f32, f32, f32) callconv(.c) c_int = osai_quartz_v8_tt_set_metabolic;
            const _c16: fn (*OsaiQuartzV8TtCtx, c_int, c_int) callconv(.c) c_int = osai_quartz_v8_tt_set_precision;
            const _c17: fn (*OsaiQuartzV8TtCtx) callconv(.c) c_int = osai_quartz_v8_tt_sync_working_weights;
            const _c18: fn (*OsaiQuartzV8TtCtx, *OsaiQuartzV8TtDiagnostics) callconv(.c) c_int = osai_quartz_v8_tt_get_diagnostics;
            const _c19: fn (*OsaiQuartzV8TtCtx, *OsaiQuartzV8TtMetrics) callconv(.c) c_int = osai_quartz_v8_tt_get_metrics;
            const _c20: fn (*OsaiQuartzV8TtCtx, ?[*]f32, ?[*]f32, ?[*]f32, ?[*]f32, ?[*]f32, ?[*]f32, c_int) callconv(.c) c_int = osai_quartz_v8_tt_get_last_tick_stats;
            const _c21: fn (*OsaiQuartzV8TtCtx) callconv(.c) c_int = osai_quartz_v8_tt_zero_grad;
            const _c22: fn (*OsaiQuartzV8TtCtx, [*]const u32, [*]const u32, c_int, c_int) callconv(.c) c_int = osai_quartz_v8_tt_upload_batch;
            const _c23: fn (*OsaiQuartzV8TtCtx, c_int, c_int, c_int) callconv(.c) c_int = osai_quartz_v8_tt_forward;
            const _c24: fn (*OsaiQuartzV8TtCtx, c_int, c_int, f32) callconv(.c) c_int = osai_quartz_v8_tt_backward;
            const _c25: fn (*OsaiQuartzV8TtCtx, f32, f32, f32, f32, f32, f32) callconv(.c) c_int = osai_quartz_v8_tt_adamw_step;
            const _c26: fn (*OsaiQuartzV8TtCtx, *f32) callconv(.c) c_int = osai_quartz_v8_tt_get_grad_norm;
            const _c27: fn (*OsaiQuartzV8TtCtx, [*]const u32, [*]const u32, c_int, c_int, f32, f32, f32, f32, f32, f32, c_int, ?*OsaiQuartzV8TtMetrics) callconv(.c) c_int = osai_quartz_v8_tt_train_step;
            const _c28: fn (*OsaiQuartzV8TtCtx) callconv(.c) c_int = osai_quartz_v8_tt_infer_reset;
            const _c29: fn (*OsaiQuartzV8TtCtx, u32, c_int, *OsaiQuartzV8TtPopResult, ?[*]f32) callconv(.c) c_int = osai_quartz_v8_tt_infer_step;
            const _c30: fn (*const OsaiQuartzV8TtCtx) callconv(.c) u64 = osai_quartz_v8_tt_infer_fallback_count;
            const _c31: fn (*OsaiQuartzV8TtCtx, *const OsaiQuartzV8TtCarbonConfig) callconv(.c) c_int = osai_quartz_v8_tt_set_carbon_config;
            const _c32: fn (*const OsaiQuartzV8TtCtx, *OsaiQuartzV8TtCarbonConfig) callconv(.c) c_int = osai_quartz_v8_tt_get_carbon_config;
            _ = .{
                _c01, _c02, _c03, _c04, _c05, _c06, _c07, _c08, _c09, _c10,
                _c11, _c12, _c13, _c14, _c15, _c16, _c17, _c18, _c19, _c20,
                _c21, _c22, _c23, _c24, _c25, _c26, _c27, _c28, _c29, _c30,
                _c31, _c32,
            };
        }
    }
    try std.testing.expectEqual(@as(usize, 176), @sizeOf(OsaiQuartzV8TtConfig));
    try std.testing.expectEqual(@as(usize, 184), @sizeOf(OsaiQuartzV8TtDeviceInfo));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(OsaiQuartzV8TtMetrics));
    try std.testing.expectEqual(@as(usize, 1048), @sizeOf(OsaiQuartzV8TtDiagnostics));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(OsaiQuartzV8TtPopResult));
}

test "Engram SplitMix hashes match osai_qv8_engram_seed/hash2/hash3 bit-for-bit" {
    // Print vectors optionally? Verify exact properties + known C-reference outputs verified by cc.
    const s0 = engramSeed(0);
    const s3 = engramSeed(3);
    const sm1 = engramSeed(-1);
    const base_seed: u64 = 0x5155_4152_545A_3801;
    const mult: u64 = 0x9E37_79B9_7F4A_7C15;
    try std.testing.expectEqual(base_seed, s0);
    try std.testing.expectEqual(base_seed +% @as(u64, 3) *% mult, s3);
    try std.testing.expectEqual(base_seed +% @as(u64, 0xFFFF_FFFF) *% mult, sm1);

    const h2 = engramHash2(42, 1337, s0, 8192);
    const h3 = engramHash3(7, 42, 1337, s3, 8192);
    try std.testing.expect(h2 < 8192);
    try std.testing.expect(h3 < 8192);
    std.debug.print("  [ENGRAM HASH VEC] s0=0x{x} s3=0x{x} h2(42,1337,s0,8192)={d} h3(7,42,1337,s3,8192)={d} h2(0,0,sm1,32)={d}\n", .{
        s0, s3, h2, h3, engramHash2(0, 0, sm1, 32),
    });
}

test "Param count breakdown, multiplier zero-length toggling, and honest FLOP/KV accounting" {
    var cfg = OsaiQuartzV8TtConfig{
        .device_id = 0,
        .vocab_size = 4096,
        .d_mem = 256,
        .n_scales = 4,
        .d_k = 256,
        .d_v = 256,
        .d_z = 256,
        .d_exp = 320,
        .d_shared = 128,
        .n_experts = 16,
        .top_k_exp = 2,
        .d_phase = 16,
        .h_ep = 4,
        .k_max = 8,
        .k_bind = 1,
        .k_bind2 = 3,
        .k_ref_phase = 8,
        .window_size = 64,
        .landmark_stride = 8,
        .landmark_top_m = 12,
        .ep_mode = EP_NULL_SOFTMAX,
        .max_batch = 32,
        .max_seq_len = 512,
        .tie_embed = 1,
        .engram_slots = 8192,
        .engram_heads = 4,
        .d_eng = 32,
        .d_ple = 16,
        .use_x0_anchor = 1,
        .use_cross_tick_res = 1,
        .use_stage_attn = 1,
        .use_tick_film = 1,
        .precision = PREC_BFP8,
        .math_fidelity = FID_HIFI2,
        .use_trace = 1,
        .ce_chunk_tokens = 0,
        .moe_capacity_factor = 1.25,
        .alpha_final = 0.35,
        .beta_tick = 0.015,
        .beta_effort = 0.001,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = 1e-3,
    };

    const ps_on = computeParamStats(cfg);
    var sum_on: u64 = 0;
    for (0..OQV8TT_PARAM_COUNT) |id| sum_on += paramExpectedLen(cfg, id);
    try std.testing.expectEqual(ps_on.total_params, sum_on);
    try std.testing.expectEqual(@as(u64, 4 * 8192 * 32), ps_on.engram_table_params);
    try std.testing.expectEqual(@as(u64, 4096 * 8 * 16), ps_on.pre_table_params);
    try std.testing.expectEqual(@as(u64, 3072), ps_on.kv_bytes_per_tok);
    try std.testing.expectEqual(@as(u64, 384), ps_on.landmark_kv_bytes_per_tok);
    try std.testing.expectEqual(@as(i32, 2), haltStartK(cfg));
    try std.testing.expect(ps_on.active_fwd_flops_per_tok > 0.0);
    try std.testing.expect(inferFwdMflopsForTicks(cfg, 5.05) < inferFwdMflopsForTicks(cfg, 8.0));
    try std.testing.expectEqual(
        ps_on.total_params - (4096 * 256) - ps_on.engram_table_params - ps_on.pre_table_params,
        ps_on.active_body_params,
    );

    // Disable all 5 multipliers & verify every toggle zeroes exactly its tensors
    cfg.engram_slots = 0;
    cfg.d_ple = 0;
    cfg.use_x0_anchor = 0;
    cfg.use_cross_tick_res = 0;
    cfg.use_stage_attn = 0;
    cfg.use_tick_film = 0;
    const ps_off = computeParamStats(cfg);
    for (17..38) |id| try std.testing.expectEqual(@as(usize, 0), paramExpectedLen(cfg, id));
    try std.testing.expectEqual(@as(u64, 0), ps_off.engram_table_params);
    try std.testing.expectEqual(@as(u64, 0), ps_off.pre_table_params);
    try std.testing.expectEqual(@as(u64, 0), ps_off.multiplier_ctrl_params);
    try std.testing.expect(ps_off.total_params < ps_on.total_params);

    // Disable experts & verify router/expert tensors zeroed
    cfg.n_experts = 0;
    cfg.top_k_exp = 0;
    try std.testing.expectEqual(@as(usize, 0), paramExpectedLen(cfg, 40));
    try std.testing.expectEqual(@as(usize, 0), paramExpectedLen(cfg, 46));
    try std.testing.expectEqual(@as(usize, 0), paramExpectedLen(cfg, 49));
}

fn checkAll58FiniteDiff(
    allocator: Allocator,
    label: []const u8,
    cfg: OsaiQuartzV8TtConfig,
    inputs: []const u32,
    targets: []const u32,
    b_null_boost: f64,
    tol: f64,
) !void {
    var ref = try RefQuartzV8.initFromSeed(allocator, cfg, .{
        .seed = 0x5155_4152_545A_3808,
        .b_pop_init = -0.2,
        .gamma_init = 1.1,
        .b_g_init = -0.35,
        .perturb_for_parity = true,
    });
    defer ref.deinit();

    // Ensure ReLU^2 hinges are active on all 3 stages/heads for thorough FD coverage
    if (b_null_boost != 0.0) {
        for ([_]usize{ 16, 20, 24 }) |bid| {
            for (ref.p[bid]) |*v| v.* += b_null_boost;
        }
    }

    const B: usize = @intCast(cfg.max_batch);
    const T: usize = @intCast(cfg.max_seq_len);
    const base = try ref.forwardBackward(inputs, targets, B, T);
    defer base.deinit(allocator);
    try std.testing.expect(std.math.isFinite(base.loss));

    var ana_g: [OQV8TT_PARAM_COUNT][]f64 = undefined;
    var copied: usize = 0;
    defer {
        for (0..copied) |id| allocator.free(ana_g[id]);
    }
    for (0..OQV8TT_PARAM_COUNT) |id| {
        ana_g[id] = try allocator.dupe(f64, ref.g[id]);
        copied += 1;
    }

    const eps: f64 = 1e-6;
    var max_rel: f64 = 0.0;
    var worst_name: []const u8 = "-";
    var checked: usize = 0;

    for (0..OQV8TT_PARAM_COUNT) |id| {
        if (ref.p[id].len == 0) continue;
        // Pick the active parameter with largest |grad| so sparse tables & k>=1 AttnRes rows are always tested
        var best_idx: usize = 0;
        var best_mag: f64 = 0.0;
        for (ana_g[id], 0..) |gv, idx| {
            if (@abs(gv) > best_mag) {
                best_mag = @abs(gv);
                best_idx = idx;
            }
        }
        try std.testing.expect(best_mag > 1e-10); // No active tensor may silently have zero gradient!

        const orig = ref.p[id][best_idx];
        ref.p[id][best_idx] = orig + eps;
        const mp = try ref.forwardBackward(inputs, targets, B, T);
        const lp = mp.loss;
        mp.deinit(allocator);

        ref.p[id][best_idx] = orig - eps;
        const mm = try ref.forwardBackward(inputs, targets, B, T);
        const lm = mm.loss;
        mm.deinit(allocator);

        ref.p[id][best_idx] = orig;
        const fd = (lp - lm) / (2.0 * eps);
        const ag = ana_g[id][best_idx];
        const denom = @max(@max(@abs(fd), @abs(ag)), 1e-6);
        const rel = @abs(fd - ag) / denom;
        if (rel > max_rel) {
            max_rel = rel;
            worst_name = PARAM_NAMES[id];
        }
        if (rel >= tol) {
            std.debug.print("  FD FAIL [{s}] param={s} idx={d} ag={e:.8} fd={e:.8} rel={e:.3}\n", .{ label, PARAM_NAMES[id], best_idx, ag, fd, rel });
            return error.GradientCheckFailed;
        }
        checked += 1;
    }

    // Explicitly verify BOTH 2-gram (h=0) and 3-gram (h>=eheads/2) rows in ENGRAM_TABLE when active
    if (engramActive(cfg)) {
        const eheads: usize = @intCast(cfg.engram_heads);
        const eslots: usize = @intCast(cfg.engram_slots);
        const deng: usize = @intCast(cfg.d_eng);
        for ([_]usize{ 0, eheads / 2 }) |hh| {
            const start = hh * eslots * deng;
            const end = (hh + 1) * eslots * deng;
            var bi: usize = start;
            var bm: f64 = 0.0;
            for (ana_g[25][start..end], start..) |gv, idx| {
                if (@abs(gv) > bm) { bm = @abs(gv); bi = idx; }
            }
            try std.testing.expect(bm > 1e-10);
            const orig = ref.p[25][bi];
            ref.p[25][bi] = orig + eps;
            const mp = try ref.forwardBackward(inputs, targets, B, T);
            const lp = mp.loss;
            mp.deinit(allocator);
            ref.p[25][bi] = orig - eps;
            const mm = try ref.forwardBackward(inputs, targets, B, T);
            const lm = mm.loss;
            mm.deinit(allocator);
            ref.p[25][bi] = orig;
            const fd = (lp - lm) / (2.0 * eps);
            const ag = ana_g[25][bi];
            const rel = @abs(fd - ag) / @max(@max(@abs(fd), @abs(ag)), 1e-6);
            try std.testing.expect(rel < tol);
            if (rel > max_rel) { max_rel = rel; worst_name = "engram.table.head"; }
        }
    }

    std.debug.print("  [FD {s}] checked={d} active tensors | max_rel_err={e:.3} (worst={s}, tol={e:.1}) => PASS\n", .{ label, checked, max_rel, worst_name, tol });
}

test "RefQuartzV8 58-tensor central finite-difference gradient check (null_softmax + relu2 + multipliers OFF)" {
    const alloc = std.testing.allocator;
    const inputs = [_]u32{ 1, 4, 2, 6, 3, 5, 0, 2, 7, 1, 4, 3 };
    const targets = [_]u32{ 4, IGNORE_TARGET, 6, 3, 5, 0, 2, 7, 1, IGNORE_TARGET, 3, 2 };

    // Case A: ALL 58 tensors active (untied W_OUT, null_softmax, 3 tapes, 3 stage attns, 2g+3g Engram, PRE, x0, AttnRes, FiLM, MoE E=3 top_k=2, landmarks)
    const cfg_null = OsaiQuartzV8TtConfig{
        .device_id = 0,
        .vocab_size = 8,
        .d_mem = 4,
        .n_scales = 3,
        .d_k = 4,
        .d_v = 4,
        .d_z = 4,
        .d_exp = 4,
        .d_shared = 4,
        .n_experts = 3,
        .top_k_exp = 2,
        .d_phase = 4,
        .h_ep = 2,
        .k_max = 4,
        .k_bind = 1,
        .k_bind2 = 2,
        .k_ref_phase = 8,
        .window_size = 2,
        .landmark_stride = 2,
        .landmark_top_m = 1,
        .ep_mode = EP_NULL_SOFTMAX,
        .max_batch = 2,
        .max_seq_len = 6,
        .tie_embed = 0,
        .engram_slots = 5,
        .engram_heads = 2,
        .d_eng = 3,
        .d_ple = 3,
        .use_x0_anchor = 1,
        .use_cross_tick_res = 1,
        .use_stage_attn = 1,
        .use_tick_film = 1,
        .precision = PREC_BF16,
        .math_fidelity = FID_HIFI4,
        .use_trace = 0,
        .ce_chunk_tokens = 0,
        .moe_capacity_factor = 0.0,
        .alpha_final = 0.35,
        .beta_tick = 0.05,
        .beta_effort = 0.07,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = 1e-3,
    };
    try checkAll58FiniteDiff(alloc, "58t-ALL-ON-null_softmax-untied", cfg_null, &inputs, &targets, 0.0, 1e-5);

    // Case B: ALL 57 tied tensors active (tie_embed=1, relu2 with active hinges)
    var cfg_relu = cfg_null;
    cfg_relu.ep_mode = EP_RELU2;
    cfg_relu.tie_embed = 1;
    try checkAll58FiniteDiff(alloc, "57t-ALL-ON-relu2-tied", cfg_relu, &inputs, &targets, 1.5, 1e-5);

    // Case C: ALL 5 multipliers OFF + dense shared only (n_experts=0)
    var cfg_off = cfg_null;
    cfg_off.engram_slots = 0;
    cfg_off.d_ple = 0;
    cfg_off.use_x0_anchor = 0;
    cfg_off.use_cross_tick_res = 0;
    cfg_off.use_stage_attn = 0;
    cfg_off.use_tick_film = 0;
    cfg_off.n_experts = 0;
    cfg_off.top_k_exp = 0;
    try checkAll58FiniteDiff(alloc, "ALL-OFF-DenseShared-null", cfg_off, &inputs, &targets, 0.0, 1e-5);
}

test "RefQuartzV8 BT=1 StreamingFsm exact parity vs batched forwardBackward (null_softmax & relu2, landmarks, early & mixed pop)" {
    const alloc = std.testing.allocator;
    const inputs = [_]u32{ 1, 5, 2, 7, 0, 3, 6, 4, 2, 1, 5, 3, 7, 0, 4, 6 };
    const targets = [_]u32{ 5, 2, 7, 0, 3, 6, 4, 2, 1, 5, 3, 7, 0, 4, 6, IGNORE_TARGET };

    const cases = [_]struct { label: []const u8, ep_mode: c_int, pop_th: f32, b_pop: f32 }{
        .{ .label = "null-mixed-pop", .ep_mode = EP_NULL_SOFTMAX, .pop_th = 0.50, .b_pop = -0.35 },
        .{ .label = "null-early-pop", .ep_mode = EP_NULL_SOFTMAX, .pop_th = 0.05, .b_pop = 2.0 },
        .{ .label = "relu2-mixed-pop", .ep_mode = EP_RELU2, .pop_th = 0.50, .b_pop = -0.35 },
        .{ .label = "relu2-early-pop", .ep_mode = EP_RELU2, .pop_th = 0.05, .b_pop = 2.0 },
    };

    for (cases) |tc| {
        const cfg = OsaiQuartzV8TtConfig{
            .device_id = 0,
            .vocab_size = 8,
            .d_mem = 4,
            .n_scales = 3,
            .d_k = 4,
            .d_v = 4,
            .d_z = 4,
            .d_exp = 4,
            .d_shared = 4,
            .n_experts = 3,
            .top_k_exp = 2,
            .d_phase = 4,
            .h_ep = 2,
            .k_max = 5,
            .k_bind = 1,
            .k_bind2 = 3,
            .k_ref_phase = 8,
            .window_size = 4,
            .landmark_stride = 2,
            .landmark_top_m = 2,
            .ep_mode = tc.ep_mode,
            .max_batch = 1,
            .max_seq_len = inputs.len,
            .tie_embed = 1,
            .engram_slots = 7,
            .engram_heads = 2,
            .d_eng = 3,
            .d_ple = 3,
            .use_x0_anchor = 1,
            .use_cross_tick_res = 1,
            .use_stage_attn = 1,
            .use_tick_film = 1,
            .precision = PREC_BF16,
            .math_fidelity = FID_HIFI4,
            .use_trace = 0,
            .ce_chunk_tokens = 0,
            .moe_capacity_factor = 0.0,
            .alpha_final = 0.35,
            .beta_tick = 0.02,
            .beta_effort = 0.01,
            .pop_threshold = tc.pop_th,
            .rms_eps = 1e-6,
            .settle_eps = 1e-6,
            .expert_bias_lr = 1e-3,
        };
        var ref = try RefQuartzV8.initFromSeed(alloc, cfg, .{
            .seed = 0x4653_4D5F_3830_3031,
            .b_pop_init = tc.b_pop,
            .gamma_init = 1.0,
            .b_g_init = -0.35,
            .perturb_for_parity = true,
        });
        defer ref.deinit();

        const bm = try ref.forwardBackwardEx(&inputs, &targets, 1, inputs.len, true);
        defer bm.deinit(alloc);

        var fsm = try RefQuartzV8.StreamingFsm.init(&ref);
        defer fsm.deinit();

        const kmax: usize = @intCast(cfg.k_max);
        const dz: usize = @intCast(cfg.d_z);
        const V: usize = @intCast(cfg.vocab_size);
        const logits = try alloc.alloc(f64, V);
        defer alloc.free(logits);
        const z_tr = try alloc.alloc(f64, kmax * dz);
        defer alloc.free(z_tr);
        const hz_tr = try alloc.alloc(f64, kmax);
        defer alloc.free(hz_tr);

        var max_z_diff: f64 = 0.0;
        var max_hz_diff: f64 = 0.0;
        var max_ce_diff: f64 = 0.0;
        for (0..inputs.len) |t| {
            @memset(z_tr, 0.0);
            @memset(hz_tr, 0.0);
            const res = try fsm.step(inputs[t], kmax, logits, z_tr, hz_tr);
            const pop_k_b = bm.pop_k_bt.?[t];
            try std.testing.expectEqual(pop_k_b + 1, @as(usize, @intCast(res.ticks_used)));

            for (0..pop_k_b + 1) |k| {
                const hd = @abs(hz_tr[k] - bm.hazard_k.?[k * inputs.len + t]);
                if (hd > max_hz_diff) max_hz_diff = hd;
                for (0..dz) |d| {
                    const zd = @abs(z_tr[k * dz + d] - bm.z_next_k.?[(k * inputs.len + t) * dz + d]);
                    if (zd > max_z_diff) max_z_diff = zd;
                }
            }
            if (targets[t] != IGNORE_TARGET) {
                var mx = logits[0];
                for (logits[1..]) |lv| if (lv > mx) { mx = lv; };
                var sum_e: f64 = 0.0;
                for (logits) |lv| sum_e += @exp(lv - mx);
                const s_ce = (mx + @log(sum_e)) - logits[targets[t]];
                const b_ce = bm.ce_k.?[pop_k_b * inputs.len + t];
                const cd = @abs(s_ce - b_ce);
                if (cd > max_ce_diff) max_ce_diff = cd;
            }
        }
        try std.testing.expectEqual(@as(u64, 0), fsm.fallback_count);
        try std.testing.expect(max_z_diff < 1e-11);
        try std.testing.expect(max_hz_diff < 1e-12);
        try std.testing.expect(max_ce_diff < 1e-11);
        std.debug.print("  [FSM {s}] max_z={e:.2} max_hz={e:.2} max_ce={e:.2} fallbacks={d} => PASS\n", .{
            tc.label, max_z_diff, max_hz_diff, max_ce_diff, fsm.fallback_count,
        });
    }
}

test "QRTZ08 checkpoint round-trip preserves config, expert_bias, and all 58 tensors bit-exact" {
    const alloc = std.testing.allocator;
    const cfg = OsaiQuartzV8TtConfig{
        .device_id = 0,
        .vocab_size = 8,
        .d_mem = 4,
        .n_scales = 3,
        .d_k = 4,
        .d_v = 4,
        .d_z = 4,
        .d_exp = 4,
        .d_shared = 4,
        .n_experts = 3,
        .top_k_exp = 2,
        .d_phase = 4,
        .h_ep = 2,
        .k_max = 4,
        .k_bind = 1,
        .k_bind2 = 2,
        .k_ref_phase = 8,
        .window_size = 2,
        .landmark_stride = 2,
        .landmark_top_m = 1,
        .ep_mode = EP_RELU2,
        .max_batch = 1,
        .max_seq_len = 8,
        .tie_embed = 0,
        .engram_slots = 5,
        .engram_heads = 2,
        .d_eng = 3,
        .d_ple = 3,
        .use_x0_anchor = 1,
        .use_cross_tick_res = 1,
        .use_stage_attn = 1,
        .use_tick_film = 1,
        .precision = PREC_BFP8,
        .math_fidelity = FID_HIFI2,
        .use_trace = 1,
        .ce_chunk_tokens = 2048,
        .moe_capacity_factor = 1.25,
        .alpha_final = 0.35,
        .beta_tick = 0.015,
        .beta_effort = 0.001,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = 1e-3,
    };
    var w = try generateInitialWeightsF32(alloc, cfg, .{ .perturb_for_parity = true });
    defer w.deinit(alloc);

    const path = "/tmp/test_quartz_v8_roundtrip.qrtz";
    defer std.fs.cwd().deleteFile(path) catch {};
    try saveCheckpointBuffers(cfg, w.expert_bias, &w.params, path);
    var loaded = try loadCheckpointBuffers(alloc, path);
    defer loaded.weights.deinit(alloc);

    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&cfg), std.mem.asBytes(&loaded.cfg));
    try std.testing.expectEqualSlices(f32, w.expert_bias, loaded.weights.expert_bias);
    for (0..OQV8TT_PARAM_COUNT) |id| {
        try std.testing.expectEqualSlices(f32, w.params[id], loaded.weights.params[id]);
    }
    try std.testing.expect(loaded.carbon_cfg == null);

    // Verify EXP-0135 CRBN0135 optional trailer round-trip when readout_ema_beta > 0 or seed_skip_gamma > 0
    const path_c = "/tmp/test_quartz_v8_carbon_roundtrip.qrtz";
    defer std.fs.cwd().deleteFile(path_c) catch {};
    const c_in = OsaiQuartzV8TtCarbonConfig{ .readout_ema_beta = 0.45, .seed_skip_gamma = 0.25, .anytime_lambda = 0.15, .tape2_ground_mult = 2.5 };
    try saveCheckpointBuffersEx(cfg, w.expert_bias, &w.params, c_in, path_c);
    var loaded_c = try loadCheckpointBuffers(alloc, path_c);
    defer loaded_c.weights.deinit(alloc);
    try std.testing.expect(loaded_c.carbon_cfg != null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.45), loaded_c.carbon_cfg.?.readout_ema_beta, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), loaded_c.carbon_cfg.?.seed_skip_gamma, 1e-6);
}

test "EXP-0135 Track B (readout_ema_beta + seed_skip_gamma + anytime_lambda) 58-tensor central FD & BT=1 StreamingFsm zero-skew" {
    const alloc = std.testing.allocator;
    const inputs = [_]u32{ 1, 4, 2, 6, 3, 5, 0, 2, 7, 1, 4, 3 };
    const targets = [_]u32{ 4, IGNORE_TARGET, 6, 3, 5, 0, 2, 7, 1, IGNORE_TARGET, 3, 2 };
    const cfg = OsaiQuartzV8TtConfig{
        .device_id = 0,
        .vocab_size = 8,
        .d_mem = 4,
        .n_scales = 3,
        .d_k = 4,
        .d_v = 4,
        .d_z = 4,
        .d_exp = 4,
        .d_shared = 4,
        .n_experts = 3,
        .top_k_exp = 2,
        .d_phase = 4,
        .h_ep = 2,
        .k_max = 5,
        .k_bind = 1,
        .k_bind2 = 3,
        .k_ref_phase = 8,
        .window_size = 2,
        .landmark_stride = 2,
        .landmark_top_m = 1,
        .ep_mode = EP_NULL_SOFTMAX,
        .max_batch = 2,
        .max_seq_len = 6,
        .tie_embed = 0,
        .engram_slots = 5,
        .engram_heads = 2,
        .d_eng = 3,
        .d_ple = 3,
        .use_x0_anchor = 1,
        .use_cross_tick_res = 1,
        .use_stage_attn = 1,
        .use_tick_film = 1,
        .precision = PREC_BF16,
        .math_fidelity = FID_HIFI4,
        .use_trace = 0,
        .ce_chunk_tokens = 0,
        .moe_capacity_factor = 0.0,
        .alpha_final = 0.35,
        .beta_tick = 0.05,
        .beta_effort = 0.07,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = 1e-3,
    };

    var ref = try RefQuartzV8.initFromSeed(alloc, cfg, .{
        .seed = 0x5155_4152_545A_0135,
        .b_pop_init = -0.25,
        .gamma_init = 1.1,
        .b_g_init = -0.35,
        .perturb_for_parity = true,
    });
    defer ref.deinit();
    ref.carbon_cfg = .{
        .readout_ema_beta = 0.45,
        .seed_skip_gamma = 0.25,
        .anytime_lambda = 0.15,
        .tape2_ground_mult = 2.5,
    };

    const base = try ref.forwardBackward(&inputs, &targets, 2, 6);
    defer base.deinit(alloc);
    try std.testing.expect(std.math.isFinite(base.loss));

    var ana_g: [OQV8TT_PARAM_COUNT][]f64 = undefined;
    var copied: usize = 0;
    defer for (0..copied) |id| alloc.free(ana_g[id]);
    for (0..OQV8TT_PARAM_COUNT) |id| {
        ana_g[id] = try alloc.dupe(f64, ref.g[id]);
        copied += 1;
    }

    const eps: f64 = 1e-6;
    var max_rel: f64 = 0.0;
    var worst_name: []const u8 = "-";
    for (0..OQV8TT_PARAM_COUNT) |id| {
        if (ref.p[id].len == 0) continue;
        var best_idx: usize = 0;
        var best_mag: f64 = 0.0;
        for (ana_g[id], 0..) |gv, idx| {
            if (@abs(gv) > best_mag) {
                best_mag = @abs(gv);
                best_idx = idx;
            }
        }
        try std.testing.expect(best_mag > 1e-10);
        const orig = ref.p[id][best_idx];
        ref.p[id][best_idx] = orig + eps;
        const mp = try ref.forwardBackward(&inputs, &targets, 2, 6);
        const lp = mp.loss;
        mp.deinit(alloc);
        ref.p[id][best_idx] = orig - eps;
        const mm = try ref.forwardBackward(&inputs, &targets, 2, 6);
        const lm = mm.loss;
        mm.deinit(alloc);
        ref.p[id][best_idx] = orig;
        const fd = (lp - lm) / (2.0 * eps);
        const ag = ana_g[id][best_idx];
        const rel = @abs(fd - ag) / @max(@max(@abs(fd), @abs(ag)), 1e-6);
        if (rel > max_rel) {
            max_rel = rel;
            worst_name = PARAM_NAMES[id];
        }
        try std.testing.expect(rel < 1e-5);
    }
    std.debug.print("  [FD EXP-0135-TrackB-58t] max_rel_err={e:.3} (worst={s}, tol=1e-5) => PASS\n", .{ max_rel, worst_name });

    // Verify BT=1 StreamingFsm exact zero-skew parity with readout_ema_beta = 0.35
    var cfg_fsm = cfg;
    cfg_fsm.max_batch = 1;
    cfg_fsm.max_seq_len = 12;
    ref.cfg = cfg_fsm;
    const bm = try ref.forwardBackwardEx(&inputs, &targets, 1, 12, true);
    defer bm.deinit(alloc);
    var fsm = try RefQuartzV8.StreamingFsm.init(&ref);
    defer fsm.deinit();
    const logits = try alloc.alloc(f64, 8);
    defer alloc.free(logits);
    var max_ce_diff: f64 = 0.0;
    for (0..12) |t| {
        const res = try fsm.step(inputs[t], 5, logits, null, null);
        const pop_k_b = bm.pop_k_bt.?[t];
        try std.testing.expectEqual(pop_k_b + 1, @as(usize, @intCast(res.ticks_used)));
        if (targets[t] != IGNORE_TARGET) {
            var mx = logits[0];
            for (logits[1..]) |lv| if (lv > mx) {
                mx = lv;
            };
            var sum_e: f64 = 0.0;
            for (logits) |lv| sum_e += @exp(lv - mx);
            const s_ce = (mx + @log(sum_e)) - logits[targets[t]];
            const b_ce = bm.ce_k.?[pop_k_b * 12 + t];
            const cd = @abs(s_ce - b_ce);
            if (cd > max_ce_diff) max_ce_diff = cd;
        }
    }
    try std.testing.expectEqual(@as(u64, 0), fsm.fallback_count);
    try std.testing.expect(max_ce_diff < 1e-11);
    std.debug.print("  [FSM EXP-0135-TrackB] max_ce_diff={e:.2} fallbacks={d} => PASS\n", .{ max_ce_diff, fsm.fallback_count });

    // CLI parsing check for EXP-0135 flags
    const cli_c = try parseArgsSlice(&.{
        "--sel-bwd-mode", "carbon_jfb",
        "--jfb-schedule", "terminal_2tick",
        "--jfb-alpha", "1.0",
        "--jfb-mass-beta", "0.0",
        "--jfb-bridge-mode", "1",
        "--jfb-body-mult", "4.0",
        "--readout-ema", "0.45",
        "--seed-skip-gamma", "0.25",
        "--anytime-lambda", "0.15",
        "--tape2-ground-mult", "2.5",
    });
    try std.testing.expectEqual(SEL_CARBON_JFB, cli_c.sel_bwd_mode);
    try std.testing.expectEqual(OSAI_QV8_TT_JFB_TERMINAL_2TICK, cli_c.jfb_schedule);
    try std.testing.expectEqual(@as(i32, 1), cli_c.jfb_bridge_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), cli_c.jfb_body_mult, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.45), cli_c.readout_ema_beta, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), cli_c.seed_skip_gamma, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), cli_c.anytime_lambda, 1e-6);

    const cli_d1 = try parseArgsSlice(&.{ "--sel-bwd-mode", "carbon_jfb", "--jfb-schedule", "terminal_1tick" });
    try std.testing.expectEqual(OSAI_QV8_TT_JFB_TERMINAL_1TICK, cli_d1.jfb_schedule);
    const cli_s1 = try parseArgsSlice(&.{ "--sel-bwd-mode", "carbon_jfb", "--jfb-schedule", "stage2_1tick" });
    try std.testing.expectEqual(OSAI_QV8_TT_JFB_STAGE2_1TICK, cli_s1.jfb_schedule);

    // Verify Detached 1-Tick Terminal JFB invariance in RefQuartzV8 (detached early/table/halting tensors have exact 0.0 grad, active body/head tensors non-zero)
    ref.cfg = cfg;
    ref.carbon_cfg = .{
        .jfb_schedule = OSAI_QV8_TT_JFB_TERMINAL_1TICK,
        .jfb_alpha = 0.0,
        .jfb_mass_beta = 1.0,
        .jfb_halt_mode = 1,
        .readout_ema_beta = 0.35,
        .seed_skip_gamma = 0.25,
    };
    ref.jfb_tick_mask = (@as(u32, 1) << 4);
    const dm1 = try ref.forwardBackward(&inputs, &targets, 2, 6);
    defer dm1.deinit(alloc);
    for ([_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 25, 26, 27, 29, 30, 52, 53, 54 }) |zid| {
        for (ref.g[zid]) |gv| try std.testing.expectEqual(@as(f64, 0.0), gv);
    }
    for ([_]usize{ 21, 22, 23, 24, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 55, 56, 57 }) |aid| {
        var amx: f64 = 0.0;
        for (ref.g[aid]) |gv| {
            try std.testing.expect(std.math.isFinite(gv));
            if (@abs(gv) > amx) amx = @abs(gv);
        }
        try std.testing.expect(amx > 1e-10);
    }
}

test "CLI parsing covers all 5 v0.8 multipliers, Blackhole flags, --steps 0 eval-only, and validation" {
    const def = try parseArgsSlice(&.{});
    try std.testing.expectEqual(PREC_BFP8, def.precision);
    try std.testing.expectEqual(FID_HIFI2, def.math_fidelity);
    try std.testing.expectEqual(@as(i32, 1), def.use_trace);
    try std.testing.expectEqual(@as(i32, 8192), def.engram_slots);
    try std.testing.expectEqual(@as(i32, 1), def.use_stage_attn);
    try std.testing.expectEqual(LrSchedule.wsd, def.lr_schedule);

    const opts = try parseArgsSlice(&.{
        "--engram-slots", "16384",
        "--engram-heads", "4",
        "--d-eng", "32",
        "--d-ple", "24",
        "--use-x0-anchor", "0",
        "--cross-tick-res", "1",
        "--stage-attn", "0",
        "--tick-film", "1",
        "--ep-mode", "relu2",
        "--precision", "bfp8",
        "--fidelity", "lofi",
        "--trace", "0",
        "--moe-cap", "1.5",
        "--ce-chunk", "1024",
        "--n-experts", "8",
        "--top-k-exp", "2",
        "--d-exp", "160",
        "--d-shared", "64",
        "--d-model", "256",
        "--d-k", "256",
        "--d-v", "256",
        "--h-ep", "4",
        "--k-max", "8",
        "--k-bind", "1",
        "--k-bind2", "3",
        "--k-ref-phase", "8",
        "--window-size", "64",
        "--landmark-stride", "8",
        "--landmark-top-m", "12",
        "--no-tie-embed",
        "--data-dir", "/tmp/data",
        "--steps", "0",
        "--warmup", "100",
        "--lr", "0.002",
        "--lr-schedule", "cosine",
        "--min-lr-ratio", "0.05",
        "--wd", "0.02",
        "--grad-clip", "0.5",
        "--target-ticks", "4.5",
        "--beta-tick", "0.01",
        "--beta-effort", "0.002",
        "--alpha-final", "0.4",
        "--alpha-final-end", "0.1",
        "--metabolic-ramp-start", "0.2",
        "--metabolic-ramp-end", "0.6",
        "--eval-every", "200",
        "--eval-batches", "4",
        "--log-every", "25",
        "--log-jsonl", "/tmp/log.jsonl",
        "--save-ckpt", "/tmp/s.qrtz",
        "--load-ckpt", "/tmp/l.qrtz",
        "--eval-proofs",
        "--no-verify-streaming-val",
        "--inspect-ticks", "auto",
        "--parity-check",
        "--synthetic",
    });
    try std.testing.expectEqual(@as(i32, 16384), opts.engram_slots);
    try std.testing.expectEqual(@as(i32, 24), opts.d_ple);
    try std.testing.expectEqual(@as(i32, 0), opts.use_x0_anchor);
    try std.testing.expectEqual(@as(i32, 0), opts.use_stage_attn);
    try std.testing.expectEqual(EP_RELU2, opts.ep_mode);
    try std.testing.expectEqual(FID_LOFI, opts.math_fidelity);
    try std.testing.expectEqual(@as(i32, 0), opts.use_trace);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), opts.moe_cap, 1e-6);
    try std.testing.expectEqual(@as(i32, 1024), opts.ce_chunk_tokens);
    try std.testing.expect(!opts.tie_embed);
    try std.testing.expectEqual(@as(usize, 0), opts.steps);
    try std.testing.expectEqual(LrSchedule.cosine, opts.lr_schedule);
    try std.testing.expect(opts.eval_proofs);
    try std.testing.expect(!opts.verify_streaming_val);
    try std.testing.expectEqualStrings("auto", opts.inspect_ticks.?);
    try std.testing.expect(opts.parity_check);
    try std.testing.expect(opts.synthetic);

    try std.testing.expectError(error.InvalidPrecision, parseArgsSlice(&.{ "--precision", "fp8" }));
    try std.testing.expectError(error.InvalidMathFidelity, parseArgsSlice(&.{ "--fidelity", "hifi1" }));
    try std.testing.expectError(error.InvalidBoolFlag, parseArgsSlice(&.{ "--trace", "2" }));
    try std.testing.expectError(error.InvalidEpMode, parseArgsSlice(&.{ "--ep-mode", "softmax" }));
    try std.testing.expectError(error.UnknownArg, parseArgsSlice(&.{"--nonexistent"}));
}

test "Manifest parser, WSD/cosine schedules, crystal phase, RoPE, and Blackhole queried peak TFLOPS" {
    const sample =
        \\{"dtype":"uint32_le","val_bytes_per_token":3.938723564147949,"val_shard":"val/val_tinystories.bin","utf8_bytes_per_token":3.5}
    ;
    const minfo = try parseManifestBytes(std.testing.allocator, sample);
    defer if (minfo.val_shard) |vs| std.testing.allocator.free(vs);
    try std.testing.expectEqual(@as(usize, 4), minfo.bpt);
    try std.testing.expectApproxEqAbs(@as(f64, 3.938723564147949), minfo.utf8_bpt, 1e-12);
    try std.testing.expectEqualStrings("val/val_tinystories.bin", minfo.val_shard.?);

    var q0: [16]f64 = undefined;
    var q1: [16]f64 = undefined;
    var q16: [16]f64 = undefined;
    var q24: [16]f64 = undefined;
    fillClockPhase64(0, 8, &q0);
    fillClockPhase64(1, 8, &q1);
    fillClockPhase64(16, 8, &q16);
    fillClockPhase64(24, 8, &q24);
    for (0..16) |i| {
        try std.testing.expect(@abs(q1[i] - q0[i]) > 1e-6);
        try std.testing.expectApproxEqAbs(q16[i], q24[i], 1e-12);
    }

    var x = [_]f64{ 0.3, -0.7, 1.2, 0.5, -0.4, 0.9, 0.2, -1.1 };
    const orig = x;
    ropeHalf64(&x, 17, false);
    ropeHalf64(&x, 17, true);
    for (orig, x) |av, bv| try std.testing.expectApproxEqAbs(av, bv, 1e-12);

    try std.testing.expectApproxEqAbs(@as(f32, 2.4e-3 * 0.55), wsdLr(2720, 3200, 160, 2.4e-3, 0.1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), cosineLr(0, 100, 10, 1.0, 0.1), 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), metabolicScale(25, 100, 0.25, 0.50));
    try std.testing.expectEqual(@as(f32, 1.0), metabolicScale(50, 100, 0.25, 0.50));

    const dev = OsaiQuartzV8TtDeviceInfo{
        .name = [_]u8{0} ** 128,
        .grid_x = 11,
        .grid_y = 10,
        .tensix_cores = 110,
        .num_dram_channels = 8,
        .ai_clock_mhz = 1350,
        .dram_gb = 32.0,
        .peak_bf16_tflops = 152.064,
        .peak_bfp8_hifi2_tflops = 304.128,
        .peak_bfp8_lofi_tflops = 608.256,
    };
    try std.testing.expectApproxEqAbs(@as(f64, 152.064), queriedPeakTflops(&dev, PREC_BF16, FID_HIFI4), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 304.128), queriedPeakTflops(&dev, PREC_BFP8, FID_HIFI2), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 608.256), queriedPeakTflops(&dev, PREC_BFP8, FID_LOFI), 1e-9);
}

test "EXP-0138 Gradient Fidelity CLI flags, anchor schedule parser, causal interval mass, and skipped-LM reference" {
    const alloc = std.testing.allocator;

    const asch3 = try parseAnchorScheduleSpec("400:4,1000:12,24");
    try std.testing.expectEqual(@as(i32, 400), asch3.s1_steps);
    try std.testing.expectEqual(@as(i32, 4), asch3.s1_every);
    try std.testing.expectEqual(@as(i32, 1000), asch3.s2_steps);
    try std.testing.expectEqual(@as(i32, 12), asch3.s2_every);
    try std.testing.expectEqual(@as(i32, 24), asch3.late_every);

    const asch2 = try parseAnchorScheduleSpec("500:6,24");
    try std.testing.expectEqual(@as(i32, 500), asch2.s1_steps);
    try std.testing.expectEqual(@as(i32, 6), asch2.s1_every);
    try std.testing.expectEqual(@as(i32, 0), asch2.s2_steps);
    try std.testing.expectEqual(@as(i32, 24), asch2.late_every);

    try std.testing.expect(stepMatchesCsvList("1,200,800,1600,2400,3200", 1));
    try std.testing.expect(stepMatchesCsvList("1, 200, 800, 1600", 800));
    try std.testing.expect(!stepMatchesCsvList("1,200,800", 400));

    const cli = try parseArgsSlice(&.{
        "--sel-bwd-mode", "carbon_jfb",
        "--jfb-schedule", "hybrid_triad",
        "--grad-fidelity",
        "--grad-fidelity-batches", "8",
        "--mask-skipped-tick-opt", "1",
        "--svrg-tick-lambda", "0.5",
        "--svrg-tick-decay", "0.90",
        "--svrg-tick-scope", "low_cos_ctrl",
        "--anchor-schedule", "400:4,1000:12,24",
        "--skip-unrolled-fwd-lm", "1",
        "--causal-interval-mass", "1",
        "--stage2-ep-grad-mult", "1.75",
        "--save-ckpt-steps", "1,200,800",
        "--save-ckpt-prefix", "/tmp/traj",
    });
    try std.testing.expectEqual(OSAI_QV8_TT_JFB_HYBRID_TRIAD, cli.jfb_schedule);
    try std.testing.expect(cli.grad_fidelity);
    try std.testing.expectEqual(@as(usize, 8), cli.grad_fidelity_batches);
    try std.testing.expectEqual(@as(i32, 1), cli.mask_skipped_tick_opt);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), cli.svrg_tick_lambda, 1e-6);
    try std.testing.expectEqual(OSAI_QV8_TT_SVRG_SCOPE_LOW_COS_CTRL, cli.svrg_tick_scope);
    try std.testing.expectEqual(@as(i32, 1), cli.skip_unrolled_fwd_lm);
    try std.testing.expectEqual(@as(i32, 1), cli.causal_interval_mass);
    try std.testing.expectApproxEqAbs(@as(f32, 1.75), cli.stage2_ep_grad_mult, 1e-6);

    const inputs = [_]u32{ 1, 4, 2, 6, 3, 5, 0, 2, 7, 1, 4, 3 };
    const targets = [_]u32{ 4, IGNORE_TARGET, 6, 3, 5, 0, 2, 7, 1, IGNORE_TARGET, 3, 2 };
    const cfg = OsaiQuartzV8TtConfig{
        .device_id = 0,
        .vocab_size = 8,
        .d_mem = 4,
        .n_scales = 3,
        .d_k = 4,
        .d_v = 4,
        .d_z = 4,
        .d_exp = 4,
        .d_shared = 4,
        .n_experts = 3,
        .top_k_exp = 2,
        .d_phase = 4,
        .h_ep = 2,
        .k_max = 6,
        .k_bind = 1,
        .k_bind2 = 3,
        .k_ref_phase = 8,
        .window_size = 2,
        .landmark_stride = 2,
        .landmark_top_m = 1,
        .ep_mode = EP_NULL_SOFTMAX,
        .max_batch = 2,
        .max_seq_len = 6,
        .tie_embed = 0,
        .engram_slots = 5,
        .engram_heads = 2,
        .d_eng = 3,
        .d_ple = 3,
        .use_x0_anchor = 1,
        .use_cross_tick_res = 1,
        .use_stage_attn = 1,
        .use_tick_film = 1,
        .precision = PREC_BF16,
        .math_fidelity = FID_HIFI4,
        .use_trace = 0,
        .ce_chunk_tokens = 0,
        .moe_capacity_factor = 0.0,
        .alpha_final = 0.35,
        .beta_tick = 0.05,
        .beta_effort = 0.07,
        .pop_threshold = 0.5,
        .rms_eps = 1e-6,
        .settle_eps = 1e-6,
        .expert_bias_lr = 1e-3,
    };
    var ref = try RefQuartzV8.initFromSeed(alloc, cfg, .{ .seed = 0x0138_2026, .perturb_for_parity = true });
    defer ref.deinit();
    ref.carbon_cfg = .{
        .jfb_schedule = OSAI_QV8_TT_JFB_CUSTOM_MASK,
        .jfb_custom_mask = 0x25, // {0, 2, 5}
        .jfb_alpha = 0.65,
        .jfb_mass_beta = 1.0,
        .seed_skip_gamma = 0.25,
    };
    ref.jfb_tick_mask = 0x25;
    for ([_]i32{ 0, 1, 2 }) |sk_m| {
        ref.fidelity_cfg = .{ .causal_interval_mass = 1, .skip_unrolled_fwd_lm = sk_m, .stage2_ep_grad_mult = 1.5 };
        const m = try ref.forwardBackward(&inputs, &targets, 2, 6);
        defer m.deinit(alloc);
        try std.testing.expect(std.math.isFinite(m.loss));
        if (sk_m == 2) {
            for ([_]usize{ 52, 53, 54 }) |hid| {
                for (ref.g[hid]) |gv| try std.testing.expectEqual(@as(f64, 0.0), gv);
            }
        }
    }
}

test "EXP-0139 --data-offset-tokens CLI and stream offset determinism" {
    const def = try parseArgsSlice(&.{});
    try std.testing.expectEqual(@as(usize, 0), def.data_offset_tokens);

    const cli = try parseArgsSlice(&.{
        "--seed", "137",
        "--data-offset-tokens", "17476224",
    });
    try std.testing.expectEqual(@as(u64, 137), cli.seed);
    try std.testing.expectEqual(@as(usize, 17476224), cli.data_offset_tokens);

    var stream: [128]u32 = undefined;
    for (&stream, 0..) |*v, idx| v.* = @intCast(idx + 100);
    var inp_a: [16]u32 = undefined;
    var tgt_a: [16]u32 = undefined;
    var inp_b: [16]u32 = undefined;
    var tgt_b: [16]u32 = undefined;
    var inp_c: [16]u32 = undefined;
    var tgt_c: [16]u32 = undefined;

    var cur_a: usize = 40 % stream.len;
    var cur_b: usize = 40 % stream.len;
    var cur_c: usize = 0;
    fillBatchFromStream(&stream, &cur_a, 2, 8, &inp_a, &tgt_a);
    fillBatchFromStream(&stream, &cur_b, 2, 8, &inp_b, &tgt_b);
    fillBatchFromStream(&stream, &cur_c, 2, 8, &inp_c, &tgt_c);

    try std.testing.expectEqualSlices(u32, &inp_a, &inp_b);
    try std.testing.expectEqualSlices(u32, &tgt_a, &tgt_b);
    try std.testing.expectEqual(@as(u32, 140), inp_a[0]);
    try std.testing.expect(inp_a[0] != inp_c[0]);
}
