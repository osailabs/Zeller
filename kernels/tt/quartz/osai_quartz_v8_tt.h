#ifndef OSAI_QUARTZ_V8_TT_H
#define OSAI_QUARTZ_V8_TT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Project Quartz v0.8 ("Quartz-Multiplier") — Standalone Zero-Python C ABI
 * Target: Tenstorrent Blackhole (p150a, 11x10 = 110 Tensix cores, 32 GiB GDDR6)
 *
 * Catches Blackhole p150a up from Quartz v0.2 -> v0.8 in one unified engine:
 *   - v0.3..v0.7 core: ShortConv4 + 4-scale EchoBinder, RoPE + Learned Decay
 *     Episodic Attention (null_softmax & 0-softmax relu2), 3-Stage Residual
 *     Conceptual Tapes (Tape_0 -> Tape_1 -> Tape_2) with Zero-Skew Halting,
 *     Decoupled Memory Assimilation, DeepSeek-V3 Aux-Free Sigmoid Top-K MoE
 *     (static-capacity 3D-batched BFP8_B LoFi/HiFi2 Tensix GEMMs + Metal Trace).
 *   - v0.8 Quartz-Unique Compute Multipliers (all independently toggleable!):
 *     1. Recursive Context-Gated Engram (O(1) deterministic 2/3-gram hash table
 *        looked up once per token and dynamically re-queried by z_k each tick).
 *     2. Per-Recursion Embeddings (PRE: low-rank P[tok, k]) + Gated x0 Anchor.
 *     3. Cross-Tick AttnRes (depth-wise attention over prior thoughts z_0..z_k).
 *     4. Stage-Unshared Episodic Attention (W_Q_s, W_EP_OUT_s, log_decay_s, b_null_s).
 *     5. Crystal-FiLM (AdaRMS gamma_k/beta_k) + Per-Tick Expert Router Bias.
 * ============================================================================ */

#define OSAI_QV8_TT_IGNORE_TARGET 0xFFFFFFFFu

#define OSAI_QV8_TT_PREC_BF16 0
#define OSAI_QV8_TT_PREC_BFP8 1
#define OSAI_QV8_TT_PREC_BFP4 2

#define OSAI_QV8_TT_FID_LOFI  0
#define OSAI_QV8_TT_FID_HIFI2 1
#define OSAI_QV8_TT_FID_HIFI3 2
#define OSAI_QV8_TT_FID_HIFI4 3

#define OSAI_QV8_TT_EP_NULL_SOFTMAX 0
#define OSAI_QV8_TT_EP_RELU2        1

#define OSAI_QV8_TT_MAX_EXPERTS 64
#define OSAI_QV8_TT_MAX_KMAX    16
#define OSAI_QV8_TT_MAX_STAGES  3

/* Deterministic 64-bit SplitMix hash shared verbatim between C++ HAL & Zig CPU ref. */
static inline uint64_t osai_qv8_engram_seed(int32_t h) {
    return 0x51554152545A3801ULL + (uint64_t)(uint32_t)h * 0x9E3779B97F4A7C15ULL;
}

static inline uint32_t osai_qv8_engram_hash2(uint32_t a, uint32_t b, uint64_t seed, uint32_t slots) {
    uint64_t x = ((uint64_t)a * 0x9E3779B97F4A7C15ULL) ^
                 ((uint64_t)b * 0xBF58476D1CE4E5B9ULL) ^ seed;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (uint32_t)(x % (uint64_t)slots);
}

static inline uint32_t osai_qv8_engram_hash3(uint32_t a, uint32_t b, uint32_t c, uint64_t seed, uint32_t slots) {
    uint64_t x = ((uint64_t)a * 0x9E3779B97F4A7C15ULL) ^
                 ((uint64_t)b * 0xBF58476D1CE4E5B9ULL) ^
                 ((uint64_t)c * 0x94D049BB133111EBULL) ^ seed;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (uint32_t)(x % (uint64_t)slots);
}

typedef struct OsaiQuartzV8TtConfig {
    int32_t device_id;            /* TT device index (default 0) */
    int32_t vocab_size;           /* e.g. 4096 (multiple of 32) */
    int32_t d_mem;                /* e.g. 256 (multiple of 32) */
    int32_t n_scales;             /* EchoBinder timescales (default 4) */
    int32_t d_k;                  /* episodic key dim (default 256 = h_ep * 64) */
    int32_t d_v;                  /* episodic value dim (default 256 = h_ep * 64) */
    int32_t d_z;                  /* thought state dim (must equal d_mem, e.g. 256) */
    int32_t d_exp;                /* routed expert SwiGLU hidden dim (e.g. 320 or 160) */
    int32_t d_shared;             /* always-on shared SwiGLU hidden dim (e.g. 128; 0=off) */
    int32_t n_experts;            /* routed experts E (1..64; 0 = dense shared only) */
    int32_t top_k_exp;            /* active routed experts per token (1..4) */
    int32_t d_phase;              /* crystal phase dim (default 16) */
    int32_t h_ep;                 /* episodic heads (default 4, d_k % h_ep == 0) */
    int32_t k_max;                /* max recurrent ticks (default 8, <= 16) */
    int32_t k_bind;               /* write Tape_1 after tick k_bind (default 1; 0=off) */
    int32_t k_bind2;              /* write Tape_2 after tick k_bind2 (default 3; 0=off) */
    int32_t k_ref_phase;          /* crystal-phase reference period (default 8) */
    int32_t window_size;          /* local sliding window W (e.g. 64; >= T = full causal) */
    int32_t landmark_stride;      /* landmark chunk stride C (e.g. 8; 0 = off) */
    int32_t landmark_top_m;       /* sparse top-m landmarks per head (e.g. 12; 0 = pure window) */
    int32_t ep_mode;              /* OSAI_QV8_TT_EP_{NULL_SOFTMAX,RELU2} */
    int32_t max_batch;            /* B (e.g. 32) */
    int32_t max_seq_len;          /* T (e.g. 512) */
    int32_t tie_embed;            /* 1 = tie W_out to EMBED; 0 = separate W_OUT */

    /* --- v0.8 Quartz-Unique Compute Multiplier Toggles --- */
    int32_t engram_slots;         /* 0 = off; >0 = slots per head (e.g. 8192 or 65536) */
    int32_t engram_heads;         /* e.g. 4 (first half 2-gram, second half 3-gram) */
    int32_t d_eng;                /* dim per engram head (e.g. 32 -> total 128) */
    int32_t d_ple;                /* 0 = off; >0 = Per-Recursion Embedding rank (e.g. 16 or 32) */
    int32_t use_x0_anchor;        /* 1 = learn per-tick x0 anchor scale * e_t; 0 = off */
    int32_t use_cross_tick_res;   /* 1 = Cross-Tick AttnRes over z_0..z_k; 0 = off */
    int32_t use_stage_attn;       /* 1 = unshare W_Q/W_EP_OUT/log_decay/b_null across 3 stages; 0 = shared */
    int32_t use_tick_film;        /* 1 = Crystal-FiLM (gamma_k, beta_k) + per-tick router bias; 0 = off */

    /* --- Blackhole p150a Hardware & Training Controls --- */
    int32_t precision;            /* OSAI_QV8_TT_PREC_{BF16,BFP8,BFP4} */
    int32_t math_fidelity;        /* OSAI_QV8_TT_FID_{LOFI,HIFI2,HIFI3,HIFI4} */
    int32_t use_trace;            /* 1 = enable Metal Trace capture when eligible; 0 = eager */
    int32_t ce_chunk_tokens;      /* chunk size for LM-head + CE (0 => auto 2048) */
    float moe_capacity_factor;    /* e.g. 1.25f static 3D-batched MoE cap (<= 0 => exact dynamic) */
    float alpha_final;            /* final-tick CE anchor weight */
    float beta_tick;              /* metabolic tick penalty weight */
    float beta_effort;            /* engram gate effort penalty weight */
    float pop_threshold;          /* discrete pop threshold (default 0.50) */
    float rms_eps;                /* default 1e-6 */
    float settle_eps;             /* default 1e-6 */
    float expert_bias_lr;         /* DeepSeek-V3 aux-free router bias step (default 1e-3) */
} OsaiQuartzV8TtConfig;

typedef struct OsaiQuartzV8TtDeviceInfo {
    char name[128];
    int32_t grid_x;
    int32_t grid_y;
    int32_t tensix_cores;
    int32_t num_dram_channels;
    int32_t ai_clock_mhz;
    double dram_gb;
    double peak_bf16_tflops;
    double peak_bfp8_hifi2_tflops;
    double peak_bfp8_lofi_tflops;
} OsaiQuartzV8TtDeviceInfo;

typedef struct OsaiQuartzV8TtMetrics {
    double loss;
    double ce_loss;
    double ce_final;
    double ce_discrete;
    double mean_ticks;
    double mean_effort;           /* mean Engram gate activation g_eng */
    double mean_settle;
    double accuracy;
    double accuracy_final;
    double moe_overflow_frac;     /* fraction of routed token-expert assignments exceeding C_cap */
    uint64_t active_tokens;
    float grad_norm;
} OsaiQuartzV8TtMetrics;

typedef struct OsaiQuartzV8TtDiagnostics {
    float gamma;
    float b_pop;
    float lambdas[16];
    float decays[3 * 32];         /* [stage * h_ep + h] */
    float b_nulls[3 * 32];        /* [stage * h_ep + h] */
    float x0_scales[16];
    float pre_gates[16];
    float eng_gates[16];
    int32_t n_scales;
    int32_t h_ep;
    int32_t n_stages;
    int32_t k_max;
} OsaiQuartzV8TtDiagnostics;

typedef struct OsaiQuartzV8TtPopResult {
    uint32_t token;
    int32_t ticks_used;
    float mean_effort;
    float final_settle;
    float final_hazard;
} OsaiQuartzV8TtPopResult;

/* Ordered parameter IDs (55 tensors; inactive features have param_len == 0). */
typedef enum OsaiQuartzV8TtParamId {
    /* --- EchoBinder + ShortConv4 + 3-Stage Tapes --- */
    OQV8TT_PARAM_EMBED = 0,           /* [V, d_mem] */
    OQV8TT_PARAM_CONV_W = 1,          /* [4, d_mem] causal depthwise ShortConv4 */
    OQV8TT_PARAM_LOGIT_LAMBDA = 2,    /* [n_scales] */
    OQV8TT_PARAM_SCALE_MIX = 3,       /* [n_scales, d_mem] */
    OQV8TT_PARAM_W_BIND = 4,          /* [d_mem, 3 * d_mem] ([e_t, shortconv4_t, echo_t]) */
    OQV8TT_PARAM_B_BIND = 5,          /* [d_mem] */
    OQV8TT_PARAM_W_K0 = 6,            /* [d_k, d_mem] */
    OQV8TT_PARAM_W_V0 = 7,            /* [d_v, d_mem] */
    OQV8TT_PARAM_W_K1 = 8,            /* k_bind>0: [d_k, d_z] else 0 */
    OQV8TT_PARAM_W_V1 = 9,            /* k_bind>0: [d_v, d_z] else 0 */
    OQV8TT_PARAM_W_K2 = 10,           /* k_bind2>0: [d_k, d_z] else 0 */
    OQV8TT_PARAM_W_V2 = 11,           /* k_bind2>0: [d_v, d_z] else 0 */
    OQV8TT_PARAM_W_SEED = 12,         /* [d_z, d_mem] */

    /* --- Stage-0..2 Episodic Attention (Stages 1,2 empty when use_stage_attn==0) --- */
    OQV8TT_PARAM_W_QEP0 = 13,         /* [d_k, d_z] */
    OQV8TT_PARAM_W_EP_OUT0 = 14,      /* [d_z, d_v] */
    OQV8TT_PARAM_LOG_DECAY0 = 15,     /* [h_ep] */
    OQV8TT_PARAM_B_NULL0 = 16,        /* [h_ep] */
    OQV8TT_PARAM_W_QEP1 = 17,         /* use_stage_attn && k_bind>0: [d_k, d_z] else 0 */
    OQV8TT_PARAM_W_EP_OUT1 = 18,      /* use_stage_attn && k_bind>0: [d_z, d_v] else 0 */
    OQV8TT_PARAM_LOG_DECAY1 = 19,     /* use_stage_attn && k_bind>0: [h_ep] else 0 */
    OQV8TT_PARAM_B_NULL1 = 20,        /* use_stage_attn && k_bind>0: [h_ep] else 0 */
    OQV8TT_PARAM_W_QEP2 = 21,         /* use_stage_attn && k_bind2>0: [d_k, d_z] else 0 */
    OQV8TT_PARAM_W_EP_OUT2 = 22,      /* use_stage_attn && k_bind2>0: [d_z, d_v] else 0 */
    OQV8TT_PARAM_LOG_DECAY2 = 23,     /* use_stage_attn && k_bind2>0: [h_ep] else 0 */
    OQV8TT_PARAM_B_NULL2 = 24,        /* use_stage_attn && k_bind2>0: [h_ep] else 0 */

    /* --- Multiplier #1: Recursive Context-Gated Engram (empty if engram_slots==0) --- */
    OQV8TT_PARAM_ENGRAM_TABLE = 25,   /* [engram_heads, engram_slots, d_eng] */
    OQV8TT_PARAM_W_ENG_K = 26,        /* [d_z, engram_heads * d_eng] */
    OQV8TT_PARAM_W_ENG_V = 27,        /* [d_z, engram_heads * d_eng] */
    OQV8TT_PARAM_B_ENG_GATE = 28,     /* [k_max] per-tick context gate bias */

    /* --- Multiplier #2: Per-Recursion Embeddings (PRE) + Gated x0 Anchor --- */
    OQV8TT_PARAM_PRE_TABLE = 29,      /* d_ple>0: [V, k_max, d_ple] else 0 */
    OQV8TT_PARAM_W_PRE_UP = 30,       /* d_ple>0: [d_z, d_ple] else 0 */
    OQV8TT_PARAM_PRE_GATE_LOGIT = 31, /* d_ple>0: [k_max] else 0 */
    OQV8TT_PARAM_X0_ANCHOR_SCALE = 32,/* use_x0_anchor: [k_max] else 0 */

    /* --- Multiplier #3: Cross-Tick AttnRes --- */
    OQV8TT_PARAM_W_TICK_RES = 33,     /* use_cross_tick_res: [k_max, d_z] else 0 */
    OQV8TT_PARAM_B_TICK_RES_SELF = 34,/* use_cross_tick_res: [k_max] else 0 */

    /* --- Multiplier #5: Crystal-FiLM (AdaRMS) + Per-Tick Router Bias --- */
    OQV8TT_PARAM_TICK_FILM_GAMMA = 35,/* use_tick_film: [k_max, d_z] else 0 */
    OQV8TT_PARAM_TICK_FILM_BETA = 36, /* use_tick_film: [k_max, d_z] else 0 */
    OQV8TT_PARAM_TICK_ROUTER_BIAS = 37,/* use_tick_film && n_experts>0: [k_max, n_experts] else 0 */

    /* --- Decoupled Memory Assimilation + Routed Cognitive MoE + Contractive ODE --- */
    OQV8TT_PARAM_W_GMEM = 38,         /* [d_z, d_z + d_phase] */
    OQV8TT_PARAM_B_GMEM = 39,         /* [d_z] */
    OQV8TT_PARAM_W_ROUTER = 40,       /* n_experts>0: [n_experts, d_z + d_phase] else 0 */
    OQV8TT_PARAM_B_ROUTER = 41,       /* n_experts>0: [n_experts] else 0 */
    OQV8TT_PARAM_W_SH1 = 42,          /* d_shared>0: [2 * d_shared, d_z + d_phase] else 0 */
    OQV8TT_PARAM_B_SH1 = 43,          /* d_shared>0: [2 * d_shared] else 0 */
    OQV8TT_PARAM_W_SH2 = 44,          /* d_shared>0: [d_z, d_shared] else 0 */
    OQV8TT_PARAM_B_SH2 = 45,          /* d_shared>0: [d_z] else 0 */
    OQV8TT_PARAM_W_C1 = 46,           /* n_experts>0: [n_experts, 2 * d_exp, d_z + d_phase] else 0 */
    OQV8TT_PARAM_B_C1 = 47,           /* n_experts>0: [n_experts, 2 * d_exp] else 0 */
    OQV8TT_PARAM_W_C2 = 48,           /* n_experts>0: [n_experts, d_z, d_exp] else 0 */
    OQV8TT_PARAM_B_C2 = 49,           /* n_experts>0: [n_experts, d_z] else 0 */
    OQV8TT_PARAM_W_G = 50,            /* [d_z, d_z + d_phase] */
    OQV8TT_PARAM_B_G = 51,            /* [d_z] */

    /* --- Halting Gate & Output Head --- */
    OQV8TT_PARAM_W_POP = 52,          /* [d_z + d_phase] */
    OQV8TT_PARAM_LOG_GAMMA = 53,      /* [1] */
    OQV8TT_PARAM_B_POP = 54,          /* [1] */
    OQV8TT_PARAM_OUT_GAIN = 55,       /* [d_z] */
    OQV8TT_PARAM_W_OUT = 56,          /* tie_embed==1: 0, else [V, d_z] */
    OQV8TT_PARAM_B_OUT = 57,          /* [V] */
    OQV8TT_PARAM_COUNT = 58
} OsaiQuartzV8TtParamId;

typedef struct OsaiQuartzV8TtCtx OsaiQuartzV8TtCtx;

/* --- Lifecycle & Device Telemetry --- */
OsaiQuartzV8TtCtx* osai_quartz_v8_tt_create(const OsaiQuartzV8TtConfig* cfg, int* out_err);
void osai_quartz_v8_tt_destroy(OsaiQuartzV8TtCtx* ctx);
const char* osai_quartz_v8_tt_last_error(void);
int osai_quartz_v8_tt_device_info(const OsaiQuartzV8TtCtx* ctx, OsaiQuartzV8TtDeviceInfo* out_info);
uint64_t osai_quartz_v8_tt_dram_bytes(const OsaiQuartzV8TtCtx* ctx);
int osai_quartz_v8_tt_sync(OsaiQuartzV8TtCtx* ctx);

/* --- Parameter, Expert-Bias, Gradient & Telemetry I/O --- */
int osai_quartz_v8_tt_param_len(const OsaiQuartzV8TtCtx* ctx, int param_id, size_t* out_len);
int osai_quartz_v8_tt_set_param_f32(OsaiQuartzV8TtCtx* ctx, int param_id, const float* host_src, size_t n);
int osai_quartz_v8_tt_get_param_f32(OsaiQuartzV8TtCtx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_v8_tt_get_grad_f32(OsaiQuartzV8TtCtx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_v8_tt_set_expert_bias(OsaiQuartzV8TtCtx* ctx, const float* host_src, size_t n);
int osai_quartz_v8_tt_get_expert_bias(OsaiQuartzV8TtCtx* ctx, float* host_dst, size_t n);
int osai_quartz_v8_tt_reset_expert_stats(OsaiQuartzV8TtCtx* ctx);
int osai_quartz_v8_tt_get_expert_stats(
    OsaiQuartzV8TtCtx* ctx,
    float* host_bias,       /* optional [E] */
    uint64_t* host_load,    /* optional [E] */
    uint64_t* host_load_tk  /* optional [k_max * E] */
);
int osai_quartz_v8_tt_get_step_moe_stats(
    OsaiQuartzV8TtCtx* ctx,
    uint64_t* host_step_load,  /* optional [E] */
    uint64_t* host_step_ovf    /* optional [1] */
);
int osai_quartz_v8_tt_set_metabolic(OsaiQuartzV8TtCtx* ctx, float beta_tick, float beta_effort, float alpha_final);
int osai_quartz_v8_tt_set_precision(OsaiQuartzV8TtCtx* ctx, int precision, int math_fidelity);
int osai_quartz_v8_tt_sync_working_weights(OsaiQuartzV8TtCtx* ctx);
int osai_quartz_v8_tt_get_diagnostics(OsaiQuartzV8TtCtx* ctx, OsaiQuartzV8TtDiagnostics* out_diag);
int osai_quartz_v8_tt_get_metrics(OsaiQuartzV8TtCtx* ctx, OsaiQuartzV8TtMetrics* out_metrics);
int osai_quartz_v8_tt_get_last_tick_stats(
    OsaiQuartzV8TtCtx* ctx,
    float* host_z_next_k,   /* optional [k_max, max_bt, d_z] */
    float* host_effort_k,   /* optional [k_max * max_bt] */
    float* host_settle_k,   /* optional [k_max * max_bt] */
    float* host_hazard_k,   /* optional [k_max * max_bt] */
    float* host_p_pop_k,    /* optional [k_max * max_bt] */
    float* host_ce_k,       /* optional [k_max * max_bt] */
    int max_bt
);

/* --- Training Loop Ops (100% on-device Blackhole Tensix execution) --- */
int osai_quartz_v8_tt_zero_grad(OsaiQuartzV8TtCtx* ctx);
int osai_quartz_v8_tt_upload_batch(
    OsaiQuartzV8TtCtx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
);
int osai_quartz_v8_tt_forward(OsaiQuartzV8TtCtx* ctx, int batch_size, int seq_len, int compute_loss);
int osai_quartz_v8_tt_backward(OsaiQuartzV8TtCtx* ctx, int batch_size, int seq_len, float loss_scale_override);
int osai_quartz_v8_tt_adamw_step(
    OsaiQuartzV8TtCtx* ctx,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm
);
int osai_quartz_v8_tt_get_grad_norm(OsaiQuartzV8TtCtx* ctx, float* out_norm);

/* --- Fused High-MFU Step (Metal Trace eligible when cfg.use_trace == 1) --- */
int osai_quartz_v8_tt_train_step(
    OsaiQuartzV8TtCtx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm,
    int read_metrics,       /* 0 = async zero-sync step (high MFU); 1 = sync & populate out_metrics */
    OsaiQuartzV8TtMetrics* out_metrics
);

/* --- Streaming 1-Token Zero-Skew FSM Inference --- */
int osai_quartz_v8_tt_infer_reset(OsaiQuartzV8TtCtx* ctx);
int osai_quartz_v8_tt_infer_step(
    OsaiQuartzV8TtCtx* ctx,
    uint32_t token_id,
    int max_ticks,
    OsaiQuartzV8TtPopResult* out_result,
    float* out_logits_f32   /* optional [vocab_size] */
);
uint64_t osai_quartz_v8_tt_infer_fallback_count(const OsaiQuartzV8TtCtx* ctx);

/* ============================================================================
 * EXP-0133 Additive C ABI: Same-Precision Selective Backprop & Dual-Budget
 * Adaptive Forward + Backward Compaction (100% backward-compatible!)
 * ============================================================================ */

#define OSAI_QV8_TT_SEL_NONE         0
#define OSAI_QV8_TT_SEL_TRUNC_BRIDGE 1
#define OSAI_QV8_TT_SEL_POP_MASK     2
#define OSAI_QV8_TT_SEL_DUAL_BUDGET  3
#define OSAI_QV8_TT_SEL_CARBON_JFB   4

#define OSAI_QV8_TT_JFB_STRATIFIED_2TICK 0
#define OSAI_QV8_TT_JFB_TERMINAL_2TICK   1
#define OSAI_QV8_TT_JFB_STRATIFIED_3TICK 2
#define OSAI_QV8_TT_JFB_CUSTOM_MASK      3
#define OSAI_QV8_TT_JFB_TERMINAL_3TICK   4
#define OSAI_QV8_TT_JFB_TERMINAL_1TICK   5
#define OSAI_QV8_TT_JFB_STAGE2_1TICK     6
#define OSAI_QV8_TT_JFB_HYBRID_TRIAD     7
#define OSAI_QV8_TT_JFB_BOUNDARY_2TICK   8

typedef struct OsaiQuartzV8TtSelBwdConfig {
    int32_t mode;                 /* OSAI_QV8_TT_SEL_* (default 0 = none, bit-identical to EXP-0127) */
    int32_t bwd_ticks;            /* head ticks kept for full bwd (e.g. 3, 4, 5; <=0 => k_max) */
    float   bridge_alpha;         /* direct Tape_2/Echo residual bridge scale (default 0.5) */
    float   pop_eps;              /* survival threshold S_{t,k} >= pop_eps (default 0.01) */
    int32_t pop_prune_fwd;        /* 1 = true tile-aligned forward compaction on k >= k_bind2 */
    int32_t anchor_full_every;    /* 0 = off; N > 0 = run full K_max anchor every N steps */
    float   delta_ce_frac;        /* 0.0 = off; (0,1] = top-frac Delta-CE bwd refinement on k >= k_bind2 */
    int32_t delta_ce_mode;        /* 0 = max(0, ce_{k-1}-ce_k), 1 = +0.1*ce_k, 2 = surv*gain */
    int32_t ce_renorm;            /* 1 = renorm active CE p_pop sum (capped at 8x), 0 = raw */
    int32_t pop_use_buckets;      /* 1 = tile-aligned buckets (Trace-safe!), 0 = exact ceil32 */
    int32_t bucket_poll_stride;   /* steps between bucket polls (default 16) */
    int32_t bridge_tape_mask;     /* bit0 = bridge to k_bind2-1 (Tape_2), bit1 = bridge to k_bwd-1 */
} OsaiQuartzV8TtSelBwdConfig;

typedef struct OsaiQuartzV8TtStepProfile {
    double fwd_ms;
    double bwd_ms;
    double opt_ms;
    double total_ms;
    double zero_grad_ms;
    double fwd_mflop_tok;
    double bwd_mflop_tok;              /* profile-path bwd MFLOP/tok */
    double ov_mflop_tok;               /* profile-path ov MFLOP/tok (incl. separate_dl LM recompute) */
    double bwd_mflop_tok_train;        /* production trace=1 save_dl=1 bwd MFLOP/tok */
    double ov_mflop_tok_train;         /* production trace=1 save_dl=1 ov MFLOP/tok */
    double bwd_over_fwd_ms;
    double bwd_over_fwd_flops;         /* profile-path (bwd_MF + ov_MF) / fwd_MF */
    double bwd_over_fwd_flops_train;   /* production trace=1 (bwd_train_MF + ov_train_MF) / fwd_MF */
    double tok_s;
    double alive_fwd_frac[OSAI_QV8_TT_MAX_KMAX];
    double bucket_fwd_frac[OSAI_QV8_TT_MAX_KMAX];
    double alive_bwd_frac[OSAI_QV8_TT_MAX_KMAX];
    double bucket_bwd_frac[OSAI_QV8_TT_MAX_KMAX];
    double overflow_frac[OSAI_QV8_TT_MAX_KMAX];
    double anchor_frac;
    uint64_t dram_bytes;
} OsaiQuartzV8TtStepProfile;

typedef struct OsaiQuartzV8TtSelStats {
    uint64_t steps_total;
    uint64_t anchor_steps;
    uint64_t bucket_switches;
    double avg_alive_fwd[OSAI_QV8_TT_MAX_KMAX];
    double avg_bucket_fwd[OSAI_QV8_TT_MAX_KMAX];
    double avg_alive_bwd[OSAI_QV8_TT_MAX_KMAX];
    double avg_bucket_bwd[OSAI_QV8_TT_MAX_KMAX];
    double avg_overflow_frac[OSAI_QV8_TT_MAX_KMAX];
    double avg_fwd_mflop_tok;
    double avg_bwd_mflop_tok;
    double avg_ov_mflop_tok;
    int32_t cur_fwd_bucket[OSAI_QV8_TT_MAX_KMAX];
    int32_t cur_bwd_bucket[OSAI_QV8_TT_MAX_KMAX];
} OsaiQuartzV8TtSelStats;

int osai_quartz_v8_tt_set_sel_bwd(OsaiQuartzV8TtCtx* ctx, const OsaiQuartzV8TtSelBwdConfig* sel_cfg);
int osai_quartz_v8_tt_get_sel_bwd(const OsaiQuartzV8TtCtx* ctx, OsaiQuartzV8TtSelBwdConfig* out_sel_cfg);
int osai_quartz_v8_tt_reset_sel_stats(OsaiQuartzV8TtCtx* ctx);
int osai_quartz_v8_tt_get_sel_stats(const OsaiQuartzV8TtCtx* ctx, OsaiQuartzV8TtSelStats* out_stats);
int osai_quartz_v8_tt_set_sel_step_idx(OsaiQuartzV8TtCtx* ctx, uint64_t step_idx);
int osai_quartz_v8_tt_profile_step(
    OsaiQuartzV8TtCtx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len,
    int warmup_iters,
    int bench_iters,
    int separate_dl_in_fwd,
    OsaiQuartzV8TtStepProfile* out_profile
);

/* ============================================================================
 * EXP-0135 Additive C ABI: Contraction-Safe Stratified Sparse JFB Selective
 * Backprop (Track A) + Causal Trajectory EMA Readout & Anytime Tape Grounding
 * (Track B). 100% backward-compatible; defaults reproduce v0.8 bit-for-bit.
 * ============================================================================ */
typedef struct OsaiQuartzV8TtCarbonConfig {
    int32_t jfb_schedule;       /* 0=stratified_2tick, 1=terminal_2tick, 2=stratified_3tick, 3=custom_mask */
    int32_t jfb_custom_mask;    /* explicit tick bitmask when jfb_schedule == 3 */
    float   jfb_alpha;          /* contractive ODE JFB bridge scale across skipped ticks (default 0.65) */
    float   jfb_mass_beta;      /* Stage-2 CE loss-mass preservation blend in [0,1] (default 0.85) */
    int32_t jfb_halt_mode;      /* 0=update W_pop/gamma/b_pop on all ticks, 1=active+anchor ticks only */
    int32_t jfb_exact_ctr_proj; /* 1=complete AttnRes ds/du projection on skipped ticks (default 1) */
    float   readout_ema_beta;   /* Track B1: causal thought-trajectory readout EMA in [0,1) (default 0.0) */
    float   anytime_lambda;     /* Track B2a: threshold-invariant anytime deep-supervision in [0,1) (default 0.0) */
    float   tape2_ground_mult;  /* Track B2a: prior boost at Tape_2 freeze tick k_bind2-1 (default 2.5) */
    int32_t jfb_bridge_mode;    /* Track A: 0=const alpha, 1=exact (1-g_ode)+AttnRes+lm_dx CV, 2=mode 1 + lm_dw */
    float   jfb_body_mult;      /* Track A: >1 Horvitz-Thompson residual multiplier mu_s on sampled non-terminal tick */
    float   seed_skip_gamma;    /* Track B2: zero-param u_0*out_gain seed-context readout highway in [0,2] (default 0.0) */
} OsaiQuartzV8TtCarbonConfig;

int osai_quartz_v8_tt_set_carbon_config(OsaiQuartzV8TtCtx* ctx, const OsaiQuartzV8TtCarbonConfig* carbon_cfg);
int osai_quartz_v8_tt_get_carbon_config(const OsaiQuartzV8TtCtx* ctx, OsaiQuartzV8TtCarbonConfig* out_carbon_cfg);

/* ============================================================================
 * EXP-0138 Additive C ABI: Gradient Fidelity Interventions
 *   A. Masked/Frozen AdamW on Skipped Tick-Indexed Parameters & Stages
 *   B. SVRG-Tick Anchor-Residual Control Variate (zero-alloc on-device)
 *   C. Adaptive Anchor Schedule (Dense-Early -> Sparse-Late)
 *   D. Skipped-Tick Forward LM-Head Elimination
 *   E. Causal Telescoping Interval Mass Conservation & Stage-2 Reader Scaling
 * ============================================================================ */
#define OSAI_QV8_TT_SVRG_SCOPE_BODY_CTRL      0
#define OSAI_QV8_TT_SVRG_SCOPE_LOW_COS_CTRL   1
#define OSAI_QV8_TT_SVRG_SCOPE_ALL_NON_SPARSE 2

typedef struct OsaiQuartzV8TtFidelityConfig {
    int32_t mask_skipped_tick_opt;      /* 1 = freeze AdamW (m, v, wd, bc) on skipped tick slices & inactive stages */
    float   svrg_tick_lambda;           /* >0 = inject lambda * decay^(tau-1) * (g_full(t0) - g_sel(t0)) */
    float   svrg_tick_decay;            /* per-step decay rho in (0, 1] across non-anchor steps (default 0.92) */
    int32_t svrg_tick_scope;            /* OSAI_QV8_TT_SVRG_SCOPE_* (default 0) */
    int32_t anchor_sched_s1_steps;      /* >0 = stage-1 step limit (0 = disabled, use sel_cfg.anchor_full_every) */
    int32_t anchor_sched_s1_every;      /* anchor period during [0, s1_steps) */
    int32_t anchor_sched_s2_steps;      /* >s1_steps = stage-2 step limit */
    int32_t anchor_sched_s2_every;      /* anchor period during [s1_steps, s2_steps) */
    int32_t anchor_sched_late_every;    /* anchor period for steps >= max(s1_steps, s2_steps) */
    int32_t anchor_sched_total_steps;   /* total run steps for computing exact run-averaged profile anchor_frac */
    int32_t skip_unrolled_fwd_lm;       /* 0=off, 1=skip fwd LM+CE on k notin M_t (interp d_h), 2=terminal-only LM on non-anchor */
    int32_t causal_interval_mass;       /* 1 = exact causal telescoping interval mass S_start - S_{k+1} on active Stage-2 ticks */
    float   stage2_ep_grad_mult;        /* >=1.0 optional Stage-2 episodic reader variance-matching scale (default 1.0) */
    int32_t reserved0;
    int32_t reserved1;
    int32_t reserved2;
} OsaiQuartzV8TtFidelityConfig;

int osai_quartz_v8_tt_set_fidelity_config(OsaiQuartzV8TtCtx* ctx, const OsaiQuartzV8TtFidelityConfig* fid_cfg);
int osai_quartz_v8_tt_get_fidelity_config(const OsaiQuartzV8TtCtx* ctx, OsaiQuartzV8TtFidelityConfig* out_fid_cfg);
int osai_quartz_v8_tt_get_cur_tick_mask(const OsaiQuartzV8TtCtx* ctx, uint32_t* out_mask);
int osai_quartz_v8_tt_capture_svrg_anchor(OsaiQuartzV8TtCtx* ctx, int batch_size, int seq_len);
int osai_quartz_v8_tt_apply_svrg_grad(OsaiQuartzV8TtCtx* ctx, int steps_since_anchor);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_QUARTZ_V8_TT_H */
