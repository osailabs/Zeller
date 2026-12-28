#ifndef OSAI_QUARTZ_TT_H
#define OSAI_QUARTZ_TT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel target token ID excluded from cross-entropy loss. */
#define OSAI_QUARTZ_TT_IGNORE_TARGET 0xFFFFFFFFu

/* Precision modes for linear GEMMs on Tenstorrent Blackhole (p150a). */
#define OSAI_QUARTZ_TT_PREC_BF16 0
#define OSAI_QUARTZ_TT_PREC_BFP8 1
#define OSAI_QUARTZ_TT_PREC_BFP4 2

/* Tensix math fidelity modes. */
#define OSAI_QUARTZ_TT_FID_LOFI  0
#define OSAI_QUARTZ_TT_FID_HIFI2 1
#define OSAI_QUARTZ_TT_FID_HIFI3 2
#define OSAI_QUARTZ_TT_FID_HIFI4 3

/* Model + training workspace configuration for Project Quartz v0.2 on Blackhole p150a. */
typedef struct OsaiQuartzTtConfig {
    int32_t device_id;      /* TT device index (default 0) */
    int32_t vocab_size;
    int32_t d_mem;
    int32_t n_scales;
    int32_t d_k;
    int32_t d_v;
    int32_t d_z;
    int32_t d_ode;          /* 0 = v0.1 single linear+tanh; >0 = W_c1 -> silu -> W_c2 -> tanh */
    int32_t d_phase;        /* >= 2 */
    int32_t h_ep;           /* multi-head episodic read heads */
    int32_t h_lt;           /* multi-head dormant Product-Key LTM heads */
    int32_t ltm_grid;       /* G -> G*G slots per LTM head */
    int32_t ltm_top_m;      /* sparse top-m slots gathered per head (<= 16) */
    int32_t ltm_cand_w;     /* candidate width per half-key (0 => auto) */
    int32_t k_max;          /* max recurrent crystallization ticks */
    int32_t max_batch;      /* B */
    int32_t max_seq_len;    /* T */
    int32_t tie_embed;      /* 1 = W_out tied to echo.embed; 0 = separate out.w_out */
    int32_t precision;      /* OSAI_QUARTZ_TT_PREC_{BF16,BFP8,BFP4} */
    int32_t math_fidelity;  /* OSAI_QUARTZ_TT_FID_{LOFI,HIFI2,HIFI3,HIFI4} */
    int32_t use_trace;      /* 1 = enable Metal Trace capture when eligible; 0 = eager */
    float beta_tick;
    float beta_effort;
    float pop_threshold;
    float rms_eps;
    float settle_eps;
} OsaiQuartzTtConfig;

/* Live Blackhole device geometry & clock info for honest MFU telemetry. */
typedef struct OsaiQuartzTtDeviceInfo {
    char name[128];
    int32_t grid_x;
    int32_t grid_y;
    int32_t tensix_cores;
    int32_t num_dram_channels;
    int32_t ai_clock_mhz;
    double dram_gb;
} OsaiQuartzTtDeviceInfo;

/* Aggregated training/eval metrics for one batch. */
typedef struct OsaiQuartzTtMetrics {
    double loss;
    double ce_loss;
    double mean_ticks;
    double mean_effort;
    double mean_settle;
    double accuracy;
    uint64_t active_tokens;
    float grad_norm;
} OsaiQuartzTtMetrics;

/* Scalar diagnostics read after training/eval steps. */
typedef struct OsaiQuartzTtDiagnostics {
    float gamma;
    float lambdas[16];
    float decays[32];
    int32_t n_scales;
    int32_t h_ep;
} OsaiQuartzTtDiagnostics;

/* Result of one streaming 1-token FSM decode step. */
typedef struct OsaiQuartzTtPopResult {
    uint32_t token;
    int32_t ticks_used;
    float mean_effort;
    float final_settle;
    float final_hazard;
} OsaiQuartzTtPopResult;

/* Ordered tensor IDs (matches osai_quartz.h 1-to-1 for exact cross-backend parity). */
typedef enum OsaiQuartzTtParamId {
    OQTT_PARAM_EMBED = 0,         /* [vocab_size, d_mem] */
    OQTT_PARAM_LOGIT_LAMBDA = 1,  /* [n_scales] */
    OQTT_PARAM_SCALE_MIX = 2,     /* [n_scales, d_mem] */
    OQTT_PARAM_W_BIND = 3,        /* [d_mem, 2 * d_mem] */
    OQTT_PARAM_B_BIND = 4,        /* [d_mem] */
    OQTT_PARAM_W_K = 5,           /* [d_k, d_mem] */
    OQTT_PARAM_W_V = 6,           /* [d_v, d_mem] */
    OQTT_PARAM_W_SEED = 7,        /* [d_z, d_mem] */
    OQTT_PARAM_LOG_DECAY = 8,     /* [h_ep] */
    OQTT_PARAM_LTM_K1 = 9,        /* [h_lt, ltm_grid, d_pk_h] */
    OQTT_PARAM_LTM_K2 = 10,       /* [h_lt, ltm_grid, d_pk_h] */
    OQTT_PARAM_LTM_VMEM = 11,     /* [h_lt, ltm_grid * ltm_grid, d_v_lt] */
    OQTT_PARAM_W_QEP = 12,        /* [d_k, d_z] */
    OQTT_PARAM_W_QLT = 13,        /* [d_k, d_z] */
    OQTT_PARAM_W_E = 14,          /* [d_z + d_v + d_phase] */
    OQTT_PARAM_B_E = 15,          /* [1] */
    OQTT_PARAM_W_C1 = 16,         /* d_ode==0: [d_z, d_inp], d_ode>0: [d_ode, d_inp] */
    OQTT_PARAM_B_C1 = 17,         /* d_ode==0: [d_z], d_ode>0: [d_ode] */
    OQTT_PARAM_W_C2 = 18,         /* d_ode==0: empty(0), d_ode>0: [d_z, d_ode] */
    OQTT_PARAM_B_C2 = 19,         /* d_ode==0: empty(0), d_ode>0: [d_z] */
    OQTT_PARAM_W_G = 20,          /* [d_z, d_inp] */
    OQTT_PARAM_B_G = 21,          /* [d_z] */
    OQTT_PARAM_W_POP = 22,        /* [d_z] */
    OQTT_PARAM_LOG_GAMMA = 23,    /* [1] */
    OQTT_PARAM_B_POP = 24,        /* [1] */
    OQTT_PARAM_W_OUT = 25,        /* tie_embed==1: empty(0), else [vocab_size, d_z] */
    OQTT_PARAM_B_OUT = 26,        /* [vocab_size] */
    OQTT_PARAM_COUNT = 27
} OsaiQuartzTtParamId;

typedef struct OsaiQuartzTtCtx OsaiQuartzTtCtx;

/* --- Context Lifecycle & Info (0 = success, negative = error; zero exceptions escape) --- */
OsaiQuartzTtCtx* osai_quartz_tt_create(const OsaiQuartzTtConfig* cfg, int* out_err);
void osai_quartz_tt_destroy(OsaiQuartzTtCtx* ctx);
const char* osai_quartz_tt_last_error(void);
int osai_quartz_tt_device_info(const OsaiQuartzTtCtx* ctx, OsaiQuartzTtDeviceInfo* out_info);
uint64_t osai_quartz_tt_dram_bytes(const OsaiQuartzTtCtx* ctx);
int osai_quartz_tt_sync(OsaiQuartzTtCtx* ctx);

/* --- Parameter / Gradient / Config I/O --- */
int osai_quartz_tt_param_len(const OsaiQuartzTtCtx* ctx, int param_id, size_t* out_len);
int osai_quartz_tt_set_param_f32(OsaiQuartzTtCtx* ctx, int param_id, const float* host_src, size_t n);
int osai_quartz_tt_get_param_f32(OsaiQuartzTtCtx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_tt_get_grad_f32(OsaiQuartzTtCtx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_tt_set_metabolic(OsaiQuartzTtCtx* ctx, float beta_tick, float beta_effort);
int osai_quartz_tt_set_precision(OsaiQuartzTtCtx* ctx, int precision, int math_fidelity);
int osai_quartz_tt_sync_working_weights(OsaiQuartzTtCtx* ctx);
int osai_quartz_tt_get_diagnostics(OsaiQuartzTtCtx* ctx, OsaiQuartzTtDiagnostics* out_diag);
int osai_quartz_tt_get_metrics(OsaiQuartzTtCtx* ctx, OsaiQuartzTtMetrics* out_metrics);
int osai_quartz_tt_get_last_tick_stats(
    OsaiQuartzTtCtx* ctx,
    float* host_z_next_k,   /* optional [k_max, max_bt, d_z] */
    float* host_effort_k,   /* optional [k_max * max_bt] */
    float* host_settle_k,   /* optional [k_max * max_bt] */
    float* host_hazard_k,   /* optional [k_max * max_bt] */
    float* host_p_pop_k,    /* optional [k_max * max_bt] */
    float* host_ce_k,       /* optional [k_max * max_bt] */
    int max_bt
);

/* --- Training Loop Ops (on-device Blackhole Tensix execution) --- */
int osai_quartz_tt_zero_grad(OsaiQuartzTtCtx* ctx);
int osai_quartz_tt_upload_batch(
    OsaiQuartzTtCtx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
);
int osai_quartz_tt_forward(OsaiQuartzTtCtx* ctx, int batch_size, int seq_len, int compute_loss);
int osai_quartz_tt_backward(OsaiQuartzTtCtx* ctx, int batch_size, int seq_len, float loss_scale_override);
int osai_quartz_tt_adamw_step(
    OsaiQuartzTtCtx* ctx,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm
);
int osai_quartz_tt_get_grad_norm(OsaiQuartzTtCtx* ctx, float* out_norm);

/* --- Streaming 1-Token FSM Inference --- */
int osai_quartz_tt_infer_reset(OsaiQuartzTtCtx* ctx);
int osai_quartz_tt_infer_step(
    OsaiQuartzTtCtx* ctx,
    uint32_t token_in,
    int max_infer_ticks,
    OsaiQuartzTtPopResult* out_res,
    float* host_out_logits /* optional [vocab_size] */
);
int osai_quartz_tt_infer_step_trace(
    OsaiQuartzTtCtx* ctx,
    uint32_t token_in,
    int n_ticks,
    float* host_z_next,  /* [n_ticks, d_z] */
    float* host_effort,  /* [n_ticks] */
    float* host_settle,  /* [n_ticks] */
    float* host_hazard,  /* [n_ticks] */
    float* host_logits   /* optional [n_ticks, vocab_size] */
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_QUARTZ_TT_H */
