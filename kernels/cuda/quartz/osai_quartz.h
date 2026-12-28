#ifndef OSAI_QUARTZ_H
#define OSAI_QUARTZ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel target token ID excluded from cross-entropy loss. */
#define OSAI_QUARTZ_IGNORE_TARGET 0xFFFFFFFFu

/* Precision modes for linear GEMMs. */
#define OSAI_QUARTZ_PREC_BF16 0
#define OSAI_QUARTZ_PREC_FP8  1

/* Model + training workspace configuration for Project Quartz v0.2. */
typedef struct OsaiQuartzConfig {
    int32_t vocab_size;
    int32_t d_mem;
    int32_t n_scales;
    int32_t d_k;
    int32_t d_v;
    int32_t d_z;
    int32_t d_ode;        /* 0 = v0.1 single linear+tanh; >0 = W_c1 -> silu -> W_c2 -> tanh */
    int32_t d_phase;      /* >= 2 */
    int32_t h_ep;         /* multi-head episodic read heads */
    int32_t h_lt;         /* multi-head dormant Product-Key LTM heads */
    int32_t ltm_grid;     /* G -> G*G slots per LTM head */
    int32_t ltm_top_m;    /* sparse top-m slots gathered per head (<= 16) */
    int32_t ltm_cand_w;   /* candidate width per half-key (0 => auto) */
    int32_t k_max;        /* max recurrent crystallization ticks */
    int32_t max_batch;    /* B */
    int32_t max_seq_len;  /* T */
    int32_t tie_embed;    /* 1 = W_out tied to echo.embed; 0 = separate out.w_out */
    int32_t precision;    /* OSAI_QUARTZ_PREC_BF16 or OSAI_QUARTZ_PREC_FP8 */
    float beta_tick;
    float beta_effort;
    float pop_threshold;
    float rms_eps;
    float settle_eps;
} OsaiQuartzConfig;

/* Aggregated training/eval metrics for one batch. */
typedef struct OsaiQuartzMetrics {
    double loss;
    double ce_loss;
    double mean_ticks;
    double mean_effort;
    double mean_settle;
    double accuracy;
    uint64_t active_tokens;
    float grad_norm;
} OsaiQuartzMetrics;

/* Scalar diagnostics read after training/eval steps. */
typedef struct OsaiQuartzDiagnostics {
    float gamma;
    float lambdas[16];
    float decays[32];
    int32_t n_scales;
    int32_t h_ep;
} OsaiQuartzDiagnostics;

/* Result of one streaming 1-token FSM decode step. */
typedef struct OsaiQuartzPopResult {
    uint32_t token;
    int32_t ticks_used;
    float mean_effort;
    float final_settle;
    float final_hazard;
} OsaiQuartzPopResult;

/* Ordered tensor IDs for upload/download/checkpoint/parity. */
typedef enum OsaiQuartzParamId {
    OQ_PARAM_EMBED = 0,         /* [vocab_size, d_mem] */
    OQ_PARAM_LOGIT_LAMBDA = 1,  /* [n_scales] */
    OQ_PARAM_SCALE_MIX = 2,     /* [n_scales, d_mem] */
    OQ_PARAM_W_BIND = 3,        /* [d_mem, 2 * d_mem] */
    OQ_PARAM_B_BIND = 4,        /* [d_mem] */
    OQ_PARAM_W_K = 5,           /* [d_k, d_mem] */
    OQ_PARAM_W_V = 6,           /* [d_v, d_mem] */
    OQ_PARAM_W_SEED = 7,        /* [d_z, d_mem] */
    OQ_PARAM_LOG_DECAY = 8,     /* [h_ep] */
    OQ_PARAM_LTM_K1 = 9,        /* [h_lt, ltm_grid, d_pk_h] */
    OQ_PARAM_LTM_K2 = 10,       /* [h_lt, ltm_grid, d_pk_h] */
    OQ_PARAM_LTM_VMEM = 11,     /* [h_lt, ltm_grid * ltm_grid, d_v_lt] */
    OQ_PARAM_W_QEP = 12,        /* [d_k, d_z] */
    OQ_PARAM_W_QLT = 13,        /* [d_k, d_z] */
    OQ_PARAM_W_E = 14,          /* [d_z + d_v + d_phase] */
    OQ_PARAM_B_E = 15,          /* [1] */
    OQ_PARAM_W_C1 = 16,         /* d_ode==0: [d_z, d_inp], d_ode>0: [d_ode, d_inp] */
    OQ_PARAM_B_C1 = 17,         /* d_ode==0: [d_z], d_ode>0: [d_ode] */
    OQ_PARAM_W_C2 = 18,         /* d_ode==0: empty(0), d_ode>0: [d_z, d_ode] */
    OQ_PARAM_B_C2 = 19,         /* d_ode==0: empty(0), d_ode>0: [d_z] */
    OQ_PARAM_W_G = 20,          /* [d_z, d_inp] */
    OQ_PARAM_B_G = 21,          /* [d_z] */
    OQ_PARAM_W_POP = 22,        /* [d_z] */
    OQ_PARAM_LOG_GAMMA = 23,    /* [1] */
    OQ_PARAM_B_POP = 24,        /* [1] */
    OQ_PARAM_W_OUT = 25,        /* tie_embed==1: empty(0), else [vocab_size, d_z] */
    OQ_PARAM_B_OUT = 26,        /* [vocab_size] */
    OQ_PARAM_COUNT = 27
} OsaiQuartzParamId;

typedef struct OsaiQuartzCtx OsaiQuartzCtx;

/* --- Context Lifecycle & Info --- */
OsaiQuartzCtx* osai_quartz_create(const OsaiQuartzConfig* cfg, int* out_err);
void osai_quartz_destroy(OsaiQuartzCtx* ctx);
uint64_t osai_quartz_vram_bytes(const OsaiQuartzCtx* ctx);
int osai_quartz_sync(OsaiQuartzCtx* ctx);
int osai_quartz_param_len(const OsaiQuartzCtx* ctx, int param_id, size_t* out_len);
int osai_quartz_set_param_f32(OsaiQuartzCtx* ctx, int param_id, const float* host_src, size_t n);
int osai_quartz_get_param_f32(OsaiQuartzCtx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_get_grad_f32(OsaiQuartzCtx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_set_metabolic(OsaiQuartzCtx* ctx, float beta_tick, float beta_effort);
int osai_quartz_set_precision(OsaiQuartzCtx* ctx, int precision);
int osai_quartz_sync_working_weights(OsaiQuartzCtx* ctx);
int osai_quartz_get_diagnostics(OsaiQuartzCtx* ctx, OsaiQuartzDiagnostics* out_diag);
int osai_quartz_get_metrics(OsaiQuartzCtx* ctx, OsaiQuartzMetrics* out_metrics);
int osai_quartz_get_last_tick_stats(
    OsaiQuartzCtx* ctx,
    float* host_z_next_k,   /* optional [k_max, B, T, d_z] or first seq */
    float* host_effort_k,   /* optional [k_max * B * T] */
    float* host_settle_k,   /* optional [k_max * B * T] */
    float* host_hazard_k,   /* optional [k_max * B * T] */
    float* host_p_pop_k,    /* optional [k_max * B * T] */
    float* host_ce_k,       /* optional [k_max * B * T] */
    int max_bt
);

/* --- Training Loop Ops (zero runtime cudaMalloc/cudaFree, zero hot host syncs) --- */
int osai_quartz_zero_grad(OsaiQuartzCtx* ctx);
int osai_quartz_upload_batch(
    OsaiQuartzCtx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
);
int osai_quartz_forward(OsaiQuartzCtx* ctx, int batch_size, int seq_len, int compute_loss);
int osai_quartz_backward(OsaiQuartzCtx* ctx, int batch_size, int seq_len, float loss_scale_override);
int osai_quartz_adamw_step(
    OsaiQuartzCtx* ctx,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm
);
int osai_quartz_get_grad_norm(OsaiQuartzCtx* ctx, float* out_norm);

/* --- Streaming 1-Token FSM Inference (uses exact same GPU weights & pop rule) --- */
int osai_quartz_infer_reset(OsaiQuartzCtx* ctx);
int osai_quartz_infer_step(
    OsaiQuartzCtx* ctx,
    uint32_t token_in,
    int max_infer_ticks,
    OsaiQuartzPopResult* out_res,
    float* host_out_logits /* optional [vocab_size] */
);
int osai_quartz_infer_step_trace(
    OsaiQuartzCtx* ctx,
    uint32_t token_in,
    int n_ticks,
    float* host_z_next,  /* [n_ticks, d_z] */
    float* host_effort,  /* [n_ticks] */
    float* host_settle,  /* [n_ticks] */
    float* host_hazard,  /* [n_ticks] */
    float* host_logits   /* optional [n_ticks, vocab_size] */
);

/* --- Standalone Kernel Unit Entry Points (for direct GPU parity & benchmarking) --- */
int osai_quartz_linear_fwd(
    OsaiQuartzCtx* ctx,
    int M, int N, int K,
    const void* X_bf16,
    const void* W_bf16,
    const float* bias_f32, /* optional */
    void* Y_bf16,
    int precision
);

int osai_quartz_linear_bwd_dx(
    OsaiQuartzCtx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    void* dX_bf16,
    int accum,
    int precision
);

int osai_quartz_linear_bwd_dw(
    OsaiQuartzCtx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* X_bf16,
    float* dW_f32,
    float* dBias_f32, /* optional */
    int precision
);

int osai_quartz_echo_fwd(
    OsaiQuartzCtx* ctx,
    int B, int T, int n_scales, int d_mem,
    const void* e_bf16,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    float* s_all_f32,
    void* bind_in_bf16
);

int osai_quartz_echo_bwd(
    OsaiQuartzCtx* ctx,
    int B, int T, int n_scales, int d_mem,
    const void* e_bf16,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    const float* s_all_f32,
    const void* d_bind_in_bf16,
    float* d_e_f32,
    float* d_logit_lambda_f32,
    float* d_scale_mix_f32
);

int osai_quartz_episodic_read_fwd(
    OsaiQuartzCtx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const float* log_decay_f32,
    void* out_r_bf16,
    float* lse_f32
);

int osai_quartz_episodic_read_bwd(
    OsaiQuartzCtx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const float* log_decay_f32,
    const void* out_r_bf16,
    const float* lse_f32,
    const void* d_out_r_bf16,
    void* d_q_bf16,
    float* d_k_f32,
    float* d_v_f32,
    float* d_log_decay_f32
);

int osai_quartz_ltm_sparse_fwd(
    OsaiQuartzCtx* ctx,
    int BT, int H_lt, int G, int d_pk_h, int d_v_lt, int top_m, int cand_w,
    const void* q_bf16,
    const void* k1_bf16,
    const void* k2_bf16,
    const void* v_mem_bf16,
    void* out_r_bf16,
    int32_t* top_slot_i32,
    uint16_t* top_i_u16,
    uint16_t* top_j_u16,
    float* top_w_f32
);

int osai_quartz_ltm_sparse_bwd(
    OsaiQuartzCtx* ctx,
    int BT, int H_lt, int G, int d_pk_h, int d_v_lt, int top_m,
    const void* q_bf16,
    const void* k1_bf16,
    const void* k2_bf16,
    const void* v_mem_bf16,
    const int32_t* top_slot_i32,
    const uint16_t* top_i_u16,
    const uint16_t* top_j_u16,
    const float* top_w_f32,
    const void* d_out_r_bf16,
    void* d_q_bf16,
    float* d_k1_f32,
    float* d_k2_f32,
    float* d_v_mem_f32
);

int osai_quartz_ode_fire_fwd(
    OsaiQuartzCtx* ctx,
    int BT, int d_z, float settle_eps,
    const void* z_in_bf16,
    const void* cand_pre_bf16,
    const void* gate_pre_bf16,
    const float* w_pop_f32,
    const float* log_gamma_f32,
    const float* b_pop_f32,
    void* cand_bf16,
    void* gate_bf16,
    void* dz_bf16,
    void* z_next_bf16,
    float* dz_norm_f32,
    float* z_norm_f32,
    float* settle_f32,
    float* hazard_f32
);

int osai_quartz_ode_fire_bwd(
    OsaiQuartzCtx* ctx,
    int BT, int d_z, float settle_eps,
    const void* z_in_bf16,
    const void* cand_bf16,
    const void* gate_bf16,
    const void* dz_bf16,
    const void* z_next_bf16,
    const float* dz_norm_f32,
    const float* z_norm_f32,
    const float* settle_f32,
    const float* hazard_f32,
    const float* w_pop_f32,
    const float* log_gamma_f32,
    const void* d_z_next_bf16,
    const float* d_hazard_f32,
    void* d_cand_pre_bf16,
    void* d_gate_pre_bf16,
    void* d_z_in_bf16,
    float* d_w_pop_f32,
    float* d_log_gamma_f32,
    float* d_b_pop_f32
);

int osai_quartz_expected_pop_ce_fwd_bwd_tick(
    OsaiQuartzCtx* ctx,
    int BT, int V, float loss_scale,
    const void* logits_bf16,
    const uint32_t* targets_u32,
    const float* p_pop_f32,
    void* d_logits_bf16,
    float* ce_out_f32,
    float* lse_out_f32,
    uint32_t* pred_out_u32,
    float* d_b_out_f32
);

/* Utility: allocate/free raw device memory for external parity harnesses. */
void* osai_quartz_dev_alloc(size_t bytes);
void osai_quartz_dev_free(void* ptr);
int osai_quartz_h2d(void* dst_dev, const void* src_host, size_t bytes);
int osai_quartz_d2h(void* dst_host, const void* src_dev, size_t bytes);
int osai_quartz_f32_to_bf16(OsaiQuartzCtx* ctx, const float* src_f32, void* dst_bf16, size_t n);
int osai_quartz_bf16_to_f32(OsaiQuartzCtx* ctx, const void* src_bf16, float* dst_f32, size_t n);
int osai_quartz_dev_memset_zero(OsaiQuartzCtx* ctx, void* dst_dev, size_t bytes);

/* Read exact query-side FP32/BF16 linear parity helper (tests padded K too). */
int osai_quartz_probe_cublaslt_fp8(int M, int N, int K);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_QUARTZ_H */
