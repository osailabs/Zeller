#ifndef OSAI_QUARTZ_V3_H
#define OSAI_QUARTZ_V3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel target token ID excluded from cross-entropy loss. */
#define OSAI_QUARTZ_V3_IGNORE_TARGET 0xFFFFFFFFu

/* Precision modes for linear GEMMs. */
#define OSAI_QUARTZ_V3_PREC_BF16 0
#define OSAI_QUARTZ_V3_PREC_FP8  1

/* Episodic retrieval modes. */
#define OSAI_QUARTZ_V3_EP_NULL_SOFTMAX 0
#define OSAI_QUARTZ_V3_EP_RELU2        1

/* Model + training workspace configuration for Project Quartz v0.3. */
typedef struct OsaiQuartzV3Config {
    int32_t vocab_size;
    int32_t d_mem;
    int32_t n_scales;
    int32_t d_k;
    int32_t d_v;
    int32_t d_z;
    int32_t d_ode;          /* SwiGLU hidden dim (> 0) */
    int32_t d_phase;        /* >= 2 */
    int32_t h_ep;           /* multi-head episodic read heads */
    int32_t h_lt;           /* multi-head dormant Product-Key LTM heads */
    int32_t ltm_grid;       /* G -> G*G slots per LTM head */
    int32_t ltm_top_m;      /* sparse top-m slots gathered per head (<= 16) */
    int32_t ltm_cand_w;     /* candidate width per half-key (0 => auto) */
    int32_t k_max;          /* max recurrent crystallization ticks */
    int32_t k_bind;         /* perception ticks reading Tape_0 (0 <= k_bind < k_max) */
    int32_t ep_mode;        /* OSAI_QUARTZ_V3_EP_NULL_SOFTMAX or OSAI_QUARTZ_V3_EP_RELU2 */
    int32_t max_batch;      /* B */
    int32_t max_seq_len;    /* T */
    int32_t tie_embed;      /* 1 = W_out tied to echo.embed; 0 = separate out.w_out */
    int32_t precision;      /* OSAI_QUARTZ_V3_PREC_BF16 or OSAI_QUARTZ_V3_PREC_FP8 */
    float alpha_final;      /* deep-tick supervision weight on final tick CE */
    float beta_tick;
    float beta_effort;
    float pop_threshold;
    float rms_eps;
    float settle_eps;
} OsaiQuartzV3Config;

/* Aggregated training/eval metrics for one batch. */
typedef struct OsaiQuartzV3Metrics {
    double loss;
    double ce_loss;         /* expected-pop NLL (comparable to v0.2 val_nll) */
    double ce_final;        /* final-tick (k_max - 1) NLL */
    double mean_ticks;
    double mean_effort;
    double mean_settle;
    double accuracy;        /* pop-threshold accuracy */
    double accuracy_final;  /* final-tick accuracy */
    uint64_t active_tokens;
    float grad_norm;
} OsaiQuartzV3Metrics;

/* Scalar diagnostics read after training/eval steps. */
typedef struct OsaiQuartzV3Diagnostics {
    float gamma;
    float b_pop;
    float lambdas[16];
    float decays[32];
    float b_null[32];
    int32_t n_scales;
    int32_t h_ep;
} OsaiQuartzV3Diagnostics;

/* Result of one streaming 1-token FSM decode step. */
typedef struct OsaiQuartzV3PopResult {
    uint32_t token;
    int32_t ticks_used;
    float mean_effort;
    float final_settle;
    float final_hazard;
} OsaiQuartzV3PopResult;

/* Ordered tensor IDs for upload/download/checkpoint/parity. */
typedef enum OsaiQuartzV3ParamId {
    OQV3_PARAM_EMBED = 0,         /* [vocab_size, d_mem] */
    OQV3_PARAM_CONV_W = 1,        /* [4, d_mem] (lag 0..3) */
    OQV3_PARAM_LOGIT_LAMBDA = 2,  /* [n_scales] */
    OQV3_PARAM_SCALE_MIX = 3,     /* [n_scales, d_mem] */
    OQV3_PARAM_W_BIND = 4,        /* [d_mem, 3 * d_mem] (phys cols align16) */
    OQV3_PARAM_B_BIND = 5,        /* [d_mem] */
    OQV3_PARAM_W_K0 = 6,          /* [d_k, d_mem] */
    OQV3_PARAM_W_V0 = 7,          /* [d_v, d_mem] */
    OQV3_PARAM_W_SEED = 8,        /* [d_z, d_mem] */
    OQV3_PARAM_W_K1 = 9,          /* k_bind>0: [d_k, d_z], else empty(0) */
    OQV3_PARAM_W_V1 = 10,         /* k_bind>0: [d_v, d_z], else empty(0) */
    OQV3_PARAM_LOG_DECAY = 11,    /* [h_ep] */
    OQV3_PARAM_B_NULL = 12,       /* [h_ep] */
    OQV3_PARAM_LTM_K1 = 13,       /* [h_lt * ltm_grid, d_pk_h] */
    OQV3_PARAM_LTM_K2 = 14,       /* [h_lt * ltm_grid, d_pk_h] */
    OQV3_PARAM_LTM_VMEM = 15,     /* [h_lt * ltm_grid * ltm_grid, d_v_lt] */
    OQV3_PARAM_W_QEP = 16,        /* [d_k, d_z + d_phase] (phys cols align16) */
    OQV3_PARAM_W_QLT = 17,        /* [d_k, d_z + d_phase] (phys cols align16) */
    OQV3_PARAM_W_E = 18,          /* [d_z + d_phase] */
    OQV3_PARAM_B_E = 19,          /* [1] */
    OQV3_PARAM_W_C1 = 20,         /* [2 * d_ode, d_inp] (phys cols align16) */
    OQV3_PARAM_B_C1 = 21,         /* [2 * d_ode] */
    OQV3_PARAM_W_C2 = 22,         /* [d_z, d_ode] */
    OQV3_PARAM_B_C2 = 23,         /* [d_z] */
    OQV3_PARAM_W_G = 24,          /* [d_z, d_inp] (phys cols align16) */
    OQV3_PARAM_B_G = 25,          /* [d_z] */
    OQV3_PARAM_W_POP = 26,        /* [d_z + d_phase] */
    OQV3_PARAM_LOG_GAMMA = 27,    /* [1] */
    OQV3_PARAM_B_POP = 28,        /* [1] */
    OQV3_PARAM_OUT_GAIN = 29,     /* [d_z] */
    OQV3_PARAM_W_OUT = 30,        /* tie_embed==1: empty(0), else [vocab_size, d_z] */
    OQV3_PARAM_B_OUT = 31,        /* [vocab_size] */
    OQV3_PARAM_COUNT = 32
} OsaiQuartzV3ParamId;

typedef struct OsaiQuartzV3Ctx OsaiQuartzV3Ctx;

/* --- Context Lifecycle & Info --- */
OsaiQuartzV3Ctx* osai_quartz_v3_create(const OsaiQuartzV3Config* cfg, int* out_err);
void osai_quartz_v3_destroy(OsaiQuartzV3Ctx* ctx);
uint64_t osai_quartz_v3_vram_bytes(const OsaiQuartzV3Ctx* ctx);
int osai_quartz_v3_sync(OsaiQuartzV3Ctx* ctx);
int osai_quartz_v3_param_len(const OsaiQuartzV3Ctx* ctx, int param_id, size_t* out_len);
int osai_quartz_v3_set_param_f32(OsaiQuartzV3Ctx* ctx, int param_id, const float* host_src, size_t n);
int osai_quartz_v3_get_param_f32(OsaiQuartzV3Ctx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_v3_get_grad_f32(OsaiQuartzV3Ctx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_v3_set_metabolic(OsaiQuartzV3Ctx* ctx, float beta_tick, float beta_effort);
int osai_quartz_v3_set_precision(OsaiQuartzV3Ctx* ctx, int precision);
int osai_quartz_v3_sync_working_weights(OsaiQuartzV3Ctx* ctx);
int osai_quartz_v3_get_diagnostics(OsaiQuartzV3Ctx* ctx, OsaiQuartzV3Diagnostics* out_diag);
int osai_quartz_v3_get_metrics(OsaiQuartzV3Ctx* ctx, OsaiQuartzV3Metrics* out_metrics);
int osai_quartz_v3_get_last_tick_stats(
    OsaiQuartzV3Ctx* ctx,
    float* host_z_next_k,   /* optional [k_max, max_bt, d_z] */
    float* host_effort_k,   /* optional [k_max * max_bt] */
    float* host_settle_k,   /* optional [k_max * max_bt] */
    float* host_hazard_k,   /* optional [k_max * max_bt] */
    float* host_p_pop_k,    /* optional [k_max * max_bt] */
    float* host_ce_k,       /* optional [k_max * max_bt] */
    int max_bt
);

/* --- Training Loop Ops (zero runtime cudaMalloc/cudaFree, zero hot host syncs) --- */
int osai_quartz_v3_zero_grad(OsaiQuartzV3Ctx* ctx);
int osai_quartz_v3_upload_batch(
    OsaiQuartzV3Ctx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
);
int osai_quartz_v3_forward(OsaiQuartzV3Ctx* ctx, int batch_size, int seq_len, int compute_loss);
int osai_quartz_v3_backward(OsaiQuartzV3Ctx* ctx, int batch_size, int seq_len, float loss_scale_override);
int osai_quartz_v3_adamw_step(
    OsaiQuartzV3Ctx* ctx,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm
);
int osai_quartz_v3_get_grad_norm(OsaiQuartzV3Ctx* ctx, float* out_norm);

/* --- Streaming 1-Token FSM Inference --- */
int osai_quartz_v3_infer_reset(OsaiQuartzV3Ctx* ctx);
int osai_quartz_v3_infer_step(
    OsaiQuartzV3Ctx* ctx,
    uint32_t token_in,
    int max_infer_ticks,
    OsaiQuartzV3PopResult* out_res,
    float* host_out_logits  /* optional [vocab_size] */
);
int osai_quartz_v3_infer_step_trace(
    OsaiQuartzV3Ctx* ctx,
    uint32_t token_in,
    int n_ticks,
    float* host_z_next,     /* optional [n_ticks, d_z] */
    float* host_effort,     /* optional [n_ticks] */
    float* host_settle,     /* optional [n_ticks] */
    float* host_hazard,     /* optional [n_ticks] */
    float* host_logits      /* optional [n_ticks, vocab_size] */
);

/* --- Standalone Kernel Unit Entry Points (for direct GPU parity & probing) --- */
int osai_quartz_v3_linear_fwd(
    OsaiQuartzV3Ctx* ctx,
    int M, int N, int K,
    const void* X_bf16,
    const void* W_bf16,
    const float* bias_f32,
    void* Y_bf16,
    int precision
);
int osai_quartz_v3_linear_bwd_dx(
    OsaiQuartzV3Ctx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    void* dX_bf16,
    int accum,
    int precision
);
int osai_quartz_v3_linear_bwd_dw(
    OsaiQuartzV3Ctx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* X_bf16,
    float* dW_f32,
    float* dBias_f32,
    int precision
);
int osai_quartz_v3_echo_phrase_fwd(
    OsaiQuartzV3Ctx* ctx,
    int B, int T, int n_scales, int d_mem, int d_bind_pad,
    const void* e_bf16,
    const float* conv_w_f32,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    float* s_all_f32,
    void* bind_in_pad_bf16
);
int osai_quartz_v3_echo_phrase_bwd(
    OsaiQuartzV3Ctx* ctx,
    int B, int T, int n_scales, int d_mem, int d_bind_pad,
    const void* e_bf16,
    const float* conv_w_f32,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    const float* s_all_f32,
    const void* d_bind_in_pad_bf16,
    const void* d_u_res_bf16,
    float* d_e_f32,
    float* d_conv_w_f32,
    float* d_logit_lambda_f32,
    float* d_scale_mix_f32
);
int osai_quartz_v3_rope_half(
    OsaiQuartzV3Ctx* ctx,
    int B, int T, int H_ep, int d_h,
    void* x_bf16,
    int inverse
);
int osai_quartz_v3_episodic_read_fwd(
    OsaiQuartzV3Ctx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h, int ep_mode,
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const float* log_decay_f32,
    const float* b_null_f32,
    void* out_r_bf16,
    float* lse_or_z_f32
);
int osai_quartz_v3_episodic_read_bwd(
    OsaiQuartzV3Ctx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h, int ep_mode,
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const float* log_decay_f32,
    const float* b_null_f32,
    const void* out_r_bf16,
    const float* lse_or_z_f32,
    const void* d_out_r_bf16,
    void* d_q_bf16,
    float* d_k_f32,
    float* d_v_f32,
    float* d_log_decay_f32,
    float* d_b_null_f32
);
int osai_quartz_v3_ltm_sparse_fwd(
    OsaiQuartzV3Ctx* ctx,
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
int osai_quartz_v3_ltm_sparse_bwd(
    OsaiQuartzV3Ctx* ctx,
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

/* Raw Device Memory Helpers (for parity harness) */
void* osai_quartz_v3_dev_alloc(size_t bytes);
void osai_quartz_v3_dev_free(void* ptr);
int osai_quartz_v3_h2d(void* dst_dev, const void* src_host, size_t bytes);
int osai_quartz_v3_d2h(void* dst_host, const void* src_dev, size_t bytes);
int osai_quartz_v3_f32_to_bf16(OsaiQuartzV3Ctx* ctx, const float* src_f32, void* dst_bf16, size_t n);
int osai_quartz_v3_bf16_to_f32(OsaiQuartzV3Ctx* ctx, const void* src_bf16, float* dst_f32, size_t n);
int osai_quartz_v3_dev_memset_zero(OsaiQuartzV3Ctx* ctx, void* dst_dev, size_t bytes);
int osai_quartz_v3_probe_cublaslt_fp8(int M, int N, int K);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_QUARTZ_V3_H */
