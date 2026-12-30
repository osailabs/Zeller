#ifndef OSAI_QUARTZ_V7_H
#define OSAI_QUARTZ_V7_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel target token ID excluded from cross-entropy loss. */
#define OSAI_QUARTZ_V7_IGNORE_TARGET 0xFFFFFFFFu

/* Precision modes for linear GEMMs. */
#define OSAI_QUARTZ_V7_PREC_BF16 0
#define OSAI_QUARTZ_V7_PREC_FP8  1

/* MLP activation modes (additive Sub-1x Backprop support). */
#define OSAI_QUARTZ_V7_ACT_SWIGLU 0
#define OSAI_QUARTZ_V7_ACT_RELU2  1

/* Backward precision override modes (additive Sub-1x Backprop support). */
#define OSAI_QUARTZ_V7_BWD_DEFAULT  0
#define OSAI_QUARTZ_V7_BWD_BF16     1
#define OSAI_QUARTZ_V7_BWD_FP8      2
#define OSAI_QUARTZ_V7_BWD_NVFP4_SR 3

/* Episodic retrieval modes. */
#define OSAI_QUARTZ_V7_EP_NULL_SOFTMAX 0
#define OSAI_QUARTZ_V7_EP_RELU2        1

/* Maximum supported routed experts and top-k per token. */
#define OSAI_QUARTZ_V7_MAX_EXPERTS 64
#define OSAI_QUARTZ_V7_MAX_TOP_K   4

/* Model + training workspace configuration for Project Quartz v0.7.
 * Breakthroughs vs v0.6:
 *   1. Decoupled Memory Assimilation:
 *      z_mem = z_k + g_mem * (W_ep_out @ r_ep + effort * (W_lt_out @ r_lt_raw))
 *      shrinking routed/shared/gate input from 592 -> 272 (2.18x leaner!).
 *   2. Zero-Skew 3-Stage Tape Ordering (k_bind=1, k_bind2=3, halt_k0=2):
 *      Tape_1 written at END of tick k=k_bind-1 (from RMSNorm(z_{k_bind})),
 *      Tape_2 written at END of tick k=k_bind2-1 (from RMSNorm(z_{k_bind2}))
 *      BEFORE pop gate evaluates at k=halt_k0 = (k_bind2>0 ? k_bind2-1 : k_bind).
 */
typedef struct OsaiQuartzV7Config {
    int32_t vocab_size;
    int32_t d_mem;
    int32_t n_scales;
    int32_t d_k;
    int32_t d_v;             /* episodic tape value dim */
    int32_t d_lt;            /* decoupled dormant Product-Key LTM value dim */
    int32_t d_z;
    int32_t d_exp;           /* SwiGLU hidden dim per routed cognitive sub-circuit (> 0) */
    int32_t d_shared;        /* always-on shared base SwiGLU hidden dim (>= 0; 0 disables) */
    int32_t n_experts;       /* E: number of routed cognitive sub-circuits (1..64) */
    int32_t top_k_exp;       /* K_exp: active routed experts per token (1..min(4, E)) */
    int32_t d_phase;         /* >= 2 */
    int32_t h_ep;            /* multi-head episodic read heads */
    int32_t h_lt;            /* multi-head dormant Product-Key LTM heads */
    int32_t ltm_grid;        /* G -> G*G slots per LTM head */
    int32_t ltm_top_m;       /* sparse top-m slots gathered per head (<= 16) */
    int32_t ltm_cand_w;      /* candidate width per half-key (0 => auto) */
    int32_t k_max;           /* max recurrent crystallization ticks */
    int32_t k_bind;          /* Tape_1 written after tick k_bind-1 produces z_{k_bind} (0=disabled) */
    int32_t k_bind2;         /* Tape_2 written after tick k_bind2-1 produces z_{k_bind2} (0=disabled) */
    int32_t k_ref_phase;     /* fixed-period crystal phase reference (default 8) */
    int32_t window_size;     /* W: local exact sliding window size (>= 1) */
    int32_t landmark_stride; /* C: mean-pool chunk stride for landmarks (>= 1) */
    int32_t landmark_top_m;  /* m_ep: top-m_ep eligible landmarks (0 => pure window) */
    int32_t ep_mode;         /* OSAI_QUARTZ_V7_EP_NULL_SOFTMAX or OSAI_QUARTZ_V7_EP_RELU2 */
    int32_t max_batch;       /* B */
    int32_t max_seq_len;     /* T */
    int32_t tie_embed;       /* 1 = W_out tied to echo.embed; 0 = separate out.w_out */
    int32_t precision;       /* OSAI_QUARTZ_V7_PREC_BF16 or OSAI_QUARTZ_V7_PREC_FP8 */
    float alpha_final;       /* deep-tick supervision weight on final tick CE */
    float beta_tick;
    float beta_effort;
    float pop_threshold;
    float rms_eps;
    float settle_eps;
    float expert_bias_lr;    /* DeepSeek-V3 aux-loss-free bias update rate */
    /* Additive Sub-1x Backprop fields (0-defaulted => exact SwiGLU backward compatibility). */
    int32_t mlp_act;         /* OSAI_QUARTZ_V7_ACT_SWIGLU or OSAI_QUARTZ_V7_ACT_RELU2 */
    int32_t bwd_prec;        /* OSAI_QUARTZ_V7_BWD_DEFAULT/BF16/FP8/NVFP4_SR */
    float sub1x_alpha;       /* per-token ReLU^2 threshold (0.0 exact; CLI default 0.10) */
    int32_t ep_dw_stride;    /* 1 (default), 2, or 3 zero-copy strided episodic/linear dW */
} OsaiQuartzV7Config;

typedef struct OsaiQuartzV7Sub1xStats {
    uint64_t sh_nnz_sum;
    uint64_t sh_elem_sum;
    uint64_t moe_nnz_sum;
    uint64_t moe_elem_sum;
    uint64_t sh_csr_hits;
    uint64_t moe_sparse_calls;
    uint64_t total_calls;
} OsaiQuartzV7Sub1xStats;

/* Aggregated training/eval metrics for one batch. */
typedef struct OsaiQuartzV7Metrics {
    double loss;
    double ce_loss;          /* expected-pop NLL */
    double ce_final;         /* final-tick (k_max - 1) NLL */
    double ce_discrete;      /* discrete-pop NLL at pop_threshold */
    double mean_ticks;
    double mean_effort;
    double mean_settle;
    double accuracy;         /* pop-threshold accuracy */
    double accuracy_final;   /* final-tick accuracy */
    uint64_t active_tokens;
    float grad_norm;
} OsaiQuartzV7Metrics;

/* Scalar + expert routing diagnostics read after training/eval steps. */
typedef struct OsaiQuartzV7Diagnostics {
    float gamma;
    float b_pop;
    float lambdas[16];
    float decays[32];
    float b_null[32];
    float expert_bias[OSAI_QUARTZ_V7_MAX_EXPERTS];
    float expert_load_frac[OSAI_QUARTZ_V7_MAX_EXPERTS];
    float expert_load_min_frac;
    float expert_load_max_frac;
    float expert_load_cv;
    int32_t active_experts;
    int32_t n_experts;
    int32_t n_scales;
    int32_t h_ep;
} OsaiQuartzV7Diagnostics;

/* Result of one streaming 1-token FSM decode step. */
typedef struct OsaiQuartzV7PopResult {
    uint32_t token;
    int32_t ticks_used;
    float mean_effort;
    float final_settle;
    float final_hazard;
} OsaiQuartzV7PopResult;

/* Ordered trainable tensor IDs for upload/download/checkpoint/parity (44 tensors).
 * Non-gradient expert_bias[E] is persisted separately via get/set_expert_bias. */
typedef enum OsaiQuartzV7ParamId {
    OQV7_PARAM_EMBED = 0,         /* [vocab_size, d_mem] */
    OQV7_PARAM_CONV_W = 1,        /* [4, d_mem] (lag 0..3) */
    OQV7_PARAM_LOGIT_LAMBDA = 2,  /* [n_scales] */
    OQV7_PARAM_SCALE_MIX = 3,     /* [n_scales, d_mem] */
    OQV7_PARAM_W_BIND = 4,        /* [d_mem, 3 * d_mem] (phys cols align16) */
    OQV7_PARAM_B_BIND = 5,        /* [d_mem] */
    OQV7_PARAM_W_K0 = 6,          /* [d_k, d_mem] */
    OQV7_PARAM_W_V0 = 7,          /* [d_v, d_mem] */
    OQV7_PARAM_W_SEED = 8,        /* [d_z, d_mem] */
    OQV7_PARAM_W_K1 = 9,          /* k_bind>0: [d_k, d_z], else empty(0) */
    OQV7_PARAM_W_V1 = 10,         /* k_bind>0: [d_v, d_z], else empty(0) */
    OQV7_PARAM_W_K2 = 11,         /* k_bind2>0: [d_k, d_z], else empty(0) */
    OQV7_PARAM_W_V2 = 12,         /* k_bind2>0: [d_v, d_z], else empty(0) */
    OQV7_PARAM_LOG_DECAY = 13,    /* [h_ep] */
    OQV7_PARAM_B_NULL = 14,       /* [h_ep] */
    OQV7_PARAM_LTM_K1 = 15,       /* [h_lt * ltm_grid, d_pk_h] */
    OQV7_PARAM_LTM_K2 = 16,       /* [h_lt * ltm_grid, d_pk_h] */
    OQV7_PARAM_LTM_VMEM = 17,     /* [h_lt * ltm_grid * ltm_grid, d_v_lt] */
    OQV7_PARAM_W_QEP = 18,        /* [d_k, d_q_in] (phys cols align16) */
    OQV7_PARAM_W_QLT = 19,        /* [d_k, d_q_in] (phys cols align16) */
    OQV7_PARAM_W_E = 20,          /* [d_q_in] */
    OQV7_PARAM_B_E = 21,          /* [1] */
    OQV7_PARAM_W_EP_OUT = 22,     /* [d_z, d_v] (Decoupled memory assimilation) */
    OQV7_PARAM_W_LT_OUT = 23,     /* [d_z, d_lt] (Decoupled memory assimilation) */
    OQV7_PARAM_W_GMEM = 24,       /* [d_z, d_q_in] (phys cols align16) */
    OQV7_PARAM_B_GMEM = 25,       /* [d_z] (init 0.0 -> g_mem=0.5) */
    OQV7_PARAM_W_ROUTER = 26,     /* [E, d_ode_in] (phys cols align16, FP32) */
    OQV7_PARAM_B_ROUTER = 27,     /* [E] (FP32) */
    OQV7_PARAM_W_SH1 = 28,        /* d_shared>0: [2 * d_shared, d_ode_in] (phys cols align16) */
    OQV7_PARAM_B_SH1 = 29,        /* d_shared>0: [2 * d_shared] */
    OQV7_PARAM_W_SH2 = 30,        /* d_shared>0: [d_z, d_shared] */
    OQV7_PARAM_B_SH2 = 31,        /* d_shared>0: [d_z] */
    OQV7_PARAM_W_C1 = 32,         /* [E * 2 * d_exp, d_ode_in] (phys cols align16) */
    OQV7_PARAM_B_C1 = 33,         /* [E * 2 * d_exp] */
    OQV7_PARAM_W_C2 = 34,         /* [E * d_z, d_exp] */
    OQV7_PARAM_B_C2 = 35,         /* [E * d_z] */
    OQV7_PARAM_W_G = 36,          /* [d_z, d_ode_in] (phys cols align16) */
    OQV7_PARAM_B_G = 37,          /* [d_z] */
    OQV7_PARAM_W_POP = 38,        /* [d_q_in] */
    OQV7_PARAM_LOG_GAMMA = 39,    /* [1] */
    OQV7_PARAM_B_POP = 40,        /* [1] */
    OQV7_PARAM_OUT_GAIN = 41,     /* [d_z] */
    OQV7_PARAM_W_OUT = 42,        /* tie_embed==1: empty(0), else [vocab_size, d_z] */
    OQV7_PARAM_B_OUT = 43,        /* [vocab_size] */
    OQV7_PARAM_COUNT = 44
} OsaiQuartzV7ParamId;

typedef struct OsaiQuartzV7Ctx OsaiQuartzV7Ctx;

/* --- Context Lifecycle & Info --- */
OsaiQuartzV7Ctx* osai_quartz_v7_create(const OsaiQuartzV7Config* cfg, int* out_err);
void osai_quartz_v7_destroy(OsaiQuartzV7Ctx* ctx);
uint64_t osai_quartz_v7_vram_bytes(const OsaiQuartzV7Ctx* ctx);
int osai_quartz_v7_sync(OsaiQuartzV7Ctx* ctx);
int osai_quartz_v7_param_len(const OsaiQuartzV7Ctx* ctx, int param_id, size_t* out_len);
int osai_quartz_v7_set_param_f32(OsaiQuartzV7Ctx* ctx, int param_id, const float* host_src, size_t n);
int osai_quartz_v7_get_param_f32(OsaiQuartzV7Ctx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_v7_get_grad_f32(OsaiQuartzV7Ctx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_v7_set_expert_bias(OsaiQuartzV7Ctx* ctx, const float* host_src, size_t n);
int osai_quartz_v7_get_expert_bias(OsaiQuartzV7Ctx* ctx, float* host_dst, size_t n);
int osai_quartz_v7_reset_expert_stats(OsaiQuartzV7Ctx* ctx);
int osai_quartz_v7_get_expert_stats(
    OsaiQuartzV7Ctx* ctx,
    float* host_bias,       /* optional [E] */
    uint64_t* host_load,    /* optional [E] */
    uint64_t* host_load_tk  /* optional [k_max * E] */
);
int osai_quartz_v7_set_metabolic(OsaiQuartzV7Ctx* ctx, float beta_tick, float beta_effort, float alpha_final);
int osai_quartz_v7_set_precision(OsaiQuartzV7Ctx* ctx, int precision);
int osai_quartz_v7_sync_working_weights(OsaiQuartzV7Ctx* ctx);
int osai_quartz_v7_get_diagnostics(OsaiQuartzV7Ctx* ctx, OsaiQuartzV7Diagnostics* out_diag);
int osai_quartz_v7_get_metrics(OsaiQuartzV7Ctx* ctx, OsaiQuartzV7Metrics* out_metrics);
int osai_quartz_v7_get_last_tick_stats(
    OsaiQuartzV7Ctx* ctx,
    float* host_z_next_k,   /* optional [k_max, max_bt, d_z] */
    float* host_effort_k,   /* optional [k_max * max_bt] */
    float* host_settle_k,   /* optional [k_max * max_bt] */
    float* host_hazard_k,   /* optional [k_max * max_bt] */
    float* host_p_pop_k,    /* optional [k_max * max_bt] */
    float* host_ce_k,       /* optional [k_max * max_bt] */
    int max_bt
);

/* Per-step scalar bundle uploaded asynchronously for zero-sync / CUDA-Graph training. */
typedef struct OsaiQuartzV7StepParams {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float wd;
    float grad_clip;
    float ltm_lr_mult;
    float expert_bias_lr;
    float inv_bc1;
    float inv_bc2;
    float beta_tick;
    float beta_effort;
    float alpha_final;
    float loss_scale;
    float target_ticks;
    int32_t ctrl_active;
    int32_t use_device_beta_tick;
    int32_t init_ema;
} OsaiQuartzV7StepParams;

/* --- Training Loop Ops (zero runtime cudaMalloc/cudaFree) --- */
int osai_quartz_v7_train_step(
    OsaiQuartzV7Ctx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int B,
    int T,
    const OsaiQuartzV7StepParams* sp,
    int use_cuda_graph
);
int osai_quartz_v7_set_ctrl_state(OsaiQuartzV7Ctx* ctx, float ema_ticks, float ctrl_beta_tick);
int osai_quartz_v7_get_ctrl_state(OsaiQuartzV7Ctx* ctx, float* out_ema_ticks, float* out_ctrl_beta_tick);
int osai_quartz_v7_zero_grad(OsaiQuartzV7Ctx* ctx);
int osai_quartz_v7_upload_batch(
    OsaiQuartzV7Ctx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
);
int osai_quartz_v7_forward(OsaiQuartzV7Ctx* ctx, int batch_size, int seq_len, int compute_loss);
int osai_quartz_v7_backward(OsaiQuartzV7Ctx* ctx, int batch_size, int seq_len, float loss_scale_override);
int osai_quartz_v7_adamw_step(
    OsaiQuartzV7Ctx* ctx,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm,
    float ltm_lr_mult,
    float expert_bias_lr
);
int osai_quartz_v7_get_grad_norm(OsaiQuartzV7Ctx* ctx, float* out_norm);
int osai_quartz_v7_get_ltm_row_steps(OsaiQuartzV7Ctx* ctx, int32_t* host_dst, size_t n);

/* --- Streaming 1-Token FSM Inference (O(W) ring buffer + O(T/C) landmarks + Zero-Skew 3-Stage Tapes) --- */
int osai_quartz_v7_infer_reset(OsaiQuartzV7Ctx* ctx);
uint64_t osai_quartz_v7_infer_fallback_count(const OsaiQuartzV7Ctx* ctx);
int osai_quartz_v7_infer_step(
    OsaiQuartzV7Ctx* ctx,
    uint32_t token_in,
    int max_infer_ticks,
    OsaiQuartzV7PopResult* out_res,
    float* host_out_logits  /* optional [vocab_size] */
);
int osai_quartz_v7_infer_step_trace(
    OsaiQuartzV7Ctx* ctx,
    uint32_t token_in,
    int n_ticks,
    float* host_z_next,     /* optional [n_ticks, d_z] */
    float* host_effort,     /* optional [n_ticks] */
    float* host_settle,     /* optional [n_ticks] */
    float* host_hazard,     /* optional [n_ticks] */
    float* host_logits      /* optional [n_ticks, vocab_size] */
);

/* --- Standalone Kernel Unit Entry Points (for direct GPU parity & probing) --- */
int osai_quartz_v7_linear_fwd(
    OsaiQuartzV7Ctx* ctx,
    int M, int N, int K,
    const void* X_bf16,
    const void* W_bf16,
    const float* bias_f32,
    void* Y_bf16,
    int precision
);
int osai_quartz_v7_linear_bwd_dx(
    OsaiQuartzV7Ctx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    void* dX_bf16,
    int accum,
    int precision
);
int osai_quartz_v7_linear_bwd_dw(
    OsaiQuartzV7Ctx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* X_bf16,
    float* dW_f32,
    float* dBias_f32,
    int precision
);
int osai_quartz_v7_echo_phrase_fwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int n_scales, int d_mem, int d_bind_pad,
    const void* e_bf16,
    const float* conv_w_f32,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    float* s_all_f32,
    void* bind_in_pad_bf16
);
int osai_quartz_v7_echo_phrase_bwd(
    OsaiQuartzV7Ctx* ctx,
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
int osai_quartz_v7_rope_half(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int H_ep, int d_h,
    void* x_bf16,
    int inverse
);
int osai_quartz_v7_build_landmarks_fwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int C, int H_ep, int d_k_h, int d_v_h,
    const void* k_raw_bf16,
    const void* v_bf16,
    void* land_k_rot_bf16,
    void* land_v_bf16
);
int osai_quartz_v7_subquad_episodic_fwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    int W, int C, int m_ep, int ep_mode,
    const void* q_rot_bf16,
    const void* k_rot_bf16,
    const void* v_bf16,
    const void* land_k_rot_bf16,
    const void* land_v_bf16,
    const float* log_decay_f32,
    const float* b_null_f32,
    void* out_r_bf16,
    float* lse_or_z_f32,
    int32_t* top_land_idx_i32
);
int osai_quartz_v7_subquad_episodic_bwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    int W, int C, int m_ep, int ep_mode,
    const void* q_rot_bf16,
    const void* k_rot_bf16,
    const void* v_bf16,
    const void* land_k_rot_bf16,
    const void* land_v_bf16,
    const float* log_decay_f32,
    const float* b_null_f32,
    const void* out_r_bf16,
    const float* lse_or_z_f32,
    const int32_t* top_land_idx_i32,
    const void* d_out_r_bf16,
    void* d_q_rot_bf16,
    float* d_k_rot_f32,
    float* d_v_f32,
    float* d_land_k_rot_f32,
    float* d_land_v_f32,
    float* d_log_decay_f32,
    float* d_b_null_f32
);
int osai_quartz_v7_finalize_tape_grads(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int C, int H_ep, int d_k_h, int d_v_h,
    const float* d_k_rot_f32,
    const float* d_v_f32,
    const float* d_land_k_rot_f32,
    const float* d_land_v_f32,
    void* d_k_raw_bf16,
    void* d_v_bf16
);
int osai_quartz_v7_ltm_sparse_fwd(
    OsaiQuartzV7Ctx* ctx,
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
int osai_quartz_v7_ltm_sparse_bwd(
    OsaiQuartzV7Ctx* ctx,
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
    float* d_v_mem_f32,
    int32_t* row_touched_i32
);

/* Standalone Routed Cognitive Sub-Circuit unit parity entry points (operates on ctx's params & scratch!). */
int osai_quartz_v7_moe_unit_fwd_bwd(
    OsaiQuartzV7Ctx* ctx,
    int BT,
    const void* inp_pad_bf16,
    const void* d_cand_raw_bf16,
    void* cand_raw_out_bf16,
    void* d_inp_pad_out_bf16,
    int precision
);

/* Raw Device Memory Helpers (for parity harness) */
void* osai_quartz_v7_dev_alloc(size_t bytes);
void osai_quartz_v7_dev_free(void* ptr);
int osai_quartz_v7_h2d(void* dst_dev, const void* src_host, size_t bytes);
int osai_quartz_v7_d2h(void* dst_host, const void* src_dev, size_t bytes);
int osai_quartz_v7_f32_to_bf16(OsaiQuartzV7Ctx* ctx, const float* src_f32, void* dst_bf16, size_t n);
int osai_quartz_v7_bf16_to_f32(OsaiQuartzV7Ctx* ctx, const void* src_bf16, float* dst_f32, size_t n);
int osai_quartz_v7_dev_memset_zero(OsaiQuartzV7Ctx* ctx, void* dst_dev, size_t bytes);
int osai_quartz_v7_probe_cublaslt_fp8(int M, int N, int K);
int osai_quartz_v7_get_sub1x_stats(const OsaiQuartzV7Ctx* ctx, OsaiQuartzV7Sub1xStats* out_stats);

/* ============================================================================
 * EXP-0131: Quartz-Native Same-Precision Selective Backprop (Additive C ABI)
 * Preserves binary compatibility with QRTZ07 checkpoints (OsaiQuartzV7Config unchanged!).
 * Default mode = OSAI_QUARTZ_V7_SELBWD_NONE (100% bit-identical to baseline v0.7 Turbo).
 * ============================================================================ */
#define OSAI_QUARTZ_V7_SELBWD_NONE          0
#define OSAI_QUARTZ_V7_SELBWD_TRUNC_BRIDGE  1 /* S1: Contractive fixed-point trunc + Tape/Echo bridge */
#define OSAI_QUARTZ_V7_SELBWD_STRAT_TICK    2 /* S2: Unbiased stratified / Russian-Roulette tick sampling */
#define OSAI_QUARTZ_V7_SELBWD_POST_TAPE_TOK 3 /* S3: Post-tape (k>=k_bind2) token-selective compaction */
#define OSAI_QUARTZ_V7_SELBWD_POP_MASK      4 /* S4: Exact pop-survival mask compaction (k>=k_bind2) */
#define OSAI_QUARTZ_V7_SELBWD_STACKED       5 /* S5: Stacked S1/S2 + S3/S4 + selective OutHead */

#define OSAI_QUARTZ_V7_SELWIN_TAIL          0 /* [K-bwd_ticks .. K-1] */
#define OSAI_QUARTZ_V7_SELWIN_CENTER        1 /* pop-mass-centered around ~k=4..5 */
#define OSAI_QUARTZ_V7_SELWIN_ROTATE        2 /* per-step rotating tick window */
#define OSAI_QUARTZ_V7_SELWIN_ANCHOR        3 /* anchor ticks incl. tape-2/late */
#define OSAI_QUARTZ_V7_SELWIN_HEAD          4 /* [0 .. bwd_ticks-1] (exact tape-writers!) */
#define OSAI_QUARTZ_V7_SELWIN_LIVE_ANCHOR   5 /* early tape-writers + live pop-mass peak */

#define OSAI_QUARTZ_V7_STRAT_RR             0 /* Exact unbiased 2-regime Russian Roulette: A + (1/p)*B */
#define OSAI_QUARTZ_V7_STRAT_TWO_BUCKET     1 /* Stratified 1 early {0..2} + (bwd_ticks-1) late {3..7} */
#define OSAI_QUARTZ_V7_STRAT_GEOM           2 /* Truncated-geometric suffix Russian Roulette */

#define OSAI_QUARTZ_V7_TOKPOL_STRAT_HT      0 /* Top H/2 hard + R/2 uniform HT-weighted (unbiased!) */
#define OSAI_QUARTZ_V7_TOKPOL_TOPK          1 /* Deterministic top-p hardest tokens */
#define OSAI_QUARTZ_V7_TOKPOL_UNIFORM       2 /* Uniform random p fraction HT-weighted (1/p) */
#define OSAI_QUARTZ_V7_TOKPOL_HAZARD        3 /* Top H/2 hazard-weighted + R/2 uniform HT-weighted (unbiased!) */

#define OSAI_QUARTZ_V7_SELOH_ACTIVE         0 /* OutHead bwd ONLY on active backward ticks */
#define OSAI_QUARTZ_V7_SELOH_ALL            1 /* OutHead bwd on ALL ticks >= halt_k0 */

#define OSAI_QUARTZ_V7_SELCE_RAW            0 /* Raw p_ce weights on active ticks */
#define OSAI_QUARTZ_V7_SELCE_RENORM         1 /* Scale active-tick CE weights to preserve sum=1 */

typedef struct OsaiQuartzV7SelBwdConfig {
    int32_t mode;            /* OSAI_QUARTZ_V7_SELBWD_* */
    int32_t bwd_ticks;       /* 1..k_max (used by S1, S2, S5) */
    int32_t window_mode;     /* OSAI_QUARTZ_V7_SELWIN_* */
    int32_t strat_mode;      /* OSAI_QUARTZ_V7_STRAT_* */
    int32_t tok_policy;      /* OSAI_QUARTZ_V7_TOKPOL_* */
    int32_t oh_mode;         /* OSAI_QUARTZ_V7_SELOH_* */
    int32_t ce_mode;         /* OSAI_QUARTZ_V7_SELCE_* */
    int32_t bridge_neumann;  /* 0=scalar bridge_alpha, 1=contractive gate-damped (1-g)^gap, 2=direct+tape only */
    int32_t pop_prune_fwd;   /* 1=skip dead tokens (S<pop_eps) in fwd ticks k>=k_bind2+1 */
    int32_t pop_mask_final;  /* 1=allow pop_mask to drop k=k_max-1 tokens when S<pop_eps */
    int32_t use_tok_in_s5;   /* 0=none, 1=S3 post-tape tok, 2=S4 pop_mask (capped to tok_bwd_frac if <1) */
    int32_t use_tape_bridge; /* 1=flush Tape_0/1/2 + Echo bridge when early ticks skipped (default 1) */
    int32_t keep_fire_grads; /* 1=run lightweight fire_bwd_only on skipped ticks >= halt_k0 (default 1) */
    int32_t skip_tick_acts;  /* reserved: 1=skip storing heavy non-bridged tick activations (S1 tail) */
    float bridge_alpha;      /* direct dZ_{k_start} -> z_0 bridge multiplier (default 1.0) */
    float rr_full_prob;      /* Russian-Roulette prob of executing full K=8 suffix (default 0.15) */
    float tok_bwd_frac;      /* S3/S5 fraction of tokens backpropped for k>=k_bind2 (0.25, 0.50, etc.) */
    float pop_eps;           /* S4 survival threshold S_{t,k} >= pop_eps (default 1e-3) */
    uint64_t seed;           /* deterministic SplitMix64 seed for S2/S3 sampling */
} OsaiQuartzV7SelBwdConfig;

typedef struct OsaiQuartzV7SelBwdStats {
    uint64_t steps;
    uint64_t full_bwd_steps;
    uint64_t tick_exec_count[16];
    uint64_t oh_exec_count[16];
    uint64_t oh_bwd_toks;
    uint64_t lin_bwd_toks;
    uint64_t moe_bwd_toks;
    uint64_t ep_bwd_toks;
    uint64_t ltm_bwd_toks;
    uint64_t bridge_t2_calls;
    uint64_t bridge_t1_calls;
    uint64_t bridge_z0_calls;
    uint64_t fire_only_calls;
    uint64_t fwd_tick_toks;
    uint64_t fwd_oh_toks;
    double bwd_flops_gemm_attn;
    double bwd_flops_overhead;
    double fwd_flops_gemm_attn;
    double fwd_flops_overhead;
    double total_bt_seen;
    uint64_t pop_alive_tok_sum[16];
    uint64_t pop_alive_tok_den[16];
} OsaiQuartzV7SelBwdStats;

typedef struct OsaiQuartzV7Timing {
    double fwd_ms;
    double bwd_ms;
    double opt_ms;
    double total_ms;
    double graph_whole_ms;
    double bwd_over_fwd;
    double fwd_flops_per_tok;
    double bwd_flops_per_tok;
    double bwd_overhead_flops_per_tok;
    double bwd_over_fwd_flops;
    double tok_per_sec;
    int32_t fwd_prec;
    int32_t bwd_prec;
    int32_t used_graph;
} OsaiQuartzV7Timing;

int osai_quartz_v7_set_selbwd(OsaiQuartzV7Ctx* ctx, const OsaiQuartzV7SelBwdConfig* sb_cfg);
int osai_quartz_v7_get_selbwd(const OsaiQuartzV7Ctx* ctx, OsaiQuartzV7SelBwdConfig* out_cfg);
int osai_quartz_v7_reset_selbwd_stats(OsaiQuartzV7Ctx* ctx);
int osai_quartz_v7_get_selbwd_stats(const OsaiQuartzV7Ctx* ctx, OsaiQuartzV7SelBwdStats* out_stats);
int osai_quartz_v7_set_selbwd_seed(OsaiQuartzV7Ctx* ctx, uint64_t seed);
int osai_quartz_v7_get_last_sel_info(
    OsaiQuartzV7Ctx* ctx,
    int k,
    uint8_t* host_mask,    /* optional [BT] */
    float* host_weights,   /* optional [BT] */
    int32_t* host_indices, /* optional [BT] */
    int* out_n_sel
);
int osai_quartz_v7_profile_step(
    OsaiQuartzV7Ctx* ctx,
    int B, int T,
    const OsaiQuartzV7StepParams* sp,
    int use_cuda_graph,
    int warmup,
    int iters,
    OsaiQuartzV7Timing* out_timing
);
int osai_quartz_v7_scale_all_grads(OsaiQuartzV7Ctx* ctx, float scale);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_QUARTZ_V7_H */
