#ifndef OSAI_QUARTZ_V6_H
#define OSAI_QUARTZ_V6_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Sentinel target token ID excluded from cross-entropy loss. */
#define OSAI_QUARTZ_V6_IGNORE_TARGET 0xFFFFFFFFu

/* Precision modes for linear GEMMs. */
#define OSAI_QUARTZ_V6_PREC_BF16 0
#define OSAI_QUARTZ_V6_PREC_FP8  1

/* Episodic retrieval modes. */
#define OSAI_QUARTZ_V6_EP_NULL_SOFTMAX 0
#define OSAI_QUARTZ_V6_EP_RELU2        1

/* Maximum supported routed experts and top-k per token. */
#define OSAI_QUARTZ_V6_MAX_EXPERTS 32
#define OSAI_QUARTZ_V6_MAX_TOP_K   4

/* Model + training workspace configuration for Project Quartz v0.6. */
typedef struct OsaiQuartzV6Config {
    int32_t vocab_size;
    int32_t d_mem;
    int32_t n_scales;
    int32_t d_k;
    int32_t d_v;             /* episodic tape value dim */
    int32_t d_lt;            /* decoupled dormant Product-Key LTM value dim */
    int32_t d_z;
    int32_t d_exp;           /* SwiGLU hidden dim per routed cognitive sub-circuit (> 0) */
    int32_t d_shared;        /* always-on shared base SwiGLU hidden dim (>= 0; 0 disables) */
    int32_t n_experts;       /* E: number of routed cognitive sub-circuits (1..32) */
    int32_t top_k_exp;       /* K_exp: active routed experts per token (1..min(4, E)) */
    int32_t d_phase;         /* >= 2 */
    int32_t h_ep;            /* multi-head episodic read heads */
    int32_t h_lt;            /* multi-head dormant Product-Key LTM heads */
    int32_t ltm_grid;        /* G -> G*G slots per LTM head */
    int32_t ltm_top_m;       /* sparse top-m slots gathered per head (<= 16) */
    int32_t ltm_cand_w;      /* candidate width per half-key (0 => auto) */
    int32_t k_max;           /* max recurrent crystallization ticks */
    int32_t k_bind;          /* perception ticks reading Tape_0 (0 <= k_bind < k_max) */
    int32_t k_bind2;         /* mid-reasoning boundary reading Tape_1 -> Tape_2 (0=disabled, else k_bind < k_bind2 < k_max) */
    int32_t k_ref_phase;     /* fixed-period crystal phase reference (default 8) */
    int32_t window_size;     /* W: local exact sliding window size (>= 1) */
    int32_t landmark_stride; /* C: mean-pool chunk stride for landmarks (>= 1) */
    int32_t landmark_top_m;  /* m_ep: top-m_ep eligible landmarks (0 => pure window) */
    int32_t ep_mode;         /* OSAI_QUARTZ_V6_EP_NULL_SOFTMAX or OSAI_QUARTZ_V6_EP_RELU2 */
    int32_t max_batch;       /* B */
    int32_t max_seq_len;     /* T */
    int32_t tie_embed;       /* 1 = W_out tied to echo.embed; 0 = separate out.w_out */
    int32_t precision;       /* OSAI_QUARTZ_V6_PREC_BF16 or OSAI_QUARTZ_V6_PREC_FP8 */
    float alpha_final;       /* deep-tick supervision weight on final tick CE */
    float beta_tick;
    float beta_effort;
    float pop_threshold;
    float rms_eps;
    float settle_eps;
    float expert_bias_lr;    /* DeepSeek-V3 aux-loss-free bias update rate */
} OsaiQuartzV6Config;

/* Aggregated training/eval metrics for one batch. */
typedef struct OsaiQuartzV6Metrics {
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
} OsaiQuartzV6Metrics;

/* Scalar + expert routing diagnostics read after training/eval steps. */
typedef struct OsaiQuartzV6Diagnostics {
    float gamma;
    float b_pop;
    float lambdas[16];
    float decays[32];
    float b_null[32];
    float expert_bias[OSAI_QUARTZ_V6_MAX_EXPERTS];
    float expert_load_frac[OSAI_QUARTZ_V6_MAX_EXPERTS];
    float expert_load_min_frac;
    float expert_load_max_frac;
    float expert_load_cv;
    int32_t active_experts;
    int32_t n_experts;
    int32_t n_scales;
    int32_t h_ep;
} OsaiQuartzV6Diagnostics;

/* Result of one streaming 1-token FSM decode step. */
typedef struct OsaiQuartzV6PopResult {
    uint32_t token;
    int32_t ticks_used;
    float mean_effort;
    float final_settle;
    float final_hazard;
} OsaiQuartzV6PopResult;

/* Ordered trainable tensor IDs for upload/download/checkpoint/parity (40 tensors).
 * Non-gradient expert_bias[E] is persisted separately via get/set_expert_bias. */
typedef enum OsaiQuartzV6ParamId {
    OQV6_PARAM_EMBED = 0,         /* [vocab_size, d_mem] */
    OQV6_PARAM_CONV_W = 1,        /* [4, d_mem] (lag 0..3) */
    OQV6_PARAM_LOGIT_LAMBDA = 2,  /* [n_scales] */
    OQV6_PARAM_SCALE_MIX = 3,     /* [n_scales, d_mem] */
    OQV6_PARAM_W_BIND = 4,        /* [d_mem, 3 * d_mem] (phys cols align16) */
    OQV6_PARAM_B_BIND = 5,        /* [d_mem] */
    OQV6_PARAM_W_K0 = 6,          /* [d_k, d_mem] */
    OQV6_PARAM_W_V0 = 7,          /* [d_v, d_mem] */
    OQV6_PARAM_W_SEED = 8,        /* [d_z, d_mem] */
    OQV6_PARAM_W_K1 = 9,          /* k_bind>0: [d_k, d_z], else empty(0) */
    OQV6_PARAM_W_V1 = 10,         /* k_bind>0: [d_v, d_z], else empty(0) */
    OQV6_PARAM_W_K2 = 11,         /* k_bind2>0: [d_k, d_z], else empty(0) */
    OQV6_PARAM_W_V2 = 12,         /* k_bind2>0: [d_v, d_z], else empty(0) */
    OQV6_PARAM_LOG_DECAY = 13,    /* [h_ep] */
    OQV6_PARAM_B_NULL = 14,       /* [h_ep] */
    OQV6_PARAM_LTM_K1 = 15,       /* [h_lt * ltm_grid, d_pk_h] */
    OQV6_PARAM_LTM_K2 = 16,       /* [h_lt * ltm_grid, d_pk_h] */
    OQV6_PARAM_LTM_VMEM = 17,     /* [h_lt * ltm_grid * ltm_grid, d_v_lt] */
    OQV6_PARAM_W_QEP = 18,        /* [d_k, d_z + d_phase] (phys cols align16) */
    OQV6_PARAM_W_QLT = 19,        /* [d_k, d_z + d_phase] (phys cols align16) */
    OQV6_PARAM_W_E = 20,          /* [d_z + d_phase] */
    OQV6_PARAM_B_E = 21,          /* [1] */
    OQV6_PARAM_W_ROUTER = 22,     /* [E, d_inp] (phys cols align16, FP32) */
    OQV6_PARAM_B_ROUTER = 23,     /* [E] (FP32) */
    OQV6_PARAM_W_SH1 = 24,        /* d_shared>0: [2 * d_shared, d_inp] (phys cols align16) */
    OQV6_PARAM_B_SH1 = 25,        /* d_shared>0: [2 * d_shared] */
    OQV6_PARAM_W_SH2 = 26,        /* d_shared>0: [d_z, d_shared] */
    OQV6_PARAM_B_SH2 = 27,        /* d_shared>0: [d_z] */
    OQV6_PARAM_W_C1 = 28,         /* [E * 2 * d_exp, d_inp] (phys cols align16) */
    OQV6_PARAM_B_C1 = 29,         /* [E * 2 * d_exp] */
    OQV6_PARAM_W_C2 = 30,         /* [E * d_z, d_exp] */
    OQV6_PARAM_B_C2 = 31,         /* [E * d_z] */
    OQV6_PARAM_W_G = 32,          /* [d_z, d_inp] (phys cols align16) */
    OQV6_PARAM_B_G = 33,          /* [d_z] */
    OQV6_PARAM_W_POP = 34,        /* [d_z + d_phase] */
    OQV6_PARAM_LOG_GAMMA = 35,    /* [1] */
    OQV6_PARAM_B_POP = 36,        /* [1] */
    OQV6_PARAM_OUT_GAIN = 37,     /* [d_z] */
    OQV6_PARAM_W_OUT = 38,        /* tie_embed==1: empty(0), else [vocab_size, d_z] */
    OQV6_PARAM_B_OUT = 39,        /* [vocab_size] */
    OQV6_PARAM_COUNT = 40
} OsaiQuartzV6ParamId;

typedef struct OsaiQuartzV6Ctx OsaiQuartzV6Ctx;

/* --- Context Lifecycle & Info --- */
OsaiQuartzV6Ctx* osai_quartz_v6_create(const OsaiQuartzV6Config* cfg, int* out_err);
void osai_quartz_v6_destroy(OsaiQuartzV6Ctx* ctx);
uint64_t osai_quartz_v6_vram_bytes(const OsaiQuartzV6Ctx* ctx);
int osai_quartz_v6_sync(OsaiQuartzV6Ctx* ctx);
int osai_quartz_v6_param_len(const OsaiQuartzV6Ctx* ctx, int param_id, size_t* out_len);
int osai_quartz_v6_set_param_f32(OsaiQuartzV6Ctx* ctx, int param_id, const float* host_src, size_t n);
int osai_quartz_v6_get_param_f32(OsaiQuartzV6Ctx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_v6_get_grad_f32(OsaiQuartzV6Ctx* ctx, int param_id, float* host_dst, size_t n);
int osai_quartz_v6_set_expert_bias(OsaiQuartzV6Ctx* ctx, const float* host_src, size_t n);
int osai_quartz_v6_get_expert_bias(OsaiQuartzV6Ctx* ctx, float* host_dst, size_t n);
int osai_quartz_v6_reset_expert_stats(OsaiQuartzV6Ctx* ctx);
int osai_quartz_v6_get_expert_stats(
    OsaiQuartzV6Ctx* ctx,
    float* host_bias,       /* optional [E] */
    uint64_t* host_load,    /* optional [E] */
    uint64_t* host_load_tk  /* optional [k_max * E] */
);
int osai_quartz_v6_set_metabolic(OsaiQuartzV6Ctx* ctx, float beta_tick, float beta_effort, float alpha_final);
int osai_quartz_v6_set_precision(OsaiQuartzV6Ctx* ctx, int precision);
int osai_quartz_v6_sync_working_weights(OsaiQuartzV6Ctx* ctx);
int osai_quartz_v6_get_diagnostics(OsaiQuartzV6Ctx* ctx, OsaiQuartzV6Diagnostics* out_diag);
int osai_quartz_v6_get_metrics(OsaiQuartzV6Ctx* ctx, OsaiQuartzV6Metrics* out_metrics);
int osai_quartz_v6_get_last_tick_stats(
    OsaiQuartzV6Ctx* ctx,
    float* host_z_next_k,   /* optional [k_max, max_bt, d_z] */
    float* host_effort_k,   /* optional [k_max * max_bt] */
    float* host_settle_k,   /* optional [k_max * max_bt] */
    float* host_hazard_k,   /* optional [k_max * max_bt] */
    float* host_p_pop_k,    /* optional [k_max * max_bt] */
    float* host_ce_k,       /* optional [k_max * max_bt] */
    int max_bt
);

/* --- Training Loop Ops (zero runtime cudaMalloc/cudaFree) --- */
int osai_quartz_v6_zero_grad(OsaiQuartzV6Ctx* ctx);
int osai_quartz_v6_upload_batch(
    OsaiQuartzV6Ctx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
);
int osai_quartz_v6_forward(OsaiQuartzV6Ctx* ctx, int batch_size, int seq_len, int compute_loss);
int osai_quartz_v6_backward(OsaiQuartzV6Ctx* ctx, int batch_size, int seq_len, float loss_scale_override);
int osai_quartz_v6_adamw_step(
    OsaiQuartzV6Ctx* ctx,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float max_grad_norm,
    float ltm_lr_mult,
    float expert_bias_lr
);
int osai_quartz_v6_get_grad_norm(OsaiQuartzV6Ctx* ctx, float* out_norm);
int osai_quartz_v6_get_ltm_row_steps(OsaiQuartzV6Ctx* ctx, int32_t* host_dst, size_t n);

/* --- Streaming 1-Token FSM Inference (O(W) ring buffer + O(T/C) landmarks + sparse Top-K experts) --- */
int osai_quartz_v6_infer_reset(OsaiQuartzV6Ctx* ctx);
int osai_quartz_v6_infer_step(
    OsaiQuartzV6Ctx* ctx,
    uint32_t token_in,
    int max_infer_ticks,
    OsaiQuartzV6PopResult* out_res,
    float* host_out_logits  /* optional [vocab_size] */
);
int osai_quartz_v6_infer_step_trace(
    OsaiQuartzV6Ctx* ctx,
    uint32_t token_in,
    int n_ticks,
    float* host_z_next,     /* optional [n_ticks, d_z] */
    float* host_effort,     /* optional [n_ticks] */
    float* host_settle,     /* optional [n_ticks] */
    float* host_hazard,     /* optional [n_ticks] */
    float* host_logits      /* optional [n_ticks, vocab_size] */
);

/* --- Standalone Kernel Unit Entry Points (for direct GPU parity & probing) --- */
int osai_quartz_v6_linear_fwd(
    OsaiQuartzV6Ctx* ctx,
    int M, int N, int K,
    const void* X_bf16,
    const void* W_bf16,
    const float* bias_f32,
    void* Y_bf16,
    int precision
);
int osai_quartz_v6_linear_bwd_dx(
    OsaiQuartzV6Ctx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    void* dX_bf16,
    int accum,
    int precision
);
int osai_quartz_v6_linear_bwd_dw(
    OsaiQuartzV6Ctx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* X_bf16,
    float* dW_f32,
    float* dBias_f32,
    int precision
);
int osai_quartz_v6_echo_phrase_fwd(
    OsaiQuartzV6Ctx* ctx,
    int B, int T, int n_scales, int d_mem, int d_bind_pad,
    const void* e_bf16,
    const float* conv_w_f32,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    float* s_all_f32,
    void* bind_in_pad_bf16
);
int osai_quartz_v6_echo_phrase_bwd(
    OsaiQuartzV6Ctx* ctx,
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
int osai_quartz_v6_rope_half(
    OsaiQuartzV6Ctx* ctx,
    int B, int T, int H_ep, int d_h,
    void* x_bf16,
    int inverse
);
int osai_quartz_v6_build_landmarks_fwd(
    OsaiQuartzV6Ctx* ctx,
    int B, int T, int C, int H_ep, int d_k_h, int d_v_h,
    const void* k_raw_bf16,
    const void* v_bf16,
    void* land_k_rot_bf16,
    void* land_v_bf16
);
int osai_quartz_v6_subquad_episodic_fwd(
    OsaiQuartzV6Ctx* ctx,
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
int osai_quartz_v6_subquad_episodic_bwd(
    OsaiQuartzV6Ctx* ctx,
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
int osai_quartz_v6_finalize_tape_grads(
    OsaiQuartzV6Ctx* ctx,
    int B, int T, int C, int H_ep, int d_k_h, int d_v_h,
    const float* d_k_rot_f32,
    const float* d_v_f32,
    const float* d_land_k_rot_f32,
    const float* d_land_v_f32,
    void* d_k_raw_bf16,
    void* d_v_bf16
);
int osai_quartz_v6_ltm_sparse_fwd(
    OsaiQuartzV6Ctx* ctx,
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
int osai_quartz_v6_ltm_sparse_bwd(
    OsaiQuartzV6Ctx* ctx,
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
int osai_quartz_v6_moe_unit_fwd_bwd(
    OsaiQuartzV6Ctx* ctx,
    int BT,
    const void* inp_pad_bf16,
    const void* d_cand_raw_bf16,
    void* cand_raw_out_bf16,
    void* d_inp_pad_out_bf16,
    int precision
);

/* Raw Device Memory Helpers (for parity harness) */
void* osai_quartz_v6_dev_alloc(size_t bytes);
void osai_quartz_v6_dev_free(void* ptr);
int osai_quartz_v6_h2d(void* dst_dev, const void* src_host, size_t bytes);
int osai_quartz_v6_d2h(void* dst_host, const void* src_dev, size_t bytes);
int osai_quartz_v6_f32_to_bf16(OsaiQuartzV6Ctx* ctx, const float* src_f32, void* dst_bf16, size_t n);
int osai_quartz_v6_bf16_to_f32(OsaiQuartzV6Ctx* ctx, const void* src_bf16, float* dst_f32, size_t n);
int osai_quartz_v6_dev_memset_zero(OsaiQuartzV6Ctx* ctx, void* dst_dev, size_t bytes);
int osai_quartz_v6_probe_cublaslt_fp8(int M, int N, int K);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_QUARTZ_V6_H */
