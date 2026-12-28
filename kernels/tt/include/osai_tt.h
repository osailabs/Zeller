#ifndef OSAI_TT_H
#define OSAI_TT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OsaiTtCtx OsaiTtCtx;
typedef struct OsaiTtTensor OsaiTtTensor;

/* Error codes (0 = success, negative = failure; zero C++ exceptions ever escape) */
enum OsaiTtStatus {
    OSAI_TT_OK              = 0,
    OSAI_TT_ERR_INVALID_ARG = -1,
    OSAI_TT_ERR_DEVICE      = -2,
    OSAI_TT_ERR_RUNTIME     = -3,
    OSAI_TT_ERR_OOM         = -4,
    OSAI_TT_ERR_UNSUPPORTED = -5,
    OSAI_TT_ERR_TRACE       = -6,
    OSAI_TT_ERR_UNKNOWN     = -99,
};

/* On-device tiled tensor data types */
enum OsaiTtDType {
    OSAI_TT_BF16   = 0,
    OSAI_TT_BFP8_B = 1,
    OSAI_TT_BFP4_B = 2,
    OSAI_TT_F32    = 3,
};

/* Tensix compute math fidelity */
enum OsaiTtMathFidelity {
    OSAI_TT_LOFI  = 0,
    OSAI_TT_HIFI2 = 1,
    OSAI_TT_HIFI3 = 2,
    OSAI_TT_HIFI4 = 3,
};

/* On-device memory placement / sharding policy */
enum OsaiTtMemLayout {
    OSAI_TT_MEM_DRAM_INTERLEAVED   = 0,
    OSAI_TT_MEM_DRAM_WIDTH_SHARDED = 1,
    OSAI_TT_MEM_L1_INTERLEAVED     = 2,
};

/* Default buffer sizes matching Blackhole p150a workloads */
#define OSAI_TT_DEFAULT_L1_SMALL_BYTES     (32u * 1024u)
#define OSAI_TT_DEFAULT_TRACE_REGION_BYTES (256u * 1024u * 1024u)

/* Lifecycle & Device Info */
OsaiTtCtx* osai_tt_init(int device_id, size_t l1_small_bytes, size_t trace_region_bytes);
void osai_tt_destroy(OsaiTtCtx* ctx);
int osai_tt_device_info(
    OsaiTtCtx* ctx,
    char* name_buf,
    size_t name_cap,
    int* grid_x,
    int* grid_y,
    double* dram_gb,
    int* num_dram_channels
);
int osai_tt_ai_clock_mhz(OsaiTtCtx* ctx, int* out_mhz);
int osai_tt_sync(OsaiTtCtx* ctx);
const char* osai_tt_last_error(void);

/* Metal Trace Capture & Replay (zero-host-overhead equivalent of CUDA Graphs) */
int osai_tt_trace_begin(OsaiTtCtx* ctx, uint32_t* out_trace_id);
int osai_tt_trace_end(OsaiTtCtx* ctx, uint32_t trace_id);
int osai_tt_trace_replay(OsaiTtCtx* ctx, uint32_t trace_id, int blocking);
int osai_tt_trace_release(OsaiTtCtx* ctx, uint32_t trace_id);

/* Device-Resident Tiled Tensor Handles (raw IEEE BF16 uint16_t host I/O) */
OsaiTtTensor* osai_tt_tensor_create_from_bf16(
    OsaiTtCtx* ctx,
    const uint16_t* data_bf16,
    const uint32_t* shape,
    uint32_t rank,
    int dtype,
    int mem_layout
);
OsaiTtTensor* osai_tt_tensor_create_empty(
    OsaiTtCtx* ctx,
    const uint32_t* shape,
    uint32_t rank,
    int dtype,
    int mem_layout
);
int osai_tt_tensor_upload_bf16(
    OsaiTtCtx* ctx,
    OsaiTtTensor* tensor,
    const uint16_t* data_bf16,
    size_t num_elems
);
int osai_tt_tensor_download_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* tensor,
    uint16_t* out_bf16,
    size_t num_elems
);
int osai_tt_tensor_shape(
    const OsaiTtTensor* tensor,
    uint32_t* out_shape,
    uint32_t max_rank,
    uint32_t* out_rank
);
int osai_tt_tensor_dtype(const OsaiTtTensor* tensor);
void osai_tt_tensor_destroy(OsaiTtTensor* tensor);

/* Core Zero-Python Transformer Ops on Blackhole p150a */
int osai_tt_matmul(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out,
    int transpose_a,
    int transpose_b,
    int math_fidelity
);
int osai_tt_rmsnorm_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* w,
    OsaiTtTensor* out,
    float eps
);
int osai_tt_add(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out
);
int osai_tt_mul(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out
);
/* Model-1 SwiGLU / SoftSwiGLU:
 *   use_softcap == 0: silu(gate) * up
 *   use_softcap != 0: (4*tanh(gate/4)) * sigmoid(gate) * (25*tanh(up/25))
 */
int osai_tt_swiglu_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* gate,
    const OsaiTtTensor* up,
    OsaiTtTensor* out,
    int use_softcap
);
/* Causal SDPA over [B, H, T, Dh] (scale <= 0 defaults to 1/sqrt(Dh)) */
int osai_tt_sdpa_causal_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    OsaiTtTensor* out,
    float scale
);
/* On-device weight update steps (zero host round-trip):
 *   SGD:   weight -= lr * grad
 *   AdamW: decoupled weight decay + BF16/F32 moments m, v
 */
int osai_tt_sgd_step(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight,
    const OsaiTtTensor* grad,
    float lr
);
int osai_tt_adamw_step(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight,
    const OsaiTtTensor* grad,
    OsaiTtTensor* m,
    OsaiTtTensor* v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    uint32_t step
);

/* Direct Native tt-metalium Custom Tensix Kernels (ZERO ttnn op dispatch!)
 * Explicit RISC-V reader/writer dataflow + Tensix SFPU/FPU compute kernels
 * compiled via CreateProgram / CreateKernelFromString / EnqueueMeshWorkload
 * across the full Blackhole Tensix core grid.
 *
 * Requires TILE-layout DRAM-interleaved BF16 tensors with identical tile count.
 */
int osai_tt_metal_softcap_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* in_tensor,
    OsaiTtTensor* out_tensor,
    float softcap
);
int osai_tt_metal_add_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out
);
int osai_tt_metal_silu_mul_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* gate_bf16,
    const OsaiTtTensor* up_bf16,
    OsaiTtTensor* out_bf16
);
int osai_tt_metal_rmsnorm_bf16(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x_bf16,
    const OsaiTtTensor* w_bf16,
    OsaiTtTensor* out_bf16,
    float eps
);

/* Training Backward, Loss, Embedding, Casting & Causal GQA Attention Ops */
int osai_tt_cast(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* src,
    OsaiTtTensor* dst
);
int osai_tt_zero(
    OsaiTtCtx* ctx,
    OsaiTtTensor* tensor
);
int osai_tt_add_inplace(
    OsaiTtCtx* ctx,
    OsaiTtTensor* dst,
    const OsaiTtTensor* src
);
int osai_tt_sum_sq_f32(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* tensor,
    float* out_sum_sq_f32
);
int osai_tt_scale_inplace(
    OsaiTtCtx* ctx,
    OsaiTtTensor* tensor,
    float scale
);
int osai_tt_rmsnorm_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* w,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    OsaiTtTensor* dw,
    float eps
);
int osai_tt_swiglu_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* gate,
    const OsaiTtTensor* up,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dgate,
    OsaiTtTensor* dup,
    int use_softcap
);
/* Exact FP32 Cross-Entropy with optional logit softcap:
 *   softcap > 0: s = softcap * tanh(z / softcap), ds/dz = 1 - (s / softcap)^2
 *   softcap <= 0: s = z, ds/dz = 1
 *   dlogits_out may be NULL if only loss is desired.
 */
int osai_tt_ce_fwd_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* logits,
    const uint32_t* targets_host,
    int bt,
    int vocab,
    float softcap,
    OsaiTtTensor* dlogits_out,
    float* out_loss_f32
);
/* Token embedding lookup (weight: [V, D], out: [BT, D]) and scatter-add backward (dy: [BT, D], dweight: [V, D]) */
int osai_tt_embed_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* weight,
    const uint32_t* tokens_host,
    int bt,
    int d_model,
    OsaiTtTensor* out
);
int osai_tt_embed_bwd(
    OsaiTtCtx* ctx,
    const uint32_t* tokens_host,
    int bt,
    int vocab,
    int d_model,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dweight
);
/* Causal GQA Self-Attention forward (saves probs [1, H, T, T]) & backward on device.
 *   q: [T, H * Dh], k: [T, Hkv * Dh], v: [T, Hkv * Dh], out: [T, H * Dh]
 *   scale <= 0 defaults to 1 / sqrt(Dh).
 */
int osai_tt_gqa_causal_fwd_train(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    OsaiTtTensor* out,
    OsaiTtTensor* probs_out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale
);
int osai_tt_gqa_causal_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dq,
    OsaiTtTensor* dk,
    OsaiTtTensor* dv,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale
);
/* Exact half-split RoPE (matching osai_tt_infer.cpp / tt_infer.zig) over 2D [T, H * Dh]:
 *   fwd: [x0, x1] -> [x0*cos - x1*sin, x0*sin + x1*cos]
 *   bwd: [dy0, dy1] -> [dy0*cos + dy1*sin, -dy0*sin + dy1*cos] (exact transpose)
 *   In-place (out == x) is supported safely.
 */
int osai_tt_rope_half_split_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    OsaiTtTensor* out,
    int n_heads,
    int head_dim,
    float rope_theta
);
int osai_tt_rope_half_split_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    int n_heads,
    int head_dim,
    float rope_theta
);

/* ---- Batched [B, T] Ops (2D [B*T, dim] activation layout for full Tensix core saturation) ---- */
int osai_tt_rope_half_split_fwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    OsaiTtTensor* out,
    int batch,
    int seq_len,
    int n_heads,
    int head_dim,
    float rope_theta
);
int osai_tt_rope_half_split_bwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    int batch,
    int seq_len,
    int n_heads,
    int head_dim,
    float rope_theta
);
int osai_tt_gqa_causal_fwd_train_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    OsaiTtTensor* out,
    OsaiTtTensor* probs_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale
);
int osai_tt_gqa_causal_bwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q,
    const OsaiTtTensor* k,
    const OsaiTtTensor* v,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dq,
    OsaiTtTensor* dk,
    OsaiTtTensor* dv,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float scale
);

/* ---- 100% On-Device Embedding Fwd/Bwd & Chunked LM-Head + Softcap + CE ---- */
int osai_tt_embed_fwd_fast(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* weight,
    const uint32_t* tokens_host,
    int bt,
    int d_model,
    OsaiTtTensor* out
);
int osai_tt_embed_bwd_fast(
    OsaiTtCtx* ctx,
    const uint32_t* tokens_host,
    int bt,
    int vocab,
    int d_model,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dweight
);
/* Chunked on-device LM-head + optional logit softcap + cross-entropy.
 * Zero [BT, V] PCIe round-trips (downloads only scalar loss).
 * Eval-only mode when dx_final_out == NULL && dlm_head_out == NULL.
 */
int osai_tt_lm_head_ce_chunked_fwd_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x_final,
    const OsaiTtTensor* lm_head_w,
    const uint32_t* targets_host,
    int bt,
    int d_model,
    int vocab,
    int chunk_tokens,
    float softcap,
    int math_fidelity,
    OsaiTtTensor* dx_final_out,
    OsaiTtTensor* dlm_head_out,
    float* out_loss_f32
);

/* ---- Fused On-Device Optimizers, Grad Clipping & Compute-Multiplier Helpers ---- */
int osai_tt_adamw_step_ex(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight,
    const OsaiTtTensor* grad,
    OsaiTtTensor* m,
    OsaiTtTensor* v,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    int cautious_wd,
    uint32_t step
);
/* Fused AdamW + master->exec cast in a single dispatch (eliminates OPT_CAST DRAM re-read). */
int osai_tt_adamw_step_cast_ex(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight,
    const OsaiTtTensor* grad,
    OsaiTtTensor* m,
    OsaiTtTensor* v,
    OsaiTtTensor* exec_out,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    int cautious_wd,
    uint32_t step
);
int osai_tt_clip_grad_norm_multi(
    OsaiTtCtx* ctx,
    OsaiTtTensor* const* grads,
    size_t n_grads,
    float max_norm,
    float* out_norm_f32
);
/* 100% On-Device PolarExpress NorMuon Optimizer Step (F32 master + BF16 grad + F32 momentum).
 * Uses quintic Newton-Schulz (a=3.4445, b=-4.7750, c=2.0315) on min(R,C) Gram matrix,
 * per-row RMS scaling with sqrt(max(1, R/C)) aspect factor, and optional CautiousWD.
 */
int osai_tt_normuon_step(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight_f32,
    const OsaiTtTensor* grad_bf16,
    OsaiTtTensor* momentum_f32,
    float lr,
    float beta,
    float wd,
    int cautious_wd,
    int ns_steps,
    int nesterov
);
/* Extended NorMuon step supporting exact Amsel et al. (2025) 5-step PolarExpress
 * minimax schedule (use_polarexpress != 0, safety_factor = 1.01) matching
 * packages/kernels/src/model1/kernels/triton/muon.py.
 */
int osai_tt_normuon_step_ex(
    OsaiTtCtx* ctx,
    OsaiTtTensor* weight_f32,
    const OsaiTtTensor* grad_bf16,
    OsaiTtTensor* momentum_f32,
    float lr,
    float beta,
    float wd,
    int cautious_wd,
    int ns_steps,
    int nesterov,
    int use_polarexpress
);
/* Fused 4D [B, H, T, Dh] optional per-head QK-RMSNorm + cached exact RoPE + Causal GQA.
 * Eliminates redundant 2D<->4D transpose/reshape round-trips and per-call RoPE slices.
 * Saves q_rope_4d_out [B, H, T, Dh] and k_rope_4d_out [B, Hkv, T, Dh] directly in 4D for bwd.
 */
int osai_tt_gqa_rope_causal_fwd_train_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q_in,
    const OsaiTtTensor* k_in,
    const OsaiTtTensor* v_in,
    OsaiTtTensor* q_rope_4d_out,
    OsaiTtTensor* k_rope_4d_out,
    OsaiTtTensor* out,
    OsaiTtTensor* probs_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int do_qk_norm,
    float rms_eps,
    float rope_theta,
    float scale
);
int osai_tt_gqa_rope_causal_bwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q_rope_4d,
    const OsaiTtTensor* k_rope_4d,
    const OsaiTtTensor* q_pre_opt,
    const OsaiTtTensor* k_pre_opt,
    const OsaiTtTensor* v_in,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dq_out,
    OsaiTtTensor* dk_out,
    OsaiTtTensor* dv_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int do_qk_norm,
    float rms_eps,
    float rope_theta,
    float scale
);
/* 4-tap causal depthwise residual ShortConv4 (Canon-A) over [B*T, D]:
 *   y[b, t, d] = x[b, t, d] + sum_{k=0..3} w[k, d] * x[b, t - k, d] (zero-padded for t - k < 0).
 * Strict per-batch causality (zero cross-batch leakage). w shape: [4, D].
 */
int osai_tt_shortconv4_fwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* w,
    OsaiTtTensor* out,
    int batch,
    int seq_len,
    int d_model
);
int osai_tt_shortconv4_bwd_batched(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* w,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    OsaiTtTensor* dw,
    int batch,
    int seq_len,
    int d_model
);
/* Lightweight depth-wise BlockAttnRes over K previous block states ([BT, D] each):
 *   alpha = softmax_j((rmsnorm_unit(state_j) @ w_q) / sqrt(D))
 *   out   = sum_j alpha_j * state_j
 * alphas_out has shape [BT, n_states]. w_q has shape [D] or [1, D].
 */
int osai_tt_block_attn_res_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* const* states,
    int n_states,
    const OsaiTtTensor* w_q,
    OsaiTtTensor* out,
    OsaiTtTensor* alphas_out,
    float rms_eps
);
int osai_tt_block_attn_res_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* const* states,
    int n_states,
    const OsaiTtTensor* w_q,
    const OsaiTtTensor* alphas,
    const OsaiTtTensor* dout,
    OsaiTtTensor* const* dstates_out,
    OsaiTtTensor* dw_q_out,
    float rms_eps
);
/* Per-head unweighted RMSNorm for QK-Norm & TALA base latent (x, out: [BT, n_heads * head_dim]). */
int osai_tt_qk_norm_fwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    OsaiTtTensor* out,
    int n_heads,
    int head_dim,
    float eps
);
int osai_tt_qk_norm_bwd(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dx,
    int n_heads,
    int head_dim,
    float eps
);
/* Residual highway helpers: out = a * x + b * y, and scalar FP32 dot(x, y). */
int osai_tt_axpby(
    OsaiTtCtx* ctx,
    float a,
    const OsaiTtTensor* x,
    float b,
    const OsaiTtTensor* y,
    OsaiTtTensor* out
);
int osai_tt_dot_f32(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    float* out_dot_f32
);

/* ---- Zeller TT v4 High-MFU Unlocks (100% additive, backward-compatible ABI) ---- */

/* Zero-copy fused SwiGLU / SoftSwiGLU directly on packed [BT, 2*FF] gate+up buffer */
int osai_tt_metal_swiglu_fwd_fused_gu(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* gu,
    OsaiTtTensor* out,
    int use_softcap
);
int osai_tt_metal_swiglu_bwd_fused_gu(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* gu,
    const OsaiTtTensor* dout,
    OsaiTtTensor* d_gu,
    int use_softcap
);

/* Standalone bare-metal 4D attention kernels (BF16/BFP8_B, zero rotate_half / mask reads) */
int osai_tt_metal_rope_half_split_4d(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x4,
    OsaiTtTensor* out4,
    float rope_theta,
    int inverse
);
int osai_tt_metal_causal_scale_softmax(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* scores,
    OsaiTtTensor* probs,
    float scale
);
int osai_tt_metal_softmax_bwd_scale(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dp,
    OsaiTtTensor* ds,
    float scale
);

/* Extended 4D QK-Norm + RoPE + Causal GQA supporting BFP8_B & selectable math_fidelity */
int osai_tt_gqa_rope_causal_fwd_train_batched_ex(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q_in,
    const OsaiTtTensor* k_in,
    const OsaiTtTensor* v_in,
    OsaiTtTensor* q_rope_4d_out,
    OsaiTtTensor* k_rope_4d_out,
    OsaiTtTensor* out,
    OsaiTtTensor* probs_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int do_qk_norm,
    float rms_eps,
    float rope_theta,
    float scale,
    int attn_dtype,
    int math_fidelity
);
int osai_tt_gqa_rope_causal_bwd_batched_ex(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q_rope_4d,
    const OsaiTtTensor* k_rope_4d,
    const OsaiTtTensor* q_pre_opt,
    const OsaiTtTensor* k_pre_opt,
    const OsaiTtTensor* v_in,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dq_out,
    OsaiTtTensor* dk_out,
    OsaiTtTensor* dv_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int do_qk_norm,
    float rms_eps,
    float rope_theta,
    float scale,
    int attn_dtype,
    int math_fidelity
);

/* Zero-copy fused [BT, Q+2*KV] QKV split/pack + 4D RoPE + Causal GQA */
int osai_tt_gqa_qkv_rope_causal_fwd_train_batched_ex(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* qkv_in,
    OsaiTtTensor* q_rope_4d_out,
    OsaiTtTensor* k_rope_4d_out,
    OsaiTtTensor* v_4d_out,
    OsaiTtTensor* out,
    OsaiTtTensor* probs_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int do_qk_norm,
    float rms_eps,
    float rope_theta,
    float scale,
    int attn_dtype,
    int math_fidelity
);
int osai_tt_gqa_qkv_rope_causal_bwd_batched_ex(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* q_rope_4d,
    const OsaiTtTensor* k_rope_4d,
    const OsaiTtTensor* v_4d,
    const OsaiTtTensor* q_pre_opt,
    const OsaiTtTensor* k_pre_opt,
    const OsaiTtTensor* probs,
    const OsaiTtTensor* dout,
    OsaiTtTensor* dqkv_out,
    int batch,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int do_qk_norm,
    float rms_eps,
    float rope_theta,
    float scale,
    int attn_dtype,
    int math_fidelity
);

/* Device-resident UINT32 / FP32 helpers & trace-capturable embed / chunked LM-head CE */
OsaiTtTensor* osai_tt_tensor_create_u32_rm(
    OsaiTtCtx* ctx,
    const uint32_t* shape,
    uint32_t rank
);
int osai_tt_tensor_upload_u32_rm(
    OsaiTtCtx* ctx,
    OsaiTtTensor* tensor,
    const uint32_t* data,
    size_t num_elems
);
OsaiTtTensor* osai_tt_tensor_create_f32_rm(
    OsaiTtCtx* ctx,
    const uint32_t* shape,
    uint32_t rank
);
int osai_tt_tensor_download_f32(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* tensor,
    float* out_f32,
    size_t num_elems
);
int osai_tt_embed_fwd_dev(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* weight,
    const OsaiTtTensor* idx_u32_rm,
    int bt,
    int d_model,
    OsaiTtTensor* out
);
int osai_tt_embed_bwd_dev(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* idx_u32_rm_4d,
    int bt,
    int vocab,
    int d_model,
    const OsaiTtTensor* dy,
    OsaiTtTensor* dweight
);
int osai_tt_lm_head_ce_chunked_fwd_bwd_dev(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* x_final,
    const OsaiTtTensor* lm_head_w,
    const OsaiTtTensor* targets_u32_rm,
    int bt,
    int d_model,
    int vocab,
    int chunk_tokens,
    float softcap,
    int math_fidelity,
    OsaiTtTensor* dx_final_out,
    OsaiTtTensor* dlm_head_out,
    OsaiTtTensor* loss_f32_out
);

/* Explicit matmul override (optional use_2d_mcast: 1=auto 2D-mcast, 0=default nullopt) */
int osai_tt_matmul_ex(
    OsaiTtCtx* ctx,
    const OsaiTtTensor* a,
    const OsaiTtTensor* b,
    OsaiTtTensor* out,
    int transpose_a,
    int transpose_b,
    int math_fidelity,
    int use_2d_mcast
);

/* Host-side fast fused master->exec cast for AdamW/NorMuon (already exists via osai_tt_cast) */

#ifdef __cplusplus
}
#endif

#endif /* OSAI_TT_H */
