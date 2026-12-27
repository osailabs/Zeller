#ifndef OSAI_KERNELS_H
#define OSAI_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OsaiCudaCtx OsaiCudaCtx;

/* Lifecycle & Device Memory */
int osai_cuda_set_device(int device_id);
int osai_cuda_device_count(void);
OsaiCudaCtx* osai_cuda_init(int device_id, void* cublas_workspace, size_t workspace_bytes);
void osai_cuda_destroy(OsaiCudaCtx* ctx);
void* osai_cuda_get_stream(OsaiCudaCtx* ctx);
void* osai_cuda_get_lt_handle(OsaiCudaCtx* ctx);
void* osai_cuda_get_lt_workspace(OsaiCudaCtx* ctx);
size_t osai_cuda_get_lt_workspace_bytes(OsaiCudaCtx* ctx);
void osai_cuda_device_info(int device_id, char* name_buf, size_t name_cap, int* sm_major, int* sm_minor, int* sm_count, double* total_vram_gb);

void* osai_cuda_malloc(size_t bytes);
void osai_cuda_free(void* ptr);
void* osai_cuda_malloc_host_pinned(size_t bytes);
void osai_cuda_free_host_pinned(void* ptr);
int osai_cuda_memset_zero(OsaiCudaCtx* ctx, void* dst, size_t bytes);
int osai_cuda_memcpy_h2d_async(OsaiCudaCtx* ctx, void* dst, const void* src, size_t bytes);
int osai_cuda_memcpy_d2h_async(OsaiCudaCtx* ctx, void* dst, const void* src, size_t bytes);
int osai_cuda_sync(OsaiCudaCtx* ctx);

/* Whole-Step CUDA Graph Capture & Replay */
int osai_cuda_graph_begin(OsaiCudaCtx* ctx);
int osai_cuda_graph_end(OsaiCudaCtx* ctx);
int osai_cuda_graph_launch(OsaiCudaCtx* ctx);
void osai_cuda_graph_destroy(OsaiCudaCtx* ctx);

/* High-Resolution GPU Event Timer */
int osai_cuda_timer_start(OsaiCudaCtx* ctx);
float osai_cuda_timer_stop_ms(OsaiCudaCtx* ctx);

/* Deterministic Weight & Buffer Init on Device (zero host memory bloat) */
int osai_init_bf16_normal(OsaiCudaCtx* ctx, void* dst, size_t n, float std_dev, uint64_t seed);
int osai_init_bf16_const(OsaiCudaCtx* ctx, void* dst, size_t n, float val);
int osai_init_u32_synthetic_tokens(OsaiCudaCtx* ctx, uint32_t* dst, size_t n, uint32_t vocab_size, uint64_t seed);

/* cuBLASLt BF16 & FP8 E4M3 Tensor Core GEMM (Row-Major C = alpha * op(A) @ op(B) + beta * C)
 * trans_a=0: A is [M, K]; trans_a=1: A is [K, M]
 * trans_b=0: B is [K, N]; trans_b=1: B is [N, K]
 */
int osai_gemm_bf16(
    OsaiCudaCtx* ctx,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    const void* A,
    const void* B,
    float beta,
    void* C
);

/* Dynamic absmax quantization BF16 -> FP8 E4M3 + Hopper/Blackwell FP8 Tensor Core GEMM.
 * Computes C_bf16[M, N] = alpha * A_bf16[M, K] @ B_bf16[N, K]^T + beta * C_bf16[M, N]
 * using pre-allocated scratch buffers in the Zig static slab (zero runtime malloc!).
 */
int osai_gemm_fp8_nt(
    OsaiCudaCtx* ctx,
    int M, int N, int K,
    float alpha,
    const void* A_bf16,
    const void* B_bf16,
    float beta,
    void* C_bf16,
    void* scratch_a_fp8,
    void* scratch_b_fp8,
    float* scratch_scales_f32
);

/* Forward & Backward Transformer Kernels (all BF16 I/O, FP32 accumulation) */
int osai_embed_fwd(OsaiCudaCtx* ctx, const uint32_t* tok_ids, const void* w_emb, void* out, int BT, int D);
int osai_embed_bwd(OsaiCudaCtx* ctx, const uint32_t* tok_ids, const void* dout, void* dw_emb, int BT, int D);

int osai_rmsnorm_fwd(OsaiCudaCtx* ctx, const void* x, const void* w, void* y, float* rstd, int BT, int D, float eps);
int osai_rmsnorm_bwd(OsaiCudaCtx* ctx, const void* x, const void* w, const float* rstd, const void* dy, void* dx, float* dw_f32, int BT, int D);
int osai_f32_to_bf16_add(OsaiCudaCtx* ctx, const float* src_f32, void* dst_bf16, size_t n);
int osai_f32_to_bf16_copy(OsaiCudaCtx* ctx, const float* src_f32, void* dst_bf16, size_t n);

/* Split packed QKV [BT, qDim + 2*kvDim] -> Q [B, H, T, Dh], K [B, Hkv, T, Dh], V [B, Hkv, T, Dh] + RoPE in-place */
int osai_qkv_split_rope_fwd(
    OsaiCudaCtx* ctx,
    const void* qkv,
    void* Q, void* K, void* V,
    int B, int T, int H, int Hkv, int Dh, float rope_theta
);
int osai_qkv_merge_rope_bwd(
    OsaiCudaCtx* ctx,
    const void* dQ, const void* dK, const void* dV,
    void* dqkv,
    int B, int T, int H, int Hkv, int Dh, float rope_theta
);

/* Tiled Shared-Memory Causal GQA FlashAttention (O(1) HBM per head, saves LSE[B, H, T]) */
int osai_flash_attn_gqa_fwd(
    OsaiCudaCtx* ctx,
    const void* Q, const void* K, const void* V,
    void* O_bthd, float* lse,
    int B, int T, int H, int Hkv, int Dh
);
int osai_flash_attn_gqa_bwd(
    OsaiCudaCtx* ctx,
    const void* Q, const void* K, const void* V,
    const void* O_bthd, const float* lse, const void* dO_bthd,
    void* dQ, void* dK, void* dV,
    int B, int T, int H, int Hkv, int Dh
);

/* Fused SwiGLU / Model1 SoftSwiGLU: input [BT, 2*FF], output [BT, FF] */
int osai_swiglu_fwd(OsaiCudaCtx* ctx, const void* gu, void* out, int BT, int FF, int use_softcap);
int osai_swiglu_bwd(OsaiCudaCtx* ctx, const void* gu, const void* dout, void* dgu, int BT, int FF, int use_softcap);

/* Vectorized 128-bit Residual Add: y[i] = a[i] + b[i] */
int osai_add_bf16(OsaiCudaCtx* ctx, const void* a, const void* b, void* y, size_t n);
int osai_add_inplace_bf16(OsaiCudaCtx* ctx, void* dst, const void* src, size_t n);

/* Fused Online-Softmax Cross-Entropy + Optional Logit Softcap (in-place dLogits overwrites logits!) */
int osai_fused_ce_fwd_bwd(
    OsaiCudaCtx* ctx,
    void* logits_bf16,
    const uint32_t* targets,
    float* loss_out_f32,
    int BT, int V, float softcap
);

/* Zero-Host-Sync Device-Side Step Counter, Grad-Norm & Stochastic-BF16 AdamW */
int osai_inc_u32_dev(OsaiCudaCtx* ctx, uint32_t* counter_dev);
int osai_accum_grad_norm_sq(OsaiCudaCtx* ctx, const void* grad_bf16, float* norm_sq_f32, size_t n);
int osai_compute_clip_scale(OsaiCudaCtx* ctx, const float* norm_sq_f32, float* clip_scale_f32, float max_norm);
int osai_stochastic_bf16_adamw_step(
    OsaiCudaCtx* ctx,
    void* weight_bf16,
    const void* grad_bf16,
    void* m_bf16,
    void* v_bf16,
    const float* clip_scale_dev,
    const uint32_t* step_counter_dev,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    uint32_t param_salt
);

/* Checksum helper for bit-tight parity verification against PyTorch */
int osai_bf16_l2_checksum(OsaiCudaCtx* ctx, const void* ptr, size_t n, float* out_sum_sq_f32);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_KERNELS_H */
