#ifndef OSAI_FAST_OPS_H
#define OSAI_FAST_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller Ultra-Fast 128-bit Vectorized & Fused CUDA Kernel Pack
 * (Targets sm_90a Hopper & sm_120a Blackwell)
 *
 * Standalone C ABI — zero coupling with OsaiCudaCtx / osai_kernels.h.
 *   - `stream`: cudaStream_t cast to void* (NULL selects default stream 0).
 *
 * All functions return 0 on success, non-zero (negative validation code or
 * cudaError_t) on error.
 * =========================================================================== */

/* 1. Vectorized uint4 (8 x BF16) SwiGLU / Model1 SoftSwiGLU
 *    gu:   [BT, 2*FF] BF16 (row layout: [gate[0..FF-1], up[0..FF-1]])
 *    out:  [BT, FF]   BF16
 *    dout: [BT, FF]   BF16
 *    dgu:  [BT, 2*FF] BF16
 */
int osai_swiglu_fwd_fast(
    void* stream,
    const void* gu,
    void* out,
    int BT,
    int FF,
    int use_softcap
);

int osai_swiglu_bwd_fast(
    void* stream,
    const void* gu,
    const void* dout,
    void* dgu,
    int BT,
    int FF,
    int use_softcap
);

/* 2. Fused Residual Add + RMSNorm Forward (single pass, register-cached h_out)
 *    Computes:
 *      h_out[i]  = a[i] + b[i]
 *      y_norm[i] = rmsnorm(h_out, w)[i]
 *      rstd[row] = rsqrt(mean(h_out[row]^2) + eps)
 */
int osai_add_rmsnorm_fwd_fast(
    void* stream,
    const void* a,
    const void* b,
    const void* w,
    void* h_out,
    void* y_norm,
    float* rstd,
    int BT,
    int D,
    float eps
);

/* Standalone Vectorized RMSNorm Forward (1 HBM read of x, 1 HBM write of y) */
int osai_rmsnorm_fwd_fast(
    void* stream,
    const void* x,
    const void* w,
    void* y,
    float* rstd,
    int BT,
    int D,
    float eps
);

/* 3. Persistent Low-Contention RMSNorm Backward (max 264 CTAs, 1 atomic/elem/CTA)
 *    NOTE: dw_f32 is accumulated into (atomicAdd), NOT zeroed by this kernel.
 */
int osai_rmsnorm_bwd_fast(
    void* stream,
    const void* x,
    const void* w,
    const float* rstd,
    const void* dy,
    void* dx,
    float* dw_f32,
    int BT,
    int D
);

/* Fused RMSNorm Backward + In-Place Residual Gradient Add:
 *    dx_add_in_out += dx
 *    dw_f32        += sum_row(dy * x * rstd)  (accumulated, NOT zeroed)
 */
int osai_rmsnorm_bwd_add_fast(
    void* stream,
    const void* x,
    const void* w,
    const float* rstd,
    const void* dy,
    void* dx_add_in_out,
    float* dw_f32,
    int BT,
    int D
);

/* Extended RMSNorm backward:
 *   - rstd_f32 may be NULL: when NULL, computes rstd = rsqrt(mean(x^2) + eps)
 *     in the SAME 1-pass register load of x (eliminating redundant rmsnorm_fwd calls!).
 *   - add_to_existing: 0 = overwrite dx, non-zero = dx += grad.
 *   - dw_f32 is accumulated into (atomicAdd), NOT zeroed by this kernel.
 */
int osai_rmsnorm_bwd_ex(
    void* stream,
    const void* x_bf16,
    const void* w_bf16,
    const float* rstd_f32,      /* [BT] FP32 or NULL */
    const void* dy_bf16,
    void* dx_bf16,
    float* dw_f32,              /* [D] FP32 (accumulated +=, NOT zeroed) */
    int BT,
    int D,
    float eps,
    int add_to_existing
);

/* 4. Vectorized Fused Online-Softmax Cross-Entropy + Optional Softcap
 *    Overwrites logits_bf16 in-place with dLogits.
 *    Zeros loss_out_f32 asynchronously before accumulating per-CTA loss.
 */
int osai_fused_ce_fwd_bwd_fast(
    void* stream,
    void* logits_bf16,
    const uint32_t* targets,
    float* loss_out_f32,
    int BT,
    int V,
    float softcap
);

/* 5. Vectorized 128-bit Residual Add (aliasing safe: y == a or y == b allowed) */
int osai_add_bf16_fast(
    void* stream,
    const void* a,
    const void* b,
    void* y,
    size_t n
);

/* Vectorized 128-bit Stochastic-BF16 Cautious AdamW Step */
int osai_stochastic_bf16_adamw_fast(
    void* stream,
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

#ifdef __cplusplus
}
#endif

#endif /* OSAI_FAST_OPS_H */
