#ifndef OSAI_ARCH_H
#define OSAI_ARCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller Frontier Architecture Compute-Multiplier CUDA Kernel Pack
 * (Model-1 / Inkling-2-Grafted native ops for sm_90a Hopper & sm_120a Blackwell)
 *
 * Standalone C ABI — zero coupling with OsaiCudaCtx / osai_kernels.h.
 *   - `ctx_stream`: cudaStream_t cast to void* (NULL selects default stream 0).
 *   - ZERO std::mutex / std::lock_guard (strict Zig/libc++ linker safety).
 *   - ZERO runtime cudaMalloc / host syncs (100% CUDA-Graph capturable).
 *
 * All functions return 0 on success, non-zero (negative validation code or
 * cudaError_t) on error.
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * 1. Zero-Concat Fused Block Attention Residuals (BlockAttnRes / MultiQuery-BAR)
 *
 *   For each token t in [0, BT) and depth checkpoint s in [0, S):
 *     k[s, t, :]        = rmsnorm(V[s, t, :], w_norm, eps)
 *     logits[q, t, s]   = scale * dot(w_q[q, :], k[s, t, :])
 *     alpha[q, t, :]    = softmax_s(logits[q, t, :])
 *     out[q, t, :]      = sum_{s=0..S-1} alpha[q, t, s] * V[s, t, :]
 *
 *   Constraints: 1 <= S <= 16, 1 <= Q <= 4, BT >= 1, D >= 1,
 *                eps >= 0.0f (finite), scale finite.
 *   Contiguous layouts:
 *     V_bf16:      [S, BT, D] BF16
 *     w_q_bf16:    [Q, D]     BF16
 *     w_norm_bf16: [D]        BF16 or NULL (NULL => unit scale 1.0f)
 *     out_bf16:    [Q, BT, D] BF16
 *     alpha_f32:   [Q, BT, S] FP32 or NULL (optional saved softmax weights)
 *     rstd_f32:    [S, BT]    FP32 or NULL (optional saved RMSNorm rstd)
 * --------------------------------------------------------------------------- */
int osai_block_attn_res_fwd(
    void* ctx_stream,
    const void* V_bf16,
    const void* w_q_bf16,
    const void* w_norm_bf16,
    void* out_bf16,
    float* alpha_f32,
    float* rstd_f32,
    int S,
    int Q,
    int BT,
    int D,
    float scale,
    float eps
);

/* Exact backward for BlockAttnRes / MultiQuery-BAR.
 *   - alpha_f32 and rstd_f32 may be NULL (recomputed on-the-fly if omitted).
 *   - dV_bf16 is overwritten when accum_dv == 0, or accumulated (+=) otherwise.
 *   - dw_q_f32 [Q, D] is accumulated via atomicAdd (NOT zeroed by kernel).
 *   - dw_norm_f32 [D] (if non-NULL and w_norm_bf16 != NULL) is accumulated via
 *     atomicAdd (NOT zeroed by kernel). Ignored when w_norm_bf16 == NULL.
 *   - dV_bf16 must not alias V_bf16 or dOut_bf16.
 */
int osai_block_attn_res_bwd(
    void* ctx_stream,
    const void* V_bf16,
    const void* w_q_bf16,
    const void* w_norm_bf16,
    const float* alpha_f32,
    const float* rstd_f32,
    const void* dOut_bf16,
    void* dV_bf16,
    float* dw_q_f32,
    float* dw_norm_f32,
    int S,
    int Q,
    int BT,
    int D,
    float scale,
    float eps,
    int accum_dv
);

/* ---------------------------------------------------------------------------
 * 2. Zero-Padding Fused 4-Tap Causal Depthwise ShortConv4
 *
 *   For each (b, t, c):
 *     res = add_residual ? X[b, t, c] : 0
 *     Y[b, t, c] = (bias[c] + res
 *                   + sum_{lag=0..3, t-lag>=0} W[c, lag] * X[b, t-lag, c])
 *                  / scale_div
 *
 *   Constraints: B >= 1, T >= 1, C >= 1, scale_div > 0.0f (finite).
 *   Contiguous layouts:
 *     X_bf16:    [B, T, C] BF16
 *     W_bf16:    [C, 4]    BF16 (lag 0, 1, 2, 3)
 *     bias_bf16: [C]       BF16 or NULL
 *     Y_bf16:    [B, T, C] BF16 (must not alias X_bf16)
 * --------------------------------------------------------------------------- */
int osai_shortconv4_fwd(
    void* ctx_stream,
    const void* X_bf16,
    const void* W_bf16,
    const void* bias_bf16,
    void* Y_bf16,
    int B,
    int T,
    int C,
    float scale_div,
    int add_residual
);

/* Exact backward for ShortConv4.
 *   - dX_bf16 [B, T, C] is overwritten (must not alias X_bf16 or dY_bf16).
 *   - dW_f32 [C, 4] is accumulated via atomicAdd (NOT zeroed by kernel).
 *   - dbias_f32 [C] (if non-NULL) is accumulated via atomicAdd (NOT zeroed).
 */
int osai_shortconv4_bwd(
    void* ctx_stream,
    const void* X_bf16,
    const void* W_bf16,
    const void* dY_bf16,
    void* dX_bf16,
    float* dW_f32,
    float* dbias_f32,
    int B,
    int T,
    int C,
    float scale_div,
    int add_residual
);

/* ---------------------------------------------------------------------------
 * 3. Multi-Order Deterministic Hash Engram Injection + Context-Gated Residual
 *
 *   Deterministic per-(b, t) hashes (exact Inkling-2-Grafted multipliers,
 *   zero cross-sequence leakage at t == 0 / t == 1):
 *     x0     = (uint64_t)tok_ids[b * T + t]
 *     x1     = (t >= 1) ? (uint64_t)tok_ids[b * T + t - 1] : 0
 *     x2     = (t >= 2) ? (uint64_t)tok_ids[b * T + t - 2] : 0
 *     h_bi   = ((x0 * 1000003ULL)    ^ (x1 * 9176ULL + 17ULL)) % n_buckets
 *     h_tri  = ((x0 * 1000003ULL)    ^ (x1 * 9176ULL) ^ (x2 * 1315423911ULL + 31ULL)) % n_buckets
 *     h_skip = ((x0 * 2654435761ULL) ^ (x2 * 2246822519ULL + 53ULL)) % n_buckets
 *
 *   Forward (FP32 accumulation, zero intermediate [B, T, 3, D] tensor):
 *     e   = (Table[h_bi] + Table[h_tri] + Table[h_skip]) * (1 / 3)
 *     g   = sigmoid(dot(rmsnorm(H, eps), rmsnorm(e, eps)) * alpha_scale)
 *     Out = H + (*gate_scale_dev) * g * e
 *
 *   Constraints: B >= 1, T >= 1, D >= 1, n_buckets >= 1,
 *                eps >= 0.0f (finite), alpha_scale finite.
 *   Contiguous layouts:
 *     tok_ids:        [B, T]         uint32_t
 *     H_bf16:         [B, T, D]      BF16
 *     Table_bf16:     [n_buckets, D] BF16
 *     gate_scale_dev: [1]            FP32 device scalar or NULL (NULL => 1.0f)
 *     Out_bf16:       [B, T, D]      BF16 (aliasing Out_bf16 == H_bf16 is safe)
 *     gate_f32:       [B, T]         FP32 or NULL (optional saved gate)
 * --------------------------------------------------------------------------- */
int osai_engram_gated_fwd(
    void* ctx_stream,
    const uint32_t* tok_ids,
    const void* H_bf16,
    const void* Table_bf16,
    const float* gate_scale_dev,
    void* Out_bf16,
    float* gate_f32,
    int B,
    int T,
    int D,
    uint32_t n_buckets,
    float alpha_scale,
    float eps
);

/* Exact backward for Engram gated injection.
 *   - gate_f32 [B, T] may be NULL (recomputed on-the-fly if omitted).
 *   - dH_bf16 [B, T, D] is overwritten (aliasing dH_bf16 == dOut_bf16 is safe).
 *   - dTable_f32 [n_buckets, D] is accumulated via atomicAdd (NOT zeroed).
 *   - d_gate_scale_f32 [1] (if non-NULL) is accumulated via atomicAdd (NOT zeroed).
 */
int osai_engram_gated_bwd(
    void* ctx_stream,
    const uint32_t* tok_ids,
    const void* H_bf16,
    const void* Table_bf16,
    const float* gate_scale_dev,
    const float* gate_f32,
    const void* dOut_bf16,
    void* dH_bf16,
    float* dTable_f32,
    float* d_gate_scale_f32,
    int B,
    int T,
    int D,
    uint32_t n_buckets,
    float alpha_scale,
    float eps
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_ARCH_H */
