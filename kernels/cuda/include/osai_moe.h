#ifndef OSAI_MOE_H
#define OSAI_MOE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller Native CUDA-Graph-Safe Sparse Top-K MoE Kernel Pack
 * (Targets sm_90a Hopper & sm_120a Blackwell)
 *
 * Standalone C ABI — zero coupling with OsaiCudaCtx / osai_kernels.h.
 *   - `ctx_stream`: cudaStream_t cast to void* (NULL selects default stream 0).
 *   - ZERO host synchronization (no cudaMemcpy D2H, no host waits) anywhere in
 *     forward or backward: entire routing + permute + grouped Tensor-Core GEMMs
 *     + scatter/combine + router backward capture cleanly into ONE static CUDA
 *     Graph even when expert_counts[0..E-1] change every step (including 0).
 *   - ZERO std::mutex / std::lock_guard.
 *
 * All functions return 0 on success, non-zero (negative validation code or
 * cudaError_t) on error.
 * =========================================================================== */

/* Exact 256-byte-aligned scratch size required for routing, permutation, and
 * full forward/backward intermediate MoE activations:
 *   topk_idx_i32[BT,K], topk_weights_f32[BT,K], d_topk_weights_f32[BT,K],
 *   expert_counts_i32[E], expert_offsets_i32[E+1],
 *   perm_tok_i32[BT*K], perm_slot_of_tk_i32[BT*K],
 *   X_perm_bf16[BT*K,D], GU_perm_bf16[BT*K,2*FF_exp], H_perm_bf16[BT*K,FF_exp],
 *   Y_perm_bf16[BT*K,D], dY_perm_bf16[BT*K,D], dH_perm_bf16[BT*K,FF_exp],
 *   dGU_perm_bf16[BT*K,2*FF_exp], dX_perm_bf16[BT*K,D].
 * Returns 0 on invalid arguments or size overflow.
 */
size_t osai_moe_scratch_bytes(int BT, int D, int FF_exp, int E, int top_k);

/* 1. Zero-Host-Sync Dynamic Aux-Loss-Free Top-K Routing & Token Permutation
 *
 * Semantics (exact DeepSeek-V3 / Model1):
 *   - use_sigmoid == 0: p = softmax(router_logits[t, :]), normalized over top-K
 *   - use_sigmoid == 1: p = sigmoid(router_logits[t, :]), normalized over top-K
 *   - Selection uses (p[e] + expert_bias[e]) when expert_bias_f32 != NULL,
 *     with deterministic lower-expert-index tie-breaking.
 *   - Combination weights use unbiased scores:
 *       topk_weights[t, k] = route_scale * p[e_k] / sum_{j in topk} p[e_j]
 *   - Constraints: BT >= 1, 1 <= E <= 128, 1 <= top_k <= 8, top_k <= E.
 *
 * Outputs (all device buffers in caller's static slab):
 *   topk_idx_i32        [BT, top_k]
 *   topk_weights_f32    [BT, top_k]
 *   expert_counts_i32   [E]          (exact counts per expert)
 *   expert_offsets_i32  [E + 1]      (exclusive prefix sum; offsets[E] = BT*K)
 *   perm_tok_i32        [BT * top_k] (perm_tok[slot] = token_idx)
 *   perm_slot_of_tk_i32 [BT * top_k] (perm_slot_of_tk[t*K + k] = slot)
 */
int osai_moe_router_topk_fwd(
    void* ctx_stream,
    const void* router_logits_bf16,
    const float* expert_bias_f32,
    int32_t* topk_idx_i32,
    float* topk_weights_f32,
    int32_t* expert_counts_i32,
    int32_t* expert_offsets_i32,
    int32_t* perm_tok_i32,
    int32_t* perm_slot_of_tk_i32,
    int BT,
    int E,
    int top_k,
    float route_scale,
    int use_sigmoid
);

/* 2. Vectorized (uint4) Token Gather: X[perm_tok[slot], :] -> X_perm[slot, :]
 *   X_bf16:      [BT, D]
 *   perm_tok_i32:[BT * top_k]
 *   X_perm_bf16: [BT * top_k, D]
 */
int osai_moe_gather_tokens(
    void* ctx_stream,
    const void* X_bf16,
    const int32_t* perm_tok_i32,
    void* X_perm_bf16,
    int BT,
    int D,
    int top_k
);

/* 3. Zero-Atomic Vectorized Scatter-Combine Forward:
 *   Y[t, :] = sum_{k=0}^{top_k-1} topk_weights[t, k] * Y_perm[perm_slot_of_tk[t*K + k], :]
 */
int osai_moe_scatter_combine_fwd(
    void* ctx_stream,
    const void* Y_perm_bf16,
    const float* topk_weights_f32,
    const int32_t* perm_slot_of_tk_i32,
    void* Y_bf16,
    int BT,
    int D,
    int top_k
);

/* 4. Zero-Atomic Vectorized Scatter-Combine Backward (single read of dY):
 *   dY_perm[slot, :]       = topk_weights[t, k] * dY[t, :]
 *   d_topk_weights[t, k]   = dot(dY[t, :], Y_perm[slot, :])
 *   where slot = perm_slot_of_tk[t*K + k].
 */
int osai_moe_scatter_combine_bwd(
    void* ctx_stream,
    const void* dY_bf16,
    const void* Y_perm_bf16,
    const float* topk_weights_f32,
    const int32_t* perm_slot_of_tk_i32,
    void* dY_perm_bf16,
    float* d_topk_weights_f32,
    int BT,
    int D,
    int top_k
);

/* 5. Exact Router Backward through top-K renormalization + softmax/sigmoid:
 *   Note: topk_idx_i32 entries within each token are assumed distinct.
 *   Unselected expert gradients are written as 0.0f.
 *   router_logits_bf16:   [BT, E]
 *   topk_idx_i32:         [BT, top_k]
 *   topk_weights_f32:     [BT, top_k]
 *   d_topk_weights_f32:   [BT, top_k]
 *   d_router_logits_bf16: [BT, E]
 */
int osai_moe_router_bwd(
    void* ctx_stream,
    const void* router_logits_bf16,
    const int32_t* topk_idx_i32,
    const float* topk_weights_f32,
    const float* d_topk_weights_f32,
    void* d_router_logits_bf16,
    int BT,
    int E,
    int top_k,
    float route_scale,
    int use_sigmoid
);

/* 6. Zero-Atomic Vectorized Token Gather Backward:
 *   dX[t, :] = sum_{k=0}^{top_k-1} dX_perm[perm_slot_of_tk[t*K + k], :]
 */
int osai_moe_gather_bwd(
    void* ctx_stream,
    const void* dX_perm_bf16,
    const int32_t* perm_slot_of_tk_i32,
    void* dX_bf16,
    int BT,
    int D,
    int top_k
);

/* 7. GPU-Dynamic Persistent PTX mma.sync.m16n8k16 Grouped BF16 GEMMs
 *    (Zero host sync; reads expert_offsets_i32[0..E] directly on device;
 *     handles arbitrary m_e >= 0 including m_e == 0 and odd tails.)
 *
 *    total_tokens == BT * top_k (static capacity upper bound on offsets[E]).
 *    Fast Tensor-Core path activates when N % 8 == 0, K % 8 == 0, and pointers
 *    are 16-byte aligned (exact zero-predicated interior path when N % 128 == 0
 *    and K % 128 == 0). Scalar FP32-accum fallback handles arbitrary sizes.
 */

/* Forward: Y_perm[off[e]:off[e+1], N] = X_perm[off[e]:off[e+1], K] @ W[e, N, K]^T */
int osai_moe_grouped_gemm_fwd(
    void* ctx_stream,
    const void* X_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* Y_perm_bf16,
    int E,
    int total_tokens,
    int N,
    int K
);

/* Backward dX: dX_perm[off[e]:off[e+1], K] = dY_perm[off[e]:off[e+1], N] @ W[e, N, K] */
int osai_moe_grouped_gemm_bwd_dx(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* dX_perm_bf16,
    int E,
    int total_tokens,
    int N,
    int K
);

/* Backward dW:
 *   dW[e, N, K] = dY_perm[off[e]:off[e+1], N]^T @ X_perm[off[e]:off[e+1], K]
 *                 + beta * dW[e, N, K]
 * When m_e == 0:
 *   - beta == 0.0f: cleanly writes 0.0f (never reads uninitialized/NaN dW)
 *   - beta == 1.0f: preserves dW[e] untouched
 *   - other beta:   scales dW[e] by beta
 */
int osai_moe_grouped_gemm_bwd_dw(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* X_perm_bf16,
    const int32_t* expert_offsets_i32,
    void* dW_bf16,
    int E,
    int total_tokens,
    int N,
    int K,
    float beta
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_MOE_H */
