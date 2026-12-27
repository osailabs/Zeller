#ifndef OSAI_CCE_H
#define OSAI_CCE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller Chunked Cut-Cross-Entropy + Logit Softcap (CCE) CUDA Engine
 * (Targets sm_90a Hopper & sm_120a Blackwell)
 *
 * Eliminates the full [BT, V] BF16 logit slab (e.g. 2.0 GB - 6.5 GB) by
 * chunking along the token axis BT with chunk size C:
 *   1. logits_chunk[c_len, V] = H[c0:c0+c_len, D] @ W_head[V, D]^T
 *   2. Fused online-softmax CE (+ optional logit softcap), scaled by 1 / BT:
 *        - Training mode (dH != NULL || dW != NULL):
 *            overwrites logits_chunk in-place with dLogits_chunk and
 *            accumulates chunk loss into loss_out_f32.
 *        - Eval-only mode (dH == NULL && dW == NULL):
 *            single-pass read-only forward loss (zero dLogits writes and
 *            zero backward GEMMs).
 *   3. If dW != NULL:
 *        dW_head[V, D] = dLogits_chunk[c_len, V]^T @ H[c0:c0+c_len, D]
 *                        + (c0 == 0 ? 0.0f : 1.0f) * dW_head[V, D]
 *   4. If dH != NULL:
 *        dH[c0:c0+c_len, D] = dLogits_chunk[c_len, V] @ W_head[V, D]
 *      (Because dW runs before dH per chunk, dH_bf16 == H_bf16 in-place is safe!)
 *
 * Standalone C ABI — zero coupling with OsaiCudaCtx / osai_kernels.h.
 *   - `ctx_stream`: cudaStream_t cast to void* (NULL selects default stream 0).
 *   - `lt_handle`:  cublasLtHandle_t cast to void* (required non-NULL).
 *   - `ws`:         caller-owned cuBLASLt workspace (16-byte aligned recommended).
 *
 * All functions return 0 on success, non-zero (negative validation code,
 * cudaError_t, or cublasStatus_t) on error.
 *
 * CUDA Graph note:
 *   cuBLASLt plans are cached in an internal 128-slot LRU cache guarded by a
 *   lock-free atomic SpinLock (zero std::mutex). Run at least one eager warmup
 *   call for each (BT, D, V, chunk_tokens) shape before stream capture so
 *   steady-state capture performs zero heuristic lookups, zero descriptor
 *   creation, and zero allocations.
 * =========================================================================== */

/* Returns required scratch bytes for scratch_logits_bf16.
 *   chunk_tokens <= 0 => auto default: min(BT, 2048) if V <= 65536 else min(BT, 1024).
 *   Returns 0 if BT <= 0, V <= 0, or on size_t overflow.
 */
size_t osai_cce_scratch_bytes(int BT, int V, int chunk_tokens);

/* Fused chunked LM head forward + optional softcap + cross-entropy + backward.
 *   - softcap > 0.0f applies z = softcap * tanh(x / softcap); <= 0 disables it.
 *   - dH_bf16 == NULL && dW_head_bf16 == NULL runs single-pass eval-only loss.
 *   - loss_out_f32 is zeroed asynchronously once before the chunk loop.
 *   - scratch_logits_bf16 must hold at least osai_cce_scratch_bytes(BT, V, chunk_tokens).
 */
int osai_cce_fwd_bwd(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    const void* H_bf16,         /* [BT, D] */
    const void* W_head_bf16,    /* [V, D] */
    const uint32_t* targets,    /* [BT] */
    float* loss_out_f32,        /* [1] device scalar */
    void* dH_bf16,              /* [BT, D] or NULL for eval-only forward loss */
    void* dW_head_bf16,         /* [V, D] or NULL for eval-only forward loss */
    void* scratch_logits_bf16,  /* >= osai_cce_scratch_bytes(BT, V, chunk_tokens) */
    size_t scratch_bytes,
    int BT, int D, int V,
    float softcap,
    int chunk_tokens            /* <= 0 => auto */
);

/* Destroy all cached cuBLASLt descriptors in the internal 128-slot LRU cache.
 * Call only when no stream or CUDA Graph is concurrently invoking osai_cce_fwd_bwd.
 */
void osai_cce_plan_cache_clear(void);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_CCE_H */
