#ifndef OSAI_FP8_FAST_H
#define OSAI_FP8_FAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller High-MFU Hopper (sm_90a) & Blackwell (sm_120a) 3-GEMM FP8 E4M3 Engine
 *
 * Standalone C ABI — zero coupling with OsaiCudaCtx / osai_kernels.h.
 *   - `ctx_stream`: cudaStream_t cast to void* (NULL selects default stream 0).
 *   - `lt_handle`:  cublasLtHandle_t cast to void* (required non-NULL).
 *   - `ws`:         caller-owned cuBLASLt workspace (16-byte aligned recommended).
 *
 * All functions return 0 on success, non-zero (negative validation code,
 * cudaError_t, or cublasStatus_t) on error.
 *
 * Delayed Scaling State (`OsaiFp8State`, 4 floats = 16 bytes in device slab):
 *   state[0] = inv_scale  (quantization factor used THIS step: q = clamp(x * inv_scale, -448, 448))
 *   state[1] = scale      (1.0 / inv_scale, passed directly to cuBLASLt A/B_SCALE_POINTER)
 *   state[2] = next_amax  (absmax accumulated during THIS step's single-pass quant kernel)
 *   state[3] = init_flag  (0.0f -> bootstrap exact amax on first call; >= 1.0f -> delayed scaling)
 *
 * Zero-init each OsaiFp8State in the device slab (cudaMemsetAsync to 0).
 * Dynamic single-step exact mode is selected per-operand when state == NULL
 * (requires ws != NULL && ws_bytes >= 256 for internal 32-byte scale scratch;
 * otherwise cleanly falls back to BF16).
 *
 * Minimum scratch buffer sizing (all 16-byte aligned, 1 byte/elem FP8 E4M3):
 *   osai_fp8_linear_fwd:    scratch_a_fp8 >= M * K,  scratch_b_fp8   >= N * K
 *   osai_fp8_linear_bwd_dx: scratch_dy_fp8 >= M * N, scratch_wt_fp8  >= K * N
 *   osai_fp8_linear_bwd_dw: scratch_dyt_fp8 >= N * M, scratch_xt_fp8 >= K * M
 *
 * Shared slab sizing for a Linear(in=K, out=N) with batch*seq=M:
 *   - One FP8 buffer >= max(M*K, M*N) bytes (reused as X, dY, dY^T)
 *   - One FP8 buffer >= max(N*K, M*K) bytes (reused as W, W^T, X^T)
 *   - One OsaiFp8State (16 bytes) per persistent tensor (X, W, dY, ...)
 *
 * Note: Heuristic lookup is cached internally per shape/mode so warmup runs
 * cublasLtMatmulAlgoGetHeuristic once and steady-state / CUDA Graph capture
 * performs zero descriptor creation, zero heuristics, and zero malloc.
 * =========================================================================== */

#define OSAI_FP8_STATE_BYTES 16

typedef struct OsaiFp8State {
    float inv_scale; /* [0] */
    float scale;     /* [1] */
    float next_amax; /* [2] */
    float init_flag; /* [3] */
} OsaiFp8State;

/* Single-pass vectorized BF16 -> FP8 E4M3 quantization (uint4 -> uint2 / 16-elem fast path).
 * If state->init_flag == 0.0f, bootstraps exact amax first.
 * Rolls next_amax -> inv_scale/scale ONLY when caller invokes osai_fp8_roll_state
 * (handled automatically inside osai_fp8_linear_* epilogues).
 */
int osai_fp8_quant_fast(
    void* ctx_stream,
    const void* src_bf16,
    void* dst_fp8,
    size_t n,
    OsaiFp8State* state
);

/* Single-pass coalesced 32x32 padded shared-memory transpose + FP8 E4M3 quantization.
 * Reads row-major [rows, cols] BF16 and writes row-major [cols, rows] FP8 E4M3.
 */
int osai_fp8_quant_transpose_fast(
    void* ctx_stream,
    const void* src_bf16,
    void* dst_fp8,
    int rows,
    int cols,
    OsaiFp8State* state
);

/* Forward: Y[M, N] = X[M, K] @ W[N, K]^T (FP8 E4M3 TN Tensor Cores, BF16 I/O) */
int osai_fp8_linear_fwd(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* X_bf16,
    const void* W_bf16,
    void* Y_bf16,
    void* scratch_a_fp8,
    void* scratch_b_fp8,
    OsaiFp8State* state_x,
    OsaiFp8State* state_w
);

/* Backward dX: dX[M, K] = dY[M, N] @ W[N, K] (FP8 E4M3 TN Tensor Cores, BF16 I/O) */
int osai_fp8_linear_bwd_dx(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    void* dX_bf16,
    void* scratch_dy_fp8,
    void* scratch_wt_fp8,
    OsaiFp8State* state_dy,
    OsaiFp8State* state_w
);

/* Backward dW: dW[N, K] = dY[M, N]^T @ X[M, K] + beta * dW[N, K] (FP8 E4M3 TN Tensor Cores, BF16 I/O) */
int osai_fp8_linear_bwd_dw(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* dY_bf16,
    const void* X_bf16,
    float beta,
    void* dW_bf16,
    void* scratch_dyt_fp8,
    void* scratch_xt_fp8,
    OsaiFp8State* state_dy,
    OsaiFp8State* state_x
);

/* Fused Backward Pair: computes BOTH dX and dW while reading dY_bf16 from HBM ONLY ONCE!
 *   dX[M, K] = dY[M, N] @ W[N, K]
 *   dW[N, K] = dY[M, N]^T @ X[M, K] + beta * dW[N, K]
 * Requires scratch_dy_fp8 >= M*N, scratch_dyt_fp8 >= N*M, scratch_b_fp8 >= max(N*K, K*M).
 */
int osai_fp8_linear_bwd_pair(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    const void* X_bf16,
    float beta,
    void* dX_bf16,
    void* dW_bf16,
    void* scratch_dy_fp8,
    void* scratch_dyt_fp8,
    void* scratch_b_fp8,
    OsaiFp8State* state_dy,
    OsaiFp8State* state_w,
    OsaiFp8State* state_x
);

/* Toggle skipping per-call bootstrap amax kernels during steady-state CUDA Graph capture
 * (call with 1 ONLY after at least one eager warmup step has initialized all OsaiFp8State structs).
 */
void osai_fp8_set_skip_bootstrap(int skip);

/* Destroy all cached cuBLASLt descriptors in the internal fixed-slot LRU cache.
 * Optional; call only when no stream/graph is concurrently invoking osai_fp8_linear_*.
 */
void osai_fp8_plan_cache_clear(void);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_FP8_FAST_H */
