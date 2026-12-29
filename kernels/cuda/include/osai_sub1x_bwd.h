#ifndef OSAI_SUB1X_BWD_H
#define OSAI_SUB1X_BWD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Activation modes */
#define OSAI_SUB1X_ACT_SWIGLU 0
#define OSAI_SUB1X_ACT_RELU2  1

/* Backward precision modes */
#define OSAI_SUB1X_BWD_DEFAULT  0
#define OSAI_SUB1X_BWD_BF16     1
#define OSAI_SUB1X_BWD_FP8      2
#define OSAI_SUB1X_BWD_NVFP4_SR 3

/* GPU-predicated Family K dispatch modes */
#define OSAI_SUB1X_MODE_CSR         0
#define OSAI_SUB1X_MODE_CSC         1
#define OSAI_SUB1X_MODE_DENSE_NVFP4 2
#define OSAI_SUB1X_MODE_DENSE_BF16  3
#define OSAI_SUB1X_MODE_DENSE_FP8   4

typedef struct OsaiSub1xStats {
    uint64_t total_calls;
    uint64_t csr_hits;
    uint64_t csc_hits;
    uint64_t dense_hits;
    uint64_t nnz_sum;
    uint64_t elem_sum;
} OsaiSub1xStats;

/* Clear the lock-free SpinLock cuBLASLt VEC16_UE4M3 plan cache. */
void osai_sub1x_plan_cache_clear(void);

/* Required byte size for reusable Sub-1x scratch slab (zero runtime cudaMalloc).
 * Covers max dense NVFP4 dual buffers, control scalars, and sparse w2t/dw2t buffers. */
size_t osai_sub1x_scratch_bytes(int max_m, int max_n, int max_k);

/* Required byte size for per-layer Family K metadata (row_mask + col_mask + counters). */
size_t osai_sub1x_layer_state_bytes(int max_m, int f_dim);

/* Fused 1-pass ReLU^2 forward: h = relu(z)^2, writes row-major uint32 bitmask [M, F/32]
 * with per-token threshold h > alpha_tok * max_j(h_{t,j}) and GPU nnz count (ZERO host sync).
 * `nnz_out_u64` is reset inside this call via cudaMemsetAsync or caller zero. */
int osai_sub1x_relu2_fwd_rowmask(
    void* stream,
    const void* z_bf16,
    void* h_bf16,
    uint32_t* row_mask_u32,
    unsigned long long* nnz_out_u64,
    int M,
    int F,
    float alpha_tok
);

/* Plain ReLU^2 forward (no bitmask) for non-sub1x relu2 runs. */
int osai_sub1x_relu2_fwd(
    void* stream,
    const void* z_bf16,
    void* h_bf16,
    size_t n_elems
);

/* Plain ReLU^2 backward from saved h: dz = 2 * sqrt(max(h, 0)) * dh. */
int osai_sub1x_relu2_bwd_from_h(
    void* stream,
    const void* h_bf16,
    const void* dh_bf16,
    void* dz_bf16,
    size_t n_elems
);

/* Device-side mode selector (100% CUDA-Graph-safe, zero host sync):
 *   is_dense_layer != 0 -> dense_mode
 *   nnz / (M*F) <= csr_thr (default 0.012) -> MODE_CSR
 *   nnz / (M*F) <= csc_thr (default 0.025) -> MODE_CSC
 *   else -> dense_mode
 * Updates *mode_i32_out and increments stats_u64[6] on device if non-null. */
int osai_sub1x_select_mode(
    void* stream,
    const unsigned long long* nnz_u64,
    uint64_t total_elems,
    int is_dense_layer,
    float csr_thr,
    float csc_thr,
    int dense_mode,
    int32_t* mode_i32_out,
    unsigned long long* stats_u64
);

/* Family K full ReLU^2 MLP backward (dX, dW1, dW2) with GPU-predicated dispatch:
 *   - MODE_CSR: row-parallel, 0 dX atomics, BF16x2 atomics for dW1/dW2t
 *   - MODE_CSC: 32x32 register bitmask transpose + BLOCK_W=8 channel-parallel, BF16x2 atomics
 *   - MODE_DENSE_NVFP4: fused dh@w2 in NVFP4-SR + fused 2*sqrt(h)*dh dual NVFP4-SR + dx/dw1
 *   - MODE_DENSE_BF16: exact cuBLASLt BF16 fallback
 * Note: w1 is [F, D], w2 is [D, F]. Output dw1 is [F, D] BF16, dw2 is [D, F] BF16.
 * `beta_dw` is 0.0 on first visit, 1.0 on accumulation visit (looped layers). */
int osai_sub1x_family_k_mlp_bwd(
    void* stream,
    void* lt_handle,
    void* lt_ws,
    size_t lt_ws_bytes,
    const void* x_bf16,
    const void* w1_bf16,
    const void* w2_bf16,
    const void* h_bf16,
    const void* dy_bf16,
    uint32_t* row_mask_u32,
    uint32_t* col_mask_u32,
    const int32_t* mode_i32,
    void* dx_bf16,
    void* dw1_bf16,
    void* dw2_bf16,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int D,
    int F,
    float beta_dw,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev,
    int use_sr
);

/* Blackwell sm_120a native NVFP4-SR (VEC16_UE4M3) dense linear backward pair:
 *   dX[M, K] = dY[M, N] @ W[N, K]
 *   dW[N, K] = dY_s[M_s, N]^T @ X_s[M_s, K] * (M / M_s) + beta * dW
 * Supports zero-copy strided dW when `dw_stride` is 1, 2, or 3:
 *   - dX is ALWAYS exact full batch M
 *   - When dw_stride > 1 and N <= K (square/small e.g. wo), dW runs in BF16 (strided Stride*K)
 *   - When dw_stride > 1 and N > K (e.g. wqkv), dW runs in NVFP4-SR with zero contiguous copy!
 *   - When dw_stride == 1 and beta == 0 or 1, uses fused 64x64 dual quant on dY. */
int osai_sub1x_nvfp4_bwd_pair(
    void* stream,
    void* lt_handle,
    void* lt_ws,
    size_t lt_ws_bytes,
    int M,
    int N,
    int K,
    const void* dY_bf16,
    const void* W_bf16,
    const void* X_bf16,
    float beta_dw,
    void* dX_bf16,
    void* dW_bf16,
    void* scratch,
    size_t scratch_bytes,
    int dw_stride,
    int use_sr,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
);

/* Copy GPU stats_u64[6] into OsaiSub1xStats (outside CUDA Graph capture only). */
int osai_sub1x_read_stats(
    void* stream,
    const unsigned long long* stats_u64,
    OsaiSub1xStats* out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_SUB1X_BWD_H */
