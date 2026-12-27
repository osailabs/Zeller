#ifndef OSAI_FP4_H
#define OSAI_FP4_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller Native Blackwell (sm_120a/sm_100a) & Hopper (sm_90a) FP4 Engine
 *
 * Supports three FP4 E2M1 quantization formats:
 *   - OSAI_FP4_BLOCKFP4 : 1x32 exact FP32 per-block scales + packed E2M1
 *   - OSAI_FP4_MXFP4    : OCP MX v1.0, 1x32 UE8M0 power-of-2 scales + packed E2M1
 *                         (native Blackwell cuBLASLt VEC32_UE8M0)
 *   - OSAI_FP4_NVFP4    : NVIDIA NVFP4, 1x16 UE4M3 micro-scales + FP32 tensor scale
 *                         + packed E2M1 (native Blackwell cuBLASLt VEC16_UE4M3)
 *
 * Standalone C ABI — zero coupling with OsaiCudaCtx / osai_kernels.h.
 *   - `ctx_stream`:       cudaStream_t cast to void* (NULL selects default stream 0).
 *   - `lt_handle`:        cublasLtHandle_t cast to void* (required non-NULL for GEMMs).
 *   - `ws`, `ws_bytes`:   caller-owned cuBLASLt workspace.
 *   - `step_counter_dev`: optional device uint32_t pointer read on-device for
 *                         CUDA-Graph-safe Philox-4x32 stochastic rounding (NULL = 0).
 *
 * Return value: 0 on success, non-zero (negative validation code, cudaError_t,
 * or cublasStatus_t) on error.
 *
 * Packed E2M1 layout: 2 nibbles per byte (low nibble = even elem 2i,
 * high nibble = odd elem 2i+1). Representable magnitudes:
 *   {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} with sign bit at bit 3.
 *
 * Standalone quantize/dequantize scale layout (row-major, unswizzled):
 *   - scale_cols = (cols + block_size - 1) / block_size
 *     (block_size = 16 for NVFP4, 32 for MXFP4 and BlockFP4)
 *   - BlockFP4: float   [rows, scale_cols]
 *   - MXFP4:    uint8_t [rows, scale_cols] (UE8M0, value = 2^(e - 127))
 *   - NVFP4:    uint8_t [rows, scale_cols] (UE4M3, unsigned finite [0, 448])
 *               plus single FP32 global tensor scale written to *dst_tensor_scale_f32
 *               (required non-NULL for NVFP4; receives 1.0f for MXFP4/BlockFP4 if non-NULL).
 *
 * Inside osai_fp4_linear_*, native Blackwell MXFP4/NVFP4 paths write scales directly
 * into cuBLASLt's 128x4 swizzled tile layout:
 *   M_pad = round_up(rows, 128), K_sf_pad = round_up(scale_cols, 4),
 *   atom(r/128, c/4)[r%32][((r%128)/32)][c%4]  (512-byte atoms).
 *
 * Note on CUDA-Graph safety: zero malloc/new, zero host-to-device memcpy from
 * stack memory, SpinLock-protected 128-slot LRU cuBLASLt plan cache (no std::mutex).
 * =========================================================================== */

typedef enum OsaiFp4Format {
    OSAI_FP4_BLOCKFP4 = 0, /* 1x32 exact FP32 per-block scales + packed E2M1 nibbles */
    OSAI_FP4_MXFP4    = 1, /* OCP MX v1.0: 1x32 UE8M0 power-of-2 scales + packed E2M1 (Blackwell VEC32_UE8M0) */
    OSAI_FP4_NVFP4    = 2  /* NVIDIA NVFP4: 1x16 UE4M3 micro-scales + global FP32 tensor scale + packed E2M1 (Blackwell VEC16_UE4M3) */
} OsaiFp4Format;

enum OsaiFp4Flags {
    OSAI_FP4_FLAG_NONE            = 0,
    OSAI_FP4_FLAG_RHT             = 1 << 0, /* 16x16 Random Hadamard Transform along reduction K-dim before quant */
    OSAI_FP4_FLAG_SR_BWD          = 1 << 1, /* Philox-4x32 Stochastic Rounding on backward operands (dY/W/X in bwd) */
    OSAI_FP4_FLAG_SR_ALL          = 1 << 2, /* Philox-4x32 Stochastic Rounding on forward & backward */
    OSAI_FP4_FLAG_2D_WEIGHT_SCALE = 1 << 3, /* 2D block scaling on W (16x16 NVFP4, 32x32 MXFP4/BlockFP4) so W and W^T share identical quant */
    OSAI_FP4_FLAG_FORCE_EMULATE   = 1 << 4  /* Force Hopper/reference quant->dequant->GEMM path (for parity testing on Blackwell) */
};

/* Returns 1 if device_id supports native Blackwell FP4 Tensor Cores (sm_100+),
 * 0 otherwise (e.g., Hopper sm_90a or invalid device). Pass device_id < 0 to
 * query the currently active CUDA device.
 */
int osai_fp4_device_supports_native(int device_id);

/* Returns the exact single scratch slab size (bytes, 256B-aligned) sufficient
 * for all three GEMMs (fwd, bwd_dx, bwd_dw) across BOTH the native Blackwell
 * FP4 path and the emulated Hopper/reference BF16 path up to (max_M, max_N, max_K).
 * Returns 0 if any dimension is <= 0 or format is invalid.
 */
size_t osai_fp4_scratch_bytes(int max_M, int max_N, int max_K, OsaiFp4Format format);

/* Quantize row-major BF16 [rows, cols] into packed FP4 E2M1 [rows, cols/2]
 * plus unswizzled row-major per-block scales [rows, ceil(cols/block_size)].
 * Requires cols to be even. If OSAI_FP4_FLAG_RHT is set, cols must be a multiple of 16.
 * Either OSAI_FP4_FLAG_SR_ALL or OSAI_FP4_FLAG_SR_BWD enables Philox-4x32 SR.
 * For NVFP4, dst_tensor_scale_f32 must be non-NULL (device FP32 scalar pointer).
 */
int osai_fp4_quantize(
    void* ctx_stream,
    const void* src_bf16,
    void* dst_fp4_packed,
    void* dst_scales,
    float* dst_tensor_scale_f32,
    int rows,
    int cols,
    OsaiFp4Format format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
);

/* Dequantize packed FP4 E2M1 [rows, cols/2] + unswizzled per-block scales into
 * row-major BF16 [rows, cols]. If OSAI_FP4_FLAG_RHT was used during quantize,
 * passing OSAI_FP4_FLAG_RHT here applies the exact inverse RHT_16 (cols % 16 == 0).
 * For NVFP4, src_tensor_scale_f32 must be non-NULL (device FP32 scalar pointer).
 */
int osai_fp4_dequantize(
    void* ctx_stream,
    const void* src_fp4_packed,
    const void* src_scales,
    const float* src_tensor_scale_f32,
    void* dst_bf16,
    int rows,
    int cols,
    OsaiFp4Format format,
    uint32_t flags
);

/* Forward: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 I/O, FP32 accumulate).
 * 2D weight scaling applies to W only when OSAI_FP4_FLAG_2D_WEIGHT_SCALE is set.
 * SR applies when OSAI_FP4_FLAG_SR_ALL is set.
 */
int osai_fp4_linear_fwd(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* X_bf16,
    const void* W_bf16,
    void* Y_bf16,
    void* scratch,
    size_t scratch_bytes,
    OsaiFp4Format format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
);

/* Backward dX: dX[M, K] = dY[M, N] @ W[N, K] (BF16 I/O, FP32 accumulate).
 * 2D weight scaling applies to W only when OSAI_FP4_FLAG_2D_WEIGHT_SCALE is set.
 * SR applies when OSAI_FP4_FLAG_SR_ALL or OSAI_FP4_FLAG_SR_BWD is set.
 */
int osai_fp4_linear_bwd_dx(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    void* dX_bf16,
    void* scratch,
    size_t scratch_bytes,
    OsaiFp4Format format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
);

/* Backward dW: dW[N, K] = dY[M, N]^T @ X[M, K] + beta * dW[N, K] (BF16 I/O, FP32 accumulate).
 * SR applies when OSAI_FP4_FLAG_SR_ALL or OSAI_FP4_FLAG_SR_BWD is set.
 */
int osai_fp4_linear_bwd_dw(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* dY_bf16,
    const void* X_bf16,
    float beta,
    void* dW_bf16,
    void* scratch,
    size_t scratch_bytes,
    OsaiFp4Format format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
);

/* Destroy all cached cuBLASLt descriptors in the internal fixed-slot LRU cache.
 * Call only when no stream or CUDA Graph is concurrently invoking osai_fp4_linear_*.
 */
void osai_fp4_plan_cache_clear(void);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_FP4_H */
