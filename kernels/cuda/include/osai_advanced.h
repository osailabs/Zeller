#ifndef OSAI_ADVANCED_H
#define OSAI_ADVANCED_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller Advanced Native CUDA/PTX Kernel Pack (sm_90a Hopper & sm_120a Blackwell)
 *
 * Standalone C ABI — zero coupling with OsaiCudaCtx / osai_kernels.h.
 *   - `stream`:    cudaStream_t cast to void* (NULL selects default stream 0).
 *   - `lt_handle`: cublasLtHandle_t cast to void* (required non-NULL for NorMuon).
 *
 * All functions return 0 on success, non-zero (negative validation code,
 * cudaError_t, or cublasStatus_t) on error.
 * =========================================================================== */

/* Tensor-Core WMMA BF16 Causal GQA FlashAttention-2 (Forward & Backward).
 *
 * Tensor layouts (matching osai_kernels.h exactly):
 *   Q:       [B, H,   T, Dh] BF16
 *   K, V:    [B, Hkv, T, Dh] BF16
 *   O_bthd:  [B, T,   H, Dh] BF16
 *   dO_bthd: [B, T,   H, Dh] BF16
 *   lse:     [B, H,   T]     FP32
 *   dQ:      [B, H,   T, Dh] BF16
 *   dK, dV:  [B, Hkv, T, Dh] BF16
 *
 * Supports Dh == 64 and Dh == 128, arbitrary T >= 1, H % Hkv == 0.
 * Zero extra global scratchpad required (O(1) HBM per head).
 * Static shared memory strictly <= 48 KB per block on sm_90a and sm_120a.
 */
int osai_flash_attn_wmma_fwd(
    void* stream,
    const void* Q,
    const void* K,
    const void* V,
    void* O_bthd,
    float* lse,
    int B, int T, int H, int Hkv, int Dh
);

int osai_flash_attn_wmma_bwd(
    void* stream,
    const void* Q,
    const void* K,
    const void* V,
    const void* O_bthd,
    const float* lse,
    const void* dO_bthd,
    void* dQ,
    void* dK,
    void* dV,
    int B, int T, int H, int Hkv, int Dh
);

/* Extended backward pass with optional precomputed D = dot(O, dO) scratchpad.
 *
 * When `scratch_D_f32` is non-NULL (size >= B * H * T FP32 elements), `bwd_dq`
 * writes D[b, h, q] = dot(O[b, q, h], dO[b, q, h]) once in its prologue and
 * `bwd_dkdv` runs the fast O_bthd-free path (zero redundant O reads, zero
 * compute_sD_sLSE barrier, register-resident K/V for Dh=64 and no-split
 * BK=64/BQ=32 double-buffered half-register K/V for Dh=128).
 * Passing `scratch_D_f32 == NULL` is equivalent to `osai_flash_attn_wmma_bwd`.
 */
int osai_flash_attn_wmma_bwd_ex(
    void* stream,
    const void* Q,
    const void* K,
    const void* V,
    const void* O_bthd,
    const float* lse,
    const void* dO_bthd,
    void* dQ,
    void* dK,
    void* dV,
    int B, int T, int H, int Hkv, int Dh,
    float* scratch_D_f32
);

/* DeepSeek-V3 fine-grained 1x128 tile-wise FP8 E4M3 quantization & dequantization.
 *
 * Tensor layouts:
 *   src_bf16 / dst_bf16:         [M, K] BF16
 *   dst_fp8_e4m3 / src_fp8_e4m3: [M, K] FP8 E4M3 (1 byte/element)
 *   block_scales_f32:            [M, (K + 127) / 128] FP32
 *
 * Per 1x128 tile along K:
 *   scale = max(absmax(tile) / 448.0f, 1e-12f)
 *   q     = fp8_e4m3(clamp(x / scale, -448.0f, 448.0f))
 */
int osai_quant_fp8_block128(
    void* stream,
    const void* src_bf16,
    void* dst_fp8_e4m3,
    float* block_scales_f32,
    int M, int K
);

int osai_dequant_fp8_block128(
    void* stream,
    const void* src_fp8_e4m3,
    const float* block_scales_f32,
    void* dst_bf16,
    int M, int K
);

/* Native Zero-Python PolarExpress NorMuon Optimizer Step (BF16 weights + BF16
 * momentum, zero FP32 master weights, zero runtime cudaMalloc).
 *
 * Scratchpad sizing (let s = min(rows, cols); all buffers >= 16-byte aligned):
 *   scratch_x_bf16: >= (size_t)rows * (size_t)cols * sizeof(uint16_t) bytes
 *   scratch_a_bf16: >= (size_t)s * (size_t)s * sizeof(uint16_t) bytes
 *   scratch_b_bf16: >= (size_t)s * (size_t)s * sizeof(uint16_t) bytes
 *   lt_workspace:   caller-owned cuBLASLt workspace (may be NULL if bytes == 0)
 *
 * Note: scratch_a_bf16 is also reused internally for tiny FP32 scalar reductions
 * (Frobenius norm / nonzero row count) and as an [s, min(s, rem)] GEMM tile during
 * X = a * X + B @ X so no extra scratch buffer is needed.
 *
 * Requirements:
 *   rows >= 16, cols >= 16
 *   clip_scale_dev:   optional device FP32 scalar (NULL => 1.0f)
 *   step_counter_dev: optional device uint32_t scalar (NULL => 1u)
 *   ns_steps:         quintic Newton-Schulz steps (<= 0 defaults to 5)
 */
int osai_normuon_step(
    void* stream,
    void* lt_handle,
    void* lt_workspace,
    size_t lt_workspace_bytes,
    void* weight_bf16,
    const void* grad_bf16,
    void* momentum_bf16,
    void* scratch_x_bf16,
    void* scratch_a_bf16,
    void* scratch_b_bf16,
    const float* clip_scale_dev,
    const uint32_t* step_counter_dev,
    int rows,
    int cols,
    float lr,
    float momentum_beta,
    float wd,
    int ns_steps,
    uint32_t param_salt
);

/* Fused zero-tiling PolarExpress NorMuon step (3 pure Tensor-Core GEMMs per NS iter,
 * zero elementwise kernels in the NS loop, lock-free cuBLASLt LRU plan cache).
 * Requires `scratch_a_bf16` sized >= (size_t)rows * (size_t)cols * sizeof(uint16_t)
 * (ping-pongs with `scratch_x_bf16`), and `scratch_b_bf16` >= s*s*2 bytes (8-byte aligned).
 */
int osai_normuon_step_fast(
    void* stream,
    void* lt_handle,
    void* lt_workspace,
    size_t lt_workspace_bytes,
    void* weight_bf16,
    const void* grad_bf16,
    void* momentum_bf16,
    void* scratch_x_bf16,
    void* scratch_a_bf16,
    void* scratch_b_bf16,
    const float* clip_scale_dev,
    const uint32_t* step_counter_dev,
    int rows,
    int cols,
    float lr,
    float momentum_beta,
    float wd,
    int ns_steps,
    uint32_t param_salt
);

void osai_normuon_plan_cache_clear(void);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_ADVANCED_H */
