#ifndef OSAI_MOE_FP4_H
#define OSAI_MOE_FP4_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Format enum matching osai_fp4.h */
#define OSAI_MOE_FP4_MXFP4 1  /* OCP MX v1.0: 1x32 UE8M0 power-of-2 scales + packed E2M1 */
#define OSAI_MOE_FP4_NVFP4 2  /* NVIDIA FP4:  1x16 UE4M3 micro-scales + per-tensor FP32 scale + packed E2M1 */

/* Option flags bitmask matching osai_fp4.h */
#define OSAI_MOE_FP4_FLAG_NONE        0u
#define OSAI_MOE_FP4_FLAG_RHT         (1u << 0)  /* Register-resident 16x16 Random Hadamard Transform along K */
#define OSAI_MOE_FP4_FLAG_SR          (1u << 1)  /* Stateless Philox-4x32 Stochastic Rounding on E2M1 */
#define OSAI_MOE_FP4_FLAG_2D_WEIGHTS  (1u << 2)  /* Symmetric 16x16 (NVFP4) / 32x32 (MXFP4) weight scaling */

/* Required scratchpad bytes (256B-aligned, overflow-safe, 0 on invalid args) */
size_t osai_moe_fp4_scratch_bytes(int E, int total_tokens, int N, int K, int format);

/* Grouped FP4 MoE Forward:
 *   Y_perm[off[e]..off[e+1], N] = Q_fp4(X_perm[off[e]..off[e+1], K]) @ Q_fp4(W[e, N, K])^T
 * Zero host sync, CUDA-Graph safe, handles empty experts (m_e == 0) & arbitrary offsets! */
int osai_moe_grouped_gemm_fp4_fwd(
    void* ctx_stream,
    const void* X_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* Y_perm_bf16,
    void* fp4_scratch,
    size_t fp4_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K,
    int format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
);

/* Grouped FP4 MoE Backward dX:
 *   dX_perm[off[e]..off[e+1], K] = Q_fp4(dY_perm[off[e]..off[e+1], N]) @ Q_fp4(W[e, N, K])
 * Zero host sync, CUDA-Graph safe! */
int osai_moe_grouped_gemm_fp4_bwd_dx(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* dX_perm_bf16,
    void* fp4_scratch,
    size_t fp4_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K,
    int format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_MOE_FP4_H */
