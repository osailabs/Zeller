#include "osai_fp8_fast.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

static_assert(sizeof(OsaiFp8State) == OSAI_FP8_STATE_BYTES, "OsaiFp8State must be exactly 16 bytes");

namespace {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kMinAmax = 1e-12f;
constexpr size_t kDynamicTailReserveBytes = 256u;
constexpr int kMaxGridBlocks = 1024;
constexpr int kPlanCacheSlots = 128;

std::atomic<int> g_skip_bootstrap{0};

#define OSAI_FP8_CUDA_CHECK(expr)                                                     \
    do {                                                                              \
        cudaError_t _err = (expr);                                                    \
        if (_err != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[OSAI-FP8] %s failed: %s (%s:%d)\n",                \
                         #expr, cudaGetErrorString(_err), __FILE__, __LINE__);        \
            return (int)_err;                                                         \
        }                                                                             \
    } while (0)

__host__ __device__ __forceinline__ size_t min_sz(size_t a, size_t b) {
    return (a < b) ? a : b;
}

__host__ __device__ __forceinline__ int min_i(int a, int b) {
    return (a < b) ? a : b;
}

__host__ __device__ __forceinline__ int max_i(int a, int b) {
    return (a > b) ? a : b;
}

__host__ __device__ __forceinline__ bool is_aligned(const void* p, size_t align) {
    return (((uintptr_t)p) & (align - 1u)) == 0u;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

/* Lock-free global-cache-checked atomicMax for non-negative IEEE-754 floats. */
__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
    if (val > 0.0f) {
        int cur = __ldcg(reinterpret_cast<const int*>(addr));
        if (val > __int_as_float(cur)) {
            atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
        }
    }
}

/* Reduce a thread-local max across a block (up to 8 warps = 256 threads) and atomicMax. */
template <int MAX_WARPS>
__device__ __forceinline__ void block_reduce_amax_atomic(float local_max, float* out_amax) {
    if (!out_amax) return;
    local_max = warp_reduce_max(local_max);
    __shared__ float s_warp_max[MAX_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp_max[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
        const int n_warps = blockDim.x >> 5;
        float v = (lane < n_warps) ? s_warp_max[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            atomic_max_nonneg_f32(out_amax, v);
        }
    }
}

__device__ __forceinline__ uint32_t cvt_bf16x4_to_fp8x4(uint32_t lo_bf162, uint32_t hi_bf162, float inv_scale, float& amax) {
    __nv_bfloat162 b0, b1;
    std::memcpy(&b0, &lo_bf162, sizeof(b0));
    std::memcpy(&b1, &hi_bf162, sizeof(b1));
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);

    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));

    f0.x *= inv_scale;
    f0.y *= inv_scale;
    f1.x *= inv_scale;
    f1.y *= inv_scale;

    const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)p0 | ((uint32_t)p1 << 16);
}

__device__ __forceinline__ float max_abs_bf16x4(uint32_t lo_bf162, uint32_t hi_bf162, float amax) {
    __nv_bfloat162 b0, b1;
    std::memcpy(&b0, &lo_bf162, sizeof(b0));
    std::memcpy(&b1, &hi_bf162, sizeof(b1));
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    return amax;
}

__device__ __forceinline__ float compute_absmax_bf16_slice(
    const __nv_bfloat16* __restrict__ src,
    size_t n,
    int local_bid,
    int local_grid
) {
    float local_max = 0.0f;
    const size_t tid = (size_t)local_bid * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)local_grid * blockDim.x;

    if (is_aligned(src, 16u)) {
        const size_t n_vec = n >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n_vec; i += stride) {
            const uint4 v = src_v[i];
            local_max = max_abs_bf16x4(v.x, v.y, local_max);
            local_max = max_abs_bf16x4(v.z, v.w, local_max);
        }
        const size_t tail_start = n_vec << 3;
        for (size_t i = tail_start + tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    }
    return local_max;
}

/* Single-operand vectorized quantization: 16x BF16 -> 16x FP8 (2x LDG.128 + 1x STG.128),
 * falling back to 8x BF16 (uint4 -> uint2) or scalar tail if unaligned/odd. */
__device__ __forceinline__ float quant_bf16_to_fp8_slice(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t n,
    float inv_scale,
    int local_bid,
    int local_grid
) {
    float local_max = 0.0f;
    const size_t tid = (size_t)local_bid * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)local_grid * blockDim.x;

    if (is_aligned(src, 16u) && is_aligned(dst, 16u) && ((n & 15u) == 0u)) {
        const size_t n16 = n >> 4;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint4* dst_v = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < n16; i += stride) {
            const uint4 s0 = src_v[i * 2u + 0u];
            const uint4 s1 = src_v[i * 2u + 1u];
            uint4 o;
            o.x = cvt_bf16x4_to_fp8x4(s0.x, s0.y, inv_scale, local_max);
            o.y = cvt_bf16x4_to_fp8x4(s0.z, s0.w, inv_scale, local_max);
            o.z = cvt_bf16x4_to_fp8x4(s1.x, s1.y, inv_scale, local_max);
            o.w = cvt_bf16x4_to_fp8x4(s1.z, s1.w, inv_scale, local_max);
            dst_v[i] = o;
        }
    } else if (is_aligned(src, 16u) && is_aligned(dst, 8u)) {
        const size_t n8 = n >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint2* dst_v = reinterpret_cast<uint2*>(dst);
        for (size_t i = tid; i < n8; i += stride) {
            const uint4 s = src_v[i];
            uint2 o;
            o.x = cvt_bf16x4_to_fp8x4(s.x, s.y, inv_scale, local_max);
            o.y = cvt_bf16x4_to_fp8x4(s.z, s.w, inv_scale, local_max);
            dst_v[i] = o;
        }
        const size_t tail_start = n8 << 3;
        for (size_t i = tail_start + tid; i < n; i += stride) {
            const float v = __bfloat162float(src[i]);
            local_max = fmaxf(local_max, fabsf(v));
            const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v * inv_scale, __NV_SATFINITE, __NV_E4M3);
            dst[i] = q;
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            const float v = __bfloat162float(src[i]);
            local_max = fmaxf(local_max, fabsf(v));
            const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v * inv_scale, __NV_SATFINITE, __NV_E4M3);
            dst[i] = q;
        }
    }
    return local_max;
}

/* Coalesced 32x32 padded shared-memory transpose + FP8 E4M3 quantization.
 * smem[32][36] (4-byte-word stride 9, coprime to 32 banks) eliminates bank conflicts on
 * transposed 4-byte writes and keeps rows aligned for uint32_t STS/LDS.
 * Requires blockDim.x == 128. */
__device__ __forceinline__ float quant_transpose_32x32_slice(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    int R,
    int C,
    float inv_scale,
    int local_bid,
    int local_grid,
    uint8_t (&smem)[32][36]
) {
    const int tid = threadIdx.x;
    const int r_l = tid >> 2;         /* 0..31 */
    const int c_l = (tid & 3) << 3;   /* 0, 8, 16, 24 */
    const int out_c_l = (tid & 7) << 2; /* 0, 4, ..., 28 */
    const int out_r_base = tid >> 3;  /* 0..15 */

    const int tiles_r = (R + 31) >> 5;
    const int tiles_c = (C + 31) >> 5;
    const int64_t total_tiles = (int64_t)tiles_r * (int64_t)tiles_c;

    const bool fast_src = is_aligned(src, 16u) && ((C & 7) == 0);
    const bool fast_dst = is_aligned(dst, 4u) && ((R & 3) == 0);

    float local_max = 0.0f;
    for (int64_t t = local_bid; t < total_tiles; t += local_grid) {
        const int tr = (int)(t / tiles_c);
        const int tc = (int)(t - (int64_t)tr * tiles_c);
        const int tile_r = tr << 5;
        const int tile_c = tc << 5;
        const bool full_tile = (tile_r + 32 <= R) && (tile_c + 32 <= C);

        const int gr = tile_r + r_l;
        const int gc = tile_c + c_l;
        if (full_tile && fast_src) {
            const uint4 v = *reinterpret_cast<const uint4*>(src + (size_t)gr * (size_t)C + (size_t)gc);
            const uint32_t w0 = cvt_bf16x4_to_fp8x4(v.x, v.y, inv_scale, local_max);
            const uint32_t w1 = cvt_bf16x4_to_fp8x4(v.z, v.w, inv_scale, local_max);
            *reinterpret_cast<uint32_t*>(&smem[r_l][c_l]) = w0;
            *reinterpret_cast<uint32_t*>(&smem[r_l][c_l + 4]) = w1;
        } else if (gr < R && gc + 8 <= C && fast_src) {
            const uint4 v = *reinterpret_cast<const uint4*>(src + (size_t)gr * (size_t)C + (size_t)gc);
            const uint32_t w0 = cvt_bf16x4_to_fp8x4(v.x, v.y, inv_scale, local_max);
            const uint32_t w1 = cvt_bf16x4_to_fp8x4(v.z, v.w, inv_scale, local_max);
            *reinterpret_cast<uint32_t*>(&smem[r_l][c_l]) = w0;
            *reinterpret_cast<uint32_t*>(&smem[r_l][c_l + 4]) = w1;
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint8_t q = 0u;
                if (gr < R && (gc + k) < C) {
                    const float fv = __bfloat162float(src[(size_t)gr * (size_t)C + (size_t)(gc + k)]);
                    local_max = fmaxf(local_max, fabsf(fv));
                    q = __nv_cvt_float_to_fp8(fv * inv_scale, __NV_SATFINITE, __NV_E4M3);
                }
                smem[r_l][c_l + k] = q;
            }
        }

        __syncthreads();

        const int ocol = tile_r + out_c_l;
        if (full_tile && fast_dst) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int out_r_l = out_r_base + pass * 16;
                const int orow = tile_c + out_r_l;
                const uint32_t packed =
                    ((uint32_t)smem[out_c_l + 0][out_r_l]) |
                    ((uint32_t)smem[out_c_l + 1][out_r_l] << 8) |
                    ((uint32_t)smem[out_c_l + 2][out_r_l] << 16) |
                    ((uint32_t)smem[out_c_l + 3][out_r_l] << 24);
                *reinterpret_cast<uint32_t*>(dst + (size_t)orow * (size_t)R + (size_t)ocol) = packed;
            }
        } else {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int out_r_l = out_r_base + pass * 16;
                const int orow = tile_c + out_r_l;
                if (orow < C) {
                    if (ocol + 4 <= R && fast_dst) {
                        const uint32_t packed =
                            ((uint32_t)smem[out_c_l + 0][out_r_l]) |
                            ((uint32_t)smem[out_c_l + 1][out_r_l] << 8) |
                            ((uint32_t)smem[out_c_l + 2][out_r_l] << 16) |
                            ((uint32_t)smem[out_c_l + 3][out_r_l] << 24);
                        *reinterpret_cast<uint32_t*>(dst + (size_t)orow * (size_t)R + (size_t)ocol) = packed;
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            if (ocol + k < R) {
                                dst[(size_t)orow * (size_t)R + (size_t)(ocol + k)] = smem[out_c_l + k][out_r_l];
                            }
                        }
                    }
                }
            }
        }

        __syncthreads();
    }
    return local_max;
}

/* ---------------------------------------------------------------------------
 * Kernels: Bootstrap, Roll, Quant, Transpose-Quant, and Fused Pairs
 * --------------------------------------------------------------------------- */

/* Computes exact absmax for state->init_flag == 0.0f.
 * On steady-state delayed steps (init_flag >= 1.0f), every block exits on line 1. */
__global__ void __launch_bounds__(256) k_fp8_bootstrap_amax_single(
    const __nv_bfloat16* __restrict__ src,
    size_t n,
    OsaiFp8State* state
) {
    if (state->init_flag != 0.0f) return;
    const float local_max = compute_absmax_bf16_slice(src, n, blockIdx.x, gridDim.x);
    block_reduce_amax_atomic<8>(local_max, &state->next_amax);
}

__global__ void __launch_bounds__(256) k_fp8_bootstrap_amax_pair(
    const __nv_bfloat16* __restrict__ src_a,
    size_t n_a,
    OsaiFp8State* state_a,
    int blocks_a,
    const __nv_bfloat16* __restrict__ src_b,
    size_t n_b,
    OsaiFp8State* state_b
) {
    if (blockIdx.x < blocks_a) {
        if (state_a->init_flag != 0.0f) return;
        const float local_max = compute_absmax_bf16_slice(src_a, n_a, blockIdx.x, blocks_a);
        block_reduce_amax_atomic<8>(local_max, &state_a->next_amax);
    } else {
        if (state_b->init_flag != 0.0f) return;
        const int local_bid = blockIdx.x - blocks_a;
        const int local_grid = gridDim.x - blocks_a;
        const float local_max = compute_absmax_bf16_slice(src_b, n_b, local_bid, local_grid);
        block_reduce_amax_atomic<8>(local_max, &state_b->next_amax);
    }
}

__device__ __forceinline__ void roll_state_in_place(OsaiFp8State* s) {
    const float amax = fmaxf(s->next_amax, kMinAmax);
    s->inv_scale = __fdiv_rn(kFp8E4M3Max, amax);
    s->scale = __fdiv_rn(amax, kFp8E4M3Max);
    s->next_amax = 0.0f;
    s->init_flag = 1.0f;
}

__global__ void __launch_bounds__(32) k_fp8_bootstrap_finalize_single(OsaiFp8State* state) {
    if (threadIdx.x == 0 && state->init_flag == 0.0f) {
        roll_state_in_place(state);
    }
}

__global__ void __launch_bounds__(32) k_fp8_bootstrap_finalize_pair(
    OsaiFp8State* state_a,
    OsaiFp8State* state_b
) {
    if (threadIdx.x == 0 && state_a->init_flag == 0.0f) {
        roll_state_in_place(state_a);
    } else if (threadIdx.x == 1 && state_b != state_a && state_b->init_flag == 0.0f) {
        roll_state_in_place(state_b);
    }
}

__global__ void __launch_bounds__(32) k_fp8_roll_pair_state(
    OsaiFp8State* state_a,
    int roll_a,
    OsaiFp8State* state_b,
    int roll_b
) {
    if (threadIdx.x == 0 && roll_a) {
        roll_state_in_place(state_a);
    } else if (threadIdx.x == 1 && roll_b && state_b != state_a) {
        roll_state_in_place(state_b);
    }
}

__global__ void __launch_bounds__(32) k_fp8_roll_triple_state(
    OsaiFp8State* state_a,
    OsaiFp8State* state_b,
    OsaiFp8State* state_c
) {
    if (threadIdx.x == 0 && state_a) {
        roll_state_in_place(state_a);
    } else if (threadIdx.x == 1 && state_b && state_b != state_a) {
        roll_state_in_place(state_b);
    } else if (threadIdx.x == 2 && state_c && state_c != state_a && state_c != state_b) {
        roll_state_in_place(state_c);
    }
}

__global__ void __launch_bounds__(256) k_fp8_quant_fast(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t n,
    OsaiFp8State* state,
    int record_amax
) {
    const float inv_scale = state->inv_scale;
    const float local_max = quant_bf16_to_fp8_slice(src, dst, n, inv_scale, blockIdx.x, gridDim.x);
    if (record_amax) {
        block_reduce_amax_atomic<8>(local_max, &state->next_amax);
    }
}

__global__ void __launch_bounds__(256) k_fp8_quant_pair_fast(
    const __nv_bfloat16* __restrict__ src_a,
    uint8_t* __restrict__ dst_a,
    size_t n_a,
    OsaiFp8State* state_a,
    int record_a,
    int blocks_a,
    const __nv_bfloat16* __restrict__ src_b,
    uint8_t* __restrict__ dst_b,
    size_t n_b,
    OsaiFp8State* state_b,
    int record_b
) {
    if (blockIdx.x < blocks_a) {
        const float inv_scale = state_a->inv_scale;
        const float local_max = quant_bf16_to_fp8_slice(src_a, dst_a, n_a, inv_scale, blockIdx.x, blocks_a);
        if (record_a) {
            block_reduce_amax_atomic<8>(local_max, &state_a->next_amax);
        }
    } else {
        const int local_bid = blockIdx.x - blocks_a;
        const int local_grid = gridDim.x - blocks_a;
        const float inv_scale = state_b->inv_scale;
        const float local_max = quant_bf16_to_fp8_slice(src_b, dst_b, n_b, inv_scale, local_bid, local_grid);
        if (record_b) {
            block_reduce_amax_atomic<8>(local_max, &state_b->next_amax);
        }
    }
}

/* Fast 64x64 diagonal-swizzled transpose + FP8 E4M3 quantization (single-tile CTA,
 * zero integer division/modulo, 128B coalesced BF16 reads, 64B coalesced uint2 FP8 writes,
 * single __syncthreads(), smem[64][68] stride 17 words = zero bank conflicts).
 * Used whenever (R & 63) == 0 && (C & 63) == 0 && grid <= 65535 and pointers are aligned. */
__global__ void __launch_bounds__(256) k_fp8_quant_transpose_64x64_diag(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    int R,
    int C,
    OsaiFp8State* state,
    int record_amax
) {
    __shared__ __align__(16) uint8_t smem[64][68];
    __shared__ float s_warp_max[8];
    const int tid = threadIdx.x;
    const float inv_scale = state->inv_scale;

    int tr, tc;
    if (gridDim.x >= gridDim.y) {
        tr = (int)blockIdx.x + (int)blockIdx.y;
        if (tr >= (int)gridDim.x) tr -= (int)gridDim.x;
        tc = (int)blockIdx.y;
    } else {
        tc = (int)blockIdx.x + (int)blockIdx.y;
        if (tc >= (int)gridDim.y) tc -= (int)gridDim.y;
        tr = (int)blockIdx.x;
    }
    const int r0 = tr << 6;
    const int c0 = tc << 6;
    const int r_base = tid >> 3;        /* 0..31 */
    const int c_l = (tid & 7) << 3;     /* 0, 8, ..., 56 */
    const int out_c_l = (tid & 7) << 3; /* 0, 8, ..., 56 */
    const int out_r_base = tid >> 3;    /* 0..31 */

    float local_max = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int rl = r_base + p * 32;
        const uint4 v = *reinterpret_cast<const uint4*>(
            src + (size_t)(r0 + rl) * (size_t)C + (size_t)(c0 + c_l)
        );
        const uint32_t w0 = cvt_bf16x4_to_fp8x4(v.x, v.y, inv_scale, local_max);
        const uint32_t w1 = cvt_bf16x4_to_fp8x4(v.z, v.w, inv_scale, local_max);
        *reinterpret_cast<uint32_t*>(&smem[rl][c_l]) = w0;
        *reinterpret_cast<uint32_t*>(&smem[rl][c_l + 4]) = w1;
    }

    if (record_amax) {
        local_max = warp_reduce_max(local_max);
        if ((tid & 31) == 0) {
            s_warp_max[tid >> 5] = local_max;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int orl = out_r_base + p * 32;
        uint2 pk;
        pk.x =
            ((uint32_t)smem[out_c_l + 0][orl]) |
            ((uint32_t)smem[out_c_l + 1][orl] << 8) |
            ((uint32_t)smem[out_c_l + 2][orl] << 16) |
            ((uint32_t)smem[out_c_l + 3][orl] << 24);
        pk.y =
            ((uint32_t)smem[out_c_l + 4][orl]) |
            ((uint32_t)smem[out_c_l + 5][orl] << 8) |
            ((uint32_t)smem[out_c_l + 6][orl] << 16) |
            ((uint32_t)smem[out_c_l + 7][orl] << 24);
        *reinterpret_cast<uint2*>(
            dst + (size_t)(c0 + orl) * (size_t)R + (size_t)(r0 + out_c_l)
        ) = pk;
    }

    if (record_amax && (tid >> 5) == 0) {
        float v = (tid < 8) ? s_warp_max[tid] : 0.0f;
        v = warp_reduce_max(v);
        if (tid == 0) {
            atomic_max_nonneg_f32(&state->next_amax, v);
        }
    }
}

/* Single-read dual-output 64x64 diagonal-swizzled quantizer:
 * Reads src[R, C] BF16 ONCE from HBM and writes BOTH:
 *   dst_row[R, C] FP8 (row-major, for bwd_dx)
 *   dst_tr[C, R]  FP8 (transposed, for bwd_dw)
 * Eliminates the entire k_fp8_quant_fast pass for dY!
 */
__global__ void __launch_bounds__(256) k_fp8_quant_and_transpose_64x64_diag(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_row,
    uint8_t* __restrict__ dst_tr,
    int R,
    int C,
    OsaiFp8State* state,
    int record_amax
) {
    __shared__ __align__(16) uint8_t smem[64][68];
    __shared__ float s_warp_max[8];
    const int tid = threadIdx.x;
    const float inv_scale = state->inv_scale;

    int tr, tc;
    if (gridDim.x >= gridDim.y) {
        tr = (int)blockIdx.x + (int)blockIdx.y;
        if (tr >= (int)gridDim.x) tr -= (int)gridDim.x;
        tc = (int)blockIdx.y;
    } else {
        tc = (int)blockIdx.x + (int)blockIdx.y;
        if (tc >= (int)gridDim.y) tc -= (int)gridDim.y;
        tr = (int)blockIdx.x;
    }
    const int r0 = tr << 6;
    const int c0 = tc << 6;
    const int r_base = tid >> 3;        /* 0..31 */
    const int c_l = (tid & 7) << 3;     /* 0, 8, ..., 56 */
    const int out_c_l = (tid & 7) << 3; /* 0, 8, ..., 56 */
    const int out_r_base = tid >> 3;    /* 0..31 */

    float local_max = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int rl = r_base + p * 32;
        const size_t row_off = (size_t)(r0 + rl) * (size_t)C + (size_t)(c0 + c_l);
        const uint4 v = *reinterpret_cast<const uint4*>(src + row_off);
        const uint32_t w0 = cvt_bf16x4_to_fp8x4(v.x, v.y, inv_scale, local_max);
        const uint32_t w1 = cvt_bf16x4_to_fp8x4(v.z, v.w, inv_scale, local_max);
        *reinterpret_cast<uint32_t*>(&smem[rl][c_l]) = w0;
        *reinterpret_cast<uint32_t*>(&smem[rl][c_l + 4]) = w1;
        *reinterpret_cast<uint2*>(dst_row + row_off) = make_uint2(w0, w1);
    }

    if (record_amax) {
        local_max = warp_reduce_max(local_max);
        if ((tid & 31) == 0) {
            s_warp_max[tid >> 5] = local_max;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int orl = out_r_base + p * 32;
        uint2 pk;
        pk.x =
            ((uint32_t)smem[out_c_l + 0][orl]) |
            ((uint32_t)smem[out_c_l + 1][orl] << 8) |
            ((uint32_t)smem[out_c_l + 2][orl] << 16) |
            ((uint32_t)smem[out_c_l + 3][orl] << 24);
        pk.y =
            ((uint32_t)smem[out_c_l + 4][orl]) |
            ((uint32_t)smem[out_c_l + 5][orl] << 8) |
            ((uint32_t)smem[out_c_l + 6][orl] << 16) |
            ((uint32_t)smem[out_c_l + 7][orl] << 24);
        *reinterpret_cast<uint2*>(
            dst_tr + (size_t)(c0 + orl) * (size_t)R + (size_t)(r0 + out_c_l)
        ) = pk;
    }

    if (record_amax && (tid >> 5) == 0) {
        float v = (tid < 8) ? s_warp_max[tid] : 0.0f;
        v = warp_reduce_max(v);
        if (tid == 0) {
            atomic_max_nonneg_f32(&state->next_amax, v);
        }
    }
}

__global__ void __launch_bounds__(128) k_fp8_quant_transpose_fast(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    int R,
    int C,
    OsaiFp8State* state,
    int record_amax
) {
    __shared__ __align__(16) uint8_t smem[32][36];
    const float inv_scale = state->inv_scale;
    const float local_max = quant_transpose_32x32_slice(
        src, dst, R, C, inv_scale, blockIdx.x, gridDim.x, smem
    );
    if (record_amax) {
        block_reduce_amax_atomic<4>(local_max, &state->next_amax);
    }
}

__global__ void __launch_bounds__(128) k_fp8_quant_transpose_pair_fast(
    const __nv_bfloat16* __restrict__ src_a,
    uint8_t* __restrict__ dst_a,
    int R_a,
    int C_a,
    OsaiFp8State* state_a,
    int record_a,
    int blocks_a,
    const __nv_bfloat16* __restrict__ src_b,
    uint8_t* __restrict__ dst_b,
    int R_b,
    int C_b,
    OsaiFp8State* state_b,
    int record_b
) {
    __shared__ __align__(16) uint8_t smem[32][36];
    if (blockIdx.x < blocks_a) {
        const float inv_scale = state_a->inv_scale;
        const float local_max = quant_transpose_32x32_slice(
            src_a, dst_a, R_a, C_a, inv_scale, blockIdx.x, blocks_a, smem
        );
        if (record_a) {
            block_reduce_amax_atomic<4>(local_max, &state_a->next_amax);
        }
    } else {
        const int local_bid = blockIdx.x - blocks_a;
        const int local_grid = gridDim.x - blocks_a;
        const float inv_scale = state_b->inv_scale;
        const float local_max = quant_transpose_32x32_slice(
            src_b, dst_b, R_b, C_b, inv_scale, local_bid, local_grid, smem
        );
        if (record_b) {
            block_reduce_amax_atomic<4>(local_max, &state_b->next_amax);
        }
    }
}

/* ---------------------------------------------------------------------------
 * Grid Sizing Helpers
 * --------------------------------------------------------------------------- */
int grid_for_linear_elems(size_t n) {
    if (n == 0) return 1;
    const size_t n16 = (n + 15u) >> 4;
    const size_t needed = (n16 + 255u) >> 8;
    const size_t clamped = min_sz(needed, (size_t)kMaxGridBlocks);
    return (clamped > 0) ? (int)clamped : 1;
}

int grid_for_transpose_tiles(int R, int C) {
    const int64_t tr = (R + 31) >> 5;
    const int64_t tc = (C + 31) >> 5;
    const int64_t total = tr * tc;
    if (total <= 0) return 1;
    return (int)((total < kMaxGridBlocks) ? total : kMaxGridBlocks);
}

void split_blocks_proportional(size_t work_a, size_t work_b, int max_total, int* out_a, int* out_b) {
    const int ideal_a = max_i(1, (int)min_sz((work_a + 4095u) >> 12, (size_t)max_total));
    const int ideal_b = max_i(1, (int)min_sz((work_b + 4095u) >> 12, (size_t)max_total));
    const int sum_ideal = ideal_a + ideal_b;
    if (sum_ideal <= max_total) {
        *out_a = ideal_a;
        *out_b = ideal_b;
        return;
    }
    const double total_w = (double)work_a + (double)work_b;
    const double frac_a = (total_w > 0.0) ? ((double)work_a / total_w) : 0.5;
    int ba = (int)(frac_a * (double)max_total + 0.5);
    ba = max_i(1, min_i(max_total - 1, ba));
    *out_a = ba;
    *out_b = max_total - ba;
}

void split_transpose_blocks(int R_a, int C_a, int R_b, int C_b, int* out_a, int* out_b) {
    const size_t tiles_a = (size_t)((R_a + 31) >> 5) * (size_t)((C_a + 31) >> 5);
    const size_t tiles_b = (size_t)((R_b + 31) >> 5) * (size_t)((C_b + 31) >> 5);
    const size_t total = tiles_a + tiles_b;
    if (total <= (size_t)kMaxGridBlocks) {
        *out_a = max_i(1, (int)tiles_a);
        *out_b = max_i(1, (int)tiles_b);
        return;
    }
    const double frac_a = (double)tiles_a / (double)total;
    int ba = (int)(frac_a * (double)kMaxGridBlocks + 0.5);
    ba = max_i(1, min_i(kMaxGridBlocks - 1, ba));
    *out_a = ba;
    *out_b = kMaxGridBlocks - ba;
}

/* ---------------------------------------------------------------------------
 * Fixed-Slot LRU cuBLASLt Plan Cache (Zero Heuristic Calls in Hot Loop!)
 * --------------------------------------------------------------------------- */
struct Fp8PlanKey {
    int device_id;
    int m_lt;
    int n_lt;
    int k_lt;
    int beta_nz;
    int is_bf16;
    int ta_cm;
    int tb_cm;
    size_t ws_bytes;

    bool operator==(const Fp8PlanKey& o) const {
        return device_id == o.device_id &&
               m_lt == o.m_lt &&
               n_lt == o.n_lt &&
               k_lt == o.k_lt &&
               beta_nz == o.beta_nz &&
               is_bf16 == o.is_bf16 &&
               ta_cm == o.ta_cm &&
               tb_cm == o.tb_cm &&
               ws_bytes == o.ws_bytes;
    }
};

struct Fp8PlanEntry {
    int valid;
    int supported;
    uint64_t last_use;
    Fp8PlanKey key;
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc;
    cublasLtMatrixLayout_t b_desc;
    cublasLtMatrixLayout_t c_desc;
    cublasLtMatmulAlgo_t algo;
    int has_algo;
};

struct SpinLock {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
    void lock() noexcept {
        while (flag.test_and_set(std::memory_order_acquire)) {}
    }
    void unlock() noexcept {
        flag.clear(std::memory_order_release);
    }
};

struct SpinLockGuard {
    SpinLock& mu;
    explicit SpinLockGuard(SpinLock& m) noexcept : mu(m) { mu.lock(); }
    ~SpinLockGuard() noexcept { mu.unlock(); }
};

struct Fp8PlanCache {
    SpinLock mu;
    uint64_t clock_tick;
    Fp8PlanEntry slots[kPlanCacheSlots];
};

Fp8PlanCache& get_plan_cache() {
    static Fp8PlanCache cache{};
    return cache;
}

void destroy_plan_entry(Fp8PlanEntry& e) {
    if (!e.valid) return;
    if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
    if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
    if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
    if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
    std::memset(&e, 0, sizeof(e));
}

int build_plan_entry(cublasLtHandle_t lt_handle, const Fp8PlanKey& key, Fp8PlanEntry& out) {
    std::memset(&out, 0, sizeof(out));
    out.key = key;
    out.valid = 1;
    out.supported = 0;

    cublasStatus_t st = cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        out.op_desc = nullptr;
        return (int)st;
    }

    const cublasOperation_t op_a = key.ta_cm ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = key.tb_cm ? CUBLAS_OP_T : CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return (int)st;
    }

    const cudaDataType_t ab_type = key.is_bf16 ? CUDA_R_16BF : CUDA_R_8F_E4M3;
    const int64_t rows_a = key.ta_cm ? (int64_t)key.k_lt : (int64_t)key.m_lt;
    const int64_t cols_a = key.ta_cm ? (int64_t)key.m_lt : (int64_t)key.k_lt;
    const int64_t rows_b = key.tb_cm ? (int64_t)key.n_lt : (int64_t)key.k_lt;
    const int64_t cols_b = key.tb_cm ? (int64_t)key.k_lt : (int64_t)key.n_lt;

    if (!key.is_bf16) {
        const int8_t fast_accum = 1;
        cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
    }

    st = cublasLtMatrixLayoutCreate(&out.a_desc, ab_type, rows_a, cols_a, rows_a);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&out.b_desc, ab_type, rows_b, cols_b, rows_b);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&out.c_desc, CUDA_R_16BF, (int64_t)key.m_lt, (int64_t)key.n_lt, (int64_t)key.m_lt);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return (int)st;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    st = cublasLtMatmulPreferenceCreate(&pref);
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return (int)st;
    }
    st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &key.ws_bytes, sizeof(key.ws_bytes)
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        destroy_plan_entry(out);
        return (int)st;
    }

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(
        lt_handle, out.op_desc, out.a_desc, out.b_desc, out.c_desc, out.c_desc,
        pref, 1, &heur, &returned
    );
    cublasLtMatmulPreferenceDestroy(pref);

    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        out.algo = heur.algo;
        out.has_algo = 1;
        out.supported = 1;
        return 0;
    }

    if (!key.is_bf16) {
        /* Cache negative FP8 result so unsupported shapes jump straight to BF16. */
        out.supported = 0;
        out.has_algo = 0;
        return 0;
    }

    destroy_plan_entry(out);
    return (int)((st != CUBLAS_STATUS_SUCCESS) ? st : CUBLAS_STATUS_NOT_SUPPORTED);
}

Fp8PlanEntry* lookup_or_create_plan(cublasLtHandle_t lt_handle, Fp8PlanCache& cache, const Fp8PlanKey& key, int* out_err) {
    int free_idx = -1;
    int lru_idx = 0;
    uint64_t lru_tick = UINT64_MAX;
    for (int i = 0; i < kPlanCacheSlots; ++i) {
        Fp8PlanEntry& e = cache.slots[i];
        if (e.valid && e.key == key) {
            e.last_use = ++cache.clock_tick;
            if (out_err) *out_err = 0;
            return &e;
        }
        if (!e.valid && free_idx < 0) {
            free_idx = i;
        }
        if (e.valid && e.last_use < lru_tick) {
            lru_tick = e.last_use;
            lru_idx = i;
        }
    }

    const int slot_idx = (free_idx >= 0) ? free_idx : lru_idx;
    if (cache.slots[slot_idx].valid) {
        destroy_plan_entry(cache.slots[slot_idx]);
    }

    const int rc = build_plan_entry(lt_handle, key, cache.slots[slot_idx]);
    if (rc != 0) {
        if (out_err) *out_err = rc;
        return nullptr;
    }
    cache.slots[slot_idx].last_use = ++cache.clock_tick;
    if (out_err) *out_err = 0;
    return &cache.slots[slot_idx];
}

int run_cached_bf16_gemm(
    cudaStream_t stream,
    cublasLtHandle_t lt_handle,
    void* ws,
    size_t ws_bytes,
    int m_lt,
    int n_lt,
    int k_lt,
    int ta_cm,
    int tb_cm,
    const void* a_lt,
    const void* b_lt,
    float alpha,
    float beta,
    void* c_lt
) {
    int device_id = 0;
    cudaGetDevice(&device_id);

    const Fp8PlanKey key{
        device_id, m_lt, n_lt, k_lt, (beta != 0.0f) ? 1 : 0, 1, ta_cm, tb_cm, ws_bytes
    };

    Fp8PlanCache& cache = get_plan_cache();
    SpinLockGuard lock(cache.mu);
    int rc = 0;
    Fp8PlanEntry* e = lookup_or_create_plan(lt_handle, cache, key, &rc);
    if (!e || !e->supported) {
        return (rc != 0) ? rc : (int)CUBLAS_STATUS_NOT_SUPPORTED;
    }
    const cublasStatus_t st = cublasLtMatmul(
        lt_handle, e->op_desc, &alpha,
        a_lt, e->a_desc,
        b_lt, e->b_desc,
        &beta,
        c_lt, e->c_desc,
        c_lt, e->c_desc,
        e->has_algo ? &e->algo : nullptr,
        ws, ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[OSAI-FP8] BF16 fallback GEMM failed st=%d m=%d n=%d k=%d ta=%d tb=%d\n",
                     (int)st, m_lt, n_lt, k_lt, ta_cm, tb_cm);
    }
    return (int)st;
}

/* Attempt cached FP8 E4M3 TN GEMM. Returns 0 on launch success, >0/neg on unsupported so caller falls back. */
int run_cached_fp8_tn_gemm(
    cudaStream_t stream,
    cublasLtHandle_t lt_handle,
    void* ws,
    size_t ws_bytes,
    int m_lt,
    int n_lt,
    int k_lt,
    const void* a_fp8_lt,
    const void* b_fp8_lt,
    const float* scale_a_dev,
    const float* scale_b_dev,
    float alpha,
    float beta,
    void* c_bf16_lt
) {
    int device_id = 0;
    cudaGetDevice(&device_id);

    const Fp8PlanKey key{
        device_id, m_lt, n_lt, k_lt, (beta != 0.0f) ? 1 : 0, 0, 1, 0, ws_bytes
    };

    Fp8PlanCache& cache = get_plan_cache();
    SpinLockGuard lock(cache.mu);
    int rc = 0;
    Fp8PlanEntry* e = lookup_or_create_plan(lt_handle, cache, key, &rc);
    if (!e || !e->supported) {
        return (int)CUBLAS_STATUS_NOT_SUPPORTED;
    }

    cublasStatus_t st = cublasLtMatmulDescSetAttribute(
        e->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_dev, sizeof(scale_a_dev)
    );
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulDescSetAttribute(
            e->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_dev, sizeof(scale_b_dev)
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        e->supported = 0;
        return (int)st;
    }

    st = cublasLtMatmul(
        lt_handle, e->op_desc, &alpha,
        a_fp8_lt, e->a_desc,
        b_fp8_lt, e->b_desc,
        &beta,
        c_bf16_lt, e->c_desc,
        c_bf16_lt, e->c_desc,
        e->has_algo ? &e->algo : nullptr,
        ws, ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        e->supported = 0;
        return (int)st;
    }
    return 0;
}

bool resolve_operand_states(
    cudaStream_t stream,
    void* ws,
    size_t ws_bytes,
    OsaiFp8State* req_a,
    OsaiFp8State* req_b,
    OsaiFp8State** out_a,
    OsaiFp8State** out_b,
    int* out_dyn_a,
    int* out_dyn_b,
    size_t* out_lt_ws_bytes
) {
    const int dyn_a = (req_a == nullptr) ? 1 : 0;
    const int dyn_b = (req_b == nullptr) ? 1 : 0;
    *out_dyn_a = dyn_a;
    *out_dyn_b = dyn_b;

    if (!dyn_a && !dyn_b) {
        *out_a = req_a;
        *out_b = req_b;
        *out_lt_ws_bytes = ws_bytes;
        return true;
    }

    if (!ws || ws_bytes < kDynamicTailReserveBytes) {
        return false;
    }

    const size_t usable_ws = (ws_bytes - kDynamicTailReserveBytes) & ~(kDynamicTailReserveBytes - 1u);
    auto* tail_states = reinterpret_cast<OsaiFp8State*>(static_cast<uint8_t*>(ws) + usable_ws);
    if (cudaMemsetAsync(tail_states, 0, 2u * sizeof(OsaiFp8State), stream) != cudaSuccess) {
        return false;
    }
    *out_a = dyn_a ? &tail_states[0] : req_a;
    *out_b = dyn_b ? &tail_states[1] : req_b;
    *out_lt_ws_bytes = usable_ws;
    return true;
}

bool can_use_fp8(
    int M, int N, int K,
    const void* a_bf16,
    const void* b_bf16,
    const void* c_bf16,
    const void* scratch_a_fp8,
    const void* scratch_b_fp8
) {
    if ((M & 15) != 0 || (N & 15) != 0 || (K & 15) != 0) return false;
    if (!scratch_a_fp8 || !scratch_b_fp8) return false;
    if (!is_aligned(a_bf16, 16u) || !is_aligned(b_bf16, 16u) || !is_aligned(c_bf16, 16u)) return false;
    if (!is_aligned(scratch_a_fp8, 16u) || !is_aligned(scratch_b_fp8, 16u)) return false;
    return true;
}

int launch_bootstrap_pair(
    cudaStream_t stream,
    const __nv_bfloat16* a_bf16,
    size_t n_a,
    OsaiFp8State* st_a,
    const __nv_bfloat16* b_bf16,
    size_t n_b,
    OsaiFp8State* st_b,
    int force_bootstrap = 0
) {
    if (!force_bootstrap && g_skip_bootstrap.load(std::memory_order_relaxed) != 0) {
        return 0;
    }
    int blocks_a = 1;
    int blocks_b = 1;
    split_blocks_proportional(n_a, n_b, kMaxGridBlocks, &blocks_a, &blocks_b);
    k_fp8_bootstrap_amax_pair<<<blocks_a + blocks_b, 256, 0, stream>>>(
        a_bf16, n_a, st_a, blocks_a, b_bf16, n_b, st_b
    );
    OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    k_fp8_bootstrap_finalize_pair<<<1, 32, 0, stream>>>(st_a, st_b);
    OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    return 0;
}

bool can_use_transpose_64x64(int R, int C, const void* src, const void* dst) {
    if (R <= 0 || C <= 0) return false;
    if ((R & 63) != 0 || (C & 63) != 0) return false;
    if ((R >> 6) > 65535 || (C >> 6) > 65535) return false;
    return is_aligned(src, 16u) && is_aligned(dst, 8u);
}

int launch_quant_transpose(
    cudaStream_t stream,
    const __nv_bfloat16* src,
    uint8_t* dst,
    int R,
    int C,
    OsaiFp8State* state,
    int record_amax
) {
    if (can_use_transpose_64x64(R, C, src, dst)) {
        dim3 grid((unsigned int)(R >> 6), (unsigned int)(C >> 6));
        k_fp8_quant_transpose_64x64_diag<<<grid, 256, 0, stream>>>(
            src, dst, R, C, state, record_amax
        );
        OSAI_FP8_CUDA_CHECK(cudaGetLastError());
        return 0;
    }
    const int tr_blocks = grid_for_transpose_tiles(R, C);
    k_fp8_quant_transpose_fast<<<tr_blocks, 128, 0, stream>>>(
        src, dst, R, C, state, record_amax
    );
    OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int launch_roll_pair_if_needed(
    cudaStream_t stream,
    OsaiFp8State* st_a,
    int dyn_a,
    OsaiFp8State* st_b,
    int dyn_b
) {
    const int roll_a = dyn_a ? 0 : 1;
    const int roll_b = dyn_b ? 0 : 1;
    if (roll_a || roll_b) {
        k_fp8_roll_pair_state<<<1, 32, 0, stream>>>(st_a, roll_a, st_b, roll_b);
        OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

} /* anonymous namespace */

extern "C" int osai_fp8_quant_fast(
    void* ctx_stream,
    const void* src_bf16,
    void* dst_fp8,
    size_t n,
    OsaiFp8State* state
) {
    if (!src_bf16 || !dst_fp8 || !state) return -1;
    if (n == 0) return 0;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int blocks = grid_for_linear_elems(n);

    k_fp8_bootstrap_amax_single<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), n, state
    );
    OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    k_fp8_bootstrap_finalize_single<<<1, 32, 0, stream>>>(state);
    OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    k_fp8_quant_fast<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<uint8_t*>(dst_fp8),
        n, state, 1
    );
    OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_fp8_quant_transpose_fast(
    void* ctx_stream,
    const void* src_bf16,
    void* dst_fp8,
    int rows,
    int cols,
    OsaiFp8State* state
) {
    if (!src_bf16 || !dst_fp8 || !state || rows < 0 || cols < 0) return -1;
    if (rows == 0 || cols == 0) return 0;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const size_t n = (size_t)rows * (size_t)cols;
    const int boot_blocks = grid_for_linear_elems(n);

    k_fp8_bootstrap_amax_single<<<boot_blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), n, state
    );
    OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    k_fp8_bootstrap_finalize_single<<<1, 32, 0, stream>>>(state);
    OSAI_FP8_CUDA_CHECK(cudaGetLastError());
    return launch_quant_transpose(
        stream,
        static_cast<const __nv_bfloat16*>(src_bf16),
        static_cast<uint8_t*>(dst_fp8),
        rows, cols, state, 1
    );
}

/* Y[M, N] = X[M, K] @ W[N, K]^T
 * col-major: Y_cm[N, M] = W_cm^T[N, K] @ X_cm[K, M] (TN layout)
 *   lt operand A = W_fp8 [K, N] (OP_T), scale = state_w->scale
 *   lt operand B = X_fp8 [K, M] (OP_N), scale = state_x->scale
 */
extern "C" int osai_fp8_linear_fwd(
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
) {
    if (!lt_handle || !X_bf16 || !W_bf16 || !Y_bf16 || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    OsaiFp8State* st_x = nullptr;
    OsaiFp8State* st_w = nullptr;
    int dyn_x = 0;
    int dyn_w = 0;
    size_t lt_ws_bytes = ws_bytes;

    const bool fp8_ok =
        can_use_fp8(M, N, K, X_bf16, W_bf16, Y_bf16, scratch_a_fp8, scratch_b_fp8) &&
        resolve_operand_states(stream, ws, ws_bytes, state_x, state_w, &st_x, &st_w, &dyn_x, &dyn_w, &lt_ws_bytes);

    if (fp8_ok) {
        const size_t n_x = (size_t)M * (size_t)K;
        const size_t n_w = (size_t)N * (size_t)K;

        if (launch_bootstrap_pair(
                stream,
                static_cast<const __nv_bfloat16*>(X_bf16), n_x, st_x,
                static_cast<const __nv_bfloat16*>(W_bf16), n_w, st_w,
                dyn_x || dyn_w) != 0) {
            return -2;
        }

        int blocks_x = 1;
        int blocks_w = 1;
        split_blocks_proportional(n_x, n_w, kMaxGridBlocks, &blocks_x, &blocks_w);
        k_fp8_quant_pair_fast<<<blocks_x + blocks_w, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), static_cast<uint8_t*>(scratch_a_fp8), n_x, st_x, !dyn_x, blocks_x,
            static_cast<const __nv_bfloat16*>(W_bf16), static_cast<uint8_t*>(scratch_b_fp8), n_w, st_w, !dyn_w
        );
        OSAI_FP8_CUDA_CHECK(cudaGetLastError());

        const int rc = run_cached_fp8_tn_gemm(
            stream, lt, ws, lt_ws_bytes,
            N, M, K,
            scratch_b_fp8, scratch_a_fp8,
            &st_w->scale, &st_x->scale,
            1.0f, 0.0f, Y_bf16
        );
        if (rc == 0) {
            return launch_roll_pair_if_needed(stream, st_x, dyn_x, st_w, dyn_w);
        }
        /* Roll still not applied; fall through to BF16 GEMM cleanly. */
    }

    return run_cached_bf16_gemm(
        stream, lt, ws, ws_bytes,
        N, M, K,
        1, 0,
        W_bf16, X_bf16,
        1.0f, 0.0f, Y_bf16
    );
}

/* dX[M, K] = dY[M, N] @ W[N, K]
 * col-major: dX_cm[K, M] = (W^T)_cm^T[K, N] @ dY_cm[N, M] (TN layout)
 *   lt operand A = W^T_fp8 [N, K] (OP_T), scale = state_w->scale
 *   lt operand B = dY_fp8  [N, M] (OP_N), scale = state_dy->scale
 */
extern "C" int osai_fp8_linear_bwd_dx(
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
) {
    if (!lt_handle || !dY_bf16 || !W_bf16 || !dX_bf16 || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    OsaiFp8State* st_dy = nullptr;
    OsaiFp8State* st_w = nullptr;
    int dyn_dy = 0;
    int dyn_w = 0;
    size_t lt_ws_bytes = ws_bytes;

    const bool fp8_ok =
        can_use_fp8(M, N, K, dY_bf16, W_bf16, dX_bf16, scratch_dy_fp8, scratch_wt_fp8) &&
        resolve_operand_states(stream, ws, ws_bytes, state_dy, state_w, &st_dy, &st_w, &dyn_dy, &dyn_w, &lt_ws_bytes);

    if (fp8_ok) {
        const size_t n_dy = (size_t)M * (size_t)N;
        const size_t n_w = (size_t)N * (size_t)K;

        if (launch_bootstrap_pair(
                stream,
                static_cast<const __nv_bfloat16*>(dY_bf16), n_dy, st_dy,
                static_cast<const __nv_bfloat16*>(W_bf16), n_w, st_w,
                dyn_dy || dyn_w) != 0) {
            return -2;
        }

        const int blocks_dy = grid_for_linear_elems(n_dy);
        k_fp8_quant_fast<<<blocks_dy, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dY_bf16),
            static_cast<uint8_t*>(scratch_dy_fp8),
            n_dy, st_dy, !dyn_dy
        );
        OSAI_FP8_CUDA_CHECK(cudaGetLastError());

        if (launch_quant_transpose(
                stream,
                static_cast<const __nv_bfloat16*>(W_bf16),
                static_cast<uint8_t*>(scratch_wt_fp8),
                N, K, st_w, !dyn_w) != 0) {
            return -2;
        }

        const int rc = run_cached_fp8_tn_gemm(
            stream, lt, ws, lt_ws_bytes,
            K, M, N,
            scratch_wt_fp8, scratch_dy_fp8,
            &st_w->scale, &st_dy->scale,
            1.0f, 0.0f, dX_bf16
        );
        if (rc == 0) {
            return launch_roll_pair_if_needed(stream, st_dy, dyn_dy, st_w, dyn_w);
        }
    }

    return run_cached_bf16_gemm(
        stream, lt, ws, ws_bytes,
        K, M, N,
        0, 0,
        W_bf16, dY_bf16,
        1.0f, 0.0f, dX_bf16
    );
}

/* dW[N, K] = dY[M, N]^T @ X[M, K] + beta * dW[N, K]
 * col-major: dW_cm[K, N] = (X^T)_cm^T[K, M] @ (dY^T)_cm[M, N] (TN layout)
 *   lt operand A = X^T_fp8  [M, K] (OP_T), scale = state_x->scale
 *   lt operand B = dY^T_fp8 [M, N] (OP_N), scale = state_dy->scale
 */
extern "C" int osai_fp8_linear_bwd_dw(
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
) {
    if (!lt_handle || !dY_bf16 || !X_bf16 || !dW_bf16 || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    OsaiFp8State* st_dy = nullptr;
    OsaiFp8State* st_x = nullptr;
    int dyn_dy = 0;
    int dyn_x = 0;
    size_t lt_ws_bytes = ws_bytes;

    const bool fp8_ok =
        can_use_fp8(M, N, K, dY_bf16, X_bf16, dW_bf16, scratch_dyt_fp8, scratch_xt_fp8) &&
        resolve_operand_states(stream, ws, ws_bytes, state_dy, state_x, &st_dy, &st_x, &dyn_dy, &dyn_x, &lt_ws_bytes);

    if (fp8_ok) {
        const size_t n_dy = (size_t)M * (size_t)N;
        const size_t n_x = (size_t)M * (size_t)K;

        if (launch_bootstrap_pair(
                stream,
                static_cast<const __nv_bfloat16*>(dY_bf16), n_dy, st_dy,
                static_cast<const __nv_bfloat16*>(X_bf16), n_x, st_x,
                dyn_dy || dyn_x) != 0) {
            return -2;
        }

        if (can_use_transpose_64x64(M, N, dY_bf16, scratch_dyt_fp8) &&
            can_use_transpose_64x64(M, K, X_bf16, scratch_xt_fp8)) {
            if (launch_quant_transpose(
                    stream,
                    static_cast<const __nv_bfloat16*>(dY_bf16),
                    static_cast<uint8_t*>(scratch_dyt_fp8),
                    M, N, st_dy, !dyn_dy) != 0 ||
                launch_quant_transpose(
                    stream,
                    static_cast<const __nv_bfloat16*>(X_bf16),
                    static_cast<uint8_t*>(scratch_xt_fp8),
                    M, K, st_x, !dyn_x) != 0) {
                return -2;
            }
        } else {
            int blocks_dyt = 1;
            int blocks_xt = 1;
            split_transpose_blocks(M, N, M, K, &blocks_dyt, &blocks_xt);
            k_fp8_quant_transpose_pair_fast<<<blocks_dyt + blocks_xt, 128, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dY_bf16), static_cast<uint8_t*>(scratch_dyt_fp8), M, N, st_dy, !dyn_dy, blocks_dyt,
                static_cast<const __nv_bfloat16*>(X_bf16), static_cast<uint8_t*>(scratch_xt_fp8), M, K, st_x, !dyn_x
            );
            OSAI_FP8_CUDA_CHECK(cudaGetLastError());
        }

        const int rc = run_cached_fp8_tn_gemm(
            stream, lt, ws, lt_ws_bytes,
            K, N, M,
            scratch_xt_fp8, scratch_dyt_fp8,
            &st_x->scale, &st_dy->scale,
            1.0f, beta, dW_bf16
        );
        if (rc == 0) {
            return launch_roll_pair_if_needed(stream, st_dy, dyn_dy, st_x, dyn_x);
        }
    }

    return run_cached_bf16_gemm(
        stream, lt, ws, ws_bytes,
        K, N, M,
        0, 1,
        X_bf16, dY_bf16,
        1.0f, beta, dW_bf16
    );
}

extern "C" int osai_fp8_linear_bwd_pair(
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
) {
    if (!lt_handle || !dY_bf16 || !W_bf16 || !X_bf16 || !dX_bf16 || !dW_bf16 || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    const bool fp8_ok =
        state_dy != nullptr && state_w != nullptr && state_x != nullptr &&
        can_use_fp8(M, N, K, dY_bf16, W_bf16, dX_bf16, scratch_dy_fp8, scratch_b_fp8) &&
        is_aligned(X_bf16, 16u) && is_aligned(dW_bf16, 16u) && is_aligned(scratch_dyt_fp8, 16u);

    if (fp8_ok) {
        const size_t n_dy = (size_t)M * (size_t)N;
        const size_t n_w = (size_t)N * (size_t)K;
        const size_t n_x = (size_t)M * (size_t)K;

        if (g_skip_bootstrap.load(std::memory_order_relaxed) == 0) {
            if (launch_bootstrap_pair(
                    stream,
                    static_cast<const __nv_bfloat16*>(dY_bf16), n_dy, state_dy,
                    static_cast<const __nv_bfloat16*>(W_bf16), n_w, state_w, 1) != 0) {
                return -2;
            }
            const int blocks_x = grid_for_linear_elems(n_x);
            k_fp8_bootstrap_amax_single<<<blocks_x, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(X_bf16), n_x, state_x
            );
            OSAI_FP8_CUDA_CHECK(cudaGetLastError());
            k_fp8_bootstrap_finalize_single<<<1, 32, 0, stream>>>(state_x);
            OSAI_FP8_CUDA_CHECK(cudaGetLastError());
        }

        /* Single HBM read of dY producing BOTH dY_fp8 [M, N] and dY^T_fp8 [N, M]! */
        if (can_use_transpose_64x64(M, N, dY_bf16, scratch_dyt_fp8)) {
            dim3 grid((unsigned int)(M >> 6), (unsigned int)(N >> 6));
            k_fp8_quant_and_transpose_64x64_diag<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dY_bf16),
                static_cast<uint8_t*>(scratch_dy_fp8),
                static_cast<uint8_t*>(scratch_dyt_fp8),
                M, N, state_dy, 1
            );
            OSAI_FP8_CUDA_CHECK(cudaGetLastError());
        } else {
            const int blocks_dy = grid_for_linear_elems(n_dy);
            k_fp8_quant_fast<<<blocks_dy, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dY_bf16),
                static_cast<uint8_t*>(scratch_dy_fp8),
                n_dy, state_dy, 1
            );
            OSAI_FP8_CUDA_CHECK(cudaGetLastError());
            if (launch_quant_transpose(
                    stream,
                    static_cast<const __nv_bfloat16*>(dY_bf16),
                    static_cast<uint8_t*>(scratch_dyt_fp8),
                    M, N, state_dy, 0) != 0) {
                return -2;
            }
        }

        /* 1. dX = dY @ W */
        if (launch_quant_transpose(
                stream,
                static_cast<const __nv_bfloat16*>(W_bf16),
                static_cast<uint8_t*>(scratch_b_fp8),
                N, K, state_w, 1) != 0) {
            return -2;
        }
        int rc_dx = run_cached_fp8_tn_gemm(
            stream, lt, ws, ws_bytes,
            K, M, N,
            scratch_b_fp8, scratch_dy_fp8,
            &state_w->scale, &state_dy->scale,
            1.0f, 0.0f, dX_bf16
        );
        if (rc_dx != 0) {
            rc_dx = run_cached_bf16_gemm(stream, lt, ws, ws_bytes, K, M, N, 0, 0, W_bf16, dY_bf16, 1.0f, 0.0f, dX_bf16);
            if (rc_dx != 0) return rc_dx;
        }

        /* 2. dW = dY^T @ X + beta * dW */
        if (launch_quant_transpose(
                stream,
                static_cast<const __nv_bfloat16*>(X_bf16),
                static_cast<uint8_t*>(scratch_b_fp8),
                M, K, state_x, 1) != 0) {
            return -2;
        }
        int rc_dw = run_cached_fp8_tn_gemm(
            stream, lt, ws, ws_bytes,
            K, N, M,
            scratch_b_fp8, scratch_dyt_fp8,
            &state_x->scale, &state_dy->scale,
            1.0f, beta, dW_bf16
        );
        if (rc_dw != 0) {
            rc_dw = run_cached_bf16_gemm(stream, lt, ws, ws_bytes, K, N, M, 0, 1, X_bf16, dY_bf16, 1.0f, beta, dW_bf16);
            if (rc_dw != 0) return rc_dw;
        }

        k_fp8_roll_triple_state<<<1, 32, 0, stream>>>(state_dy, state_w, state_x);
        OSAI_FP8_CUDA_CHECK(cudaGetLastError());
        return 0;
    }

    int rc = run_cached_bf16_gemm(stream, lt, ws, ws_bytes, K, M, N, 0, 0, W_bf16, dY_bf16, 1.0f, 0.0f, dX_bf16);
    if (rc != 0) return rc;
    return run_cached_bf16_gemm(stream, lt, ws, ws_bytes, K, N, M, 0, 1, X_bf16, dY_bf16, 1.0f, beta, dW_bf16);
}

extern "C" void osai_fp8_set_skip_bootstrap(int skip) {
    g_skip_bootstrap.store(skip ? 1 : 0, std::memory_order_relaxed);
}

extern "C" void osai_fp8_plan_cache_clear(void) {
    Fp8PlanCache& cache = get_plan_cache();
    SpinLockGuard lock(cache.mu);
    for (int i = 0; i < kPlanCacheSlots; ++i) {
        if (cache.slots[i].valid) {
            destroy_plan_entry(cache.slots[i]);
        }
    }
    cache.clock_tick = 0;
}
