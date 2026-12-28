#include "osai_quartz.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kMinAmax = 1e-12f;
constexpr float kPi = 3.14159265358979323846f;
constexpr size_t kCublasWsBytes = 32u * 1024u * 1024u;
constexpr int kPlanCacheSize = 256;

#define OQ_CUDA_CHECK(expr)                                                          \
    do {                                                                             \
        cudaError_t _e = (expr);                                                     \
        if (_e != cudaSuccess) {                                                     \
            std::fprintf(stderr, "[OSAI-Quartz] %s failed: %s (%s:%d)\n",            \
                         #expr, cudaGetErrorString(_e), __FILE__, __LINE__);         \
            return (int)_e;                                                          \
        }                                                                            \
    } while (0)

#define OQ_LT_CHECK(expr)                                                            \
    do {                                                                             \
        cublasStatus_t _s = (expr);                                                  \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                           \
            std::fprintf(stderr, "[OSAI-Quartz] %s failed: status=%d (%s:%d)\n",     \
                         #expr, (int)_s, __FILE__, __LINE__);                        \
            return (int)(10000 + (int)_s);                                           \
        }                                                                            \
    } while (0)

struct SpinLock {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
    void lock() noexcept {
        while (flag.test_and_set(std::memory_order_acquire)) {
        }
    }
    void unlock() noexcept {
        flag.clear(std::memory_order_release);
    }
};

struct SpinGuard {
    SpinLock& l;
    explicit SpinGuard(SpinLock& lock) noexcept : l(lock) { l.lock(); }
    ~SpinGuard() noexcept { l.unlock(); }
    SpinGuard(const SpinGuard&) = delete;
    SpinGuard& operator=(const SpinGuard&) = delete;
};

struct PlanKey {
    int m, n, k, prec;
    int ta, tb;
    bool operator==(const PlanKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && prec == o.prec && ta == o.ta && tb == o.tb;
    }
};

struct PlanEntry {
    bool valid = false;
    bool supported = false;
    PlanKey key{};
    cublasLtMatmulAlgo_t algo{};
};

static SpinLock g_plan_lock;
static PlanEntry g_plan_cache[kPlanCacheSize];

inline uint32_t hash_plan_key(const PlanKey& k) noexcept {
    uint32_t h = (uint32_t)k.m * 2654435761u;
    h ^= (uint32_t)k.n * 2246822519u;
    h ^= (uint32_t)k.k * 3266489917u;
    h ^= (uint32_t)(k.prec * 131 + k.ta * 17 + k.tb * 3) * 668265263u;
    h ^= h >> 16;
    return h & (kPlanCacheSize - 1);
}

inline int align16(int x) { return (x + 15) & ~15; }
inline size_t align256_sz(size_t x) { return (x + 255u) & ~255u; }

__host__ __device__ __forceinline__ bool is_aligned(const void* p, size_t a) {
    return (((uintptr_t)p) & (a - 1u)) == 0u;
}

__host__ __device__ __forceinline__ float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__host__ __device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
    if (val > 0.0f) {
        int cur = __ldcg(reinterpret_cast<const int*>(addr));
        if (val > __int_as_float(cur)) {
            atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
        }
    }
}

template <int MAX_WARPS>
__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[MAX_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int n_warps = blockDim.x >> 5;
        float w = (lane < n_warps) ? smem[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

template <int MAX_WARPS>
__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float smem[MAX_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int n_warps = blockDim.x >> 5;
        float w = (lane < n_warps) ? smem[lane] : -FLT_MAX;
        w = warp_reduce_max(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

/* Lock-free atomicAdd for double on sm_60+. */
__device__ __forceinline__ void atomic_add_f64(double* addr, double val) {
    atomicAdd(addr, val);
}

/* ============================================================================
 * FP8 E4M3 Quantization & Transpose Helpers
 * ============================================================================ */

__global__ void k_reset_fp8_scales(float* amax_a, float* amax_b) {
    if (threadIdx.x == 0) {
        if (amax_a) *amax_a = 0.0f;
        if (amax_b) *amax_b = 0.0f;
    }
}

__global__ void k_reset_fp8_scales3(float* amax_a, float* amax_b, float* amax_c) {
    if (threadIdx.x == 0) {
        if (amax_a) *amax_a = 0.0f;
        if (amax_b) *amax_b = 0.0f;
        if (amax_c) *amax_c = 0.0f;
    }
}

__device__ __forceinline__ void finalize_one_scale(const float* amax, float* scale, float* inv_scale) {
    float v = *amax;
    if (!(v > kMinAmax) || !isfinite(v)) {
        *scale = 1.0f;
        *inv_scale = 1.0f;
    } else {
        *scale = v / kFp8E4M3Max;
        *inv_scale = kFp8E4M3Max / v;
    }
}

__global__ void k_finalize_fp8_scales(
    const float* amax_a, float* scale_a, float* inv_scale_a,
    const float* amax_b, float* scale_b, float* inv_scale_b
) {
    if (threadIdx.x == 0) {
        if (amax_a) finalize_one_scale(amax_a, scale_a, inv_scale_a);
        if (amax_b) finalize_one_scale(amax_b, scale_b, inv_scale_b);
    }
}

__global__ void k_finalize_fp8_scales3(
    const float* amax_a, float* scale_a, float* inv_scale_a,
    const float* amax_b, float* scale_b, float* inv_scale_b,
    const float* amax_c, float* scale_c, float* inv_scale_c
) {
    if (threadIdx.x == 0) {
        if (amax_a) finalize_one_scale(amax_a, scale_a, inv_scale_a);
        if (amax_b) finalize_one_scale(amax_b, scale_b, inv_scale_b);
        if (amax_c) finalize_one_scale(amax_c, scale_c, inv_scale_c);
    }
}

__global__ void __launch_bounds__(256) k_amax_bf16_single(
    const __nv_bfloat16* __restrict__ src, size_t n, float* __restrict__ out_amax
) {
    __shared__ float s_warp[8];
    float local_max = 0.0f;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (is_aligned(src, 16u)) {
        const size_t n8 = n >> 3;
        const uint4* src8 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 v = src8[i];
            __nv_bfloat162 b0, b1, b2, b3;
            std::memcpy(&b0, &v.x, 4);
            std::memcpy(&b1, &v.y, 4);
            std::memcpy(&b2, &v.z, 4);
            std::memcpy(&b3, &v.w, 4);
            float2 f0 = __bfloat1622float2(b0);
            float2 f1 = __bfloat1622float2(b1);
            float2 f2 = __bfloat1622float2(b2);
            float2 f3 = __bfloat1622float2(b3);
            local_max = fmaxf(local_max, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f1.x), fabsf(f1.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
            local_max = fmaxf(local_max, fmaxf(fabsf(f3.x), fabsf(f3.y)));
        }
        const size_t tail = n8 << 3;
        for (size_t i = tail + tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    }
    local_max = warp_reduce_max(local_max);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_warp[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) atomic_max_nonneg_f32(out_amax, w);
    }
}

__device__ __forceinline__ uint32_t cvt_bf16x4_to_fp8x4(uint32_t lo, uint32_t hi, float inv_scale) {
    __nv_bfloat162 b0, b1;
    std::memcpy(&b0, &lo, 4);
    std::memcpy(&b1, &hi, 4);
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);
    f0.x *= inv_scale;
    f0.y *= inv_scale;
    f1.x *= inv_scale;
    f1.y *= inv_scale;
    const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)p0 | ((uint32_t)p1 << 16);
}

__global__ void __launch_bounds__(256) k_quant_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    size_t n,
    const float* __restrict__ inv_scale_ptr
) {
    const float inv_scale = *inv_scale_ptr;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (is_aligned(src, 16u) && is_aligned(dst, 8u)) {
        const size_t n8 = n >> 3;
        const uint4* src8 = reinterpret_cast<const uint4*>(src);
        uint2* dst8 = reinterpret_cast<uint2*>(dst);
        for (size_t i = tid; i < n8; i += stride) {
            uint4 v = src8[i];
            uint2 out;
            out.x = cvt_bf16x4_to_fp8x4(v.x, v.y, inv_scale);
            out.y = cvt_bf16x4_to_fp8x4(v.z, v.w, inv_scale);
            dst8[i] = out;
        }
        const size_t tail = n8 << 3;
        for (size_t i = tail + tid; i < n; i += stride) {
            float fv = __bfloat162float(src[i]) * inv_scale;
            dst[i] = (uint8_t)__nv_cvt_float_to_fp8(fv, __NV_SATFINITE, __NV_E4M3);
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            float fv = __bfloat162float(src[i]) * inv_scale;
            dst[i] = (uint8_t)__nv_cvt_float_to_fp8(fv, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

/* Bank-conflict-free 32x32 padded transpose + FP8 E4M3 quantize: src[R, C] -> dst[C, R]. */
__global__ void __launch_bounds__(128) k_quant_transpose_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    int R, int C,
    const float* __restrict__ inv_scale_ptr
) {
    __shared__ __align__(16) uint8_t smem[32][36];
    const float inv_scale = *inv_scale_ptr;
    const int tid = threadIdx.x;
    const int r_l = tid >> 2;          /* 0..31 */
    const int c_l = (tid & 3) << 3;    /* 0, 8, 16, 24 */
    const int out_c_l = (tid & 7) << 2; /* 0, 4, ..., 28 */
    const int out_r_base = tid >> 3;   /* 0..15 */
    const int tiles_r = (R + 31) >> 5;
    const int tiles_c = (C + 31) >> 5;
    const int64_t total_tiles = (int64_t)tiles_r * (int64_t)tiles_c;
    const bool fast_src = is_aligned(src, 16u) && ((C & 7) == 0);
    const bool fast_dst = is_aligned(dst, 4u) && ((R & 3) == 0);

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int tr = (int)(tile / tiles_c);
        const int tc = (int)(tile - (int64_t)tr * tiles_c);
        const int r0 = tr << 5;
        const int c0 = tc << 5;
        const int gr = r0 + r_l;
        const int gc = c0 + c_l;
        const bool full = (r0 + 32 <= R) && (c0 + 32 <= C);

        if (fast_src && gr < R && gc + 8 <= C) {
            uint4 v = *reinterpret_cast<const uint4*>(src + (size_t)gr * C + gc);
            *reinterpret_cast<uint32_t*>(&smem[r_l][c_l]) = cvt_bf16x4_to_fp8x4(v.x, v.y, inv_scale);
            *reinterpret_cast<uint32_t*>(&smem[r_l][c_l + 4]) = cvt_bf16x4_to_fp8x4(v.z, v.w, inv_scale);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint8_t q = 0u;
                if (gr < R && (gc + k) < C) {
                    float fv = __bfloat162float(src[(size_t)gr * C + (gc + k)]) * inv_scale;
                    q = (uint8_t)__nv_cvt_float_to_fp8(fv, __NV_SATFINITE, __NV_E4M3);
                }
                smem[r_l][c_l + k] = q;
            }
        }
        __syncthreads();

        const int ocol = r0 + out_c_l;
        if (fast_dst && full) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int orl = out_r_base + p * 16;
                const int orow = c0 + orl;
                uint32_t pk =
                    ((uint32_t)smem[out_c_l + 0][orl]) |
                    ((uint32_t)smem[out_c_l + 1][orl] << 8) |
                    ((uint32_t)smem[out_c_l + 2][orl] << 16) |
                    ((uint32_t)smem[out_c_l + 3][orl] << 24);
                *reinterpret_cast<uint32_t*>(dst + (size_t)orow * R + ocol) = pk;
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int orl = out_r_base + p * 16;
                const int orow = c0 + orl;
                if (orow < C) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (ocol + k < R) {
                            dst[(size_t)orow * R + (ocol + k)] = smem[out_c_l + k][orl];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* Single-pass dual-output quantize + transpose: reads src[R, C] once, writes both
 * row-major dst_rm[R, C] and transposed dst_tr[C, R] as FP8 E4M3. */
__global__ void __launch_bounds__(128) k_quant_and_transpose_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_rm,
    uint8_t* __restrict__ dst_tr,
    int R, int C,
    const float* __restrict__ inv_scale_ptr
) {
    __shared__ __align__(16) uint8_t smem[32][36];
    const float inv_scale = *inv_scale_ptr;
    const int tid = threadIdx.x;
    const int r_l = tid >> 2;
    const int c_l = (tid & 3) << 3;
    const int out_c_l = (tid & 7) << 2;
    const int out_r_base = tid >> 3;
    const int tiles_r = (R + 31) >> 5;
    const int tiles_c = (C + 31) >> 5;
    const int64_t total_tiles = (int64_t)tiles_r * (int64_t)tiles_c;
    const bool fast_src = is_aligned(src, 16u) && ((C & 7) == 0);
    const bool fast_rm = is_aligned(dst_rm, 8u) && ((C & 7) == 0);
    const bool fast_tr = is_aligned(dst_tr, 4u) && ((R & 3) == 0);

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const int tr = (int)(tile / tiles_c);
        const int tc = (int)(tile - (int64_t)tr * tiles_c);
        const int r0 = tr << 5;
        const int c0 = tc << 5;
        const int gr = r0 + r_l;
        const int gc = c0 + c_l;
        const bool full = (r0 + 32 <= R) && (c0 + 32 <= C);

        if (fast_src && gr < R && gc + 8 <= C) {
            uint4 v = *reinterpret_cast<const uint4*>(src + (size_t)gr * C + gc);
            const uint32_t q0 = cvt_bf16x4_to_fp8x4(v.x, v.y, inv_scale);
            const uint32_t q1 = cvt_bf16x4_to_fp8x4(v.z, v.w, inv_scale);
            *reinterpret_cast<uint32_t*>(&smem[r_l][c_l]) = q0;
            *reinterpret_cast<uint32_t*>(&smem[r_l][c_l + 4]) = q1;
            if (fast_rm) {
                uint2 packed{q0, q1};
                *reinterpret_cast<uint2*>(dst_rm + (size_t)gr * C + gc) = packed;
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dst_rm[(size_t)gr * C + (gc + k)] = smem[r_l][c_l + k];
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint8_t q = 0u;
                if (gr < R && (gc + k) < C) {
                    float fv = __bfloat162float(src[(size_t)gr * C + (gc + k)]) * inv_scale;
                    q = (uint8_t)__nv_cvt_float_to_fp8(fv, __NV_SATFINITE, __NV_E4M3);
                    dst_rm[(size_t)gr * C + (gc + k)] = q;
                }
                smem[r_l][c_l + k] = q;
            }
        }
        __syncthreads();

        const int ocol = r0 + out_c_l;
        if (fast_tr && full) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int orl = out_r_base + p * 16;
                const int orow = c0 + orl;
                uint32_t pk =
                    ((uint32_t)smem[out_c_l + 0][orl]) |
                    ((uint32_t)smem[out_c_l + 1][orl] << 8) |
                    ((uint32_t)smem[out_c_l + 2][orl] << 16) |
                    ((uint32_t)smem[out_c_l + 3][orl] << 24);
                *reinterpret_cast<uint32_t*>(dst_tr + (size_t)orow * R + ocol) = pk;
            }
        } else {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int orl = out_r_base + p * 16;
                const int orow = c0 + orl;
                if (orow < C) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (ocol + k < R) {
                            dst_tr[(size_t)orow * R + (ocol + k)] = smem[out_c_l + k][orl];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* ============================================================================
 * Small Elementwise / Conversion / Reduction Kernels
 * ============================================================================ */

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void k_accum_bf16_to_f32(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += __bfloat162float(src[i]);
}

__global__ void k_add_bf16_inplace(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void k_add_bias_bf16(__nv_bfloat16* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * (size_t)N;
    if (idx < total) {
        const int col = (int)(idx % (size_t)N);
        y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + bias[col]);
    }
}

/* Column sum reduction: dst_f32[n] += sum_m src_bf16[m, n] */
__global__ void __launch_bounds__(256) k_col_sum_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int M, int N
) {
    const int n = blockIdx.x * 32 + (threadIdx.x & 31);
    const int warp = threadIdx.x >> 5;
    float acc = 0.0f;
    if (n < N) {
        for (int m = warp; m < M; m += 8) {
            acc += __bfloat162float(src[(size_t)m * N + n]);
        }
    }
    __shared__ float smem[8][32];
    smem[warp][threadIdx.x & 31] = acc;
    __syncthreads();
    if (warp == 0 && n < N) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w][threadIdx.x & 31];
        dst[n] += s;
    }
}

__global__ void k_tanh_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(tanhf(__bfloat162float(x[i])));
}

__global__ void k_tanh_bwd_bf16(
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float yv = __bfloat162float(y[i]);
        dx[i] = __float2bfloat16_rn(__bfloat162float(dy[i]) * (1.0f - yv * yv));
    }
}

__global__ void k_silu_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(silu_f32(__bfloat162float(x[i])));
}

__global__ void k_silu_bwd_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float xv = __bfloat162float(x[i]);
        const float s = sigmoid_f32(xv);
        const float dsilu = s * (1.0f + xv * (1.0f - s));
        dx[i] = __float2bfloat16_rn(__bfloat162float(dy[i]) * dsilu);
    }
}

/* ============================================================================
 * RMSNorm Forward / Backward
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_rms_norm_fwd(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int BT, int D, float eps
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const __nv_bfloat16* xr = x + (size_t)bt * D;
    __nv_bfloat16* orow = out + (size_t)bt * D;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    sq = block_reduce_sum<8>(sq);
    const float inv_r = rsqrtf(sq / (float)D + eps);
    if (threadIdx.x == 0) inv_rms_out[bt] = inv_r;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        orow[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * inv_r);
    }
}

__global__ void __launch_bounds__(256) k_rms_norm_bwd_accum(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_x,
    int BT, int D
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const __nv_bfloat16* xr = x + (size_t)bt * D;
    const __nv_bfloat16* dor = d_out + (size_t)bt * D;
    __nv_bfloat16* dxr = d_x + (size_t)bt * D;
    const float inv_r = inv_rms[bt];
    float dot_v = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dot_v += __bfloat162float(dor[d]) * __bfloat162float(xr[d]);
    }
    dot_v = block_reduce_sum<8>(dot_v);
    const float scale = (inv_r * inv_r * inv_r * dot_v) / (float)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float xv = __bfloat162float(xr[d]);
        const float dov = __bfloat162float(dor[d]);
        const float prev = __bfloat162float(dxr[d]);
        dxr[d] = __float2bfloat16_rn(prev + dov * inv_r - xv * scale);
    }
}

/* ============================================================================
 * Embedding Forward / Backward (with Echo gradient accumulation)
 * ============================================================================ */

__global__ void k_embed_fwd(
    const uint32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ out_e,
    int BT, int D
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)BT * (size_t)D;
    if (idx < total) {
        const int bt = (int)(idx / (size_t)D);
        const int d = (int)(idx % (size_t)D);
        const uint32_t tok = tokens[bt];
        out_e[idx] = embed[(size_t)tok * D + d];
    }
}

__global__ void k_embed_bwd_accum(
    const uint32_t* __restrict__ tokens,
    const float* __restrict__ d_e_f32,
    float* __restrict__ d_embed_f32,
    int BT, int D
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)BT * (size_t)D;
    if (idx < total) {
        const int bt = (int)(idx / (size_t)D);
        const int d = (int)(idx % (size_t)D);
        const uint32_t tok = tokens[bt];
        atomicAdd(&d_embed_f32[(size_t)tok * D + d], d_e_f32[idx]);
    }
}

/* ============================================================================
 * Mechanism 1A: Multi-Timescale Causal Echo Scan Forward / Backward
 * ============================================================================ */

constexpr int kMaxEchoScales = 16;

template <int NS>
__global__ void __launch_bounds__(128) k_echo_fwd_fixed(
    int B, int T, int d_mem,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    float* __restrict__ s_all,
    __nv_bfloat16* __restrict__ bind_in
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= d_mem) return;

    float lam[NS], state[NS];
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        lam[s] = sigmoid_f32(logit_lambda[s]);
        state[s] = 0.0f;
    }

    const size_t bind_stride = (size_t)2 * d_mem;
    const size_t s_t_stride = (size_t)NS * d_mem;

    for (int t = 0; t < T; ++t) {
        const size_t bt = (size_t)b * T + t;
        const float et = __bfloat162float(e[bt * d_mem + d]);
        float ct = 0.0f;
        float* s_ptr = s_all + bt * s_t_stride;
        #pragma unroll
        for (int s = 0; s < NS; ++s) {
            const float u = lam[s] * state[s] + (1.0f - lam[s]) * et;
            state[s] = u;
            s_ptr[s * d_mem + d] = u;
            ct += scale_mix[s * d_mem + d] * u;
        }
        __nv_bfloat16* bin = bind_in + bt * bind_stride;
        bin[d] = __float2bfloat16_rn(et);
        bin[d_mem + d] = __float2bfloat16_rn(ct);
    }
}

__global__ void __launch_bounds__(128) k_echo_fwd_dyn(
    int B, int T, int n_scales, int d_mem,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    float* __restrict__ s_all,
    __nv_bfloat16* __restrict__ bind_in
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= d_mem) return;
    const size_t bind_stride = (size_t)2 * d_mem;
    const size_t s_t_stride = (size_t)n_scales * d_mem;
    for (int t = 0; t < T; ++t) {
        const size_t bt = (size_t)b * T + t;
        const float et = __bfloat162float(e[bt * d_mem + d]);
        float ct = 0.0f;
        float* s_ptr = s_all + bt * s_t_stride;
        const float* s_prev_ptr = (t > 0) ? (s_all + (bt - 1) * s_t_stride) : nullptr;
        for (int s = 0; s < n_scales; ++s) {
            const float lam = sigmoid_f32(logit_lambda[s]);
            const float prev = s_prev_ptr ? s_prev_ptr[s * d_mem + d] : 0.0f;
            const float u = lam * prev + (1.0f - lam) * et;
            s_ptr[s * d_mem + d] = u;
            ct += scale_mix[s * d_mem + d] * u;
        }
        __nv_bfloat16* bin = bind_in + bt * bind_stride;
        bin[d] = __float2bfloat16_rn(et);
        bin[d_mem + d] = __float2bfloat16_rn(ct);
    }
}

template <int NS>
__global__ void __launch_bounds__(128) k_echo_bwd_fixed(
    int B, int T, int d_mem,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    const float* __restrict__ s_all,
    const __nv_bfloat16* __restrict__ d_bind_in,
    float* __restrict__ d_e,
    float* __restrict__ d_logit_lambda,
    float* __restrict__ d_scale_mix
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= d_mem) return;

    float lam[NS], one_m[NS], mix[NS], ds_carry[NS], d_lam_acc[NS], d_mix_acc[NS];
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        lam[s] = sigmoid_f32(logit_lambda[s]);
        one_m[s] = 1.0f - lam[s];
        mix[s] = scale_mix[s * d_mem + d];
        ds_carry[s] = 0.0f;
        d_lam_acc[s] = 0.0f;
        d_mix_acc[s] = 0.0f;
    }

    const size_t bind_stride = (size_t)2 * d_mem;
    const size_t s_t_stride = (size_t)NS * d_mem;

    for (int t = T - 1; t >= 0; --t) {
        const size_t bt = (size_t)b * T + t;
        const float et = __bfloat162float(e[bt * d_mem + d]);
        const __nv_bfloat16* dbin = d_bind_in + bt * bind_stride;
        float de_t = __bfloat162float(dbin[d]);
        const float dc_t = __bfloat162float(dbin[d_mem + d]);
        const float* s_cur = s_all + bt * s_t_stride;
        const float* s_prev_base = (t > 0) ? (s_all + (bt - 1) * s_t_stride) : nullptr;

        #pragma unroll
        for (int s = 0; s < NS; ++s) {
            const float s_val = s_cur[s * d_mem + d];
            const float s_prev = s_prev_base ? s_prev_base[s * d_mem + d] : 0.0f;
            d_mix_acc[s] += dc_t * s_val;
            const float ds_tot = ds_carry[s] + dc_t * mix[s];
            d_lam_acc[s] += ds_tot * (s_prev - et);
            de_t += ds_tot * one_m[s];
            ds_carry[s] = ds_tot * lam[s];
        }
        d_e[bt * d_mem + d] = de_t;
    }

    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        atomicAdd(&d_scale_mix[s * d_mem + d], d_mix_acc[s]);
        atomicAdd(&d_logit_lambda[s], d_lam_acc[s] * lam[s] * (1.0f - lam[s]));
    }
}

__global__ void __launch_bounds__(128) k_echo_bwd_dyn(
    int B, int T, int n_scales, int d_mem,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    const float* __restrict__ s_all,
    const __nv_bfloat16* __restrict__ d_bind_in,
    float* __restrict__ d_e,
    float* __restrict__ d_logit_lambda,
    float* __restrict__ d_scale_mix
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= d_mem) return;
    const size_t bind_stride = (size_t)2 * d_mem;
    const size_t s_t_stride = (size_t)n_scales * d_mem;
    for (int s = 0; s < n_scales; ++s) {
        const float lam = sigmoid_f32(logit_lambda[s]);
        const float one_m = 1.0f - lam;
        const float mix = scale_mix[s * d_mem + d];
        float ds_carry = 0.0f;
        float d_lam_acc = 0.0f;
        float d_mix_acc = 0.0f;
        for (int t = T - 1; t >= 0; --t) {
            const size_t bt = (size_t)b * T + t;
            const float et = __bfloat162float(e[bt * d_mem + d]);
            const __nv_bfloat16* dbin = d_bind_in + bt * bind_stride;
            const float dc_t = __bfloat162float(dbin[d_mem + d]);
            const float s_val = s_all[bt * s_t_stride + s * d_mem + d];
            const float s_prev = (t > 0) ? s_all[(bt - 1) * s_t_stride + s * d_mem + d] : 0.0f;
            d_mix_acc += dc_t * s_val;
            const float ds_tot = ds_carry + dc_t * mix;
            d_lam_acc += ds_tot * (s_prev - et);
            const float add_de = ds_tot * one_m;
            if (s == 0) d_e[bt * d_mem + d] = __bfloat162float(dbin[d]) + add_de;
            else d_e[bt * d_mem + d] += add_de;
            ds_carry = ds_tot * lam;
        }
        atomicAdd(&d_scale_mix[s * d_mem + d], d_mix_acc);
        atomicAdd(&d_logit_lambda[s], d_lam_acc * lam * one_m);
    }
}

/* ============================================================================
 * Mechanism 1B: Multi-Head Frozen Episodic Tape (Flash-style, zero [B,H,T,T])
 * ============================================================================ */

constexpr float kLog2e = 1.44269504088896340736f;

/* Fast lane-per-key tiled causal SoftmaxGather for d_k_h <= 64, d_v_h <= 64.
 * Block: 8 warps = 256 threads (1 warp per query row t, 1 lane per key r in 32-key tile).
 * Zero warp shuffles for QK^T dot product, 1 online-softmax rescale per 32-key tile,
 * bank-conflict-free stride 65 shared memory. */
__global__ void __launch_bounds__(256) k_episodic_fwd_d64(
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ lse
) {
    constexpr int BLOCK_Q = 8;
    constexpr int BLOCK_K = 32;
    __shared__ float s_Q[BLOCK_Q][65];
    __shared__ float s_K[BLOCK_K][65];
    __shared__ float s_V[BLOCK_K][65];
    __shared__ float s_W[BLOCK_Q][BLOCK_K];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int q_base = blockIdx.x * BLOCK_Q;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int t = q_base + warp;
    const int t_max = min(q_base + BLOCK_Q - 1, T - 1);
    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const float inv_sqrt_dk_l2 = rsqrtf((float)d_k_h) * kLog2e;
    const float decay_l2 = expf(log_decay[h]) * kLog2e;

    if (t < T) {
        const __nv_bfloat16* q_row = q + ((size_t)b * T + t) * d_k + h * d_k_h;
        if (lane < d_k_h) s_Q[warp][lane] = __bfloat162float(q_row[lane]);
        if (lane + 32 < d_k_h) s_Q[warp][lane + 32] = __bfloat162float(q_row[lane + 32]);
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    const size_t kv_base_b = (size_t)b * T;
    for (int j0 = 0; j0 <= t_max; j0 += BLOCK_K) {
        const int tile_len = min(BLOCK_K, t_max - j0 + 1);
        for (int r = warp; r < tile_len; r += BLOCK_Q) {
            const int j = j0 + r;
            const __nv_bfloat16* k_row = k + (kv_base_b + j) * d_k + h * d_k_h;
            const __nv_bfloat16* v_row = v + (kv_base_b + j) * d_v + h * d_v_h;
            if (lane < d_k_h) s_K[r][lane] = __bfloat162float(k_row[lane]);
            if (lane + 32 < d_k_h) s_K[r][lane + 32] = __bfloat162float(k_row[lane + 32]);
            if (lane < d_v_h) s_V[r][lane] = __bfloat162float(v_row[lane]);
            if (lane + 32 < d_v_h) s_V[r][lane + 32] = __bfloat162float(v_row[lane + 32]);
        }
        __syncthreads();

        if (t < T) {
            const int valid = min(tile_len, t - j0 + 1);
            float sc = -FLT_MAX;
            if (lane < valid) {
                float dot_qk = 0.0f;
                for (int d = 0; d < d_k_h; ++d) {
                    dot_qk += s_Q[warp][d] * s_K[lane][d];
                }
                sc = dot_qk * inv_sqrt_dk_l2 - decay_l2 * (float)(t - (j0 + lane));
            }
            const float m_tile = warp_reduce_max(sc);
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (m_i == -FLT_MAX) ? 0.0f : exp2f(m_i - m_new);
            const float p = (lane < valid) ? exp2f(sc - m_new) : 0.0f;
            const float l_tile = warp_reduce_sum(p);
            s_W[warp][lane] = p;
            __syncwarp();

            o0 *= alpha;
            o1 *= alpha;
            l_i = l_i * alpha + l_tile;
            m_i = m_new;

            if (lane < d_v_h) {
                for (int r = 0; r < valid; ++r) o0 += s_W[warp][r] * s_V[r][lane];
            }
            if (lane + 32 < d_v_h) {
                for (int r = 0; r < valid; ++r) o1 += s_W[warp][r] * s_V[r][lane + 32];
            }
        }
        __syncthreads();
    }

    if (t < T) {
        const float inv_l = 1.0f / l_i;
        __nv_bfloat16* out_row = out_r + ((size_t)b * T + t) * d_v + h * d_v_h;
        if (lane < d_v_h) out_row[lane] = __float2bfloat16_rn(o0 * inv_l);
        if (lane + 32 < d_v_h) out_row[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
        if (lane == 0) {
            lse[((size_t)b * H_ep + h) * T + t] = (m_i / kLog2e) + logf(l_i);
        }
    }
}

__global__ void __launch_bounds__(256) k_episodic_fwd_generic(
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ lse
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int t = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep || t >= T) return;

    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const float inv_sqrt_dk = rsqrtf((float)d_k_h);
    const float decay = expf(log_decay[h]);
    const __nv_bfloat16* q_row = q + ((size_t)b * T + t) * d_k + h * d_k_h;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    for (int j = 0; j <= t; ++j) {
        const __nv_bfloat16* k_row = k + ((size_t)b * T + j) * d_k + h * d_k_h;
        float p = 0.0f;
        for (int d = lane; d < d_k_h; d += 32) {
            p += __bfloat162float(q_row[d]) * __bfloat162float(k_row[d]);
        }
        const float score = warp_reduce_sum(p) * inv_sqrt_dk - decay * (float)(t - j);
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        l_i = l_i * alpha + expf(score - m_new);
        m_i = m_new;
    }
    const float lse_val = m_i + logf(l_i);
    if (lane == 0) lse[((size_t)b * H_ep + h) * T + t] = lse_val;

    __nv_bfloat16* out_row = out_r + ((size_t)b * T + t) * d_v + h * d_v_h;
    for (int d = lane; d < d_v_h; d += 32) {
        float acc = 0.0f;
        for (int j = 0; j <= t; ++j) {
            const __nv_bfloat16* k_row = k + ((size_t)b * T + j) * d_k + h * d_k_h;
            float p = 0.0f;
            for (int kk = 0; kk < d_k_h; ++kk) {
                p += __bfloat162float(q_row[kk]) * __bfloat162float(k_row[kk]);
            }
            const float score = p * inv_sqrt_dk - decay * (float)(t - j);
            const float w = expf(score - lse_val);
            acc += w * __bfloat162float(v[((size_t)b * T + j) * d_v + h * d_v_h + d]);
        }
        out_row[d] = __float2bfloat16_rn(acc);
    }
}

/* Precompute D[b, h, t] = dot(d_out_r[b, t, h], out_r[b, t, h]). */
__global__ void __launch_bounds__(256) k_episodic_bwd_prep_D(
    int B, int T, int H_ep, int d_v_h,
    const __nv_bfloat16* __restrict__ out_r,
    const __nv_bfloat16* __restrict__ d_out_r,
    float* __restrict__ D_buf
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int t = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep || t >= T) return;
    const int d_v = H_ep * d_v_h;
    const size_t off = ((size_t)b * T + t) * d_v + h * d_v_h;
    float acc = 0.0f;
    for (int d = lane; d < d_v_h; d += 32) {
        acc += __bfloat162float(d_out_r[off + d]) * __bfloat162float(out_r[off + d]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) D_buf[((size_t)b * H_ep + h) * T + t] = acc;
}

/* Exact dQ and d_log_decay (1 lane per key r in 32-key tile, zero atomics on dQ). */
__global__ void __launch_bounds__(256) k_episodic_bwd_dq_d64(
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const __nv_bfloat16* __restrict__ d_out_r,
    __nv_bfloat16* __restrict__ d_q,
    float* __restrict__ d_log_decay
) {
    constexpr int BLOCK_Q = 8;
    constexpr int BLOCK_K = 32;
    __shared__ float s_Q[BLOCK_Q][65];
    __shared__ float s_dO[BLOCK_Q][65];
    __shared__ float s_K[BLOCK_K][65];
    __shared__ float s_V[BLOCK_K][65];
    __shared__ float s_DS[BLOCK_Q][BLOCK_K];
    __shared__ float s_d_decay[BLOCK_Q];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int q_base = blockIdx.x * BLOCK_Q;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int t = q_base + warp;
    const int t_max = min(q_base + BLOCK_Q - 1, T - 1);
    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const float inv_sqrt_dk = rsqrtf((float)d_k_h);
    const float decay = expf(log_decay[h]);

    float lse_t_l2 = 0.0f, D_t = 0.0f;
    if (t < T) {
        const __nv_bfloat16* q_row = q + ((size_t)b * T + t) * d_k + h * d_k_h;
        const __nv_bfloat16* do_row = d_out_r + ((size_t)b * T + t) * d_v + h * d_v_h;
        if (lane < d_k_h) s_Q[warp][lane] = __bfloat162float(q_row[lane]);
        if (lane + 32 < d_k_h) s_Q[warp][lane + 32] = __bfloat162float(q_row[lane + 32]);
        if (lane < d_v_h) s_dO[warp][lane] = __bfloat162float(do_row[lane]);
        if (lane + 32 < d_v_h) s_dO[warp][lane + 32] = __bfloat162float(do_row[lane + 32]);
        const size_t idx_t = ((size_t)b * H_ep + h) * T + t;
        lse_t_l2 = lse[idx_t] * kLog2e;
        D_t = D_buf[idx_t];
    }

    float dq0 = 0.0f, dq1 = 0.0f;
    float d_decay_local = 0.0f;
    const size_t kv_base_b = (size_t)b * T;

    for (int j0 = 0; j0 <= t_max; j0 += BLOCK_K) {
        const int tile_len = min(BLOCK_K, t_max - j0 + 1);
        for (int r = warp; r < tile_len; r += BLOCK_Q) {
            const int j = j0 + r;
            const __nv_bfloat16* k_row = k + (kv_base_b + j) * d_k + h * d_k_h;
            const __nv_bfloat16* v_row = v + (kv_base_b + j) * d_v + h * d_v_h;
            if (lane < d_k_h) s_K[r][lane] = __bfloat162float(k_row[lane]);
            if (lane + 32 < d_k_h) s_K[r][lane + 32] = __bfloat162float(k_row[lane + 32]);
            if (lane < d_v_h) s_V[r][lane] = __bfloat162float(v_row[lane]);
            if (lane + 32 < d_v_h) s_V[r][lane + 32] = __bfloat162float(v_row[lane + 32]);
        }
        __syncthreads();

        if (t < T) {
            const int valid = min(tile_len, t - j0 + 1);
            float ds_scaled = 0.0f;
            if (lane < valid) {
                float dot_qk = 0.0f, d_w = 0.0f;
                for (int d = 0; d < d_k_h; ++d) dot_qk += s_Q[warp][d] * s_K[lane][d];
                for (int d = 0; d < d_v_h; ++d) d_w += s_dO[warp][d] * s_V[lane][d];
                const float dist = (float)(t - (j0 + lane));
                const float score_l2 = (dot_qk * inv_sqrt_dk - decay * dist) * kLog2e;
                const float w = exp2f(score_l2 - lse_t_l2);
                const float d_score = w * (d_w - D_t);
                ds_scaled = d_score * inv_sqrt_dk;
                d_decay_local -= d_score * dist;
            }
            s_DS[warp][lane] = ds_scaled;
            __syncwarp();
            if (lane < d_k_h) {
                for (int r = 0; r < valid; ++r) dq0 += s_DS[warp][r] * s_K[r][lane];
            }
            if (lane + 32 < d_k_h) {
                for (int r = 0; r < valid; ++r) dq1 += s_DS[warp][r] * s_K[r][lane + 32];
            }
        }
        __syncthreads();
    }

    if (t < T) {
        __nv_bfloat16* dq_row = d_q + ((size_t)b * T + t) * d_k + h * d_k_h;
        if (lane < d_k_h) dq_row[lane] = __float2bfloat16_rn(dq0);
        if (lane + 32 < d_k_h) dq_row[lane + 32] = __float2bfloat16_rn(dq1);
    }
    d_decay_local = warp_reduce_sum(d_decay_local);
    if (lane == 0) s_d_decay[warp] = d_decay_local;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < BLOCK_Q; ++w) tot += s_d_decay[w];
        if (tot != 0.0f) atomicAdd(&d_log_decay[h], tot * decay);
    }
}

/* Exact deterministic dK and dV (1 lane per query r in 32-query tile, zero atomics on dK/dV). */
__global__ void __launch_bounds__(256) k_episodic_bwd_dkv_d64(
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const __nv_bfloat16* __restrict__ d_out_r,
    float* __restrict__ d_k_f32,
    float* __restrict__ d_v_f32
) {
    constexpr int BLOCK_J = 8;
    constexpr int BLOCK_Q = 32;
    __shared__ float s_K[BLOCK_J][65];
    __shared__ float s_V[BLOCK_J][65];
    __shared__ float s_Q[BLOCK_Q][65];
    __shared__ float s_dO[BLOCK_Q][65];
    __shared__ float s_lse_l2[BLOCK_Q];
    __shared__ float s_D[BLOCK_Q];
    __shared__ float s_W[BLOCK_J][BLOCK_Q];
    __shared__ float s_DS[BLOCK_J][BLOCK_Q];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j_base = blockIdx.x * BLOCK_J;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int j = j_base + warp;
    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const float inv_sqrt_dk = rsqrtf((float)d_k_h);
    const float decay = expf(log_decay[h]);

    if (j < T) {
        const __nv_bfloat16* k_row = k + ((size_t)b * T + j) * d_k + h * d_k_h;
        const __nv_bfloat16* v_row = v + ((size_t)b * T + j) * d_v + h * d_v_h;
        if (lane < d_k_h) s_K[warp][lane] = __bfloat162float(k_row[lane]);
        if (lane + 32 < d_k_h) s_K[warp][lane + 32] = __bfloat162float(k_row[lane + 32]);
        if (lane < d_v_h) s_V[warp][lane] = __bfloat162float(v_row[lane]);
        if (lane + 32 < d_v_h) s_V[warp][lane + 32] = __bfloat162float(v_row[lane + 32]);
    }

    float dk0 = 0.0f, dk1 = 0.0f;
    float dv0 = 0.0f, dv1 = 0.0f;
    const size_t base_b = (size_t)b * T;
    const size_t base_bh = ((size_t)b * H_ep + h) * T;

    for (int t0 = j_base; t0 < T; t0 += BLOCK_Q) {
        const int tile_len = min(BLOCK_Q, T - t0);
        for (int r = warp; r < tile_len; r += BLOCK_J) {
            const int t = t0 + r;
            const __nv_bfloat16* q_row = q + (base_b + t) * d_k + h * d_k_h;
            const __nv_bfloat16* do_row = d_out_r + (base_b + t) * d_v + h * d_v_h;
            if (lane < d_k_h) s_Q[r][lane] = __bfloat162float(q_row[lane]);
            if (lane + 32 < d_k_h) s_Q[r][lane + 32] = __bfloat162float(q_row[lane + 32]);
            if (lane < d_v_h) s_dO[r][lane] = __bfloat162float(do_row[lane]);
            if (lane + 32 < d_v_h) s_dO[r][lane + 32] = __bfloat162float(do_row[lane + 32]);
            if (lane == 0) {
                s_lse_l2[r] = lse[base_bh + t] * kLog2e;
                s_D[r] = D_buf[base_bh + t];
            }
        }
        __syncthreads();

        if (j < T) {
            const int t = t0 + lane;
            float w = 0.0f, ds = 0.0f;
            if (lane < tile_len && t >= j) {
                float dot_qk = 0.0f, d_w = 0.0f;
                for (int d = 0; d < d_k_h; ++d) dot_qk += s_Q[lane][d] * s_K[warp][d];
                for (int d = 0; d < d_v_h; ++d) d_w += s_dO[lane][d] * s_V[warp][d];
                const float dist = (float)(t - j);
                const float score_l2 = (dot_qk * inv_sqrt_dk - decay * dist) * kLog2e;
                w = exp2f(score_l2 - s_lse_l2[lane]);
                ds = w * (d_w - s_D[lane]) * inv_sqrt_dk;
            }
            s_W[warp][lane] = w;
            s_DS[warp][lane] = ds;
            __syncwarp();
            const int r_start = max(0, j - t0);
            if (lane < d_k_h) {
                for (int r = r_start; r < tile_len; ++r) dk0 += s_DS[warp][r] * s_Q[r][lane];
            }
            if (lane + 32 < d_k_h) {
                for (int r = r_start; r < tile_len; ++r) dk1 += s_DS[warp][r] * s_Q[r][lane + 32];
            }
            if (lane < d_v_h) {
                for (int r = r_start; r < tile_len; ++r) dv0 += s_W[warp][r] * s_dO[r][lane];
            }
            if (lane + 32 < d_v_h) {
                for (int r = r_start; r < tile_len; ++r) dv1 += s_W[warp][r] * s_dO[r][lane + 32];
            }
        }
        __syncthreads();
    }

    if (j < T) {
        float* dk_row = d_k_f32 + (base_b + j) * d_k + h * d_k_h;
        float* dv_row = d_v_f32 + (base_b + j) * d_v + h * d_v_h;
        if (lane < d_k_h) dk_row[lane] += dk0;
        if (lane + 32 < d_k_h) dk_row[lane + 32] += dk1;
        if (lane < d_v_h) dv_row[lane] += dv0;
        if (lane + 32 < d_v_h) dv_row[lane + 32] += dv1;
    }
}

/* Tensor-Core (BF16 -> FP32 WMMA) Flash-style Episodic Read kernels for d_k_h == d_v_h == 64.
 * Runs 16x16x16 Tensor Core tiles on Blackwell sm_120a with zero [B,H,T,T] HBM materialization. */
__global__ void __launch_bounds__(128) k_episodic_fwd_wmma64(
    int B, int T, int H_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ lse
) {
    using namespace nvcuda;
    constexpr int BLOCK_Q = 64;
    constexpr int BLOCK_K = 32;
    constexpr int DH = 64;
    constexpr int LD = 72; /* multiple of 8 bf16, reduces bank conflicts */

    __shared__ __align__(16) __nv_bfloat16 s_Q[BLOCK_Q][LD];
    __shared__ __align__(16) __nv_bfloat16 s_K[BLOCK_K][LD];
    __shared__ __align__(16) __nv_bfloat16 s_V[BLOCK_K][LD];
    __shared__ __align__(16) float s_S[4][16][32];
    __shared__ __align__(16) float s_O[4][16][64];
    __shared__ __align__(16) __nv_bfloat16 s_P[4][16][32];
    __shared__ float s_m_i[4][16];
    __shared__ float s_l_i[4][16];
    __shared__ float s_alpha[4][16];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_base = blockIdx.x * BLOCK_Q;
    const int q_start = q_base + warp * 16;
    const int q_end = min(q_start + 15, T - 1);
    const int t_max = min(q_base + BLOCK_Q - 1, T - 1);
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int d_tot = H_ep * DH;
    const float inv_sqrt_dk_l2 = 0.125f * kLog2e; /* 1/sqrt(64) = 0.125 */
    const float decay_l2 = expf(log_decay[h]) * kLog2e;
    const size_t base_b = (size_t)b * T;

    /* Load Q[64, 64] cooperatively as uint4 (8 bf16 each). */
    for (int i = tid; i < BLOCK_Q * (DH / 8); i += 128) {
        const int r = i >> 3;
        const int c8 = (i & 7) << 3;
        const int t = q_base + r;
        uint4 val{0u, 0u, 0u, 0u};
        if (t < T) {
            val = *reinterpret_cast<const uint4*>(q + (base_b + t) * d_tot + h * DH + c8);
        }
        *reinterpret_cast<uint4*>(&s_Q[r][c8]) = val;
    }

    if (lane < 16) {
        s_m_i[warp][lane] = -FLT_MAX;
        s_l_i[warp][lane] = 0.0f;
        s_alpha[warp][lane] = 0.0f;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[4];
    #pragma unroll
    for (int vt = 0; vt < 4; ++vt) wmma::fill_fragment(o_frag[vt], 0.0f);
    __syncthreads();

    for (int j0 = 0; j0 <= t_max; j0 += BLOCK_K) {
        /* Load K[32, 64] and V[32, 64] cooperatively as uint4. */
        for (int i = tid; i < BLOCK_K * (DH / 8); i += 128) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const int j = j0 + r;
            uint4 kv{0u, 0u, 0u, 0u};
            uint4 vv{0u, 0u, 0u, 0u};
            if (j < T) {
                const size_t off = (base_b + j) * d_tot + h * DH + c8;
                kv = *reinterpret_cast<const uint4*>(k + off);
                vv = *reinterpret_cast<const uint4*>(v + off);
            }
            *reinterpret_cast<uint4*>(&s_K[r][c8]) = kv;
            *reinterpret_cast<uint4*>(&s_V[r][c8]) = vv;
        }
        __syncthreads();

        if (q_start < T && j0 <= q_end) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[2];
            wmma::fill_fragment(s_frag[0], 0.0f);
            wmma::fill_fragment(s_frag[1], 0.0f);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_f;
                wmma::load_matrix_sync(q_f, &s_Q[warp * 16][kt * 16], LD);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_f;
                    wmma::load_matrix_sync(k_f, &s_K[nt * 16][kt * 16], LD);
                    wmma::mma_sync(s_frag[nt], q_f, k_f, s_frag[nt]);
                }
            }
            wmma::store_matrix_sync(&s_S[warp][0][0], s_frag[0], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_S[warp][0][16], s_frag[1], 32, wmma::mem_row_major);
            __syncwarp();

            /* Online softmax per row (2 lanes per row, 16 cols per lane). */
            const int r = lane >> 1;
            const int c0 = (lane & 1) << 4;
            const int t = q_start + r;
            float sc[16];
            float m_loc = -FLT_MAX;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int j = j0 + c0 + c;
                if (t < T && j < T && j <= t) {
                    float vsc = s_S[warp][r][c0 + c] * inv_sqrt_dk_l2 - decay_l2 * (float)(t - j);
                    sc[c] = vsc;
                    m_loc = fmaxf(m_loc, vsc);
                } else {
                    sc[c] = -FLT_MAX;
                }
            }
            const float m_tile = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
            const float m_prev = s_m_i[warp][r];
            const float m_new = (t < T) ? fmaxf(m_prev, m_tile) : 0.0f;
            const float alpha = (t < T && m_prev != -FLT_MAX) ? exp2f(m_prev - m_new) : 0.0f;
            float l_loc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int j0c = j0 + c0 + (c << 1);
                const float p0 = (t < T && j0c < T && j0c <= t) ? exp2f(sc[c << 1] - m_new) : 0.0f;
                const float p1 = (t < T && (j0c + 1) < T && (j0c + 1) <= t) ? exp2f(sc[(c << 1) + 1] - m_new) : 0.0f;
                l_loc += p0 + p1;
                __nv_bfloat162 pk = __float22bfloat162_rn(make_float2(p0, p1));
                *reinterpret_cast<uint32_t*>(&s_P[warp][r][c0 + (c << 1)]) = *reinterpret_cast<uint32_t*>(&pk);
            }
            const float l_tile = l_loc + __shfl_xor_sync(0xffffffffu, l_loc, 1);
            __syncwarp();
            if ((lane & 1) == 0) {
                s_m_i[warp][r] = m_new;
                s_l_i[warp][r] = s_l_i[warp][r] * alpha + l_tile;
                s_alpha[warp][r] = alpha;
            }
            __syncwarp();

            if (j0 > 0) {
                #pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    wmma::store_matrix_sync(&s_O[warp][0][vt * 16], o_frag[vt], 64, wmma::mem_row_major);
                }
                __syncwarp();
                for (int rr = 0; rr < 16; ++rr) {
                    const float a_r = s_alpha[warp][rr];
                    s_O[warp][rr][lane] *= a_r;
                    s_O[warp][rr][lane + 32] *= a_r;
                }
                __syncwarp();
                #pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    wmma::load_matrix_sync(o_frag[vt], &s_O[warp][0][vt * 16], 64, wmma::mem_row_major);
                }
            }

            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> p_f;
                wmma::load_matrix_sync(p_f, &s_P[warp][0][kt * 16], 32);
                #pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_f;
                    wmma::load_matrix_sync(v_f, &s_V[kt * 16][vt * 16], LD);
                    wmma::mma_sync(o_frag[vt], p_f, v_f, o_frag[vt]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (q_start < T) {
        #pragma unroll
        for (int vt = 0; vt < 4; ++vt) {
            wmma::store_matrix_sync(&s_O[warp][0][vt * 16], o_frag[vt], 64, wmma::mem_row_major);
        }
        __syncwarp();
        for (int rr = 0; rr < 16; ++rr) {
            const int t = q_start + rr;
            if (t >= T) break;
            const float inv_l = 1.0f / s_l_i[warp][rr];
            __nv_bfloat16* out_row = out_r + (base_b + t) * d_tot + h * DH;
            out_row[lane] = __float2bfloat16_rn(s_O[warp][rr][lane] * inv_l);
            out_row[lane + 32] = __float2bfloat16_rn(s_O[warp][rr][lane + 32] * inv_l);
        }
        if (lane < 16) {
            const int t = q_start + lane;
            if (t < T) {
                lse[((size_t)b * H_ep + h) * T + t] = (s_m_i[warp][lane] / kLog2e) + logf(s_l_i[warp][lane]);
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_episodic_bwd_dq_wmma64(
    int B, int T, int H_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const __nv_bfloat16* __restrict__ d_out_r,
    __nv_bfloat16* __restrict__ d_q,
    float* __restrict__ d_log_decay
) {
    using namespace nvcuda;
    constexpr int BLOCK_Q = 64;
    constexpr int BLOCK_K = 32;
    constexpr int DH = 64;
    constexpr int LD = 72;

    __shared__ __align__(16) __nv_bfloat16 s_Q[BLOCK_Q][LD];
    __shared__ __align__(16) __nv_bfloat16 s_dO[BLOCK_Q][LD];
    __shared__ __align__(16) __nv_bfloat16 s_K[BLOCK_K][LD];
    __shared__ __align__(16) __nv_bfloat16 s_V[BLOCK_K][LD];
    __shared__ __align__(16) union {
        float f[16][32];
        __nv_bfloat16 b[16][32];
    } s_S_u[4];
    __shared__ __align__(16) float s_dW[4][16][32];
    __shared__ float s_lse_l2[BLOCK_Q];
    __shared__ float s_D[BLOCK_Q];
    __shared__ float s_d_decay[4];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_base = blockIdx.x * BLOCK_Q;
    const int q_start = q_base + warp * 16;
    const int q_end = min(q_start + 15, T - 1);
    const int t_max = min(q_base + BLOCK_Q - 1, T - 1);
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int d_tot = H_ep * DH;
    const float inv_sqrt_dk = 0.125f;
    const float decay = expf(log_decay[h]);
    const size_t base_b = (size_t)b * T;
    const size_t base_bh = ((size_t)b * H_ep + h) * T;

    for (int i = tid; i < BLOCK_Q * (DH / 8); i += 128) {
        const int r = i >> 3;
        const int c8 = (i & 7) << 3;
        const int t = q_base + r;
        uint4 qv{0u, 0u, 0u, 0u};
        uint4 dv{0u, 0u, 0u, 0u};
        if (t < T) {
            const size_t off = (base_b + t) * d_tot + h * DH + c8;
            qv = *reinterpret_cast<const uint4*>(q + off);
            dv = *reinterpret_cast<const uint4*>(d_out_r + off);
        }
        *reinterpret_cast<uint4*>(&s_Q[r][c8]) = qv;
        *reinterpret_cast<uint4*>(&s_dO[r][c8]) = dv;
    }
    if (tid < BLOCK_Q) {
        const int t = q_base + tid;
        s_lse_l2[tid] = (t < T) ? (lse[base_bh + t] * kLog2e) : 0.0f;
        s_D[tid] = (t < T) ? D_buf[base_bh + t] : 0.0f;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dq_frag[4];
    #pragma unroll
    for (int vt = 0; vt < 4; ++vt) wmma::fill_fragment(dq_frag[vt], 0.0f);
    float d_decay_local = 0.0f;
    __syncthreads();

    for (int j0 = 0; j0 <= t_max; j0 += BLOCK_K) {
        for (int i = tid; i < BLOCK_K * (DH / 8); i += 128) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const int j = j0 + r;
            uint4 kv{0u, 0u, 0u, 0u};
            uint4 vv{0u, 0u, 0u, 0u};
            if (j < T) {
                const size_t off = (base_b + j) * d_tot + h * DH + c8;
                kv = *reinterpret_cast<const uint4*>(k + off);
                vv = *reinterpret_cast<const uint4*>(v + off);
            }
            *reinterpret_cast<uint4*>(&s_K[r][c8]) = kv;
            *reinterpret_cast<uint4*>(&s_V[r][c8]) = vv;
        }
        __syncthreads();

        if (q_start < T && j0 <= q_end) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dw_frag[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wmma::fill_fragment(s_frag[nt], 0.0f);
                wmma::fill_fragment(dw_frag[nt], 0.0f);
            }
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_f;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> do_f;
                wmma::load_matrix_sync(q_f, &s_Q[warp * 16][kt * 16], LD);
                wmma::load_matrix_sync(do_f, &s_dO[warp * 16][kt * 16], LD);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> k_f;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> v_f;
                    wmma::load_matrix_sync(k_f, &s_K[nt * 16][kt * 16], LD);
                    wmma::load_matrix_sync(v_f, &s_V[nt * 16][kt * 16], LD);
                    wmma::mma_sync(s_frag[nt], q_f, k_f, s_frag[nt]);
                    wmma::mma_sync(dw_frag[nt], do_f, v_f, dw_frag[nt]);
                }
            }
            wmma::store_matrix_sync(&s_S_u[warp].f[0][0], s_frag[0], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_S_u[warp].f[0][16], s_frag[1], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_dW[warp][0][0], dw_frag[0], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_dW[warp][0][16], dw_frag[1], 32, wmma::mem_row_major);
            __syncwarp();

            const int r = lane >> 1;
            const int c0 = (lane & 1) << 4;
            const int t = q_start + r;
            const float lse_t = s_lse_l2[warp * 16 + r];
            const float D_t = s_D[warp * 16 + r];
            uint32_t ds_pk[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int cc0 = c0 + (c << 1);
                float ds0 = 0.0f, ds1 = 0.0f;
                const int jj0 = j0 + cc0;
                if (t < T && jj0 < T && jj0 <= t) {
                    const float dist = (float)(t - jj0);
                    const float sc_l2 = (s_S_u[warp].f[r][cc0] * inv_sqrt_dk - decay * dist) * kLog2e;
                    const float w = exp2f(sc_l2 - lse_t);
                    const float d_sc = w * (s_dW[warp][r][cc0] - D_t);
                    ds0 = d_sc * inv_sqrt_dk;
                    d_decay_local -= d_sc * dist;
                }
                const int jj1 = jj0 + 1;
                if (t < T && jj1 < T && jj1 <= t) {
                    const float dist = (float)(t - jj1);
                    const float sc_l2 = (s_S_u[warp].f[r][cc0 + 1] * inv_sqrt_dk - decay * dist) * kLog2e;
                    const float w = exp2f(sc_l2 - lse_t);
                    const float d_sc = w * (s_dW[warp][r][cc0 + 1] - D_t);
                    ds1 = d_sc * inv_sqrt_dk;
                    d_decay_local -= d_sc * dist;
                }
                __nv_bfloat162 pk = __float22bfloat162_rn(make_float2(ds0, ds1));
                ds_pk[c] = *reinterpret_cast<uint32_t*>(&pk);
            }
            __syncwarp();
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                *reinterpret_cast<uint32_t*>(&s_S_u[warp].b[r][c0 + (c << 1)]) = ds_pk[c];
            }
            __syncwarp();

            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> ds_f;
                wmma::load_matrix_sync(ds_f, &s_S_u[warp].b[0][kt * 16], 32);
                #pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> k_f;
                    wmma::load_matrix_sync(k_f, &s_K[kt * 16][vt * 16], LD);
                    wmma::mma_sync(dq_frag[vt], ds_f, k_f, dq_frag[vt]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (q_start < T) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            wmma::store_matrix_sync(&s_S_u[warp].f[0][0], dq_frag[half * 2], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_S_u[warp].f[0][16], dq_frag[half * 2 + 1], 32, wmma::mem_row_major);
            __syncwarp();
            for (int rr = 0; rr < 16; ++rr) {
                const int t = q_start + rr;
                if (t >= T) break;
                d_q[(base_b + t) * d_tot + h * DH + half * 32 + lane] = __float2bfloat16_rn(s_S_u[warp].f[rr][lane]);
            }
            __syncwarp();
        }
    }

    d_decay_local = warp_reduce_sum(d_decay_local);
    if (lane == 0) s_d_decay[warp] = d_decay_local;
    __syncthreads();
    if (tid == 0) {
        float tot = s_d_decay[0] + s_d_decay[1] + s_d_decay[2] + s_d_decay[3];
        if (tot != 0.0f) atomicAdd(&d_log_decay[h], tot * decay);
    }
}

__global__ void __launch_bounds__(128) k_episodic_bwd_dkv_wmma64(
    int B, int T, int H_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const __nv_bfloat16* __restrict__ d_out_r,
    float* __restrict__ d_k_f32,
    float* __restrict__ d_v_f32
) {
    using namespace nvcuda;
    constexpr int BLOCK_J = 64;
    constexpr int BLOCK_Q = 32;
    constexpr int DH = 64;
    constexpr int LD = 72;

    __shared__ __align__(16) __nv_bfloat16 s_K[BLOCK_J][LD];
    __shared__ __align__(16) __nv_bfloat16 s_V[BLOCK_J][LD];
    __shared__ __align__(16) __nv_bfloat16 s_Q[BLOCK_Q][LD];
    __shared__ __align__(16) __nv_bfloat16 s_dO[BLOCK_Q][LD];
    __shared__ __align__(16) union {
        float f[16][32];
        __nv_bfloat16 b[16][32];
    } s_W_u[4];
    __shared__ __align__(16) union {
        float f[16][32];
        __nv_bfloat16 b[16][32];
    } s_DS_u[4];
    __shared__ float s_lse_l2[BLOCK_Q];
    __shared__ float s_D[BLOCK_Q];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int j_base = blockIdx.x * BLOCK_J;
    const int j_start = j_base + warp * 16;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int d_tot = H_ep * DH;
    const float inv_sqrt_dk = 0.125f;
    const float decay = expf(log_decay[h]);
    const size_t base_b = (size_t)b * T;
    const size_t base_bh = ((size_t)b * H_ep + h) * T;

    for (int i = tid; i < BLOCK_J * (DH / 8); i += 128) {
        const int r = i >> 3;
        const int c8 = (i & 7) << 3;
        const int j = j_base + r;
        uint4 kv{0u, 0u, 0u, 0u};
        uint4 vv{0u, 0u, 0u, 0u};
        if (j < T) {
            const size_t off = (base_b + j) * d_tot + h * DH + c8;
            kv = *reinterpret_cast<const uint4*>(k + off);
            vv = *reinterpret_cast<const uint4*>(v + off);
        }
        *reinterpret_cast<uint4*>(&s_K[r][c8]) = kv;
        *reinterpret_cast<uint4*>(&s_V[r][c8]) = vv;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dk_frag[4];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> dv_frag[4];
    #pragma unroll
    for (int vt = 0; vt < 4; ++vt) {
        wmma::fill_fragment(dk_frag[vt], 0.0f);
        wmma::fill_fragment(dv_frag[vt], 0.0f);
    }
    __syncthreads();

    for (int t0 = j_base; t0 < T; t0 += BLOCK_Q) {
        for (int i = tid; i < BLOCK_Q * (DH / 8); i += 128) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const int t = t0 + r;
            uint4 qv{0u, 0u, 0u, 0u};
            uint4 dv{0u, 0u, 0u, 0u};
            if (t < T) {
                const size_t off = (base_b + t) * d_tot + h * DH + c8;
                qv = *reinterpret_cast<const uint4*>(q + off);
                dv = *reinterpret_cast<const uint4*>(d_out_r + off);
            }
            *reinterpret_cast<uint4*>(&s_Q[r][c8]) = qv;
            *reinterpret_cast<uint4*>(&s_dO[r][c8]) = dv;
        }
        if (tid < BLOCK_Q) {
            const int t = t0 + tid;
            s_lse_l2[tid] = (t < T) ? (lse[base_bh + t] * kLog2e) : 0.0f;
            s_D[tid] = (t < T) ? D_buf[base_bh + t] : 0.0f;
        }
        __syncthreads();

        if (j_start < T && t0 + BLOCK_Q - 1 >= j_start) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> st_frag[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dwt_frag[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wmma::fill_fragment(st_frag[nt], 0.0f);
                wmma::fill_fragment(dwt_frag[nt], 0.0f);
            }
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> k_f;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> v_f;
                wmma::load_matrix_sync(k_f, &s_K[warp * 16][kt * 16], LD);
                wmma::load_matrix_sync(v_f, &s_V[warp * 16][kt * 16], LD);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> q_f;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> do_f;
                    wmma::load_matrix_sync(q_f, &s_Q[nt * 16][kt * 16], LD);
                    wmma::load_matrix_sync(do_f, &s_dO[nt * 16][kt * 16], LD);
                    wmma::mma_sync(st_frag[nt], k_f, q_f, st_frag[nt]);
                    wmma::mma_sync(dwt_frag[nt], v_f, do_f, dwt_frag[nt]);
                }
            }
            wmma::store_matrix_sync(&s_W_u[warp].f[0][0], st_frag[0], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_W_u[warp].f[0][16], st_frag[1], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_DS_u[warp].f[0][0], dwt_frag[0], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_DS_u[warp].f[0][16], dwt_frag[1], 32, wmma::mem_row_major);
            __syncwarp();

            const int r = lane >> 1;
            const int c0 = (lane & 1) << 4;
            const int j = j_start + r;
            uint32_t w_pk[8], ds_pk[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int cc0 = c0 + (c << 1);
                float w0 = 0.0f, w1 = 0.0f, ds0 = 0.0f, ds1 = 0.0f;
                const int tt0 = t0 + cc0;
                if (j < T && tt0 < T && tt0 >= j) {
                    const float dist = (float)(tt0 - j);
                    const float sc_l2 = (s_W_u[warp].f[r][cc0] * inv_sqrt_dk - decay * dist) * kLog2e;
                    w0 = exp2f(sc_l2 - s_lse_l2[cc0]);
                    ds0 = w0 * (s_DS_u[warp].f[r][cc0] - s_D[cc0]) * inv_sqrt_dk;
                }
                const int tt1 = tt0 + 1;
                if (j < T && tt1 < T && tt1 >= j) {
                    const float dist = (float)(tt1 - j);
                    const float sc_l2 = (s_W_u[warp].f[r][cc0 + 1] * inv_sqrt_dk - decay * dist) * kLog2e;
                    w1 = exp2f(sc_l2 - s_lse_l2[cc0 + 1]);
                    ds1 = w1 * (s_DS_u[warp].f[r][cc0 + 1] - s_D[cc0 + 1]) * inv_sqrt_dk;
                }
                __nv_bfloat162 wp = __float22bfloat162_rn(make_float2(w0, w1));
                __nv_bfloat162 dsp = __float22bfloat162_rn(make_float2(ds0, ds1));
                w_pk[c] = *reinterpret_cast<uint32_t*>(&wp);
                ds_pk[c] = *reinterpret_cast<uint32_t*>(&dsp);
            }
            __syncwarp();
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                *reinterpret_cast<uint32_t*>(&s_W_u[warp].b[r][c0 + (c << 1)]) = w_pk[c];
                *reinterpret_cast<uint32_t*>(&s_DS_u[warp].b[r][c0 + (c << 1)]) = ds_pk[c];
            }
            __syncwarp();

            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> w_f;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> ds_f;
                wmma::load_matrix_sync(w_f, &s_W_u[warp].b[0][kt * 16], 32);
                wmma::load_matrix_sync(ds_f, &s_DS_u[warp].b[0][kt * 16], 32);
                #pragma unroll
                for (int vt = 0; vt < 4; ++vt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> q_f;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> do_f;
                    wmma::load_matrix_sync(q_f, &s_Q[kt * 16][vt * 16], LD);
                    wmma::load_matrix_sync(do_f, &s_dO[kt * 16][vt * 16], LD);
                    wmma::mma_sync(dk_frag[vt], ds_f, q_f, dk_frag[vt]);
                    wmma::mma_sync(dv_frag[vt], w_f, do_f, dv_frag[vt]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (j_start < T) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            wmma::store_matrix_sync(&s_W_u[warp].f[0][0], dk_frag[half * 2], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_W_u[warp].f[0][16], dk_frag[half * 2 + 1], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_DS_u[warp].f[0][0], dv_frag[half * 2], 32, wmma::mem_row_major);
            wmma::store_matrix_sync(&s_DS_u[warp].f[0][16], dv_frag[half * 2 + 1], 32, wmma::mem_row_major);
            __syncwarp();
            for (int rr = 0; rr < 16; ++rr) {
                const int j = j_start + rr;
                if (j >= T) break;
                const size_t off = (base_b + j) * d_tot + h * DH + half * 32 + lane;
                d_k_f32[off] += s_W_u[warp].f[rr][lane];
                d_v_f32[off] += s_DS_u[warp].f[rr][lane];
            }
            __syncwarp();
        }
    }
}

/* ============================================================================
 * Mechanism 1C: Multi-Head Dormant Product-Key Sparse Top-m Memory
 * ============================================================================ */

__device__ __forceinline__ bool better_pair(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void warp_argmax_pair(float& val, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float oval = __shfl_xor_sync(0xffffffffu, val, off);
        int oidx = __shfl_xor_sync(0xffffffffu, idx, off);
        if (better_pair(oval, oidx, val, idx)) {
            val = oval;
            idx = oidx;
        }
    }
}

/* Block: 4 warps (128 threads), all sharing the same head h_lt for L1 key reuse.
 * Dynamic SMEM per warp: 2*G floats (s1, s2) + 4*cand_w floats/ints + top_m scores. */
__global__ void __launch_bounds__(128) k_ltm_sparse_fwd(
    int BT, int H_lt, int G, int d_pk_h, int d_v_lt, int top_m, int cand_w,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k1,
    const __nv_bfloat16* __restrict__ k2,
    const __nv_bfloat16* __restrict__ v_mem,
    __nv_bfloat16* __restrict__ out_r,
    int32_t* __restrict__ top_slot,
    uint16_t* __restrict__ top_i,
    uint16_t* __restrict__ top_j,
    float* __restrict__ top_w
) {
    extern __shared__ float smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int bt = blockIdx.x * 4 + warp;
    const int h = blockIdx.y;
    if (h >= H_lt || bt >= BT) return;

    const int per_warp_floats = 2 * G + 2 * cand_w + 2 * cand_w + 2 * top_m;
    float* s1 = smem + (size_t)warp * per_warp_floats;
    float* s2 = s1 + G;
    float* top1_val = s2 + G;
    float* top2_val = top1_val + cand_w;
    int* top1_idx = reinterpret_cast<int*>(top2_val + cand_w);
    int* top2_idx = top1_idx + cand_w;
    float* sel_score = reinterpret_cast<float*>(top2_idx + cand_w);
    int* sel_slot = reinterpret_cast<int*>(sel_score + top_m);

    const int d_k_head = 2 * d_pk_h;
    const int d_k_tot = H_lt * d_k_head;
    const int d_v_tot = H_lt * d_v_lt;
    const float inv_sqrt_dpk = rsqrtf((float)d_pk_h);

    const __nv_bfloat16* q_row = q + (size_t)bt * d_k_tot + h * d_k_head;
    const __nv_bfloat16* k1_h = k1 + (size_t)h * G * d_pk_h;
    const __nv_bfloat16* k2_h = k2 + (size_t)h * G * d_pk_h;

    /* Load q1, q2 into registers (fast path d_pk_h <= 64). */
    float q1_0 = 0.0f, q1_1 = 0.0f, q2_0 = 0.0f, q2_1 = 0.0f;
    const bool reg_q = (d_pk_h <= 64);
    if (reg_q) {
        if (lane < d_pk_h) {
            q1_0 = __bfloat162float(q_row[lane]);
            q2_0 = __bfloat162float(q_row[d_pk_h + lane]);
        }
        if (lane + 32 < d_pk_h) {
            q1_1 = __bfloat162float(q_row[lane + 32]);
            q2_1 = __bfloat162float(q_row[d_pk_h + lane + 32]);
        }
    }

    for (int i = 0; i < G; ++i) {
        float p1 = 0.0f, p2 = 0.0f;
        const __nv_bfloat16* k1_i = k1_h + (size_t)i * d_pk_h;
        const __nv_bfloat16* k2_i = k2_h + (size_t)i * d_pk_h;
        if (reg_q) {
            if (lane < d_pk_h) {
                p1 += q1_0 * __bfloat162float(k1_i[lane]);
                p2 += q2_0 * __bfloat162float(k2_i[lane]);
            }
            if (lane + 32 < d_pk_h) {
                p1 += q1_1 * __bfloat162float(k1_i[lane + 32]);
                p2 += q2_1 * __bfloat162float(k2_i[lane + 32]);
            }
        } else {
            for (int d = lane; d < d_pk_h; d += 32) {
                p1 += __bfloat162float(q_row[d]) * __bfloat162float(k1_i[d]);
                p2 += __bfloat162float(q_row[d_pk_h + d]) * __bfloat162float(k2_i[d]);
            }
        }
        const float v1 = warp_reduce_sum(p1) * inv_sqrt_dpk;
        const float v2 = warp_reduce_sum(p2) * inv_sqrt_dpk;
        if (lane == 0) {
            s1[i] = v1;
            s2[i] = v2;
        }
    }
    __syncwarp();

    /* Parallel warp top-c selection on s1 and s2 (exact tie-break: smaller idx wins). */
    for (int c = 0; c < cand_w; ++c) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int i = lane; i < G; i += 32) {
            float v = s1[i];
            if (better_pair(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
        warp_argmax_pair(bv, bi);
        if (lane == 0) {
            top1_val[c] = bv;
            top1_idx[c] = bi;
            s1[bi] = -INFINITY;
        }
        __syncwarp();
    }
    for (int c = 0; c < cand_w; ++c) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int i = lane; i < G; i += 32) {
            float v = s2[i];
            if (better_pair(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
        warp_argmax_pair(bv, bi);
        if (lane == 0) {
            top2_val[c] = bv;
            top2_idx[c] = bi;
            s2[bi] = -INFINITY;
        }
        __syncwarp();
    }

    /* Exact top-m pairs from cand_w x cand_w (cand_w <= 16 -> <= 256 pairs, <= 8 per lane). */
    const int n_pairs = cand_w * cand_w;
    uint32_t used_mask = 0u;
    const size_t out_meta_base = ((size_t)bt * H_lt + h) * top_m;

    for (int a = 0; a < top_m; ++a) {
        float bscore = -FLT_MAX;
        int bslot = 0x7fffffff;
        int bp_local = -1;
        for (int bit = 0; bit < 8; ++bit) {
            const int p = lane + bit * 32;
            if (p >= n_pairs) break;
            if (used_mask & (1u << bit)) continue;
            const int ca = p / cand_w;
            const int cb = p - ca * cand_w;
            const float sc = top1_val[ca] + top2_val[cb];
            const int sl = top1_idx[ca] * G + top2_idx[cb];
            if (better_pair(sc, sl, bscore, bslot)) {
                bscore = sc;
                bslot = sl;
                bp_local = bit;
            }
        }
        float w_sc = bscore;
        int w_sl = bslot;
        warp_argmax_pair(w_sc, w_sl);
        if (bp_local >= 0 && bslot == w_sl) {
            used_mask |= (1u << bp_local);
        }
        if (lane == 0) {
            sel_score[a] = w_sc;
            sel_slot[a] = w_sl;
            top_slot[out_meta_base + a] = (int32_t)w_sl;
            top_i[out_meta_base + a] = (uint16_t)(w_sl / G);
            top_j[out_meta_base + a] = (uint16_t)(w_sl % G);
        }
        __syncwarp();
    }

    /* Stable softmax over top_m scores (top_m <= 16). */
    float sm_v = (lane < top_m) ? sel_score[lane] : -FLT_MAX;
    const float max_s = warp_reduce_max(sm_v);
    const float ex = (lane < top_m) ? expf(sm_v - max_s) : 0.0f;
    const float sum_ex = warp_reduce_sum(ex);
    const float wt = ex / sum_ex;
    if (lane < top_m) {
        sel_score[lane] = wt;
        top_w[out_meta_base + lane] = wt;
    }
    __syncwarp();

    /* Coalesced gather from dormant V_mem[h, slot_a, :]. */
    const int64_t slots_per_h = (int64_t)G * (int64_t)G;
    const __nv_bfloat16* v_h = v_mem + (size_t)h * (size_t)slots_per_h * d_v_lt;
    __nv_bfloat16* out_row = out_r + (size_t)bt * d_v_tot + h * d_v_lt;

    for (int d = lane; d < d_v_lt; d += 32) {
        float acc = 0.0f;
        for (int a = 0; a < top_m; ++a) {
            const int sl = sel_slot[a];
            acc += sel_score[a] * __bfloat162float(v_h[(size_t)sl * d_v_lt + d]);
        }
        out_row[d] = __float2bfloat16_rn(acc);
    }
}

/* Fast SMEM-cached lane-per-key Product-Key LTM forward (8 warps = 256 threads/block).
 * Loads k1_h and k2_h once per block into shared memory (bank-conflict-free stride d_pk_h+1)
 * and scores keys with zero warp shuffles. */
__global__ void __launch_bounds__(256) k_ltm_sparse_fwd_smem(
    int BT, int H_lt, int G, int d_pk_h, int d_v_lt, int top_m, int cand_w,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k1,
    const __nv_bfloat16* __restrict__ k2,
    const __nv_bfloat16* __restrict__ v_mem,
    __nv_bfloat16* __restrict__ out_r,
    int32_t* __restrict__ top_slot,
    uint16_t* __restrict__ top_i,
    uint16_t* __restrict__ top_j,
    float* __restrict__ top_w
) {
    extern __shared__ float smem[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bt = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= H_lt) return;

    const int d_pad = d_pk_h + 1;
    float* s_k1 = smem;
    float* s_k2 = s_k1 + (size_t)G * d_pad;
    float* s_q1 = s_k2 + (size_t)G * d_pad;
    float* s_q2 = s_q1 + (size_t)8 * d_pad;
    const int per_warp_floats = 2 * G + 4 * cand_w + 2 * top_m;
    float* ws = s_q2 + (size_t)8 * d_pad + (size_t)warp * per_warp_floats;

    const __nv_bfloat16* k1_h = k1 + (size_t)h * G * d_pk_h;
    const __nv_bfloat16* k2_h = k2 + (size_t)h * G * d_pk_h;
    const int total_k = G * d_pk_h;
    for (int idx = tid; idx < total_k; idx += 256) {
        const int i = idx / d_pk_h;
        const int d = idx - i * d_pk_h;
        s_k1[(size_t)i * d_pad + d] = __bfloat162float(k1_h[idx]);
        s_k2[(size_t)i * d_pad + d] = __bfloat162float(k2_h[idx]);
    }
    __syncthreads();
    if (bt >= BT) return;

    float* s1 = ws;
    float* s2 = s1 + G;
    float* top1_val = s2 + G;
    float* top2_val = top1_val + cand_w;
    int* top1_idx = reinterpret_cast<int*>(top2_val + cand_w);
    int* top2_idx = top1_idx + cand_w;
    float* sel_score = reinterpret_cast<float*>(top2_idx + cand_w);
    int* sel_slot = reinterpret_cast<int*>(sel_score + top_m);

    const int d_k_head = 2 * d_pk_h;
    const int d_k_tot = H_lt * d_k_head;
    const int d_v_tot = H_lt * d_v_lt;
    const float inv_sqrt_dpk = rsqrtf((float)d_pk_h);

    const __nv_bfloat16* q_row = q + (size_t)bt * d_k_tot + h * d_k_head;
    float* q1_w = s_q1 + (size_t)warp * d_pad;
    float* q2_w = s_q2 + (size_t)warp * d_pad;
    for (int d = lane; d < d_pk_h; d += 32) {
        q1_w[d] = __bfloat162float(q_row[d]);
        q2_w[d] = __bfloat162float(q_row[d_pk_h + d]);
    }
    __syncwarp();

    for (int i = lane; i < G; i += 32) {
        const float* k1_i = s_k1 + (size_t)i * d_pad;
        const float* k2_i = s_k2 + (size_t)i * d_pad;
        float p1 = 0.0f, p2 = 0.0f;
        for (int d = 0; d < d_pk_h; ++d) {
            p1 += q1_w[d] * k1_i[d];
            p2 += q2_w[d] * k2_i[d];
        }
        s1[i] = p1 * inv_sqrt_dpk;
        s2[i] = p2 * inv_sqrt_dpk;
    }
    __syncwarp();

    for (int c = 0; c < cand_w; ++c) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int i = lane; i < G; i += 32) {
            float v = s1[i];
            if (better_pair(v, i, bv, bi)) { bv = v; bi = i; }
        }
        warp_argmax_pair(bv, bi);
        if (lane == 0) { top1_val[c] = bv; top1_idx[c] = bi; s1[bi] = -INFINITY; }
        __syncwarp();
    }
    for (int c = 0; c < cand_w; ++c) {
        float bv = -FLT_MAX;
        int bi = 0x7fffffff;
        for (int i = lane; i < G; i += 32) {
            float v = s2[i];
            if (better_pair(v, i, bv, bi)) { bv = v; bi = i; }
        }
        warp_argmax_pair(bv, bi);
        if (lane == 0) { top2_val[c] = bv; top2_idx[c] = bi; s2[bi] = -INFINITY; }
        __syncwarp();
    }

    const int n_pairs = cand_w * cand_w;
    uint32_t used_mask = 0u;
    const size_t out_meta_base = ((size_t)bt * H_lt + h) * top_m;

    for (int a = 0; a < top_m; ++a) {
        float bscore = -FLT_MAX;
        int bslot = 0x7fffffff;
        int bp_local = -1;
        for (int bit = 0; bit < 8; ++bit) {
            const int p = lane + bit * 32;
            if (p >= n_pairs) break;
            if (used_mask & (1u << bit)) continue;
            const int ca = p / cand_w;
            const int cb = p - ca * cand_w;
            const float sc = top1_val[ca] + top2_val[cb];
            const int sl = top1_idx[ca] * G + top2_idx[cb];
            if (better_pair(sc, sl, bscore, bslot)) { bscore = sc; bslot = sl; bp_local = bit; }
        }
        float w_sc = bscore;
        int w_sl = bslot;
        warp_argmax_pair(w_sc, w_sl);
        if (bp_local >= 0 && bslot == w_sl) used_mask |= (1u << bp_local);
        if (lane == 0) {
            sel_score[a] = w_sc;
            sel_slot[a] = w_sl;
            top_slot[out_meta_base + a] = (int32_t)w_sl;
            top_i[out_meta_base + a] = (uint16_t)(w_sl / G);
            top_j[out_meta_base + a] = (uint16_t)(w_sl % G);
        }
        __syncwarp();
    }

    float sm_v = (lane < top_m) ? sel_score[lane] : -FLT_MAX;
    const float max_s = warp_reduce_max(sm_v);
    const float ex = (lane < top_m) ? expf(sm_v - max_s) : 0.0f;
    const float sum_ex = warp_reduce_sum(ex);
    const float wt = ex / sum_ex;
    if (lane < top_m) {
        sel_score[lane] = wt;
        top_w[out_meta_base + lane] = wt;
    }
    __syncwarp();

    const int64_t slots_per_h = (int64_t)G * (int64_t)G;
    const __nv_bfloat16* v_h = v_mem + (size_t)h * (size_t)slots_per_h * d_v_lt;
    __nv_bfloat16* out_row = out_r + (size_t)bt * d_v_tot + h * d_v_lt;

    for (int d = lane; d < d_v_lt; d += 32) {
        float acc = 0.0f;
        for (int a = 0; a < top_m; ++a) {
            const int sl = sel_slot[a];
            acc += sel_score[a] * __bfloat162float(v_h[(size_t)sl * d_v_lt + d]);
        }
        out_row[d] = __float2bfloat16_rn(acc);
    }
}

__global__ void __launch_bounds__(128) k_ltm_sparse_bwd(
    int BT, int H_lt, int G, int d_pk_h, int d_v_lt, int top_m,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k1,
    const __nv_bfloat16* __restrict__ k2,
    const __nv_bfloat16* __restrict__ v_mem,
    const int32_t* __restrict__ top_slot,
    const uint16_t* __restrict__ top_i,
    const uint16_t* __restrict__ top_j,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ d_out_r,
    __nv_bfloat16* __restrict__ d_q,
    float* __restrict__ d_k1_f32,
    float* __restrict__ d_k2_f32,
    float* __restrict__ d_v_mem_f32
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int bt = blockIdx.x * 4 + warp;
    const int h = blockIdx.y;
    if (h >= H_lt || bt >= BT) return;

    const int d_k_head = 2 * d_pk_h;
    const int d_k_tot = H_lt * d_k_head;
    const int d_v_tot = H_lt * d_v_lt;
    const float inv_sqrt_dpk = rsqrtf((float)d_pk_h);
    const int64_t slots_per_h = (int64_t)G * (int64_t)G;

    const size_t meta_base = ((size_t)bt * H_lt + h) * top_m;
    const __nv_bfloat16* q_row = q + (size_t)bt * d_k_tot + h * d_k_head;
    __nv_bfloat16* dq_row = d_q + (size_t)bt * d_k_tot + h * d_k_head;
    const __nv_bfloat16* dr_row = d_out_r + (size_t)bt * d_v_tot + h * d_v_lt;
    const __nv_bfloat16* k1_h = k1 + (size_t)h * G * d_pk_h;
    const __nv_bfloat16* k2_h = k2 + (size_t)h * G * d_pk_h;
    float* dk1_h = d_k1_f32 + (size_t)h * G * d_pk_h;
    float* dk2_h = d_k2_f32 + (size_t)h * G * d_pk_h;
    const __nv_bfloat16* v_h = v_mem + (size_t)h * (size_t)slots_per_h * d_v_lt;
    float* dv_h = d_v_mem_f32 + (size_t)h * (size_t)slots_per_h * d_v_lt;

    /* Pass 1: dot_wdw = sum_a w_a * dot(d_r, v_a). */
    float dw_cache = 0.0f;
    float dot_wdw = 0.0f;
    for (int a = 0; a < top_m; ++a) {
        const int sl = top_slot[meta_base + a];
        const float wa = top_w[meta_base + a];
        const __nv_bfloat16* v_row = v_h + (size_t)sl * d_v_lt;
        float p = 0.0f;
        for (int d = lane; d < d_v_lt; d += 32) {
            p += __bfloat162float(dr_row[d]) * __bfloat162float(v_row[d]);
        }
        const float dw = warp_reduce_sum(p);
        if (lane == a) dw_cache = dw;
        dot_wdw += wa * dw;
    }

    float q1_0 = 0.0f, q1_1 = 0.0f, q2_0 = 0.0f, q2_1 = 0.0f;
    float dq1_0 = 0.0f, dq1_1 = 0.0f, dq2_0 = 0.0f, dq2_1 = 0.0f;
    const bool reg_q = (d_pk_h <= 64);
    if (reg_q) {
        if (lane < d_pk_h) {
            q1_0 = __bfloat162float(q_row[lane]);
            q2_0 = __bfloat162float(q_row[d_pk_h + lane]);
        }
        if (lane + 32 < d_pk_h) {
            q1_1 = __bfloat162float(q_row[lane + 32]);
            q2_1 = __bfloat162float(q_row[d_pk_h + lane + 32]);
        }
    }

    /* Pass 2: sparse atomicAdd ONLY into touched m rows of d_v_mem, d_k1, d_k2. */
    for (int a = 0; a < top_m; ++a) {
        const int sl = top_slot[meta_base + a];
        const int ii = (int)top_i[meta_base + a];
        const int jj = (int)top_j[meta_base + a];
        const float wa = top_w[meta_base + a];
        const float dw_a = __shfl_sync(0xffffffffu, dw_cache, a);
        const float scaled = wa * (dw_a - dot_wdw) * inv_sqrt_dpk;

        float* dv_row = dv_h + (size_t)sl * d_v_lt;
        for (int d = lane; d < d_v_lt; d += 32) {
            const float g = wa * __bfloat162float(dr_row[d]);
            if (g != 0.0f) atomicAdd(&dv_row[d], g);
        }

        const __nv_bfloat16* k1_r = k1_h + (size_t)ii * d_pk_h;
        const __nv_bfloat16* k2_r = k2_h + (size_t)jj * d_pk_h;
        float* dk1_r = dk1_h + (size_t)ii * d_pk_h;
        float* dk2_r = dk2_h + (size_t)jj * d_pk_h;

        if (reg_q) {
            if (lane < d_pk_h) {
                dq1_0 += scaled * __bfloat162float(k1_r[lane]);
                dq2_0 += scaled * __bfloat162float(k2_r[lane]);
                if (scaled != 0.0f) {
                    atomicAdd(&dk1_r[lane], scaled * q1_0);
                    atomicAdd(&dk2_r[lane], scaled * q2_0);
                }
            }
            if (lane + 32 < d_pk_h) {
                dq1_1 += scaled * __bfloat162float(k1_r[lane + 32]);
                dq2_1 += scaled * __bfloat162float(k2_r[lane + 32]);
                if (scaled != 0.0f) {
                    atomicAdd(&dk1_r[lane + 32], scaled * q1_1);
                    atomicAdd(&dk2_r[lane + 32], scaled * q2_1);
                }
            }
        } else {
            for (int d = lane; d < d_pk_h; d += 32) {
                if (scaled != 0.0f) {
                    atomicAdd(&dk1_r[d], scaled * __bfloat162float(q_row[d]));
                    atomicAdd(&dk2_r[d], scaled * __bfloat162float(q_row[d_pk_h + d]));
                }
            }
        }
    }

    if (reg_q) {
        if (lane < d_pk_h) {
            dq_row[lane] = __float2bfloat16_rn(dq1_0);
            dq_row[d_pk_h + lane] = __float2bfloat16_rn(dq2_0);
        }
        if (lane + 32 < d_pk_h) {
            dq_row[lane + 32] = __float2bfloat16_rn(dq1_1);
            dq_row[d_pk_h + lane + 32] = __float2bfloat16_rn(dq2_1);
        }
    } else {
        for (int d = lane; d < d_pk_h; d += 32) {
            float dq1 = 0.0f, dq2 = 0.0f;
            for (int a = 0; a < top_m; ++a) {
                const int ii = (int)top_i[meta_base + a];
                const int jj = (int)top_j[meta_base + a];
                const float wa = top_w[meta_base + a];
                const float dw_a = __shfl_sync(0xffffffffu, dw_cache, a);
                const float scaled = wa * (dw_a - dot_wdw) * inv_sqrt_dpk;
                dq1 += scaled * __bfloat162float(k1_h[(size_t)ii * d_pk_h + d]);
                dq2 += scaled * __bfloat162float(k2_h[(size_t)jj * d_pk_h + d]);
            }
            dq_row[d] = __float2bfloat16_rn(dq1);
            dq_row[d_pk_h + d] = __float2bfloat16_rn(dq2);
        }
    }
}

/* ============================================================================
 * Effort Gate, Input Pack/Unpack, ODE & Integrate-and-Fire Pop Gate
 * ============================================================================ */

__device__ __forceinline__ float clock_phase_val(int idx, int d_phase, int k, int k_max) {
    float tau = (float)k / (float)k_max;
    if (tau > 1.0f) tau = 1.0f;
    if (d_phase == 2) {
        return (idx == 0) ? __sinf(kPi * tau) : __cosf(kPi * tau);
    }
    if (idx == 0) return tau;
    const int p = (idx - 1) >> 1;
    const float freq = 2.0f * kPi * (float)(1u << p);
    return ((idx - 1) & 1) == 0 ? __sinf(freq * tau) : __cosf(freq * tau);
}

__global__ void __launch_bounds__(256) k_effort_fwd(
    int BT, int d_z, int d_v, int d_phase, int k, int k_max,
    const __nv_bfloat16* __restrict__ z_hat,
    const __nv_bfloat16* __restrict__ r_ep,
    const float* __restrict__ w_e,
    const float* __restrict__ b_e,
    float* __restrict__ out_effort
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const int d_eff = d_z + d_v + d_phase;
    const __nv_bfloat16* zh = z_hat + (size_t)bt * d_z;
    const __nv_bfloat16* re = r_ep + (size_t)bt * d_v;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d_eff; i += blockDim.x) {
        float x;
        if (i < d_z) x = __bfloat162float(zh[i]);
        else if (i < d_z + d_v) x = __bfloat162float(re[i - d_z]);
        else x = clock_phase_val(i - d_z - d_v, d_phase, k, k_max);
        acc += w_e[i] * x;
    }
    acc = block_reduce_sum<8>(acc);
    if (threadIdx.x == 0) out_effort[bt] = sigmoid_f32(acc + *b_e);
}

__global__ void __launch_bounds__(256) k_pack_ode_inp(
    int BT, int d_z, int d_v, int d_phase, int d_inp_pad, int k, int k_max,
    const __nv_bfloat16* __restrict__ z_hat,
    const __nv_bfloat16* __restrict__ r_ep,
    const __nv_bfloat16* __restrict__ r_lt_raw,
    const float* __restrict__ effort,
    __nv_bfloat16* __restrict__ out_inp_pad
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const int d_inp = d_z + 2 * d_v + d_phase;
    const float eff = effort[bt];
    const __nv_bfloat16* zh = z_hat + (size_t)bt * d_z;
    const __nv_bfloat16* re = r_ep + (size_t)bt * d_v;
    const __nv_bfloat16* rl = r_lt_raw + (size_t)bt * d_v;
    __nv_bfloat16* dst = out_inp_pad + (size_t)bt * d_inp_pad;
    for (int i = threadIdx.x; i < d_inp_pad; i += blockDim.x) {
        float v = 0.0f;
        if (i < d_z) v = __bfloat162float(zh[i]);
        else if (i < d_z + d_v) v = __bfloat162float(re[i - d_z]);
        else if (i < d_z + 2 * d_v) v = eff * __bfloat162float(rl[i - d_z - d_v]);
        else if (i < d_inp) v = clock_phase_val(i - d_z - 2 * d_v, d_phase, k, k_max);
        dst[i] = __float2bfloat16_rn(v);
    }
}

__global__ void __launch_bounds__(256) k_unpack_inp_and_effort_bwd(
    int BT, int d_z, int d_v, int d_phase, int d_inp_pad, int k, int k_max,
    const __nv_bfloat16* __restrict__ d_inp_pad_ptr,
    const __nv_bfloat16* __restrict__ z_hat,
    const __nv_bfloat16* __restrict__ r_ep,
    const __nv_bfloat16* __restrict__ r_lt_raw,
    const float* __restrict__ effort,
    const float* __restrict__ d_effort_loss,
    const float* __restrict__ w_e,
    __nv_bfloat16* __restrict__ d_zhat,
    __nv_bfloat16* __restrict__ d_rep,
    __nv_bfloat16* __restrict__ d_rlt_raw,
    float* __restrict__ d_w_e,
    float* __restrict__ d_b_e
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const __nv_bfloat16* di = d_inp_pad_ptr + (size_t)bt * d_inp_pad;
    const __nv_bfloat16* rl = r_lt_raw + (size_t)bt * d_v;
    const float eff = effort[bt];
    float de_dot = 0.0f;
    for (int i = threadIdx.x; i < d_v; i += blockDim.x) {
        const float d_rlt = __bfloat162float(di[d_z + d_v + i]);
        de_dot += d_rlt * __bfloat162float(rl[i]);
        d_rlt_raw[(size_t)bt * d_v + i] = __float2bfloat16_rn(eff * d_rlt);
    }
    de_dot = block_reduce_sum<8>(de_dot);
    const float d_eff_tot = d_effort_loss[bt] + de_dot;
    const float d_eff_logit = d_eff_tot * eff * (1.0f - eff);

    if (threadIdx.x == 0 && d_eff_logit != 0.0f) {
        atomicAdd(d_b_e, d_eff_logit);
    }
    const __nv_bfloat16* zh = z_hat + (size_t)bt * d_z;
    const __nv_bfloat16* re = r_ep + (size_t)bt * d_v;
    for (int i = threadIdx.x; i < d_z; i += blockDim.x) {
        const float x = __bfloat162float(zh[i]);
        if (d_eff_logit != 0.0f) atomicAdd(&d_w_e[i], d_eff_logit * x);
        d_zhat[(size_t)bt * d_z + i] = __float2bfloat16_rn(__bfloat162float(di[i]) + d_eff_logit * w_e[i]);
    }
    for (int i = threadIdx.x; i < d_v; i += blockDim.x) {
        const float x = __bfloat162float(re[i]);
        if (d_eff_logit != 0.0f) atomicAdd(&d_w_e[d_z + i], d_eff_logit * x);
        d_rep[(size_t)bt * d_v + i] = __float2bfloat16_rn(__bfloat162float(di[d_z + i]) + d_eff_logit * w_e[d_z + i]);
    }
    for (int i = threadIdx.x; i < d_phase; i += blockDim.x) {
        const float x = clock_phase_val(i, d_phase, k, k_max);
        if (d_eff_logit != 0.0f) atomicAdd(&d_w_e[d_z + d_v + i], d_eff_logit * x);
    }
}

__global__ void __launch_bounds__(256) k_ode_fire_fwd(
    int BT, int d_z, float settle_eps,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ cand_pre,
    const __nv_bfloat16* __restrict__ gate_pre,
    const float* __restrict__ w_pop,
    const float* __restrict__ log_gamma,
    const float* __restrict__ b_pop,
    __nv_bfloat16* __restrict__ cand_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* __restrict__ z_next_out,
    float* __restrict__ dz_norm_out,
    float* __restrict__ z_norm_out,
    float* __restrict__ settle_out,
    float* __restrict__ hazard_out
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t base = (size_t)bt * d_z;
    float dz_sq = 0.0f, z_sq = 0.0f, pop_dot = 0.0f;
    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        const float zi = __bfloat162float(z_in[base + d]);
        const float c = tanhf(__bfloat162float(cand_pre[base + d]));
        const float g = sigmoid_f32(__bfloat162float(gate_pre[base + d]));
        const float dz = g * (c - zi);
        const float zn = zi + dz;
        cand_out[base + d] = __float2bfloat16_rn(c);
        gate_out[base + d] = __float2bfloat16_rn(g);
        dz_out[base + d] = __float2bfloat16_rn(dz);
        z_next_out[base + d] = __float2bfloat16_rn(zn);
        dz_sq += dz * dz;
        z_sq += zi * zi;
        pop_dot += w_pop[d] * zn;
    }
    dz_sq = block_reduce_sum<8>(dz_sq);
    z_sq = block_reduce_sum<8>(z_sq);
    pop_dot = block_reduce_sum<8>(pop_dot);
    if (threadIdx.x == 0) {
        const float dz_n = sqrtf(dz_sq);
        const float z_n = sqrtf(z_sq);
        const float settle = dz_n / (z_n + settle_eps);
        const float gamma = expf(*log_gamma);
        const float pop_logit = pop_dot - gamma * settle + *b_pop;
        dz_norm_out[bt] = dz_n;
        z_norm_out[bt] = z_n;
        settle_out[bt] = settle;
        hazard_out[bt] = sigmoid_f32(pop_logit);
    }
}

__global__ void __launch_bounds__(256) k_ode_fire_bwd(
    int BT, int d_z, float settle_eps,
    const __nv_bfloat16* __restrict__ z_in,
    const __nv_bfloat16* __restrict__ cand,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ dz,
    const __nv_bfloat16* __restrict__ z_next,
    const float* __restrict__ dz_norm,
    const float* __restrict__ z_norm,
    const float* __restrict__ settle,
    const float* __restrict__ hazard,
    const float* __restrict__ w_pop,
    const float* __restrict__ log_gamma,
    const __nv_bfloat16* __restrict__ d_z_next_in,
    const float* __restrict__ d_hazard,
    __nv_bfloat16* __restrict__ d_cand_pre,
    __nv_bfloat16* __restrict__ d_gate_pre,
    __nv_bfloat16* __restrict__ d_z_in,
    float* __restrict__ d_w_pop,
    float* __restrict__ d_log_gamma,
    float* __restrict__ d_b_pop
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t base = (size_t)bt * d_z;
    const float h = hazard[bt];
    const float dh = d_hazard[bt];
    const float d_pop_logit = (dh != 0.0f) ? (dh * h * (1.0f - h)) : 0.0f;
    const float gamma = expf(*log_gamma);
    const float set_v = settle[bt];
    const float d_settle = -gamma * d_pop_logit;
    const float denom = z_norm[bt] + settle_eps;
    const float dzn = dz_norm[bt];
    const float zn = z_norm[bt];
    const float scale_dz = (d_settle != 0.0f && dzn > 0.0f) ? (d_settle / (denom * dzn)) : 0.0f;
    const float scale_z = (d_settle != 0.0f && zn > 0.0f) ? (-d_settle * set_v / (denom * zn)) : 0.0f;

    if (threadIdx.x == 0 && d_pop_logit != 0.0f) {
        atomicAdd(d_log_gamma, d_pop_logit * (-gamma * set_v));
        atomicAdd(d_b_pop, d_pop_logit);
    }

    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        const float znext_d = __bfloat162float(z_next[base + d]);
        if (d_pop_logit != 0.0f) atomicAdd(&d_w_pop[d], d_pop_logit * znext_d);
        const float dzn_tot = __bfloat162float(d_z_next_in[base + d]) + d_pop_logit * w_pop[d];
        const float dz_val = __bfloat162float(dz[base + d]);
        const float zi = __bfloat162float(z_in[base + d]);
        const float c = __bfloat162float(cand[base + d]);
        const float g = __bfloat162float(gate[base + d]);

        const float d_dz_d = dzn_tot + scale_dz * dz_val;
        const float d_cand = d_dz_d * g;
        const float d_gate = d_dz_d * (c - zi);
        const float d_zi = dzn_tot + scale_z * zi - d_dz_d * g;

        d_cand_pre[base + d] = __float2bfloat16_rn(d_cand * (1.0f - c * c));
        d_gate_pre[base + d] = __float2bfloat16_rn(d_gate * g * (1.0f - g));
        d_z_in[base + d] = __float2bfloat16_rn(d_zi);
    }
}

/* ============================================================================
 * Expected-Pop Survival + Metabolic Cross-Entropy Loss
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_ce_fwd_tick(
    int BT, int V,
    const __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    float* __restrict__ ce_out,
    float* __restrict__ lse_out,
    uint32_t* __restrict__ pred_out
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const __nv_bfloat16* row = logits + (size_t)bt * V;
    float local_max = -FLT_MAX;
    int local_arg = 0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float lv = __bfloat162float(row[v]);
        if (better_pair(lv, v, local_max, local_arg)) {
            local_max = lv;
            local_arg = v;
        }
    }
    /* Warp/block argmax + max. */
    __shared__ float s_max[8];
    __shared__ int s_arg[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float wm = local_max;
    int wa = local_arg;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, wm, off);
        int oa = __shfl_xor_sync(0xffffffffu, wa, off);
        if (better_pair(om, oa, wm, wa)) {
            wm = om;
            wa = oa;
        }
    }
    if (lane == 0) { s_max[warp] = wm; s_arg[warp] = wa; }
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_max[lane] : -FLT_MAX;
        int ba = (lane < 8) ? s_arg[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, bm, off);
            int oa = __shfl_xor_sync(0xffffffffu, ba, off);
            if (better_pair(om, oa, bm, ba)) {
                bm = om;
                ba = oa;
            }
        }
        if (lane == 0) { s_max[0] = bm; s_arg[0] = ba; }
    }
    __syncthreads();
    const float max_l = s_max[0];
    float sum_e = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        sum_e += expf(__bfloat162float(row[v]) - max_l);
    }
    sum_e = block_reduce_sum<8>(sum_e);
    if (threadIdx.x == 0) {
        const float lse = max_l + logf(sum_e);
        lse_out[bt] = lse;
        pred_out[bt] = (uint32_t)s_arg[0];
        const uint32_t tgt = targets[bt];
        if (tgt != OSAI_QUARTZ_IGNORE_TARGET && tgt < (uint32_t)V) {
            ce_out[bt] = lse - __bfloat162float(row[tgt]);
        } else {
            ce_out[bt] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(256) k_ce_bwd_inplace(
    int BT, int V, float loss_scale,
    const __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ lse,
    const float* __restrict__ p_pop,
    __nv_bfloat16* __restrict__ d_logits
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const uint32_t tgt = targets[bt];
    const size_t base = (size_t)bt * V;
    if (tgt == OSAI_QUARTZ_IGNORE_TARGET || tgt >= (uint32_t)V) {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            d_logits[base + v] = __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const float lse_v = lse[bt];
    const float d_ce = loss_scale * p_pop[bt];
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        const float prob = expf(__bfloat162float(logits[base + v]) - lse_v);
        const float ind = ((uint32_t)v == tgt) ? 1.0f : 0.0f;
        d_logits[base + v] = __float2bfloat16_rn(d_ce * (prob - ind));
    }
}

/* Metrics layout in device double[8]:
 * [0]=loss, [1]=ce, [2]=ticks, [3]=effort, [4]=settle, [5]=correct, [6]=active, [7]=grad_sq_norm */
__global__ void __launch_bounds__(256) k_survival_and_loss_bwd(
    int BT, int k_max, float beta_tick, float beta_effort, float pop_threshold,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ hazard_all,   /* [k_max, BT] */
    const float* __restrict__ effort_all,   /* [k_max, BT] */
    const float* __restrict__ settle_all,   /* [k_max, BT] */
    const float* __restrict__ ce_all,       /* [k_max, BT] */
    const uint32_t* __restrict__ pred_all,  /* [k_max, BT] */
    float* __restrict__ survival_all,       /* [k_max, BT] */
    float* __restrict__ p_pop_all,          /* [k_max, BT] */
    float* __restrict__ d_effort_loss_all,  /* [k_max, BT] */
    float* __restrict__ d_h_all,            /* [k_max, BT] */
    double* __restrict__ metrics_d8         /* zeroed before call */
) {
    const int bt = blockIdx.x * blockDim.x + threadIdx.x;
    double l_loss = 0.0, l_ce = 0.0, l_ticks = 0.0, l_eff = 0.0, l_set = 0.0, l_corr = 0.0, l_act = 0.0;

    if (bt < BT) {
        float s = 1.0f;
        for (int k = 0; k < k_max; ++k) {
            const size_t idx = (size_t)k * BT + bt;
            survival_all[idx] = s;
            const float hk = hazard_all[idx];
            if (k + 1 < k_max) {
                p_pop_all[idx] = s * hk;
                s = s * (1.0f - hk);
            } else {
                p_pop_all[idx] = s;
            }
        }

        const uint32_t tgt = targets[bt];
        if (tgt != OSAI_QUARTZ_IGNORE_TARGET) {
            l_act = 1.0;
            float ce_pos = 0.0f, tk_pos = 0.0f, ef_pos = 0.0f, st_pos = 0.0f;
            int pop_k = k_max - 1;
            bool popped = false;
            for (int k = 0; k < k_max; ++k) {
                const size_t idx = (size_t)k * BT + bt;
                const float surv_k = survival_all[idx];
                const float ppop_k = p_pop_all[idx];
                const float ce_k = ce_all[idx];
                const float ef_k = effort_all[idx];
                const float st_k = settle_all[idx];
                ce_pos += ppop_k * ce_k;
                tk_pos += ppop_k * (float)(k + 1);
                ef_pos += surv_k * ef_k;
                st_pos += ppop_k * st_k;
                if (!popped) {
                    const float s_next = (k + 1 < k_max) ? survival_all[(size_t)(k + 1) * BT + bt] : 0.0f;
                    if (1.0f - s_next >= pop_threshold) {
                        pop_k = k;
                        popped = true;
                    }
                }
                d_effort_loss_all[idx] = beta_effort * surv_k;
            }
            if (pred_all[(size_t)pop_k * BT + bt] == tgt) l_corr = 1.0;
            l_ce = ce_pos;
            l_ticks = tk_pos;
            l_eff = ef_pos;
            l_set = st_pos;
            l_loss = ce_pos + beta_tick * tk_pos + beta_effort * ef_pos;

            const size_t last_idx = (size_t)(k_max - 1) * BT + bt;
            const float d_p_last = ce_all[last_idx] + beta_tick * (float)k_max;
            const float d_s_last = beta_effort * effort_all[last_idx];
            float d_s_carry = d_p_last + d_s_last;
            d_h_all[last_idx] = 0.0f;
            for (int k = k_max - 2; k >= 0; --k) {
                const size_t idx = (size_t)k * BT + bt;
                const float d_pk = ce_all[idx] + beta_tick * (float)(k + 1);
                const float d_sk = beta_effort * effort_all[idx];
                const float hk = hazard_all[idx];
                const float surv_k = survival_all[idx];
                d_h_all[idx] = (d_pk - d_s_carry) * surv_k;
                d_s_carry = d_sk + d_pk * hk + d_s_carry * (1.0f - hk);
            }
        } else {
            for (int k = 0; k < k_max; ++k) {
                const size_t idx = (size_t)k * BT + bt;
                d_effort_loss_all[idx] = 0.0f;
                d_h_all[idx] = 0.0f;
            }
        }
    }

    /* Block-reduce FP64 metrics cleanly. */
    l_loss = block_reduce_sum<8>((float)l_loss);
    l_ce = block_reduce_sum<8>((float)l_ce);
    l_ticks = block_reduce_sum<8>((float)l_ticks);
    l_eff = block_reduce_sum<8>((float)l_eff);
    l_set = block_reduce_sum<8>((float)l_set);
    l_corr = block_reduce_sum<8>((float)l_corr);
    l_act = block_reduce_sum<8>((float)l_act);
    if (threadIdx.x == 0 && l_act > 0.0) {
        atomic_add_f64(&metrics_d8[0], l_loss);
        atomic_add_f64(&metrics_d8[1], l_ce);
        atomic_add_f64(&metrics_d8[2], l_ticks);
        atomic_add_f64(&metrics_d8[3], l_eff);
        atomic_add_f64(&metrics_d8[4], l_set);
        atomic_add_f64(&metrics_d8[5], l_corr);
        atomic_add_f64(&metrics_d8[6], l_act);
    }
}

__global__ void k_scale_slice_f32(const float* __restrict__ src, float* __restrict__ dst, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * s;
}

__global__ void __launch_bounds__(256) k_grad_sq_norm_f32(
    const float* __restrict__ g, size_t n, double* __restrict__ out_sq
) {
    double s = 0.0;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        const double gv = (double)g[i];
        s += gv * gv;
    }
    __shared__ double sm[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (warp == 0) {
        double w = (lane < 8) ? sm[lane] : 0.0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
        if (lane == 0 && w > 0.0) atomic_add_f64(out_sq, w);
    }
}

__global__ void __launch_bounds__(256) k_adamw_update_f32_bf16(
    float* __restrict__ w,
    __nv_bfloat16* __restrict__ w_bf16, /* optional */
    const float* __restrict__ g_buf,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    size_t n,
    float lr, float beta1, float beta2, float eps,
    float wd, float max_grad_norm,
    float inv_bc1, float inv_bc2,
    const double* __restrict__ grad_sq_norm_ptr
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gnorm = (float)sqrt(*grad_sq_norm_ptr);
    const float clip = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;
    const float g = g_buf[i] * clip;
    float mv = beta1 * m_buf[i] + (1.0f - beta1) * g;
    float vv = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
    m_buf[i] = mv;
    v_buf[i] = vv;
    const float m_hat = mv * inv_bc1;
    const float v_hat = vv * inv_bc2;
    float wv = w[i];
    if (wd != 0.0f) wv -= lr * wd * wv;
    wv -= lr * m_hat / (sqrtf(v_hat) + eps);
    w[i] = wv;
    if (w_bf16) w_bf16[i] = __float2bfloat16_rn(wv);
}

/* ============================================================================
 * Context Definition & Allocation
 * ============================================================================ */

struct ParamTensor {
    float* f32 = nullptr;
    __nv_bfloat16* bf16 = nullptr; /* working BF16 copy for GEMM/kernel params */
    float* grad = nullptr;
    float* m = nullptr;
    float* v = nullptr;
    size_t phys_len = 0;   /* includes alignment padding on w_c1/w_g */
    size_t log_len = 0;    /* logical unpadded param count */
    int rows = 0;
    int log_cols = 0;
    int phys_cols = 0;
    bool apply_wd = false;
    bool needs_bf16 = false;
};

} /* anonymous namespace */

struct OsaiQuartzCtx {
    OsaiQuartzConfig cfg{};
    int d_pk_h = 0;
    int d_v_lt = 0;
    int d_k_h_ep = 0;
    int d_v_h_ep = 0;
    int d_eff_in = 0;
    int d_inp = 0;
    int d_inp_pad = 0;
    int cand_w = 0;
    int max_bt = 0;
    uint64_t step_count = 0;
    uint64_t vram_bytes = 0;
    int last_active_tokens = 0;

    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;

    /* Dynamic FP8 scratch & scale state (pre-allocated, zero runtime mallocs). */
    size_t fp8_scratch_bytes = 0;
    size_t out_bf16_scratch_elems = 0;
    uint8_t* fp8_a = nullptr;
    uint8_t* fp8_b = nullptr;
    uint8_t* fp8_a_tr = nullptr;
    uint8_t* fp8_b_tr = nullptr;
    __nv_bfloat16* lin_tmp_bf16 = nullptr;
    float* fp8_amax_a = nullptr;
    float* fp8_amax_b = nullptr;
    float* fp8_amax_c = nullptr;
    float* fp8_scale_a = nullptr;
    float* fp8_scale_b = nullptr;
    float* fp8_scale_c = nullptr;
    float* fp8_inv_a = nullptr;
    float* fp8_inv_b = nullptr;
    float* fp8_inv_c = nullptr;

    /* Parameters */
    ParamTensor params[OQ_PARAM_COUNT];

    /* Batch inputs/targets + metrics */
    uint32_t* d_inputs = nullptr;
    uint32_t* d_targets = nullptr;
    double* d_metrics = nullptr; /* 8 doubles */
    float* d_loss_scale_tmp = nullptr;

    /* Echo caches [max_bt, ...] */
    __nv_bfloat16* e_bf16 = nullptr;
    float* s_all_f32 = nullptr;       /* [max_bt, n_scales, d_mem] */
    __nv_bfloat16* bind_in_bf16 = nullptr;
    __nv_bfloat16* u_pre_bf16 = nullptr;
    __nv_bfloat16* u_bf16 = nullptr;
    __nv_bfloat16* tape_k_bf16 = nullptr;
    __nv_bfloat16* tape_v_bf16 = nullptr;
    __nv_bfloat16* z0_bf16 = nullptr;

    /* Per-tick saved activations [k_max, max_bt, ...] */
    __nv_bfloat16* tk_z_in = nullptr;
    __nv_bfloat16* tk_z_hat = nullptr;
    float* tk_inv_rms_z = nullptr;
    __nv_bfloat16* tk_q_ep = nullptr;
    float* tk_ep_lse = nullptr;       /* [k_max, max_batch, h_ep, max_seq_len] */
    __nv_bfloat16* tk_r_ep = nullptr;
    float* tk_effort = nullptr;
    __nv_bfloat16* tk_q_lt = nullptr;
    int32_t* tk_ltm_slot = nullptr;
    uint16_t* tk_ltm_i = nullptr;
    uint16_t* tk_ltm_j = nullptr;
    float* tk_ltm_w = nullptr;
    __nv_bfloat16* tk_r_lt_raw = nullptr;
    __nv_bfloat16* tk_inp_pad = nullptr;
    __nv_bfloat16* tk_ode_h_pre = nullptr; /* only if d_ode > 0 */
    __nv_bfloat16* tk_cand = nullptr;
    __nv_bfloat16* tk_gate = nullptr;
    __nv_bfloat16* tk_dz = nullptr;
    __nv_bfloat16* tk_z_next = nullptr;
    float* tk_dz_norm = nullptr;
    float* tk_z_norm = nullptr;
    float* tk_settle = nullptr;
    float* tk_hazard = nullptr;
    float* tk_survival = nullptr;
    float* tk_p_pop = nullptr;
    __nv_bfloat16* tk_z_out_hat = nullptr;
    float* tk_inv_rms_out = nullptr;
    float* tk_ce = nullptr;
    float* tk_lse_out = nullptr;
    uint32_t* tk_pred = nullptr;
    float* tk_d_effort_loss = nullptr;
    float* tk_d_h = nullptr;

    /* Shared forward/backward scratch */
    __nv_bfloat16* logits_tmp = nullptr;   /* [max_bt, vocab] */
    __nv_bfloat16* ode_h_tmp = nullptr;    /* [max_bt, d_ode] */
    __nv_bfloat16* cand_pre_tmp = nullptr;
    __nv_bfloat16* gate_pre_tmp = nullptr;
    float* ep_D_tmp = nullptr;             /* [max_batch, h_ep, max_seq_len] */
    float* d_tape_k_f32 = nullptr;
    float* d_tape_v_f32 = nullptr;
    __nv_bfloat16* d_tape_k_bf16 = nullptr;
    __nv_bfloat16* d_tape_v_bf16 = nullptr;
    __nv_bfloat16* d_z_carry = nullptr;
    __nv_bfloat16* d_z_in_tmp = nullptr;
    __nv_bfloat16* d_zhat_tmp = nullptr;
    __nv_bfloat16* d_z_out_hat_tmp = nullptr;
    __nv_bfloat16* d_cand_pre_tmp = nullptr;
    __nv_bfloat16* d_gate_pre_tmp = nullptr;
    __nv_bfloat16* d_ode_h_tmp = nullptr;
    __nv_bfloat16* d_ode_h_pre_tmp = nullptr;
    __nv_bfloat16* d_inp_pad_tmp = nullptr;
    __nv_bfloat16* d_rep_tmp = nullptr;
    __nv_bfloat16* d_rlt_raw_tmp = nullptr;
    __nv_bfloat16* d_qep_tmp = nullptr;
    __nv_bfloat16* d_qlt_tmp = nullptr;
    __nv_bfloat16* d_u_tmp = nullptr;
    __nv_bfloat16* d_bind_in_tmp = nullptr;
    float* d_e_f32 = nullptr;
    float* d_effort_scaled_tmp = nullptr;
    float* d_h_scaled_tmp = nullptr;

    /* Streaming 1-token FSM inference state */
    uint32_t* inf_tok = nullptr;
    __nv_bfloat16* inf_e = nullptr;
    float* inf_echo_state = nullptr;       /* [n_scales, d_mem] */
    __nv_bfloat16* inf_bind_in = nullptr;
    __nv_bfloat16* inf_u = nullptr;
    __nv_bfloat16* inf_tape_k = nullptr;   /* [max_seq_len, d_k] */
    __nv_bfloat16* inf_tape_v = nullptr;   /* [max_seq_len, d_v] */
    __nv_bfloat16* inf_z_cur = nullptr;
    __nv_bfloat16* inf_z_nxt = nullptr;
    __nv_bfloat16* inf_z_hat = nullptr;
    float* inf_inv_rms = nullptr;
    __nv_bfloat16* inf_q_ep = nullptr;
    __nv_bfloat16* inf_r_ep = nullptr;
    float* inf_effort = nullptr;
    __nv_bfloat16* inf_q_lt = nullptr;
    int32_t* inf_ltm_slot = nullptr;
    uint16_t* inf_ltm_i = nullptr;
    uint16_t* inf_ltm_j = nullptr;
    float* inf_ltm_w = nullptr;
    __nv_bfloat16* inf_r_lt_raw = nullptr;
    __nv_bfloat16* inf_inp_pad = nullptr;
    __nv_bfloat16* inf_ode_h = nullptr;
    __nv_bfloat16* inf_cand_pre = nullptr;
    __nv_bfloat16* inf_gate_pre = nullptr;
    __nv_bfloat16* inf_cand = nullptr;
    __nv_bfloat16* inf_gate = nullptr;
    __nv_bfloat16* inf_dz = nullptr;
    float* inf_dz_norm = nullptr;
    float* inf_z_norm = nullptr;
    float* inf_settle = nullptr;
    float* inf_hazard = nullptr;
    __nv_bfloat16* inf_logits = nullptr;
    float* inf_logits_f32 = nullptr;
    int infer_len = 0;

    /* Helper: allocate tracked GPU memory. */
    template <typename T>
    int alloc(T*& ptr, size_t count) {
        if (count == 0) { ptr = nullptr; return 0; }
        size_t bytes = align256_sz(count * sizeof(T));
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[OSAI-Quartz] cudaMalloc(%zu bytes) failed: %s\n", bytes, cudaGetErrorString(e));
            return (int)e;
        }
        cudaMemsetAsync(p, 0, bytes, stream);
        ptr = static_cast<T*>(p);
        vram_bytes += (uint64_t)bytes;
        return 0;
    }

    int alloc_param(int id, int rows, int log_cols, int phys_cols, bool apply_wd, bool needs_bf16) {
        ParamTensor& p = params[id];
        p.rows = rows;
        p.log_cols = log_cols;
        p.phys_cols = phys_cols;
        p.log_len = (size_t)rows * (size_t)log_cols;
        p.phys_len = (size_t)rows * (size_t)phys_cols;
        p.apply_wd = apply_wd;
        p.needs_bf16 = needs_bf16;
        if (p.phys_len == 0) return 0;
        int rc = 0;
        if ((rc = alloc(p.f32, p.phys_len)) != 0) return rc;
        if (needs_bf16 && (rc = alloc(p.bf16, p.phys_len)) != 0) return rc;
        if ((rc = alloc(p.grad, p.phys_len)) != 0) return rc;
        if ((rc = alloc(p.m, p.phys_len)) != 0) return rc;
        if ((rc = alloc(p.v, p.phys_len)) != 0) return rc;
        return 0;
    }
};

namespace {

int launch_lt_matmul(
    OsaiQuartzCtx* ctx,
    int M, int N, int K,
    const void* A, int ldA, cublasOperation_t opA,
    const void* B, int ldB, cublasOperation_t opB,
    void* D, int ldD,
    cudaDataType_t ab_type,
    cudaDataType_t d_type,
    const float* d_scale_a,
    const float* d_scale_b,
    int prec_tag
) {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, d_desc = nullptr;
    OQ_LT_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    OQ_LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    OQ_LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
    if (ab_type == CUDA_R_8F_E4M3) {
        OQ_LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
        OQ_LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
        int8_t fast_accum = 0;
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
    }

    const int a_rows = (opA == CUBLAS_OP_N) ? M : K;
    const int a_cols = (opA == CUBLAS_OP_N) ? K : M;
    const int b_rows = (opB == CUBLAS_OP_N) ? K : N;
    const int b_cols = (opB == CUBLAS_OP_N) ? N : K;

    OQ_LT_CHECK(cublasLtMatrixLayoutCreate(&a_desc, ab_type, a_rows, a_cols, ldA));
    OQ_LT_CHECK(cublasLtMatrixLayoutCreate(&b_desc, ab_type, b_rows, b_cols, ldB));
    OQ_LT_CHECK(cublasLtMatrixLayoutCreate(&d_desc, d_type, M, N, ldD));

    PlanKey key{M, N, K, prec_tag, (int)opA, (int)opB};
    cublasLtMatmulAlgo_t algo{};
    bool found = false;
    bool supported = false;
    {
        SpinGuard guard(g_plan_lock);
        uint32_t slot = hash_plan_key(key);
        for (int probe = 0; probe < 8; ++probe) {
            const PlanEntry& e = g_plan_cache[(slot + probe) & (kPlanCacheSize - 1)];
            if (e.valid && e.key == key) {
                found = true;
                supported = e.supported;
                algo = e.algo;
                break;
            }
        }
    }

    if (!found) {
        cublasLtMatmulPreference_t pref = nullptr;
        OQ_LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        OQ_LT_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kCublasWsBytes, sizeof(kCublasWsBytes)
        ));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            ctx->lt, op_desc, a_desc, b_desc, d_desc, d_desc, pref, 1, &heur, &returned
        );
        cublasLtMatmulPreferenceDestroy(pref);
        if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
            algo = heur.algo;
            supported = true;
        } else {
            supported = false;
        }
        SpinGuard guard(g_plan_lock);
        uint32_t slot = hash_plan_key(key);
        for (int probe = 0; probe < 8; ++probe) {
            PlanEntry& e = g_plan_cache[(slot + probe) & (kPlanCacheSize - 1)];
            if (!e.valid || e.key == key) {
                e.valid = true;
                e.key = key;
                e.supported = supported;
                e.algo = algo;
                break;
            }
        }
    }

    int rc = 0;
    if (!supported) {
        rc = -42; /* caller may fall back to BF16 */
    } else {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        cublasStatus_t st = cublasLtMatmul(
            ctx->lt, op_desc, &alpha,
            A, a_desc, B, b_desc,
            &beta, D, d_desc, D, d_desc,
            &algo, ctx->lt_ws, kCublasWsBytes, ctx->stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "[OSAI-Quartz] cublasLtMatmul failed st=%d (M=%d N=%d K=%d prec=%d)\n",
                         (int)st, M, N, K, prec_tag);
            rc = 10000 + (int)st;
        }
    }
    cublasLtMatrixLayoutDestroy(d_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatmulDescDestroy(op_desc);
    return rc;
}

inline int grid_1d(size_t n, int block = 256) {
    int g = (int)((n + (size_t)block - 1u) / (size_t)block);
    return g < 1 ? 1 : (g > 1024 ? 1024 : g);
}

inline int grid_transpose(int R, int C) {
    int g = ((R + 31) >> 5) * ((C + 31) >> 5);
    return g < 1 ? 1 : (g > 1024 ? 1024 : g);
}

inline bool can_use_fp8(const OsaiQuartzCtx* ctx, int M, int N, int K, const void* p1, const void* p2, int prec) {
    if (prec != OSAI_QUARTZ_PREC_FP8) return false;
    if (M < 16 || N < 16 || K < 16) return false;
    if ((M & 15) != 0 || (N & 15) != 0 || (K & 15) != 0) return false;
    if (!is_aligned(p1, 16u) || !is_aligned(p2, 16u)) return false;
    const size_t need = (size_t)M * (size_t)K;
    const size_t need2 = (size_t)N * (size_t)K;
    const size_t need3 = (size_t)M * (size_t)N;
    const size_t mx = (need > need2 ? need : need2);
    return (mx > need3 ? mx : need3) <= ctx->fp8_scratch_bytes;
}

void quant_pair_dynamic(
    OsaiQuartzCtx* ctx,
    const __nv_bfloat16* A, size_t nA, bool trA, int RA, int CA, uint8_t* dstA,
    const __nv_bfloat16* B, size_t nB, bool trB, int RB, int CB, uint8_t* dstB
) {
    k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_amax_b);
    k_amax_bf16_single<<<grid_1d(nA), 256, 0, ctx->stream>>>(A, nA, ctx->fp8_amax_a);
    k_amax_bf16_single<<<grid_1d(nB), 256, 0, ctx->stream>>>(B, nB, ctx->fp8_amax_b);
    k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
        ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a,
        ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
    );
    if (trA) {
        k_quant_transpose_bf16_to_fp8<<<grid_transpose(RA, CA), 128, 0, ctx->stream>>>(
            A, dstA, RA, CA, ctx->fp8_inv_a
        );
    } else {
        k_quant_bf16_to_fp8<<<grid_1d(nA), 256, 0, ctx->stream>>>(A, dstA, nA, ctx->fp8_inv_a);
    }
    if (trB) {
        k_quant_transpose_bf16_to_fp8<<<grid_transpose(RB, CB), 128, 0, ctx->stream>>>(
            B, dstB, RB, CB, ctx->fp8_inv_b
        );
    } else {
        k_quant_bf16_to_fp8<<<grid_1d(nB), 256, 0, ctx->stream>>>(B, dstB, nB, ctx->fp8_inv_b);
    }
}

void sync_single_param_bf16(OsaiQuartzCtx* ctx, const ParamTensor& p) {
    if (!p.needs_bf16 || p.phys_len == 0) return;
    int blocks = (int)((p.phys_len + 255u) / 256u);
    k_f32_to_bf16<<<blocks, 256, 0, ctx->stream>>>(p.f32, p.bf16, p.phys_len);
}

/* Pack/unpack logical [rows, log_cols] <-> padded [rows, phys_cols] on host before H2D/D2H. */
void pack_host_pad(const float* src, float* dst, int rows, int log_cols, int phys_cols) {
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dst + (size_t)r * phys_cols, src + (size_t)r * log_cols, (size_t)log_cols * sizeof(float));
        if (phys_cols > log_cols) {
            std::memset(dst + (size_t)r * phys_cols + log_cols, 0, (size_t)(phys_cols - log_cols) * sizeof(float));
        }
    }
}

void unpack_host_pad(const float* src, float* dst, int rows, int log_cols, int phys_cols) {
    for (int r = 0; r < rows; ++r) {
        std::memcpy(dst + (size_t)r * log_cols, src + (size_t)r * phys_cols, (size_t)log_cols * sizeof(float));
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Public C API: Standalone Kernel Entry Points
 * ============================================================================ */

extern "C" int osai_quartz_linear_fwd(
    OsaiQuartzCtx* ctx,
    int M, int N, int K,
    const void* X_bf16,
    const void* W_bf16,
    const float* bias_f32,
    void* Y_bf16,
    int precision
) {
    if (!ctx || !X_bf16 || !W_bf16 || !Y_bf16 || M <= 0 || N <= 0 || K <= 0) return -1;
    const __nv_bfloat16* X = static_cast<const __nv_bfloat16*>(X_bf16);
    const __nv_bfloat16* W = static_cast<const __nv_bfloat16*>(W_bf16);

    int rc = -42;
    if (can_use_fp8(ctx, M, N, K, X, W, precision)) {
        /* Y_cm[N, M] = W_cm[K, N]^T @ X_cm[K, M] (TN layout). */
        quant_pair_dynamic(
            ctx,
            W, (size_t)N * K, false, N, K, ctx->fp8_a,
            X, (size_t)M * K, false, M, K, ctx->fp8_b
        );
        rc = launch_lt_matmul(
            ctx, N, M, K,
            ctx->fp8_a, K, CUBLAS_OP_T,
            ctx->fp8_b, K, CUBLAS_OP_N,
            Y_bf16, N,
            CUDA_R_8F_E4M3, CUDA_R_16BF,
            ctx->fp8_scale_a, ctx->fp8_scale_b,
            OSAI_QUARTZ_PREC_FP8
        );
        if (rc > 0) return rc;
    }
    if (rc == -42) {
        rc = launch_lt_matmul(
            ctx, N, M, K,
            W, K, CUBLAS_OP_T,
            X, K, CUBLAS_OP_N,
            Y_bf16, N,
            CUDA_R_16BF, CUDA_R_16BF,
            nullptr, nullptr,
            OSAI_QUARTZ_PREC_BF16
        );
        if (rc != 0) return rc;
    }
    if (bias_f32) {
        const size_t total = (size_t)M * N;
        k_add_bias_bf16<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(
            static_cast<__nv_bfloat16*>(Y_bf16), bias_f32, M, N
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_linear_bwd_dx(
    OsaiQuartzCtx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    void* dX_bf16,
    int accum,
    int precision
) {
    if (!ctx || !dY_bf16 || !W_bf16 || !dX_bf16 || M <= 0 || N <= 0 || K <= 0) return -1;
    const __nv_bfloat16* dY = static_cast<const __nv_bfloat16*>(dY_bf16);
    const __nv_bfloat16* W = static_cast<const __nv_bfloat16*>(W_bf16);
    const size_t dx_n = (size_t)M * K;
    if (accum && dx_n > ctx->out_bf16_scratch_elems) return -2;
    void* out_ptr = accum ? static_cast<void*>(ctx->lin_tmp_bf16) : dX_bf16;

    int rc = -42;
    if (can_use_fp8(ctx, M, N, K, dY, W, precision)) {
        /* dX_cm[K, M] = W_tr_cm[N, K]^T @ dY_cm[N, M] (TN layout). */
        quant_pair_dynamic(
            ctx,
            W, (size_t)N * K, true, N, K, ctx->fp8_a_tr,
            dY, (size_t)M * N, false, M, N, ctx->fp8_b
        );
        rc = launch_lt_matmul(
            ctx, K, M, N,
            ctx->fp8_a_tr, N, CUBLAS_OP_T,
            ctx->fp8_b, N, CUBLAS_OP_N,
            out_ptr, K,
            CUDA_R_8F_E4M3, CUDA_R_16BF,
            ctx->fp8_scale_a, ctx->fp8_scale_b,
            OSAI_QUARTZ_PREC_FP8
        );
        if (rc > 0) return rc;
    }
    if (rc == -42) {
        /* BF16 NN layout: dX_cm[K, M] = W_cm[K, N] @ dY_cm[N, M]. */
        rc = launch_lt_matmul(
            ctx, K, M, N,
            W, K, CUBLAS_OP_N,
            dY, N, CUBLAS_OP_N,
            out_ptr, K,
            CUDA_R_16BF, CUDA_R_16BF,
            nullptr, nullptr,
            OSAI_QUARTZ_PREC_BF16
        );
        if (rc != 0) return rc;
    }
    if (accum) {
        k_add_bf16_inplace<<<(int)((dx_n + 255u) / 256u), 256, 0, ctx->stream>>>(
            static_cast<__nv_bfloat16*>(dX_bf16), ctx->lin_tmp_bf16, dx_n
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_linear_bwd_dw(
    OsaiQuartzCtx* ctx,
    int M, int N, int K,
    const void* dY_bf16,
    const void* X_bf16,
    float* dW_f32,
    float* dBias_f32,
    int precision
) {
    if (!ctx || !dY_bf16 || !X_bf16 || !dW_f32 || M <= 0 || N <= 0 || K <= 0) return -1;
    const __nv_bfloat16* dY = static_cast<const __nv_bfloat16*>(dY_bf16);
    const __nv_bfloat16* X = static_cast<const __nv_bfloat16*>(X_bf16);
    const size_t dw_n = (size_t)N * K;
    if (dw_n > ctx->out_bf16_scratch_elems) return -2;

    int rc = -42;
    if (can_use_fp8(ctx, M, N, K, dY, X, precision)) {
        /* dW_cm[K, N] = X_tr_cm[M, K]^T @ dY_tr_cm[M, N] (TN layout). */
        quant_pair_dynamic(
            ctx,
            X, (size_t)M * K, true, M, K, ctx->fp8_a_tr,
            dY, (size_t)M * N, true, M, N, ctx->fp8_b_tr
        );
        rc = launch_lt_matmul(
            ctx, K, N, M,
            ctx->fp8_a_tr, M, CUBLAS_OP_T,
            ctx->fp8_b_tr, M, CUBLAS_OP_N,
            ctx->lin_tmp_bf16, K,
            CUDA_R_8F_E4M3, CUDA_R_16BF,
            ctx->fp8_scale_a, ctx->fp8_scale_b,
            OSAI_QUARTZ_PREC_FP8
        );
        if (rc > 0) return rc;
    }
    if (rc == -42) {
        /* BF16 NT layout: dW_cm[K, N] = X_cm[K, M] @ dY_cm[N, M]^T. */
        rc = launch_lt_matmul(
            ctx, K, N, M,
            X, K, CUBLAS_OP_N,
            dY, N, CUBLAS_OP_T,
            ctx->lin_tmp_bf16, K,
            CUDA_R_16BF, CUDA_R_16BF,
            nullptr, nullptr,
            OSAI_QUARTZ_PREC_BF16
        );
        if (rc != 0) return rc;
    }
    k_accum_bf16_to_f32<<<(int)((dw_n + 255u) / 256u), 256, 0, ctx->stream>>>(
        dW_f32, ctx->lin_tmp_bf16, dw_n
    );
    if (dBias_f32) {
        const int blocks = (N + 31) / 32;
        k_col_sum_bf16_to_f32<<<blocks, 256, 0, ctx->stream>>>(dY, dBias_f32, M, N);
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* Fused backward dW + dX sharing a single amax(dY) + single-pass dual quant/transpose of dY.
 * Halves dY global memory reads in FP8 mode (major win on [16384, 4096] logits). */
static int linear_bwd_dw_dx(
    OsaiQuartzCtx* ctx,
    int M, int N, int K,
    const __nv_bfloat16* dY,
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* dW_f32,
    float* dBias_f32,
    __nv_bfloat16* dX,
    int accum_dx,
    int precision
) {
    const size_t dw_n = (size_t)N * (size_t)K;
    const size_t dx_n = (size_t)M * (size_t)K;
    if (dw_n > ctx->out_bf16_scratch_elems || (accum_dx && dx_n > ctx->out_bf16_scratch_elems)) return -2;

    if (can_use_fp8(ctx, M, N, K, dY, X, precision) && can_use_fp8(ctx, M, N, K, dY, W, precision)) {
        k_reset_fp8_scales3<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_amax_b, ctx->fp8_amax_c);
        k_amax_bf16_single<<<grid_1d((size_t)M * K), 256, 0, ctx->stream>>>(X, (size_t)M * K, ctx->fp8_amax_a);
        k_amax_bf16_single<<<grid_1d((size_t)M * N), 256, 0, ctx->stream>>>(dY, (size_t)M * N, ctx->fp8_amax_b);
        k_amax_bf16_single<<<grid_1d((size_t)N * K), 256, 0, ctx->stream>>>(W, (size_t)N * K, ctx->fp8_amax_c);
        k_finalize_fp8_scales3<<<1, 32, 0, ctx->stream>>>(
            ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a,
            ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b,
            ctx->fp8_amax_c, ctx->fp8_scale_c, ctx->fp8_inv_c
        );
        k_quant_and_transpose_bf16_to_fp8<<<grid_transpose(M, N), 128, 0, ctx->stream>>>(
            dY, ctx->fp8_b, ctx->fp8_b_tr, M, N, ctx->fp8_inv_b
        );
        k_quant_transpose_bf16_to_fp8<<<grid_transpose(M, K), 128, 0, ctx->stream>>>(
            X, ctx->fp8_a_tr, M, K, ctx->fp8_inv_a
        );
        int rc_dw = launch_lt_matmul(
            ctx, K, N, M,
            ctx->fp8_a_tr, M, CUBLAS_OP_T,
            ctx->fp8_b_tr, M, CUBLAS_OP_N,
            ctx->lin_tmp_bf16, K,
            CUDA_R_8F_E4M3, CUDA_R_16BF,
            ctx->fp8_scale_a, ctx->fp8_scale_b,
            OSAI_QUARTZ_PREC_FP8
        );
        if (rc_dw > 0) return rc_dw;
        if (rc_dw == 0) {
            k_accum_bf16_to_f32<<<(int)((dw_n + 255u) / 256u), 256, 0, ctx->stream>>>(
                dW_f32, ctx->lin_tmp_bf16, dw_n
            );
            if (dBias_f32) {
                k_col_sum_bf16_to_f32<<<(N + 31) / 32, 256, 0, ctx->stream>>>(dY, dBias_f32, M, N);
            }
            k_quant_transpose_bf16_to_fp8<<<grid_transpose(N, K), 128, 0, ctx->stream>>>(
                W, ctx->fp8_a_tr, N, K, ctx->fp8_inv_c
            );
            __nv_bfloat16* out_ptr = accum_dx ? ctx->lin_tmp_bf16 : dX;
            int rc_dx = launch_lt_matmul(
                ctx, K, M, N,
                ctx->fp8_a_tr, N, CUBLAS_OP_T,
                ctx->fp8_b, N, CUBLAS_OP_N,
                out_ptr, K,
                CUDA_R_8F_E4M3, CUDA_R_16BF,
                ctx->fp8_scale_c, ctx->fp8_scale_b,
                OSAI_QUARTZ_PREC_FP8
            );
            if (rc_dx > 0) return rc_dx;
            if (rc_dx == 0) {
                if (accum_dx) {
                    k_add_bf16_inplace<<<(int)((dx_n + 255u) / 256u), 256, 0, ctx->stream>>>(
                        dX, ctx->lin_tmp_bf16, dx_n
                    );
                }
                OQ_CUDA_CHECK(cudaGetLastError());
                return 0;
            }
            return osai_quartz_linear_bwd_dx(ctx, M, N, K, dY, W, dX, accum_dx, OSAI_QUARTZ_PREC_BF16);
        }
    }
    int rc = osai_quartz_linear_bwd_dw(ctx, M, N, K, dY, X, dW_f32, dBias_f32, precision);
    if (rc != 0) return rc;
    return osai_quartz_linear_bwd_dx(ctx, M, N, K, dY, W, dX, accum_dx, precision);
}

extern "C" int osai_quartz_echo_fwd(
    OsaiQuartzCtx* ctx,
    int B, int T, int n_scales, int d_mem,
    const void* e_bf16,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    float* s_all_f32,
    void* bind_in_bf16
) {
    if (!ctx || B <= 0 || T <= 0 || n_scales <= 0 || n_scales > kMaxEchoScales || d_mem <= 0) return -1;
    dim3 grid((unsigned int)((d_mem + 127) / 128), (unsigned int)B);
    if (n_scales == 4) {
        k_echo_fwd_fixed<4><<<grid, 128, 0, ctx->stream>>>(
            B, T, d_mem,
            static_cast<const __nv_bfloat16*>(e_bf16),
            logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<__nv_bfloat16*>(bind_in_bf16)
        );
    } else {
        k_echo_fwd_dyn<<<grid, 128, 0, ctx->stream>>>(
            B, T, n_scales, d_mem,
            static_cast<const __nv_bfloat16*>(e_bf16),
            logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<__nv_bfloat16*>(bind_in_bf16)
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_echo_bwd(
    OsaiQuartzCtx* ctx,
    int B, int T, int n_scales, int d_mem,
    const void* e_bf16,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    const float* s_all_f32,
    const void* d_bind_in_bf16,
    float* d_e_f32,
    float* d_logit_lambda_f32,
    float* d_scale_mix_f32
) {
    if (!ctx || B <= 0 || T <= 0 || n_scales <= 0 || n_scales > kMaxEchoScales || d_mem <= 0) return -1;
    dim3 grid((unsigned int)((d_mem + 127) / 128), (unsigned int)B);
    if (n_scales == 4) {
        k_echo_bwd_fixed<4><<<grid, 128, 0, ctx->stream>>>(
            B, T, d_mem,
            static_cast<const __nv_bfloat16*>(e_bf16),
            logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<const __nv_bfloat16*>(d_bind_in_bf16),
            d_e_f32, d_logit_lambda_f32, d_scale_mix_f32
        );
    } else {
        k_echo_bwd_dyn<<<grid, 128, 0, ctx->stream>>>(
            B, T, n_scales, d_mem,
            static_cast<const __nv_bfloat16*>(e_bf16),
            logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<const __nv_bfloat16*>(d_bind_in_bf16),
            d_e_f32, d_logit_lambda_f32, d_scale_mix_f32
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_episodic_read_fwd(
    OsaiQuartzCtx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const float* log_decay_f32,
    void* out_r_bf16,
    float* lse_f32
) {
    if (!ctx || B <= 0 || T <= 0 || H_ep <= 0 || d_k_h <= 0 || d_v_h <= 0) return -1;
    if (d_k_h == 64 && d_v_h == 64 && is_aligned(q_bf16, 16u) && is_aligned(k_bf16, 16u) && is_aligned(v_bf16, 16u)) {
        dim3 grid((unsigned int)((T + 63) / 64), (unsigned int)H_ep, (unsigned int)B);
        k_episodic_fwd_wmma64<<<grid, 128, 0, ctx->stream>>>(
            B, T, H_ep,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            log_decay_f32,
            static_cast<__nv_bfloat16*>(out_r_bf16),
            lse_f32
        );
    } else if (d_k_h <= 64 && d_v_h <= 64) {
        dim3 grid((unsigned int)((T + 7) / 8), (unsigned int)H_ep, (unsigned int)B);
        k_episodic_fwd_d64<<<grid, 256, 0, ctx->stream>>>(
            B, T, H_ep, d_k_h, d_v_h,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            log_decay_f32,
            static_cast<__nv_bfloat16*>(out_r_bf16),
            lse_f32
        );
    } else {
        dim3 grid((unsigned int)((T + 7) / 8), (unsigned int)H_ep, (unsigned int)B);
        k_episodic_fwd_generic<<<grid, 256, 0, ctx->stream>>>(
            B, T, H_ep, d_k_h, d_v_h,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            log_decay_f32,
            static_cast<__nv_bfloat16*>(out_r_bf16),
            lse_f32
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_episodic_read_bwd(
    OsaiQuartzCtx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    const void* q_bf16,
    const void* k_bf16,
    const void* v_bf16,
    const float* log_decay_f32,
    const void* out_r_bf16,
    const float* lse_f32,
    const void* d_out_r_bf16,
    void* d_q_bf16,
    float* d_k_f32,
    float* d_v_f32,
    float* d_log_decay_f32
) {
    if (!ctx || B <= 0 || T <= 0 || H_ep <= 0 || d_k_h <= 0 || d_v_h <= 0) return -1;
    if (d_k_h > 64 || d_v_h > 64) {
        std::fprintf(stderr, "[OSAI-Quartz] episodic_read_bwd supports d_k_h, d_v_h <= 64\n");
        return -2;
    }
    dim3 grid8((unsigned int)((T + 7) / 8), (unsigned int)H_ep, (unsigned int)B);
    k_episodic_bwd_prep_D<<<grid8, 256, 0, ctx->stream>>>(
        B, T, H_ep, d_v_h,
        static_cast<const __nv_bfloat16*>(out_r_bf16),
        static_cast<const __nv_bfloat16*>(d_out_r_bf16),
        ctx->ep_D_tmp
    );
    if (d_k_h == 64 && d_v_h == 64 &&
        is_aligned(q_bf16, 16u) && is_aligned(k_bf16, 16u) &&
        is_aligned(v_bf16, 16u) && is_aligned(d_out_r_bf16, 16u)) {
        dim3 grid64((unsigned int)((T + 63) / 64), (unsigned int)H_ep, (unsigned int)B);
        k_episodic_bwd_dq_wmma64<<<grid64, 128, 0, ctx->stream>>>(
            B, T, H_ep,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            log_decay_f32, lse_f32, ctx->ep_D_tmp,
            static_cast<const __nv_bfloat16*>(d_out_r_bf16),
            static_cast<__nv_bfloat16*>(d_q_bf16),
            d_log_decay_f32
        );
        k_episodic_bwd_dkv_wmma64<<<grid64, 128, 0, ctx->stream>>>(
            B, T, H_ep,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            log_decay_f32, lse_f32, ctx->ep_D_tmp,
            static_cast<const __nv_bfloat16*>(d_out_r_bf16),
            d_k_f32, d_v_f32
        );
    } else {
        k_episodic_bwd_dq_d64<<<grid8, 256, 0, ctx->stream>>>(
            B, T, H_ep, d_k_h, d_v_h,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            log_decay_f32, lse_f32, ctx->ep_D_tmp,
            static_cast<const __nv_bfloat16*>(d_out_r_bf16),
            static_cast<__nv_bfloat16*>(d_q_bf16),
            d_log_decay_f32
        );
        k_episodic_bwd_dkv_d64<<<grid8, 256, 0, ctx->stream>>>(
            B, T, H_ep, d_k_h, d_v_h,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            log_decay_f32, lse_f32, ctx->ep_D_tmp,
            static_cast<const __nv_bfloat16*>(d_out_r_bf16),
            d_k_f32, d_v_f32
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_ltm_sparse_fwd(
    OsaiQuartzCtx* ctx,
    int BT, int H_lt, int G, int d_pk_h, int d_v_lt, int top_m, int cand_w,
    const void* q_bf16,
    const void* k1_bf16,
    const void* k2_bf16,
    const void* v_mem_bf16,
    void* out_r_bf16,
    int32_t* top_slot_i32,
    uint16_t* top_i_u16,
    uint16_t* top_j_u16,
    float* top_w_f32
) {
    if (!ctx || BT <= 0 || H_lt <= 0 || G <= 0 || top_m <= 0 || top_m > 16) return -1;
    if (cand_w <= 0) cand_w = (top_m >= 8 ? top_m : 4);
    if (cand_w > G) cand_w = G;
    if (cand_w > 16) cand_w = 16;
    if (top_m > cand_w * cand_w) return -2;

    const int d_pad = d_pk_h + 1;
    const size_t smem_fast = ((size_t)2 * (size_t)G * d_pad + (size_t)16 * d_pad +
                              (size_t)8 * (size_t)(2 * G + 4 * cand_w + 2 * top_m)) * sizeof(float);
    if (d_pk_h <= 64 && smem_fast <= 46080u) {
        dim3 grid((unsigned int)((BT + 7) / 8), (unsigned int)H_lt);
        k_ltm_sparse_fwd_smem<<<grid, 256, smem_fast, ctx->stream>>>(
            BT, H_lt, G, d_pk_h, d_v_lt, top_m, cand_w,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k1_bf16),
            static_cast<const __nv_bfloat16*>(k2_bf16),
            static_cast<const __nv_bfloat16*>(v_mem_bf16),
            static_cast<__nv_bfloat16*>(out_r_bf16),
            top_slot_i32, top_i_u16, top_j_u16, top_w_f32
        );
    } else {
        const size_t smem_bytes = (size_t)4 * (size_t)(2 * G + 4 * cand_w + 2 * top_m) * sizeof(float);
        dim3 grid((unsigned int)((BT + 3) / 4), (unsigned int)H_lt);
        k_ltm_sparse_fwd<<<grid, 128, smem_bytes, ctx->stream>>>(
            BT, H_lt, G, d_pk_h, d_v_lt, top_m, cand_w,
            static_cast<const __nv_bfloat16*>(q_bf16),
            static_cast<const __nv_bfloat16*>(k1_bf16),
            static_cast<const __nv_bfloat16*>(k2_bf16),
            static_cast<const __nv_bfloat16*>(v_mem_bf16),
            static_cast<__nv_bfloat16*>(out_r_bf16),
            top_slot_i32, top_i_u16, top_j_u16, top_w_f32
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_ltm_sparse_bwd(
    OsaiQuartzCtx* ctx,
    int BT, int H_lt, int G, int d_pk_h, int d_v_lt, int top_m,
    const void* q_bf16,
    const void* k1_bf16,
    const void* k2_bf16,
    const void* v_mem_bf16,
    const int32_t* top_slot_i32,
    const uint16_t* top_i_u16,
    const uint16_t* top_j_u16,
    const float* top_w_f32,
    const void* d_out_r_bf16,
    void* d_q_bf16,
    float* d_k1_f32,
    float* d_k2_f32,
    float* d_v_mem_f32
) {
    if (!ctx || BT <= 0 || H_lt <= 0 || G <= 0 || top_m <= 0 || top_m > 16) return -1;
    dim3 grid((unsigned int)((BT + 3) / 4), (unsigned int)H_lt);
    k_ltm_sparse_bwd<<<grid, 128, 0, ctx->stream>>>(
        BT, H_lt, G, d_pk_h, d_v_lt, top_m,
        static_cast<const __nv_bfloat16*>(q_bf16),
        static_cast<const __nv_bfloat16*>(k1_bf16),
        static_cast<const __nv_bfloat16*>(k2_bf16),
        static_cast<const __nv_bfloat16*>(v_mem_bf16),
        top_slot_i32, top_i_u16, top_j_u16, top_w_f32,
        static_cast<const __nv_bfloat16*>(d_out_r_bf16),
        static_cast<__nv_bfloat16*>(d_q_bf16),
        d_k1_f32, d_k2_f32, d_v_mem_f32
    );
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_ode_fire_fwd(
    OsaiQuartzCtx* ctx,
    int BT, int d_z, float settle_eps,
    const void* z_in_bf16,
    const void* cand_pre_bf16,
    const void* gate_pre_bf16,
    const float* w_pop_f32,
    const float* log_gamma_f32,
    const float* b_pop_f32,
    void* cand_bf16,
    void* gate_bf16,
    void* dz_bf16,
    void* z_next_bf16,
    float* dz_norm_f32,
    float* z_norm_f32,
    float* settle_f32,
    float* hazard_f32
) {
    if (!ctx || BT <= 0 || d_z <= 0) return -1;
    k_ode_fire_fwd<<<BT, 256, 0, ctx->stream>>>(
        BT, d_z, settle_eps,
        static_cast<const __nv_bfloat16*>(z_in_bf16),
        static_cast<const __nv_bfloat16*>(cand_pre_bf16),
        static_cast<const __nv_bfloat16*>(gate_pre_bf16),
        w_pop_f32, log_gamma_f32, b_pop_f32,
        static_cast<__nv_bfloat16*>(cand_bf16),
        static_cast<__nv_bfloat16*>(gate_bf16),
        static_cast<__nv_bfloat16*>(dz_bf16),
        static_cast<__nv_bfloat16*>(z_next_bf16),
        dz_norm_f32, z_norm_f32, settle_f32, hazard_f32
    );
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_ode_fire_bwd(
    OsaiQuartzCtx* ctx,
    int BT, int d_z, float settle_eps,
    const void* z_in_bf16,
    const void* cand_bf16,
    const void* gate_bf16,
    const void* dz_bf16,
    const void* z_next_bf16,
    const float* dz_norm_f32,
    const float* z_norm_f32,
    const float* settle_f32,
    const float* hazard_f32,
    const float* w_pop_f32,
    const float* log_gamma_f32,
    const void* d_z_next_bf16,
    const float* d_hazard_f32,
    void* d_cand_pre_bf16,
    void* d_gate_pre_bf16,
    void* d_z_in_bf16,
    float* d_w_pop_f32,
    float* d_log_gamma_f32,
    float* d_b_pop_f32
) {
    if (!ctx || BT <= 0 || d_z <= 0) return -1;
    k_ode_fire_bwd<<<BT, 256, 0, ctx->stream>>>(
        BT, d_z, settle_eps,
        static_cast<const __nv_bfloat16*>(z_in_bf16),
        static_cast<const __nv_bfloat16*>(cand_bf16),
        static_cast<const __nv_bfloat16*>(gate_bf16),
        static_cast<const __nv_bfloat16*>(dz_bf16),
        static_cast<const __nv_bfloat16*>(z_next_bf16),
        dz_norm_f32, z_norm_f32, settle_f32, hazard_f32,
        w_pop_f32, log_gamma_f32,
        static_cast<const __nv_bfloat16*>(d_z_next_bf16),
        d_hazard_f32,
        static_cast<__nv_bfloat16*>(d_cand_pre_bf16),
        static_cast<__nv_bfloat16*>(d_gate_pre_bf16),
        static_cast<__nv_bfloat16*>(d_z_in_bf16),
        d_w_pop_f32, d_log_gamma_f32, d_b_pop_f32
    );
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_expected_pop_ce_fwd_bwd_tick(
    OsaiQuartzCtx* ctx,
    int BT, int V, float loss_scale,
    const void* logits_bf16,
    const uint32_t* targets_u32,
    const float* p_pop_f32,
    void* d_logits_bf16,
    float* ce_out_f32,
    float* lse_out_f32,
    uint32_t* pred_out_u32,
    float* d_b_out_f32
) {
    if (!ctx || BT <= 0 || V <= 0 || !logits_bf16 || !targets_u32) return -1;
    if (ce_out_f32 && lse_out_f32 && pred_out_u32) {
        k_ce_fwd_tick<<<BT, 256, 0, ctx->stream>>>(
            BT, V,
            static_cast<const __nv_bfloat16*>(logits_bf16),
            targets_u32, ce_out_f32, lse_out_f32, pred_out_u32
        );
    }
    if (d_logits_bf16 && lse_out_f32 && p_pop_f32) {
        k_ce_bwd_inplace<<<BT, 256, 0, ctx->stream>>>(
            BT, V, loss_scale,
            static_cast<const __nv_bfloat16*>(logits_bf16),
            targets_u32, lse_out_f32, p_pop_f32,
            static_cast<__nv_bfloat16*>(d_logits_bf16)
        );
        if (d_b_out_f32) {
            const int blocks = (V + 31) / 32;
            k_col_sum_bf16_to_f32<<<blocks, 256, 0, ctx->stream>>>(
                static_cast<const __nv_bfloat16*>(d_logits_bf16), d_b_out_f32, BT, V
            );
        }
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * Public C API: Context Lifecycle, Training & Streaming FSM Inference
 * ============================================================================ */

extern "C" OsaiQuartzCtx* osai_quartz_create(const OsaiQuartzConfig* cfg, int* out_err) {
    if (out_err) *out_err = 0;
    if (!cfg) { if (out_err) *out_err = -1; return nullptr; }
    if (cfg->vocab_size <= 0 || cfg->d_mem <= 0 || cfg->n_scales <= 0 || cfg->n_scales > kMaxEchoScales ||
        cfg->d_k <= 0 || cfg->d_v <= 0 || cfg->d_z <= 0 || cfg->d_ode < 0 ||
        cfg->d_phase < 2 || cfg->h_ep <= 0 || cfg->h_lt <= 0 ||
        cfg->ltm_grid <= 0 || cfg->ltm_top_m <= 0 || cfg->ltm_top_m > 16 ||
        cfg->k_max <= 0 || cfg->k_max > 32 || cfg->max_batch <= 0 || cfg->max_seq_len <= 0) {
        if (out_err) *out_err = -2;
        return nullptr;
    }
    if ((cfg->d_k % cfg->h_ep) != 0 || (cfg->d_v % cfg->h_ep) != 0) {
        if (out_err) *out_err = -3;
        return nullptr;
    }
    if ((cfg->d_k % (2 * cfg->h_lt)) != 0 || (cfg->d_v % cfg->h_lt) != 0) {
        if (out_err) *out_err = -4;
        return nullptr;
    }

    OsaiQuartzCtx* ctx = new OsaiQuartzCtx();
    ctx->cfg = *cfg;
    ctx->d_k_h_ep = cfg->d_k / cfg->h_ep;
    ctx->d_v_h_ep = cfg->d_v / cfg->h_ep;
    ctx->d_pk_h = cfg->d_k / (2 * cfg->h_lt);
    ctx->d_v_lt = cfg->d_v / cfg->h_lt;
    ctx->d_eff_in = cfg->d_z + cfg->d_v + cfg->d_phase;
    ctx->d_inp = cfg->d_z + 2 * cfg->d_v + cfg->d_phase;
    ctx->d_inp_pad = align16(ctx->d_inp);
    ctx->cand_w = cfg->ltm_cand_w > 0 ? cfg->ltm_cand_w : (cfg->ltm_top_m >= 8 ? cfg->ltm_top_m : 4);
    if (ctx->cand_w > cfg->ltm_grid) ctx->cand_w = cfg->ltm_grid;
    if (ctx->cand_w > 16) ctx->cand_w = 16;
    ctx->max_bt = cfg->max_batch * cfg->max_seq_len;

    cudaError_t ce = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        if (out_err) *out_err = (int)ce;
        delete ctx;
        return nullptr;
    }
    cublasStatus_t cs = cublasLtCreate(&ctx->lt);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        if (out_err) *out_err = 10000 + (int)cs;
        cudaStreamDestroy(ctx->stream);
        delete ctx;
        return nullptr;
    }

    int rc = 0;
    uint8_t* ws_u8 = nullptr;
    if ((rc = ctx->alloc(ws_u8, kCublasWsBytes)) != 0) goto fail;
    ctx->lt_ws = ws_u8;

    {
        /* Size FP8 scratch for largest GEMM operand across entire model. */
        size_t max_mat = (size_t)ctx->max_bt * (size_t)cfg->vocab_size;
        auto bump = [&](size_t s) { if (s > max_mat) max_mat = s; };
        bump((size_t)ctx->max_bt * (size_t)ctx->d_inp_pad);
        bump((size_t)ctx->max_bt * (size_t)cfg->d_ode);
        bump((size_t)cfg->vocab_size * (size_t)cfg->d_z);
        bump((size_t)cfg->d_ode * (size_t)ctx->d_inp_pad);
        bump((size_t)cfg->d_z * (size_t)ctx->d_inp_pad);
        ctx->fp8_scratch_bytes = max_mat;
        if ((rc = ctx->alloc(ctx->fp8_a, max_mat)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_b, max_mat)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_a_tr, max_mat)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_b_tr, max_mat)) != 0) goto fail;

        size_t max_out = (size_t)cfg->vocab_size * (size_t)cfg->d_z;
        auto bump_o = [&](size_t s) { if (s > max_out) max_out = s; };
        bump_o((size_t)cfg->d_z * (size_t)2 * cfg->d_mem);
        bump_o((size_t)cfg->d_ode * (size_t)ctx->d_inp_pad);
        bump_o((size_t)cfg->d_z * (size_t)ctx->d_inp_pad);
        bump_o((size_t)ctx->max_bt * (size_t)ctx->d_inp_pad);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_ode);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_k);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_v);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_z);
        ctx->out_bf16_scratch_elems = max_out;
        if ((rc = ctx->alloc(ctx->lin_tmp_bf16, max_out)) != 0) goto fail;

        if ((rc = ctx->alloc(ctx->fp8_amax_a, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_amax_b, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_amax_c, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_scale_a, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_scale_b, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_scale_c, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_inv_a, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_inv_b, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_inv_c, 1)) != 0) goto fail;
    }

    /* Parameters */
    if ((rc = ctx->alloc_param(OQ_PARAM_EMBED, cfg->vocab_size, cfg->d_mem, cfg->d_mem, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_LOGIT_LAMBDA, 1, cfg->n_scales, cfg->n_scales, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_SCALE_MIX, cfg->n_scales, cfg->d_mem, cfg->d_mem, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_W_BIND, cfg->d_mem, 2 * cfg->d_mem, 2 * cfg->d_mem, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_B_BIND, 1, cfg->d_mem, cfg->d_mem, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_W_K, cfg->d_k, cfg->d_mem, cfg->d_mem, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_W_V, cfg->d_v, cfg->d_mem, cfg->d_mem, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_W_SEED, cfg->d_z, cfg->d_mem, cfg->d_mem, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_LOG_DECAY, 1, cfg->h_ep, cfg->h_ep, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_LTM_K1, cfg->h_lt * cfg->ltm_grid, ctx->d_pk_h, ctx->d_pk_h, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_LTM_K2, cfg->h_lt * cfg->ltm_grid, ctx->d_pk_h, ctx->d_pk_h, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_LTM_VMEM, cfg->h_lt * cfg->ltm_grid * cfg->ltm_grid, ctx->d_v_lt, ctx->d_v_lt, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_W_QEP, cfg->d_k, cfg->d_z, cfg->d_z, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_W_QLT, cfg->d_k, cfg->d_z, cfg->d_z, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_W_E, 1, ctx->d_eff_in, ctx->d_eff_in, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_B_E, 1, 1, 1, false, false)) != 0) goto fail;
    if (cfg->d_ode == 0) {
        if ((rc = ctx->alloc_param(OQ_PARAM_W_C1, cfg->d_z, ctx->d_inp, ctx->d_inp_pad, true, true)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQ_PARAM_B_C1, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    } else {
        if ((rc = ctx->alloc_param(OQ_PARAM_W_C1, cfg->d_ode, ctx->d_inp, ctx->d_inp_pad, true, true)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQ_PARAM_B_C1, 1, cfg->d_ode, cfg->d_ode, false, false)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQ_PARAM_W_C2, cfg->d_z, cfg->d_ode, cfg->d_ode, true, true)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQ_PARAM_B_C2, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    }
    if ((rc = ctx->alloc_param(OQ_PARAM_W_G, cfg->d_z, ctx->d_inp, ctx->d_inp_pad, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_B_G, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_W_POP, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_LOG_GAMMA, 1, 1, 1, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQ_PARAM_B_POP, 1, 1, 1, false, false)) != 0) goto fail;
    if (!cfg->tie_embed) {
        if ((rc = ctx->alloc_param(OQ_PARAM_W_OUT, cfg->vocab_size, cfg->d_z, cfg->d_z, true, true)) != 0) goto fail;
    }
    if ((rc = ctx->alloc_param(OQ_PARAM_B_OUT, 1, cfg->vocab_size, cfg->vocab_size, false, false)) != 0) goto fail;

    /* Batch & Metrics */
    if ((rc = ctx->alloc(ctx->d_inputs, ctx->max_bt)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_targets, ctx->max_bt)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_metrics, 8)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_loss_scale_tmp, 1)) != 0) goto fail;

    /* Echo caches */
    if ((rc = ctx->alloc(ctx->e_bf16, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->s_all_f32, (size_t)ctx->max_bt * cfg->n_scales * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->bind_in_bf16, (size_t)ctx->max_bt * 2 * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->u_pre_bf16, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->u_bf16, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->tape_k_bf16, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->tape_v_bf16, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->z0_bf16, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;

    /* Per-tick saved activations */
    {
        const size_t kbt = (size_t)cfg->k_max * (size_t)ctx->max_bt;
        const size_t kbt_h_m = kbt * (size_t)cfg->h_lt * (size_t)cfg->ltm_top_m;
        if ((rc = ctx->alloc(ctx->tk_z_in, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_z_hat, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_inv_rms_z, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_q_ep, kbt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ep_lse, kbt * cfg->h_ep)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_r_ep, kbt * cfg->d_v)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_effort, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_q_lt, kbt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ltm_slot, kbt_h_m)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ltm_i, kbt_h_m)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ltm_j, kbt_h_m)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ltm_w, kbt_h_m)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_r_lt_raw, kbt * cfg->d_v)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_inp_pad, kbt * ctx->d_inp_pad)) != 0) goto fail;
        if (cfg->d_ode > 0) {
            if ((rc = ctx->alloc(ctx->tk_ode_h_pre, kbt * cfg->d_ode)) != 0) goto fail;
        }
        if ((rc = ctx->alloc(ctx->tk_cand, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_gate, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_dz, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_z_next, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_dz_norm, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_z_norm, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_settle, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_hazard, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_survival, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_p_pop, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_z_out_hat, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_inv_rms_out, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ce, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_lse_out, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_pred, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_d_effort_loss, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_d_h, kbt)) != 0) goto fail;
    }

    /* Shared forward/backward scratch */
    if ((rc = ctx->alloc(ctx->logits_tmp, (size_t)ctx->max_bt * cfg->vocab_size)) != 0) goto fail;
    if (cfg->d_ode > 0) {
        if ((rc = ctx->alloc(ctx->ode_h_tmp, (size_t)ctx->max_bt * cfg->d_ode)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_ode_h_tmp, (size_t)ctx->max_bt * cfg->d_ode)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_ode_h_pre_tmp, (size_t)ctx->max_bt * cfg->d_ode)) != 0) goto fail;
    }
    if ((rc = ctx->alloc(ctx->cand_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->gate_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->ep_D_tmp, (size_t)ctx->max_bt * cfg->h_ep)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_tape_k_f32, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_tape_v_f32, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_tape_k_bf16, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_tape_v_bf16, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_z_carry, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_z_in_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_zhat_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_z_out_hat_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_cand_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_gate_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_inp_pad_tmp, (size_t)ctx->max_bt * ctx->d_inp_pad)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_rep_tmp, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_rlt_raw_tmp, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_qep_tmp, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_qlt_tmp, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_u_tmp, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_bind_in_tmp, (size_t)ctx->max_bt * 2 * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_e_f32, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_effort_scaled_tmp, (size_t)ctx->max_bt)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_h_scaled_tmp, (size_t)ctx->max_bt)) != 0) goto fail;

    /* Streaming 1-token FSM inference state */
    if ((rc = ctx->alloc(ctx->inf_tok, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_e, cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_echo_state, (size_t)cfg->n_scales * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_bind_in, 2 * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_u, cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_tape_k, (size_t)cfg->max_seq_len * cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_tape_v, (size_t)cfg->max_seq_len * cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_cur, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_nxt, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_hat, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_inv_rms, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_q_ep, cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_r_ep, cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_effort, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_q_lt, cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ltm_slot, (size_t)cfg->h_lt * cfg->ltm_top_m)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ltm_i, (size_t)cfg->h_lt * cfg->ltm_top_m)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ltm_j, (size_t)cfg->h_lt * cfg->ltm_top_m)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ltm_w, (size_t)cfg->h_lt * cfg->ltm_top_m)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_r_lt_raw, cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_inp_pad, ctx->d_inp_pad)) != 0) goto fail;
    if (cfg->d_ode > 0 && (rc = ctx->alloc(ctx->inf_ode_h, cfg->d_ode)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_cand_pre, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_gate_pre, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_cand, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_gate, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_dz, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_dz_norm, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_norm, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_settle, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_hazard, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_logits, cfg->vocab_size)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_logits_f32, cfg->vocab_size)) != 0) goto fail;

    cudaStreamSynchronize(ctx->stream);
    return ctx;

fail:
    if (out_err) *out_err = rc;
    osai_quartz_destroy(ctx);
    return nullptr;
}

extern "C" void osai_quartz_destroy(OsaiQuartzCtx* ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(ctx->lt_ws);
    f(ctx->fp8_a); f(ctx->fp8_b); f(ctx->fp8_a_tr); f(ctx->fp8_b_tr);
    f(ctx->lin_tmp_bf16);
    f(ctx->fp8_amax_a); f(ctx->fp8_amax_b); f(ctx->fp8_amax_c);
    f(ctx->fp8_scale_a); f(ctx->fp8_scale_b); f(ctx->fp8_scale_c);
    f(ctx->fp8_inv_a); f(ctx->fp8_inv_b); f(ctx->fp8_inv_c);
    for (int i = 0; i < OQ_PARAM_COUNT; ++i) {
        f(ctx->params[i].f32); f(ctx->params[i].bf16);
        f(ctx->params[i].grad); f(ctx->params[i].m); f(ctx->params[i].v);
    }
    f(ctx->d_inputs); f(ctx->d_targets); f(ctx->d_metrics); f(ctx->d_loss_scale_tmp);
    f(ctx->e_bf16); f(ctx->s_all_f32); f(ctx->bind_in_bf16);
    f(ctx->u_pre_bf16); f(ctx->u_bf16);
    f(ctx->tape_k_bf16); f(ctx->tape_v_bf16); f(ctx->z0_bf16);
    f(ctx->tk_z_in); f(ctx->tk_z_hat); f(ctx->tk_inv_rms_z);
    f(ctx->tk_q_ep); f(ctx->tk_ep_lse); f(ctx->tk_r_ep); f(ctx->tk_effort);
    f(ctx->tk_q_lt); f(ctx->tk_ltm_slot); f(ctx->tk_ltm_i); f(ctx->tk_ltm_j); f(ctx->tk_ltm_w);
    f(ctx->tk_r_lt_raw); f(ctx->tk_inp_pad); f(ctx->tk_ode_h_pre);
    f(ctx->tk_cand); f(ctx->tk_gate); f(ctx->tk_dz); f(ctx->tk_z_next);
    f(ctx->tk_dz_norm); f(ctx->tk_z_norm); f(ctx->tk_settle); f(ctx->tk_hazard);
    f(ctx->tk_survival); f(ctx->tk_p_pop);
    f(ctx->tk_z_out_hat); f(ctx->tk_inv_rms_out);
    f(ctx->tk_ce); f(ctx->tk_lse_out); f(ctx->tk_pred);
    f(ctx->tk_d_effort_loss); f(ctx->tk_d_h);
    f(ctx->logits_tmp); f(ctx->ode_h_tmp); f(ctx->cand_pre_tmp); f(ctx->gate_pre_tmp);
    f(ctx->ep_D_tmp);
    f(ctx->d_tape_k_f32); f(ctx->d_tape_v_f32); f(ctx->d_tape_k_bf16); f(ctx->d_tape_v_bf16);
    f(ctx->d_z_carry); f(ctx->d_z_in_tmp); f(ctx->d_zhat_tmp); f(ctx->d_z_out_hat_tmp);
    f(ctx->d_cand_pre_tmp); f(ctx->d_gate_pre_tmp); f(ctx->d_ode_h_tmp); f(ctx->d_ode_h_pre_tmp);
    f(ctx->d_inp_pad_tmp); f(ctx->d_rep_tmp); f(ctx->d_rlt_raw_tmp);
    f(ctx->d_qep_tmp); f(ctx->d_qlt_tmp); f(ctx->d_u_tmp); f(ctx->d_bind_in_tmp);
    f(ctx->d_e_f32); f(ctx->d_effort_scaled_tmp); f(ctx->d_h_scaled_tmp);
    f(ctx->inf_tok); f(ctx->inf_e); f(ctx->inf_echo_state); f(ctx->inf_bind_in); f(ctx->inf_u);
    f(ctx->inf_tape_k); f(ctx->inf_tape_v);
    f(ctx->inf_z_cur); f(ctx->inf_z_nxt); f(ctx->inf_z_hat); f(ctx->inf_inv_rms);
    f(ctx->inf_q_ep); f(ctx->inf_r_ep); f(ctx->inf_effort); f(ctx->inf_q_lt);
    f(ctx->inf_ltm_slot); f(ctx->inf_ltm_i); f(ctx->inf_ltm_j); f(ctx->inf_ltm_w);
    f(ctx->inf_r_lt_raw); f(ctx->inf_inp_pad); f(ctx->inf_ode_h);
    f(ctx->inf_cand_pre); f(ctx->inf_gate_pre); f(ctx->inf_cand); f(ctx->inf_gate); f(ctx->inf_dz);
    f(ctx->inf_dz_norm); f(ctx->inf_z_norm); f(ctx->inf_settle); f(ctx->inf_hazard);
    f(ctx->inf_logits); f(ctx->inf_logits_f32);
    if (ctx->lt) cublasLtDestroy(ctx->lt);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

extern "C" uint64_t osai_quartz_vram_bytes(const OsaiQuartzCtx* ctx) {
    return ctx ? ctx->vram_bytes : 0;
}

extern "C" int osai_quartz_sync(OsaiQuartzCtx* ctx) {
    if (!ctx) return -1;
    OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    return 0;
}

extern "C" int osai_quartz_param_len(const OsaiQuartzCtx* ctx, int param_id, size_t* out_len) {
    if (!ctx || !out_len || param_id < 0 || param_id >= OQ_PARAM_COUNT) return -1;
    *out_len = ctx->params[param_id].log_len;
    return 0;
}

extern "C" int osai_quartz_set_param_f32(OsaiQuartzCtx* ctx, int param_id, const float* host_src, size_t n) {
    if (!ctx || param_id < 0 || param_id >= OQ_PARAM_COUNT) return -1;
    const ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    if (p.phys_cols == p.log_cols) {
        OQ_CUDA_CHECK(cudaMemcpyAsync(p.f32, host_src, p.phys_len * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
    } else {
        float* tmp = static_cast<float*>(std::malloc(p.phys_len * sizeof(float)));
        if (!tmp) return -3;
        pack_host_pad(host_src, tmp, p.rows, p.log_cols, p.phys_cols);
        cudaStreamSynchronize(ctx->stream);
        cudaError_t e = cudaMemcpyAsync(p.f32, tmp, p.phys_len * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(ctx->stream);
        std::free(tmp);
        if (e != cudaSuccess) return (int)e;
    }
    sync_single_param_bf16(ctx, p);
    return 0;
}

extern "C" int osai_quartz_get_param_f32(OsaiQuartzCtx* ctx, int param_id, float* host_dst, size_t n) {
    if (!ctx || param_id < 0 || param_id >= OQ_PARAM_COUNT) return -1;
    const ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (p.phys_cols == p.log_cols) {
        OQ_CUDA_CHECK(cudaMemcpy(host_dst, p.f32, p.phys_len * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
        float* tmp = static_cast<float*>(std::malloc(p.phys_len * sizeof(float)));
        if (!tmp) return -3;
        cudaError_t e = cudaMemcpy(tmp, p.f32, p.phys_len * sizeof(float), cudaMemcpyDeviceToHost);
        if (e == cudaSuccess) unpack_host_pad(tmp, host_dst, p.rows, p.log_cols, p.phys_cols);
        std::free(tmp);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

extern "C" int osai_quartz_get_grad_f32(OsaiQuartzCtx* ctx, int param_id, float* host_dst, size_t n) {
    if (!ctx || param_id < 0 || param_id >= OQ_PARAM_COUNT) return -1;
    const ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (p.phys_cols == p.log_cols) {
        OQ_CUDA_CHECK(cudaMemcpy(host_dst, p.grad, p.phys_len * sizeof(float), cudaMemcpyDeviceToHost));
    } else {
        float* tmp = static_cast<float*>(std::malloc(p.phys_len * sizeof(float)));
        if (!tmp) return -3;
        cudaError_t e = cudaMemcpy(tmp, p.grad, p.phys_len * sizeof(float), cudaMemcpyDeviceToHost);
        if (e == cudaSuccess) unpack_host_pad(tmp, host_dst, p.rows, p.log_cols, p.phys_cols);
        std::free(tmp);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

extern "C" int osai_quartz_set_metabolic(OsaiQuartzCtx* ctx, float beta_tick, float beta_effort) {
    if (!ctx) return -1;
    ctx->cfg.beta_tick = beta_tick;
    ctx->cfg.beta_effort = beta_effort;
    return 0;
}

extern "C" int osai_quartz_set_precision(OsaiQuartzCtx* ctx, int precision) {
    if (!ctx) return -1;
    ctx->cfg.precision = precision;
    return 0;
}

extern "C" int osai_quartz_sync_working_weights(OsaiQuartzCtx* ctx) {
    if (!ctx) return -1;
    for (int i = 0; i < OQ_PARAM_COUNT; ++i) sync_single_param_bf16(ctx, ctx->params[i]);
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_get_diagnostics(OsaiQuartzCtx* ctx, OsaiQuartzDiagnostics* out_diag) {
    if (!ctx || !out_diag) return -1;
    std::memset(out_diag, 0, sizeof(*out_diag));
    OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    float lg = 0.0f;
    OQ_CUDA_CHECK(cudaMemcpy(&lg, ctx->params[OQ_PARAM_LOG_GAMMA].f32, sizeof(float), cudaMemcpyDeviceToHost));
    out_diag->gamma = expf(lg);
    out_diag->n_scales = ctx->cfg.n_scales;
    out_diag->h_ep = ctx->cfg.h_ep;
    float lams[kMaxEchoScales]{};
    OQ_CUDA_CHECK(cudaMemcpy(lams, ctx->params[OQ_PARAM_LOGIT_LAMBDA].f32, (size_t)ctx->cfg.n_scales * sizeof(float), cudaMemcpyDeviceToHost));
    for (int s = 0; s < ctx->cfg.n_scales; ++s) out_diag->lambdas[s] = sigmoid_f32(lams[s]);
    int hd = ctx->cfg.h_ep < 32 ? ctx->cfg.h_ep : 32;
    float lds[32]{};
    OQ_CUDA_CHECK(cudaMemcpy(lds, ctx->params[OQ_PARAM_LOG_DECAY].f32, (size_t)hd * sizeof(float), cudaMemcpyDeviceToHost));
    for (int h = 0; h < hd; ++h) out_diag->decays[h] = expf(lds[h]);
    return 0;
}

extern "C" int osai_quartz_get_metrics(OsaiQuartzCtx* ctx, OsaiQuartzMetrics* out_metrics) {
    if (!ctx || !out_metrics) return -1;
    double d8[8]{};
    OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    OQ_CUDA_CHECK(cudaMemcpy(d8, ctx->d_metrics, sizeof(d8), cudaMemcpyDeviceToHost));
    const double act = d8[6];
    std::memset(out_metrics, 0, sizeof(*out_metrics));
    out_metrics->active_tokens = (uint64_t)(act + 0.5);
    if (act > 0.0) {
        out_metrics->loss = d8[0] / act;
        out_metrics->ce_loss = d8[1] / act;
        out_metrics->mean_ticks = d8[2] / act;
        out_metrics->mean_effort = d8[3] / act;
        out_metrics->mean_settle = d8[4] / act;
        out_metrics->accuracy = d8[5] / act;
    }
    out_metrics->grad_norm = (float)sqrt(d8[7] >= 0.0 ? d8[7] : 0.0);
    return 0;
}

extern "C" int osai_quartz_get_grad_norm(OsaiQuartzCtx* ctx, float* out_norm) {
    if (!ctx || !out_norm) return -1;
    double sq = 0.0;
    OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    OQ_CUDA_CHECK(cudaMemcpy(&sq, ctx->d_metrics + 7, sizeof(double), cudaMemcpyDeviceToHost));
    *out_norm = (float)sqrt(sq >= 0.0 ? sq : 0.0);
    return 0;
}

extern "C" int osai_quartz_get_last_tick_stats(
    OsaiQuartzCtx* ctx,
    float* host_z_next_k,
    float* host_effort_k,
    float* host_settle_k,
    float* host_hazard_k,
    float* host_p_pop_k,
    float* host_ce_k,
    int max_bt
) {
    if (!ctx) return -1;
    OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    const int k_max = ctx->cfg.k_max;
    const int d_z = ctx->cfg.d_z;
    const size_t n = (size_t)k_max * (size_t)max_bt;
    if (host_effort_k) OQ_CUDA_CHECK(cudaMemcpy(host_effort_k, ctx->tk_effort, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_settle_k) OQ_CUDA_CHECK(cudaMemcpy(host_settle_k, ctx->tk_settle, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_hazard_k) OQ_CUDA_CHECK(cudaMemcpy(host_hazard_k, ctx->tk_hazard, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_p_pop_k) OQ_CUDA_CHECK(cudaMemcpy(host_p_pop_k, ctx->tk_p_pop, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_ce_k) OQ_CUDA_CHECK(cudaMemcpy(host_ce_k, ctx->tk_ce, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_z_next_k) {
        size_t elems = n * (size_t)d_z;
        __nv_bfloat16* tmp = static_cast<__nv_bfloat16*>(std::malloc(elems * sizeof(__nv_bfloat16)));
        if (!tmp) return -3;
        cudaError_t e = cudaMemcpy(tmp, ctx->tk_z_next, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
        if (e == cudaSuccess) {
            for (size_t i = 0; i < elems; ++i) host_z_next_k[i] = __bfloat162float(tmp[i]);
        }
        std::free(tmp);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

extern "C" int osai_quartz_zero_grad(OsaiQuartzCtx* ctx) {
    if (!ctx) return -1;
    for (int i = 0; i < OQ_PARAM_COUNT; ++i) {
        if (ctx->params[i].phys_len > 0) {
            OQ_CUDA_CHECK(cudaMemsetAsync(
                ctx->params[i].grad, 0, ctx->params[i].phys_len * sizeof(float), ctx->stream
            ));
        }
    }
    OQ_CUDA_CHECK(cudaMemsetAsync(ctx->d_metrics + 7, 0, sizeof(double), ctx->stream));
    return 0;
}

extern "C" int osai_quartz_upload_batch(
    OsaiQuartzCtx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
) {
    if (!ctx || !host_inputs || !host_targets) return -1;
    if (batch_size <= 0 || batch_size > ctx->cfg.max_batch ||
        seq_len <= 0 || seq_len > ctx->cfg.max_seq_len) return -2;
    const int bt = batch_size * seq_len;
    OQ_CUDA_CHECK(cudaMemcpyAsync(ctx->d_inputs, host_inputs, (size_t)bt * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    OQ_CUDA_CHECK(cudaMemcpyAsync(ctx->d_targets, host_targets, (size_t)bt * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    int act = 0;
    for (int i = 0; i < bt; ++i) {
        if (host_targets[i] != OSAI_QUARTZ_IGNORE_TARGET) ++act;
    }
    ctx->last_active_tokens = act;
    return 0;
}

extern "C" int osai_quartz_forward(OsaiQuartzCtx* ctx, int B, int T, int compute_loss) {
    if (!ctx || B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -1;
    const OsaiQuartzConfig& c = ctx->cfg;
    const int BT = B * T;
    const int prec = c.precision;
    int rc = 0;

    /* 1. Embedding + EchoBinder scan -> Frozen EpisodicTape (K, V) + z0 */
    {
        const size_t total = (size_t)BT * c.d_mem;
        k_embed_fwd<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_inputs, ctx->params[OQ_PARAM_EMBED].bf16, ctx->e_bf16, BT, c.d_mem
        );
    }
    if ((rc = osai_quartz_echo_fwd(
            ctx, B, T, c.n_scales, c.d_mem,
            ctx->e_bf16,
            ctx->params[OQ_PARAM_LOGIT_LAMBDA].f32,
            ctx->params[OQ_PARAM_SCALE_MIX].f32,
            ctx->s_all_f32, ctx->bind_in_bf16)) != 0) return rc;

    if ((rc = osai_quartz_linear_fwd(
            ctx, BT, c.d_mem, 2 * c.d_mem,
            ctx->bind_in_bf16, ctx->params[OQ_PARAM_W_BIND].bf16,
            ctx->params[OQ_PARAM_B_BIND].f32, ctx->u_pre_bf16, prec)) != 0) return rc;

    k_tanh_bf16<<<(int)(((size_t)BT * c.d_mem + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->u_pre_bf16, ctx->u_bf16, (size_t)BT * c.d_mem
    );

    if ((rc = osai_quartz_linear_fwd(
            ctx, BT, c.d_k, c.d_mem, ctx->u_bf16, ctx->params[OQ_PARAM_W_K].bf16, nullptr, ctx->tape_k_bf16, prec)) != 0) return rc;
    if ((rc = osai_quartz_linear_fwd(
            ctx, BT, c.d_v, c.d_mem, ctx->u_bf16, ctx->params[OQ_PARAM_W_V].bf16, nullptr, ctx->tape_v_bf16, prec)) != 0) return rc;
    if ((rc = osai_quartz_linear_fwd(
            ctx, BT, c.d_z, c.d_mem, ctx->u_bf16, ctx->params[OQ_PARAM_W_SEED].bf16, nullptr, ctx->z0_bf16, prec)) != 0) return rc;

    const __nv_bfloat16* w_out_bf16 = c.tie_embed ? ctx->params[OQ_PARAM_EMBED].bf16 : ctx->params[OQ_PARAM_W_OUT].bf16;

    /* 2. K_max recurrent latent thought ticks over the single frozen tape */
    for (int k = 0; k < c.k_max; ++k) {
        const size_t k_bt = (size_t)k * BT;
        const size_t k_bt_z = k_bt * c.d_z;
        const size_t k_bt_k = k_bt * c.d_k;
        const size_t k_bt_v = k_bt * c.d_v;
        const size_t k_bt_inp = k_bt * ctx->d_inp_pad;
        const size_t k_bt_hm = k_bt * c.h_lt * c.ltm_top_m;

        __nv_bfloat16* z_in_k = ctx->tk_z_in + k_bt_z;
        const __nv_bfloat16* z_src = (k == 0) ? ctx->z0_bf16 : (ctx->tk_z_next + (size_t)(k - 1) * BT * c.d_z);
        OQ_CUDA_CHECK(cudaMemcpyAsync(z_in_k, z_src, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));

        __nv_bfloat16* z_hat_k = ctx->tk_z_hat + k_bt_z;
        float* inv_rms_z_k = ctx->tk_inv_rms_z + k_bt;
        k_rms_norm_fwd<<<BT, 256, 0, ctx->stream>>>(z_in_k, z_hat_k, inv_rms_z_k, BT, c.d_z, c.rms_eps);

        /* Multi-head episodic tape read */
        __nv_bfloat16* q_ep_k = ctx->tk_q_ep + k_bt_k;
        if ((rc = osai_quartz_linear_fwd(
                ctx, BT, c.d_k, c.d_z, z_hat_k, ctx->params[OQ_PARAM_W_QEP].bf16, nullptr, q_ep_k, prec)) != 0) return rc;
        if ((rc = osai_quartz_episodic_read_fwd(
                ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                q_ep_k, ctx->tape_k_bf16, ctx->tape_v_bf16, ctx->params[OQ_PARAM_LOG_DECAY].f32,
                ctx->tk_r_ep + k_bt_v, ctx->tk_ep_lse + k_bt * c.h_ep)) != 0) return rc;

        /* Effort gate */
        k_effort_fwd<<<BT, 256, 0, ctx->stream>>>(
            BT, c.d_z, c.d_v, c.d_phase, k, c.k_max,
            z_hat_k, ctx->tk_r_ep + k_bt_v,
            ctx->params[OQ_PARAM_W_E].f32, ctx->params[OQ_PARAM_B_E].f32,
            ctx->tk_effort + k_bt
        );

        /* Multi-head dormant Product-Key LTM sparse read */
        __nv_bfloat16* q_lt_k = ctx->tk_q_lt + k_bt_k;
        if ((rc = osai_quartz_linear_fwd(
                ctx, BT, c.d_k, c.d_z, z_hat_k, ctx->params[OQ_PARAM_W_QLT].bf16, nullptr, q_lt_k, prec)) != 0) return rc;
        if ((rc = osai_quartz_ltm_sparse_fwd(
                ctx, BT, c.h_lt, c.ltm_grid, ctx->d_pk_h, ctx->d_v_lt, c.ltm_top_m, ctx->cand_w,
                q_lt_k, ctx->params[OQ_PARAM_LTM_K1].bf16, ctx->params[OQ_PARAM_LTM_K2].bf16,
                ctx->params[OQ_PARAM_LTM_VMEM].bf16,
                ctx->tk_r_lt_raw + k_bt_v,
                ctx->tk_ltm_slot + k_bt_hm, ctx->tk_ltm_i + k_bt_hm,
                ctx->tk_ltm_j + k_bt_hm, ctx->tk_ltm_w + k_bt_hm)) != 0) return rc;

        /* Pack padded ODE input [z_hat, r_ep, effort*r_lt_raw, phi, 0...0] */
        __nv_bfloat16* inp_k = ctx->tk_inp_pad + k_bt_inp;
        k_pack_ode_inp<<<BT, 256, 0, ctx->stream>>>(
            BT, c.d_z, c.d_v, c.d_phase, ctx->d_inp_pad, k, c.k_max,
            z_hat_k, ctx->tk_r_ep + k_bt_v, ctx->tk_r_lt_raw + k_bt_v, ctx->tk_effort + k_bt, inp_k
        );

        /* Contractive ODE candidate & gate */
        if (c.d_ode == 0) {
            if ((rc = osai_quartz_linear_fwd(
                    ctx, BT, c.d_z, ctx->d_inp_pad, inp_k, ctx->params[OQ_PARAM_W_C1].bf16,
                    ctx->params[OQ_PARAM_B_C1].f32, ctx->cand_pre_tmp, prec)) != 0) return rc;
        } else {
            __nv_bfloat16* h_pre_k = ctx->tk_ode_h_pre + k_bt * c.d_ode;
            if ((rc = osai_quartz_linear_fwd(
                    ctx, BT, c.d_ode, ctx->d_inp_pad, inp_k, ctx->params[OQ_PARAM_W_C1].bf16,
                    ctx->params[OQ_PARAM_B_C1].f32, h_pre_k, prec)) != 0) return rc;
            k_silu_bf16<<<(int)(((size_t)BT * c.d_ode + 255u) / 256u), 256, 0, ctx->stream>>>(
                h_pre_k, ctx->ode_h_tmp, (size_t)BT * c.d_ode
            );
            if ((rc = osai_quartz_linear_fwd(
                    ctx, BT, c.d_z, c.d_ode, ctx->ode_h_tmp, ctx->params[OQ_PARAM_W_C2].bf16,
                    ctx->params[OQ_PARAM_B_C2].f32, ctx->cand_pre_tmp, prec)) != 0) return rc;
        }
        if ((rc = osai_quartz_linear_fwd(
                ctx, BT, c.d_z, ctx->d_inp_pad, inp_k, ctx->params[OQ_PARAM_W_G].bf16,
                ctx->params[OQ_PARAM_B_G].f32, ctx->gate_pre_tmp, prec)) != 0) return rc;

        if ((rc = osai_quartz_ode_fire_fwd(
                ctx, BT, c.d_z, c.settle_eps,
                z_in_k, ctx->cand_pre_tmp, ctx->gate_pre_tmp,
                ctx->params[OQ_PARAM_W_POP].f32, ctx->params[OQ_PARAM_LOG_GAMMA].f32, ctx->params[OQ_PARAM_B_POP].f32,
                ctx->tk_cand + k_bt_z, ctx->tk_gate + k_bt_z, ctx->tk_dz + k_bt_z, ctx->tk_z_next + k_bt_z,
                ctx->tk_dz_norm + k_bt, ctx->tk_z_norm + k_bt, ctx->tk_settle + k_bt, ctx->tk_hazard + k_bt)) != 0) return rc;

        /* Discrete readout RMSNorm + logits -> CE + LSE + pred (no [K, BT, V] HBM allocation!) */
        __nv_bfloat16* z_out_hat_k = ctx->tk_z_out_hat + k_bt_z;
        k_rms_norm_fwd<<<BT, 256, 0, ctx->stream>>>(
            ctx->tk_z_next + k_bt_z, z_out_hat_k, ctx->tk_inv_rms_out + k_bt, BT, c.d_z, c.rms_eps
        );
        if ((rc = osai_quartz_linear_fwd(
                ctx, BT, c.vocab_size, c.d_z, z_out_hat_k, w_out_bf16,
                ctx->params[OQ_PARAM_B_OUT].f32, ctx->logits_tmp, prec)) != 0) return rc;

        if (compute_loss) {
            if ((rc = osai_quartz_expected_pop_ce_fwd_bwd_tick(
                    ctx, BT, c.vocab_size, 0.0f,
                    ctx->logits_tmp, ctx->d_targets, nullptr,
                    nullptr, ctx->tk_ce + k_bt, ctx->tk_lse_out + k_bt, ctx->tk_pred + k_bt, nullptr)) != 0) return rc;
        }
    }

    if (compute_loss) {
        OQ_CUDA_CHECK(cudaMemsetAsync(ctx->d_metrics, 0, 7 * sizeof(double), ctx->stream));
        k_survival_and_loss_bwd<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
            BT, c.k_max, c.beta_tick, c.beta_effort, c.pop_threshold,
            ctx->d_targets,
            ctx->tk_hazard, ctx->tk_effort, ctx->tk_settle, ctx->tk_ce, ctx->tk_pred,
            ctx->tk_survival, ctx->tk_p_pop, ctx->tk_d_effort_loss, ctx->tk_d_h,
            ctx->d_metrics
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_backward(OsaiQuartzCtx* ctx, int B, int T, float loss_scale_override) {
    if (!ctx || B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -1;
    const OsaiQuartzConfig& c = ctx->cfg;
    const int BT = B * T;
    const int prec = c.precision;
    int rc = 0;

    float loss_scale = loss_scale_override;
    if (loss_scale <= 0.0f) {
        if (ctx->last_active_tokens <= 0) return 0;
        loss_scale = 1.0f / (float)ctx->last_active_tokens;
    }

    OQ_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
    OQ_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
    OQ_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_carry, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));

    const __nv_bfloat16* w_out_bf16 = c.tie_embed ? ctx->params[OQ_PARAM_EMBED].bf16 : ctx->params[OQ_PARAM_W_OUT].bf16;
    float* dw_out_f32 = c.tie_embed ? ctx->params[OQ_PARAM_EMBED].grad : ctx->params[OQ_PARAM_W_OUT].grad;

    for (int k = c.k_max - 1; k >= 0; --k) {
        const size_t k_bt = (size_t)k * BT;
        const size_t k_bt_z = k_bt * c.d_z;
        const size_t k_bt_k = k_bt * c.d_k;
        const size_t k_bt_v = k_bt * c.d_v;
        const size_t k_bt_inp = k_bt * ctx->d_inp_pad;
        const size_t k_bt_hm = k_bt * c.h_lt * c.ltm_top_m;

        /* 1. Recompute logits_k, compute d_logits_k in-place, accumulate dW_out/dB_out, d_z_out_hat */
        __nv_bfloat16* z_out_hat_k = ctx->tk_z_out_hat + k_bt_z;
        if ((rc = osai_quartz_linear_fwd(
                ctx, BT, c.vocab_size, c.d_z, z_out_hat_k, w_out_bf16,
                ctx->params[OQ_PARAM_B_OUT].f32, ctx->logits_tmp, prec)) != 0) return rc;
        if ((rc = osai_quartz_expected_pop_ce_fwd_bwd_tick(
                ctx, BT, c.vocab_size, loss_scale,
                ctx->logits_tmp, ctx->d_targets, ctx->tk_p_pop + k_bt,
                ctx->logits_tmp, nullptr, ctx->tk_lse_out + k_bt, nullptr,
                ctx->params[OQ_PARAM_B_OUT].grad)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.vocab_size, c.d_z,
                ctx->logits_tmp, z_out_hat_k, w_out_bf16,
                dw_out_f32, nullptr, ctx->d_z_out_hat_tmp, 0, prec)) != 0) return rc;

        /* Accumulate RMSNorm bwd into d_z_carry */
        k_rms_norm_bwd_accum<<<BT, 256, 0, ctx->stream>>>(
            ctx->tk_z_next + k_bt_z, ctx->tk_inv_rms_out + k_bt,
            ctx->d_z_out_hat_tmp, ctx->d_z_carry, BT, c.d_z
        );

        /* Scale d_h[k] and d_effort_loss[k] by loss_scale */
        k_scale_slice_f32<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->tk_d_h + k_bt, ctx->d_h_scaled_tmp, loss_scale, BT
        );
        k_scale_slice_f32<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->tk_d_effort_loss + k_bt, ctx->d_effort_scaled_tmp, loss_scale, BT
        );

        /* 2. ODE + Fire backward -> d_cand_pre, d_gate_pre, d_z_in */
        if ((rc = osai_quartz_ode_fire_bwd(
                ctx, BT, c.d_z, c.settle_eps,
                ctx->tk_z_in + k_bt_z, ctx->tk_cand + k_bt_z, ctx->tk_gate + k_bt_z,
                ctx->tk_dz + k_bt_z, ctx->tk_z_next + k_bt_z,
                ctx->tk_dz_norm + k_bt, ctx->tk_z_norm + k_bt,
                ctx->tk_settle + k_bt, ctx->tk_hazard + k_bt,
                ctx->params[OQ_PARAM_W_POP].f32, ctx->params[OQ_PARAM_LOG_GAMMA].f32,
                ctx->d_z_carry, ctx->d_h_scaled_tmp,
                ctx->d_cand_pre_tmp, ctx->d_gate_pre_tmp, ctx->d_z_in_tmp,
                ctx->params[OQ_PARAM_W_POP].grad,
                ctx->params[OQ_PARAM_LOG_GAMMA].grad,
                ctx->params[OQ_PARAM_B_POP].grad)) != 0) return rc;

        /* 3. Gate backward (overwrites d_inp_pad_tmp) */
        __nv_bfloat16* inp_k = ctx->tk_inp_pad + k_bt_inp;
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_z, ctx->d_inp_pad,
                ctx->d_gate_pre_tmp, inp_k, ctx->params[OQ_PARAM_W_G].bf16,
                ctx->params[OQ_PARAM_W_G].grad, ctx->params[OQ_PARAM_B_G].grad,
                ctx->d_inp_pad_tmp, 0, prec)) != 0) return rc;

        /* 4. Candidate backward (accumulates into d_inp_pad_tmp) */
        if (c.d_ode == 0) {
            if ((rc = linear_bwd_dw_dx(
                    ctx, BT, c.d_z, ctx->d_inp_pad,
                    ctx->d_cand_pre_tmp, inp_k, ctx->params[OQ_PARAM_W_C1].bf16,
                    ctx->params[OQ_PARAM_W_C1].grad, ctx->params[OQ_PARAM_B_C1].grad,
                    ctx->d_inp_pad_tmp, 1, prec)) != 0) return rc;
        } else {
            __nv_bfloat16* h_pre_k = ctx->tk_ode_h_pre + k_bt * c.d_ode;
            k_silu_bf16<<<(int)(((size_t)BT * c.d_ode + 255u) / 256u), 256, 0, ctx->stream>>>(
                h_pre_k, ctx->ode_h_tmp, (size_t)BT * c.d_ode
            );
            if ((rc = linear_bwd_dw_dx(
                    ctx, BT, c.d_z, c.d_ode,
                    ctx->d_cand_pre_tmp, ctx->ode_h_tmp, ctx->params[OQ_PARAM_W_C2].bf16,
                    ctx->params[OQ_PARAM_W_C2].grad, ctx->params[OQ_PARAM_B_C2].grad,
                    ctx->d_ode_h_tmp, 0, prec)) != 0) return rc;
            k_silu_bwd_bf16<<<(int)(((size_t)BT * c.d_ode + 255u) / 256u), 256, 0, ctx->stream>>>(
                h_pre_k, ctx->d_ode_h_tmp, ctx->d_ode_h_pre_tmp, (size_t)BT * c.d_ode
            );
            if ((rc = linear_bwd_dw_dx(
                    ctx, BT, c.d_ode, ctx->d_inp_pad,
                    ctx->d_ode_h_pre_tmp, inp_k, ctx->params[OQ_PARAM_W_C1].bf16,
                    ctx->params[OQ_PARAM_W_C1].grad, ctx->params[OQ_PARAM_B_C1].grad,
                    ctx->d_inp_pad_tmp, 1, prec)) != 0) return rc;
        }

        /* 5. Unpack d_inp_pad + effort gate backward */
        __nv_bfloat16* z_hat_k = ctx->tk_z_hat + k_bt_z;
        k_unpack_inp_and_effort_bwd<<<BT, 256, 0, ctx->stream>>>(
            BT, c.d_z, c.d_v, c.d_phase, ctx->d_inp_pad, k, c.k_max,
            ctx->d_inp_pad_tmp, z_hat_k, ctx->tk_r_ep + k_bt_v, ctx->tk_r_lt_raw + k_bt_v,
            ctx->tk_effort + k_bt, ctx->d_effort_scaled_tmp, ctx->params[OQ_PARAM_W_E].f32,
            ctx->d_zhat_tmp, ctx->d_rep_tmp, ctx->d_rlt_raw_tmp,
            ctx->params[OQ_PARAM_W_E].grad, ctx->params[OQ_PARAM_B_E].grad
        );

        /* 6. Sparse LTM read backward (atomicAdd ONLY into touched m rows!) */
        if ((rc = osai_quartz_ltm_sparse_bwd(
                ctx, BT, c.h_lt, c.ltm_grid, ctx->d_pk_h, ctx->d_v_lt, c.ltm_top_m,
                ctx->tk_q_lt + k_bt_k,
                ctx->params[OQ_PARAM_LTM_K1].bf16, ctx->params[OQ_PARAM_LTM_K2].bf16,
                ctx->params[OQ_PARAM_LTM_VMEM].bf16,
                ctx->tk_ltm_slot + k_bt_hm, ctx->tk_ltm_i + k_bt_hm,
                ctx->tk_ltm_j + k_bt_hm, ctx->tk_ltm_w + k_bt_hm,
                ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                ctx->params[OQ_PARAM_LTM_K1].grad,
                ctx->params[OQ_PARAM_LTM_K2].grad,
                ctx->params[OQ_PARAM_LTM_VMEM].grad)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_k, c.d_z,
                ctx->d_qlt_tmp, z_hat_k, ctx->params[OQ_PARAM_W_QLT].bf16,
                ctx->params[OQ_PARAM_W_QLT].grad, nullptr, ctx->d_zhat_tmp, 1, prec)) != 0) return rc;

        /* 7. Episodic tape read backward (accumulates into frozen tape dK, dV!) */
        if ((rc = osai_quartz_episodic_read_bwd(
                ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                ctx->tk_q_ep + k_bt_k, ctx->tape_k_bf16, ctx->tape_v_bf16,
                ctx->params[OQ_PARAM_LOG_DECAY].f32,
                ctx->tk_r_ep + k_bt_v, ctx->tk_ep_lse + k_bt * c.h_ep,
                ctx->d_rep_tmp, ctx->d_qep_tmp,
                ctx->d_tape_k_f32, ctx->d_tape_v_f32, ctx->params[OQ_PARAM_LOG_DECAY].grad)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_k, c.d_z,
                ctx->d_qep_tmp, z_hat_k, ctx->params[OQ_PARAM_W_QEP].bf16,
                ctx->params[OQ_PARAM_W_QEP].grad, nullptr, ctx->d_zhat_tmp, 1, prec)) != 0) return rc;

        /* 8. RMSNorm backward into d_z_in_tmp -> next tick carry */
        k_rms_norm_bwd_accum<<<BT, 256, 0, ctx->stream>>>(
            ctx->tk_z_in + k_bt_z, ctx->tk_inv_rms_z + k_bt,
            ctx->d_zhat_tmp, ctx->d_z_in_tmp, BT, c.d_z
        );
        std::swap(ctx->d_z_carry, ctx->d_z_in_tmp);
    }

    /* Backpropagate frozen tape dK, dV + frontier seed d_z0 into EchoBinder once */
    {
        const size_t nk = (size_t)BT * c.d_k;
        const size_t nv = (size_t)BT * c.d_v;
        k_f32_to_bf16<<<(int)((nk + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->d_tape_k_f32, ctx->d_tape_k_bf16, nk);
        k_f32_to_bf16<<<(int)((nv + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->d_tape_v_f32, ctx->d_tape_v_bf16, nv);
    }
    if ((rc = linear_bwd_dw_dx(
            ctx, BT, c.d_k, c.d_mem, ctx->d_tape_k_bf16, ctx->u_bf16, ctx->params[OQ_PARAM_W_K].bf16,
            ctx->params[OQ_PARAM_W_K].grad, nullptr, ctx->d_u_tmp, 0, prec)) != 0) return rc;
    if ((rc = linear_bwd_dw_dx(
            ctx, BT, c.d_v, c.d_mem, ctx->d_tape_v_bf16, ctx->u_bf16, ctx->params[OQ_PARAM_W_V].bf16,
            ctx->params[OQ_PARAM_W_V].grad, nullptr, ctx->d_u_tmp, 1, prec)) != 0) return rc;
    if ((rc = linear_bwd_dw_dx(
            ctx, BT, c.d_z, c.d_mem, ctx->d_z_carry, ctx->u_bf16, ctx->params[OQ_PARAM_W_SEED].bf16,
            ctx->params[OQ_PARAM_W_SEED].grad, nullptr, ctx->d_u_tmp, 1, prec)) != 0) return rc;

    k_tanh_bwd_bf16<<<(int)(((size_t)BT * c.d_mem + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->u_bf16, ctx->d_u_tmp, ctx->d_u_tmp, (size_t)BT * c.d_mem
    );
    if ((rc = linear_bwd_dw_dx(
            ctx, BT, c.d_mem, 2 * c.d_mem,
            ctx->d_u_tmp, ctx->bind_in_bf16, ctx->params[OQ_PARAM_W_BIND].bf16,
            ctx->params[OQ_PARAM_W_BIND].grad, ctx->params[OQ_PARAM_B_BIND].grad,
            ctx->d_bind_in_tmp, 0, prec)) != 0) return rc;

    if ((rc = osai_quartz_echo_bwd(
            ctx, B, T, c.n_scales, c.d_mem,
            ctx->e_bf16,
            ctx->params[OQ_PARAM_LOGIT_LAMBDA].f32,
            ctx->params[OQ_PARAM_SCALE_MIX].f32,
            ctx->s_all_f32, ctx->d_bind_in_tmp,
            ctx->d_e_f32,
            ctx->params[OQ_PARAM_LOGIT_LAMBDA].grad,
            ctx->params[OQ_PARAM_SCALE_MIX].grad)) != 0) return rc;

    {
        const size_t total = (size_t)BT * c.d_mem;
        k_embed_bwd_accum<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_inputs, ctx->d_e_f32, ctx->params[OQ_PARAM_EMBED].grad, BT, c.d_mem
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_adamw_step(
    OsaiQuartzCtx* ctx,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float max_grad_norm
) {
    if (!ctx) return -1;
    ctx->step_count += 1;
    const double t_d = (double)ctx->step_count;
    const float inv_bc1 = (float)(1.0 / (1.0 - std::pow((double)beta1, t_d)));
    const float inv_bc2 = (float)(1.0 / (1.0 - std::pow((double)beta2, t_d)));

    OQ_CUDA_CHECK(cudaMemsetAsync(ctx->d_metrics + 7, 0, sizeof(double), ctx->stream));
    for (int i = 0; i < OQ_PARAM_COUNT; ++i) {
        const ParamTensor& p = ctx->params[i];
        if (p.phys_len == 0) continue;
        k_grad_sq_norm_f32<<<grid_1d(p.phys_len), 256, 0, ctx->stream>>>(
            p.grad, p.phys_len, ctx->d_metrics + 7
        );
    }
    for (int i = 0; i < OQ_PARAM_COUNT; ++i) {
        const ParamTensor& p = ctx->params[i];
        if (p.phys_len == 0) continue;
        const float wd = p.apply_wd ? weight_decay : 0.0f;
        const int blocks = (int)((p.phys_len + 255u) / 256u);
        k_adamw_update_f32_bf16<<<blocks, 256, 0, ctx->stream>>>(
            p.f32, p.needs_bf16 ? p.bf16 : nullptr, p.grad, p.m, p.v,
            p.phys_len, lr, beta1, beta2, eps, wd, max_grad_norm,
            inv_bc1, inv_bc2, ctx->d_metrics + 7
        );
    }
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * Streaming 1-Token FSM Inference on GPU
 * ============================================================================ */

__global__ void k_echo_step_1tok(
    int n_scales, int d_mem,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ bind_in
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_mem) return;
    const float et = __bfloat162float(e[d]);
    float ct = 0.0f;
    for (int s = 0; s < n_scales; ++s) {
        const float lam = sigmoid_f32(logit_lambda[s]);
        const float u = lam * state[s * d_mem + d] + (1.0f - lam) * et;
        state[s * d_mem + d] = u;
        ct += scale_mix[s * d_mem + d] * u;
    }
    bind_in[d] = __float2bfloat16_rn(et);
    bind_in[d_mem + d] = __float2bfloat16_rn(ct);
}

__global__ void __launch_bounds__(256) k_episodic_read_1tok(
    int t, int H_ep, int d_k_h, int d_v_h,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ tape_k,
    const __nv_bfloat16* __restrict__ tape_v,
    const float* __restrict__ log_decay,
    __nv_bfloat16* __restrict__ out_r
) {
    const int h = blockIdx.x;
    if (h >= H_ep) return;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x >= 32) return;
    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const float inv_sqrt_dk = rsqrtf((float)d_k_h);
    const float decay = expf(log_decay[h]);
    const __nv_bfloat16* q_row = q + h * d_k_h;

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f;
    if (d_k_h <= 64) {
        if (lane < d_k_h) q0 = __bfloat162float(q_row[lane]);
        if (lane + 32 < d_k_h) q1 = __bfloat162float(q_row[lane + 32]);
    }
    for (int j = 0; j <= t; ++j) {
        const __nv_bfloat16* k_row = tape_k + (size_t)j * d_k + h * d_k_h;
        const __nv_bfloat16* v_row = tape_v + (size_t)j * d_v + h * d_v_h;
        float p = 0.0f;
        if (d_k_h <= 64) {
            if (lane < d_k_h) p += q0 * __bfloat162float(k_row[lane]);
            if (lane + 32 < d_k_h) p += q1 * __bfloat162float(k_row[lane + 32]);
        } else {
            for (int d = lane; d < d_k_h; d += 32) p += __bfloat162float(q_row[d]) * __bfloat162float(k_row[d]);
        }
        const float score = warp_reduce_sum(p) * inv_sqrt_dk - decay * (float)(t - j);
        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        if (d_v_h <= 64) {
            if (lane < d_v_h) o0 = o0 * alpha + beta * __bfloat162float(v_row[lane]);
            if (lane + 32 < d_v_h) o1 = o1 * alpha + beta * __bfloat162float(v_row[lane + 32]);
        }
        m_i = m_new;
    }
    const float inv_l = 1.0f / l_i;
    __nv_bfloat16* out_row = out_r + h * d_v_h;
    if (d_v_h <= 64) {
        if (lane < d_v_h) out_row[lane] = __float2bfloat16_rn(o0 * inv_l);
        if (lane + 32 < d_v_h) out_row[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
    }
}

extern "C" int osai_quartz_infer_reset(OsaiQuartzCtx* ctx) {
    if (!ctx) return -1;
    ctx->infer_len = 0;
    OQ_CUDA_CHECK(cudaMemsetAsync(
        ctx->inf_echo_state, 0, (size_t)ctx->cfg.n_scales * ctx->cfg.d_mem * sizeof(float), ctx->stream
    ));
    return 0;
}

namespace {

int run_infer_encode_token(OsaiQuartzCtx* ctx, uint32_t token_in, int* out_t) {
    const OsaiQuartzConfig& c = ctx->cfg;
    if (ctx->infer_len >= c.max_seq_len) return -10;
    if (token_in >= (uint32_t)c.vocab_size) return -11;
    const int t = ctx->infer_len;
    OQ_CUDA_CHECK(cudaMemcpyAsync(ctx->inf_tok, &token_in, sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    k_embed_fwd<<<(c.d_mem + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->inf_tok, ctx->params[OQ_PARAM_EMBED].bf16, ctx->inf_e, 1, c.d_mem
    );
    k_echo_step_1tok<<<(c.d_mem + 127) / 128, 128, 0, ctx->stream>>>(
        c.n_scales, c.d_mem, ctx->inf_e,
        ctx->params[OQ_PARAM_LOGIT_LAMBDA].f32, ctx->params[OQ_PARAM_SCALE_MIX].f32,
        ctx->inf_echo_state, ctx->inf_bind_in
    );
    int rc = 0;
    if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_mem, 2 * c.d_mem, ctx->inf_bind_in,
            ctx->params[OQ_PARAM_W_BIND].bf16, ctx->params[OQ_PARAM_B_BIND].f32, ctx->inf_u, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    k_tanh_bf16<<<(c.d_mem + 255) / 256, 256, 0, ctx->stream>>>(ctx->inf_u, ctx->inf_u, (size_t)c.d_mem);
    if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_k, c.d_mem, ctx->inf_u,
            ctx->params[OQ_PARAM_W_K].bf16, nullptr, ctx->inf_tape_k + (size_t)t * c.d_k, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_v, c.d_mem, ctx->inf_u,
            ctx->params[OQ_PARAM_W_V].bf16, nullptr, ctx->inf_tape_v + (size_t)t * c.d_v, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_z, c.d_mem, ctx->inf_u,
            ctx->params[OQ_PARAM_W_SEED].bf16, nullptr, ctx->inf_z_cur, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    ctx->infer_len += 1;
    *out_t = t;
    return 0;
}

int run_infer_one_tick(OsaiQuartzCtx* ctx, int k, int t) {
    const OsaiQuartzConfig& c = ctx->cfg;
    int rc = 0;
    k_rms_norm_fwd<<<1, 256, 0, ctx->stream>>>(ctx->inf_z_cur, ctx->inf_z_hat, ctx->inf_inv_rms, 1, c.d_z, c.rms_eps);
    if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_k, c.d_z, ctx->inf_z_hat,
            ctx->params[OQ_PARAM_W_QEP].bf16, nullptr, ctx->inf_q_ep, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    k_episodic_read_1tok<<<c.h_ep, 32, 0, ctx->stream>>>(
        t, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
        ctx->inf_q_ep, ctx->inf_tape_k, ctx->inf_tape_v,
        ctx->params[OQ_PARAM_LOG_DECAY].f32, ctx->inf_r_ep
    );
    k_effort_fwd<<<1, 256, 0, ctx->stream>>>(
        1, c.d_z, c.d_v, c.d_phase, k, c.k_max,
        ctx->inf_z_hat, ctx->inf_r_ep,
        ctx->params[OQ_PARAM_W_E].f32, ctx->params[OQ_PARAM_B_E].f32, ctx->inf_effort
    );
    if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_k, c.d_z, ctx->inf_z_hat,
            ctx->params[OQ_PARAM_W_QLT].bf16, nullptr, ctx->inf_q_lt, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    if ((rc = osai_quartz_ltm_sparse_fwd(
            ctx, 1, c.h_lt, c.ltm_grid, ctx->d_pk_h, ctx->d_v_lt, c.ltm_top_m, ctx->cand_w,
            ctx->inf_q_lt, ctx->params[OQ_PARAM_LTM_K1].bf16, ctx->params[OQ_PARAM_LTM_K2].bf16,
            ctx->params[OQ_PARAM_LTM_VMEM].bf16, ctx->inf_r_lt_raw,
            ctx->inf_ltm_slot, ctx->inf_ltm_i, ctx->inf_ltm_j, ctx->inf_ltm_w)) != 0) return rc;
    k_pack_ode_inp<<<1, 256, 0, ctx->stream>>>(
        1, c.d_z, c.d_v, c.d_phase, ctx->d_inp_pad, k, c.k_max,
        ctx->inf_z_hat, ctx->inf_r_ep, ctx->inf_r_lt_raw, ctx->inf_effort, ctx->inf_inp_pad
    );
    if (c.d_ode == 0) {
        if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_z, ctx->d_inp_pad, ctx->inf_inp_pad,
                ctx->params[OQ_PARAM_W_C1].bf16, ctx->params[OQ_PARAM_B_C1].f32, ctx->inf_cand_pre, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    } else {
        if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_ode, ctx->d_inp_pad, ctx->inf_inp_pad,
                ctx->params[OQ_PARAM_W_C1].bf16, ctx->params[OQ_PARAM_B_C1].f32, ctx->inf_ode_h, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
        k_silu_bf16<<<(c.d_ode + 255) / 256, 256, 0, ctx->stream>>>(ctx->inf_ode_h, ctx->inf_ode_h, (size_t)c.d_ode);
        if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_z, c.d_ode, ctx->inf_ode_h,
                ctx->params[OQ_PARAM_W_C2].bf16, ctx->params[OQ_PARAM_B_C2].f32, ctx->inf_cand_pre, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    }
    if ((rc = osai_quartz_linear_fwd(ctx, 1, c.d_z, ctx->d_inp_pad, ctx->inf_inp_pad,
            ctx->params[OQ_PARAM_W_G].bf16, ctx->params[OQ_PARAM_B_G].f32, ctx->inf_gate_pre, OSAI_QUARTZ_PREC_BF16)) != 0) return rc;
    return osai_quartz_ode_fire_fwd(
        ctx, 1, c.d_z, c.settle_eps,
        ctx->inf_z_cur, ctx->inf_cand_pre, ctx->inf_gate_pre,
        ctx->params[OQ_PARAM_W_POP].f32, ctx->params[OQ_PARAM_LOG_GAMMA].f32, ctx->params[OQ_PARAM_B_POP].f32,
        ctx->inf_cand, ctx->inf_gate, ctx->inf_dz, ctx->inf_z_nxt,
        ctx->inf_dz_norm, ctx->inf_z_norm, ctx->inf_settle, ctx->inf_hazard
    );
}

int run_infer_readout(OsaiQuartzCtx* ctx, float* host_logits_out, uint32_t* out_best_tok) {
    const OsaiQuartzConfig& c = ctx->cfg;
    const __nv_bfloat16* w_out_bf16 = c.tie_embed ? ctx->params[OQ_PARAM_EMBED].bf16 : ctx->params[OQ_PARAM_W_OUT].bf16;
    k_rms_norm_fwd<<<1, 256, 0, ctx->stream>>>(ctx->inf_z_cur, ctx->inf_z_hat, ctx->inf_inv_rms, 1, c.d_z, c.rms_eps);
    int rc = osai_quartz_linear_fwd(ctx, 1, c.vocab_size, c.d_z, ctx->inf_z_hat,
        w_out_bf16, ctx->params[OQ_PARAM_B_OUT].f32, ctx->inf_logits, OSAI_QUARTZ_PREC_BF16);
    if (rc != 0) return rc;
    k_bf16_to_f32<<<(c.vocab_size + 255) / 256, 256, 0, ctx->stream>>>(ctx->inf_logits, ctx->inf_logits_f32, (size_t)c.vocab_size);
    OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    float* tmp = host_logits_out ? host_logits_out : static_cast<float*>(std::malloc((size_t)c.vocab_size * sizeof(float)));
    if (!tmp) return -3;
    cudaError_t e = cudaMemcpy(tmp, ctx->inf_logits_f32, (size_t)c.vocab_size * sizeof(float), cudaMemcpyDeviceToHost);
    if (e == cudaSuccess && out_best_tok) {
        uint32_t best = 0;
        float bv = tmp[0];
        for (int v = 1; v < c.vocab_size; ++v) {
            if (tmp[v] > bv) { bv = tmp[v]; best = (uint32_t)v; }
        }
        *out_best_tok = best;
    }
    if (!host_logits_out) std::free(tmp);
    return (int)e;
}

} /* anonymous namespace */

extern "C" int osai_quartz_infer_step(
    OsaiQuartzCtx* ctx,
    uint32_t token_in,
    int max_infer_ticks,
    OsaiQuartzPopResult* out_res,
    float* host_out_logits
) {
    if (!ctx || !out_res || max_infer_ticks <= 0) return -1;
    int t = 0;
    int rc = run_infer_encode_token(ctx, token_in, &t);
    if (rc != 0) return rc;

    float survival = 1.0f;
    float effort_sum = 0.0f;
    float last_settle = 0.0f;
    float last_hazard = 0.0f;
    int ticks_used = 0;

    for (int k = 0; k < max_infer_ticks; ++k) {
        if ((rc = run_infer_one_tick(ctx, k, t)) != 0) return rc;
        std::swap(ctx->inf_z_cur, ctx->inf_z_nxt);
        float ef = 0.0f, st = 0.0f, hz = 0.0f;
        OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        OQ_CUDA_CHECK(cudaMemcpy(&ef, ctx->inf_effort, sizeof(float), cudaMemcpyDeviceToHost));
        OQ_CUDA_CHECK(cudaMemcpy(&st, ctx->inf_settle, sizeof(float), cudaMemcpyDeviceToHost));
        OQ_CUDA_CHECK(cudaMemcpy(&hz, ctx->inf_hazard, sizeof(float), cudaMemcpyDeviceToHost));
        effort_sum += ef;
        last_settle = st;
        last_hazard = hz;
        survival *= (1.0f - hz);
        ticks_used = k + 1;
        if (1.0f - survival >= ctx->cfg.pop_threshold) break;
    }

    uint32_t best_tok = 0;
    if ((rc = run_infer_readout(ctx, host_out_logits, &best_tok)) != 0) return rc;
    out_res->token = best_tok;
    out_res->ticks_used = ticks_used;
    out_res->mean_effort = effort_sum / (float)ticks_used;
    out_res->final_settle = last_settle;
    out_res->final_hazard = last_hazard;
    return 0;
}

extern "C" int osai_quartz_infer_step_trace(
    OsaiQuartzCtx* ctx,
    uint32_t token_in,
    int n_ticks,
    float* host_z_next,
    float* host_effort,
    float* host_settle,
    float* host_hazard,
    float* host_logits
) {
    if (!ctx || n_ticks <= 0) return -1;
    const OsaiQuartzConfig& c = ctx->cfg;
    int t = 0;
    int rc = run_infer_encode_token(ctx, token_in, &t);
    if (rc != 0) return rc;

    __nv_bfloat16* z_bf = static_cast<__nv_bfloat16*>(std::malloc((size_t)c.d_z * sizeof(__nv_bfloat16)));
    if (!z_bf) return -3;

    for (int k = 0; k < n_ticks; ++k) {
        if ((rc = run_infer_one_tick(ctx, k, t)) != 0) { std::free(z_bf); return rc; }
        std::swap(ctx->inf_z_cur, ctx->inf_z_nxt);
        OQ_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        if (host_effort) OQ_CUDA_CHECK(cudaMemcpy(&host_effort[k], ctx->inf_effort, sizeof(float), cudaMemcpyDeviceToHost));
        if (host_settle) OQ_CUDA_CHECK(cudaMemcpy(&host_settle[k], ctx->inf_settle, sizeof(float), cudaMemcpyDeviceToHost));
        if (host_hazard) OQ_CUDA_CHECK(cudaMemcpy(&host_hazard[k], ctx->inf_hazard, sizeof(float), cudaMemcpyDeviceToHost));
        if (host_z_next) {
            cudaError_t e = cudaMemcpy(z_bf, ctx->inf_z_cur, (size_t)c.d_z * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) { std::free(z_bf); return (int)e; }
            for (int d = 0; d < c.d_z; ++d) host_z_next[(size_t)k * c.d_z + d] = __bfloat162float(z_bf[d]);
        }
        if (host_logits) {
            uint32_t dummy = 0;
            if ((rc = run_infer_readout(ctx, host_logits + (size_t)k * c.vocab_size, &dummy)) != 0) {
                std::free(z_bf);
                return rc;
            }
        }
    }
    std::free(z_bf);
    return 0;
}

/* ============================================================================
 * Raw Device Memory Helpers (for parity harness)
 * ============================================================================ */

extern "C" void* osai_quartz_dev_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, align256_sz(bytes)) != cudaSuccess) return nullptr;
    cudaMemset(p, 0, align256_sz(bytes));
    cudaStreamSynchronize(nullptr);
    return p;
}

extern "C" void osai_quartz_dev_free(void* ptr) {
    if (ptr) {
        cudaDeviceSynchronize();
        cudaFree(ptr);
    }
}

extern "C" int osai_quartz_h2d(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return 0;
    OQ_CUDA_CHECK(cudaDeviceSynchronize());
    OQ_CUDA_CHECK(cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice));
    OQ_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return 0;
}

extern "C" int osai_quartz_d2h(void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    OQ_CUDA_CHECK(cudaDeviceSynchronize());
    OQ_CUDA_CHECK(cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost));
    OQ_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return 0;
}

extern "C" int osai_quartz_f32_to_bf16(OsaiQuartzCtx* ctx, const float* src_f32, void* dst_bf16, size_t n) {
    if (!ctx || n == 0) return 0;
    k_f32_to_bf16<<<(int)((n + 255u) / 256u), 256, 0, ctx->stream>>>(
        src_f32, static_cast<__nv_bfloat16*>(dst_bf16), n
    );
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_bf16_to_f32(OsaiQuartzCtx* ctx, const void* src_bf16, float* dst_f32, size_t n) {
    if (!ctx || n == 0) return 0;
    k_bf16_to_f32<<<(int)((n + 255u) / 256u), 256, 0, ctx->stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), dst_f32, n
    );
    OQ_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_dev_memset_zero(OsaiQuartzCtx* ctx, void* dst_dev, size_t bytes) {
    if (!ctx || !dst_dev || bytes == 0) return 0;
    OQ_CUDA_CHECK(cudaMemsetAsync(dst_dev, 0, bytes, ctx->stream));
    return 0;
}

extern "C" int osai_quartz_probe_cublaslt_fp8(int M, int N, int K) {
    if (M < 16 || N < 16 || K < 16 || (M & 15) || (N & 15) || (K & 15)) return -1;
    cudaFree(0);
    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return -2;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    float* dummy_scale = nullptr;
    cudaMalloc(&dummy_scale, 16);
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_scale, sizeof(dummy_scale));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_scale, sizeof(dummy_scale));
    cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, K, M, K);
    cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, N, M, N);
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kCublasWsBytes, sizeof(kCublasWsBytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, d, d, pref, 1, &heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(d);
    cublasLtMatrixLayoutDestroy(b);
    cublasLtMatrixLayoutDestroy(a);
    cublasLtMatmulDescDestroy(op);
    cudaFree(dummy_scale);
    cublasLtDestroy(lt);
    return (st == CUBLAS_STATUS_SUCCESS && returned > 0) ? 0 : (10000 + (int)st);
}
