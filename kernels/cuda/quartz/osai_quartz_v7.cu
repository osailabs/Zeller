#include "osai_quartz_v7.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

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
constexpr float kLog2e = 1.44269504088896340736f;
constexpr float kSoftcap = 4.0f;
constexpr float kInvSoftcap = 0.25f;
constexpr float kInvSoftcapSq = 0.0625f;
constexpr size_t kCublasWsBytes = 32u * 1024u * 1024u;
constexpr int kPlanCacheSize = 256;
constexpr int kMaxEchoScales = 16;
constexpr int kMaxLandTopM = 32;

#define OQ7_CUDA_CHECK(expr)                                                          \
    do {                                                                              \
        cudaError_t _e = (expr);                                                      \
        if (_e != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[OSAI-Quartz-v7] %s failed: %s (%s:%d)\n",          \
                         #expr, cudaGetErrorString(_e), __FILE__, __LINE__);          \
            return (int)_e;                                                           \
        }                                                                             \
    } while (0)

#define OQ7_LT_CHECK(expr)                                                            \
    do {                                                                              \
        cublasStatus_t _s = (expr);                                                   \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                            \
            std::fprintf(stderr, "[OSAI-Quartz-v7] %s failed: status=%d (%s:%d)\n",   \
                         #expr, (int)_s, __FILE__, __LINE__);                         \
            return (int)(10000 + (int)_s);                                            \
        }                                                                             \
    } while (0)

/* Lock-free SpinLock (zero std::mutex / std::lock_guard). */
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

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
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
__device__ __forceinline__ double block_reduce_sum_f64(double v) {
    __shared__ double smem[MAX_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum_f64(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        const int n_warps = blockDim.x >> 5;
        double w = (lane < n_warps) ? smem[lane] : 0.0;
        w = warp_reduce_sum_f64(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    const double out = smem[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void atomic_add_f64(double* addr, double val) {
    atomicAdd(addr, val);
}

/* Fixed-period crystal phase: tau = min(k / k_ref_phase, 2.0), independent of k_max! */
__device__ __forceinline__ float clock_phase_val(int idx, int d_phase, int k, int k_ref_phase) {
    const float ref = (k_ref_phase > 0) ? (float)k_ref_phase : 8.0f;
    float tau = (float)k / ref;
    if (tau > 2.0f) tau = 2.0f;
    if (d_phase == 2) {
        return (idx == 0) ? __sinf(kPi * tau) : __cosf(kPi * tau);
    }
    if (idx == 0) return tau;
    const int p = (idx - 1) >> 1;
    if (d_phase <= 4) {
        const float freq = 2.0f * kPi * (float)(1u << p);
        return ((idx - 1) & 1) == 0 ? __sinf(freq * tau) : __cosf(freq * tau);
    }
    /* Smooth non-aliasing sinusoidal harmonics for d_phase > 4 (e.g., d_phase=16 -> freqs 0.5pi..4.0pi). */
    const float freq = 0.5f * kPi * (float)(p + 1);
    return ((idx - 1) & 1) == 0 ? __sinf(freq * tau) : __cosf(freq * tau);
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

__global__ void __launch_bounds__(128) k_quant_transpose_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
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
 * Small Elementwise / Conversion / Reduction / SwiGLU / Residual Kernels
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

__global__ void k_add_slice_bf16(
    int BT, int dst_stride, int src_stride, int width,
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)BT * (size_t)width;
    if (idx < total) {
        const int bt = (int)(idx / (size_t)width);
        const int c = (int)(idx - (size_t)bt * (size_t)width);
        const size_t di = (size_t)bt * dst_stride + c;
        const size_t si = (size_t)bt * src_stride + c;
        dst[di] = __float2bfloat16_rn(__bfloat162float(dst[di]) + __bfloat162float(src[si]));
    }
}

__global__ void k_add_bias_bf16(__nv_bfloat16* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * (size_t)N;
    if (idx < total) {
        const int col = (int)(idx % (size_t)N);
        y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + bias[col]);
    }
}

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

__global__ void k_res_silu_fwd(
    const __nv_bfloat16* __restrict__ e,
    const __nv_bfloat16* __restrict__ u_pre,
    __nv_bfloat16* __restrict__ u_out,
    size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float ev = __bfloat162float(e[i]);
        const float pv = __bfloat162float(u_pre[i]);
        u_out[i] = __float2bfloat16_rn(ev + silu_f32(pv));
    }
}

__global__ void k_res_silu_bwd(
    const __nv_bfloat16* __restrict__ u_pre,
    const __nv_bfloat16* __restrict__ d_u,
    __nv_bfloat16* __restrict__ d_u_pre,
    size_t n
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float xv = __bfloat162float(u_pre[i]);
        const float s = sigmoid_f32(xv);
        const float dsilu = s * (1.0f + xv * (1.0f - s));
        d_u_pre[i] = __float2bfloat16_rn(__bfloat162float(d_u[i]) * dsilu);
    }
}

__global__ void k_swiglu_fwd(
    int BT, int d_ode,
    const __nv_bfloat16* __restrict__ gu_pre,
    __nv_bfloat16* __restrict__ h_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)BT * (size_t)d_ode;
    if (idx < total) {
        const int bt = (int)(idx / (size_t)d_ode);
        const int d = (int)(idx - (size_t)bt * (size_t)d_ode);
        const size_t base = (size_t)bt * (size_t)(2 * d_ode);
        const float g = __bfloat162float(gu_pre[base + d]);
        const float u = __bfloat162float(gu_pre[base + d_ode + d]);
        h_out[idx] = __float2bfloat16_rn(silu_f32(g) * u);
    }
}

__global__ void k_swiglu_bwd(
    int BT, int d_ode,
    const __nv_bfloat16* __restrict__ gu_pre,
    const __nv_bfloat16* __restrict__ d_h,
    __nv_bfloat16* __restrict__ d_gu_pre
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)BT * (size_t)d_ode;
    if (idx < total) {
        const int bt = (int)(idx / (size_t)d_ode);
        const int d = (int)(idx - (size_t)bt * (size_t)d_ode);
        const size_t base = (size_t)bt * (size_t)(2 * d_ode);
        const float g = __bfloat162float(gu_pre[base + d]);
        const float u = __bfloat162float(gu_pre[base + d_ode + d]);
        const float dh = __bfloat162float(d_h[idx]);
        const float s = sigmoid_f32(g);
        const float sg = g * s;
        const float dsilu = s * (1.0f + g * (1.0f - s));
        d_gu_pre[base + d] = __float2bfloat16_rn(dh * u * dsilu);
        d_gu_pre[base + d_ode + d] = __float2bfloat16_rn(dh * sg);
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
    int BT, int D, int d_out_stride
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const __nv_bfloat16* xr = x + (size_t)bt * D;
    const __nv_bfloat16* dor = d_out + (size_t)bt * d_out_stride;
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
 * Embedding Forward / Backward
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
        const int d = (int)(idx - (size_t)bt * (size_t)D);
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
        const int d = (int)(idx - (size_t)bt * (size_t)D);
        const uint32_t tok = tokens[bt];
        atomicAdd(&d_embed_f32[(size_t)tok * D + d], d_e_f32[idx]);
    }
}

/* ============================================================================
 * Mechanism 1A: Order-Aware Causal Phrase EchoBinder Forward / Backward
 * ============================================================================ */

template <int NS>
__global__ void __launch_bounds__(128) k_echo_phrase_fwd_fixed(
    int B, int T, int d_mem, int d_bind_pad,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ conv_w,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    float* __restrict__ s_all,
    __nv_bfloat16* __restrict__ bind_in_pad
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= d_mem) return;

    const float w0 = conv_w[0 * d_mem + d];
    const float w1 = conv_w[1 * d_mem + d];
    const float w2 = conv_w[2 * d_mem + d];
    const float w3 = conv_w[3 * d_mem + d];
    float e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

    float lam[NS], one_m[NS], mix[NS], state[NS];
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        lam[s] = sigmoid_f32(logit_lambda[s]);
        one_m[s] = 1.0f - lam[s];
        mix[s] = scale_mix[s * d_mem + d];
        state[s] = 0.0f;
    }

    const size_t s_t_stride = (size_t)NS * d_mem;
    const int pad_extra = d_bind_pad - 3 * d_mem;

    for (int t = 0; t < T; ++t) {
        const size_t bt = (size_t)b * T + t;
        const float et = __bfloat162float(e[bt * d_mem + d]);
        const float pt = w0 * et + w1 * e1 + w2 * e2 + w3 * e3;
        e3 = e2;
        e2 = e1;
        e1 = et;

        float ct = 0.0f;
        float* s_ptr = s_all + bt * s_t_stride;
        #pragma unroll
        for (int s = 0; s < NS; ++s) {
            const float u = lam[s] * state[s] + one_m[s] * et;
            state[s] = u;
            s_ptr[s * d_mem + d] = u;
            ct += mix[s] * u;
        }
        __nv_bfloat16* bin = bind_in_pad + bt * d_bind_pad;
        bin[d] = __float2bfloat16_rn(et);
        bin[d_mem + d] = __float2bfloat16_rn(pt);
        bin[2 * d_mem + d] = __float2bfloat16_rn(ct);
        if (pad_extra > 0 && d < pad_extra) {
            bin[3 * d_mem + d] = __float2bfloat16_rn(0.0f);
        }
    }
}

__global__ void __launch_bounds__(128) k_echo_phrase_fwd_dyn(
    int B, int T, int n_scales, int d_mem, int d_bind_pad,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ conv_w,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    float* __restrict__ s_all,
    __nv_bfloat16* __restrict__ bind_in_pad
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= d_mem) return;

    const float w0 = conv_w[0 * d_mem + d];
    const float w1 = conv_w[1 * d_mem + d];
    const float w2 = conv_w[2 * d_mem + d];
    const float w3 = conv_w[3 * d_mem + d];
    float e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

    const size_t s_t_stride = (size_t)n_scales * d_mem;
    const int pad_extra = d_bind_pad - 3 * d_mem;

    for (int t = 0; t < T; ++t) {
        const size_t bt = (size_t)b * T + t;
        const float et = __bfloat162float(e[bt * d_mem + d]);
        const float pt = w0 * et + w1 * e1 + w2 * e2 + w3 * e3;
        e3 = e2;
        e2 = e1;
        e1 = et;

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
        __nv_bfloat16* bin = bind_in_pad + bt * d_bind_pad;
        bin[d] = __float2bfloat16_rn(et);
        bin[d_mem + d] = __float2bfloat16_rn(pt);
        bin[2 * d_mem + d] = __float2bfloat16_rn(ct);
        if (pad_extra > 0 && d < pad_extra) {
            bin[3 * d_mem + d] = __float2bfloat16_rn(0.0f);
        }
    }
}

template <int NS>
__global__ void __launch_bounds__(128) k_echo_phrase_bwd_fixed(
    int B, int T, int d_mem, int d_bind_pad,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ conv_w,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    const float* __restrict__ s_all,
    const __nv_bfloat16* __restrict__ d_bind_in_pad,
    const __nv_bfloat16* __restrict__ d_u_res,
    float* __restrict__ d_e,
    float* __restrict__ d_conv_w,
    float* __restrict__ d_logit_lambda,
    float* __restrict__ d_scale_mix
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= d_mem) return;

    const float w0 = conv_w[0 * d_mem + d];
    const float w1 = conv_w[1 * d_mem + d];
    const float w2 = conv_w[2 * d_mem + d];
    const float w3 = conv_w[3 * d_mem + d];
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    float dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;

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

    const size_t s_t_stride = (size_t)NS * d_mem;
    const size_t b_off = (size_t)b * T;

    for (int t = T - 1; t >= 0; --t) {
        const size_t bt = b_off + t;
        const float et = __bfloat162float(e[bt * d_mem + d]);
        const __nv_bfloat16* dbin = d_bind_in_pad + bt * d_bind_pad;
        const float d_res = d_u_res ? __bfloat162float(d_u_res[bt * d_mem + d]) : 0.0f;
        const float dp_t = __bfloat162float(dbin[d_mem + d]);
        const float dc_t = __bfloat162float(dbin[2 * d_mem + d]);

        dw0 += dp_t * et;
        if (t >= 1) dw1 += dp_t * __bfloat162float(e[(bt - 1) * d_mem + d]);
        if (t >= 2) dw2 += dp_t * __bfloat162float(e[(bt - 2) * d_mem + d]);
        if (t >= 3) dw3 += dp_t * __bfloat162float(e[(bt - 3) * d_mem + d]);

        float de_t = d_res + __bfloat162float(dbin[d]) + w0 * dp_t + w1 * dp1 + w2 * dp2 + w3 * dp3;
        dp3 = dp2;
        dp2 = dp1;
        dp1 = dp_t;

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

    atomicAdd(&d_conv_w[0 * d_mem + d], dw0);
    atomicAdd(&d_conv_w[1 * d_mem + d], dw1);
    atomicAdd(&d_conv_w[2 * d_mem + d], dw2);
    atomicAdd(&d_conv_w[3 * d_mem + d], dw3);
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        atomicAdd(&d_scale_mix[s * d_mem + d], d_mix_acc[s]);
        atomicAdd(&d_logit_lambda[s], d_lam_acc[s] * lam[s] * one_m[s]);
    }
}

__global__ void __launch_bounds__(128) k_echo_phrase_bwd_dyn(
    int B, int T, int n_scales, int d_mem, int d_bind_pad,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ conv_w,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    const float* __restrict__ s_all,
    const __nv_bfloat16* __restrict__ d_bind_in_pad,
    const __nv_bfloat16* __restrict__ d_u_res,
    float* __restrict__ d_e,
    float* __restrict__ d_conv_w,
    float* __restrict__ d_logit_lambda,
    float* __restrict__ d_scale_mix
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || d >= d_mem) return;

    const float w0 = conv_w[0 * d_mem + d];
    const float w1 = conv_w[1 * d_mem + d];
    const float w2 = conv_w[2 * d_mem + d];
    const float w3 = conv_w[3 * d_mem + d];
    const size_t s_t_stride = (size_t)n_scales * d_mem;
    const size_t b_off = (size_t)b * T;

    for (int s = 0; s < n_scales; ++s) {
        const float lam = sigmoid_f32(logit_lambda[s]);
        const float one_m = 1.0f - lam;
        const float mix = scale_mix[s * d_mem + d];
        float ds_carry = 0.0f;
        float d_lam_acc = 0.0f;
        float d_mix_acc = 0.0f;
        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
        float dp1 = 0.0f, dp2 = 0.0f, dp3 = 0.0f;
        for (int t = T - 1; t >= 0; --t) {
            const size_t bt = b_off + t;
            const float et = __bfloat162float(e[bt * d_mem + d]);
            const __nv_bfloat16* dbin = d_bind_in_pad + bt * d_bind_pad;
            const float dc_t = __bfloat162float(dbin[2 * d_mem + d]);
            const float s_val = s_all[bt * s_t_stride + s * d_mem + d];
            const float s_prev = (t > 0) ? s_all[(bt - 1) * s_t_stride + s * d_mem + d] : 0.0f;
            d_mix_acc += dc_t * s_val;
            const float ds_tot = ds_carry + dc_t * mix;
            d_lam_acc += ds_tot * (s_prev - et);
            const float add_de = ds_tot * one_m;
            if (s == 0) {
                const float d_res = d_u_res ? __bfloat162float(d_u_res[bt * d_mem + d]) : 0.0f;
                const float dp_t = __bfloat162float(dbin[d_mem + d]);
                dw0 += dp_t * et;
                if (t >= 1) dw1 += dp_t * __bfloat162float(e[(bt - 1) * d_mem + d]);
                if (t >= 2) dw2 += dp_t * __bfloat162float(e[(bt - 2) * d_mem + d]);
                if (t >= 3) dw3 += dp_t * __bfloat162float(e[(bt - 3) * d_mem + d]);
                const float d_conv = w0 * dp_t + w1 * dp1 + w2 * dp2 + w3 * dp3;
                dp3 = dp2;
                dp2 = dp1;
                dp1 = dp_t;
                d_e[bt * d_mem + d] = d_res + __bfloat162float(dbin[d]) + d_conv + add_de;
            } else {
                d_e[bt * d_mem + d] += add_de;
            }
            ds_carry = ds_tot * lam;
        }
        if (s == 0) {
            atomicAdd(&d_conv_w[0 * d_mem + d], dw0);
            atomicAdd(&d_conv_w[1 * d_mem + d], dw1);
            atomicAdd(&d_conv_w[2 * d_mem + d], dw2);
            atomicAdd(&d_conv_w[3 * d_mem + d], dw3);
        }
        atomicAdd(&d_scale_mix[s * d_mem + d], d_mix_acc);
        atomicAdd(&d_logit_lambda[s], d_lam_acc * lam * one_m);
    }
}

/* ============================================================================
 * Crystal-Phase Oscillatory Half-Split Rotation (RoPE)
 * ============================================================================ */

__global__ void __launch_bounds__(64) k_rope_half_bf16(
    int B, int T, int H_ep, int d_h,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ x,
    int inverse
) {
    const int bt = blockIdx.x;
    const int h = blockIdx.y;
    const int half = d_h >> 1;
    const int j = threadIdx.x;
    if (bt >= B * T || h >= H_ep || j >= half) return;
    const int t = bt % T;
    const float theta = (float)t * inv_freq[j];
    float sn, cs;
    sincosf(theta, &sn, &cs);
    if (inverse) sn = -sn;
    const size_t base = (size_t)bt * (H_ep * d_h) + h * d_h;
    const float x0 = __bfloat162float(x[base + j]);
    const float x1 = __bfloat162float(x[base + half + j]);
    x[base + j] = __float2bfloat16_rn(x0 * cs - x1 * sn);
    x[base + half + j] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

__global__ void __launch_bounds__(64) k_rope_half_pos_bf16(
    int pos, int H_ep, int d_h,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ x
) {
    const int h = blockIdx.x;
    const int half = d_h >> 1;
    const int j = threadIdx.x;
    if (h >= H_ep || j >= half) return;
    const float theta = (float)pos * inv_freq[j];
    float sn, cs;
    sincosf(theta, &sn, &cs);
    const size_t base = (size_t)h * d_h;
    const float x0 = __bfloat162float(x[base + j]);
    const float x1 = __bfloat162float(x[base + half + j]);
    x[base + j] = __float2bfloat16_rn(x0 * cs - x1 * sn);
    x[base + half + j] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

/* ============================================================================
 * Mechanism 1B (v0.4): Strictly Sub-Quadratic O(W + m_ep) Episodic Memory
 *   - Landmark chunk c covers [c*C .. (c+1)*C - 1], mean-pooled from UN-ROTATED K_raw & V.
 *   - K_land rotated at chunk midpoint pos_land(c) = c*C + C/2.
 *   - Strict causality: query t sees local window [max(0, t-W+1) .. t]
 *     PLUS Top-m_ep eligible landmarks c with (c+1)*C <= t - W + 1 (t >= W).
 *   - Unified silence-normalized resonance: relu2 (ep_mode=1) or null_softmax (ep_mode=0).
 * ============================================================================ */

__global__ void __launch_bounds__(128) k_build_landmarks_fwd(
    int B, int T, int n_chunks, int C, int H_ep, int d_k_h, int d_v_h,
    const float* __restrict__ inv_freq,
    const __nv_bfloat16* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ land_k_rot,
    __nv_bfloat16* __restrict__ land_v
) {
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep || c >= n_chunks) return;

    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const int t0 = c * C;
    const float inv_c = 1.0f / (float)C;
    const int pos_land = t0 + (C >> 1);
    const size_t land_idx = (size_t)b * n_chunks + c;

    /* V landmark mean pool */
    for (int d = threadIdx.x; d < d_v_h; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < C; ++j) {
            acc += __bfloat162float(v_in[((size_t)b * T + t0 + j) * d_v + h * d_v_h + d]);
        }
        land_v[land_idx * d_v + h * d_v_h + d] = __float2bfloat16_rn(acc * inv_c);
    }

    /* K landmark mean pool (from UN-ROTATED K_raw) + RoPE at midpoint pos_land(c) */
    const int half = d_k_h >> 1;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int off = 0; off < C; ++off) {
            const size_t base = ((size_t)b * T + t0 + off) * d_k + h * d_k_h;
            acc0 += __bfloat162float(k_raw[base + j]);
            acc1 += __bfloat162float(k_raw[base + half + j]);
        }
        const float k0 = acc0 * inv_c;
        const float k1 = acc1 * inv_c;
        const float theta = (float)pos_land * inv_freq[j];
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const size_t dst_base = land_idx * d_k + h * d_k_h;
        land_k_rot[dst_base + j] = __float2bfloat16_rn(k0 * cs - k1 * sn);
        land_k_rot[dst_base + half + j] = __float2bfloat16_rn(k0 * sn + k1 * cs);
    }
}

/* Fused inverse-RoPE + (1/C) landmark scatter into raw BF16 dK/dV. */
__global__ void __launch_bounds__(128) k_finalize_tape_k_bwd(
    int B, int T, int n_chunks, int C, int H_ep, int d_k_h,
    const float* __restrict__ inv_freq,
    const float* __restrict__ d_k_rot,
    const float* __restrict__ d_land_k_rot, /* may be nullptr if n_chunks == 0 */
    __nv_bfloat16* __restrict__ d_k_raw_out
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep || t >= T) return;

    const int d_k = H_ep * d_k_h;
    const int half = d_k_h >> 1;
    const size_t bt = (size_t)b * T + t;
    const size_t base = bt * d_k + h * d_k_h;
    const int c = (C > 0) ? (t / C) : 0;
    const bool has_land = (d_land_k_rot != nullptr && C > 0 && c < n_chunks);
    const float inv_c = has_land ? (1.0f / (float)C) : 0.0f;
    const int pos_land = c * C + (C >> 1);
    const size_t land_base = has_land ? (((size_t)b * n_chunks + c) * d_k + h * d_k_h) : 0;

    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const float freq = inv_freq[j];
        float sn, cs;
        sincosf((float)t * freq, &sn, &cs);
        sn = -sn; /* inverse RoPE */
        const float x0 = d_k_rot[base + j];
        const float x1 = d_k_rot[base + half + j];
        float g0 = x0 * cs - x1 * sn;
        float g1 = x0 * sn + x1 * cs;

        if (has_land) {
            float lsn, lcs;
            sincosf((float)pos_land * freq, &lsn, &lcs);
            lsn = -lsn; /* inverse RoPE at midpoint */
            const float lx0 = d_land_k_rot[land_base + j];
            const float lx1 = d_land_k_rot[land_base + half + j];
            g0 += (lx0 * lcs - lx1 * lsn) * inv_c;
            g1 += (lx0 * lsn + lx1 * lcs) * inv_c;
        }
        d_k_raw_out[base + j] = __float2bfloat16_rn(g0);
        d_k_raw_out[base + half + j] = __float2bfloat16_rn(g1);
    }
}

/* Accumulate inverse-RoPE + (1/C) landmark scatter into FP32 residual carry and export BF16. */
__global__ void __launch_bounds__(128) k_finalize_tape_k_bwd_accum(
    int B, int T, int n_chunks, int C, int H_ep, int d_k_h,
    const float* __restrict__ inv_freq,
    const float* __restrict__ d_k_rot,
    const float* __restrict__ d_land_k_rot,
    float* __restrict__ d_k_raw_carry_f32,
    __nv_bfloat16* __restrict__ d_k_raw_out
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep || t >= T) return;

    const int d_k = H_ep * d_k_h;
    const int half = d_k_h >> 1;
    const size_t bt = (size_t)b * T + t;
    const size_t base = bt * d_k + h * d_k_h;
    const int c = (C > 0) ? (t / C) : 0;
    const bool has_land = (d_land_k_rot != nullptr && C > 0 && c < n_chunks);
    const float inv_c = has_land ? (1.0f / (float)C) : 0.0f;
    const int pos_land = c * C + (C >> 1);
    const size_t land_base = has_land ? (((size_t)b * n_chunks + c) * d_k + h * d_k_h) : 0;

    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const float freq = inv_freq[j];
        float sn, cs;
        sincosf((float)t * freq, &sn, &cs);
        sn = -sn;
        const float x0 = d_k_rot[base + j];
        const float x1 = d_k_rot[base + half + j];
        float g0 = d_k_raw_carry_f32[base + j] + (x0 * cs - x1 * sn);
        float g1 = d_k_raw_carry_f32[base + half + j] + (x0 * sn + x1 * cs);
        if (has_land) {
            float lsn, lcs;
            sincosf((float)pos_land * freq, &lsn, &lcs);
            lsn = -lsn;
            const float lx0 = d_land_k_rot[land_base + j];
            const float lx1 = d_land_k_rot[land_base + half + j];
            g0 += (lx0 * lcs - lx1 * lsn) * inv_c;
            g1 += (lx0 * lsn + lx1 * lcs) * inv_c;
        }
        d_k_raw_carry_f32[base + j] = g0;
        d_k_raw_carry_f32[base + half + j] = g1;
        d_k_raw_out[base + j] = __float2bfloat16_rn(g0);
        d_k_raw_out[base + half + j] = __float2bfloat16_rn(g1);
    }
}

__global__ void __launch_bounds__(256) k_finalize_tape_v_bwd(
    int B, int T, int n_chunks, int C, int d_v,
    const float* __restrict__ d_v_win,
    const float* __restrict__ d_land_v, /* may be nullptr if n_chunks == 0 */
    __nv_bfloat16* __restrict__ d_v_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)B * T * d_v;
    if (idx >= total) return;
    const int d = (int)(idx % (size_t)d_v);
    const size_t bt = idx / (size_t)d_v;
    const int b = (int)(bt / (size_t)T);
    const int t = (int)(bt - (size_t)b * T);
    float val = d_v_win[idx];
    if (d_land_v != nullptr && C > 0) {
        const int c = t / C;
        if (c < n_chunks) {
            val += d_land_v[((size_t)b * n_chunks + c) * d_v + d] / (float)C;
        }
    }
    d_v_out[idx] = __float2bfloat16_rn(val);
}

__global__ void __launch_bounds__(256) k_finalize_tape_v_bwd_accum(
    int B, int T, int n_chunks, int C, int d_v,
    const float* __restrict__ d_v_win,
    const float* __restrict__ d_land_v,
    float* __restrict__ d_v_carry_f32,
    __nv_bfloat16* __restrict__ d_v_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)B * T * d_v;
    if (idx >= total) return;
    const int d = (int)(idx % (size_t)d_v);
    const size_t bt = idx / (size_t)d_v;
    const int b = (int)(bt / (size_t)T);
    const int t = (int)(bt - (size_t)b * T);
    float val = d_v_carry_f32[idx] + d_v_win[idx];
    if (d_land_v != nullptr && C > 0) {
        const int c = t / C;
        if (c < n_chunks) {
            val += d_land_v[((size_t)b * n_chunks + c) * d_v + d] / (float)C;
        }
    }
    d_v_carry_f32[idx] = val;
    d_v_out[idx] = __float2bfloat16_rn(val);
}

/* Fast shared-memory sub-quadratic episodic forward: d_k_h <= 64, d_v_h <= 64, W <= 64, n_chunks <= 64, m_ep <= 16. */
template <int EP_MODE>
__global__ void __launch_bounds__(256) k_subquad_episodic_fwd_d64(
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    int W, int C, int n_chunks, int m_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ land_k,
    const __nv_bfloat16* __restrict__ land_v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ lse_or_z,
    int32_t* __restrict__ top_land_idx
) {
    constexpr int BLOCK_Q = 8;
    constexpr int LD = 72;
    __shared__ __align__(16) __nv_bfloat16 s_K_win[72][LD];
    __shared__ __align__(16) __nv_bfloat16 s_V_win[72][LD];
    __shared__ float s_Q[BLOCK_Q][65];
    __shared__ float s_W[BLOCK_Q][64];
    __shared__ float s_lsc[BLOCK_Q][64];
    __shared__ float s_sel_sc[BLOCK_Q][16];
    __shared__ int s_sel_idx[BLOCK_Q][16];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_base = blockIdx.x * BLOCK_Q;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const int win_lo = max(0, q_base - W + 1);
    const int win_hi = min(T - 1, q_base + BLOCK_Q - 1);
    const int win_len = (win_hi >= win_lo) ? (win_hi - win_lo + 1) : 0;
    const size_t base_b = (size_t)b * T;
    const size_t land_base_b = (size_t)b * n_chunks;

    /* Cooperative load of local window union [win_lo .. win_hi] into shared memory */
    const bool vec64_k = (d_k_h == 64 && is_aligned(k, 16u));
    const bool vec64_v = (d_v_h == 64 && is_aligned(v, 16u));
    if (vec64_k && vec64_v) {
        for (int i = tid; i < win_len * 8; i += 256) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const size_t off_k = (base_b + win_lo + r) * d_k + h * d_k_h + c8;
            const size_t off_v = (base_b + win_lo + r) * d_v + h * d_v_h + c8;
            *reinterpret_cast<uint4*>(&s_K_win[r][c8]) = *reinterpret_cast<const uint4*>(k + off_k);
            *reinterpret_cast<uint4*>(&s_V_win[r][c8]) = *reinterpret_cast<const uint4*>(v + off_v);
        }
    } else {
        for (int r = warp; r < win_len; r += BLOCK_Q) {
            const __nv_bfloat16* kr = k + (base_b + win_lo + r) * d_k + h * d_k_h;
            const __nv_bfloat16* vr = v + (base_b + win_lo + r) * d_v + h * d_v_h;
            if (lane < d_k_h) s_K_win[r][lane] = kr[lane];
            if (lane + 32 < d_k_h) s_K_win[r][lane + 32] = kr[lane + 32];
            if (lane < d_v_h) s_V_win[r][lane] = vr[lane];
            if (lane + 32 < d_v_h) s_V_win[r][lane + 32] = vr[lane + 32];
        }
    }

    const int t = q_base + warp;
    if (t < T) {
        const __nv_bfloat16* qr = q + (base_b + t) * d_k + h * d_k_h;
        if (lane < d_k_h) s_Q[warp][lane] = __bfloat162float(qr[lane]);
        if (lane + 32 < d_k_h) s_Q[warp][lane + 32] = __bfloat162float(qr[lane + 32]);
    }
    __syncthreads();

    if (t >= T) return;

    const float inv_sqrt_dk = rsqrtf((float)d_k_h);
    const float decay = expf(log_decay[h]);
    const float b_null_v = b_null[h];
    const float b_null_l2 = b_null_v * kLog2e;

    const int win_start = max(0, t - W + 1);
    const int w_cnt = t - win_start + 1;
    const int n_elig = (m_ep > 0 && n_chunks > 0 && C > 0 && t >= W)
        ? min(n_chunks, (t - W + 1) / C) : 0;
    const int n_sel = min(n_elig, m_ep);

    /* 1. Score local window [win_start .. t] */
    float m_loc = -FLT_MAX;
    for (int off = 0; off < w_cnt; off += 32) {
        const int idx = off + lane;
        if (idx < w_cnt) {
            const int s = win_start + idx;
            const int sr = s - win_lo;
            float dot_qk = 0.0f;
            for (int d = 0; d < d_k_h; ++d) {
                dot_qk += s_Q[warp][d] * __bfloat162float(s_K_win[sr][d]);
            }
            const float sc = dot_qk * inv_sqrt_dk - decay * (float)(t - s);
            s_W[warp][idx] = sc;
            if constexpr (EP_MODE == 0) m_loc = fmaxf(m_loc, sc);
        }
    }

    /* 2. Score eligible landmarks & select Top-m_ep (deterministic tie-break: smaller c) */
    if (n_elig > 0) {
        for (int off = 0; off < n_elig; off += 32) {
            const int c = off + lane;
            if (c < n_elig) {
                const __nv_bfloat16* klr = land_k + (land_base_b + c) * d_k + h * d_k_h;
                float dot_qk = 0.0f;
                for (int d = 0; d < d_k_h; ++d) {
                    dot_qk += s_Q[warp][d] * __bfloat162float(klr[d]);
                }
                const int pos_land = c * C + (C >> 1);
                s_lsc[warp][c] = dot_qk * inv_sqrt_dk - decay * (float)(t - pos_land);
            }
        }
        __syncwarp();
        const size_t meta_base = (((size_t)b * H_ep + h) * T + t) * (size_t)m_ep;
        for (int a = 0; a < n_sel; ++a) {
            float bv = -FLT_MAX;
            int bi = 0x7fffffff;
            if (lane < n_elig) {
                const float v0 = s_lsc[warp][lane];
                if (better_pair(v0, lane, bv, bi)) { bv = v0; bi = lane; }
            }
            if (lane + 32 < n_elig) {
                const float v1 = s_lsc[warp][lane + 32];
                if (better_pair(v1, lane + 32, bv, bi)) { bv = v1; bi = lane + 32; }
            }
            warp_argmax_pair(bv, bi);
            if (lane == 0) {
                s_sel_sc[warp][a] = bv;
                s_sel_idx[warp][a] = bi;
                s_lsc[warp][bi] = -INFINITY;
                if (top_land_idx) top_land_idx[meta_base + a] = bi;
            }
            if constexpr (EP_MODE == 0) m_loc = fmaxf(m_loc, bv);
            __syncwarp();
        }
        if (lane == 0 && top_land_idx) {
            for (int a = n_sel; a < m_ep; ++a) top_land_idx[meta_base + a] = -1;
        }
    } else if (m_ep > 0 && top_land_idx && lane == 0) {
        const size_t meta_base = (((size_t)b * H_ep + h) * T + t) * (size_t)m_ep;
        for (int a = 0; a < m_ep; ++a) top_land_idx[meta_base + a] = -1;
    }
    __syncwarp();

    /* 3. Unified silence-normalized weights */
    float l_i = 0.0f;
    float m_i_l2 = b_null_l2;
    if constexpr (EP_MODE == 0) {
        const float m_max = warp_reduce_max(m_loc);
        m_i_l2 = fmaxf(b_null_l2, m_max * kLog2e);
        float l_loc = 0.0f;
        for (int off = 0; off < w_cnt; off += 32) {
            const int idx = off + lane;
            if (idx < w_cnt) {
                const float p = exp2f(s_W[warp][idx] * kLog2e - m_i_l2);
                s_W[warp][idx] = p;
                l_loc += p;
            }
        }
        if (lane < n_sel) {
            const float p = exp2f(s_sel_sc[warp][lane] * kLog2e - m_i_l2);
            s_sel_sc[warp][lane] = p;
            l_loc += p;
        }
        l_i = exp2f(b_null_l2 - m_i_l2) + warp_reduce_sum(l_loc);
    } else {
        float l_loc = 0.0f;
        for (int off = 0; off < w_cnt; off += 32) {
            const int idx = off + lane;
            if (idx < w_cnt) {
                const float rv = s_W[warp][idx] + b_null_v;
                const float a = (rv > 0.0f) ? (rv * rv) : 0.0f;
                s_W[warp][idx] = a;
                l_loc += a;
            }
        }
        if (lane < n_sel) {
            const float rv = s_sel_sc[warp][lane] + b_null_v;
            const float a = (rv > 0.0f) ? (rv * rv) : 0.0f;
            s_sel_sc[warp][lane] = a;
            l_loc += a;
        }
        l_i = 1.0f + warp_reduce_sum(l_loc);
    }
    __syncwarp();

    /* 4. Accumulate weighted values from local window + selected landmarks */
    float o0 = 0.0f, o1 = 0.0f;
    const int win_off = win_start - win_lo;
    for (int idx = 0; idx < w_cnt; ++idx) {
        const float w = s_W[warp][idx];
        if (w != 0.0f) {
            const int sr = win_off + idx;
            if (lane < d_v_h) o0 += w * __bfloat162float(s_V_win[sr][lane]);
            if (lane + 32 < d_v_h) o1 += w * __bfloat162float(s_V_win[sr][lane + 32]);
        }
    }
    for (int a = 0; a < n_sel; ++a) {
        const float w = s_sel_sc[warp][a];
        if (w != 0.0f) {
            const int c = s_sel_idx[warp][a];
            const __nv_bfloat16* vlr = land_v + (land_base_b + c) * d_v + h * d_v_h;
            if (lane < d_v_h) o0 += w * __bfloat162float(vlr[lane]);
            if (lane + 32 < d_v_h) o1 += w * __bfloat162float(vlr[lane + 32]);
        }
    }

    const float inv_l = 1.0f / l_i;
    __nv_bfloat16* out_row = out_r + (base_b + t) * d_v + h * d_v_h;
    if (lane < d_v_h) out_row[lane] = __float2bfloat16_rn(o0 * inv_l);
    if (lane + 32 < d_v_h) out_row[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
    if (lane == 0) {
        if constexpr (EP_MODE == 0) {
            lse_or_z[((size_t)b * H_ep + h) * T + t] = (m_i_l2 / kLog2e) + logf(l_i);
        } else {
            lse_or_z[((size_t)b * H_ep + h) * T + t] = l_i;
        }
    }
}

/* Generic sub-quadratic episodic forward (arbitrary W, C, n_chunks, m_ep <= 32, d_k_h <= 128, d_v_h <= 128). */
template <int EP_MODE>
__global__ void __launch_bounds__(256) k_subquad_episodic_fwd_generic(
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    int W, int C, int n_chunks, int m_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ land_k,
    const __nv_bfloat16* __restrict__ land_v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ lse_or_z,
    int32_t* __restrict__ top_land_idx
) {
    __shared__ float s_sel_sc[8][kMaxLandTopM];
    __shared__ int s_sel_idx[8][kMaxLandTopM];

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
    const float b_null_v = b_null[h];
    const size_t base_b = (size_t)b * T;
    const size_t land_base_b = (size_t)b * n_chunks;
    const __nv_bfloat16* qr = q + (base_b + t) * d_k + h * d_k_h;

    const int win_start = max(0, t - W + 1);
    const int n_elig = (m_ep > 0 && n_chunks > 0 && C > 0 && t >= W)
        ? min(n_chunks, (t - W + 1) / C) : 0;

    int filled = 0;
    for (int c = 0; c < n_elig; ++c) {
        const __nv_bfloat16* klr = land_k + (land_base_b + c) * d_k + h * d_k_h;
        float p = 0.0f;
        for (int d = lane; d < d_k_h; d += 32) {
            p += __bfloat162float(qr[d]) * __bfloat162float(klr[d]);
        }
        const float sc = warp_reduce_sum(p) * inv_sqrt_dk - decay * (float)(t - (c * C + (C >> 1)));
        if (lane == 0) {
            if (filled < m_ep || better_pair(sc, c, s_sel_sc[warp][m_ep - 1], s_sel_idx[warp][m_ep - 1])) {
                int pos = (filled == m_ep) ? (m_ep - 1) : filled;
                if (filled < m_ep) filled += 1;
                while (pos > 0 && better_pair(sc, c, s_sel_sc[warp][pos - 1], s_sel_idx[warp][pos - 1])) {
                    s_sel_sc[warp][pos] = s_sel_sc[warp][pos - 1];
                    s_sel_idx[warp][pos] = s_sel_idx[warp][pos - 1];
                    --pos;
                }
                s_sel_sc[warp][pos] = sc;
                s_sel_idx[warp][pos] = c;
            }
        }
    }
    __syncwarp();
    const int n_sel = min(n_elig, m_ep);
    if (m_ep > 0 && top_land_idx && lane == 0) {
        const size_t meta_base = (((size_t)b * H_ep + h) * T + t) * (size_t)m_ep;
        for (int a = 0; a < n_sel; ++a) top_land_idx[meta_base + a] = s_sel_idx[warp][a];
        for (int a = n_sel; a < m_ep; ++a) top_land_idx[meta_base + a] = -1;
    }

    float m_i = b_null_v;
    float l_i = 1.0f;
    for (int s = win_start; s <= t; ++s) {
        const __nv_bfloat16* kr = k + (base_b + s) * d_k + h * d_k_h;
        float p = 0.0f;
        for (int d = lane; d < d_k_h; d += 32) {
            p += __bfloat162float(qr[d]) * __bfloat162float(kr[d]);
        }
        const float sc = warp_reduce_sum(p) * inv_sqrt_dk - decay * (float)(t - s);
        if constexpr (EP_MODE == 0) {
            const float mn = fmaxf(m_i, sc);
            l_i = l_i * expf(m_i - mn) + expf(sc - mn);
            m_i = mn;
        } else {
            const float rv = sc + b_null_v;
            if (rv > 0.0f) l_i += rv * rv;
        }
    }
    for (int a = 0; a < n_sel; ++a) {
        const float sc = s_sel_sc[warp][a];
        if constexpr (EP_MODE == 0) {
            const float mn = fmaxf(m_i, sc);
            l_i = l_i * expf(m_i - mn) + expf(sc - mn);
            m_i = mn;
        } else {
            const float rv = sc + b_null_v;
            if (rv > 0.0f) l_i += rv * rv;
        }
    }
    const float stat_val = (EP_MODE == 0) ? (m_i + logf(l_i)) : l_i;
    const float inv_stat = (EP_MODE == 1) ? (1.0f / stat_val) : 0.0f;
    if (lane == 0) lse_or_z[((size_t)b * H_ep + h) * T + t] = stat_val;

    __nv_bfloat16* out_row = out_r + (base_b + t) * d_v + h * d_v_h;
    for (int d = lane; d < d_v_h; d += 32) {
        float acc = 0.0f;
        for (int s = win_start; s <= t; ++s) {
            const __nv_bfloat16* kr = k + (base_b + s) * d_k + h * d_k_h;
            float p = 0.0f;
            for (int kk = 0; kk < d_k_h; ++kk) p += __bfloat162float(qr[kk]) * __bfloat162float(kr[kk]);
            const float sc = p * inv_sqrt_dk - decay * (float)(t - s);
            float w = 0.0f;
            if constexpr (EP_MODE == 0) {
                w = expf(sc - stat_val);
            } else {
                const float rv = sc + b_null_v;
                w = (rv > 0.0f) ? ((rv * rv) * inv_stat) : 0.0f;
            }
            acc += w * __bfloat162float(v[(base_b + s) * d_v + h * d_v_h + d]);
        }
        for (int a = 0; a < n_sel; ++a) {
            const float sc = s_sel_sc[warp][a];
            float w = 0.0f;
            if constexpr (EP_MODE == 0) {
                w = expf(sc - stat_val);
            } else {
                const float rv = sc + b_null_v;
                w = (rv > 0.0f) ? ((rv * rv) * inv_stat) : 0.0f;
            }
            acc += w * __bfloat162float(land_v[(land_base_b + s_sel_idx[warp][a]) * d_v + h * d_v_h + d]);
        }
        out_row[d] = __float2bfloat16_rn(acc);
    }
}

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

/* Sub-quadratic episodic backward: dQ + d_decay + d_bnull + landmark atomic dK_land/dV_land. */
template <int EP_MODE>
__global__ void __launch_bounds__(256) k_subquad_episodic_bwd_dq_land_d64(
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    int W, int C, int n_chunks, int m_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ land_k,
    const __nv_bfloat16* __restrict__ land_v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    const float* __restrict__ lse_or_z,
    const float* __restrict__ D_buf,
    const int32_t* __restrict__ top_land_idx,
    const __nv_bfloat16* __restrict__ d_out_r,
    __nv_bfloat16* __restrict__ d_q,
    float* __restrict__ d_land_k_f32,
    float* __restrict__ d_land_v_f32,
    float* __restrict__ d_log_decay,
    float* __restrict__ d_b_null
) {
    constexpr int BLOCK_Q = 8;
    constexpr int LD = 72;
    __shared__ __align__(16) __nv_bfloat16 s_K_win[72][LD];
    __shared__ __align__(16) __nv_bfloat16 s_V_win[72][LD];
    __shared__ float s_Q[BLOCK_Q][65];
    __shared__ float s_dO[BLOCK_Q][65];
    __shared__ float s_DS[BLOCK_Q][32];
    __shared__ float s_d_decay[BLOCK_Q];
    __shared__ float s_d_bnull[BLOCK_Q];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int q_base = blockIdx.x * BLOCK_Q;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const int win_lo = max(0, q_base - W + 1);
    const int win_hi = min(T - 1, q_base + BLOCK_Q - 1);
    const int win_len = (win_hi >= win_lo) ? (win_hi - win_lo + 1) : 0;
    const size_t base_b = (size_t)b * T;
    const size_t land_base_b = (size_t)b * n_chunks;

    const bool vec64_k = (d_k_h == 64 && is_aligned(k, 16u));
    const bool vec64_v = (d_v_h == 64 && is_aligned(v, 16u));
    if (vec64_k && vec64_v) {
        for (int i = tid; i < win_len * 8; i += 256) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const size_t off_k = (base_b + win_lo + r) * d_k + h * d_k_h + c8;
            const size_t off_v = (base_b + win_lo + r) * d_v + h * d_v_h + c8;
            *reinterpret_cast<uint4*>(&s_K_win[r][c8]) = *reinterpret_cast<const uint4*>(k + off_k);
            *reinterpret_cast<uint4*>(&s_V_win[r][c8]) = *reinterpret_cast<const uint4*>(v + off_v);
        }
    } else {
        for (int r = warp; r < win_len; r += BLOCK_Q) {
            const __nv_bfloat16* kr = k + (base_b + win_lo + r) * d_k + h * d_k_h;
            const __nv_bfloat16* vr = v + (base_b + win_lo + r) * d_v + h * d_v_h;
            if (lane < d_k_h) s_K_win[r][lane] = kr[lane];
            if (lane + 32 < d_k_h) s_K_win[r][lane + 32] = kr[lane + 32];
            if (lane < d_v_h) s_V_win[r][lane] = vr[lane];
            if (lane + 32 < d_v_h) s_V_win[r][lane + 32] = vr[lane + 32];
        }
    }

    const int t = q_base + warp;
    const float inv_sqrt_dk = rsqrtf((float)d_k_h);
    const float decay = expf(log_decay[h]);
    const float b_null_v = b_null[h];
    const float b_null_l2 = b_null_v * kLog2e;
    float stat_t = 1.0f, D_t = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, do0 = 0.0f, do1 = 0.0f;
    if (t < T) {
        const __nv_bfloat16* qr = q + (base_b + t) * d_k + h * d_k_h;
        const __nv_bfloat16* dor = d_out_r + (base_b + t) * d_v + h * d_v_h;
        if (lane < d_k_h) { q0 = __bfloat162float(qr[lane]); s_Q[warp][lane] = q0; }
        if (lane + 32 < d_k_h) { q1 = __bfloat162float(qr[lane + 32]); s_Q[warp][lane + 32] = q1; }
        if (lane < d_v_h) { do0 = __bfloat162float(dor[lane]); s_dO[warp][lane] = do0; }
        if (lane + 32 < d_v_h) { do1 = __bfloat162float(dor[lane + 32]); s_dO[warp][lane + 32] = do1; }
        const size_t idx_t = ((size_t)b * H_ep + h) * T + t;
        stat_t = (EP_MODE == 0) ? (lse_or_z[idx_t] * kLog2e) : lse_or_z[idx_t];
        D_t = D_buf[idx_t];
    }
    __syncthreads();

    float dq0 = 0.0f, dq1 = 0.0f;
    float d_decay_local = 0.0f;
    float d_bnull_local = 0.0f;

    if (t < T) {
        const int win_start = max(0, t - W + 1);
        const int w_cnt = t - win_start + 1;
        const int win_off = win_start - win_lo;
        const float inv_z = (EP_MODE == 1) ? (1.0f / stat_t) : 0.0f;

        /* 1. Local window contribution to dQ, d_decay, d_bnull */
        for (int off = 0; off < w_cnt; off += 32) {
            const int valid = min(32, w_cnt - off);
            float ds_scaled = 0.0f;
            if (lane < valid) {
                const int idx = off + lane;
                const int sr = win_off + idx;
                const int s = win_start + idx;
                float dot_qk = 0.0f, d_w = 0.0f;
                for (int d = 0; d < d_k_h; ++d) dot_qk += s_Q[warp][d] * __bfloat162float(s_K_win[sr][d]);
                for (int d = 0; d < d_v_h; ++d) d_w += s_dO[warp][d] * __bfloat162float(s_V_win[sr][d]);
                const float dist = (float)(t - s);
                if constexpr (EP_MODE == 0) {
                    const float sc_l2 = (dot_qk * inv_sqrt_dk - decay * dist) * kLog2e;
                    const float w = exp2f(sc_l2 - stat_t);
                    const float d_sc = w * (d_w - D_t);
                    ds_scaled = d_sc * inv_sqrt_dk;
                    d_decay_local -= d_sc * dist;
                } else {
                    const float rv = dot_qk * inv_sqrt_dk - decay * dist + b_null_v;
                    if (rv > 0.0f) {
                        const float d_sc = (2.0f * rv * inv_z) * (d_w - D_t);
                        ds_scaled = d_sc * inv_sqrt_dk;
                        d_decay_local -= d_sc * dist;
                        d_bnull_local += d_sc;
                    }
                }
            }
            s_DS[warp][lane] = ds_scaled;
            __syncwarp();
            if (lane < d_k_h) {
                for (int r = 0; r < valid; ++r) {
                    dq0 += s_DS[warp][r] * __bfloat162float(s_K_win[win_off + off + r][lane]);
                }
            }
            if (lane + 32 < d_k_h) {
                for (int r = 0; r < valid; ++r) {
                    dq1 += s_DS[warp][r] * __bfloat162float(s_K_win[win_off + off + r][lane + 32]);
                }
            }
            __syncwarp();
        }

        /* 2. Selected Top-m_ep landmarks -> dQ, d_decay, d_bnull, atomicAdd d_land_k/d_land_v */
        if (m_ep > 0 && n_chunks > 0 && C > 0 && top_land_idx && d_land_k_f32 && d_land_v_f32) {
            const size_t meta_base = (((size_t)b * H_ep + h) * T + t) * (size_t)m_ep;
            for (int a = 0; a < m_ep; ++a) {
                const int c = top_land_idx[meta_base + a];
                if (c < 0) break;
                const size_t loff_k = (land_base_b + c) * d_k + h * d_k_h;
                const size_t loff_v = (land_base_b + c) * d_v + h * d_v_h;
                float kl0 = 0.0f, kl1 = 0.0f, vl0 = 0.0f, vl1 = 0.0f;
                float p_qk = 0.0f, p_dw = 0.0f;
                if (lane < d_k_h) { kl0 = __bfloat162float(land_k[loff_k + lane]); p_qk += q0 * kl0; }
                if (lane + 32 < d_k_h) { kl1 = __bfloat162float(land_k[loff_k + lane + 32]); p_qk += q1 * kl1; }
                if (lane < d_v_h) { vl0 = __bfloat162float(land_v[loff_v + lane]); p_dw += do0 * vl0; }
                if (lane + 32 < d_v_h) { vl1 = __bfloat162float(land_v[loff_v + lane + 32]); p_dw += do1 * vl1; }
                const float dot_qk = warp_reduce_sum(p_qk);
                const float d_w = warp_reduce_sum(p_dw);
                const float dist = (float)(t - (c * C + (C >> 1)));

                float w = 0.0f, d_sc = 0.0f;
                if constexpr (EP_MODE == 0) {
                    const float sc_l2 = (dot_qk * inv_sqrt_dk - decay * dist) * kLog2e;
                    w = exp2f(sc_l2 - stat_t);
                    d_sc = w * (d_w - D_t);
                } else {
                    const float rv = dot_qk * inv_sqrt_dk - decay * dist + b_null_v;
                    if (rv > 0.0f) {
                        w = (rv * rv) * inv_z;
                        d_sc = (2.0f * rv * inv_z) * (d_w - D_t);
                    }
                }
                const float scaled = d_sc * inv_sqrt_dk;
                if (lane == 0) {
                    d_decay_local -= d_sc * dist;
                    if constexpr (EP_MODE == 1) d_bnull_local += d_sc;
                }
                if (scaled != 0.0f) {
                    if (lane < d_k_h) {
                        dq0 += scaled * kl0;
                        atomicAdd(&d_land_k_f32[loff_k + lane], scaled * q0);
                    }
                    if (lane + 32 < d_k_h) {
                        dq1 += scaled * kl1;
                        atomicAdd(&d_land_k_f32[loff_k + lane + 32], scaled * q1);
                    }
                }
                if (w != 0.0f) {
                    if (lane < d_v_h) atomicAdd(&d_land_v_f32[loff_v + lane], w * do0);
                    if (lane + 32 < d_v_h) atomicAdd(&d_land_v_f32[loff_v + lane + 32], w * do1);
                }
            }
        }

        __nv_bfloat16* dq_row = d_q + (base_b + t) * d_k + h * d_k_h;
        if (lane < d_k_h) dq_row[lane] = __float2bfloat16_rn(dq0);
        if (lane + 32 < d_k_h) dq_row[lane + 32] = __float2bfloat16_rn(dq1);
        if constexpr (EP_MODE == 0) {
            if (lane == 0) {
                const float w_null = exp2f(b_null_l2 - stat_t);
                d_bnull_local -= w_null * D_t;
            }
        }
    }

    d_decay_local = warp_reduce_sum(d_decay_local);
    d_bnull_local = warp_reduce_sum(d_bnull_local);
    if (lane == 0) {
        s_d_decay[warp] = d_decay_local;
        s_d_bnull[warp] = d_bnull_local;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_d = 0.0f, tot_b = 0.0f;
        #pragma unroll
        for (int w = 0; w < BLOCK_Q; ++w) {
            tot_d += s_d_decay[w];
            tot_b += s_d_bnull[w];
        }
        if (tot_d != 0.0f) atomicAdd(&d_log_decay[h], tot_d * decay);
        if (tot_b != 0.0f) atomicAdd(&d_b_null[h], tot_b);
    }
}

/* Sub-quadratic local-window backward for dK_rot and dV (ZERO atomics, O(W) per key!). */
template <int EP_MODE>
__global__ void __launch_bounds__(256) k_subquad_episodic_bwd_dkv_win_d64(
    int B, int T, int H_ep, int d_k_h, int d_v_h, int W,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    const float* __restrict__ lse_or_z,
    const float* __restrict__ D_buf,
    const __nv_bfloat16* __restrict__ d_out_r,
    float* __restrict__ d_k_f32,
    float* __restrict__ d_v_f32
) {
    constexpr int BLOCK_J = 8;
    constexpr int LD = 72;
    __shared__ __align__(16) __nv_bfloat16 s_Q[72][LD];
    __shared__ __align__(16) __nv_bfloat16 s_dO[72][LD];
    __shared__ float s_stat[72];
    __shared__ float s_D[72];
    __shared__ float s_W[BLOCK_J][32];
    __shared__ float s_DS[BLOCK_J][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int j_base = blockIdx.x * BLOCK_J;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep) return;

    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const int q_lo = j_base;
    const int q_hi = min(T - 1, j_base + BLOCK_J - 1 + W - 1);
    const int q_len = (q_hi >= q_lo) ? (q_hi - q_lo + 1) : 0;
    const size_t base_b = (size_t)b * T;
    const size_t base_bh = ((size_t)b * H_ep + h) * T;

    const bool vec64_k = (d_k_h == 64 && is_aligned(q, 16u));
    const bool vec64_v = (d_v_h == 64 && is_aligned(d_out_r, 16u));
    if (vec64_k && vec64_v) {
        for (int i = tid; i < q_len * 8; i += 256) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const size_t off_k = (base_b + q_lo + r) * d_k + h * d_k_h + c8;
            const size_t off_v = (base_b + q_lo + r) * d_v + h * d_v_h + c8;
            *reinterpret_cast<uint4*>(&s_Q[r][c8]) = *reinterpret_cast<const uint4*>(q + off_k);
            *reinterpret_cast<uint4*>(&s_dO[r][c8]) = *reinterpret_cast<const uint4*>(d_out_r + off_v);
        }
    } else {
        for (int r = warp; r < q_len; r += BLOCK_J) {
            const __nv_bfloat16* qr = q + (base_b + q_lo + r) * d_k + h * d_k_h;
            const __nv_bfloat16* dor = d_out_r + (base_b + q_lo + r) * d_v + h * d_v_h;
            if (lane < d_k_h) s_Q[r][lane] = qr[lane];
            if (lane + 32 < d_k_h) s_Q[r][lane + 32] = qr[lane + 32];
            if (lane < d_v_h) s_dO[r][lane] = dor[lane];
            if (lane + 32 < d_v_h) s_dO[r][lane + 32] = dor[lane + 32];
        }
    }
    for (int r = tid; r < q_len; r += 256) {
        const int t = q_lo + r;
        s_stat[r] = (EP_MODE == 0) ? (lse_or_z[base_bh + t] * kLog2e) : lse_or_z[base_bh + t];
        s_D[r] = D_buf[base_bh + t];
    }
    __syncthreads();

    const int j = j_base + warp;
    if (j >= T) return;

    const float inv_sqrt_dk = rsqrtf((float)d_k_h);
    const float decay = expf(log_decay[h]);
    const float b_null_v = b_null[h];

    __shared__ float s_K_j[BLOCK_J][65];
    __shared__ float s_V_j[BLOCK_J][65];
    const __nv_bfloat16* kr = k + (base_b + j) * d_k + h * d_k_h;
    const __nv_bfloat16* vr = v + (base_b + j) * d_v + h * d_v_h;
    if (lane < d_k_h) s_K_j[warp][lane] = __bfloat162float(kr[lane]);
    if (lane + 32 < d_k_h) s_K_j[warp][lane + 32] = __bfloat162float(kr[lane + 32]);
    if (lane < d_v_h) s_V_j[warp][lane] = __bfloat162float(vr[lane]);
    if (lane + 32 < d_v_h) s_V_j[warp][lane + 32] = __bfloat162float(vr[lane + 32]);
    __syncwarp();

    const int t_max_j = min(T - 1, j + W - 1);
    const int n_q = t_max_j - j + 1;
    const int q_off = j - q_lo;

    float dk0 = 0.0f, dk1 = 0.0f;
    float dv0 = 0.0f, dv1 = 0.0f;
    for (int off = 0; off < n_q; off += 32) {
        const int valid = min(32, n_q - off);
        float w = 0.0f, ds = 0.0f;
        if (lane < valid) {
            const int qr_i = q_off + off + lane;
            const int t = j + off + lane;
            float dot_qk = 0.0f, d_w = 0.0f;
            for (int d = 0; d < d_k_h; ++d) dot_qk += __bfloat162float(s_Q[qr_i][d]) * s_K_j[warp][d];
            for (int d = 0; d < d_v_h; ++d) d_w += __bfloat162float(s_dO[qr_i][d]) * s_V_j[warp][d];
            const float dist = (float)(t - j);
            if constexpr (EP_MODE == 0) {
                const float sc_l2 = (dot_qk * inv_sqrt_dk - decay * dist) * kLog2e;
                w = exp2f(sc_l2 - s_stat[qr_i]);
                ds = w * (d_w - s_D[qr_i]) * inv_sqrt_dk;
            } else {
                const float rv = dot_qk * inv_sqrt_dk - decay * dist + b_null_v;
                if (rv > 0.0f) {
                    const float inv_z = 1.0f / s_stat[qr_i];
                    w = (rv * rv) * inv_z;
                    ds = (2.0f * rv * inv_z) * (d_w - s_D[qr_i]) * inv_sqrt_dk;
                }
            }
        }
        s_W[warp][lane] = w;
        s_DS[warp][lane] = ds;
        __syncwarp();
        if (lane < d_k_h) {
            for (int r = 0; r < valid; ++r) dk0 += s_DS[warp][r] * __bfloat162float(s_Q[q_off + off + r][lane]);
        }
        if (lane + 32 < d_k_h) {
            for (int r = 0; r < valid; ++r) dk1 += s_DS[warp][r] * __bfloat162float(s_Q[q_off + off + r][lane + 32]);
        }
        if (lane < d_v_h) {
            for (int r = 0; r < valid; ++r) dv0 += s_W[warp][r] * __bfloat162float(s_dO[q_off + off + r][lane]);
        }
        if (lane + 32 < d_v_h) {
            for (int r = 0; r < valid; ++r) dv1 += s_W[warp][r] * __bfloat162float(s_dO[q_off + off + r][lane + 32]);
        }
        __syncwarp();
    }

    float* dk_row = d_k_f32 + (base_b + j) * d_k + h * d_k_h;
    float* dv_row = d_v_f32 + (base_b + j) * d_v + h * d_v_h;
    if (lane < d_k_h) dk_row[lane] += dk0;
    if (lane + 32 < d_k_h) dk_row[lane + 32] += dk1;
    if (lane < d_v_h) dv_row[lane] += dv0;
    if (lane + 32 < d_v_h) dv_row[lane + 32] += dv1;
}

/* Generic sub-quadratic episodic backward (arbitrary W, C, n_chunks, m_ep <= 32, d_k_h <= 128, d_v_h <= 128). */
template <int EP_MODE>
__global__ void __launch_bounds__(256) k_subquad_episodic_bwd_generic(
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    int W, int C, int n_chunks, int m_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ land_k,
    const __nv_bfloat16* __restrict__ land_v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    const float* __restrict__ lse_or_z,
    const float* __restrict__ D_buf,
    const int32_t* __restrict__ top_land_idx,
    const __nv_bfloat16* __restrict__ d_out_r,
    __nv_bfloat16* __restrict__ d_q,
    float* __restrict__ d_k_f32,
    float* __restrict__ d_v_f32,
    float* __restrict__ d_land_k_f32,
    float* __restrict__ d_land_v_f32,
    float* __restrict__ d_log_decay,
    float* __restrict__ d_b_null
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
    const float b_null_v = b_null[h];
    const size_t base_b = (size_t)b * T;
    const size_t land_base_b = (size_t)b * n_chunks;
    const size_t idx_t = ((size_t)b * H_ep + h) * T + t;
    const float stat_t = lse_or_z[idx_t];
    const float D_t = D_buf[idx_t];
    const float inv_z = (EP_MODE == 1) ? (1.0f / stat_t) : 0.0f;
    const __nv_bfloat16* qr = q + (base_b + t) * d_k + h * d_k_h;
    const __nv_bfloat16* dor = d_out_r + (base_b + t) * d_v + h * d_v_h;
    __nv_bfloat16* dqr = d_q + (base_b + t) * d_k + h * d_k_h;
    for (int d = lane; d < d_k_h; d += 32) dqr[d] = __float2bfloat16_rn(0.0f);

    float d_dec = 0.0f, d_bn = 0.0f;
    const int win_start = max(0, t - W + 1);
    for (int s = win_start; s <= t; ++s) {
        const __nv_bfloat16* kr = k + (base_b + s) * d_k + h * d_k_h;
        const __nv_bfloat16* vr = v + (base_b + s) * d_v + h * d_v_h;
        float p_qk = 0.0f, p_dw = 0.0f;
        for (int d = lane; d < d_k_h; d += 32) p_qk += __bfloat162float(qr[d]) * __bfloat162float(kr[d]);
        for (int d = lane; d < d_v_h; d += 32) p_dw += __bfloat162float(dor[d]) * __bfloat162float(vr[d]);
        const float dot_qk = warp_reduce_sum(p_qk);
        const float d_w = warp_reduce_sum(p_dw);
        const float dist = (float)(t - s);
        const float sc = dot_qk * inv_sqrt_dk - decay * dist;
        float w = 0.0f, d_sc = 0.0f;
        if constexpr (EP_MODE == 0) {
            w = expf(sc - stat_t);
            d_sc = w * (d_w - D_t);
        } else {
            const float rv = sc + b_null_v;
            if (rv > 0.0f) { w = (rv * rv) * inv_z; d_sc = (2.0f * rv * inv_z) * (d_w - D_t); }
        }
        const float scaled = d_sc * inv_sqrt_dk;
        if (lane == 0) { d_dec -= d_sc * dist; if constexpr (EP_MODE == 1) d_bn += d_sc; }
        float* dkr = d_k_f32 + (base_b + s) * d_k + h * d_k_h;
        float* dvr = d_v_f32 + (base_b + s) * d_v + h * d_v_h;
        if (scaled != 0.0f) {
            for (int d = lane; d < d_k_h; d += 32) {
                dqr[d] = __float2bfloat16_rn(__bfloat162float(dqr[d]) + scaled * __bfloat162float(kr[d]));
                atomicAdd(&dkr[d], scaled * __bfloat162float(qr[d]));
            }
        }
        if (w != 0.0f) {
            for (int d = lane; d < d_v_h; d += 32) atomicAdd(&dvr[d], w * __bfloat162float(dor[d]));
        }
    }
    if (m_ep > 0 && n_chunks > 0 && C > 0 && top_land_idx && d_land_k_f32 && d_land_v_f32) {
        const size_t meta_base = (((size_t)b * H_ep + h) * T + t) * (size_t)m_ep;
        for (int a = 0; a < m_ep; ++a) {
            const int c = top_land_idx[meta_base + a];
            if (c < 0) break;
            const __nv_bfloat16* klr = land_k + (land_base_b + c) * d_k + h * d_k_h;
            const __nv_bfloat16* vlr = land_v + (land_base_b + c) * d_v + h * d_v_h;
            float p_qk = 0.0f, p_dw = 0.0f;
            for (int d = lane; d < d_k_h; d += 32) p_qk += __bfloat162float(qr[d]) * __bfloat162float(klr[d]);
            for (int d = lane; d < d_v_h; d += 32) p_dw += __bfloat162float(dor[d]) * __bfloat162float(vlr[d]);
            const float dot_qk = warp_reduce_sum(p_qk);
            const float d_w = warp_reduce_sum(p_dw);
            const float dist = (float)(t - (c * C + (C >> 1)));
            const float sc = dot_qk * inv_sqrt_dk - decay * dist;
            float w = 0.0f, d_sc = 0.0f;
            if constexpr (EP_MODE == 0) {
                w = expf(sc - stat_t);
                d_sc = w * (d_w - D_t);
            } else {
                const float rv = sc + b_null_v;
                if (rv > 0.0f) { w = (rv * rv) * inv_z; d_sc = (2.0f * rv * inv_z) * (d_w - D_t); }
            }
            const float scaled = d_sc * inv_sqrt_dk;
            if (lane == 0) { d_dec -= d_sc * dist; if constexpr (EP_MODE == 1) d_bn += d_sc; }
            float* dlkr = d_land_k_f32 + (land_base_b + c) * d_k + h * d_k_h;
            float* dlvr = d_land_v_f32 + (land_base_b + c) * d_v + h * d_v_h;
            if (scaled != 0.0f) {
                for (int d = lane; d < d_k_h; d += 32) {
                    dqr[d] = __float2bfloat16_rn(__bfloat162float(dqr[d]) + scaled * __bfloat162float(klr[d]));
                    atomicAdd(&dlkr[d], scaled * __bfloat162float(qr[d]));
                }
            }
            if (w != 0.0f) {
                for (int d = lane; d < d_v_h; d += 32) atomicAdd(&dlvr[d], w * __bfloat162float(dor[d]));
            }
        }
    }
    if (lane == 0) {
        if constexpr (EP_MODE == 0) d_bn -= expf(b_null_v - stat_t) * D_t;
        if (d_dec != 0.0f) atomicAdd(&d_log_decay[h], d_dec * decay);
        if (d_bn != 0.0f) atomicAdd(&d_b_null[h], d_bn);
    }
}

/* ============================================================================
 * Mechanism 1C: Multi-Head Decoupled Wide Dormant Product-Key Sparse Top-m LTM
 * ============================================================================ */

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

    const int per_warp_floats = 2 * G + 4 * cand_w + 2 * top_m;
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
        if (lane == 0) { s1[i] = v1; s2[i] = v2; }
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
            acc += sel_score[a] * __bfloat162float(v_h[(size_t)sel_slot[a] * d_v_lt + d]);
        }
        out_row[d] = __float2bfloat16_rn(acc);
    }
}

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
            acc += sel_score[a] * __bfloat162float(v_h[(size_t)sel_slot[a] * d_v_lt + d]);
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
    float* __restrict__ d_v_mem_f32,
    int32_t* __restrict__ row_touched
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
    int32_t* touched_h = row_touched ? (row_touched + (size_t)h * (size_t)slots_per_h) : nullptr;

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

    for (int a = 0; a < top_m; ++a) {
        const int sl = top_slot[meta_base + a];
        const int ii = (int)top_i[meta_base + a];
        const int jj = (int)top_j[meta_base + a];
        const float wa = top_w[meta_base + a];
        const float dw_a = __shfl_sync(0xffffffffu, dw_cache, a);
        const float scaled = wa * (dw_a - dot_wdw) * inv_sqrt_dpk;

        float* dv_row = dv_h + (size_t)sl * d_v_lt;
        bool wrote_nz = false;
        for (int d = lane; d < d_v_lt; d += 32) {
            const float g = wa * __bfloat162float(dr_row[d]);
            if (g != 0.0f) {
                atomicAdd(&dv_row[d], g);
                wrote_nz = true;
            }
        }
        if (touched_h && __any_sync(0xffffffffu, wrote_nz) && lane == 0) {
            atomicOr(&touched_h[sl], 1);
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
 * Phase-Modulated Query Pack, Effort Gate, Softcap ODE & Normalized Pop Gate
 *   (Uses fixed-period k_ref_phase and decoupled d_v, d_lt!)
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_pack_q_in(
    int BT, int d_z, int d_phase, int d_q_in_pad, int k, int k_ref_phase,
    const __nv_bfloat16* __restrict__ z_hat,
    __nv_bfloat16* __restrict__ out_q_in_pad
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const int d_q_in = d_z + d_phase;
    const __nv_bfloat16* zh = z_hat + (size_t)bt * d_z;
    __nv_bfloat16* dst = out_q_in_pad + (size_t)bt * d_q_in_pad;
    for (int i = threadIdx.x; i < d_q_in_pad; i += blockDim.x) {
        float v = 0.0f;
        if (i < d_z) v = __bfloat162float(zh[i]);
        else if (i < d_q_in) v = clock_phase_val(i - d_z, d_phase, k, k_ref_phase);
        dst[i] = __float2bfloat16_rn(v);
    }
}

__global__ void __launch_bounds__(256) k_effort_fwd(
    int BT, int d_z, int d_phase, int k, int k_ref_phase,
    const __nv_bfloat16* __restrict__ z_hat,
    const float* __restrict__ w_e,
    const float* __restrict__ b_e,
    float* __restrict__ out_effort
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const int d_eff = d_z + d_phase;
    const __nv_bfloat16* zh = z_hat + (size_t)bt * d_z;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < d_eff; i += blockDim.x) {
        float x = (i < d_z) ? __bfloat162float(zh[i]) : clock_phase_val(i - d_z, d_phase, k, k_ref_phase);
        acc += w_e[i] * x;
    }
    acc = block_reduce_sum<8>(acc);
    if (threadIdx.x == 0) out_effort[bt] = sigmoid_f32(acc + *b_e);
}

__global__ void __launch_bounds__(256) k_mem_assim_fwd(
    int BT, int d_z,
    const __nv_bfloat16* __restrict__ z_k,
    const __nv_bfloat16* __restrict__ ep_proj,
    const __nv_bfloat16* __restrict__ lt_proj,
    const __nv_bfloat16* __restrict__ g_mem_pre,
    const float* __restrict__ effort,
    __nv_bfloat16* __restrict__ g_mem_out,
    __nv_bfloat16* __restrict__ z_mem_out
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const float eff = effort[bt];
    const size_t base = (size_t)bt * d_z;
    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        const float zk = __bfloat162float(z_k[base + d]);
        const float ep = __bfloat162float(ep_proj[base + d]);
        const float lt = __bfloat162float(lt_proj[base + d]);
        const float gm = sigmoid_f32(__bfloat162float(g_mem_pre[base + d]));
        const float zm = zk + gm * (ep + eff * lt);
        g_mem_out[base + d] = __float2bfloat16_rn(gm);
        z_mem_out[base + d] = __float2bfloat16_rn(zm);
    }
}

__global__ void __launch_bounds__(256) k_mem_assim_bwd(
    int BT, int d_z, int d_phase, int k, int k_ref_phase,
    const __nv_bfloat16* __restrict__ d_z_mem,
    const __nv_bfloat16* __restrict__ z_hat,
    const __nv_bfloat16* __restrict__ ep_proj,
    const __nv_bfloat16* __restrict__ lt_proj,
    const __nv_bfloat16* __restrict__ g_mem,
    const float* __restrict__ effort,
    const float* __restrict__ d_effort_loss,
    const float* __restrict__ w_e,
    __nv_bfloat16* __restrict__ d_z_k_accum,
    __nv_bfloat16* __restrict__ d_g_mem_pre,
    __nv_bfloat16* __restrict__ d_ep_proj,
    __nv_bfloat16* __restrict__ d_lt_proj,
    __nv_bfloat16* __restrict__ d_zhat_out,
    float* __restrict__ d_w_e,
    float* __restrict__ d_b_e
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t base = (size_t)bt * d_z;
    const float eff = effort[bt];
    float de_dot = 0.0f;
    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        const float dzm = __bfloat162float(d_z_mem[base + d]);
        const float ep = __bfloat162float(ep_proj[base + d]);
        const float lt = __bfloat162float(lt_proj[base + d]);
        const float gm = __bfloat162float(g_mem[base + d]);
        const float mem_c = ep + eff * lt;
        const float dzm_gm = dzm * gm;
        d_z_k_accum[base + d] = __float2bfloat16_rn(__bfloat162float(d_z_k_accum[base + d]) + dzm);
        d_g_mem_pre[base + d] = __float2bfloat16_rn(dzm * mem_c * gm * (1.0f - gm));
        d_ep_proj[base + d] = __float2bfloat16_rn(dzm_gm);
        d_lt_proj[base + d] = __float2bfloat16_rn(dzm_gm * eff);
        de_dot += dzm_gm * lt;
    }
    de_dot = block_reduce_sum<8>(de_dot);
    const float d_eff_tot = d_effort_loss[bt] + de_dot;
    const float d_eff_logit = d_eff_tot * eff * (1.0f - eff);

    if (threadIdx.x == 0 && d_eff_logit != 0.0f) {
        atomicAdd(d_b_e, d_eff_logit);
    }
    const __nv_bfloat16* zh = z_hat + base;
    for (int i = threadIdx.x; i < d_z; i += blockDim.x) {
        const float x = __bfloat162float(zh[i]);
        if (d_eff_logit != 0.0f) atomicAdd(&d_w_e[i], d_eff_logit * x);
        d_zhat_out[base + i] = __float2bfloat16_rn(d_eff_logit * w_e[i]);
    }
    for (int i = threadIdx.x; i < d_phase; i += blockDim.x) {
        const float x = clock_phase_val(i, d_phase, k, k_ref_phase);
        if (d_eff_logit != 0.0f) atomicAdd(&d_w_e[d_z + i], d_eff_logit * x);
    }
}

/* ============================================================================
 * Routed Sparse Cognitive Sub-Circuits (DeepSeek-V3 Aux-Loss-Free Sigmoid Top-K)
 * ============================================================================ */

template <int K_EXP>
__global__ void __launch_bounds__(128) k_router_fwd_fp32(
    int BT, int E, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_pad,
    const float* __restrict__ w_router,
    const float* __restrict__ b_router,
    const float* __restrict__ expert_bias,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_sig,
    float* __restrict__ top_w,
    int32_t* __restrict__ expert_cnt,
    unsigned long long* __restrict__ expert_load,
    unsigned long long* __restrict__ expert_load_tick
) {
    __shared__ int s_cnt[OSAI_QUARTZ_V7_MAX_EXPERTS];
    __shared__ float s_logits[4][OSAI_QUARTZ_V7_MAX_EXPERTS];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();

    const int bt = blockIdx.x * 4 + warp;
    if (bt < BT) {
        const __nv_bfloat16* x_row = inp_pad + (size_t)bt * d_inp_pad;
        for (int e_base = 0; e_base < E; e_base += 4) {
            const int n_e = min(4, E - e_base);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const float* w0 = w_router + (size_t)(e_base + 0) * d_inp_pad;
            const float* w1 = (n_e > 1) ? (w_router + (size_t)(e_base + 1) * d_inp_pad) : nullptr;
            const float* w2 = (n_e > 2) ? (w_router + (size_t)(e_base + 2) * d_inp_pad) : nullptr;
            const float* w3 = (n_e > 3) ? (w_router + (size_t)(e_base + 3) * d_inp_pad) : nullptr;
            for (int d = lane; d < d_inp; d += 32) {
                const float xv = __bfloat162float(x_row[d]);
                a0 += xv * w0[d];
                if (w1) a1 += xv * w1[d];
                if (w2) a2 += xv * w2[d];
                if (w3) a3 += xv * w3[d];
            }
            a0 = warp_reduce_sum(a0);
            if (w1) a1 = warp_reduce_sum(a1);
            if (w2) a2 = warp_reduce_sum(a2);
            if (w3) a3 = warp_reduce_sum(a3);
            if (lane == 0) {
                s_logits[warp][e_base + 0] = a0 + b_router[e_base + 0];
                if (n_e > 1) s_logits[warp][e_base + 1] = a1 + b_router[e_base + 1];
                if (n_e > 2) s_logits[warp][e_base + 2] = a2 + b_router[e_base + 2];
                if (n_e > 3) s_logits[warp][e_base + 3] = a3 + b_router[e_base + 3];
            }
        }
        __syncwarp();

        const int e0 = lane;
        const int e1 = lane + 32;
        const float sig0 = (e0 < E) ? sigmoid_f32(s_logits[warp][e0]) : 0.0f;
        const float sig1 = (e1 < E) ? sigmoid_f32(s_logits[warp][e1]) : 0.0f;
        float sel0 = (e0 < E) ? (sig0 + expert_bias[e0]) : -INFINITY;
        float sel1 = (e1 < E) ? (sig1 + expert_bias[e1]) : -INFINITY;
        int sel_e[K_EXP];
        float sel_s[K_EXP];
        float sum_sig = 0.0f;

        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            float bv = sel0;
            int bi = (e0 < E) ? e0 : 0x7fffffff;
            if (e1 < E && better_pair(sel1, e1, bv, bi)) { bv = sel1; bi = e1; }
            warp_argmax_pair(bv, bi);
            const int safe_bi = (bi >= 0 && bi < E) ? bi : 0;
            const float sj = __shfl_sync(0xffffffffu, (safe_bi < 32) ? sig0 : sig1, safe_bi & 31);
            if (e0 == safe_bi) sel0 = -INFINITY;
            if (e1 == safe_bi) sel1 = -INFINITY;
            sel_e[j] = safe_bi;
            sel_s[j] = sj;
            sum_sig += sj;
            if (lane == 0) atomicAdd(&s_cnt[safe_bi], 1);
        }

        if (lane == 0) {
            const float inv_s = 1.0f / (sum_sig + 1e-6f);
            const size_t base = (size_t)bt * K_EXP;
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                top_idx[base + j] = (int32_t)sel_e[j];
                top_sig[base + j] = sel_s[j];
                top_w[base + j] = sel_s[j] * inv_s;
            }
        }
    }

    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        const int c = s_cnt[e];
        if (c > 0) {
            if (expert_cnt) atomicAdd(&expert_cnt[e], c);
            if (expert_load) atomicAdd(&expert_load[e], (unsigned long long)c);
            if (expert_load_tick) atomicAdd(&expert_load_tick[e], (unsigned long long)c);
        }
    }
}

template <int K_EXP>
__global__ void __launch_bounds__(32) k_router_fwd_1tok(
    int E, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_pad,
    const float* __restrict__ w_router,
    const float* __restrict__ b_router,
    const float* __restrict__ expert_bias,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_w,
    unsigned long long* __restrict__ expert_load,
    unsigned long long* __restrict__ expert_load_tick
) {
    __shared__ float s_logits[OSAI_QUARTZ_V7_MAX_EXPERTS];
    const int lane = threadIdx.x;
    for (int e = 0; e < E; ++e) {
        const float* wr = w_router + (size_t)e * d_inp_pad;
        float acc = 0.0f;
        for (int d = lane; d < d_inp; d += 32) {
            acc += __bfloat162float(inp_pad[d]) * wr[d];
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_logits[e] = acc + b_router[e];
    }
    __syncwarp();
    const int e0 = lane;
    const int e1 = lane + 32;
    const float sig0 = (e0 < E) ? sigmoid_f32(s_logits[e0]) : 0.0f;
    const float sig1 = (e1 < E) ? sigmoid_f32(s_logits[e1]) : 0.0f;
    float sel0 = (e0 < E) ? (sig0 + expert_bias[e0]) : -INFINITY;
    float sel1 = (e1 < E) ? (sig1 + expert_bias[e1]) : -INFINITY;
    float sum_sig = 0.0f;
    float sel_s[K_EXP];
    int sel_e[K_EXP];
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        float bv = sel0;
        int bi = (e0 < E) ? e0 : 0x7fffffff;
        if (e1 < E && better_pair(sel1, e1, bv, bi)) { bv = sel1; bi = e1; }
        warp_argmax_pair(bv, bi);
        const int safe_bi = (bi >= 0 && bi < E) ? bi : 0;
        const float sj = __shfl_sync(0xffffffffu, (safe_bi < 32) ? sig0 : sig1, safe_bi & 31);
        if (e0 == safe_bi) sel0 = -INFINITY;
        if (e1 == safe_bi) sel1 = -INFINITY;
        sel_e[j] = safe_bi;
        sel_s[j] = sj;
        sum_sig += sj;
    }
    if (lane == 0) {
        const float inv_s = 1.0f / (sum_sig + 1e-6f);
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            out_idx[j] = (int32_t)sel_e[j];
            out_w[j] = sel_s[j] * inv_s;
            if (expert_load) atomicAdd(&expert_load[sel_e[j]], 1ull);
            if (expert_load_tick) atomicAdd(&expert_load_tick[sel_e[j]], 1ull);
        }
    }
}

__global__ void __launch_bounds__(32) k_moe_prefix_and_reset_pos(
    int E,
    const int32_t* __restrict__ cnt,
    int32_t* __restrict__ off,
    int32_t* __restrict__ write_pos
) {
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = run;
            const int c = cnt[e];
            run += (c + 15) & ~15;
            write_pos[e] = 0;
        }
        off[E] = run;
    }
}

__global__ void __launch_bounds__(256) k_moe_scatter_inp(
    int total_pairs, int K_exp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_pad,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ off,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ perm_slot,
    __nv_bfloat16* __restrict__ inp_perm
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int p = blockIdx.x * 8 + warp;
    if (p >= total_pairs) return;
    const int bt = p / K_exp;
    int slot = 0;
    if (lane == 0) {
        const int e = top_idx[p];
        slot = off[e] + atomicAdd(&write_pos[e], 1);
        perm_slot[p] = slot;
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);
    const __nv_bfloat16* src = inp_pad + (size_t)bt * d_inp_pad;
    __nv_bfloat16* dst = inp_perm + (size_t)slot * d_inp_pad;
    if (((d_inp_pad & 7) == 0) && is_aligned(src, 16u) && is_aligned(dst, 16u)) {
        const int n8 = d_inp_pad >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < n8; i += 32) d8[i] = s8[i];
    } else {
        for (int d = lane; d < d_inp_pad; d += 32) dst[d] = src[d];
    }
}

__global__ void __launch_bounds__(256) k_moe_rescatter_inp(
    int total_pairs, int K_exp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_pad,
    const int32_t* __restrict__ perm_slot,
    __nv_bfloat16* __restrict__ inp_perm
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int p = blockIdx.x * 8 + warp;
    if (p >= total_pairs) return;
    const int bt = p / K_exp;
    const int slot = perm_slot[p];
    const __nv_bfloat16* src = inp_pad + (size_t)bt * d_inp_pad;
    __nv_bfloat16* dst = inp_perm + (size_t)slot * d_inp_pad;
    if (((d_inp_pad & 7) == 0) && is_aligned(src, 16u) && is_aligned(dst, 16u)) {
        const int n8 = d_inp_pad >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < n8; i += 32) d8[i] = s8[i];
    } else {
        for (int d = lane; d < d_inp_pad; d += 32) dst[d] = src[d];
    }
}

__global__ void __launch_bounds__(256) k_moe_zero_pad_rows(
    int E, int row_dim,
    const int32_t* __restrict__ off,
    const int32_t* __restrict__ cnt,
    __nv_bfloat16* __restrict__ buf
) {
    const int e = blockIdx.x;
    if (e >= E) return;
    const int c = cnt[e];
    const int cp = (c + 15) & ~15;
    const int oe = off[e];
    for (int r = c; r < cp; ++r) {
        __nv_bfloat16* row = buf + (size_t)(oe + r) * row_dim;
        for (int d = threadIdx.x; d < row_dim; d += blockDim.x) {
            row[d] = __float2bfloat16_rn(0.0f);
        }
    }
}

template <int K_EXP>
__global__ void __launch_bounds__(256) k_moe_combine_fwd(
    int BT, int d_z, int has_shared,
    const __nv_bfloat16* __restrict__ cand_shared,
    const __nv_bfloat16* __restrict__ out_perm,
    const int32_t* __restrict__ perm_slot,
    const float* __restrict__ top_w,
    __nv_bfloat16* __restrict__ cand_pre
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t pbase = (size_t)bt * K_EXP;
    int slot[K_EXP];
    float wt[K_EXP];
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        slot[j] = perm_slot[pbase + j];
        wt[j] = top_w[pbase + j];
    }
    const size_t zbase = (size_t)bt * d_z;
    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        float acc = has_shared ? __bfloat162float(cand_shared[zbase + d]) : 0.0f;
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            acc += wt[j] * __bfloat162float(out_perm[(size_t)slot[j] * d_z + d]);
        }
        cand_pre[zbase + d] = __float2bfloat16_rn(acc);
    }
}

template <int K_EXP>
__global__ void __launch_bounds__(256) k_moe_combine_bwd(
    int BT, int d_z, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ d_cand_raw,
    const __nv_bfloat16* __restrict__ out_perm,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ perm_slot,
    const float* __restrict__ top_sig,
    const float* __restrict__ top_w,
    const float* __restrict__ w_router,
    __nv_bfloat16* __restrict__ d_out_perm,
    float* __restrict__ d_r_logit_sel,
    float* __restrict__ d_b_router,
    __nv_bfloat16* __restrict__ d_inp_pad_buf
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t pbase = (size_t)bt * K_EXP;
    const size_t zbase = (size_t)bt * d_z;
    int eidx[K_EXP];
    int slot[K_EXP];
    float sj[K_EXP];
    float wj[K_EXP];
    float dw[K_EXP];
    float sum_sig = 0.0f;
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        eidx[j] = top_idx[pbase + j];
        slot[j] = perm_slot[pbase + j];
        sj[j] = top_sig[pbase + j];
        wj[j] = top_w[pbase + j];
        sum_sig += sj[j];
    }

    float p_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        const float w_val = wj[j];
        const size_t obase = (size_t)slot[j] * d_z;
        float dot_v = 0.0f;
        for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
            const float dcr = __bfloat162float(d_cand_raw[zbase + d]);
            d_out_perm[obase + d] = __float2bfloat16_rn(w_val * dcr);
            dot_v += dcr * __bfloat162float(out_perm[obase + d]);
        }
        dw[j] = block_reduce_sum<8>(dot_v);
        p_dot += w_val * dw[j];
    }

    const float inv_s = 1.0f / (sum_sig + 1e-6f);
    float d_logit[K_EXP];
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        const float d_s = (dw[j] - p_dot) * inv_s;
        d_logit[j] = d_s * sj[j] * (1.0f - sj[j]);
    }

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            d_r_logit_sel[pbase + j] = d_logit[j];
            if (d_logit[j] != 0.0f) atomicAdd(&d_b_router[eidx[j]], d_logit[j]);
        }
    }

    const size_t ibase = (size_t)bt * d_inp_pad;
    for (int d = threadIdx.x; d < d_inp; d += blockDim.x) {
        float acc = __bfloat162float(d_inp_pad_buf[ibase + d]);
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            acc += d_logit[j] * w_router[(size_t)eidx[j] * d_inp_pad + d];
        }
        d_inp_pad_buf[ibase + d] = __float2bfloat16_rn(acc);
    }
}

__global__ void __launch_bounds__(128) k_router_dw_fp32(
    int BT, int E, int K_exp, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_pad,
    const int32_t* __restrict__ top_idx,
    const float* __restrict__ d_r_logit_sel,
    float* __restrict__ d_w_router
) {
    __shared__ float s_acc[4][OSAI_QUARTZ_V7_MAX_EXPERTS][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col = blockIdx.x * 32 + lane;
    const bool valid_col = (col < d_inp);

    for (int e = 0; e < E; ++e) s_acc[warp][e][lane] = 0.0f;

    if (valid_col) {
        const int stride = gridDim.y * 4;
        for (int bt = blockIdx.y * 4 + warp; bt < BT; bt += stride) {
            const float xv = __bfloat162float(inp_pad[(size_t)bt * d_inp_pad + col]);
            const size_t pbase = (size_t)bt * K_exp;
            for (int j = 0; j < K_exp; ++j) {
                const float dl = d_r_logit_sel[pbase + j];
                if (dl != 0.0f) {
                    const int e = top_idx[pbase + j];
                    s_acc[warp][e][lane] += dl * xv;
                }
            }
        }
    }
    __syncthreads();

    if (valid_col) {
        for (int e = warp; e < E; e += 4) {
            const float sum = s_acc[0][e][lane] + s_acc[1][e][lane] + s_acc[2][e][lane] + s_acc[3][e][lane];
            if (sum != 0.0f) atomicAdd(&d_w_router[(size_t)e * d_inp_pad + col], sum);
        }
    }
}

template <int K_EXP>
__global__ void __launch_bounds__(256) k_moe_scatter_add_dinp(
    int BT, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ d_inp_perm,
    const int32_t* __restrict__ perm_slot,
    __nv_bfloat16* __restrict__ d_inp_pad_buf
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t pbase = (size_t)bt * K_EXP;
    int slot[K_EXP];
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) slot[j] = perm_slot[pbase + j];
    const size_t ibase = (size_t)bt * d_inp_pad;
    for (int d = threadIdx.x; d < d_inp; d += blockDim.x) {
        float acc = __bfloat162float(d_inp_pad_buf[ibase + d]);
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            acc += __bfloat162float(d_inp_perm[(size_t)slot[j] * d_inp_pad + d]);
        }
        d_inp_pad_buf[ibase + d] = __float2bfloat16_rn(acc);
    }
}

__global__ void __launch_bounds__(32) k_update_expert_bias(
    int E, float bias_lr,
    const unsigned long long* __restrict__ expert_load,
    float* __restrict__ expert_bias
) {
    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int e = 0; e < E; ++e) tot += (double)expert_load[e];
        if (tot > 0.0) {
            const double avg = tot / (double)E;
            for (int e = 0; e < E; ++e) {
                const double diff = avg - (double)expert_load[e];
                const float sgn = (diff > 0.0) ? 1.0f : ((diff < 0.0) ? -1.0f : 0.0f);
                float b = expert_bias[e] + bias_lr * sgn;
                if (b > 4.0f) b = 4.0f;
                if (b < -4.0f) b = -4.0f;
                expert_bias[e] = b;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_weighted_accum_bf16(
    int n,
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ w_ptr
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < n) {
        dst[d] = __float2bfloat16_rn(__bfloat162float(dst[d]) + (*w_ptr) * __bfloat162float(src[d]));
    }
}

__global__ void __launch_bounds__(256) k_ode_softcap_fwd(
    int BT, int d_z, float settle_eps,
    const __nv_bfloat16* __restrict__ z_k,
    const __nv_bfloat16* __restrict__ z_mem,
    const __nv_bfloat16* __restrict__ cand_pre,
    const __nv_bfloat16* __restrict__ gate_pre,
    __nv_bfloat16* __restrict__ cand_out,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ dz_out,
    __nv_bfloat16* __restrict__ z_next_out,
    float* __restrict__ dz_norm_out,
    float* __restrict__ z_norm_out,
    float* __restrict__ settle_out
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t base = (size_t)bt * d_z;
    float dz_sq = 0.0f, z_sq = 0.0f;
    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        const float zk = __bfloat162float(z_k[base + d]);
        const float zm = __bfloat162float(z_mem[base + d]);
        const float c = kSoftcap * tanhf(__bfloat162float(cand_pre[base + d]) * kInvSoftcap);
        const float g = sigmoid_f32(__bfloat162float(gate_pre[base + d]));
        const float zn = zm + g * (c - zm);
        const float disp = zn - zk;
        cand_out[base + d] = __float2bfloat16_rn(c);
        gate_out[base + d] = __float2bfloat16_rn(g);
        dz_out[base + d] = __float2bfloat16_rn(disp);
        z_next_out[base + d] = __float2bfloat16_rn(zn);
        dz_sq += disp * disp;
        z_sq += zk * zk;
    }
    dz_sq = block_reduce_sum<8>(dz_sq);
    z_sq = block_reduce_sum<8>(z_sq);
    if (threadIdx.x == 0) {
        const float dz_n = sqrtf(dz_sq);
        const float z_n = sqrtf(z_sq);
        dz_norm_out[bt] = dz_n;
        z_norm_out[bt] = z_n;
        settle_out[bt] = dz_n / (z_n + settle_eps);
    }
}

__global__ void __launch_bounds__(256) k_ode_softcap_bwd(
    int BT, int d_z, float settle_eps,
    const __nv_bfloat16* __restrict__ z_k,
    const __nv_bfloat16* __restrict__ z_mem,
    const __nv_bfloat16* __restrict__ cand,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ dz,
    const float* __restrict__ dz_norm,
    const float* __restrict__ z_norm,
    const float* __restrict__ settle,
    const __nv_bfloat16* __restrict__ d_z_next_in,
    const float* __restrict__ d_settle_in,
    __nv_bfloat16* __restrict__ d_cand_pre,
    __nv_bfloat16* __restrict__ d_gate_pre,
    __nv_bfloat16* __restrict__ d_z_mem_out,
    __nv_bfloat16* __restrict__ d_z_k_out
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t base = (size_t)bt * d_z;
    const float d_set = d_settle_in[bt];
    const float denom = z_norm[bt] + settle_eps;
    const float dzn = dz_norm[bt];
    const float zn = z_norm[bt];
    const float set_v = settle[bt];
    const float scale_dz = (d_set != 0.0f && dzn > 0.0f) ? (d_set / (denom * dzn)) : 0.0f;
    const float scale_z = (d_set != 0.0f && zn > 0.0f) ? (-d_set * set_v / (denom * zn)) : 0.0f;

    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        const float disp = __bfloat162float(dz[base + d]);
        const float dzn_tot = __bfloat162float(d_z_next_in[base + d]) + scale_dz * disp;
        const float zk = __bfloat162float(z_k[base + d]);
        const float zm = __bfloat162float(z_mem[base + d]);
        const float c = __bfloat162float(cand[base + d]);
        const float g = __bfloat162float(gate[base + d]);

        const float d_cand = dzn_tot * g;
        const float d_gate = dzn_tot * (c - zm);
        const float d_zm = dzn_tot * (1.0f - g);
        const float d_zk_settle = -scale_dz * disp + scale_z * zk;

        const float dc_deriv = 1.0f - (c * c) * kInvSoftcapSq;
        d_cand_pre[base + d] = __float2bfloat16_rn(d_cand * dc_deriv);
        d_gate_pre[base + d] = __float2bfloat16_rn(d_gate * g * (1.0f - g));
        d_z_mem_out[base + d] = __float2bfloat16_rn(d_zm);
        d_z_k_out[base + d] = __float2bfloat16_rn(d_zk_settle);
    }
}

__global__ void __launch_bounds__(256) k_fire_hazard_and_gain_fwd(
    int BT, int d_z, int d_phase, int k, int k_ref_phase,
    int can_pop, int is_last, int do_readout,
    const __nv_bfloat16* __restrict__ z_out_hat,
    const float* __restrict__ settle,
    const float* __restrict__ w_pop,
    const float* __restrict__ log_gamma,
    const float* __restrict__ b_pop,
    const float* __restrict__ out_gain,
    __nv_bfloat16* __restrict__ out_h,
    float* __restrict__ hazard_out
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t base = (size_t)bt * d_z;
    float pop_dot = 0.0f;
    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        const float zhd = __bfloat162float(z_out_hat[base + d]);
        if (do_readout && out_h) {
            out_h[base + d] = __float2bfloat16_rn(zhd * out_gain[d]);
        }
        if (can_pop) {
            pop_dot += w_pop[d] * zhd;
        }
    }
    if (can_pop) {
        for (int p = threadIdx.x; p < d_phase; p += blockDim.x) {
            pop_dot += w_pop[d_z + p] * clock_phase_val(p, d_phase, k, k_ref_phase);
        }
        pop_dot = block_reduce_sum<8>(pop_dot);
        if (threadIdx.x == 0) {
            const float gamma = expf(*log_gamma);
            const float logit = gamma * (1.0f - settle[bt]) + pop_dot + *b_pop;
            hazard_out[bt] = sigmoid_f32(logit);
        }
    } else if (threadIdx.x == 0 && hazard_out) {
        hazard_out[bt] = is_last ? 1.0f : 0.0f;
    }
}

__global__ void __launch_bounds__(256) k_out_gain_and_fire_bwd(
    int BT, int d_z, int d_phase, int k, int k_ref_phase, int can_pop,
    const __nv_bfloat16* __restrict__ z_out_hat,
    const __nv_bfloat16* __restrict__ d_out_h,
    const float* __restrict__ out_gain,
    const float* __restrict__ settle,
    const float* __restrict__ hazard,
    const float* __restrict__ d_hazard_scaled,
    const float* __restrict__ w_pop,
    const float* __restrict__ log_gamma,
    __nv_bfloat16* __restrict__ d_z_out_hat,
    float* __restrict__ d_out_gain,
    float* __restrict__ d_w_pop,
    float* __restrict__ d_log_gamma,
    float* __restrict__ d_b_pop,
    float* __restrict__ d_settle_out
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t base = (size_t)bt * d_z;
    float d_pop_logit = 0.0f;
    float gamma = 0.0f;
    float set_v = settle[bt];
    if (can_pop) {
        const float h = hazard[bt];
        const float dh = d_hazard_scaled[bt];
        d_pop_logit = (dh != 0.0f) ? (dh * h * (1.0f - h)) : 0.0f;
        gamma = expf(*log_gamma);
        if (threadIdx.x == 0) {
            d_settle_out[bt] = -gamma * d_pop_logit;
            if (d_pop_logit != 0.0f) {
                atomicAdd(d_log_gamma, d_pop_logit * gamma * (1.0f - set_v));
                atomicAdd(d_b_pop, d_pop_logit);
            }
        }
    } else if (threadIdx.x == 0) {
        d_settle_out[bt] = 0.0f;
    }

    for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
        const float zhd = __bfloat162float(z_out_hat[base + d]);
        const float doh = __bfloat162float(d_out_h[base + d]);
        if (doh != 0.0f) atomicAdd(&d_out_gain[d], doh * zhd);
        float dzh = doh * out_gain[d];
        if (can_pop && d_pop_logit != 0.0f) {
            atomicAdd(&d_w_pop[d], d_pop_logit * zhd);
            dzh += d_pop_logit * w_pop[d];
        }
        d_z_out_hat[base + d] = __float2bfloat16_rn(dzh);
    }
    if (can_pop && d_pop_logit != 0.0f) {
        for (int p = threadIdx.x; p < d_phase; p += blockDim.x) {
            atomicAdd(&d_w_pop[d_z + p], d_pop_logit * clock_phase_val(p, d_phase, k, k_ref_phase));
        }
    }
}

/* ============================================================================
 * Expected-Pop + Deep-Tick + Discrete-Pop Cross-Entropy Loss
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
        if (better_pair(om, oa, wm, wa)) { wm = om; wa = oa; }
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
            if (better_pair(om, oa, bm, ba)) { bm = om; ba = oa; }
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
        if (tgt != OSAI_QUARTZ_V7_IGNORE_TARGET && tgt < (uint32_t)V) {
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
    const float* __restrict__ p_ce,
    __nv_bfloat16* __restrict__ d_logits
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const uint32_t tgt = targets[bt];
    const size_t base = (size_t)bt * V;
    if (tgt == OSAI_QUARTZ_V7_IGNORE_TARGET || tgt >= (uint32_t)V) {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            d_logits[base + v] = __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const float lse_v = lse[bt];
    const float d_ce = loss_scale * p_ce[bt];
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        const float prob = expf(__bfloat162float(logits[base + v]) - lse_v);
        const float ind = ((uint32_t)v == tgt) ? 1.0f : 0.0f;
        d_logits[base + v] = __float2bfloat16_rn(d_ce * (prob - ind));
    }
}

/* Metrics layout in device double[11]:
 * [0]=loss, [1]=ce_pop, [2]=ce_final, [3]=ticks, [4]=effort, [5]=settle,
 * [6]=correct_pop, [7]=correct_final, [8]=active, [9]=grad_sq_norm, [10]=ce_discrete */
__global__ void __launch_bounds__(256) k_survival_and_loss_bwd(
    int BT, int k_max, int halt_k0,
    float alpha_final, float beta_tick, float beta_effort, float pop_threshold,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ hazard_all,
    const float* __restrict__ effort_all,
    const float* __restrict__ settle_all,
    const float* __restrict__ ce_all,
    const uint32_t* __restrict__ pred_all,
    float* __restrict__ survival_all,
    float* __restrict__ p_pop_all,
    float* __restrict__ p_ce_all,
    float* __restrict__ d_effort_loss_all,
    float* __restrict__ d_h_all,
    double* __restrict__ metrics_d11
) {
    const int bt = blockIdx.x * blockDim.x + threadIdx.x;
    double l_loss = 0.0, l_ce = 0.0, l_ce_f = 0.0, l_ce_d = 0.0, l_ticks = 0.0, l_eff = 0.0, l_set = 0.0;
    double l_corr = 0.0, l_corr_f = 0.0, l_act = 0.0;

    if (bt < BT) {
        const float one_m_alpha = 1.0f - alpha_final;
        float s = 1.0f;
        for (int k = 0; k < k_max; ++k) {
            const size_t idx = (size_t)k * BT + bt;
            survival_all[idx] = s;
            if (k < halt_k0) {
                p_pop_all[idx] = 0.0f;
                p_ce_all[idx] = 0.0f;
            } else if (k + 1 < k_max) {
                const float hk = hazard_all[idx];
                const float pp = s * hk;
                p_pop_all[idx] = pp;
                p_ce_all[idx] = one_m_alpha * pp;
                s = s * (1.0f - hk);
            } else {
                p_pop_all[idx] = s;
                p_ce_all[idx] = one_m_alpha * s + alpha_final;
            }
        }

        const uint32_t tgt = targets[bt];
        if (tgt != OSAI_QUARTZ_V7_IGNORE_TARGET) {
            l_act = 1.0;
            float ce_pos = 0.0f, tk_pos = 0.0f, ef_pos = 0.0f, st_pos = 0.0f;
            int pop_k = k_max - 1;
            bool popped = false;
            for (int k = 0; k < k_max; ++k) {
                const size_t idx = (size_t)k * BT + bt;
                const float surv_k = survival_all[idx];
                const float ef_k = effort_all[idx];
                ef_pos += surv_k * ef_k;
                d_effort_loss_all[idx] = beta_effort * surv_k;
                if (k >= halt_k0) {
                    const float ppop_k = p_pop_all[idx];
                    ce_pos += ppop_k * ce_all[idx];
                    tk_pos += ppop_k * (float)(k + 1);
                    st_pos += ppop_k * settle_all[idx];
                    if (!popped) {
                        const float s_next = (k + 1 < k_max) ? survival_all[(size_t)(k + 1) * BT + bt] : 0.0f;
                        if (1.0f - s_next >= pop_threshold) {
                            pop_k = k;
                            popped = true;
                        }
                    }
                } else {
                    d_h_all[idx] = 0.0f;
                }
            }
            const float ce_final = ce_all[(size_t)(k_max - 1) * BT + bt];
            const float ce_disc = ce_all[(size_t)pop_k * BT + bt];
            if (pred_all[(size_t)pop_k * BT + bt] == tgt) l_corr = 1.0;
            if (pred_all[(size_t)(k_max - 1) * BT + bt] == tgt) l_corr_f = 1.0;
            l_ce = ce_pos;
            l_ce_f = ce_final;
            l_ce_d = ce_disc;
            l_ticks = tk_pos;
            l_eff = ef_pos;
            l_set = st_pos;
            l_loss = (double)one_m_alpha * (double)ce_pos + (double)alpha_final * (double)ce_final
                   + (double)beta_tick * (double)tk_pos + (double)beta_effort * (double)ef_pos;

            const size_t last_idx = (size_t)(k_max - 1) * BT + bt;
            const float d_p_last = one_m_alpha * ce_all[last_idx] + beta_tick * (float)k_max;
            const float d_s_last = beta_effort * effort_all[last_idx];
            float d_s_carry = d_p_last + d_s_last;
            d_h_all[last_idx] = 0.0f;
            for (int k = k_max - 2; k >= halt_k0; --k) {
                const size_t idx = (size_t)k * BT + bt;
                const float d_pk = one_m_alpha * ce_all[idx] + beta_tick * (float)(k + 1);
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

    l_loss = block_reduce_sum_f64<8>(l_loss);
    l_ce = block_reduce_sum_f64<8>(l_ce);
    l_ce_f = block_reduce_sum_f64<8>(l_ce_f);
    l_ce_d = block_reduce_sum_f64<8>(l_ce_d);
    l_ticks = block_reduce_sum_f64<8>(l_ticks);
    l_eff = block_reduce_sum_f64<8>(l_eff);
    l_set = block_reduce_sum_f64<8>(l_set);
    l_corr = block_reduce_sum_f64<8>(l_corr);
    l_corr_f = block_reduce_sum_f64<8>(l_corr_f);
    l_act = block_reduce_sum_f64<8>(l_act);
    if (threadIdx.x == 0 && l_act > 0.0) {
        atomic_add_f64(&metrics_d11[0], l_loss);
        atomic_add_f64(&metrics_d11[1], l_ce);
        atomic_add_f64(&metrics_d11[2], l_ce_f);
        atomic_add_f64(&metrics_d11[3], l_ticks);
        atomic_add_f64(&metrics_d11[4], l_eff);
        atomic_add_f64(&metrics_d11[5], l_set);
        atomic_add_f64(&metrics_d11[6], l_corr);
        atomic_add_f64(&metrics_d11[7], l_corr_f);
        atomic_add_f64(&metrics_d11[8], l_act);
        atomic_add_f64(&metrics_d11[10], l_ce_d);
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
    __nv_bfloat16* __restrict__ w_bf16,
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

/* Strictly sparse masked-WD AdamW for dormant LTM value slots:
 * skips BOTH weight decay and moment updates on untouched/zero-grad rows,
 * and tracks per-row step counters for exact bias correction! */
__global__ void __launch_bounds__(256) k_adamw_ltm_sparse_rows(
    float* __restrict__ w,
    __nv_bfloat16* __restrict__ w_bf16,
    const float* __restrict__ g_buf,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const int32_t* __restrict__ row_touched,
    int32_t* __restrict__ row_step,
    int n_rows, int row_dim,
    float lr, float beta1, float beta2, float eps,
    float wd, float max_grad_norm,
    const double* __restrict__ grad_sq_norm_ptr
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = blockIdx.x * 8 + warp;
    if (r >= n_rows) return;
    if (row_touched[r] == 0) return;

    const size_t base = (size_t)r * (size_t)row_dim;
    bool has_nz = false;
    for (int d = lane; d < row_dim; d += 32) {
        if (g_buf[base + d] != 0.0f) has_nz = true;
    }
    if (!__any_sync(0xffffffffu, has_nz)) return;

    float inv_bc1 = 1.0f, inv_bc2 = 1.0f;
    if (lane == 0) {
        const int32_t rs = row_step[r] + 1;
        row_step[r] = rs;
        const double td = (double)rs;
        inv_bc1 = (float)(1.0 / (1.0 - pow((double)beta1, td)));
        inv_bc2 = (float)(1.0 / (1.0 - pow((double)beta2, td)));
    }
    inv_bc1 = __shfl_sync(0xffffffffu, inv_bc1, 0);
    inv_bc2 = __shfl_sync(0xffffffffu, inv_bc2, 0);

    const float gnorm = (float)sqrt(*grad_sq_norm_ptr);
    const float clip = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;

    for (int d = lane; d < row_dim; d += 32) {
        const size_t idx = base + d;
        const float g = g_buf[idx] * clip;
        float mv = beta1 * m_buf[idx] + (1.0f - beta1) * g;
        float vv = beta2 * v_buf[idx] + (1.0f - beta2) * g * g;
        m_buf[idx] = mv;
        v_buf[idx] = vv;
        const float m_hat = mv * inv_bc1;
        const float v_hat = vv * inv_bc2;
        float wv = w[idx];
        if (wd != 0.0f) wv -= lr * wd * wv;
        wv -= lr * m_hat / (sqrtf(v_hat) + eps);
        w[idx] = wv;
        if (w_bf16) w_bf16[idx] = __float2bfloat16_rn(wv);
    }
}

/* ============================================================================
 * Context Definition & Allocation
 * ============================================================================ */

struct ParamTensor {
    float* f32 = nullptr;
    __nv_bfloat16* bf16 = nullptr;
    float* grad = nullptr;
    float* m = nullptr;
    float* v = nullptr;
    size_t phys_len = 0;
    size_t log_len = 0;
    int rows = 0;
    int log_cols = 0;
    int phys_cols = 0;
    bool apply_wd = false;
    bool needs_bf16 = false;
};

} /* anonymous namespace */

struct OsaiQuartzV7Ctx {
    OsaiQuartzV7Config cfg{};
    int d_pk_h = 0;
    int d_v_lt = 0;
    int d_k_h_ep = 0;
    int d_v_h_ep = 0;
    int d_bind_in = 0;
    int d_bind_pad = 0;
    int d_q_in = 0;
    int d_q_in_pad = 0;
    int d_inp = 0;
    int d_inp_pad = 0;
    int d_exp_gu = 0;
    int d_sh_gu = 0;
    int moe_cap = 0;
    int cand_w = 0;
    int max_chunks = 0;
    int ltm_rows = 0;
    int max_bt = 0;
    uint64_t step_count = 0;
    uint64_t vram_bytes = 0;
    int last_active_tokens = 0;

    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;

    float* rope_inv_freq = nullptr;

    /* Sparse LTM AdamW metadata [H_lt * G * G] */
    int32_t* ltm_row_touched = nullptr;
    int32_t* ltm_row_step = nullptr;

    /* Aux-loss-free MoE balancing state (non-gradient) & host metadata */
    float* expert_bias = nullptr;              /* [E] */
    unsigned long long* expert_load = nullptr; /* [E] */
    unsigned long long* expert_load_tick = nullptr; /* [k_max * E] */
    int32_t* tk_moe_cnt = nullptr;             /* [k_max * E] */
    int32_t* tk_moe_off = nullptr;             /* [k_max * (E + 1)] */
    int32_t* moe_write_pos = nullptr;          /* [E] */
    int32_t* h_moe_cnt_pin = nullptr;          /* pinned [E] */
    int32_t* h_moe_off_pin = nullptr;          /* pinned [E + 1] */
    int32_t* h_inf_moe_idx_pin = nullptr;      /* pinned [K_exp] */
    int32_t h_tk_moe_cnt[32][OSAI_QUARTZ_V7_MAX_EXPERTS]{};
    int32_t h_tk_moe_off[32][OSAI_QUARTZ_V7_MAX_EXPERTS + 1]{};

    /* Dynamic FP8 scratch & scale state */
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

    ParamTensor params[OQV7_PARAM_COUNT];

    uint32_t* d_inputs = nullptr;
    uint32_t* d_targets = nullptr;
    double* d_metrics = nullptr; /* 11 doubles */

    /* EchoBinder + 2-Stage EpisodicTape + Landmark caches */
    __nv_bfloat16* e_bf16 = nullptr;
    float* s_all_f32 = nullptr;
    __nv_bfloat16* bind_in_pad_bf16 = nullptr;
    __nv_bfloat16* u_pre_bf16 = nullptr;
    __nv_bfloat16* u_bf16 = nullptr;
    __nv_bfloat16* tape_k0_bf16 = nullptr;
    __nv_bfloat16* tape_v0_bf16 = nullptr;
    __nv_bfloat16* land_k0_bf16 = nullptr;
    __nv_bfloat16* land_v0_bf16 = nullptr;
    __nv_bfloat16* tape_k_raw_bf16 = nullptr;
    __nv_bfloat16* tape_k1_bf16 = nullptr;
    __nv_bfloat16* tape_v1_bf16 = nullptr;
    __nv_bfloat16* land_k1_bf16 = nullptr;
    __nv_bfloat16* land_v1_bf16 = nullptr;
    __nv_bfloat16* tape_k2_bf16 = nullptr;
    __nv_bfloat16* tape_v2_bf16 = nullptr;
    __nv_bfloat16* land_k2_bf16 = nullptr;
    __nv_bfloat16* land_v2_bf16 = nullptr;
    __nv_bfloat16* z0_bf16 = nullptr;

    /* Per-tick saved activations [k_max, max_bt, ...] */
    __nv_bfloat16* tk_z_in = nullptr;
    __nv_bfloat16* tk_z_hat = nullptr;
    float* tk_inv_rms_z = nullptr;
    __nv_bfloat16* tk_q_in_pad = nullptr;
    __nv_bfloat16* tk_q_ep = nullptr;
    float* tk_ep_stat = nullptr;
    int32_t* tk_ep_land_idx = nullptr; /* [k_max, B, H_ep, T, m_ep] */
    __nv_bfloat16* tk_r_ep = nullptr;
    float* tk_effort = nullptr;
    __nv_bfloat16* tk_q_lt = nullptr;
    int32_t* tk_ltm_slot = nullptr;
    uint16_t* tk_ltm_i = nullptr;
    uint16_t* tk_ltm_j = nullptr;
    float* tk_ltm_w = nullptr;
    __nv_bfloat16* tk_r_lt_raw = nullptr; /* [k_max, max_bt, d_lt] */
    __nv_bfloat16* tk_ep_proj = nullptr;  /* [k_max, max_bt, d_z] */
    __nv_bfloat16* tk_lt_proj = nullptr;  /* [k_max, max_bt, d_z] */
    __nv_bfloat16* tk_g_mem = nullptr;    /* [k_max, max_bt, d_z] */
    __nv_bfloat16* tk_z_mem = nullptr;    /* [k_max, max_bt, d_z] */
    __nv_bfloat16* tk_z_mem_hat = nullptr;/* [k_max, max_bt, d_z] */
    float* tk_inv_rms_zmem = nullptr;     /* [k_max, max_bt] */
    __nv_bfloat16* tk_inp_pad = nullptr;  /* [k_max, max_bt, d_ode_in_pad] */
    __nv_bfloat16* tk_sh_gu_pre = nullptr;      /* [k_max, max_bt, 2 * d_shared] if d_shared > 0 */
    __nv_bfloat16* tk_moe_gu_pre = nullptr;     /* [k_max, moe_cap, 2 * d_exp] */
    __nv_bfloat16* tk_moe_out_perm = nullptr;   /* [k_max, moe_cap, d_z] */
    int32_t* tk_moe_top_idx = nullptr;          /* [k_max, max_bt, K_exp] */
    int32_t* tk_moe_perm_slot = nullptr;        /* [k_max, max_bt, K_exp] */
    float* tk_moe_top_sig = nullptr;            /* [k_max, max_bt, K_exp] */
    float* tk_moe_top_w = nullptr;              /* [k_max, max_bt, K_exp] */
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
    float* tk_p_ce = nullptr;
    __nv_bfloat16* tk_z_out_hat = nullptr;
    float* tk_inv_rms_out = nullptr;
    float* tk_ce = nullptr;
    float* tk_lse_out = nullptr;
    uint32_t* tk_pred = nullptr;
    float* tk_d_effort_loss = nullptr;
    float* tk_d_h = nullptr;

    /* Shared forward/backward scratch */
    __nv_bfloat16* out_h_tmp = nullptr;
    __nv_bfloat16* logits_tmp = nullptr;
    __nv_bfloat16* moe_inp_perm_tmp = nullptr;  /* [moe_cap, d_inp_pad] */
    __nv_bfloat16* moe_h_perm_tmp = nullptr;    /* [moe_cap, d_exp] */
    __nv_bfloat16* moe_d_out_perm_tmp = nullptr;/* [moe_cap, d_z] */
    __nv_bfloat16* moe_d_h_perm_tmp = nullptr;  /* [moe_cap, d_exp] */
    __nv_bfloat16* moe_d_gu_perm_tmp = nullptr; /* [moe_cap, 2 * d_exp] */
    __nv_bfloat16* moe_d_inp_perm_tmp = nullptr;/* [moe_cap, d_inp_pad] */
    float* moe_d_r_logit_sel_tmp = nullptr;     /* [max_bt, K_exp] */
    __nv_bfloat16* sh_h_tmp = nullptr;          /* [max_bt, d_shared] */
    __nv_bfloat16* cand_sh_tmp = nullptr;       /* [max_bt, d_z] */
    __nv_bfloat16* d_sh_h_tmp = nullptr;        /* [max_bt, d_shared] */
    __nv_bfloat16* d_sh_gu_pre_tmp = nullptr;   /* [max_bt, 2 * d_shared] */
    __nv_bfloat16* cand_pre_tmp = nullptr;
    __nv_bfloat16* gate_pre_tmp = nullptr;
    float* ep_D_tmp = nullptr;
    float* d_tape_k_f32 = nullptr;
    float* d_tape_v_f32 = nullptr;
    float* d_tape_k_raw_carry_f32 = nullptr;
    float* d_tape_v_carry_f32 = nullptr;
    float* d_land_k_f32 = nullptr;
    float* d_land_v_f32 = nullptr;
    __nv_bfloat16* d_tape_k_bf16 = nullptr;
    __nv_bfloat16* d_tape_v_bf16 = nullptr;
    __nv_bfloat16* d_z_carry = nullptr;
    __nv_bfloat16* d_z_in_tmp = nullptr;
    __nv_bfloat16* d_zhat_tmp = nullptr;
    __nv_bfloat16* d_z_out_hat_tmp = nullptr;
    __nv_bfloat16* d_out_h_tmp = nullptr;
    __nv_bfloat16* d_cand_pre_tmp = nullptr;
    __nv_bfloat16* d_gate_pre_tmp = nullptr;
    __nv_bfloat16* d_inp_pad_tmp = nullptr;
    __nv_bfloat16* d_q_in_pad_tmp = nullptr;
    __nv_bfloat16* d_z_mem_tmp = nullptr;
    __nv_bfloat16* d_g_mem_pre_tmp = nullptr;
    __nv_bfloat16* d_ep_proj_tmp = nullptr;
    __nv_bfloat16* d_lt_proj_tmp = nullptr;
    __nv_bfloat16* d_rep_tmp = nullptr;
    __nv_bfloat16* d_rlt_raw_tmp = nullptr;
    __nv_bfloat16* d_qep_tmp = nullptr;
    __nv_bfloat16* d_qlt_tmp = nullptr;
    __nv_bfloat16* d_u_tmp = nullptr;
    __nv_bfloat16* d_u_pre_tmp = nullptr;
    __nv_bfloat16* d_bind_in_pad_tmp = nullptr;
    float* d_e_f32 = nullptr;
    float* d_effort_scaled_tmp = nullptr;
    float* d_h_scaled_tmp = nullptr;
    float* d_settle_tmp = nullptr;

    /* Streaming 1-token FSM state: O(W) rolling ring buffer + O(T/C) finalized landmarks! */
    uint32_t* inf_tok = nullptr;
    __nv_bfloat16* inf_e = nullptr;
    float* inf_e_hist = nullptr;
    float* inf_echo_state = nullptr;
    __nv_bfloat16* inf_bind_in_pad = nullptr;
    __nv_bfloat16* inf_u_pre = nullptr;
    __nv_bfloat16* inf_u = nullptr;
    __nv_bfloat16* inf_win_k0 = nullptr;     /* [W, d_k] */
    __nv_bfloat16* inf_win_v0 = nullptr;     /* [W, d_v] */
    __nv_bfloat16* inf_land_k0 = nullptr;    /* [max_chunks, d_k] */
    __nv_bfloat16* inf_land_v0 = nullptr;    /* [max_chunks, d_v] */
    float* inf_land_acc_k0 = nullptr;        /* [d_k] */
    float* inf_land_acc_v0 = nullptr;        /* [d_v] */
    __nv_bfloat16* inf_k_raw_cur = nullptr;  /* [d_k] un-rotated residual key for current token */
    __nv_bfloat16* inf_v_cur = nullptr;      /* [d_v] residual value for current token */
    __nv_bfloat16* inf_win_k1 = nullptr;     /* [W, d_k] if k_bind > 0 */
    __nv_bfloat16* inf_win_v1 = nullptr;     /* [W, d_v] if k_bind > 0 */
    __nv_bfloat16* inf_land_k1 = nullptr;    /* [max_chunks, d_k] if k_bind > 0 */
    __nv_bfloat16* inf_land_v1 = nullptr;    /* [max_chunks, d_v] if k_bind > 0 */
    float* inf_land_acc_k1 = nullptr;        /* [d_k] if k_bind > 0 */
    float* inf_land_acc_v1 = nullptr;        /* [d_v] if k_bind > 0 */
    __nv_bfloat16* inf_win_k2 = nullptr;     /* [W, d_k] if k_bind2 > 0 */
    __nv_bfloat16* inf_win_v2 = nullptr;     /* [W, d_v] if k_bind2 > 0 */
    __nv_bfloat16* inf_land_k2 = nullptr;    /* [max_chunks, d_k] if k_bind2 > 0 */
    __nv_bfloat16* inf_land_v2 = nullptr;    /* [max_chunks, d_v] if k_bind2 > 0 */
    float* inf_land_acc_k2 = nullptr;        /* [d_k] if k_bind2 > 0 */
    float* inf_land_acc_v2 = nullptr;        /* [d_v] if k_bind2 > 0 */
    __nv_bfloat16* inf_z_cur = nullptr;
    __nv_bfloat16* inf_z_nxt = nullptr;
    __nv_bfloat16* inf_z_hat = nullptr;
    float* inf_inv_rms = nullptr;
    __nv_bfloat16* inf_q_in_pad = nullptr;
    __nv_bfloat16* inf_q_ep = nullptr;
    __nv_bfloat16* inf_r_ep = nullptr;
    float* inf_effort = nullptr;
    __nv_bfloat16* inf_q_lt = nullptr;
    int32_t* inf_ltm_slot = nullptr;
    uint16_t* inf_ltm_i = nullptr;
    uint16_t* inf_ltm_j = nullptr;
    float* inf_ltm_w = nullptr;
    __nv_bfloat16* inf_r_lt_raw = nullptr;   /* [d_lt] */
    __nv_bfloat16* inf_ep_proj = nullptr;    /* [d_z] */
    __nv_bfloat16* inf_lt_proj = nullptr;    /* [d_z] */
    __nv_bfloat16* inf_g_mem_pre = nullptr;  /* [d_z] */
    __nv_bfloat16* inf_g_mem = nullptr;      /* [d_z] */
    __nv_bfloat16* inf_z_mem = nullptr;      /* [d_z] */
    __nv_bfloat16* inf_z_mem_hat = nullptr;  /* [d_z] */
    float* inf_inv_rms_zmem = nullptr;       /* [1] */
    __nv_bfloat16* inf_inp_pad = nullptr;
    int32_t* inf_moe_idx = nullptr;
    float* inf_moe_w = nullptr;
    __nv_bfloat16* inf_sh_gu_pre = nullptr;
    __nv_bfloat16* inf_sh_h = nullptr;
    __nv_bfloat16* inf_moe_gu_pre = nullptr;
    __nv_bfloat16* inf_moe_h = nullptr;
    __nv_bfloat16* inf_moe_out = nullptr;
    __nv_bfloat16* inf_cand_pre = nullptr;
    __nv_bfloat16* inf_gate_pre = nullptr;
    __nv_bfloat16* inf_cand = nullptr;
    __nv_bfloat16* inf_gate = nullptr;
    __nv_bfloat16* inf_dz = nullptr;
    float* inf_dz_norm = nullptr;
    float* inf_z_norm = nullptr;
    float* inf_settle = nullptr;
    float* inf_hazard = nullptr;
    __nv_bfloat16* inf_out_h = nullptr;
    __nv_bfloat16* inf_logits = nullptr;
    float* inf_logits_f32 = nullptr;
    int infer_len = 0;
    uint64_t infer_fallback_writes = 0;

    template <typename T>
    int alloc(T*& ptr, size_t count) {
        if (count == 0) { ptr = nullptr; return 0; }
        size_t bytes = align256_sz(count * sizeof(T));
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[OSAI-Quartz-v7] cudaMalloc(%zu bytes) failed: %s\n", bytes, cudaGetErrorString(e));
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
    OsaiQuartzV7Ctx* ctx,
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
    OQ7_LT_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    OQ7_LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
    OQ7_LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
    if (ab_type == CUDA_R_8F_E4M3) {
        OQ7_LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a)));
        OQ7_LT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b)));
        int8_t fast_accum = 0;
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
    }

    const int a_rows = (opA == CUBLAS_OP_N) ? M : K;
    const int a_cols = (opA == CUBLAS_OP_N) ? K : M;
    const int b_rows = (opB == CUBLAS_OP_N) ? K : N;
    const int b_cols = (opB == CUBLAS_OP_N) ? N : K;

    OQ7_LT_CHECK(cublasLtMatrixLayoutCreate(&a_desc, ab_type, a_rows, a_cols, ldA));
    OQ7_LT_CHECK(cublasLtMatrixLayoutCreate(&b_desc, ab_type, b_rows, b_cols, ldB));
    OQ7_LT_CHECK(cublasLtMatrixLayoutCreate(&d_desc, d_type, M, N, ldD));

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
        OQ7_LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        OQ7_LT_CHECK(cublasLtMatmulPreferenceSetAttribute(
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
        rc = -42;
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
            std::fprintf(stderr, "[OSAI-Quartz-v7] cublasLtMatmul failed st=%d (M=%d N=%d K=%d prec=%d)\n",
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

inline bool can_use_fp8(const OsaiQuartzV7Ctx* ctx, int M, int N, int K, const void* p1, const void* p2, int prec) {
    if (prec != OSAI_QUARTZ_V7_PREC_FP8) return false;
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
    OsaiQuartzV7Ctx* ctx,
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

void sync_single_param_bf16(OsaiQuartzV7Ctx* ctx, const ParamTensor& p) {
    if (!p.needs_bf16 || p.phys_len == 0) return;
    int blocks = (int)((p.phys_len + 255u) / 256u);
    k_f32_to_bf16<<<blocks, 256, 0, ctx->stream>>>(p.f32, p.bf16, p.phys_len);
}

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

int linear_bwd_dw_dx(
    OsaiQuartzV7Ctx* ctx,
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
            OSAI_QUARTZ_V7_PREC_FP8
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
                OSAI_QUARTZ_V7_PREC_FP8
            );
            if (rc_dx > 0) return rc_dx;
            if (rc_dx == 0) {
                if (accum_dx) {
                    k_add_bf16_inplace<<<(int)((dx_n + 255u) / 256u), 256, 0, ctx->stream>>>(
                        dX, ctx->lin_tmp_bf16, dx_n
                    );
                }
                OQ7_CUDA_CHECK(cudaGetLastError());
                return 0;
            }
            return osai_quartz_v7_linear_bwd_dx(ctx, M, N, K, dY, W, dX, accum_dx, OSAI_QUARTZ_V7_PREC_BF16);
        }
    }
    int rc = osai_quartz_v7_linear_bwd_dw(ctx, M, N, K, dY, X, dW_f32, dBias_f32, precision);
    if (rc != 0) return rc;
    return osai_quartz_v7_linear_bwd_dx(ctx, M, N, K, dY, W, dX, accum_dx, precision);
}

int moe_fwd_tick(
    OsaiQuartzV7Ctx* ctx,
    int k, int BT,
    const __nv_bfloat16* inp_k,
    __nv_bfloat16* sh_gu_pre_k,
    __nv_bfloat16* cand_pre_out,
    int prec
) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int E = c.n_experts;
    const int K_exp = c.top_k_exp;
    const size_t k_bt = (size_t)k * BT;
    const size_t k_pair = k_bt * K_exp;
    const size_t k_m_gu = (size_t)k * ctx->moe_cap * ctx->d_exp_gu;
    const size_t k_m_out = (size_t)k * ctx->moe_cap * c.d_z;

    int32_t* cnt_k = ctx->tk_moe_cnt + (size_t)k * E;
    int32_t* off_k = ctx->tk_moe_off + (size_t)k * (E + 1);
    int32_t* top_idx_k = ctx->tk_moe_top_idx + k_pair;
    int32_t* perm_slot_k = ctx->tk_moe_perm_slot + k_pair;
    float* top_sig_k = ctx->tk_moe_top_sig + k_pair;
    float* top_w_k = ctx->tk_moe_top_w + k_pair;
    __nv_bfloat16* gu_pre_perm_k = ctx->tk_moe_gu_pre + k_m_gu;
    __nv_bfloat16* out_perm_k = ctx->tk_moe_out_perm + k_m_out;

    OQ7_CUDA_CHECK(cudaMemsetAsync(cnt_k, 0, (size_t)E * sizeof(int32_t), ctx->stream));
    #define OQ7_LAUNCH_ROUTER(KK) \
        k_router_fwd_fp32<KK><<<(BT + 3) / 4, 128, 0, ctx->stream>>>( \
            BT, E, ctx->d_inp, ctx->d_inp_pad, inp_k, \
            ctx->params[OQV7_PARAM_W_ROUTER].f32, ctx->params[OQV7_PARAM_B_ROUTER].f32, \
            ctx->expert_bias, top_idx_k, top_sig_k, top_w_k, \
            cnt_k, ctx->expert_load, ctx->expert_load_tick + (size_t)k * E)
    switch (K_exp) {
        case 1: OQ7_LAUNCH_ROUTER(1); break;
        case 2: OQ7_LAUNCH_ROUTER(2); break;
        case 3: OQ7_LAUNCH_ROUTER(3); break;
        case 4: OQ7_LAUNCH_ROUTER(4); break;
        default: return -2;
    }
    #undef OQ7_LAUNCH_ROUTER
    k_moe_prefix_and_reset_pos<<<1, 32, 0, ctx->stream>>>(E, cnt_k, off_k, ctx->moe_write_pos);
    const int total_pairs = BT * K_exp;
    k_moe_scatter_inp<<<(total_pairs + 7) / 8, 256, 0, ctx->stream>>>(
        total_pairs, K_exp, ctx->d_inp_pad,
        inp_k, top_idx_k, off_k, ctx->moe_write_pos, perm_slot_k, ctx->moe_inp_perm_tmp
    );
    k_moe_zero_pad_rows<<<E, 256, 0, ctx->stream>>>(E, ctx->d_inp_pad, off_k, cnt_k, ctx->moe_inp_perm_tmp);

    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->h_moe_cnt_pin, cnt_k, (size_t)E * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->h_moe_off_pin, off_k, (size_t)(E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream));
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    for (int e = 0; e < E; ++e) {
        ctx->h_tk_moe_cnt[k][e] = ctx->h_moe_cnt_pin[e];
        ctx->h_tk_moe_off[k][e] = ctx->h_moe_off_pin[e];
    }
    ctx->h_tk_moe_off[k][E] = ctx->h_moe_off_pin[E];

    int rc = 0;
    const int has_shared = (c.d_shared > 0) ? 1 : 0;
    if (has_shared) {
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, BT, ctx->d_sh_gu, ctx->d_inp_pad, inp_k,
                ctx->params[OQV7_PARAM_W_SH1].bf16, ctx->params[OQV7_PARAM_B_SH1].f32,
                sh_gu_pre_k, prec)) != 0) return rc;
        k_swiglu_fwd<<<(int)(((size_t)BT * c.d_shared + 255u) / 256u), 256, 0, ctx->stream>>>(
            BT, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp
        );
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, BT, c.d_z, c.d_shared, ctx->sh_h_tmp,
                ctx->params[OQV7_PARAM_W_SH2].bf16, ctx->params[OQV7_PARAM_B_SH2].f32,
                ctx->cand_sh_tmp, prec)) != 0) return rc;
    }

    const size_t wc1_stride = (size_t)ctx->d_exp_gu * ctx->d_inp_pad;
    const size_t wc2_stride = (size_t)c.d_z * c.d_exp;
    for (int e = 0; e < E; ++e) {
        const int cnt_e = ctx->h_tk_moe_cnt[k][e];
        if (cnt_e <= 0) continue;
        const int cp = align16(cnt_e);
        const int oe = ctx->h_tk_moe_off[k][e];
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, cp, ctx->d_exp_gu, ctx->d_inp_pad,
                ctx->moe_inp_perm_tmp + (size_t)oe * ctx->d_inp_pad,
                ctx->params[OQV7_PARAM_W_C1].bf16 + (size_t)e * wc1_stride,
                ctx->params[OQV7_PARAM_B_C1].f32 + (size_t)e * ctx->d_exp_gu,
                gu_pre_perm_k + (size_t)oe * ctx->d_exp_gu,
                prec)) != 0) return rc;
        k_swiglu_fwd<<<(int)(((size_t)cp * c.d_exp + 255u) / 256u), 256, 0, ctx->stream>>>(
            cp, c.d_exp,
            gu_pre_perm_k + (size_t)oe * ctx->d_exp_gu,
            ctx->moe_h_perm_tmp + (size_t)oe * c.d_exp
        );
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, cp, c.d_z, c.d_exp,
                ctx->moe_h_perm_tmp + (size_t)oe * c.d_exp,
                ctx->params[OQV7_PARAM_W_C2].bf16 + (size_t)e * wc2_stride,
                ctx->params[OQV7_PARAM_B_C2].f32 + (size_t)e * c.d_z,
                out_perm_k + (size_t)oe * c.d_z,
                prec)) != 0) return rc;
    }

    #define OQ7_LAUNCH_COMB_FWD(KK) \
        k_moe_combine_fwd<KK><<<BT, 256, 0, ctx->stream>>>( \
            BT, c.d_z, has_shared, has_shared ? ctx->cand_sh_tmp : nullptr, \
            out_perm_k, perm_slot_k, top_w_k, cand_pre_out)
    switch (K_exp) {
        case 1: OQ7_LAUNCH_COMB_FWD(1); break;
        case 2: OQ7_LAUNCH_COMB_FWD(2); break;
        case 3: OQ7_LAUNCH_COMB_FWD(3); break;
        case 4: OQ7_LAUNCH_COMB_FWD(4); break;
        default: return -2;
    }
    #undef OQ7_LAUNCH_COMB_FWD
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int moe_bwd_tick(
    OsaiQuartzV7Ctx* ctx,
    int k, int BT,
    const __nv_bfloat16* inp_k,
    const __nv_bfloat16* sh_gu_pre_k,
    const __nv_bfloat16* d_cand_raw,
    __nv_bfloat16* d_inp_pad_tmp,
    int prec
) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int E = c.n_experts;
    const int K_exp = c.top_k_exp;
    const size_t k_bt = (size_t)k * BT;
    const size_t k_pair = k_bt * K_exp;
    const size_t k_m_gu = (size_t)k * ctx->moe_cap * ctx->d_exp_gu;
    const size_t k_m_out = (size_t)k * ctx->moe_cap * c.d_z;

    const int32_t* cnt_k = ctx->tk_moe_cnt + (size_t)k * E;
    const int32_t* off_k = ctx->tk_moe_off + (size_t)k * (E + 1);
    const int32_t* top_idx_k = ctx->tk_moe_top_idx + k_pair;
    const int32_t* perm_slot_k = ctx->tk_moe_perm_slot + k_pair;
    const float* top_sig_k = ctx->tk_moe_top_sig + k_pair;
    const float* top_w_k = ctx->tk_moe_top_w + k_pair;
    const __nv_bfloat16* gu_pre_perm_k = ctx->tk_moe_gu_pre + k_m_gu;
    const __nv_bfloat16* out_perm_k = ctx->tk_moe_out_perm + k_m_out;

    int rc = 0;
    if (c.d_shared > 0) {
        k_swiglu_fwd<<<(int)(((size_t)BT * c.d_shared + 255u) / 256u), 256, 0, ctx->stream>>>(
            BT, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp
        );
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_z, c.d_shared,
                d_cand_raw, ctx->sh_h_tmp, ctx->params[OQV7_PARAM_W_SH2].bf16,
                ctx->params[OQV7_PARAM_W_SH2].grad, ctx->params[OQV7_PARAM_B_SH2].grad,
                ctx->d_sh_h_tmp, 0, prec)) != 0) return rc;
        k_swiglu_bwd<<<(int)(((size_t)BT * c.d_shared + 255u) / 256u), 256, 0, ctx->stream>>>(
            BT, c.d_shared, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp
        );
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, ctx->d_sh_gu, ctx->d_inp_pad,
                ctx->d_sh_gu_pre_tmp, inp_k, ctx->params[OQV7_PARAM_W_SH1].bf16,
                ctx->params[OQV7_PARAM_W_SH1].grad, ctx->params[OQV7_PARAM_B_SH1].grad,
                d_inp_pad_tmp, 1, prec)) != 0) return rc;
    }

    /* Combine backward: d_out_perm (exact), router quotient rule, d_b_router, d_inp from router. */
    #define OQ7_LAUNCH_COMB_BWD(KK) \
        k_moe_combine_bwd<KK><<<BT, 256, 0, ctx->stream>>>( \
            BT, c.d_z, ctx->d_inp, ctx->d_inp_pad, d_cand_raw, out_perm_k, \
            top_idx_k, perm_slot_k, top_sig_k, top_w_k, \
            ctx->params[OQV7_PARAM_W_ROUTER].f32, ctx->moe_d_out_perm_tmp, \
            ctx->moe_d_r_logit_sel_tmp, ctx->params[OQV7_PARAM_B_ROUTER].grad, d_inp_pad_tmp)
    switch (K_exp) {
        case 1: OQ7_LAUNCH_COMB_BWD(1); break;
        case 2: OQ7_LAUNCH_COMB_BWD(2); break;
        case 3: OQ7_LAUNCH_COMB_BWD(3); break;
        case 4: OQ7_LAUNCH_COMB_BWD(4); break;
        default: return -2;
    }
    #undef OQ7_LAUNCH_COMB_BWD

    /* Router dW (tiled smem accumulation over BT, minimal atomics). */
    {
        const int gx = (ctx->d_inp + 31) / 32;
        int gy = (BT + 255) / 256;
        if (gy < 1) gy = 1;
        if (gy > 8) gy = 8;
        dim3 g_rdw((unsigned int)gx, (unsigned int)gy);
        k_router_dw_fp32<<<g_rdw, 128, 0, ctx->stream>>>(
            BT, E, K_exp, ctx->d_inp, ctx->d_inp_pad,
            inp_k, top_idx_k, ctx->moe_d_r_logit_sel_tmp,
            ctx->params[OQV7_PARAM_W_ROUTER].grad
        );
    }

    /* Re-scatter inp_k and explicitly ZERO trailing padded rows in BOTH inp_perm and d_out_perm! */
    const int total_pairs = BT * K_exp;
    k_moe_rescatter_inp<<<(total_pairs + 7) / 8, 256, 0, ctx->stream>>>(
        total_pairs, K_exp, ctx->d_inp_pad, inp_k, perm_slot_k, ctx->moe_inp_perm_tmp
    );
    k_moe_zero_pad_rows<<<E, 256, 0, ctx->stream>>>(E, ctx->d_inp_pad, off_k, cnt_k, ctx->moe_inp_perm_tmp);
    k_moe_zero_pad_rows<<<E, 256, 0, ctx->stream>>>(E, c.d_z, off_k, cnt_k, ctx->moe_d_out_perm_tmp);

    const size_t wc1_stride = (size_t)ctx->d_exp_gu * ctx->d_inp_pad;
    const size_t wc2_stride = (size_t)c.d_z * c.d_exp;
    for (int e = 0; e < E; ++e) {
        const int cnt_e = ctx->h_tk_moe_cnt[k][e];
        if (cnt_e <= 0) continue;
        const int cp = align16(cnt_e);
        const int oe = ctx->h_tk_moe_off[k][e];
        k_swiglu_fwd<<<(int)(((size_t)cp * c.d_exp + 255u) / 256u), 256, 0, ctx->stream>>>(
            cp, c.d_exp,
            gu_pre_perm_k + (size_t)oe * ctx->d_exp_gu,
            ctx->moe_h_perm_tmp + (size_t)oe * c.d_exp
        );
        if ((rc = linear_bwd_dw_dx(
                ctx, cp, c.d_z, c.d_exp,
                ctx->moe_d_out_perm_tmp + (size_t)oe * c.d_z,
                ctx->moe_h_perm_tmp + (size_t)oe * c.d_exp,
                ctx->params[OQV7_PARAM_W_C2].bf16 + (size_t)e * wc2_stride,
                ctx->params[OQV7_PARAM_W_C2].grad + (size_t)e * wc2_stride,
                ctx->params[OQV7_PARAM_B_C2].grad + (size_t)e * c.d_z,
                ctx->moe_d_h_perm_tmp + (size_t)oe * c.d_exp,
                0, prec)) != 0) return rc;
        k_swiglu_bwd<<<(int)(((size_t)cnt_e * c.d_exp + 255u) / 256u), 256, 0, ctx->stream>>>(
            cnt_e, c.d_exp,
            gu_pre_perm_k + (size_t)oe * ctx->d_exp_gu,
            ctx->moe_d_h_perm_tmp + (size_t)oe * c.d_exp,
            ctx->moe_d_gu_perm_tmp + (size_t)oe * ctx->d_exp_gu
        );
        if (cp > cnt_e) {
            OQ7_CUDA_CHECK(cudaMemsetAsync(
                ctx->moe_d_gu_perm_tmp + (size_t)(oe + cnt_e) * ctx->d_exp_gu,
                0, (size_t)(cp - cnt_e) * ctx->d_exp_gu * sizeof(__nv_bfloat16), ctx->stream
            ));
        }
        if ((rc = linear_bwd_dw_dx(
                ctx, cp, ctx->d_exp_gu, ctx->d_inp_pad,
                ctx->moe_d_gu_perm_tmp + (size_t)oe * ctx->d_exp_gu,
                ctx->moe_inp_perm_tmp + (size_t)oe * ctx->d_inp_pad,
                ctx->params[OQV7_PARAM_W_C1].bf16 + (size_t)e * wc1_stride,
                ctx->params[OQV7_PARAM_W_C1].grad + (size_t)e * wc1_stride,
                ctx->params[OQV7_PARAM_B_C1].grad + (size_t)e * ctx->d_exp_gu,
                ctx->moe_d_inp_perm_tmp + (size_t)oe * ctx->d_inp_pad,
                0, prec)) != 0) return rc;
    }

    #define OQ7_LAUNCH_SCAT_ADD(KK) \
        k_moe_scatter_add_dinp<KK><<<BT, 256, 0, ctx->stream>>>( \
            BT, ctx->d_inp, ctx->d_inp_pad, ctx->moe_d_inp_perm_tmp, perm_slot_k, d_inp_pad_tmp)
    switch (K_exp) {
        case 1: OQ7_LAUNCH_SCAT_ADD(1); break;
        case 2: OQ7_LAUNCH_SCAT_ADD(2); break;
        case 3: OQ7_LAUNCH_SCAT_ADD(3); break;
        case 4: OQ7_LAUNCH_SCAT_ADD(4); break;
        default: return -2;
    }
    #undef OQ7_LAUNCH_SCAT_ADD
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

} /* anonymous namespace */

/* ============================================================================
 * Public C API: Standalone Kernel Entry Points
 * ============================================================================ */

extern "C" int osai_quartz_v7_linear_fwd(
    OsaiQuartzV7Ctx* ctx,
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
            OSAI_QUARTZ_V7_PREC_FP8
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
            OSAI_QUARTZ_V7_PREC_BF16
        );
        if (rc != 0) return rc;
    }
    if (bias_f32) {
        const size_t total = (size_t)M * N;
        k_add_bias_bf16<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(
            static_cast<__nv_bfloat16*>(Y_bf16), bias_f32, M, N
        );
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_linear_bwd_dx(
    OsaiQuartzV7Ctx* ctx,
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
            OSAI_QUARTZ_V7_PREC_FP8
        );
        if (rc > 0) return rc;
    }
    if (rc == -42) {
        rc = launch_lt_matmul(
            ctx, K, M, N,
            W, K, CUBLAS_OP_N,
            dY, N, CUBLAS_OP_N,
            out_ptr, K,
            CUDA_R_16BF, CUDA_R_16BF,
            nullptr, nullptr,
            OSAI_QUARTZ_V7_PREC_BF16
        );
        if (rc != 0) return rc;
    }
    if (accum) {
        k_add_bf16_inplace<<<(int)((dx_n + 255u) / 256u), 256, 0, ctx->stream>>>(
            static_cast<__nv_bfloat16*>(dX_bf16), ctx->lin_tmp_bf16, dx_n
        );
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_linear_bwd_dw(
    OsaiQuartzV7Ctx* ctx,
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
            OSAI_QUARTZ_V7_PREC_FP8
        );
        if (rc > 0) return rc;
    }
    if (rc == -42) {
        rc = launch_lt_matmul(
            ctx, K, N, M,
            X, K, CUBLAS_OP_N,
            dY, N, CUBLAS_OP_T,
            ctx->lin_tmp_bf16, K,
            CUDA_R_16BF, CUDA_R_16BF,
            nullptr, nullptr,
            OSAI_QUARTZ_V7_PREC_BF16
        );
        if (rc != 0) return rc;
    }
    k_accum_bf16_to_f32<<<(int)((dw_n + 255u) / 256u), 256, 0, ctx->stream>>>(
        dW_f32, ctx->lin_tmp_bf16, dw_n
    );
    if (dBias_f32) {
        k_col_sum_bf16_to_f32<<<(N + 31) / 32, 256, 0, ctx->stream>>>(dY, dBias_f32, M, N);
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_echo_phrase_fwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int n_scales, int d_mem, int d_bind_pad,
    const void* e_bf16,
    const float* conv_w_f32,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    float* s_all_f32,
    void* bind_in_pad_bf16
) {
    if (!ctx || B <= 0 || T <= 0 || n_scales <= 0 || n_scales > kMaxEchoScales || d_mem <= 0 || d_bind_pad < 3 * d_mem) return -1;
    dim3 grid((unsigned int)((d_mem + 127) / 128), (unsigned int)B);
    if (n_scales == 4) {
        k_echo_phrase_fwd_fixed<4><<<grid, 128, 0, ctx->stream>>>(
            B, T, d_mem, d_bind_pad,
            static_cast<const __nv_bfloat16*>(e_bf16),
            conv_w_f32, logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<__nv_bfloat16*>(bind_in_pad_bf16)
        );
    } else {
        k_echo_phrase_fwd_dyn<<<grid, 128, 0, ctx->stream>>>(
            B, T, n_scales, d_mem, d_bind_pad,
            static_cast<const __nv_bfloat16*>(e_bf16),
            conv_w_f32, logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<__nv_bfloat16*>(bind_in_pad_bf16)
        );
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_echo_phrase_bwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int n_scales, int d_mem, int d_bind_pad,
    const void* e_bf16,
    const float* conv_w_f32,
    const float* logit_lambda_f32,
    const float* scale_mix_f32,
    const float* s_all_f32,
    const void* d_bind_in_pad_bf16,
    const void* d_u_res_bf16,
    float* d_e_f32,
    float* d_conv_w_f32,
    float* d_logit_lambda_f32,
    float* d_scale_mix_f32
) {
    if (!ctx || B <= 0 || T <= 0 || n_scales <= 0 || n_scales > kMaxEchoScales || d_mem <= 0 || d_bind_pad < 3 * d_mem) return -1;
    dim3 grid((unsigned int)((d_mem + 127) / 128), (unsigned int)B);
    if (n_scales == 4) {
        k_echo_phrase_bwd_fixed<4><<<grid, 128, 0, ctx->stream>>>(
            B, T, d_mem, d_bind_pad,
            static_cast<const __nv_bfloat16*>(e_bf16),
            conv_w_f32, logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<const __nv_bfloat16*>(d_bind_in_pad_bf16),
            static_cast<const __nv_bfloat16*>(d_u_res_bf16),
            d_e_f32, d_conv_w_f32, d_logit_lambda_f32, d_scale_mix_f32
        );
    } else {
        k_echo_phrase_bwd_dyn<<<grid, 128, 0, ctx->stream>>>(
            B, T, n_scales, d_mem, d_bind_pad,
            static_cast<const __nv_bfloat16*>(e_bf16),
            conv_w_f32, logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<const __nv_bfloat16*>(d_bind_in_pad_bf16),
            static_cast<const __nv_bfloat16*>(d_u_res_bf16),
            d_e_f32, d_conv_w_f32, d_logit_lambda_f32, d_scale_mix_f32
        );
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_rope_half(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int H_ep, int d_h,
    void* x_bf16,
    int inverse
) {
    if (!ctx || B <= 0 || T <= 0 || H_ep <= 0 || d_h <= 0 || (d_h & 1) != 0 || d_h > 128) return -1;
    if (d_h != ctx->d_k_h_ep) return -2;
    const int half = d_h >> 1;
    const int threads = (half <= 32) ? 32 : 64;
    dim3 grid((unsigned int)(B * T), (unsigned int)H_ep);
    k_rope_half_bf16<<<grid, threads, 0, ctx->stream>>>(
        B, T, H_ep, d_h, ctx->rope_inv_freq, static_cast<__nv_bfloat16*>(x_bf16), inverse
    );
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_build_landmarks_fwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int C, int H_ep, int d_k_h, int d_v_h,
    const void* k_raw_bf16,
    const void* v_bf16,
    void* land_k_rot_bf16,
    void* land_v_bf16
) {
    if (!ctx || B <= 0 || T <= 0 || C <= 0 || H_ep <= 0 || d_k_h <= 0 || d_v_h <= 0) return -1;
    const int n_chunks = T / C;
    if (n_chunks <= 0) return 0;
    if (!land_k_rot_bf16 || !land_v_bf16) return -2;
    dim3 grid((unsigned int)n_chunks, (unsigned int)H_ep, (unsigned int)B);
    k_build_landmarks_fwd<<<grid, 128, 0, ctx->stream>>>(
        B, T, n_chunks, C, H_ep, d_k_h, d_v_h, ctx->rope_inv_freq,
        static_cast<const __nv_bfloat16*>(k_raw_bf16),
        static_cast<const __nv_bfloat16*>(v_bf16),
        static_cast<__nv_bfloat16*>(land_k_rot_bf16),
        static_cast<__nv_bfloat16*>(land_v_bf16)
    );
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_subquad_episodic_fwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    int W, int C, int m_ep, int ep_mode,
    const void* q_rot_bf16,
    const void* k_rot_bf16,
    const void* v_bf16,
    const void* land_k_rot_bf16,
    const void* land_v_bf16,
    const float* log_decay_f32,
    const float* b_null_f32,
    void* out_r_bf16,
    float* lse_or_z_f32,
    int32_t* top_land_idx_i32
) {
    if (!ctx || B <= 0 || T <= 0 || H_ep <= 0 || d_k_h <= 0 || d_v_h <= 0 || W <= 0 || C <= 0) return -1;
    if (m_ep < 0 || m_ep > kMaxLandTopM) return -2;
    if (ep_mode != OSAI_QUARTZ_V7_EP_NULL_SOFTMAX && ep_mode != OSAI_QUARTZ_V7_EP_RELU2) return -3;
    const int n_chunks = T / C;
    dim3 grid((unsigned int)((T + 7) / 8), (unsigned int)H_ep, (unsigned int)B);
    const bool use_fast = (d_k_h <= 64 && d_v_h <= 64 && W <= 64 && n_chunks <= 64 && m_ep <= 16);
    if (use_fast) {
        if (ep_mode == OSAI_QUARTZ_V7_EP_NULL_SOFTMAX) {
            k_subquad_episodic_fwd_d64<0><<<grid, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32,
                static_cast<__nv_bfloat16*>(out_r_bf16), lse_or_z_f32, top_land_idx_i32
            );
        } else {
            k_subquad_episodic_fwd_d64<1><<<grid, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32,
                static_cast<__nv_bfloat16*>(out_r_bf16), lse_or_z_f32, top_land_idx_i32
            );
        }
    } else {
        if (ep_mode == OSAI_QUARTZ_V7_EP_NULL_SOFTMAX) {
            k_subquad_episodic_fwd_generic<0><<<grid, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32,
                static_cast<__nv_bfloat16*>(out_r_bf16), lse_or_z_f32, top_land_idx_i32
            );
        } else {
            k_subquad_episodic_fwd_generic<1><<<grid, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32,
                static_cast<__nv_bfloat16*>(out_r_bf16), lse_or_z_f32, top_land_idx_i32
            );
        }
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_subquad_episodic_bwd(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int H_ep, int d_k_h, int d_v_h,
    int W, int C, int m_ep, int ep_mode,
    const void* q_rot_bf16,
    const void* k_rot_bf16,
    const void* v_bf16,
    const void* land_k_rot_bf16,
    const void* land_v_bf16,
    const float* log_decay_f32,
    const float* b_null_f32,
    const void* out_r_bf16,
    const float* lse_or_z_f32,
    const int32_t* top_land_idx_i32,
    const void* d_out_r_bf16,
    void* d_q_rot_bf16,
    float* d_k_rot_f32,
    float* d_v_f32,
    float* d_land_k_rot_f32,
    float* d_land_v_f32,
    float* d_log_decay_f32,
    float* d_b_null_f32
) {
    if (!ctx || B <= 0 || T <= 0 || H_ep <= 0 || d_k_h <= 0 || d_v_h <= 0 || W <= 0 || C <= 0) return -1;
    if (m_ep < 0 || m_ep > kMaxLandTopM) return -2;
    if (ep_mode != OSAI_QUARTZ_V7_EP_NULL_SOFTMAX && ep_mode != OSAI_QUARTZ_V7_EP_RELU2) return -3;
    const int n_chunks = T / C;
    dim3 grid8((unsigned int)((T + 7) / 8), (unsigned int)H_ep, (unsigned int)B);

    k_episodic_bwd_prep_D<<<grid8, 256, 0, ctx->stream>>>(
        B, T, H_ep, d_v_h,
        static_cast<const __nv_bfloat16*>(out_r_bf16),
        static_cast<const __nv_bfloat16*>(d_out_r_bf16),
        ctx->ep_D_tmp
    );

    if (d_k_h <= 64 && d_v_h <= 64 && W <= 64) {
        if (ep_mode == OSAI_QUARTZ_V7_EP_NULL_SOFTMAX) {
            k_subquad_episodic_bwd_dq_land_d64<0><<<grid8, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32, lse_or_z_f32, ctx->ep_D_tmp, top_land_idx_i32,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                static_cast<__nv_bfloat16*>(d_q_rot_bf16),
                d_land_k_rot_f32, d_land_v_f32, d_log_decay_f32, d_b_null_f32
            );
            k_subquad_episodic_bwd_dkv_win_d64<0><<<grid8, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                log_decay_f32, b_null_f32, lse_or_z_f32, ctx->ep_D_tmp,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                d_k_rot_f32, d_v_f32
            );
        } else {
            k_subquad_episodic_bwd_dq_land_d64<1><<<grid8, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32, lse_or_z_f32, ctx->ep_D_tmp, top_land_idx_i32,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                static_cast<__nv_bfloat16*>(d_q_rot_bf16),
                d_land_k_rot_f32, d_land_v_f32, d_log_decay_f32, d_b_null_f32
            );
            k_subquad_episodic_bwd_dkv_win_d64<1><<<grid8, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                log_decay_f32, b_null_f32, lse_or_z_f32, ctx->ep_D_tmp,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                d_k_rot_f32, d_v_f32
            );
        }
    } else {
        if (ep_mode == OSAI_QUARTZ_V7_EP_NULL_SOFTMAX) {
            k_subquad_episodic_bwd_generic<0><<<grid8, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32, lse_or_z_f32, ctx->ep_D_tmp, top_land_idx_i32,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                static_cast<__nv_bfloat16*>(d_q_rot_bf16),
                d_k_rot_f32, d_v_f32, d_land_k_rot_f32, d_land_v_f32, d_log_decay_f32, d_b_null_f32
            );
        } else {
            k_subquad_episodic_bwd_generic<1><<<grid8, 256, 0, ctx->stream>>>(
                B, T, H_ep, d_k_h, d_v_h, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32, lse_or_z_f32, ctx->ep_D_tmp, top_land_idx_i32,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                static_cast<__nv_bfloat16*>(d_q_rot_bf16),
                d_k_rot_f32, d_v_f32, d_land_k_rot_f32, d_land_v_f32, d_log_decay_f32, d_b_null_f32
            );
        }
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_finalize_tape_grads(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int C, int H_ep, int d_k_h, int d_v_h,
    const float* d_k_rot_f32,
    const float* d_v_f32,
    const float* d_land_k_rot_f32,
    const float* d_land_v_f32,
    void* d_k_raw_bf16,
    void* d_v_bf16
) {
    if (!ctx || B <= 0 || T <= 0 || C <= 0 || H_ep <= 0 || d_k_h <= 0 || d_v_h <= 0) return -1;
    const int n_chunks = T / C;
    const int d_v = H_ep * d_v_h;
    dim3 gk((unsigned int)T, (unsigned int)H_ep, (unsigned int)B);
    k_finalize_tape_k_bwd<<<gk, 128, 0, ctx->stream>>>(
        B, T, n_chunks, C, H_ep, d_k_h, ctx->rope_inv_freq,
        d_k_rot_f32, n_chunks > 0 ? d_land_k_rot_f32 : nullptr,
        static_cast<__nv_bfloat16*>(d_k_raw_bf16)
    );
    const size_t nv = (size_t)B * T * d_v;
    k_finalize_tape_v_bwd<<<(int)((nv + 255u) / 256u), 256, 0, ctx->stream>>>(
        B, T, n_chunks, C, d_v,
        d_v_f32, n_chunks > 0 ? d_land_v_f32 : nullptr,
        static_cast<__nv_bfloat16*>(d_v_bf16)
    );
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

namespace {
int finalize_tape_grads_accum(
    OsaiQuartzV7Ctx* ctx,
    int B, int T, int C, int H_ep, int d_k_h, int d_v_h,
    const float* d_k_rot_f32,
    const float* d_v_f32,
    const float* d_land_k_rot_f32,
    const float* d_land_v_f32,
    float* d_k_raw_carry_f32,
    float* d_v_carry_f32,
    __nv_bfloat16* d_k_raw_bf16,
    __nv_bfloat16* d_v_bf16
) {
    const int n_chunks = T / C;
    const int d_v = H_ep * d_v_h;
    dim3 gk((unsigned int)T, (unsigned int)H_ep, (unsigned int)B);
    k_finalize_tape_k_bwd_accum<<<gk, 128, 0, ctx->stream>>>(
        B, T, n_chunks, C, H_ep, d_k_h, ctx->rope_inv_freq,
        d_k_rot_f32, n_chunks > 0 ? d_land_k_rot_f32 : nullptr,
        d_k_raw_carry_f32, d_k_raw_bf16
    );
    const size_t nv = (size_t)B * T * d_v;
    k_finalize_tape_v_bwd_accum<<<(int)((nv + 255u) / 256u), 256, 0, ctx->stream>>>(
        B, T, n_chunks, C, d_v,
        d_v_f32, n_chunks > 0 ? d_land_v_f32 : nullptr,
        d_v_carry_f32, d_v_bf16
    );
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}
} /* anonymous namespace */

extern "C" int osai_quartz_v7_ltm_sparse_fwd(
    OsaiQuartzV7Ctx* ctx,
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
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_ltm_sparse_bwd(
    OsaiQuartzV7Ctx* ctx,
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
    float* d_v_mem_f32,
    int32_t* row_touched_i32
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
        d_k1_f32, d_k2_f32, d_v_mem_f32, row_touched_i32
    );
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * Public C API: Context Lifecycle, Training & Streaming FSM Inference
 * ============================================================================ */

extern "C" OsaiQuartzV7Ctx* osai_quartz_v7_create(const OsaiQuartzV7Config* cfg, int* out_err) {
    if (out_err) *out_err = 0;
    if (!cfg) { if (out_err) *out_err = -1; return nullptr; }
    if (cfg->vocab_size <= 0 || cfg->d_mem <= 0 || cfg->n_scales <= 0 || cfg->n_scales > kMaxEchoScales ||
        cfg->d_k <= 0 || cfg->d_v <= 0 || cfg->d_lt <= 0 || cfg->d_z <= 0 ||
        cfg->d_exp <= 0 || cfg->d_shared < 0 ||
        cfg->n_experts <= 0 || cfg->n_experts > OSAI_QUARTZ_V7_MAX_EXPERTS ||
        cfg->top_k_exp <= 0 || cfg->top_k_exp > OSAI_QUARTZ_V7_MAX_TOP_K || cfg->top_k_exp > cfg->n_experts ||
        cfg->d_phase < 2 || cfg->h_ep <= 0 || cfg->h_lt <= 0 ||
        cfg->ltm_grid <= 0 || cfg->ltm_top_m <= 0 || cfg->ltm_top_m > 16 ||
        cfg->k_max <= 0 || cfg->k_max > 32 || cfg->k_bind < 0 || cfg->k_bind >= cfg->k_max ||
        !(cfg->k_bind2 == 0 || (cfg->k_bind > 0 && cfg->k_bind < cfg->k_bind2 && cfg->k_bind2 < cfg->k_max)) ||
        cfg->window_size <= 0 || cfg->landmark_stride <= 0 ||
        cfg->landmark_top_m < 0 || cfg->landmark_top_m > kMaxLandTopM ||
        cfg->max_batch <= 0 || cfg->max_seq_len <= 0 ||
        (cfg->ep_mode != OSAI_QUARTZ_V7_EP_NULL_SOFTMAX && cfg->ep_mode != OSAI_QUARTZ_V7_EP_RELU2)) {
        if (out_err) *out_err = -2;
        return nullptr;
    }
    if ((cfg->d_k % cfg->h_ep) != 0 || (cfg->d_v % cfg->h_ep) != 0) {
        if (out_err) *out_err = -3;
        return nullptr;
    }
    if ((cfg->d_k % (2 * cfg->h_lt)) != 0 || (cfg->d_lt % cfg->h_lt) != 0) {
        if (out_err) *out_err = -4;
        return nullptr;
    }
    const int d_k_h = cfg->d_k / cfg->h_ep;
    if ((d_k_h & 1) != 0 || d_k_h > 128) {
        if (out_err) *out_err = -5;
        return nullptr;
    }

    OsaiQuartzV7Ctx* ctx = new OsaiQuartzV7Ctx();
    ctx->cfg = *cfg;
    if (ctx->cfg.k_ref_phase <= 0) ctx->cfg.k_ref_phase = 8;
    ctx->d_k_h_ep = d_k_h;
    ctx->d_v_h_ep = cfg->d_v / cfg->h_ep;
    ctx->d_pk_h = cfg->d_k / (2 * cfg->h_lt);
    ctx->d_v_lt = cfg->d_lt / cfg->h_lt;
    ctx->d_bind_in = 3 * cfg->d_mem;
    ctx->d_bind_pad = align16(ctx->d_bind_in);
    ctx->d_q_in = cfg->d_z + cfg->d_phase;
    ctx->d_q_in_pad = align16(ctx->d_q_in);
    /* Decoupled Memory Assimilation: lean cognitive input d_ode_in = d_z + d_phase (272 vs 592 in v0.6!). */
    ctx->d_inp = ctx->d_q_in;
    ctx->d_inp_pad = ctx->d_q_in_pad;
    ctx->d_exp_gu = 2 * cfg->d_exp;
    ctx->d_sh_gu = 2 * cfg->d_shared;
    ctx->cand_w = cfg->ltm_cand_w > 0 ? cfg->ltm_cand_w : (cfg->ltm_top_m >= 8 ? cfg->ltm_top_m : 4);
    if (ctx->cand_w > cfg->ltm_grid) ctx->cand_w = cfg->ltm_grid;
    if (ctx->cand_w > 16) ctx->cand_w = 16;
    ctx->max_chunks = cfg->max_seq_len / cfg->landmark_stride;
    ctx->ltm_rows = cfg->h_lt * cfg->ltm_grid * cfg->ltm_grid;
    ctx->max_bt = cfg->max_batch * cfg->max_seq_len;
    ctx->moe_cap = ctx->max_bt * cfg->top_k_exp + 16 * cfg->n_experts;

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
        const int half = ctx->d_k_h_ep >> 1;
        if ((rc = ctx->alloc(ctx->rope_inv_freq, half)) != 0) goto fail;
        float host_freq[64]{};
        for (int j = 0; j < half; ++j) {
            host_freq[j] = (float)std::pow(10000.0, -2.0 * (double)j / (double)ctx->d_k_h_ep);
        }
        cudaError_t fe = cudaMemcpyAsync(ctx->rope_inv_freq, host_freq, (size_t)half * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
        if (fe != cudaSuccess) { rc = (int)fe; goto fail; }
    }

    if ((rc = ctx->alloc(ctx->ltm_row_touched, (size_t)ctx->ltm_rows)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->ltm_row_step, (size_t)ctx->ltm_rows)) != 0) goto fail;

    if ((rc = ctx->alloc(ctx->expert_bias, (size_t)cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->expert_load, (size_t)cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->expert_load_tick, (size_t)cfg->k_max * cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->tk_moe_cnt, (size_t)cfg->k_max * cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->tk_moe_off, (size_t)cfg->k_max * (cfg->n_experts + 1))) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->moe_write_pos, (size_t)cfg->n_experts)) != 0) goto fail;
    if ((ce = cudaHostAlloc((void**)&ctx->h_moe_cnt_pin, (size_t)cfg->n_experts * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess) { rc = (int)ce; goto fail; }
    if ((ce = cudaHostAlloc((void**)&ctx->h_moe_off_pin, (size_t)(cfg->n_experts + 1) * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess) { rc = (int)ce; goto fail; }
    if ((ce = cudaHostAlloc((void**)&ctx->h_inf_moe_idx_pin, (size_t)cfg->top_k_exp * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess) { rc = (int)ce; goto fail; }

    /* Size FP8 scratch and BF16 linear temp across all GEMM shapes (including MoE padded experts!) */
    {
        size_t max_mat = (size_t)ctx->max_bt * (size_t)cfg->vocab_size;
        auto bump = [&](size_t s) { if (s > max_mat) max_mat = s; };
        bump((size_t)ctx->max_bt * (size_t)ctx->d_bind_pad);
        bump((size_t)ctx->max_bt * (size_t)ctx->d_q_in_pad);
        bump((size_t)ctx->max_bt * (size_t)ctx->d_inp_pad);
        bump((size_t)ctx->max_bt * (size_t)ctx->d_sh_gu);
        bump((size_t)ctx->max_bt * (size_t)cfg->d_shared);
        bump((size_t)ctx->moe_cap * (size_t)ctx->d_inp_pad);
        bump((size_t)ctx->moe_cap * (size_t)ctx->d_exp_gu);
        bump((size_t)ctx->moe_cap * (size_t)cfg->d_exp);
        bump((size_t)ctx->moe_cap * (size_t)cfg->d_z);
        bump((size_t)cfg->vocab_size * (size_t)cfg->d_z);
        bump((size_t)ctx->d_exp_gu * (size_t)ctx->d_inp_pad);
        bump((size_t)cfg->d_z * (size_t)cfg->d_exp);
        bump((size_t)ctx->d_sh_gu * (size_t)ctx->d_inp_pad);
        bump((size_t)cfg->d_z * (size_t)cfg->d_shared);
        bump((size_t)cfg->d_z * (size_t)ctx->d_inp_pad);
        bump((size_t)cfg->d_z * (size_t)cfg->d_v);
        bump((size_t)cfg->d_z * (size_t)cfg->d_lt);
        bump((size_t)cfg->d_z * (size_t)ctx->d_q_in_pad);
        bump((size_t)cfg->d_mem * (size_t)ctx->d_bind_pad);
        bump((size_t)cfg->d_k * (size_t)ctx->d_q_in_pad);
        ctx->fp8_scratch_bytes = max_mat;
        if ((rc = ctx->alloc(ctx->fp8_a, max_mat)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_b, max_mat)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_a_tr, max_mat)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_b_tr, max_mat)) != 0) goto fail;

        size_t max_out = (size_t)cfg->vocab_size * (size_t)cfg->d_z;
        auto bump_o = [&](size_t s) { if (s > max_out) max_out = s; };
        bump_o((size_t)cfg->d_mem * (size_t)ctx->d_bind_pad);
        bump_o((size_t)cfg->d_k * (size_t)cfg->d_mem);
        bump_o((size_t)cfg->d_v * (size_t)cfg->d_mem);
        bump_o((size_t)cfg->d_z * (size_t)cfg->d_mem);
        bump_o((size_t)cfg->d_k * (size_t)cfg->d_z);
        bump_o((size_t)cfg->d_v * (size_t)cfg->d_z);
        bump_o((size_t)cfg->d_z * (size_t)cfg->d_v);
        bump_o((size_t)cfg->d_z * (size_t)cfg->d_lt);
        bump_o((size_t)cfg->d_z * (size_t)ctx->d_q_in_pad);
        bump_o((size_t)cfg->d_k * (size_t)ctx->d_q_in_pad);
        bump_o((size_t)ctx->d_exp_gu * (size_t)ctx->d_inp_pad);
        bump_o((size_t)cfg->d_z * (size_t)cfg->d_exp);
        bump_o((size_t)ctx->d_sh_gu * (size_t)ctx->d_inp_pad);
        bump_o((size_t)cfg->d_z * (size_t)cfg->d_shared);
        bump_o((size_t)cfg->d_z * (size_t)ctx->d_inp_pad);
        bump_o((size_t)ctx->max_bt * (size_t)ctx->d_bind_pad);
        bump_o((size_t)ctx->max_bt * (size_t)ctx->d_q_in_pad);
        bump_o((size_t)ctx->max_bt * (size_t)ctx->d_inp_pad);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_shared);
        bump_o((size_t)ctx->moe_cap * (size_t)ctx->d_inp_pad);
        bump_o((size_t)ctx->moe_cap * (size_t)cfg->d_exp);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_mem);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_k);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_v);
        bump_o((size_t)ctx->max_bt * (size_t)cfg->d_lt);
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

    /* Parameters (32 tensors, decoupled d_lt!) */
    if ((rc = ctx->alloc_param(OQV7_PARAM_EMBED, cfg->vocab_size, cfg->d_mem, cfg->d_mem, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_CONV_W, 4, cfg->d_mem, cfg->d_mem, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LOGIT_LAMBDA, 1, cfg->n_scales, cfg->n_scales, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_SCALE_MIX, cfg->n_scales, cfg->d_mem, cfg->d_mem, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_BIND, cfg->d_mem, ctx->d_bind_in, ctx->d_bind_pad, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_BIND, 1, cfg->d_mem, cfg->d_mem, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_K0, cfg->d_k, cfg->d_mem, cfg->d_mem, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_V0, cfg->d_v, cfg->d_mem, cfg->d_mem, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_SEED, cfg->d_z, cfg->d_mem, cfg->d_mem, true, true)) != 0) goto fail;
    if (cfg->k_bind > 0) {
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_K1, cfg->d_k, cfg->d_z, cfg->d_z, true, true)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_V1, cfg->d_v, cfg->d_z, cfg->d_z, true, true)) != 0) goto fail;
    }
    if (cfg->k_bind2 > 0) {
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_K2, cfg->d_k, cfg->d_z, cfg->d_z, true, true)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_V2, cfg->d_v, cfg->d_z, cfg->d_z, true, true)) != 0) goto fail;
    }
    if ((rc = ctx->alloc_param(OQV7_PARAM_LOG_DECAY, 1, cfg->h_ep, cfg->h_ep, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_NULL, 1, cfg->h_ep, cfg->h_ep, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LTM_K1, cfg->h_lt * cfg->ltm_grid, ctx->d_pk_h, ctx->d_pk_h, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LTM_K2, cfg->h_lt * cfg->ltm_grid, ctx->d_pk_h, ctx->d_pk_h, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LTM_VMEM, ctx->ltm_rows, ctx->d_v_lt, ctx->d_v_lt, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_QEP, cfg->d_k, ctx->d_q_in, ctx->d_q_in_pad, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_QLT, cfg->d_k, ctx->d_q_in, ctx->d_q_in_pad, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_E, 1, ctx->d_q_in, ctx->d_q_in, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_E, 1, 1, 1, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_EP_OUT, cfg->d_z, cfg->d_v, cfg->d_v, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_LT_OUT, cfg->d_z, cfg->d_lt, cfg->d_lt, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_GMEM, cfg->d_z, ctx->d_q_in, ctx->d_q_in_pad, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_GMEM, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_ROUTER, cfg->n_experts, ctx->d_inp, ctx->d_inp_pad, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_ROUTER, 1, cfg->n_experts, cfg->n_experts, false, false)) != 0) goto fail;
    if (cfg->d_shared > 0) {
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_SH1, ctx->d_sh_gu, ctx->d_inp, ctx->d_inp_pad, true, true)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_B_SH1, 1, ctx->d_sh_gu, ctx->d_sh_gu, false, false)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_SH2, cfg->d_z, cfg->d_shared, cfg->d_shared, true, true)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_B_SH2, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    }
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_C1, cfg->n_experts * ctx->d_exp_gu, ctx->d_inp, ctx->d_inp_pad, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_C1, 1, cfg->n_experts * ctx->d_exp_gu, cfg->n_experts * ctx->d_exp_gu, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_C2, cfg->n_experts * cfg->d_z, cfg->d_exp, cfg->d_exp, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_C2, 1, cfg->n_experts * cfg->d_z, cfg->n_experts * cfg->d_z, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_G, cfg->d_z, ctx->d_inp, ctx->d_inp_pad, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_G, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_POP, 1, ctx->d_q_in, ctx->d_q_in, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LOG_GAMMA, 1, 1, 1, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_POP, 1, 1, 1, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_OUT_GAIN, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    if (!cfg->tie_embed) {
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_OUT, cfg->vocab_size, cfg->d_z, cfg->d_z, true, true)) != 0) goto fail;
    }
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_OUT, 1, cfg->vocab_size, cfg->vocab_size, false, false)) != 0) goto fail;

    /* Batch & Metrics */
    if ((rc = ctx->alloc(ctx->d_inputs, ctx->max_bt)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_targets, ctx->max_bt)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_metrics, 11)) != 0) goto fail;

    /* EchoBinder + 2-Stage Tape + Landmarks */
    {
        const size_t land_bc = (size_t)cfg->max_batch * (size_t)ctx->max_chunks;
        if ((rc = ctx->alloc(ctx->e_bf16, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->s_all_f32, (size_t)ctx->max_bt * cfg->n_scales * cfg->d_mem)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->bind_in_pad_bf16, (size_t)ctx->max_bt * ctx->d_bind_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->u_pre_bf16, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->u_bf16, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tape_k_raw_bf16, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tape_k0_bf16, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tape_v0_bf16, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
        if (land_bc > 0) {
            if ((rc = ctx->alloc(ctx->land_k0_bf16, land_bc * cfg->d_k)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->land_v0_bf16, land_bc * cfg->d_v)) != 0) goto fail;
        }
        if (cfg->k_bind > 0) {
            if ((rc = ctx->alloc(ctx->tape_k1_bf16, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tape_v1_bf16, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
            if (land_bc > 0) {
                if ((rc = ctx->alloc(ctx->land_k1_bf16, land_bc * cfg->d_k)) != 0) goto fail;
                if ((rc = ctx->alloc(ctx->land_v1_bf16, land_bc * cfg->d_v)) != 0) goto fail;
            }
        }
        if (cfg->k_bind2 > 0) {
            if ((rc = ctx->alloc(ctx->tape_k2_bf16, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tape_v2_bf16, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
            if (land_bc > 0) {
                if ((rc = ctx->alloc(ctx->land_k2_bf16, land_bc * cfg->d_k)) != 0) goto fail;
                if ((rc = ctx->alloc(ctx->land_v2_bf16, land_bc * cfg->d_v)) != 0) goto fail;
            }
        }
        if ((rc = ctx->alloc(ctx->z0_bf16, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
    }

    /* Per-tick saved activations */
    {
        const size_t kbt = (size_t)cfg->k_max * (size_t)ctx->max_bt;
        const size_t kbt_h_m = kbt * (size_t)cfg->h_lt * (size_t)cfg->ltm_top_m;
        const size_t kbt_ep_m = kbt * (size_t)cfg->h_ep * (size_t)cfg->landmark_top_m;
        if ((rc = ctx->alloc(ctx->tk_z_in, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_z_hat, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_inv_rms_z, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_q_in_pad, kbt * ctx->d_q_in_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_q_ep, kbt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ep_stat, kbt * cfg->h_ep)) != 0) goto fail;
        if (kbt_ep_m > 0) {
            if ((rc = ctx->alloc(ctx->tk_ep_land_idx, kbt_ep_m)) != 0) goto fail;
        }
        if ((rc = ctx->alloc(ctx->tk_r_ep, kbt * cfg->d_v)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_effort, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_q_lt, kbt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ltm_slot, kbt_h_m)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ltm_i, kbt_h_m)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ltm_j, kbt_h_m)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ltm_w, kbt_h_m)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_r_lt_raw, kbt * cfg->d_lt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ep_proj, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_lt_proj, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_g_mem, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_z_mem, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_z_mem_hat, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_inv_rms_zmem, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_inp_pad, kbt * ctx->d_inp_pad)) != 0) goto fail;
        if (cfg->d_shared > 0) {
            if ((rc = ctx->alloc(ctx->tk_sh_gu_pre, kbt * ctx->d_sh_gu)) != 0) goto fail;
        }
        if ((rc = ctx->alloc(ctx->tk_moe_gu_pre, (size_t)cfg->k_max * ctx->moe_cap * ctx->d_exp_gu)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_moe_out_perm, (size_t)cfg->k_max * ctx->moe_cap * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_moe_top_idx, kbt * cfg->top_k_exp)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_moe_perm_slot, kbt * cfg->top_k_exp)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_moe_top_sig, kbt * cfg->top_k_exp)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_moe_top_w, kbt * cfg->top_k_exp)) != 0) goto fail;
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
        if ((rc = ctx->alloc(ctx->tk_p_ce, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_z_out_hat, kbt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_inv_rms_out, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_ce, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_lse_out, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_pred, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_d_effort_loss, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_d_h, kbt)) != 0) goto fail;
    }

    /* Shared scratch */
    {
        const size_t land_bc = (size_t)cfg->max_batch * (size_t)ctx->max_chunks;
        if ((rc = ctx->alloc(ctx->out_h_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->logits_tmp, (size_t)ctx->max_bt * cfg->vocab_size)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_inp_perm_tmp, (size_t)ctx->moe_cap * ctx->d_inp_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_h_perm_tmp, (size_t)ctx->moe_cap * cfg->d_exp)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_d_out_perm_tmp, (size_t)ctx->moe_cap * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_d_h_perm_tmp, (size_t)ctx->moe_cap * cfg->d_exp)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_d_gu_perm_tmp, (size_t)ctx->moe_cap * ctx->d_exp_gu)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_d_inp_perm_tmp, (size_t)ctx->moe_cap * ctx->d_inp_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_d_r_logit_sel_tmp, (size_t)ctx->max_bt * cfg->top_k_exp)) != 0) goto fail;
        if (cfg->d_shared > 0) {
            if ((rc = ctx->alloc(ctx->sh_h_tmp, (size_t)ctx->max_bt * cfg->d_shared)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->cand_sh_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->d_sh_h_tmp, (size_t)ctx->max_bt * cfg->d_shared)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->d_sh_gu_pre_tmp, (size_t)ctx->max_bt * ctx->d_sh_gu)) != 0) goto fail;
        }
        if ((rc = ctx->alloc(ctx->cand_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->gate_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->ep_D_tmp, (size_t)ctx->max_bt * cfg->h_ep)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_tape_k_f32, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_tape_v_f32, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_tape_k_raw_carry_f32, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_tape_v_carry_f32, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
        if (land_bc > 0) {
            if ((rc = ctx->alloc(ctx->d_land_k_f32, land_bc * cfg->d_k)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->d_land_v_f32, land_bc * cfg->d_v)) != 0) goto fail;
        }
        if ((rc = ctx->alloc(ctx->d_tape_k_bf16, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_tape_v_bf16, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_z_carry, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_z_in_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_zhat_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_z_out_hat_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_out_h_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_cand_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_gate_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_inp_pad_tmp, (size_t)ctx->max_bt * ctx->d_inp_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_q_in_pad_tmp, (size_t)ctx->max_bt * ctx->d_q_in_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_z_mem_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_g_mem_pre_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_ep_proj_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_lt_proj_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_rep_tmp, (size_t)ctx->max_bt * cfg->d_v)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_rlt_raw_tmp, (size_t)ctx->max_bt * cfg->d_lt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_qep_tmp, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_qlt_tmp, (size_t)ctx->max_bt * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_u_tmp, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_u_pre_tmp, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_bind_in_pad_tmp, (size_t)ctx->max_bt * ctx->d_bind_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_e_f32, (size_t)ctx->max_bt * cfg->d_mem)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_effort_scaled_tmp, (size_t)ctx->max_bt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_h_scaled_tmp, (size_t)ctx->max_bt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_settle_tmp, (size_t)ctx->max_bt)) != 0) goto fail;
    }

    /* Streaming 1-token FSM state: O(W) ring buffer + O(T/C) finalized landmarks */
    if ((rc = ctx->alloc(ctx->inf_tok, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_e, cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_e_hist, (size_t)3 * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_echo_state, (size_t)cfg->n_scales * cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_bind_in_pad, ctx->d_bind_pad)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_u_pre, cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_u, cfg->d_mem)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_win_k0, (size_t)cfg->window_size * cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_win_v0, (size_t)cfg->window_size * cfg->d_v)) != 0) goto fail;
    if (ctx->max_chunks > 0) {
        if ((rc = ctx->alloc(ctx->inf_land_k0, (size_t)ctx->max_chunks * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->inf_land_v0, (size_t)ctx->max_chunks * cfg->d_v)) != 0) goto fail;
    }
    if ((rc = ctx->alloc(ctx->inf_k_raw_cur, cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_v_cur, cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_land_acc_k0, cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_land_acc_v0, cfg->d_v)) != 0) goto fail;
    if (cfg->k_bind > 0) {
        if ((rc = ctx->alloc(ctx->inf_win_k1, (size_t)cfg->window_size * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->inf_win_v1, (size_t)cfg->window_size * cfg->d_v)) != 0) goto fail;
        if (ctx->max_chunks > 0) {
            if ((rc = ctx->alloc(ctx->inf_land_k1, (size_t)ctx->max_chunks * cfg->d_k)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->inf_land_v1, (size_t)ctx->max_chunks * cfg->d_v)) != 0) goto fail;
        }
        if ((rc = ctx->alloc(ctx->inf_land_acc_k1, cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->inf_land_acc_v1, cfg->d_v)) != 0) goto fail;
    }
    if (cfg->k_bind2 > 0) {
        if ((rc = ctx->alloc(ctx->inf_win_k2, (size_t)cfg->window_size * cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->inf_win_v2, (size_t)cfg->window_size * cfg->d_v)) != 0) goto fail;
        if (ctx->max_chunks > 0) {
            if ((rc = ctx->alloc(ctx->inf_land_k2, (size_t)ctx->max_chunks * cfg->d_k)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->inf_land_v2, (size_t)ctx->max_chunks * cfg->d_v)) != 0) goto fail;
        }
        if ((rc = ctx->alloc(ctx->inf_land_acc_k2, cfg->d_k)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->inf_land_acc_v2, cfg->d_v)) != 0) goto fail;
    }
    if ((rc = ctx->alloc(ctx->inf_z_cur, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_nxt, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_hat, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_inv_rms, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_q_in_pad, ctx->d_q_in_pad)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_q_ep, cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_r_ep, cfg->d_v)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_effort, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_q_lt, cfg->d_k)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ltm_slot, (size_t)cfg->h_lt * cfg->ltm_top_m)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ltm_i, (size_t)cfg->h_lt * cfg->ltm_top_m)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ltm_j, (size_t)cfg->h_lt * cfg->ltm_top_m)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ltm_w, (size_t)cfg->h_lt * cfg->ltm_top_m)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_r_lt_raw, cfg->d_lt)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_ep_proj, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_lt_proj, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_g_mem_pre, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_g_mem, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_mem, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_mem_hat, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_inv_rms_zmem, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_inp_pad, ctx->d_inp_pad)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_moe_idx, cfg->top_k_exp)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_moe_w, cfg->top_k_exp)) != 0) goto fail;
    if (cfg->d_shared > 0) {
        if ((rc = ctx->alloc(ctx->inf_sh_gu_pre, ctx->d_sh_gu)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->inf_sh_h, cfg->d_shared)) != 0) goto fail;
    }
    if ((rc = ctx->alloc(ctx->inf_moe_gu_pre, ctx->d_exp_gu)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_moe_h, cfg->d_exp)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_moe_out, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_cand_pre, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_gate_pre, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_cand, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_gate, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_dz, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_dz_norm, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_z_norm, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_settle, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_hazard, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_out_h, cfg->d_z)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_logits, cfg->vocab_size)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->inf_logits_f32, cfg->vocab_size)) != 0) goto fail;

    cudaStreamSynchronize(ctx->stream);
    return ctx;

fail:
    if (out_err) *out_err = rc;
    osai_quartz_v7_destroy(ctx);
    return nullptr;
}

extern "C" void osai_quartz_v7_destroy(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(ctx->lt_ws);
    f(ctx->rope_inv_freq);
    f(ctx->ltm_row_touched); f(ctx->ltm_row_step);
    f(ctx->expert_bias); f(ctx->expert_load); f(ctx->expert_load_tick);
    f(ctx->tk_moe_cnt); f(ctx->tk_moe_off); f(ctx->moe_write_pos);
    if (ctx->h_moe_cnt_pin) { cudaFreeHost(ctx->h_moe_cnt_pin); ctx->h_moe_cnt_pin = nullptr; }
    if (ctx->h_moe_off_pin) { cudaFreeHost(ctx->h_moe_off_pin); ctx->h_moe_off_pin = nullptr; }
    if (ctx->h_inf_moe_idx_pin) { cudaFreeHost(ctx->h_inf_moe_idx_pin); ctx->h_inf_moe_idx_pin = nullptr; }
    f(ctx->fp8_a); f(ctx->fp8_b); f(ctx->fp8_a_tr); f(ctx->fp8_b_tr);
    f(ctx->lin_tmp_bf16);
    f(ctx->fp8_amax_a); f(ctx->fp8_amax_b); f(ctx->fp8_amax_c);
    f(ctx->fp8_scale_a); f(ctx->fp8_scale_b); f(ctx->fp8_scale_c);
    f(ctx->fp8_inv_a); f(ctx->fp8_inv_b); f(ctx->fp8_inv_c);
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
        f(ctx->params[i].f32); f(ctx->params[i].bf16);
        f(ctx->params[i].grad); f(ctx->params[i].m); f(ctx->params[i].v);
    }
    f(ctx->d_inputs); f(ctx->d_targets); f(ctx->d_metrics);
    f(ctx->e_bf16); f(ctx->s_all_f32); f(ctx->bind_in_pad_bf16);
    f(ctx->u_pre_bf16); f(ctx->u_bf16);
    f(ctx->tape_k_raw_bf16);
    f(ctx->tape_k0_bf16); f(ctx->tape_v0_bf16); f(ctx->land_k0_bf16); f(ctx->land_v0_bf16);
    f(ctx->tape_k1_bf16); f(ctx->tape_v1_bf16); f(ctx->land_k1_bf16); f(ctx->land_v1_bf16);
    f(ctx->tape_k2_bf16); f(ctx->tape_v2_bf16); f(ctx->land_k2_bf16); f(ctx->land_v2_bf16);
    f(ctx->z0_bf16);
    f(ctx->tk_z_in); f(ctx->tk_z_hat); f(ctx->tk_inv_rms_z);
    f(ctx->tk_q_in_pad); f(ctx->tk_q_ep); f(ctx->tk_ep_stat); f(ctx->tk_ep_land_idx); f(ctx->tk_r_ep); f(ctx->tk_effort);
    f(ctx->tk_q_lt); f(ctx->tk_ltm_slot); f(ctx->tk_ltm_i); f(ctx->tk_ltm_j); f(ctx->tk_ltm_w);
    f(ctx->tk_r_lt_raw); f(ctx->tk_ep_proj); f(ctx->tk_lt_proj);
    f(ctx->tk_g_mem); f(ctx->tk_z_mem); f(ctx->tk_z_mem_hat); f(ctx->tk_inv_rms_zmem);
    f(ctx->tk_inp_pad);
    f(ctx->tk_sh_gu_pre); f(ctx->tk_moe_gu_pre); f(ctx->tk_moe_out_perm);
    f(ctx->tk_moe_top_idx); f(ctx->tk_moe_perm_slot); f(ctx->tk_moe_top_sig); f(ctx->tk_moe_top_w);
    f(ctx->tk_cand); f(ctx->tk_gate); f(ctx->tk_dz); f(ctx->tk_z_next);
    f(ctx->tk_dz_norm); f(ctx->tk_z_norm); f(ctx->tk_settle); f(ctx->tk_hazard);
    f(ctx->tk_survival); f(ctx->tk_p_pop); f(ctx->tk_p_ce);
    f(ctx->tk_z_out_hat); f(ctx->tk_inv_rms_out);
    f(ctx->tk_ce); f(ctx->tk_lse_out); f(ctx->tk_pred);
    f(ctx->tk_d_effort_loss); f(ctx->tk_d_h);
    f(ctx->out_h_tmp); f(ctx->logits_tmp);
    f(ctx->moe_inp_perm_tmp); f(ctx->moe_h_perm_tmp); f(ctx->moe_d_out_perm_tmp);
    f(ctx->moe_d_h_perm_tmp); f(ctx->moe_d_gu_perm_tmp); f(ctx->moe_d_inp_perm_tmp);
    f(ctx->moe_d_r_logit_sel_tmp); f(ctx->sh_h_tmp); f(ctx->cand_sh_tmp);
    f(ctx->d_sh_h_tmp); f(ctx->d_sh_gu_pre_tmp);
    f(ctx->cand_pre_tmp); f(ctx->gate_pre_tmp);
    f(ctx->ep_D_tmp);
    f(ctx->d_tape_k_f32); f(ctx->d_tape_v_f32); f(ctx->d_tape_k_raw_carry_f32); f(ctx->d_tape_v_carry_f32); f(ctx->d_land_k_f32); f(ctx->d_land_v_f32);
    f(ctx->d_tape_k_bf16); f(ctx->d_tape_v_bf16);
    f(ctx->d_z_carry); f(ctx->d_z_in_tmp); f(ctx->d_zhat_tmp); f(ctx->d_z_out_hat_tmp); f(ctx->d_out_h_tmp);
    f(ctx->d_cand_pre_tmp); f(ctx->d_gate_pre_tmp);
    f(ctx->d_inp_pad_tmp); f(ctx->d_q_in_pad_tmp);
    f(ctx->d_z_mem_tmp); f(ctx->d_g_mem_pre_tmp); f(ctx->d_ep_proj_tmp); f(ctx->d_lt_proj_tmp);
    f(ctx->d_rep_tmp); f(ctx->d_rlt_raw_tmp);
    f(ctx->d_qep_tmp); f(ctx->d_qlt_tmp); f(ctx->d_u_tmp); f(ctx->d_u_pre_tmp); f(ctx->d_bind_in_pad_tmp);
    f(ctx->d_e_f32); f(ctx->d_effort_scaled_tmp); f(ctx->d_h_scaled_tmp); f(ctx->d_settle_tmp);
    f(ctx->inf_tok); f(ctx->inf_e); f(ctx->inf_e_hist); f(ctx->inf_echo_state); f(ctx->inf_bind_in_pad);
    f(ctx->inf_u_pre); f(ctx->inf_u);
    f(ctx->inf_k_raw_cur); f(ctx->inf_v_cur);
    f(ctx->inf_win_k0); f(ctx->inf_win_v0); f(ctx->inf_land_k0); f(ctx->inf_land_v0); f(ctx->inf_land_acc_k0); f(ctx->inf_land_acc_v0);
    f(ctx->inf_win_k1); f(ctx->inf_win_v1); f(ctx->inf_land_k1); f(ctx->inf_land_v1); f(ctx->inf_land_acc_k1); f(ctx->inf_land_acc_v1);
    f(ctx->inf_win_k2); f(ctx->inf_win_v2); f(ctx->inf_land_k2); f(ctx->inf_land_v2); f(ctx->inf_land_acc_k2); f(ctx->inf_land_acc_v2);
    f(ctx->inf_z_cur); f(ctx->inf_z_nxt); f(ctx->inf_z_hat); f(ctx->inf_inv_rms);
    f(ctx->inf_q_in_pad); f(ctx->inf_q_ep); f(ctx->inf_r_ep); f(ctx->inf_effort); f(ctx->inf_q_lt);
    f(ctx->inf_ltm_slot); f(ctx->inf_ltm_i); f(ctx->inf_ltm_j); f(ctx->inf_ltm_w);
    f(ctx->inf_r_lt_raw); f(ctx->inf_ep_proj); f(ctx->inf_lt_proj);
    f(ctx->inf_g_mem_pre); f(ctx->inf_g_mem); f(ctx->inf_z_mem);
    f(ctx->inf_z_mem_hat); f(ctx->inf_inv_rms_zmem); f(ctx->inf_inp_pad);
    f(ctx->inf_moe_idx); f(ctx->inf_moe_w); f(ctx->inf_sh_gu_pre); f(ctx->inf_sh_h);
    f(ctx->inf_moe_gu_pre); f(ctx->inf_moe_h); f(ctx->inf_moe_out);
    f(ctx->inf_cand_pre); f(ctx->inf_gate_pre); f(ctx->inf_cand); f(ctx->inf_gate); f(ctx->inf_dz);
    f(ctx->inf_dz_norm); f(ctx->inf_z_norm); f(ctx->inf_settle); f(ctx->inf_hazard);
    f(ctx->inf_out_h); f(ctx->inf_logits); f(ctx->inf_logits_f32);
    if (ctx->lt) cublasLtDestroy(ctx->lt);
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

extern "C" uint64_t osai_quartz_v7_vram_bytes(const OsaiQuartzV7Ctx* ctx) {
    return ctx ? ctx->vram_bytes : 0;
}

extern "C" int osai_quartz_v7_sync(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return -1;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    return 0;
}

extern "C" int osai_quartz_v7_param_len(const OsaiQuartzV7Ctx* ctx, int param_id, size_t* out_len) {
    if (!ctx || !out_len || param_id < 0 || param_id >= OQV7_PARAM_COUNT) return -1;
    *out_len = ctx->params[param_id].log_len;
    return 0;
}

extern "C" int osai_quartz_v7_set_param_f32(OsaiQuartzV7Ctx* ctx, int param_id, const float* host_src, size_t n) {
    if (!ctx || param_id < 0 || param_id >= OQV7_PARAM_COUNT) return -1;
    const ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    if (p.phys_cols == p.log_cols) {
        OQ7_CUDA_CHECK(cudaMemcpyAsync(p.f32, host_src, p.phys_len * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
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

extern "C" int osai_quartz_v7_get_param_f32(OsaiQuartzV7Ctx* ctx, int param_id, float* host_dst, size_t n) {
    if (!ctx || param_id < 0 || param_id >= OQV7_PARAM_COUNT) return -1;
    const ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (p.phys_cols == p.log_cols) {
        OQ7_CUDA_CHECK(cudaMemcpy(host_dst, p.f32, p.phys_len * sizeof(float), cudaMemcpyDeviceToHost));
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

extern "C" int osai_quartz_v7_get_grad_f32(OsaiQuartzV7Ctx* ctx, int param_id, float* host_dst, size_t n) {
    if (!ctx || param_id < 0 || param_id >= OQV7_PARAM_COUNT) return -1;
    const ParamTensor& p = ctx->params[param_id];
    if (n != p.log_len) return -2;
    if (n == 0) return 0;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (p.phys_cols == p.log_cols) {
        OQ7_CUDA_CHECK(cudaMemcpy(host_dst, p.grad, p.phys_len * sizeof(float), cudaMemcpyDeviceToHost));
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

extern "C" int osai_quartz_v7_set_metabolic(OsaiQuartzV7Ctx* ctx, float beta_tick, float beta_effort, float alpha_final) {
    if (!ctx) return -1;
    ctx->cfg.beta_tick = beta_tick;
    ctx->cfg.beta_effort = beta_effort;
    ctx->cfg.alpha_final = alpha_final;
    return 0;
}

extern "C" int osai_quartz_v7_set_precision(OsaiQuartzV7Ctx* ctx, int precision) {
    if (!ctx) return -1;
    ctx->cfg.precision = precision;
    return 0;
}

extern "C" int osai_quartz_v7_sync_working_weights(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return -1;
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) sync_single_param_bf16(ctx, ctx->params[i]);
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_set_expert_bias(OsaiQuartzV7Ctx* ctx, const float* host_src, size_t n) {
    if (!ctx || !host_src) return -1;
    if (n != (size_t)ctx->cfg.n_experts) return -2;
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->expert_bias, host_src, n * sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
    return 0;
}

extern "C" int osai_quartz_v7_get_expert_bias(OsaiQuartzV7Ctx* ctx, float* host_dst, size_t n) {
    if (!ctx || !host_dst) return -1;
    if (n != (size_t)ctx->cfg.n_experts) return -2;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpy(host_dst, ctx->expert_bias, n * sizeof(float), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int osai_quartz_v7_reset_expert_stats(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return -1;
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->expert_load, 0, (size_t)ctx->cfg.n_experts * sizeof(unsigned long long), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->expert_load_tick, 0, (size_t)ctx->cfg.k_max * ctx->cfg.n_experts * sizeof(unsigned long long), ctx->stream));
    return 0;
}

extern "C" int osai_quartz_v7_get_expert_stats(
    OsaiQuartzV7Ctx* ctx,
    float* host_bias,
    uint64_t* host_load,
    uint64_t* host_load_tk
) {
    if (!ctx) return -1;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    const size_t E = (size_t)ctx->cfg.n_experts;
    const size_t KE = (size_t)ctx->cfg.k_max * E;
    if (host_bias) OQ7_CUDA_CHECK(cudaMemcpy(host_bias, ctx->expert_bias, E * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_load) OQ7_CUDA_CHECK(cudaMemcpy(host_load, ctx->expert_load, E * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    if (host_load_tk) OQ7_CUDA_CHECK(cudaMemcpy(host_load_tk, ctx->expert_load_tick, KE * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int osai_quartz_v7_get_diagnostics(OsaiQuartzV7Ctx* ctx, OsaiQuartzV7Diagnostics* out_diag) {
    if (!ctx || !out_diag) return -1;
    std::memset(out_diag, 0, sizeof(*out_diag));
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    float lg = 0.0f;
    OQ7_CUDA_CHECK(cudaMemcpy(&lg, ctx->params[OQV7_PARAM_LOG_GAMMA].f32, sizeof(float), cudaMemcpyDeviceToHost));
    OQ7_CUDA_CHECK(cudaMemcpy(&out_diag->b_pop, ctx->params[OQV7_PARAM_B_POP].f32, sizeof(float), cudaMemcpyDeviceToHost));
    out_diag->gamma = expf(lg);
    out_diag->n_scales = ctx->cfg.n_scales;
    out_diag->h_ep = ctx->cfg.h_ep;
    out_diag->n_experts = ctx->cfg.n_experts;
    float lams[kMaxEchoScales]{};
    OQ7_CUDA_CHECK(cudaMemcpy(lams, ctx->params[OQV7_PARAM_LOGIT_LAMBDA].f32, (size_t)ctx->cfg.n_scales * sizeof(float), cudaMemcpyDeviceToHost));
    for (int s = 0; s < ctx->cfg.n_scales; ++s) out_diag->lambdas[s] = sigmoid_f32(lams[s]);
    int hd = ctx->cfg.h_ep < 32 ? ctx->cfg.h_ep : 32;
    float lds[32]{};
    OQ7_CUDA_CHECK(cudaMemcpy(lds, ctx->params[OQV7_PARAM_LOG_DECAY].f32, (size_t)hd * sizeof(float), cudaMemcpyDeviceToHost));
    for (int h = 0; h < hd; ++h) out_diag->decays[h] = expf(lds[h]);
    OQ7_CUDA_CHECK(cudaMemcpy(out_diag->b_null, ctx->params[OQV7_PARAM_B_NULL].f32, (size_t)hd * sizeof(float), cudaMemcpyDeviceToHost));

    const int E = ctx->cfg.n_experts;
    unsigned long long eload[OSAI_QUARTZ_V7_MAX_EXPERTS]{};
    OQ7_CUDA_CHECK(cudaMemcpy(out_diag->expert_bias, ctx->expert_bias, (size_t)E * sizeof(float), cudaMemcpyDeviceToHost));
    OQ7_CUDA_CHECK(cudaMemcpy(eload, ctx->expert_load, (size_t)E * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    double tot = 0.0;
    for (int e = 0; e < E; ++e) tot += (double)eload[e];
    if (tot > 0.0) {
        const double mean_f = 1.0 / (double)E;
        double min_f = 1.0, max_f = 0.0, var = 0.0;
        int act = 0;
        for (int e = 0; e < E; ++e) {
            const double fr = (double)eload[e] / tot;
            out_diag->expert_load_frac[e] = (float)fr;
            if (eload[e] > 0) ++act;
            if (fr < min_f) min_f = fr;
            if (fr > max_f) max_f = fr;
            const double diff = fr - mean_f;
            var += diff * diff;
        }
        out_diag->expert_load_min_frac = (float)min_f;
        out_diag->expert_load_max_frac = (float)max_f;
        out_diag->expert_load_cv = (float)(sqrt(var / (double)E) / mean_f);
        out_diag->active_experts = act;
    }
    return 0;
}

extern "C" int osai_quartz_v7_get_metrics(OsaiQuartzV7Ctx* ctx, OsaiQuartzV7Metrics* out_metrics) {
    if (!ctx || !out_metrics) return -1;
    double d11[11]{};
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpy(d11, ctx->d_metrics, sizeof(d11), cudaMemcpyDeviceToHost));
    const double act = d11[8];
    std::memset(out_metrics, 0, sizeof(*out_metrics));
    out_metrics->active_tokens = (uint64_t)(act + 0.5);
    if (act > 0.0) {
        out_metrics->loss = d11[0] / act;
        out_metrics->ce_loss = d11[1] / act;
        out_metrics->ce_final = d11[2] / act;
        out_metrics->ce_discrete = d11[10] / act;
        out_metrics->mean_ticks = d11[3] / act;
        out_metrics->mean_effort = d11[4] / act;
        out_metrics->mean_settle = d11[5] / act;
        out_metrics->accuracy = d11[6] / act;
        out_metrics->accuracy_final = d11[7] / act;
    }
    out_metrics->grad_norm = (float)sqrt(d11[9] >= 0.0 ? d11[9] : 0.0);
    return 0;
}

extern "C" int osai_quartz_v7_get_grad_norm(OsaiQuartzV7Ctx* ctx, float* out_norm) {
    if (!ctx || !out_norm) return -1;
    double sq = 0.0;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpy(&sq, ctx->d_metrics + 9, sizeof(double), cudaMemcpyDeviceToHost));
    *out_norm = (float)sqrt(sq >= 0.0 ? sq : 0.0);
    return 0;
}

extern "C" int osai_quartz_v7_get_ltm_row_steps(OsaiQuartzV7Ctx* ctx, int32_t* host_dst, size_t n) {
    if (!ctx || !host_dst) return -1;
    if (n != (size_t)ctx->ltm_rows) return -2;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpy(host_dst, ctx->ltm_row_step, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int osai_quartz_v7_get_last_tick_stats(
    OsaiQuartzV7Ctx* ctx,
    float* host_z_next_k,
    float* host_effort_k,
    float* host_settle_k,
    float* host_hazard_k,
    float* host_p_pop_k,
    float* host_ce_k,
    int max_bt
) {
    if (!ctx) return -1;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    const int k_max = ctx->cfg.k_max;
    const int d_z = ctx->cfg.d_z;
    const size_t n = (size_t)k_max * (size_t)max_bt;
    if (host_effort_k) OQ7_CUDA_CHECK(cudaMemcpy(host_effort_k, ctx->tk_effort, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_settle_k) OQ7_CUDA_CHECK(cudaMemcpy(host_settle_k, ctx->tk_settle, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_hazard_k) OQ7_CUDA_CHECK(cudaMemcpy(host_hazard_k, ctx->tk_hazard, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_p_pop_k) OQ7_CUDA_CHECK(cudaMemcpy(host_p_pop_k, ctx->tk_p_pop, n * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_ce_k) OQ7_CUDA_CHECK(cudaMemcpy(host_ce_k, ctx->tk_ce, n * sizeof(float), cudaMemcpyDeviceToHost));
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

extern "C" int osai_quartz_v7_zero_grad(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return -1;
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
        if (ctx->params[i].phys_len > 0) {
            OQ7_CUDA_CHECK(cudaMemsetAsync(
                ctx->params[i].grad, 0, ctx->params[i].phys_len * sizeof(float), ctx->stream
            ));
        }
    }
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->ltm_row_touched, 0, (size_t)ctx->ltm_rows * sizeof(int32_t), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->expert_load, 0, (size_t)ctx->cfg.n_experts * sizeof(unsigned long long), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->expert_load_tick, 0, (size_t)ctx->cfg.k_max * ctx->cfg.n_experts * sizeof(unsigned long long), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_metrics + 9, 0, sizeof(double), ctx->stream));
    return 0;
}

extern "C" int osai_quartz_v7_upload_batch(
    OsaiQuartzV7Ctx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int batch_size,
    int seq_len
) {
    if (!ctx || !host_inputs || !host_targets) return -1;
    if (batch_size <= 0 || batch_size > ctx->cfg.max_batch ||
        seq_len <= 0 || seq_len > ctx->cfg.max_seq_len) return -2;
    const int bt = batch_size * seq_len;
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_inputs, host_inputs, (size_t)bt * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_targets, host_targets, (size_t)bt * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    int act = 0;
    for (int i = 0; i < bt; ++i) {
        if (host_targets[i] != OSAI_QUARTZ_V7_IGNORE_TARGET) ++act;
    }
    ctx->last_active_tokens = act;
    return 0;
}

extern "C" int osai_quartz_v7_forward(OsaiQuartzV7Ctx* ctx, int B, int T, int compute_loss) {
    if (!ctx || B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -1;
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int BT = B * T;
    const int prec = c.precision;
    const int n_chunks = T / c.landmark_stride;
    int rc = 0;

    /* 1. Embedding + Order-Aware Phrase EchoBinder -> Sensory Tape_0 (landmarks from UN-ROTATED K0,V0!) + z0 */
    {
        const size_t total = (size_t)BT * c.d_mem;
        k_embed_fwd<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_inputs, ctx->params[OQV7_PARAM_EMBED].bf16, ctx->e_bf16, BT, c.d_mem
        );
    }
    if ((rc = osai_quartz_v7_echo_phrase_fwd(
            ctx, B, T, c.n_scales, c.d_mem, ctx->d_bind_pad,
            ctx->e_bf16,
            ctx->params[OQV7_PARAM_CONV_W].f32,
            ctx->params[OQV7_PARAM_LOGIT_LAMBDA].f32,
            ctx->params[OQV7_PARAM_SCALE_MIX].f32,
            ctx->s_all_f32, ctx->bind_in_pad_bf16)) != 0) return rc;

    if ((rc = osai_quartz_v7_linear_fwd(
            ctx, BT, c.d_mem, ctx->d_bind_pad,
            ctx->bind_in_pad_bf16, ctx->params[OQV7_PARAM_W_BIND].bf16,
            ctx->params[OQV7_PARAM_B_BIND].f32, ctx->u_pre_bf16, prec)) != 0) return rc;

    k_res_silu_fwd<<<(int)(((size_t)BT * c.d_mem + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->e_bf16, ctx->u_pre_bf16, ctx->u_bf16, (size_t)BT * c.d_mem
    );

    if ((rc = osai_quartz_v7_linear_fwd(
            ctx, BT, c.d_k, c.d_mem, ctx->u_bf16, ctx->params[OQV7_PARAM_W_K0].bf16, nullptr, ctx->tape_k_raw_bf16, prec)) != 0) return rc;
    if ((rc = osai_quartz_v7_linear_fwd(
            ctx, BT, c.d_v, c.d_mem, ctx->u_bf16, ctx->params[OQV7_PARAM_W_V0].bf16, nullptr, ctx->tape_v0_bf16, prec)) != 0) return rc;
    if (n_chunks > 0 && c.landmark_top_m > 0) {
        if ((rc = osai_quartz_v7_build_landmarks_fwd(
                ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                ctx->tape_k_raw_bf16, ctx->tape_v0_bf16, ctx->land_k0_bf16, ctx->land_v0_bf16)) != 0) return rc;
    }
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->tape_k0_bf16, ctx->tape_k_raw_bf16, (size_t)BT * c.d_k * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
    if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->tape_k0_bf16, 0)) != 0) return rc;
    if ((rc = osai_quartz_v7_linear_fwd(
            ctx, BT, c.d_z, c.d_mem, ctx->u_bf16, ctx->params[OQV7_PARAM_W_SEED].bf16, nullptr, ctx->z0_bf16, prec)) != 0) return rc;

    const __nv_bfloat16* w_out_bf16 = c.tie_embed ? ctx->params[OQV7_PARAM_EMBED].bf16 : ctx->params[OQV7_PARAM_W_OUT].bf16;
    const int halt_k0 = (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind;

    /* 2. K_max recurrent latent ticks:
     *    - Decoupled Memory Assimilation (d_ode_in = d_z + d_phase = 272!)
     *    - Zero-Skew 3-Stage Tape Ordering (Tape_1 written end of k_bind-1, Tape_2 written end of k_bind2-1
     *      BEFORE pop gate evaluates at k >= halt_k0!) */
    for (int k = 0; k < c.k_max; ++k) {
        const size_t k_bt = (size_t)k * BT;
        const size_t k_bt_z = k_bt * c.d_z;
        const size_t k_bt_k = k_bt * c.d_k;
        const size_t k_bt_v = k_bt * c.d_v;
        const size_t k_bt_lt = k_bt * c.d_lt;
        const size_t k_bt_qin = k_bt * ctx->d_q_in_pad;
        const size_t k_bt_inp = k_bt * ctx->d_inp_pad;
        const size_t k_bt_sh = k_bt * ctx->d_sh_gu;
        const size_t k_bt_hm = k_bt * c.h_lt * c.ltm_top_m;
        const size_t k_bt_epm = k_bt * c.h_ep * c.landmark_top_m;

        __nv_bfloat16* z_in_k = ctx->tk_z_in + k_bt_z;
        const __nv_bfloat16* z_src = (k == 0) ? ctx->z0_bf16 : (ctx->tk_z_next + (size_t)(k - 1) * BT * c.d_z);
        OQ7_CUDA_CHECK(cudaMemcpyAsync(z_in_k, z_src, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));

        __nv_bfloat16* z_hat_k = ctx->tk_z_hat + k_bt_z;
        k_rms_norm_fwd<<<BT, 256, 0, ctx->stream>>>(z_in_k, z_hat_k, ctx->tk_inv_rms_z + k_bt, BT, c.d_z, c.rms_eps);

        const int tape_stage = (c.k_bind2 > 0 && k >= c.k_bind2) ? 2 : ((c.k_bind > 0 && k >= c.k_bind) ? 1 : 0);
        const __nv_bfloat16* active_k = (tape_stage == 2) ? ctx->tape_k2_bf16 : ((tape_stage == 1) ? ctx->tape_k1_bf16 : ctx->tape_k0_bf16);
        const __nv_bfloat16* active_v = (tape_stage == 2) ? ctx->tape_v2_bf16 : ((tape_stage == 1) ? ctx->tape_v1_bf16 : ctx->tape_v0_bf16);
        const __nv_bfloat16* active_lk = (tape_stage == 2) ? ctx->land_k2_bf16 : ((tape_stage == 1) ? ctx->land_k1_bf16 : ctx->land_k0_bf16);
        const __nv_bfloat16* active_lv = (tape_stage == 2) ? ctx->land_v2_bf16 : ((tape_stage == 1) ? ctx->land_v1_bf16 : ctx->land_v0_bf16);

        __nv_bfloat16* q_in_k = ctx->tk_q_in_pad + k_bt_qin;
        k_pack_q_in<<<BT, 256, 0, ctx->stream>>>(BT, c.d_z, c.d_phase, ctx->d_q_in_pad, k, c.k_ref_phase, z_hat_k, q_in_k);

        __nv_bfloat16* q_ep_k = ctx->tk_q_ep + k_bt_k;
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, BT, c.d_k, ctx->d_q_in_pad, q_in_k, ctx->params[OQV7_PARAM_W_QEP].bf16, nullptr, q_ep_k, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, q_ep_k, 0)) != 0) return rc;
        if ((rc = osai_quartz_v7_subquad_episodic_fwd(
                ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                c.window_size, c.landmark_stride, c.landmark_top_m, c.ep_mode,
                q_ep_k, active_k, active_v, active_lk, active_lv,
                ctx->params[OQV7_PARAM_LOG_DECAY].f32, ctx->params[OQV7_PARAM_B_NULL].f32,
                ctx->tk_r_ep + k_bt_v, ctx->tk_ep_stat + k_bt * c.h_ep,
                c.landmark_top_m > 0 ? (ctx->tk_ep_land_idx + k_bt_epm) : nullptr)) != 0) return rc;

        k_effort_fwd<<<BT, 256, 0, ctx->stream>>>(
            BT, c.d_z, c.d_phase, k, c.k_ref_phase,
            z_hat_k, ctx->params[OQV7_PARAM_W_E].f32, ctx->params[OQV7_PARAM_B_E].f32,
            ctx->tk_effort + k_bt
        );

        __nv_bfloat16* q_lt_k = ctx->tk_q_lt + k_bt_k;
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, BT, c.d_k, ctx->d_q_in_pad, q_in_k, ctx->params[OQV7_PARAM_W_QLT].bf16, nullptr, q_lt_k, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_ltm_sparse_fwd(
                ctx, BT, c.h_lt, c.ltm_grid, ctx->d_pk_h, ctx->d_v_lt, c.ltm_top_m, ctx->cand_w,
                q_lt_k, ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16,
                ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                ctx->tk_r_lt_raw + k_bt_lt,
                ctx->tk_ltm_slot + k_bt_hm, ctx->tk_ltm_i + k_bt_hm,
                ctx->tk_ltm_j + k_bt_hm, ctx->tk_ltm_w + k_bt_hm)) != 0) return rc;

        /* Decoupled Memory Assimilation: z_mem = z_k + g_mem * (W_ep_out @ r_ep + effort * (W_lt_out @ r_lt_raw)) */
        __nv_bfloat16* ep_proj_k = ctx->tk_ep_proj + k_bt_z;
        __nv_bfloat16* lt_proj_k = ctx->tk_lt_proj + k_bt_z;
        __nv_bfloat16* g_mem_k = ctx->tk_g_mem + k_bt_z;
        __nv_bfloat16* z_mem_k = ctx->tk_z_mem + k_bt_z;
        __nv_bfloat16* z_mem_hat_k = ctx->tk_z_mem_hat + k_bt_z;
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, BT, c.d_z, c.d_v, ctx->tk_r_ep + k_bt_v, ctx->params[OQV7_PARAM_W_EP_OUT].bf16,
                nullptr, ep_proj_k, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, BT, c.d_z, c.d_lt, ctx->tk_r_lt_raw + k_bt_lt, ctx->params[OQV7_PARAM_W_LT_OUT].bf16,
                nullptr, lt_proj_k, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, BT, c.d_z, ctx->d_q_in_pad, q_in_k, ctx->params[OQV7_PARAM_W_GMEM].bf16,
                ctx->params[OQV7_PARAM_B_GMEM].f32, ctx->cand_pre_tmp, prec)) != 0) return rc;
        k_mem_assim_fwd<<<BT, 256, 0, ctx->stream>>>(
            BT, c.d_z, z_in_k, ep_proj_k, lt_proj_k, ctx->cand_pre_tmp,
            ctx->tk_effort + k_bt, g_mem_k, z_mem_k
        );
        k_rms_norm_fwd<<<BT, 256, 0, ctx->stream>>>(
            z_mem_k, z_mem_hat_k, ctx->tk_inv_rms_zmem + k_bt, BT, c.d_z, c.rms_eps
        );

        __nv_bfloat16* inp_k = ctx->tk_inp_pad + k_bt_inp;
        k_pack_q_in<<<BT, 256, 0, ctx->stream>>>(BT, c.d_z, c.d_phase, ctx->d_inp_pad, k, c.k_ref_phase, z_mem_hat_k, inp_k);

        __nv_bfloat16* sh_gu_pre_k = (c.d_shared > 0) ? (ctx->tk_sh_gu_pre + k_bt_sh) : nullptr;
        if ((rc = moe_fwd_tick(ctx, k, BT, inp_k, sh_gu_pre_k, ctx->cand_pre_tmp, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_linear_fwd(
                ctx, BT, c.d_z, ctx->d_inp_pad, inp_k, ctx->params[OQV7_PARAM_W_G].bf16,
                ctx->params[OQV7_PARAM_B_G].f32, ctx->gate_pre_tmp, prec)) != 0) return rc;

        k_ode_softcap_fwd<<<BT, 256, 0, ctx->stream>>>(
            BT, c.d_z, c.settle_eps,
            z_in_k, z_mem_k, ctx->cand_pre_tmp, ctx->gate_pre_tmp,
            ctx->tk_cand + k_bt_z, ctx->tk_gate + k_bt_z, ctx->tk_dz + k_bt_z, ctx->tk_z_next + k_bt_z,
            ctx->tk_dz_norm + k_bt, ctx->tk_z_norm + k_bt, ctx->tk_settle + k_bt
        );

        /* Zero-Skew Tape Consolidation: write Tape_1 after tick k_bind-1, Tape_2 after tick k_bind2-1
         * BEFORE evaluating pop gate at k >= halt_k0! */
        const bool write_t1 = (c.k_bind > 0 && k == c.k_bind - 1);
        const bool write_t2 = (c.k_bind2 > 0 && k == c.k_bind2 - 1);
        const bool need_z_out_hat = (k >= halt_k0 || write_t1 || write_t2);
        __nv_bfloat16* z_out_hat_k = ctx->tk_z_out_hat + k_bt_z;
        if (need_z_out_hat) {
            k_rms_norm_fwd<<<BT, 256, 0, ctx->stream>>>(
                ctx->tk_z_next + k_bt_z, z_out_hat_k, ctx->tk_inv_rms_out + k_bt, BT, c.d_z, c.rms_eps
            );
        }
        if (write_t1) {
            if ((rc = osai_quartz_v7_linear_fwd(
                    ctx, BT, c.d_k, c.d_z, z_out_hat_k, ctx->params[OQV7_PARAM_W_K1].bf16, nullptr, ctx->tape_k1_bf16, prec)) != 0) return rc;
            k_add_bf16_inplace<<<(int)(((size_t)BT * c.d_k + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->tape_k_raw_bf16, ctx->tape_k1_bf16, (size_t)BT * c.d_k
            );
            if ((rc = osai_quartz_v7_linear_fwd(
                    ctx, BT, c.d_v, c.d_z, z_out_hat_k, ctx->params[OQV7_PARAM_W_V1].bf16, nullptr, ctx->tape_v1_bf16, prec)) != 0) return rc;
            k_add_bf16_inplace<<<(int)(((size_t)BT * c.d_v + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->tape_v1_bf16, ctx->tape_v0_bf16, (size_t)BT * c.d_v
            );
            if (n_chunks > 0 && c.landmark_top_m > 0) {
                if ((rc = osai_quartz_v7_build_landmarks_fwd(
                        ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                        ctx->tape_k_raw_bf16, ctx->tape_v1_bf16, ctx->land_k1_bf16, ctx->land_v1_bf16)) != 0) return rc;
            }
            OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->tape_k1_bf16, ctx->tape_k_raw_bf16, (size_t)BT * c.d_k * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
            if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->tape_k1_bf16, 0)) != 0) return rc;
        }
        if (write_t2) {
            if ((rc = osai_quartz_v7_linear_fwd(
                    ctx, BT, c.d_k, c.d_z, z_out_hat_k, ctx->params[OQV7_PARAM_W_K2].bf16, nullptr, ctx->tape_k2_bf16, prec)) != 0) return rc;
            k_add_bf16_inplace<<<(int)(((size_t)BT * c.d_k + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->tape_k_raw_bf16, ctx->tape_k2_bf16, (size_t)BT * c.d_k
            );
            if ((rc = osai_quartz_v7_linear_fwd(
                    ctx, BT, c.d_v, c.d_z, z_out_hat_k, ctx->params[OQV7_PARAM_W_V2].bf16, nullptr, ctx->tape_v2_bf16, prec)) != 0) return rc;
            k_add_bf16_inplace<<<(int)(((size_t)BT * c.d_v + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->tape_v2_bf16, ctx->tape_v1_bf16, (size_t)BT * c.d_v
            );
            if (n_chunks > 0 && c.landmark_top_m > 0) {
                if ((rc = osai_quartz_v7_build_landmarks_fwd(
                        ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                        ctx->tape_k_raw_bf16, ctx->tape_v2_bf16, ctx->land_k2_bf16, ctx->land_v2_bf16)) != 0) return rc;
            }
            OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->tape_k2_bf16, ctx->tape_k_raw_bf16, (size_t)BT * c.d_k * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
            if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->tape_k2_bf16, 0)) != 0) return rc;
        }

        const int can_pop = (k >= halt_k0 && k + 1 < c.k_max) ? 1 : 0;
        const int is_last = (k + 1 == c.k_max) ? 1 : 0;
        const int do_readout = (compute_loss && k >= halt_k0) ? 1 : 0;

        if (k >= halt_k0) {
            k_fire_hazard_and_gain_fwd<<<BT, 256, 0, ctx->stream>>>(
                BT, c.d_z, c.d_phase, k, c.k_ref_phase,
                can_pop, is_last, do_readout,
                z_out_hat_k, ctx->tk_settle + k_bt,
                ctx->params[OQV7_PARAM_W_POP].f32,
                ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                ctx->params[OQV7_PARAM_B_POP].f32,
                ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                ctx->out_h_tmp, ctx->tk_hazard + k_bt
            );
            if (do_readout) {
                if ((rc = osai_quartz_v7_linear_fwd(
                        ctx, BT, c.vocab_size, c.d_z, ctx->out_h_tmp, w_out_bf16,
                        ctx->params[OQV7_PARAM_B_OUT].f32, ctx->logits_tmp, prec)) != 0) return rc;
                k_ce_fwd_tick<<<BT, 256, 0, ctx->stream>>>(
                    BT, c.vocab_size, ctx->logits_tmp, ctx->d_targets,
                    ctx->tk_ce + k_bt, ctx->tk_lse_out + k_bt, ctx->tk_pred + k_bt
                );
            }
        } else {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->tk_hazard + k_bt, 0, (size_t)BT * sizeof(float), ctx->stream));
        }
    }

    if (compute_loss) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_metrics, 0, 9 * sizeof(double), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_metrics + 10, 0, sizeof(double), ctx->stream));
        k_survival_and_loss_bwd<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
            BT, c.k_max, halt_k0, c.alpha_final, c.beta_tick, c.beta_effort, c.pop_threshold,
            ctx->d_targets,
            ctx->tk_hazard, ctx->tk_effort, ctx->tk_settle, ctx->tk_ce, ctx->tk_pred,
            ctx->tk_survival, ctx->tk_p_pop, ctx->tk_p_ce,
            ctx->tk_d_effort_loss, ctx->tk_d_h, ctx->d_metrics
        );
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_backward(OsaiQuartzV7Ctx* ctx, int B, int T, float loss_scale_override) {
    if (!ctx || B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -1;
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int BT = B * T;
    const int prec = c.precision;
    const int n_chunks = T / c.landmark_stride;
    const size_t land_bc = (size_t)B * (size_t)n_chunks;
    const int halt_k0 = (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind;
    int rc = 0;

    float loss_scale = loss_scale_override;
    if (loss_scale <= 0.0f) {
        if (ctx->last_active_tokens <= 0) return 0;
        loss_scale = 1.0f / (float)ctx->last_active_tokens;
    }

    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_raw_carry_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_carry_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
    if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
    }
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_carry, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));

    const __nv_bfloat16* w_out_bf16 = c.tie_embed ? ctx->params[OQV7_PARAM_EMBED].bf16 : ctx->params[OQV7_PARAM_W_OUT].bf16;
    float* dw_out_f32 = c.tie_embed ? ctx->params[OQV7_PARAM_EMBED].grad : ctx->params[OQV7_PARAM_W_OUT].grad;

    for (int k = c.k_max - 1; k >= 0; --k) {
        const size_t k_bt = (size_t)k * BT;
        const size_t k_bt_z = k_bt * c.d_z;
        const size_t k_bt_k = k_bt * c.d_k;
        const size_t k_bt_v = k_bt * c.d_v;
        const size_t k_bt_lt = k_bt * c.d_lt;
        const size_t k_bt_qin = k_bt * ctx->d_q_in_pad;
        const size_t k_bt_inp = k_bt * ctx->d_inp_pad;
        const size_t k_bt_sh = k_bt * ctx->d_sh_gu;
        const size_t k_bt_hm = k_bt * c.h_lt * c.ltm_top_m;
        const size_t k_bt_epm = k_bt * c.h_ep * c.landmark_top_m;

        const bool write_t1 = (c.k_bind > 0 && k == c.k_bind - 1);
        const bool write_t2 = (c.k_bind2 > 0 && k == c.k_bind2 - 1);
        const bool need_z_out_hat = (k >= halt_k0 || write_t1 || write_t2);

        const int tape_stage = (c.k_bind2 > 0 && k >= c.k_bind2) ? 2 : ((c.k_bind > 0 && k >= c.k_bind) ? 1 : 0);
        const __nv_bfloat16* active_k = (tape_stage == 2) ? ctx->tape_k2_bf16 : ((tape_stage == 1) ? ctx->tape_k1_bf16 : ctx->tape_k0_bf16);
        const __nv_bfloat16* active_v = (tape_stage == 2) ? ctx->tape_v2_bf16 : ((tape_stage == 1) ? ctx->tape_v1_bf16 : ctx->tape_v0_bf16);
        const __nv_bfloat16* active_lk = (tape_stage == 2) ? ctx->land_k2_bf16 : ((tape_stage == 1) ? ctx->land_k1_bf16 : ctx->land_k0_bf16);
        const __nv_bfloat16* active_lv = (tape_stage == 2) ? ctx->land_v2_bf16 : ((tape_stage == 1) ? ctx->land_v1_bf16 : ctx->land_v0_bf16);

        __nv_bfloat16* z_out_hat_k = ctx->tk_z_out_hat + k_bt_z;
        if (k >= halt_k0) {
            k_fire_hazard_and_gain_fwd<<<BT, 256, 0, ctx->stream>>>(
                BT, c.d_z, c.d_phase, k, c.k_ref_phase,
                0, (k + 1 == c.k_max) ? 1 : 0, 1,
                z_out_hat_k, ctx->tk_settle + k_bt,
                ctx->params[OQV7_PARAM_W_POP].f32,
                ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                ctx->params[OQV7_PARAM_B_POP].f32,
                ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                ctx->out_h_tmp, nullptr
            );
            if ((rc = osai_quartz_v7_linear_fwd(
                    ctx, BT, c.vocab_size, c.d_z, ctx->out_h_tmp, w_out_bf16,
                    ctx->params[OQV7_PARAM_B_OUT].f32, ctx->logits_tmp, prec)) != 0) return rc;
            k_ce_bwd_inplace<<<BT, 256, 0, ctx->stream>>>(
                BT, c.vocab_size, loss_scale,
                ctx->logits_tmp, ctx->d_targets, ctx->tk_lse_out + k_bt, ctx->tk_p_ce + k_bt,
                ctx->logits_tmp
            );
            k_col_sum_bf16_to_f32<<<(c.vocab_size + 31) / 32, 256, 0, ctx->stream>>>(
                ctx->logits_tmp, ctx->params[OQV7_PARAM_B_OUT].grad, BT, c.vocab_size
            );
            if ((rc = linear_bwd_dw_dx(
                    ctx, BT, c.vocab_size, c.d_z,
                    ctx->logits_tmp, ctx->out_h_tmp, w_out_bf16,
                    dw_out_f32, nullptr, ctx->d_out_h_tmp, 0, prec)) != 0) return rc;

            const int can_pop = (k + 1 < c.k_max) ? 1 : 0;
            if (can_pop) {
                k_scale_slice_f32<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
                    ctx->tk_d_h + k_bt, ctx->d_h_scaled_tmp, loss_scale, BT
                );
            }
            k_out_gain_and_fire_bwd<<<BT, 256, 0, ctx->stream>>>(
                BT, c.d_z, c.d_phase, k, c.k_ref_phase, can_pop,
                z_out_hat_k, ctx->d_out_h_tmp, ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                ctx->tk_settle + k_bt, ctx->tk_hazard + k_bt, ctx->d_h_scaled_tmp,
                ctx->params[OQV7_PARAM_W_POP].f32, ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                ctx->d_z_out_hat_tmp, ctx->params[OQV7_PARAM_OUT_GAIN].grad,
                ctx->params[OQV7_PARAM_W_POP].grad,
                ctx->params[OQV7_PARAM_LOG_GAMMA].grad,
                ctx->params[OQV7_PARAM_B_POP].grad,
                ctx->d_settle_tmp
            );
        } else {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_settle_tmp, 0, (size_t)BT * sizeof(float), ctx->stream));
            if (need_z_out_hat) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_out_hat_tmp, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
            }
        }

        /* At k == k_bind2 - 1, finalize Tape_2 grads (from ticks k_max-1..k_bind2) into FP32 residual carry
         * and backprop W_k2, W_v2 into d_z_out_hat_tmp (BEFORE running tick k_bind2-1's Tape_1 read bwd!). */
        if (write_t2) {
            if ((rc = finalize_tape_grads_accum(
                    ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                    ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                    ctx->d_land_k_f32, ctx->d_land_v_f32,
                    ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                    ctx->d_tape_k_bf16, ctx->d_tape_v_bf16)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx(
                    ctx, BT, c.d_k, c.d_z, ctx->d_tape_k_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_K2].bf16,
                    ctx->params[OQV7_PARAM_W_K2].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx(
                    ctx, BT, c.d_v, c.d_z, ctx->d_tape_v_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_V2].bf16,
                    ctx->params[OQV7_PARAM_W_V2].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec)) != 0) return rc;
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
            if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
            }
        }
        /* At k == k_bind - 1, finalize Tape_1 grads (from ticks k_bind2-1..k_bind) INTO FP32 residual carry
         * (holding dK_2, dV_2!) and backprop W_k1, W_v1 into d_z_out_hat_tmp! */
        if (write_t1) {
            if ((rc = finalize_tape_grads_accum(
                    ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                    ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                    ctx->d_land_k_f32, ctx->d_land_v_f32,
                    ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                    ctx->d_tape_k_bf16, ctx->d_tape_v_bf16)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx(
                    ctx, BT, c.d_k, c.d_z, ctx->d_tape_k_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_K1].bf16,
                    ctx->params[OQV7_PARAM_W_K1].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx(
                    ctx, BT, c.d_v, c.d_z, ctx->d_tape_v_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_V1].bf16,
                    ctx->params[OQV7_PARAM_W_V1].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec)) != 0) return rc;
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
            if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
            }
        }
        if (need_z_out_hat) {
            k_rms_norm_bwd_accum<<<BT, 256, 0, ctx->stream>>>(
                ctx->tk_z_next + k_bt_z, ctx->tk_inv_rms_out + k_bt,
                ctx->d_z_out_hat_tmp, ctx->d_z_carry, BT, c.d_z, c.d_z
            );
        }

        /* Backprop z_{k+1} = z_mem + gate * (cand - z_mem) & settle_k = ||z_{k+1} - z_k|| / (||z_k|| + eps) */
        __nv_bfloat16* z_in_k = ctx->tk_z_in + k_bt_z;
        __nv_bfloat16* z_mem_k = ctx->tk_z_mem + k_bt_z;
        k_ode_softcap_bwd<<<BT, 256, 0, ctx->stream>>>(
            BT, c.d_z, c.settle_eps,
            z_in_k, z_mem_k, ctx->tk_cand + k_bt_z, ctx->tk_gate + k_bt_z, ctx->tk_dz + k_bt_z,
            ctx->tk_dz_norm + k_bt, ctx->tk_z_norm + k_bt, ctx->tk_settle + k_bt,
            ctx->d_z_carry, ctx->d_settle_tmp,
            ctx->d_cand_pre_tmp, ctx->d_gate_pre_tmp, ctx->d_z_mem_tmp, ctx->d_z_in_tmp
        );

        __nv_bfloat16* inp_k = ctx->tk_inp_pad + k_bt_inp;
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_z, ctx->d_inp_pad,
                ctx->d_gate_pre_tmp, inp_k, ctx->params[OQV7_PARAM_W_G].bf16,
                ctx->params[OQV7_PARAM_W_G].grad, ctx->params[OQV7_PARAM_B_G].grad,
                ctx->d_inp_pad_tmp, 0, prec)) != 0) return rc;

        __nv_bfloat16* sh_gu_pre_k = (c.d_shared > 0) ? (ctx->tk_sh_gu_pre + k_bt_sh) : nullptr;
        if ((rc = moe_bwd_tick(ctx, k, BT, inp_k, sh_gu_pre_k, ctx->d_cand_pre_tmp, ctx->d_inp_pad_tmp, prec)) != 0) return rc;

        /* Accumulate RMSNorm_bwd(z_mem) (stride d_inp_pad!) into d_z_mem_tmp (which holds ODE residual grad). */
        k_rms_norm_bwd_accum<<<BT, 256, 0, ctx->stream>>>(
            z_mem_k, ctx->tk_inv_rms_zmem + k_bt,
            ctx->d_inp_pad_tmp, ctx->d_z_mem_tmp, BT, c.d_z, ctx->d_inp_pad
        );

        k_scale_slice_f32<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->tk_d_effort_loss + k_bt, ctx->d_effort_scaled_tmp, loss_scale, BT
        );
        __nv_bfloat16* z_hat_k = ctx->tk_z_hat + k_bt_z;
        k_mem_assim_bwd<<<BT, 256, 0, ctx->stream>>>(
            BT, c.d_z, c.d_phase, k, c.k_ref_phase,
            ctx->d_z_mem_tmp, z_hat_k,
            ctx->tk_ep_proj + k_bt_z, ctx->tk_lt_proj + k_bt_z, ctx->tk_g_mem + k_bt_z,
            ctx->tk_effort + k_bt, ctx->d_effort_scaled_tmp, ctx->params[OQV7_PARAM_W_E].f32,
            ctx->d_z_in_tmp, ctx->d_g_mem_pre_tmp, ctx->d_ep_proj_tmp, ctx->d_lt_proj_tmp,
            ctx->d_zhat_tmp, ctx->params[OQV7_PARAM_W_E].grad, ctx->params[OQV7_PARAM_B_E].grad
        );

        __nv_bfloat16* q_in_k = ctx->tk_q_in_pad + k_bt_qin;
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_z, ctx->d_q_in_pad,
                ctx->d_g_mem_pre_tmp, q_in_k, ctx->params[OQV7_PARAM_W_GMEM].bf16,
                ctx->params[OQV7_PARAM_W_GMEM].grad, ctx->params[OQV7_PARAM_B_GMEM].grad,
                ctx->d_q_in_pad_tmp, 0, prec)) != 0) return rc;

        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_z, c.d_lt,
                ctx->d_lt_proj_tmp, ctx->tk_r_lt_raw + k_bt_lt, ctx->params[OQV7_PARAM_W_LT_OUT].bf16,
                ctx->params[OQV7_PARAM_W_LT_OUT].grad, nullptr,
                ctx->d_rlt_raw_tmp, 0, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_ltm_sparse_bwd(
                ctx, BT, c.h_lt, c.ltm_grid, ctx->d_pk_h, ctx->d_v_lt, c.ltm_top_m,
                ctx->tk_q_lt + k_bt_k,
                ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16,
                ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                ctx->tk_ltm_slot + k_bt_hm, ctx->tk_ltm_i + k_bt_hm,
                ctx->tk_ltm_j + k_bt_hm, ctx->tk_ltm_w + k_bt_hm,
                ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                ctx->params[OQV7_PARAM_LTM_K1].grad,
                ctx->params[OQV7_PARAM_LTM_K2].grad,
                ctx->params[OQV7_PARAM_LTM_VMEM].grad,
                ctx->ltm_row_touched)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_k, ctx->d_q_in_pad,
                ctx->d_qlt_tmp, q_in_k, ctx->params[OQV7_PARAM_W_QLT].bf16,
                ctx->params[OQV7_PARAM_W_QLT].grad, nullptr, ctx->d_q_in_pad_tmp, 1, prec)) != 0) return rc;

        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_z, c.d_v,
                ctx->d_ep_proj_tmp, ctx->tk_r_ep + k_bt_v, ctx->params[OQV7_PARAM_W_EP_OUT].bf16,
                ctx->params[OQV7_PARAM_W_EP_OUT].grad, nullptr,
                ctx->d_rep_tmp, 0, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_subquad_episodic_bwd(
                ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                c.window_size, c.landmark_stride, c.landmark_top_m, c.ep_mode,
                ctx->tk_q_ep + k_bt_k, active_k, active_v, active_lk, active_lv,
                ctx->params[OQV7_PARAM_LOG_DECAY].f32, ctx->params[OQV7_PARAM_B_NULL].f32,
                ctx->tk_r_ep + k_bt_v, ctx->tk_ep_stat + k_bt * c.h_ep,
                c.landmark_top_m > 0 ? (ctx->tk_ep_land_idx + k_bt_epm) : nullptr,
                ctx->d_rep_tmp, ctx->d_qep_tmp,
                ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                ctx->d_land_k_f32, ctx->d_land_v_f32,
                ctx->params[OQV7_PARAM_LOG_DECAY].grad,
                ctx->params[OQV7_PARAM_B_NULL].grad)) != 0) return rc;
        if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_qep_tmp, 1)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx(
                ctx, BT, c.d_k, ctx->d_q_in_pad,
                ctx->d_qep_tmp, q_in_k, ctx->params[OQV7_PARAM_W_QEP].bf16,
                ctx->params[OQV7_PARAM_W_QEP].grad, nullptr, ctx->d_q_in_pad_tmp, 1, prec)) != 0) return rc;

        k_add_slice_bf16<<<(int)(((size_t)BT * c.d_z + 255u) / 256u), 256, 0, ctx->stream>>>(
            BT, c.d_z, ctx->d_q_in_pad, c.d_z, ctx->d_zhat_tmp, ctx->d_q_in_pad_tmp
        );

        k_rms_norm_bwd_accum<<<BT, 256, 0, ctx->stream>>>(
            z_in_k, ctx->tk_inv_rms_z + k_bt,
            ctx->d_zhat_tmp, ctx->d_z_in_tmp, BT, c.d_z, c.d_z
        );
        std::swap(ctx->d_z_carry, ctx->d_z_in_tmp);
    }

    /* Accumulate Sensory Tape_0 grads INTO FP32 residual carry (holding dK_1, dV_1)! */
    if ((rc = finalize_tape_grads_accum(
            ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
            ctx->d_tape_k_f32, ctx->d_tape_v_f32,
            ctx->d_land_k_f32, ctx->d_land_v_f32,
            ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
            ctx->d_tape_k_bf16, ctx->d_tape_v_bf16)) != 0) return rc;
    if ((rc = linear_bwd_dw_dx(
            ctx, BT, c.d_k, c.d_mem, ctx->d_tape_k_bf16, ctx->u_bf16, ctx->params[OQV7_PARAM_W_K0].bf16,
            ctx->params[OQV7_PARAM_W_K0].grad, nullptr, ctx->d_u_tmp, 0, prec)) != 0) return rc;
    if ((rc = linear_bwd_dw_dx(
            ctx, BT, c.d_v, c.d_mem, ctx->d_tape_v_bf16, ctx->u_bf16, ctx->params[OQV7_PARAM_W_V0].bf16,
            ctx->params[OQV7_PARAM_W_V0].grad, nullptr, ctx->d_u_tmp, 1, prec)) != 0) return rc;
    if ((rc = linear_bwd_dw_dx(
            ctx, BT, c.d_z, c.d_mem, ctx->d_z_carry, ctx->u_bf16, ctx->params[OQV7_PARAM_W_SEED].bf16,
            ctx->params[OQV7_PARAM_W_SEED].grad, nullptr, ctx->d_u_tmp, 1, prec)) != 0) return rc;

    k_res_silu_bwd<<<(int)(((size_t)BT * c.d_mem + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->u_pre_bf16, ctx->d_u_tmp, ctx->d_u_pre_tmp, (size_t)BT * c.d_mem
    );
    if ((rc = linear_bwd_dw_dx(
            ctx, BT, c.d_mem, ctx->d_bind_pad,
            ctx->d_u_pre_tmp, ctx->bind_in_pad_bf16, ctx->params[OQV7_PARAM_W_BIND].bf16,
            ctx->params[OQV7_PARAM_W_BIND].grad, ctx->params[OQV7_PARAM_B_BIND].grad,
            ctx->d_bind_in_pad_tmp, 0, prec)) != 0) return rc;

    if ((rc = osai_quartz_v7_echo_phrase_bwd(
            ctx, B, T, c.n_scales, c.d_mem, ctx->d_bind_pad,
            ctx->e_bf16,
            ctx->params[OQV7_PARAM_CONV_W].f32,
            ctx->params[OQV7_PARAM_LOGIT_LAMBDA].f32,
            ctx->params[OQV7_PARAM_SCALE_MIX].f32,
            ctx->s_all_f32, ctx->d_bind_in_pad_tmp, ctx->d_u_tmp,
            ctx->d_e_f32,
            ctx->params[OQV7_PARAM_CONV_W].grad,
            ctx->params[OQV7_PARAM_LOGIT_LAMBDA].grad,
            ctx->params[OQV7_PARAM_SCALE_MIX].grad)) != 0) return rc;

    {
        const size_t total = (size_t)BT * c.d_mem;
        k_embed_bwd_accum<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_inputs, ctx->d_e_f32, ctx->params[OQV7_PARAM_EMBED].grad, BT, c.d_mem
        );
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_adamw_step(
    OsaiQuartzV7Ctx* ctx,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float max_grad_norm, float ltm_lr_mult, float expert_bias_lr
) {
    if (!ctx) return -1;
    ctx->step_count += 1;
    const double t_d = (double)ctx->step_count;
    const float inv_bc1 = (float)(1.0 / (1.0 - std::pow((double)beta1, t_d)));
    const float inv_bc2 = (float)(1.0 / (1.0 - std::pow((double)beta2, t_d)));
    const float ltm_mult = (ltm_lr_mult > 0.0f) ? ltm_lr_mult : 1.0f;

    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_metrics + 9, 0, sizeof(double), ctx->stream));
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
        const ParamTensor& p = ctx->params[i];
        if (p.phys_len == 0) continue;
        k_grad_sq_norm_f32<<<grid_1d(p.phys_len), 256, 0, ctx->stream>>>(
            p.grad, p.phys_len, ctx->d_metrics + 9
        );
    }
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
        const ParamTensor& p = ctx->params[i];
        if (p.phys_len == 0) continue;
        const float wd = p.apply_wd ? weight_decay : 0.0f;
        const float eff_lr = (i == OQV7_PARAM_LTM_K1 || i == OQV7_PARAM_LTM_K2 || i == OQV7_PARAM_LTM_VMEM)
            ? (lr * ltm_mult) : lr;
        if (i == OQV7_PARAM_LTM_VMEM) {
            const int blocks = (ctx->ltm_rows + 7) / 8;
            k_adamw_ltm_sparse_rows<<<blocks, 256, 0, ctx->stream>>>(
                p.f32, p.needs_bf16 ? p.bf16 : nullptr, p.grad, p.m, p.v,
                ctx->ltm_row_touched, ctx->ltm_row_step,
                ctx->ltm_rows, ctx->d_v_lt,
                eff_lr, beta1, beta2, eps, wd, max_grad_norm, ctx->d_metrics + 9
            );
        } else {
            const int blocks = (int)((p.phys_len + 255u) / 256u);
            k_adamw_update_f32_bf16<<<blocks, 256, 0, ctx->stream>>>(
                p.f32, p.needs_bf16 ? p.bf16 : nullptr, p.grad, p.m, p.v,
                p.phys_len, eff_lr, beta1, beta2, eps, wd, max_grad_norm,
                inv_bc1, inv_bc2, ctx->d_metrics + 9
            );
        }
    }
    /* DeepSeek-V3 aux-loss-free load-balance bias update (non-gradient, clamped [-4, 4]). */
    if (expert_bias_lr > 0.0f) {
        k_update_expert_bias<<<1, 32, 0, ctx->stream>>>(
            ctx->cfg.n_experts, expert_bias_lr, ctx->expert_load, ctx->expert_bias
        );
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* ============================================================================
 * Streaming 1-Token FSM Inference: O(W) Ring Buffer + O(T/C) Landmarks
 * ============================================================================ */

__global__ void k_echo_phrase_step_1tok(
    int n_scales, int d_mem, int d_bind_pad,
    const __nv_bfloat16* __restrict__ e,
    const float* __restrict__ conv_w,
    const float* __restrict__ logit_lambda,
    const float* __restrict__ scale_mix,
    float* __restrict__ e_hist,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ bind_in_pad
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_mem) return;
    const float et = __bfloat162float(e[d]);
    const float e1 = e_hist[0 * d_mem + d];
    const float e2 = e_hist[1 * d_mem + d];
    const float e3 = e_hist[2 * d_mem + d];
    const float pt = conv_w[0 * d_mem + d] * et
                   + conv_w[1 * d_mem + d] * e1
                   + conv_w[2 * d_mem + d] * e2
                   + conv_w[3 * d_mem + d] * e3;
    e_hist[2 * d_mem + d] = e2;
    e_hist[1 * d_mem + d] = e1;
    e_hist[0 * d_mem + d] = et;

    float ct = 0.0f;
    for (int s = 0; s < n_scales; ++s) {
        const float lam = sigmoid_f32(logit_lambda[s]);
        const float u = lam * state[s * d_mem + d] + (1.0f - lam) * et;
        state[s * d_mem + d] = u;
        ct += scale_mix[s * d_mem + d] * u;
    }
    bind_in_pad[d] = __float2bfloat16_rn(et);
    bind_in_pad[d_mem + d] = __float2bfloat16_rn(pt);
    bind_in_pad[2 * d_mem + d] = __float2bfloat16_rn(ct);
    const int pad_extra = d_bind_pad - 3 * d_mem;
    if (pad_extra > 0 && d < pad_extra) {
        bind_in_pad[3 * d_mem + d] = __float2bfloat16_rn(0.0f);
    }
}

/* Accumulate un-rotated K_raw_t / V_t into chunk partial sum; finalize landmark c once per C tokens. */
__global__ void __launch_bounds__(128) k_landmark_accum_step_1tok(
    int t, int C, int max_chunks, int H_ep, int d_k_h, int d_v_h,
    const float* __restrict__ inv_freq,
    const __nv_bfloat16* __restrict__ k_raw_t,
    const __nv_bfloat16* __restrict__ v_t,
    float* __restrict__ acc_k,
    float* __restrict__ acc_v,
    __nv_bfloat16* __restrict__ land_k_rot,
    __nv_bfloat16* __restrict__ land_v
) {
    const int h = blockIdx.x;
    if (h >= H_ep) return;
    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const bool finalize = (((t + 1) % C) == 0);
    const int c = t / C;
    const bool write_land = (finalize && c < max_chunks && land_k_rot && land_v);
    const float inv_c = 1.0f / (float)C;
    const int pos_land = c * C + (C >> 1);

    for (int d = threadIdx.x; d < d_v_h; d += blockDim.x) {
        const int idx = h * d_v_h + d;
        const float val = acc_v[idx] + __bfloat162float(v_t[idx]);
        if (finalize) {
            if (write_land) land_v[(size_t)c * d_v + idx] = __float2bfloat16_rn(val * inv_c);
            acc_v[idx] = 0.0f;
        } else {
            acc_v[idx] = val;
        }
    }

    const int half = d_k_h >> 1;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const int i0 = h * d_k_h + j;
        const int i1 = i0 + half;
        const float v0 = acc_k[i0] + __bfloat162float(k_raw_t[i0]);
        const float v1 = acc_k[i1] + __bfloat162float(k_raw_t[i1]);
        if (finalize) {
            if (write_land) {
                const float k0 = v0 * inv_c;
                const float k1 = v1 * inv_c;
                const float theta = (float)pos_land * inv_freq[j];
                float sn, cs;
                sincosf(theta, &sn, &cs);
                land_k_rot[(size_t)c * d_k + i0] = __float2bfloat16_rn(k0 * cs - k1 * sn);
                land_k_rot[(size_t)c * d_k + i1] = __float2bfloat16_rn(k0 * sn + k1 * cs);
            }
            acc_k[i0] = 0.0f;
            acc_k[i1] = 0.0f;
        } else {
            acc_k[i0] = v0;
            acc_k[i1] = v1;
        }
    }
}

__global__ void __launch_bounds__(256) k_subquad_episodic_1tok(
    int t, int W, int C, int max_chunks, int m_ep, int H_ep, int d_k_h, int d_v_h, int ep_mode,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ win_k,
    const __nv_bfloat16* __restrict__ win_v,
    const __nv_bfloat16* __restrict__ land_k,
    const __nv_bfloat16* __restrict__ land_v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    __nv_bfloat16* __restrict__ out_r
) {
    __shared__ float s_sel_sc[kMaxLandTopM];
    __shared__ int s_sel_idx[kMaxLandTopM];

    const int h = blockIdx.x;
    if (h >= H_ep || threadIdx.x >= 32) return;
    const int lane = threadIdx.x & 31;
    const int d_k = H_ep * d_k_h;
    const int d_v = H_ep * d_v_h;
    const float inv_sqrt_dk = rsqrtf((float)d_k_h);
    const float decay = expf(log_decay[h]);
    const float b_null_v = b_null[h];
    const __nv_bfloat16* q_row = q + h * d_k_h;

    const int win_start = max(0, t - W + 1);
    const int n_chunks_done = (t + 1) / C;
    const int n_elig = (m_ep > 0 && max_chunks > 0 && C > 0 && t >= W)
        ? min(n_chunks_done, min(max_chunks, (t - W + 1) / C)) : 0;

    int filled = 0;
    for (int c = 0; c < n_elig; ++c) {
        const __nv_bfloat16* klr = land_k + (size_t)c * d_k + h * d_k_h;
        float p = 0.0f;
        for (int d = lane; d < d_k_h; d += 32) p += __bfloat162float(q_row[d]) * __bfloat162float(klr[d]);
        const float sc = warp_reduce_sum(p) * inv_sqrt_dk - decay * (float)(t - (c * C + (C >> 1)));
        if (lane == 0) {
            if (filled < m_ep || better_pair(sc, c, s_sel_sc[m_ep - 1], s_sel_idx[m_ep - 1])) {
                int pos = (filled == m_ep) ? (m_ep - 1) : filled;
                if (filled < m_ep) filled += 1;
                while (pos > 0 && better_pair(sc, c, s_sel_sc[pos - 1], s_sel_idx[pos - 1])) {
                    s_sel_sc[pos] = s_sel_sc[pos - 1];
                    s_sel_idx[pos] = s_sel_idx[pos - 1];
                    --pos;
                }
                s_sel_sc[pos] = sc;
                s_sel_idx[pos] = c;
            }
        }
    }
    __syncwarp();
    const int n_sel = min(n_elig, m_ep);

    float m_i = b_null_v;
    float l_i = 1.0f;
    float o0 = 0.0f, o1 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f;
    if (d_k_h <= 64) {
        if (lane < d_k_h) q0 = __bfloat162float(q_row[lane]);
        if (lane + 32 < d_k_h) q1 = __bfloat162float(q_row[lane + 32]);
    }
    for (int s = win_start; s <= t; ++s) {
        const int rslot = s % W;
        const __nv_bfloat16* kr = win_k + (size_t)rslot * d_k + h * d_k_h;
        const __nv_bfloat16* vr = win_v + (size_t)rslot * d_v + h * d_v_h;
        float p = 0.0f;
        if (d_k_h <= 64) {
            if (lane < d_k_h) p += q0 * __bfloat162float(kr[lane]);
            if (lane + 32 < d_k_h) p += q1 * __bfloat162float(kr[lane + 32]);
        } else {
            for (int d = lane; d < d_k_h; d += 32) p += __bfloat162float(q_row[d]) * __bfloat162float(kr[d]);
        }
        const float sc = warp_reduce_sum(p) * inv_sqrt_dk - decay * (float)(t - s);
        if (ep_mode == OSAI_QUARTZ_V7_EP_NULL_SOFTMAX) {
            const float mn = fmaxf(m_i, sc);
            const float alpha = expf(m_i - mn);
            const float beta = expf(sc - mn);
            l_i = l_i * alpha + beta;
            if (d_v_h <= 64) {
                if (lane < d_v_h) o0 = o0 * alpha + beta * __bfloat162float(vr[lane]);
                if (lane + 32 < d_v_h) o1 = o1 * alpha + beta * __bfloat162float(vr[lane + 32]);
            }
            m_i = mn;
        } else {
            const float rv = sc + b_null_v;
            const float a = (rv > 0.0f) ? (rv * rv) : 0.0f;
            l_i += a;
            if (d_v_h <= 64) {
                if (lane < d_v_h) o0 += a * __bfloat162float(vr[lane]);
                if (lane + 32 < d_v_h) o1 += a * __bfloat162float(vr[lane + 32]);
            }
        }
    }
    for (int a_i = 0; a_i < n_sel; ++a_i) {
        const float sc = s_sel_sc[a_i];
        const int c = s_sel_idx[a_i];
        const __nv_bfloat16* vlr = land_v + (size_t)c * d_v + h * d_v_h;
        if (ep_mode == OSAI_QUARTZ_V7_EP_NULL_SOFTMAX) {
            const float mn = fmaxf(m_i, sc);
            const float alpha = expf(m_i - mn);
            const float beta = expf(sc - mn);
            l_i = l_i * alpha + beta;
            if (d_v_h <= 64) {
                if (lane < d_v_h) o0 = o0 * alpha + beta * __bfloat162float(vlr[lane]);
                if (lane + 32 < d_v_h) o1 = o1 * alpha + beta * __bfloat162float(vlr[lane + 32]);
            }
            m_i = mn;
        } else {
            const float rv = sc + b_null_v;
            const float a = (rv > 0.0f) ? (rv * rv) : 0.0f;
            l_i += a;
            if (d_v_h <= 64) {
                if (lane < d_v_h) o0 += a * __bfloat162float(vlr[lane]);
                if (lane + 32 < d_v_h) o1 += a * __bfloat162float(vlr[lane + 32]);
            }
        }
    }

    const float inv_l = 1.0f / l_i;
    __nv_bfloat16* out_row = out_r + h * d_v_h;
    if (d_v_h <= 64) {
        if (lane < d_v_h) out_row[lane] = __float2bfloat16_rn(o0 * inv_l);
        if (lane + 32 < d_v_h) out_row[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
    }
}

extern "C" int osai_quartz_v7_infer_reset(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return -1;
    ctx->infer_len = 0;
    ctx->infer_fallback_writes = 0;
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_e_hist, 0, (size_t)3 * ctx->cfg.d_mem * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_echo_state, 0, (size_t)ctx->cfg.n_scales * ctx->cfg.d_mem * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_land_acc_k0, 0, (size_t)ctx->cfg.d_k * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_land_acc_v0, 0, (size_t)ctx->cfg.d_v * sizeof(float), ctx->stream));
    if (ctx->cfg.k_bind > 0) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_land_acc_k1, 0, (size_t)ctx->cfg.d_k * sizeof(float), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_land_acc_v1, 0, (size_t)ctx->cfg.d_v * sizeof(float), ctx->stream));
    }
    if (ctx->cfg.k_bind2 > 0) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_land_acc_k2, 0, (size_t)ctx->cfg.d_k * sizeof(float), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_land_acc_v2, 0, (size_t)ctx->cfg.d_v * sizeof(float), ctx->stream));
    }
    return 0;
}

namespace {

int run_infer_encode_token(OsaiQuartzV7Ctx* ctx, uint32_t token_in, int* out_t) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    if (ctx->infer_len >= c.max_seq_len) return -10;
    if (token_in >= (uint32_t)c.vocab_size) return -11;
    const int t = ctx->infer_len;
    const int rslot = t % c.window_size;
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->inf_tok, &token_in, sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    k_embed_fwd<<<(c.d_mem + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->inf_tok, ctx->params[OQV7_PARAM_EMBED].bf16, ctx->inf_e, 1, c.d_mem
    );
    k_echo_phrase_step_1tok<<<(c.d_mem + 127) / 128, 128, 0, ctx->stream>>>(
        c.n_scales, c.d_mem, ctx->d_bind_pad, ctx->inf_e,
        ctx->params[OQV7_PARAM_CONV_W].f32,
        ctx->params[OQV7_PARAM_LOGIT_LAMBDA].f32,
        ctx->params[OQV7_PARAM_SCALE_MIX].f32,
        ctx->inf_e_hist, ctx->inf_echo_state, ctx->inf_bind_in_pad
    );
    int rc = 0;
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_mem, ctx->d_bind_pad, ctx->inf_bind_in_pad,
            ctx->params[OQV7_PARAM_W_BIND].bf16, ctx->params[OQV7_PARAM_B_BIND].f32, ctx->inf_u_pre, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    k_res_silu_fwd<<<(c.d_mem + 255) / 256, 256, 0, ctx->stream>>>(ctx->inf_e, ctx->inf_u_pre, ctx->inf_u, (size_t)c.d_mem);
    __nv_bfloat16* k0_dst = ctx->inf_win_k0 + (size_t)rslot * c.d_k;
    __nv_bfloat16* v0_dst = ctx->inf_win_v0 + (size_t)rslot * c.d_v;
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_k, c.d_mem, ctx->inf_u,
            ctx->params[OQV7_PARAM_W_K0].bf16, nullptr, ctx->inf_k_raw_cur, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_v, c.d_mem, ctx->inf_u,
            ctx->params[OQV7_PARAM_W_V0].bf16, nullptr, ctx->inf_v_cur, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    OQ7_CUDA_CHECK(cudaMemcpyAsync(k0_dst, ctx->inf_k_raw_cur, (size_t)c.d_k * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpyAsync(v0_dst, ctx->inf_v_cur, (size_t)c.d_v * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
    /* Update landmarks from UN-ROTATED k0_dst/v0_dst before rotating k0_dst at pos t! */
    k_landmark_accum_step_1tok<<<c.h_ep, 128, 0, ctx->stream>>>(
        t, c.landmark_stride, ctx->max_chunks, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
        ctx->rope_inv_freq, k0_dst, v0_dst,
        ctx->inf_land_acc_k0, ctx->inf_land_acc_v0,
        ctx->inf_land_k0, ctx->inf_land_v0
    );
    const int half = ctx->d_k_h_ep >> 1;
    k_rope_half_pos_bf16<<<c.h_ep, half <= 32 ? 32 : 64, 0, ctx->stream>>>(t, c.h_ep, ctx->d_k_h_ep, ctx->rope_inv_freq, k0_dst);
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_z, c.d_mem, ctx->inf_u,
            ctx->params[OQV7_PARAM_W_SEED].bf16, nullptr, ctx->inf_z_cur, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    ctx->infer_len += 1;
    *out_t = t;
    return 0;
}

int write_infer_residual_tape(OsaiQuartzV7Ctx* ctx, int stage, int t) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int half = ctx->d_k_h_ep >> 1;
    const int rope_threads = (half <= 32) ? 32 : 64;
    const int rslot = t % c.window_size;
    const int wk_id = (stage == 1) ? OQV7_PARAM_W_K1 : OQV7_PARAM_W_K2;
    const int wv_id = (stage == 1) ? OQV7_PARAM_W_V1 : OQV7_PARAM_W_V2;
    __nv_bfloat16* k_dst = (stage == 1 ? ctx->inf_win_k1 : ctx->inf_win_k2) + (size_t)rslot * c.d_k;
    __nv_bfloat16* v_dst = (stage == 1 ? ctx->inf_win_v1 : ctx->inf_win_v2) + (size_t)rslot * c.d_v;
    float* acc_k = (stage == 1) ? ctx->inf_land_acc_k1 : ctx->inf_land_acc_k2;
    float* acc_v = (stage == 1) ? ctx->inf_land_acc_v1 : ctx->inf_land_acc_v2;
    __nv_bfloat16* lk = (stage == 1) ? ctx->inf_land_k1 : ctx->inf_land_k2;
    __nv_bfloat16* lv = (stage == 1) ? ctx->inf_land_v1 : ctx->inf_land_v2;
    int rc = 0;
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_k, c.d_z, ctx->inf_z_hat,
            ctx->params[wk_id].bf16, nullptr, k_dst, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    k_add_bf16_inplace<<<(c.d_k + 255) / 256, 256, 0, ctx->stream>>>(ctx->inf_k_raw_cur, k_dst, (size_t)c.d_k);
    OQ7_CUDA_CHECK(cudaMemcpyAsync(k_dst, ctx->inf_k_raw_cur, (size_t)c.d_k * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_v, c.d_z, ctx->inf_z_hat,
            ctx->params[wv_id].bf16, nullptr, v_dst, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    k_add_bf16_inplace<<<(c.d_v + 255) / 256, 256, 0, ctx->stream>>>(v_dst, ctx->inf_v_cur, (size_t)c.d_v);
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->inf_v_cur, v_dst, (size_t)c.d_v * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
    k_landmark_accum_step_1tok<<<c.h_ep, 128, 0, ctx->stream>>>(
        t, c.landmark_stride, ctx->max_chunks, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
        ctx->rope_inv_freq, k_dst, v_dst, acc_k, acc_v, lk, lv
    );
    k_rope_half_pos_bf16<<<c.h_ep, rope_threads, 0, ctx->stream>>>(t, c.h_ep, ctx->d_k_h_ep, ctx->rope_inv_freq, k_dst);
    return 0;
}

int run_infer_one_tick(OsaiQuartzV7Ctx* ctx, int k, int t, int max_infer_ticks) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    int rc = 0;
    const int half = ctx->d_k_h_ep >> 1;
    const int rope_threads = (half <= 32) ? 32 : 64;
    const int halt_k0 = (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind;

    k_rms_norm_fwd<<<1, 256, 0, ctx->stream>>>(ctx->inf_z_cur, ctx->inf_z_hat, ctx->inf_inv_rms, 1, c.d_z, c.rms_eps);

    const int tape_stage = (c.k_bind2 > 0 && k >= c.k_bind2) ? 2 : ((c.k_bind > 0 && k >= c.k_bind) ? 1 : 0);
    const __nv_bfloat16* act_wk = (tape_stage == 2) ? ctx->inf_win_k2 : ((tape_stage == 1) ? ctx->inf_win_k1 : ctx->inf_win_k0);
    const __nv_bfloat16* act_wv = (tape_stage == 2) ? ctx->inf_win_v2 : ((tape_stage == 1) ? ctx->inf_win_v1 : ctx->inf_win_v0);
    const __nv_bfloat16* act_lk = (tape_stage == 2) ? ctx->inf_land_k2 : ((tape_stage == 1) ? ctx->inf_land_k1 : ctx->inf_land_k0);
    const __nv_bfloat16* act_lv = (tape_stage == 2) ? ctx->inf_land_v2 : ((tape_stage == 1) ? ctx->inf_land_v1 : ctx->inf_land_v0);

    k_pack_q_in<<<1, 256, 0, ctx->stream>>>(1, c.d_z, c.d_phase, ctx->d_q_in_pad, k, c.k_ref_phase, ctx->inf_z_hat, ctx->inf_q_in_pad);
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_k, ctx->d_q_in_pad, ctx->inf_q_in_pad,
            ctx->params[OQV7_PARAM_W_QEP].bf16, nullptr, ctx->inf_q_ep, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    k_rope_half_pos_bf16<<<c.h_ep, rope_threads, 0, ctx->stream>>>(t, c.h_ep, ctx->d_k_h_ep, ctx->rope_inv_freq, ctx->inf_q_ep);
    k_subquad_episodic_1tok<<<c.h_ep, 32, 0, ctx->stream>>>(
        t, c.window_size, c.landmark_stride, ctx->max_chunks, c.landmark_top_m,
        c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep, c.ep_mode,
        ctx->inf_q_ep, act_wk, act_wv, act_lk, act_lv,
        ctx->params[OQV7_PARAM_LOG_DECAY].f32, ctx->params[OQV7_PARAM_B_NULL].f32,
        ctx->inf_r_ep
    );
    k_effort_fwd<<<1, 256, 0, ctx->stream>>>(
        1, c.d_z, c.d_phase, k, c.k_ref_phase,
        ctx->inf_z_hat, ctx->params[OQV7_PARAM_W_E].f32, ctx->params[OQV7_PARAM_B_E].f32, ctx->inf_effort
    );
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_k, ctx->d_q_in_pad, ctx->inf_q_in_pad,
            ctx->params[OQV7_PARAM_W_QLT].bf16, nullptr, ctx->inf_q_lt, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    if ((rc = osai_quartz_v7_ltm_sparse_fwd(
            ctx, 1, c.h_lt, c.ltm_grid, ctx->d_pk_h, ctx->d_v_lt, c.ltm_top_m, ctx->cand_w,
            ctx->inf_q_lt, ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16,
            ctx->params[OQV7_PARAM_LTM_VMEM].bf16, ctx->inf_r_lt_raw,
            ctx->inf_ltm_slot, ctx->inf_ltm_i, ctx->inf_ltm_j, ctx->inf_ltm_w)) != 0) return rc;

    /* Decoupled Memory Assimilation */
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_z, c.d_v, ctx->inf_r_ep,
            ctx->params[OQV7_PARAM_W_EP_OUT].bf16, nullptr, ctx->inf_ep_proj, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_z, c.d_lt, ctx->inf_r_lt_raw,
            ctx->params[OQV7_PARAM_W_LT_OUT].bf16, nullptr, ctx->inf_lt_proj, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_z, ctx->d_q_in_pad, ctx->inf_q_in_pad,
            ctx->params[OQV7_PARAM_W_GMEM].bf16, ctx->params[OQV7_PARAM_B_GMEM].f32, ctx->inf_g_mem_pre, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    k_mem_assim_fwd<<<1, 256, 0, ctx->stream>>>(
        1, c.d_z, ctx->inf_z_cur, ctx->inf_ep_proj, ctx->inf_lt_proj, ctx->inf_g_mem_pre,
        ctx->inf_effort, ctx->inf_g_mem, ctx->inf_z_mem
    );
    k_rms_norm_fwd<<<1, 256, 0, ctx->stream>>>(ctx->inf_z_mem, ctx->inf_z_mem_hat, ctx->inf_inv_rms_zmem, 1, c.d_z, c.rms_eps);
    k_pack_q_in<<<1, 256, 0, ctx->stream>>>(1, c.d_z, c.d_phase, ctx->d_inp_pad, k, c.k_ref_phase, ctx->inf_z_mem_hat, ctx->inf_inp_pad);

    /* Sparse Top-K routed cognitive sub-circuits: ZERO work on dormant experts! */
    {
        unsigned long long* lt_tk = (k < c.k_max) ? (ctx->expert_load_tick + (size_t)k * c.n_experts) : nullptr;
        #define OQ7_LAUNCH_R1(KK) \
            k_router_fwd_1tok<KK><<<1, 32, 0, ctx->stream>>>( \
                c.n_experts, ctx->d_inp, ctx->d_inp_pad, ctx->inf_inp_pad, \
                ctx->params[OQV7_PARAM_W_ROUTER].f32, ctx->params[OQV7_PARAM_B_ROUTER].f32, \
                ctx->expert_bias, ctx->inf_moe_idx, ctx->inf_moe_w, ctx->expert_load, lt_tk)
        switch (c.top_k_exp) {
            case 1: OQ7_LAUNCH_R1(1); break;
            case 2: OQ7_LAUNCH_R1(2); break;
            case 3: OQ7_LAUNCH_R1(3); break;
            case 4: OQ7_LAUNCH_R1(4); break;
            default: return -2;
        }
        #undef OQ7_LAUNCH_R1
        OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->h_inf_moe_idx_pin, ctx->inf_moe_idx, (size_t)c.top_k_exp * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream));
        if (c.d_shared > 0) {
            if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, ctx->d_sh_gu, ctx->d_inp_pad, ctx->inf_inp_pad,
                    ctx->params[OQV7_PARAM_W_SH1].bf16, ctx->params[OQV7_PARAM_B_SH1].f32, ctx->inf_sh_gu_pre, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
            k_swiglu_fwd<<<(c.d_shared + 255) / 256, 256, 0, ctx->stream>>>(1, c.d_shared, ctx->inf_sh_gu_pre, ctx->inf_sh_h);
            if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_z, c.d_shared, ctx->inf_sh_h,
                    ctx->params[OQV7_PARAM_W_SH2].bf16, ctx->params[OQV7_PARAM_B_SH2].f32, ctx->inf_cand_pre, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
        } else {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_cand_pre, 0, (size_t)c.d_z * sizeof(__nv_bfloat16), ctx->stream));
        }
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

        const size_t wc1_stride = (size_t)ctx->d_exp_gu * ctx->d_inp_pad;
        const size_t wc2_stride = (size_t)c.d_z * c.d_exp;
        for (int j = 0; j < c.top_k_exp; ++j) {
            const int e = ctx->h_inf_moe_idx_pin[j];
            if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, ctx->d_exp_gu, ctx->d_inp_pad, ctx->inf_inp_pad,
                    ctx->params[OQV7_PARAM_W_C1].bf16 + (size_t)e * wc1_stride,
                    ctx->params[OQV7_PARAM_B_C1].f32 + (size_t)e * ctx->d_exp_gu,
                    ctx->inf_moe_gu_pre, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
            k_swiglu_fwd<<<(c.d_exp + 255) / 256, 256, 0, ctx->stream>>>(1, c.d_exp, ctx->inf_moe_gu_pre, ctx->inf_moe_h);
            if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_z, c.d_exp, ctx->inf_moe_h,
                    ctx->params[OQV7_PARAM_W_C2].bf16 + (size_t)e * wc2_stride,
                    ctx->params[OQV7_PARAM_B_C2].f32 + (size_t)e * c.d_z,
                    ctx->inf_moe_out, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
            k_weighted_accum_bf16<<<(c.d_z + 255) / 256, 256, 0, ctx->stream>>>(
                c.d_z, ctx->inf_cand_pre, ctx->inf_moe_out, ctx->inf_moe_w + j
            );
        }
    }
    if ((rc = osai_quartz_v7_linear_fwd(ctx, 1, c.d_z, ctx->d_inp_pad, ctx->inf_inp_pad,
            ctx->params[OQV7_PARAM_W_G].bf16, ctx->params[OQV7_PARAM_B_G].f32, ctx->inf_gate_pre, OSAI_QUARTZ_V7_PREC_BF16)) != 0) return rc;
    k_ode_softcap_fwd<<<1, 256, 0, ctx->stream>>>(
        1, c.d_z, c.settle_eps,
        ctx->inf_z_cur, ctx->inf_z_mem, ctx->inf_cand_pre, ctx->inf_gate_pre,
        ctx->inf_cand, ctx->inf_gate, ctx->inf_dz, ctx->inf_z_nxt,
        ctx->inf_dz_norm, ctx->inf_z_norm, ctx->inf_settle
    );

    /* Zero-Skew Tape Consolidation BEFORE pop gate evaluation! */
    const bool write_t1 = (c.k_bind > 0 && k == c.k_bind - 1);
    const bool write_t2 = (c.k_bind2 > 0 && k == c.k_bind2 - 1);
    const bool need_z_out_hat = (k >= halt_k0 || write_t1 || write_t2);
    if (need_z_out_hat) {
        k_rms_norm_fwd<<<1, 256, 0, ctx->stream>>>(ctx->inf_z_nxt, ctx->inf_z_hat, ctx->inf_inv_rms, 1, c.d_z, c.rms_eps);
    }
    if (write_t1) {
        if ((rc = write_infer_residual_tape(ctx, 1, t)) != 0) return rc;
    }
    if (write_t2) {
        if ((rc = write_infer_residual_tape(ctx, 2, t)) != 0) return rc;
    }
    const int can_pop = (k >= halt_k0 && k + 1 < max_infer_ticks) ? 1 : 0;
    const int is_last = (k + 1 == max_infer_ticks) ? 1 : 0;
    if (k >= halt_k0) {
        k_fire_hazard_and_gain_fwd<<<1, 256, 0, ctx->stream>>>(
            1, c.d_z, c.d_phase, k, c.k_ref_phase, can_pop, is_last, 0,
            ctx->inf_z_hat, ctx->inf_settle,
            ctx->params[OQV7_PARAM_W_POP].f32, ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
            ctx->params[OQV7_PARAM_B_POP].f32, ctx->params[OQV7_PARAM_OUT_GAIN].f32,
            nullptr, ctx->inf_hazard
        );
    } else {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->inf_hazard, 0, sizeof(float), ctx->stream));
    }
    return 0;
}

int run_infer_readout(OsaiQuartzV7Ctx* ctx, float* host_logits_out, uint32_t* out_best_tok) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const __nv_bfloat16* w_out_bf16 = c.tie_embed ? ctx->params[OQV7_PARAM_EMBED].bf16 : ctx->params[OQV7_PARAM_W_OUT].bf16;
    k_rms_norm_fwd<<<1, 256, 0, ctx->stream>>>(ctx->inf_z_cur, ctx->inf_z_hat, ctx->inf_inv_rms, 1, c.d_z, c.rms_eps);
    k_fire_hazard_and_gain_fwd<<<1, 256, 0, ctx->stream>>>(
        1, c.d_z, c.d_phase, 0, c.k_ref_phase, 0, 0, 1,
        ctx->inf_z_hat, ctx->inf_settle,
        ctx->params[OQV7_PARAM_W_POP].f32, ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
        ctx->params[OQV7_PARAM_B_POP].f32, ctx->params[OQV7_PARAM_OUT_GAIN].f32,
        ctx->inf_out_h, nullptr
    );
    int rc = osai_quartz_v7_linear_fwd(ctx, 1, c.vocab_size, c.d_z, ctx->inf_out_h,
        w_out_bf16, ctx->params[OQV7_PARAM_B_OUT].f32, ctx->inf_logits, OSAI_QUARTZ_V7_PREC_BF16);
    if (rc != 0) return rc;
    k_bf16_to_f32<<<(c.vocab_size + 255) / 256, 256, 0, ctx->stream>>>(ctx->inf_logits, ctx->inf_logits_f32, (size_t)c.vocab_size);
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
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

extern "C" uint64_t osai_quartz_v7_infer_fallback_count(const OsaiQuartzV7Ctx* ctx) {
    return ctx ? ctx->infer_fallback_writes : 0;
}

extern "C" int osai_quartz_v7_infer_step(
    OsaiQuartzV7Ctx* ctx,
    uint32_t token_in,
    int max_infer_ticks,
    OsaiQuartzV7PopResult* out_res,
    float* host_out_logits
) {
    if (!ctx || !out_res || max_infer_ticks <= 0) return -1;
    int t = 0;
    int rc = run_infer_encode_token(ctx, token_in, &t);
    if (rc != 0) return rc;

    const int halt_k0 = (ctx->cfg.k_bind2 > 0) ? (ctx->cfg.k_bind2 - 1) : ctx->cfg.k_bind;
    float survival = 1.0f;
    float effort_sum = 0.0f;
    float last_settle = 0.0f;
    float last_hazard = 0.0f;
    int ticks_used = 0;

    bool wrote_tape1 = (ctx->cfg.k_bind <= 0);
    bool wrote_tape2 = (ctx->cfg.k_bind2 <= 0);
    for (int k = 0; k < max_infer_ticks; ++k) {
        if ((rc = run_infer_one_tick(ctx, k, t, max_infer_ticks)) != 0) return rc;
        if (ctx->cfg.k_bind > 0 && k == ctx->cfg.k_bind - 1) wrote_tape1 = true;
        if (ctx->cfg.k_bind2 > 0 && k == ctx->cfg.k_bind2 - 1) wrote_tape2 = true;
        std::swap(ctx->inf_z_cur, ctx->inf_z_nxt);
        float ef = 0.0f, st = 0.0f, hz = 0.0f;
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        OQ7_CUDA_CHECK(cudaMemcpy(&ef, ctx->inf_effort, sizeof(float), cudaMemcpyDeviceToHost));
        OQ7_CUDA_CHECK(cudaMemcpy(&st, ctx->inf_settle, sizeof(float), cudaMemcpyDeviceToHost));
        OQ7_CUDA_CHECK(cudaMemcpy(&hz, ctx->inf_hazard, sizeof(float), cudaMemcpyDeviceToHost));
        effort_sum += ef;
        last_settle = st;
        last_hazard = hz;
        ticks_used = k + 1;
        if (k >= halt_k0) {
            survival *= (1.0f - hz);
            if (1.0f - survival >= ctx->cfg.pop_threshold) break;
        }
    }
    /* Under Zero-Skew 3-Stage Tape Ordering (halt_k0 >= k_bind2 - 1 >= k_bind), this NEVER fires
     * for any max_infer_ticks >= halt_k0 + 1; kept only if caller manually truncates max_infer_ticks < k_bind2. */
    if (!wrote_tape1 || !wrote_tape2) {
        ctx->infer_fallback_writes += 1;
        k_rms_norm_fwd<<<1, 256, 0, ctx->stream>>>(ctx->inf_z_cur, ctx->inf_z_hat, ctx->inf_inv_rms, 1, ctx->cfg.d_z, ctx->cfg.rms_eps);
        if (!wrote_tape1) {
            if ((rc = write_infer_residual_tape(ctx, 1, t)) != 0) return rc;
        }
        if (!wrote_tape2) {
            if ((rc = write_infer_residual_tape(ctx, 2, t)) != 0) return rc;
        }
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

extern "C" int osai_quartz_v7_infer_step_trace(
    OsaiQuartzV7Ctx* ctx,
    uint32_t token_in,
    int n_ticks,
    float* host_z_next,
    float* host_effort,
    float* host_settle,
    float* host_hazard,
    float* host_logits
) {
    if (!ctx || n_ticks <= 0) return -1;
    const OsaiQuartzV7Config& c = ctx->cfg;
    int t = 0;
    int rc = run_infer_encode_token(ctx, token_in, &t);
    if (rc != 0) return rc;

    __nv_bfloat16* z_bf = static_cast<__nv_bfloat16*>(std::malloc((size_t)c.d_z * sizeof(__nv_bfloat16)));
    if (!z_bf) return -3;

    bool wrote_tape1 = (c.k_bind <= 0);
    bool wrote_tape2 = (c.k_bind2 <= 0);
    for (int k = 0; k < n_ticks; ++k) {
        if ((rc = run_infer_one_tick(ctx, k, t, n_ticks)) != 0) { std::free(z_bf); return rc; }
        if (c.k_bind > 0 && k == c.k_bind - 1) wrote_tape1 = true;
        if (c.k_bind2 > 0 && k == c.k_bind2 - 1) wrote_tape2 = true;
        std::swap(ctx->inf_z_cur, ctx->inf_z_nxt);
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        if (host_effort) OQ7_CUDA_CHECK(cudaMemcpy(&host_effort[k], ctx->inf_effort, sizeof(float), cudaMemcpyDeviceToHost));
        if (host_settle) OQ7_CUDA_CHECK(cudaMemcpy(&host_settle[k], ctx->inf_settle, sizeof(float), cudaMemcpyDeviceToHost));
        if (host_hazard) OQ7_CUDA_CHECK(cudaMemcpy(&host_hazard[k], ctx->inf_hazard, sizeof(float), cudaMemcpyDeviceToHost));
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
    if (!wrote_tape1 || !wrote_tape2) {
        ctx->infer_fallback_writes += 1;
        k_rms_norm_fwd<<<1, 256, 0, ctx->stream>>>(ctx->inf_z_cur, ctx->inf_z_hat, ctx->inf_inv_rms, 1, c.d_z, c.rms_eps);
        if (!wrote_tape1) {
            if ((rc = write_infer_residual_tape(ctx, 1, t)) != 0) { std::free(z_bf); return rc; }
        }
        if (!wrote_tape2) {
            if ((rc = write_infer_residual_tape(ctx, 2, t)) != 0) { std::free(z_bf); return rc; }
        }
    }
    std::free(z_bf);
    return 0;
}

/* ============================================================================
 * Raw Device Memory Helpers
 * ============================================================================ */

extern "C" void* osai_quartz_v7_dev_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, align256_sz(bytes)) != cudaSuccess) return nullptr;
    cudaMemset(p, 0, align256_sz(bytes));
    cudaStreamSynchronize(nullptr);
    return p;
}

extern "C" void osai_quartz_v7_dev_free(void* ptr) {
    if (ptr) {
        cudaDeviceSynchronize();
        cudaFree(ptr);
    }
}

extern "C" int osai_quartz_v7_h2d(void* dst_dev, const void* src_host, size_t bytes) {
    if (bytes == 0) return 0;
    OQ7_CUDA_CHECK(cudaDeviceSynchronize());
    OQ7_CUDA_CHECK(cudaMemcpy(dst_dev, src_host, bytes, cudaMemcpyHostToDevice));
    OQ7_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return 0;
}

extern "C" int osai_quartz_v7_d2h(void* dst_host, const void* src_dev, size_t bytes) {
    if (bytes == 0) return 0;
    OQ7_CUDA_CHECK(cudaDeviceSynchronize());
    OQ7_CUDA_CHECK(cudaMemcpy(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost));
    OQ7_CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return 0;
}

extern "C" int osai_quartz_v7_f32_to_bf16(OsaiQuartzV7Ctx* ctx, const float* src_f32, void* dst_bf16, size_t n) {
    if (!ctx || n == 0) return 0;
    k_f32_to_bf16<<<(int)((n + 255u) / 256u), 256, 0, ctx->stream>>>(
        src_f32, static_cast<__nv_bfloat16*>(dst_bf16), n
    );
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_bf16_to_f32(OsaiQuartzV7Ctx* ctx, const void* src_bf16, float* dst_f32, size_t n) {
    if (!ctx || n == 0) return 0;
    k_bf16_to_f32<<<(int)((n + 255u) / 256u), 256, 0, ctx->stream>>>(
        static_cast<const __nv_bfloat16*>(src_bf16), dst_f32, n
    );
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_dev_memset_zero(OsaiQuartzV7Ctx* ctx, void* dst_dev, size_t bytes) {
    if (!ctx || !dst_dev || bytes == 0) return 0;
    OQ7_CUDA_CHECK(cudaMemsetAsync(dst_dev, 0, bytes, ctx->stream));
    return 0;
}

extern "C" int osai_quartz_v7_moe_unit_fwd_bwd(
    OsaiQuartzV7Ctx* ctx,
    int BT,
    const void* inp_pad_bf16,
    const void* d_cand_raw_bf16,
    void* cand_raw_out_bf16,
    void* d_inp_pad_out_bf16,
    int precision
) {
    if (!ctx || !inp_pad_bf16 || !d_cand_raw_bf16 || !cand_raw_out_bf16 || !d_inp_pad_out_bf16) return -1;
    if (BT <= 0 || BT > ctx->max_bt) return -2;
    const __nv_bfloat16* inp_k = static_cast<const __nv_bfloat16*>(inp_pad_bf16);
    const __nv_bfloat16* d_cand = static_cast<const __nv_bfloat16*>(d_cand_raw_bf16);
    __nv_bfloat16* cand_out = static_cast<__nv_bfloat16*>(cand_raw_out_bf16);
    __nv_bfloat16* d_inp_out = static_cast<__nv_bfloat16*>(d_inp_pad_out_bf16);
    __nv_bfloat16* sh_gu = (ctx->cfg.d_shared > 0) ? ctx->tk_sh_gu_pre : nullptr;
    int rc = moe_fwd_tick(ctx, 0, BT, inp_k, sh_gu, cand_out, precision);
    if (rc != 0) return rc;
    OQ7_CUDA_CHECK(cudaMemsetAsync(d_inp_out, 0, (size_t)BT * ctx->d_inp_pad * sizeof(__nv_bfloat16), ctx->stream));
    rc = moe_bwd_tick(ctx, 0, BT, inp_k, sh_gu, d_cand, d_inp_out, precision);
    if (rc != 0) return rc;
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_quartz_v7_probe_cublaslt_fp8(int M, int N, int K) {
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
