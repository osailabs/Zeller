#include "osai_quartz_v7.h"
#include "quartz_v7_moe_fp8.cuh"
#include "quartz_v7_sub1x.cuh"
#include "quartz_v7_ltm_tc.cuh"
#include "quartz_v7_ep_tc.cuh"
#include "quartz_v7_selbwd.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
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
constexpr int kCtxLtCacheSize = 512;
constexpr int kMaxEchoScales = 16;
constexpr int kMaxLandTopM = 32;
constexpr int kMaxDevCache = 64;
constexpr int kLtmKeyParts = 16;
constexpr int kLtmValParts = 8;
constexpr int kCeChunkTok = 2048;
constexpr int kLtmBcLutLen = 1024;

__device__ __forceinline__ void red_global_add_f32_oq7(float* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2_oq7(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    __nv_bfloat162 p = __float22bfloat162_rn(make_float2(lo, hi));
    uint32_t out;
    std::memcpy(&out, &p, sizeof(out));
    return out;
#endif
}

static std::atomic<int> g_dev_sm_count[kMaxDevCache];

static inline int get_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 48;
    if (dev >= 0 && dev < kMaxDevCache) {
        int cached = g_dev_sm_count[dev].load(std::memory_order_relaxed);
        if (cached > 0) return cached;
        int sm = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
            g_dev_sm_count[dev].store(sm, std::memory_order_relaxed);
            return sm;
        }
        return 48;
    }
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) return sm;
    return 48;
}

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
    int ta, tb, beta_one;
    bool operator==(const PlanKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k && prec == o.prec &&
               ta == o.ta && tb == o.tb && beta_one == o.beta_one;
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
    h ^= (uint32_t)(k.prec * 131 + k.ta * 17 + k.tb * 3 + k.beta_one * 43) * 668265263u;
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

__global__ void __launch_bounds__(256) k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n4 = n >> 2;
    if (is_aligned(src, 16u) && is_aligned(dst, 8u)) {
        if (tid < n4) {
            const float4 v = reinterpret_cast<const float4*>(src)[tid];
            uint2 out;
            out.x = pack_bf16x2_oq7(v.x, v.y);
            out.y = pack_bf16x2_oq7(v.z, v.w);
            reinterpret_cast<uint2*>(dst)[tid] = out;
        } else if (tid >= n4 && (n4 << 2) + (tid - n4) < n) {
            const size_t i = (n4 << 2) + (tid - n4);
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    } else if (tid < n) {
        dst[tid] = __float2bfloat16_rn(src[tid]);
    }
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void __launch_bounds__(256) k_accum_bf16_to_f32(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n4 = n >> 2;
    if (is_aligned(dst, 16u) && is_aligned(src, 8u)) {
        if (tid < n4) {
            const uint2 raw = reinterpret_cast<const uint2*>(src)[tid];
            __nv_bfloat162 p0, p1;
            std::memcpy(&p0, &raw.x, 4);
            std::memcpy(&p1, &raw.y, 4);
            const float2 f0 = __bfloat1622float2(p0);
            const float2 f1 = __bfloat1622float2(p1);
            float4* dp = reinterpret_cast<float4*>(dst) + tid;
            float4 prev = *dp;
            prev.x += f0.x; prev.y += f0.y; prev.z += f1.x; prev.w += f1.y;
            *dp = prev;
        } else if (tid >= n4 && (n4 << 2) + (tid - n4) < n) {
            const size_t i = (n4 << 2) + (tid - n4);
            dst[i] += __bfloat162float(src[i]);
        }
    } else if (tid < n) {
        dst[tid] += __bfloat162float(src[tid]);
    }
}

__global__ void __launch_bounds__(256) k_add_bf16_inplace(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n8 = n >> 3;
    if (is_aligned(dst, 16u) && is_aligned(src, 16u)) {
        if (tid < n8) {
            uint4* dp = reinterpret_cast<uint4*>(dst) + tid;
            const uint4 d = *dp;
            const uint4 s = reinterpret_cast<const uint4*>(src)[tid];
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&d);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&s);
            uint4 out;
            uint32_t* op = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 df = __bfloat1622float2(db[i]);
                const float2 sf = __bfloat1622float2(sb[i]);
                op[i] = pack_bf16x2_oq7(df.x + sf.x, df.y + sf.y);
            }
            *dp = out;
        } else if (tid >= n8 && (n8 << 3) + (tid - n8) < n) {
            const size_t i = (n8 << 3) + (tid - n8);
            dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
        }
    } else if (tid < n) {
        dst[tid] = __float2bfloat16_rn(__bfloat162float(dst[tid]) + __bfloat162float(src[tid]));
    }
}

__global__ void __launch_bounds__(256) k_add_slice_bf16(
    int BT, int dst_stride, int src_stride, int width,
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src
) {
    if (width == 256 && dst_stride == 256 && ((src_stride & 7) == 0) && is_aligned(dst, 16u) && is_aligned(src, 16u)) {
        const int lane = threadIdx.x & 31;
        const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
        if (bt >= BT) return;
        uint4* dp = reinterpret_cast<uint4*>(dst + (size_t)bt * 256u) + lane;
        const uint4 d = *dp;
        const uint4 s = __ldg(reinterpret_cast<const uint4*>(src + (size_t)bt * src_stride) + lane);
        const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&d);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&s);
        uint4 out;
        uint32_t* op = reinterpret_cast<uint32_t*>(&out);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 df = __bfloat1622float2(db[i]);
            const float2 sf = __bfloat1622float2(sb[i]);
            op[i] = pack_bf16x2_oq7(df.x + sf.x, df.y + sf.y);
        }
        *dp = out;
        return;
    }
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
        const int m_stride = (int)gridDim.y * 8;
        for (int m = (int)blockIdx.y * 8 + warp; m < M; m += m_stride) {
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
        if (s != 0.0f) {
            if (gridDim.y > 1) atomicAdd(&dst[n], s);
            else dst[n] += s;
        }
    }
}

inline dim3 grid_col_sum(int M, int N) {
    int gx = (N + 31) / 32;
    int gy = (M + 1023) / 1024;
    if (gy < 1) gy = 1;
    if (gy > 16) gy = 16;
    if (gx >= 64 && gy > 4) gy = 4;
    return dim3((unsigned int)gx, (unsigned int)gy);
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

__global__ void __launch_bounds__(256) k_swiglu_fwd(
    int BT, int d_ode,
    const __nv_bfloat16* __restrict__ gu_pre,
    __nv_bfloat16* __restrict__ h_out
) {
    if (((d_ode & 7) == 0) && is_aligned(gu_pre, 16u) && is_aligned(h_out, 16u)) {
        const int n8 = d_ode >> 3;
        const int lane = threadIdx.x & 31;
        const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
        if (bt >= BT) return;
        const uint4* gp = reinterpret_cast<const uint4*>(gu_pre + (size_t)bt * (size_t)(2 * d_ode));
        const uint4* up = gp + n8;
        uint4* hp = reinterpret_cast<uint4*>(h_out + (size_t)bt * (size_t)d_ode);
        for (int c8 = lane; c8 < n8; c8 += 32) {
            const uint4 gr = __ldg(gp + c8);
            const uint4 ur = __ldg(up + c8);
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
            const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&ur);
            uint4 out;
            uint32_t* op = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 gf = __bfloat1622float2(gb[i]);
                const float2 uf = __bfloat1622float2(ub[i]);
                op[i] = pack_bf16x2_oq7(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
            }
            hp[c8] = out;
        }
        return;
    }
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

__global__ void __launch_bounds__(256) k_swiglu_fwd_amax(
    int BT, int d_ode,
    const __nv_bfloat16* __restrict__ gu_pre,
    __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ out_amax
) {
    float mx = 0.0f;
    if (((d_ode & 7) == 0) && is_aligned(gu_pre, 16u) && is_aligned(h_out, 16u)) {
        const int n8 = d_ode >> 3;
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int stride = (int)gridDim.x * 8;
        for (int bt = (int)blockIdx.x * 8 + warp; bt < BT; bt += stride) {
            const uint4* gp = reinterpret_cast<const uint4*>(gu_pre + (size_t)bt * (size_t)(2 * d_ode));
            const uint4* up = gp + n8;
            uint4* hp = reinterpret_cast<uint4*>(h_out + (size_t)bt * (size_t)d_ode);
            for (int c8 = lane; c8 < n8; c8 += 32) {
                const uint4 gr = __ldg(gp + c8);
                const uint4 ur = __ldg(up + c8);
                const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
                const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&ur);
                uint4 out;
                uint32_t* op = reinterpret_cast<uint32_t*>(&out);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 gf = __bfloat1622float2(gb[i]);
                    const float2 uf = __bfloat1622float2(ub[i]);
                    const float y0 = silu_f32(gf.x) * uf.x;
                    const float y1 = silu_f32(gf.y) * uf.y;
                    mx = fmaxf(mx, fmaxf(fabsf(y0), fabsf(y1)));
                    op[i] = pack_bf16x2_oq7(y0, y1);
                }
                hp[c8] = out;
            }
        }
    } else {
        const size_t total = (size_t)BT * (size_t)d_ode;
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
            const int bt = (int)(idx / (size_t)d_ode);
            const int d = (int)(idx - (size_t)bt * (size_t)d_ode);
            const size_t base = (size_t)bt * (size_t)(2 * d_ode);
            const float g = __bfloat162float(gu_pre[base + d]);
            const float u = __bfloat162float(gu_pre[base + d_ode + d]);
            const float y = silu_f32(g) * u;
            mx = fmaxf(mx, fabsf(y));
            h_out[idx] = __float2bfloat16_rn(y);
        }
    }
    mx = warp_reduce_max(mx);
    __shared__ float s_mx[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_mx[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_mx[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0 && w > 0.0f) atomic_max_nonneg_f32(out_amax, w);
    }
}

__global__ void __launch_bounds__(256) k_swiglu_bwd(
    int BT, int d_ode,
    const __nv_bfloat16* __restrict__ gu_pre,
    const __nv_bfloat16* __restrict__ d_h,
    __nv_bfloat16* __restrict__ d_gu_pre
) {
    if (((d_ode & 7) == 0) && is_aligned(gu_pre, 16u) && is_aligned(d_h, 16u) && is_aligned(d_gu_pre, 16u)) {
        const int n8 = d_ode >> 3;
        const int lane = threadIdx.x & 31;
        const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
        if (bt >= BT) return;
        const uint4* gp = reinterpret_cast<const uint4*>(gu_pre + (size_t)bt * (size_t)(2 * d_ode));
        const uint4* up = gp + n8;
        const uint4* dhp = reinterpret_cast<const uint4*>(d_h + (size_t)bt * (size_t)d_ode);
        uint4* dgp = reinterpret_cast<uint4*>(d_gu_pre + (size_t)bt * (size_t)(2 * d_ode));
        uint4* dup = dgp + n8;
        for (int c8 = lane; c8 < n8; c8 += 32) {
            const uint4 gr = __ldg(gp + c8);
            const uint4 ur = __ldg(up + c8);
            const uint4 dhr = __ldg(dhp + c8);
            const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
            const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&ur);
            const __nv_bfloat162* dhb = reinterpret_cast<const __nv_bfloat162*>(&dhr);
            uint4 og, ou;
            uint32_t* opg = reinterpret_cast<uint32_t*>(&og);
            uint32_t* opu = reinterpret_cast<uint32_t*>(&ou);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 gf = __bfloat1622float2(gb[i]);
                const float2 uf = __bfloat1622float2(ub[i]);
                const float2 dhf = __bfloat1622float2(dhb[i]);
                const float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
                opg[i] = pack_bf16x2_oq7(dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0)),
                                         dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1)));
                opu[i] = pack_bf16x2_oq7(dhf.x * gf.x * s0, dhf.y * gf.y * s1);
            }
            dgp[c8] = og;
            dup[c8] = ou;
        }
        return;
    }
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

inline int grid_swiglu(int BT, int d_ode, const void* a, const void* b, const void* c = nullptr) {
    const bool fast = ((d_ode & 7) == 0) && is_aligned(a, 16u) && is_aligned(b, 16u) && (!c || is_aligned(c, 16u));
    return fast ? ((BT + 7) / 8) : (int)(((size_t)BT * (size_t)d_ode + 255u) / 256u);
}

/* ============================================================================
 * RMSNorm Forward / Backward (1-warp-per-token uint4 fast paths for d_z == 256)
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_rms_norm_fwd_d256(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int BT, float eps
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + (size_t)bt * 256u) + lane);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float fv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(bp[i]);
        fv[i * 2 + 0] = f.x;
        fv[i * 2 + 1] = f.y;
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
    sq = warp_reduce_sum(sq);
    const float inv_r = rsqrtf(sq * (1.0f / 256.0f) + eps);
    if (lane == 0) inv_rms_out[bt] = inv_r;
    uint4 o4;
    uint32_t* op = reinterpret_cast<uint32_t*>(&o4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[i] = pack_bf16x2_oq7(fv[i * 2 + 0] * inv_r, fv[i * 2 + 1] * inv_r);
    }
    reinterpret_cast<uint4*>(out + (size_t)bt * 256u)[lane] = o4;
}

__global__ void __launch_bounds__(256) k_rms_norm_and_pack_q_in_d256(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ z_hat_out,
    float* __restrict__ inv_rms_out,
    __nv_bfloat16* __restrict__ q_in_pad_out,
    int BT, int d_phase, int d_pad, int k, int k_ref_phase, float eps,
    const float* __restrict__ w_e = nullptr,
    const float* __restrict__ b_e = nullptr,
    float* __restrict__ effort_out = nullptr
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + (size_t)bt * 256u) + lane);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float fv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(bp[i]);
        fv[i * 2 + 0] = f.x;
        fv[i * 2 + 1] = f.y;
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
    sq = warp_reduce_sum(sq);
    const float inv_r = rsqrtf(sq * (1.0f / 256.0f) + eps);
    if (lane == 0) inv_rms_out[bt] = inv_r;
    uint4 o4;
    uint32_t* op = reinterpret_cast<uint32_t*>(&o4);
    float zh[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = fv[i * 2 + 0] * inv_r;
        const float b = fv[i * 2 + 1] * inv_r;
        op[i] = pack_bf16x2_oq7(a, b);
        const float2 qr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&op[i]));
        zh[i * 2 + 0] = qr.x;
        zh[i * 2 + 1] = qr.y;
    }
    reinterpret_cast<uint4*>(z_hat_out + (size_t)bt * 256u)[lane] = o4;
    __nv_bfloat16* qdst = q_in_pad_out + (size_t)bt * d_pad;
    reinterpret_cast<uint4*>(qdst)[lane] = o4;
    for (int p = lane; p < (d_pad - 256); p += 32) {
        const float pv = (p < d_phase) ? clock_phase_val(p, d_phase, k, k_ref_phase) : 0.0f;
        qdst[256 + p] = __float2bfloat16_rn(pv);
    }
    if (effort_out) {
        float acc = 0.0f;
        const float4* we4 = reinterpret_cast<const float4*>(w_e + lane * 8);
        const float4 w0 = __ldg(we4);
        const float4 w1 = __ldg(we4 + 1);
        acc = fmaf(w0.x, zh[0], fmaf(w0.y, zh[1], fmaf(w0.z, zh[2], fmaf(w0.w, zh[3], acc))));
        acc = fmaf(w1.x, zh[4], fmaf(w1.y, zh[5], fmaf(w1.z, zh[6], fmaf(w1.w, zh[7], acc))));
        if (lane < d_phase) {
            acc = fmaf(__ldg(w_e + 256 + lane), clock_phase_val(lane, d_phase, k, k_ref_phase), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) effort_out[bt] = sigmoid_f32(acc + *b_e);
    }
}

__global__ void __launch_bounds__(256) k_rms_norm_bwd_accum_d256(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_x,
    int BT, int d_out_stride,
    const float* __restrict__ d_eff_logit = nullptr,
    const float* __restrict__ w_e = nullptr
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + (size_t)bt * 256u) + lane);
    const uint4 dor = __ldg(reinterpret_cast<const uint4*>(d_out + (size_t)bt * d_out_stride) + lane);
    uint4* dxp = reinterpret_cast<uint4*>(d_x + (size_t)bt * 256u) + lane;
    const uint4 dxr = *dxp;
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xr);
    const __nv_bfloat162* dob = reinterpret_cast<const __nv_bfloat162*>(&dor);
    const __nv_bfloat162* dxb = reinterpret_cast<const __nv_bfloat162*>(&dxr);
    float wf[8];
    if (d_eff_logit && w_e) {
        const float de = __ldg(d_eff_logit + bt);
        const float4* we4 = reinterpret_cast<const float4*>(w_e + lane * 8);
        const float4 w0 = __ldg(we4);
        const float4 w1 = __ldg(we4 + 1);
        wf[0] = de * w0.x; wf[1] = de * w0.y; wf[2] = de * w0.z; wf[3] = de * w0.w;
        wf[4] = de * w1.x; wf[5] = de * w1.y; wf[6] = de * w1.z; wf[7] = de * w1.w;
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = 0.0f;
    }
    float xf[8], dof[8], dxf[8];
    float dot_v = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(xb[i]);
        const float2 b = __bfloat1622float2(dob[i]);
        const float2 c = __bfloat1622float2(dxb[i]);
        const float dy0 = b.x + wf[i * 2 + 0];
        const float dy1 = b.y + wf[i * 2 + 1];
        xf[i * 2 + 0] = a.x; xf[i * 2 + 1] = a.y;
        dof[i * 2 + 0] = dy0; dof[i * 2 + 1] = dy1;
        dxf[i * 2 + 0] = c.x; dxf[i * 2 + 1] = c.y;
        dot_v = fmaf(dy0, a.x, fmaf(dy1, a.y, dot_v));
    }
    dot_v = warp_reduce_sum(dot_v);
    const float inv_r = __ldg(inv_rms + bt);
    const float scale = (inv_r * inv_r * inv_r * dot_v) * (1.0f / 256.0f);
    uint4 o4;
    uint32_t* op = reinterpret_cast<uint32_t*>(&o4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g0 = dxf[i * 2 + 0] + dof[i * 2 + 0] * inv_r - xf[i * 2 + 0] * scale;
        const float g1 = dxf[i * 2 + 1] + dof[i * 2 + 1] * inv_r - xf[i * 2 + 1] * scale;
        op[i] = pack_bf16x2_oq7(g0, g1);
    }
    *dxp = o4;
}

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
__global__ void __launch_bounds__(32) k_echo_phrase_fwd_fixed(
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
__global__ void __launch_bounds__(32) k_echo_phrase_bwd_fixed(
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

__global__ void __launch_bounds__(256) k_rope_half_d64_bf16(
    int BT, int T, int H_ep,
    const float* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ x,
    int inverse
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int h = blockIdx.y;
    if (bt >= BT || h >= H_ep) return;
    const int t = bt % T;
    const float theta = (float)t * __ldg(inv_freq + lane);
    float sn, cs;
    __sincosf(theta, &sn, &cs);
    if (inverse) sn = -sn;
    const size_t base = (size_t)bt * (size_t)(H_ep * 64) + (size_t)h * 64;
    const float x0 = __bfloat162float(x[base + lane]);
    const float x1 = __bfloat162float(x[base + 32 + lane]);
    x[base + lane] = __float2bfloat16_rn(fmaf(x0, cs, -x1 * sn));
    x[base + 32 + lane] = __float2bfloat16_rn(fmaf(x0, sn, x1 * cs));
}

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

/* Fast 1-warp-per-token tape-K accum (d_k_h == 64 -> half == 32 -> 100% lane util, 8 tokens/CTA!). */
template <bool WRITE_CARRY = true>
__global__ void __launch_bounds__(256) k_finalize_tape_k_bwd_accum_d64(
    int B, int T, int n_chunks, int C, int H_ep,
    const float* __restrict__ inv_freq,
    const float* __restrict__ d_k_rot,
    const float* __restrict__ d_land_k_rot,
    float* __restrict__ d_k_raw_carry_f32,
    __nv_bfloat16* __restrict__ d_k_raw_out
) {
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep || t >= T) return;

    const int d_k = H_ep * 64;
    const size_t bt = (size_t)b * T + t;
    const size_t base = bt * d_k + h * 64;
    const float freq = __ldg(inv_freq + lane);
    float sn, cs;
    __sincosf((float)t * freq, &sn, &cs);
    sn = -sn;
    const float x0 = d_k_rot[base + lane];
    const float x1 = d_k_rot[base + 32 + lane];
    float g0 = d_k_raw_carry_f32[base + lane] + fmaf(x0, cs, -x1 * sn);
    float g1 = d_k_raw_carry_f32[base + 32 + lane] + fmaf(x0, sn, x1 * cs);

    if (d_land_k_rot != nullptr && C > 0) {
        const int c = t / C;
        if (c < n_chunks) {
            const float inv_c = 1.0f / (float)C;
            const int pos_land = c * C + (C >> 1);
            const size_t land_base = ((size_t)b * n_chunks + c) * d_k + h * 64;
            float lsn, lcs;
            __sincosf((float)pos_land * freq, &lsn, &lcs);
            lsn = -lsn;
            const float lx0 = __ldg(d_land_k_rot + land_base + lane);
            const float lx1 = __ldg(d_land_k_rot + land_base + 32 + lane);
            g0 = fmaf(fmaf(lx0, lcs, -lx1 * lsn), inv_c, g0);
            g1 = fmaf(fmaf(lx0, lsn, lx1 * lcs), inv_c, g1);
        }
    }
    if constexpr (WRITE_CARRY) {
        d_k_raw_carry_f32[base + lane] = g0;
        d_k_raw_carry_f32[base + 32 + lane] = g1;
    }
    d_k_raw_out[base + lane] = __float2bfloat16_rn(g0);
    d_k_raw_out[base + 32 + lane] = __float2bfloat16_rn(g1);
}

template <bool WRITE_CARRY = true>
__global__ void __launch_bounds__(256) k_finalize_tape_v_bwd_accum(
    int B, int T, int n_chunks, int C, int d_v,
    const float* __restrict__ d_v_win,
    const float* __restrict__ d_land_v,
    float* __restrict__ d_v_carry_f32,
    __nv_bfloat16* __restrict__ d_v_out
) {
    if (((d_v & 3) == 0) && is_aligned(d_v_win, 16u) && is_aligned(d_v_carry_f32, 16u) && is_aligned(d_v_out, 8u) &&
        (!d_land_v || is_aligned(d_land_v, 16u))) {
        const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        const size_t dv4 = (size_t)(d_v >> 2);
        const size_t total4 = (size_t)B * (size_t)T * dv4;
        if (idx4 >= total4) return;
        const size_t d4 = idx4 % dv4;
        const size_t bt = idx4 / dv4;
        float4 c = reinterpret_cast<float4*>(d_v_carry_f32)[idx4];
        const float4 w = reinterpret_cast<const float4*>(d_v_win)[idx4];
        c.x += w.x; c.y += w.y; c.z += w.z; c.w += w.w;
        if (d_land_v != nullptr && C > 0) {
            const int b = (int)(bt / (size_t)T);
            const int t = (int)(bt - (size_t)b * T);
            const int cc = t / C;
            if (cc < n_chunks) {
                const float inv_c = 1.0f / (float)C;
                const float4 lv = __ldg(reinterpret_cast<const float4*>(d_land_v) + ((size_t)b * n_chunks + cc) * dv4 + d4);
                c.x = fmaf(lv.x, inv_c, c.x);
                c.y = fmaf(lv.y, inv_c, c.y);
                c.z = fmaf(lv.z, inv_c, c.z);
                c.w = fmaf(lv.w, inv_c, c.w);
            }
        }
        if constexpr (WRITE_CARRY) {
            reinterpret_cast<float4*>(d_v_carry_f32)[idx4] = c;
        }
        uint2 out;
        out.x = pack_bf16x2_oq7(c.x, c.y);
        out.y = pack_bf16x2_oq7(c.z, c.w);
        reinterpret_cast<uint2*>(d_v_out)[idx4] = out;
        return;
    }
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
    if constexpr (WRITE_CARRY) d_v_carry_f32[idx] = val;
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

/* Fast register-cached LTM backward for d_pk_h == 32, d_v_lt in {32, 64}, top_m <= 16.
 * Caches dr_row, q1/q2, and top_slot/i/j/w in registers; uses coalesced __nv_bfloat162
 * reads (128B/64B exact single sectors!) and 8 warps/CTA for atomic latency hiding.
 */
template <int DV>
__global__ void __launch_bounds__(256) k_ltm_sparse_bwd_dp32_fast(
    int BT, int H_lt, int G, int top_m,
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
    const int bt = blockIdx.x * 8 + warp;
    const int h = blockIdx.y;
    if (h >= H_lt || bt >= BT) return;

    const int d_k_tot = H_lt * 64;
    const int d_v_tot = H_lt * DV;
    const float inv_sqrt_dpk = 0.17677669529663689f; /* rsqrtf(32.0f) */
    const int64_t slots_per_h = (int64_t)G * (int64_t)G;

    const size_t meta_base = ((size_t)bt * H_lt + h) * top_m;
    const __nv_bfloat16* q_row = q + (size_t)bt * d_k_tot + h * 64;
    __nv_bfloat16* dq_row = d_q + (size_t)bt * d_k_tot + h * 64;
    const __nv_bfloat16* dr_row = d_out_r + (size_t)bt * d_v_tot + h * DV;
    const __nv_bfloat16* k1_h = k1 + (size_t)h * G * 32;
    const __nv_bfloat16* k2_h = k2 + (size_t)h * G * 32;
    float* dk1_h = d_k1_f32 + (size_t)h * G * 32;
    float* dk2_h = d_k2_f32 + (size_t)h * G * 32;
    const __nv_bfloat16* v_h = v_mem + (size_t)h * (size_t)slots_per_h * DV;
    float* dv_h = d_v_mem_f32 + (size_t)h * (size_t)slots_per_h * DV;
    int32_t* touched_h = row_touched ? (row_touched + (size_t)h * (size_t)slots_per_h) : nullptr;

    /* Cache top_m metadata in lanes 0..top_m-1 (1 read per slot total!). */
    int my_sl = 0, my_ii = 0, my_jj = 0;
    float my_wa = 0.0f;
    if (lane < top_m) {
        my_sl = __ldg(top_slot + meta_base + lane);
        my_ii = (int)__ldg(top_i + meta_base + lane);
        my_jj = (int)__ldg(top_j + meta_base + lane);
        my_wa = __ldg(top_w + meta_base + lane);
    }

    /* Cache dr_row in registers using coalesced __nv_bfloat162 load (128B/64B!). */
    constexpr int HALF_DV = DV >> 1; /* 32 for DV=64, 16 for DV=32 */
    const bool dv_active = (lane < HALF_DV);
    float2 dr2 = make_float2(0.0f, 0.0f);
    if (dv_active) {
        __nv_bfloat162 db = *reinterpret_cast<const __nv_bfloat162*>(dr_row + lane * 2);
        dr2 = __bfloat1622float2(db);
    }

    float dw_cache = 0.0f;
    float dot_wdw = 0.0f;
    for (int a = 0; a < top_m; ++a) {
        const int sl = __shfl_sync(0xffffffffu, my_sl, a);
        const float wa = __shfl_sync(0xffffffffu, my_wa, a);
        float p = 0.0f;
        if (dv_active) {
            __nv_bfloat162 vb = __ldg(reinterpret_cast<const __nv_bfloat162*>(v_h + (size_t)sl * DV + lane * 2));
            float2 vf = __bfloat1622float2(vb);
            p = fmaf(dr2.x, vf.x, dr2.y * vf.y);
        }
        const float dw = warp_reduce_sum(p);
        if (lane == a) dw_cache = dw;
        dot_wdw = fmaf(wa, dw, dot_wdw);
    }

    const float q1 = __bfloat162float(q_row[lane]);
    const float q2 = __bfloat162float(q_row[32 + lane]);
    float dq1 = 0.0f, dq2 = 0.0f;

    for (int a = 0; a < top_m; ++a) {
        const int sl = __shfl_sync(0xffffffffu, my_sl, a);
        const int ii = __shfl_sync(0xffffffffu, my_ii, a);
        const int jj = __shfl_sync(0xffffffffu, my_jj, a);
        const float wa = __shfl_sync(0xffffffffu, my_wa, a);
        const float dw_a = __shfl_sync(0xffffffffu, dw_cache, a);
        const float scaled = wa * (dw_a - dot_wdw) * inv_sqrt_dpk;

        bool wrote_nz = false;
        if (dv_active) {
            const float gx = wa * dr2.x;
            const float gy = wa * dr2.y;
            float* dvp = dv_h + (size_t)sl * DV + lane * 2;
            if (gx != 0.0f) { atomicAdd(dvp, gx); wrote_nz = true; }
            if (gy != 0.0f) { atomicAdd(dvp + 1, gy); wrote_nz = true; }
        }
        if (touched_h && __any_sync(0xffffffffu, wrote_nz) && lane == 0) {
            if (__ldcg(&touched_h[sl]) == 0) atomicOr(&touched_h[sl], 1);
        }

        const __nv_bfloat16* k1_r = k1_h + (size_t)ii * 32;
        const __nv_bfloat16* k2_r = k2_h + (size_t)jj * 32;
        dq1 = fmaf(scaled, __bfloat162float(__ldg(k1_r + lane)), dq1);
        dq2 = fmaf(scaled, __bfloat162float(__ldg(k2_r + lane)), dq2);
        if (scaled != 0.0f) {
            atomicAdd(dk1_h + (size_t)ii * 32 + lane, scaled * q1);
            atomicAdd(dk2_h + (size_t)jj * 32 + lane, scaled * q2);
        }
    }

    dq_row[lane] = __float2bfloat16_rn(dq1);
    dq_row[32 + lane] = __float2bfloat16_rn(dq2);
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

/* Fast 1-warp-per-token uint4 k_mem_assim_fwd/bwd for d_z == 256 (SMEM block-reduce d_w_e/d_b_e!). */
__global__ void __launch_bounds__(256) k_mem_assim_fwd_d256(
    int BT,
    const __nv_bfloat16* __restrict__ z_k,
    const __nv_bfloat16* __restrict__ ep_proj,
    const __nv_bfloat16* __restrict__ lt_proj,
    const __nv_bfloat16* __restrict__ g_mem_pre,
    const float* __restrict__ effort,
    __nv_bfloat16* __restrict__ g_mem_out,
    __nv_bfloat16* __restrict__ z_mem_out
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const float eff = __ldg(effort + bt);
    const size_t off8 = (size_t)bt * 32u + lane;
    const uint4 zkr = __ldg(reinterpret_cast<const uint4*>(z_k) + off8);
    const uint4 epr = __ldg(reinterpret_cast<const uint4*>(ep_proj) + off8);
    const uint4 ltr = __ldg(reinterpret_cast<const uint4*>(lt_proj) + off8);
    const uint4 gpr = __ldg(reinterpret_cast<const uint4*>(g_mem_pre) + off8);
    const __nv_bfloat162* zkb = reinterpret_cast<const __nv_bfloat162*>(&zkr);
    const __nv_bfloat162* epb = reinterpret_cast<const __nv_bfloat162*>(&epr);
    const __nv_bfloat162* ltb = reinterpret_cast<const __nv_bfloat162*>(&ltr);
    const __nv_bfloat162* gpb = reinterpret_cast<const __nv_bfloat162*>(&gpr);
    uint4 g_o, z_o;
    uint32_t* gop = reinterpret_cast<uint32_t*>(&g_o);
    uint32_t* zop = reinterpret_cast<uint32_t*>(&z_o);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 zk = __bfloat1622float2(zkb[i]);
        const float2 ep = __bfloat1622float2(epb[i]);
        const float2 lt = __bfloat1622float2(ltb[i]);
        const float2 gp = __bfloat1622float2(gpb[i]);
        const float gm0 = sigmoid_f32(gp.x);
        const float gm1 = sigmoid_f32(gp.y);
        gop[i] = pack_bf16x2_oq7(gm0, gm1);
        zop[i] = pack_bf16x2_oq7(fmaf(gm0, fmaf(eff, lt.x, ep.x), zk.x),
                                 fmaf(gm1, fmaf(eff, lt.y, ep.y), zk.y));
    }
    reinterpret_cast<uint4*>(g_mem_out)[off8] = g_o;
    reinterpret_cast<uint4*>(z_mem_out)[off8] = z_o;
}

/* Fused mem_assim_fwd + rms_norm + pack_q_in (d_z == 256, 1 warp/token, saves 67 MB HBM!). */
__global__ void __launch_bounds__(256) k_mem_assim_fwd_and_rms_pack_d256(
    int BT, int d_phase, int d_pad, int k, int k_ref_phase, float rms_eps,
    const __nv_bfloat16* __restrict__ z_k,
    const __nv_bfloat16* __restrict__ ep_proj,
    const __nv_bfloat16* __restrict__ lt_proj,
    const __nv_bfloat16* __restrict__ g_mem_pre,
    const float* __restrict__ effort,
    __nv_bfloat16* __restrict__ g_mem_out,
    __nv_bfloat16* __restrict__ z_mem_out,
    __nv_bfloat16* __restrict__ z_mem_hat_out,
    float* __restrict__ inv_rms_out,
    __nv_bfloat16* __restrict__ inp_pad_out
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const float eff = __ldg(effort + bt);
    const size_t off8 = (size_t)bt * 32u + lane;
    const uint4 zkr = __ldg(reinterpret_cast<const uint4*>(z_k) + off8);
    const uint4 epr = __ldg(reinterpret_cast<const uint4*>(ep_proj) + off8);
    const uint4 ltr = __ldg(reinterpret_cast<const uint4*>(lt_proj) + off8);
    const uint4 gpr = __ldg(reinterpret_cast<const uint4*>(g_mem_pre) + off8);
    const __nv_bfloat162* zkb = reinterpret_cast<const __nv_bfloat162*>(&zkr);
    const __nv_bfloat162* epb = reinterpret_cast<const __nv_bfloat162*>(&epr);
    const __nv_bfloat162* ltb = reinterpret_cast<const __nv_bfloat162*>(&ltr);
    const __nv_bfloat162* gpb = reinterpret_cast<const __nv_bfloat162*>(&gpr);
    uint4 g_o, z_o;
    uint32_t* gop = reinterpret_cast<uint32_t*>(&g_o);
    uint32_t* zop = reinterpret_cast<uint32_t*>(&z_o);
    float zv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 zk = __bfloat1622float2(zkb[i]);
        const float2 ep = __bfloat1622float2(epb[i]);
        const float2 lt = __bfloat1622float2(ltb[i]);
        const float2 gp = __bfloat1622float2(gpb[i]);
        const float gm0 = sigmoid_f32(gp.x);
        const float gm1 = sigmoid_f32(gp.y);
        gop[i] = pack_bf16x2_oq7(gm0, gm1);
        const float zm0 = fmaf(gm0, fmaf(eff, lt.x, ep.x), zk.x);
        const float zm1 = fmaf(gm1, fmaf(eff, lt.y, ep.y), zk.y);
        zop[i] = pack_bf16x2_oq7(zm0, zm1);
        /* Match BF16-rounded z_mem input to rms_norm exactness! */
        __nv_bfloat162 zb;
        std::memcpy(&zb, &zop[i], 4);
        const float2 zf = __bfloat1622float2(zb);
        zv[i * 2 + 0] = zf.x;
        zv[i * 2 + 1] = zf.y;
        sq = fmaf(zf.x, zf.x, fmaf(zf.y, zf.y, sq));
    }
    if (g_mem_out) reinterpret_cast<uint4*>(g_mem_out)[off8] = g_o;
    reinterpret_cast<uint4*>(z_mem_out)[off8] = z_o;

    sq = warp_reduce_sum(sq);
    const float inv = rsqrtf(sq * (1.0f / 256.0f) + rms_eps);
    if (lane == 0) inv_rms_out[bt] = inv;
    uint4 zh_o;
    uint32_t* zhop = reinterpret_cast<uint32_t*>(&zh_o);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        zhop[i] = pack_bf16x2_oq7(zv[i * 2 + 0] * inv, zv[i * 2 + 1] * inv);
    }
    if (z_mem_hat_out) reinterpret_cast<uint4*>(z_mem_hat_out)[off8] = zh_o;
    const size_t qbase = (size_t)bt * (size_t)d_pad;
    reinterpret_cast<uint4*>(inp_pad_out + qbase)[lane] = zh_o;
    const int rem = d_pad - 256;
    for (int c = lane; c < rem; c += 32) {
        const float pv = (c < d_phase) ? clock_phase_val(c, d_phase, k, k_ref_phase) : 0.0f;
        inp_pad_out[qbase + 256 + c] = __float2bfloat16_rn(pv);
    }
}

__global__ void __launch_bounds__(256) k_mem_assim_bwd_d256(
    int BT, int d_phase, int k, int k_ref_phase,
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
    float* __restrict__ d_b_e,
    const __nv_bfloat16* __restrict__ z_mem_in = nullptr,
    const float* __restrict__ inv_rms_zmem = nullptr,
    const __nv_bfloat16* __restrict__ d_inp_pad_in = nullptr,
    int d_inp_pad = 0,
    const __nv_bfloat16* __restrict__ g_mem_pre_in = nullptr,
    float* __restrict__ d_eff_logit_out = nullptr
) {
    /* Grid-stride persistent accumulator -> ~10.6x fewer global atomics on d_w_e / d_b_e! */
    __shared__ float s_dwe[8][256];
    __shared__ float s_dwe_p[8];
    __shared__ float s_dbe[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float4* we4 = reinterpret_cast<const float4*>(w_e + lane * 8);
    const float4 w0 = __ldg(we4);
    const float4 w1 = __ldg(we4 + 1);

    float dwe_acc[8] = {0,0,0,0,0,0,0,0};
    float dbe_acc = 0.0f;

    const int bt_stride = (int)gridDim.x * 8;
    for (int bt = (int)blockIdx.x * 8 + warp; bt < BT; bt += bt_stride) {
        const size_t off8 = (size_t)bt * 32u + lane;
        const float eff = __ldg(effort + bt);
        const uint4 dzmr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(d_z_mem) + off8);
        const __nv_bfloat162* dzmb = reinterpret_cast<const __nv_bfloat162*>(&dzmr);
        float dzmf[8];
        if (d_inp_pad_in && z_mem_in && inv_rms_zmem) {
            const uint4 xzr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(z_mem_in) + off8);
            const uint4 dor = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(d_inp_pad_in + (size_t)bt * d_inp_pad) + lane);
            const __nv_bfloat162* xzb = reinterpret_cast<const __nv_bfloat162*>(&xzr);
            const __nv_bfloat162* dob = reinterpret_cast<const __nv_bfloat162*>(&dor);
            float dot_r = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xv = __bfloat1622float2(xzb[i]);
                const float2 dv = __bfloat1622float2(dob[i]);
                dot_r = fmaf(dv.x, xv.x, fmaf(dv.y, xv.y, dot_r));
            }
            dot_r = warp_reduce_sum(dot_r);
            const float inv_r = __ldg(inv_rms_zmem + bt);
            const float sc_r = (inv_r * inv_r * inv_r * dot_r) * (1.0f / 256.0f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 dzm0 = __bfloat1622float2(dzmb[i]);
                const float2 xv = __bfloat1622float2(xzb[i]);
                const float2 dv = __bfloat1622float2(dob[i]);
                dzmf[i * 2 + 0] = dzm0.x + fmaf(dv.x, inv_r, -xv.x * sc_r);
                dzmf[i * 2 + 1] = dzm0.y + fmaf(dv.y, inv_r, -xv.y * sc_r);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 dzm0 = __bfloat1622float2(dzmb[i]);
                dzmf[i * 2 + 0] = dzm0.x;
                dzmf[i * 2 + 1] = dzm0.y;
            }
        }
        const uint4 epr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(ep_proj) + off8);
        const uint4 ltr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(lt_proj) + off8);
        const uint4 gmr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(g_mem ? g_mem : g_mem_pre_in) + off8);
        const uint4 zhr = __ldg(reinterpret_cast<const uint4*>(z_hat) + off8);
        uint4* dzkp = reinterpret_cast<uint4*>(d_z_k_accum) + off8;
        const uint4 dzkr = *dzkp;
        const __nv_bfloat162* epb = reinterpret_cast<const __nv_bfloat162*>(&epr);
        const __nv_bfloat162* ltb = reinterpret_cast<const __nv_bfloat162*>(&ltr);
        const __nv_bfloat162* gmb = reinterpret_cast<const __nv_bfloat162*>(&gmr);
        const __nv_bfloat162* zhb = reinterpret_cast<const __nv_bfloat162*>(&zhr);
        const __nv_bfloat162* dzkb = reinterpret_cast<const __nv_bfloat162*>(&dzkr);

        uint4 o_zk, o_gp, o_ep, o_lt;
        uint32_t* pzk = reinterpret_cast<uint32_t*>(&o_zk);
        uint32_t* pgp = reinterpret_cast<uint32_t*>(&o_gp);
        uint32_t* pep = reinterpret_cast<uint32_t*>(&o_ep);
        uint32_t* plt = reinterpret_cast<uint32_t*>(&o_lt);
        float zhf[8];
        float de_dot = 0.0f;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float dm0 = dzmf[i * 2 + 0];
            const float dm1 = dzmf[i * 2 + 1];
            const float2 ep = __bfloat1622float2(epb[i]);
            const float2 lt = __bfloat1622float2(ltb[i]);
            const float2 g_raw = __bfloat1622float2(gmb[i]);
            const float gm0 = g_mem ? g_raw.x : sigmoid_f32(g_raw.x);
            const float gm1 = g_mem ? g_raw.y : sigmoid_f32(g_raw.y);
            const float2 zh = __bfloat1622float2(zhb[i]);
            const float2 dzk = __bfloat1622float2(dzkb[i]);
            zhf[i * 2 + 0] = zh.x;
            zhf[i * 2 + 1] = zh.y;
            const float zg0 = dm0 * gm0;
            const float zg1 = dm1 * gm1;
            pzk[i] = pack_bf16x2_oq7(dzk.x + dm0, dzk.y + dm1);
            pgp[i] = pack_bf16x2_oq7(dm0 * fmaf(eff, lt.x, ep.x) * gm0 * (1.0f - gm0),
                                     dm1 * fmaf(eff, lt.y, ep.y) * gm1 * (1.0f - gm1));
            pep[i] = pack_bf16x2_oq7(zg0, zg1);
            plt[i] = pack_bf16x2_oq7(zg0 * eff, zg1 * eff);
            de_dot = fmaf(zg0, lt.x, fmaf(zg1, lt.y, de_dot));
        }
        *dzkp = o_zk;
        reinterpret_cast<uint4*>(d_g_mem_pre)[off8] = o_gp;
        reinterpret_cast<uint4*>(d_ep_proj)[off8] = o_ep;
        reinterpret_cast<uint4*>(d_lt_proj)[off8] = o_lt;

        de_dot = warp_reduce_sum(de_dot);
        const float d_eff_logit = (__ldg(d_effort_loss + bt) + de_dot) * eff * (1.0f - eff);
        dbe_acc += d_eff_logit;

        if (d_eff_logit_out) {
            if (lane == 0) d_eff_logit_out[bt] = d_eff_logit;
        }
        if (d_zhat_out) {
            uint4 o_zh;
            uint32_t* pzh = reinterpret_cast<uint32_t*>(&o_zh);
            pzh[0] = pack_bf16x2_oq7(d_eff_logit * w0.x, d_eff_logit * w0.y);
            pzh[1] = pack_bf16x2_oq7(d_eff_logit * w0.z, d_eff_logit * w0.w);
            pzh[2] = pack_bf16x2_oq7(d_eff_logit * w1.x, d_eff_logit * w1.y);
            pzh[3] = pack_bf16x2_oq7(d_eff_logit * w1.z, d_eff_logit * w1.w);
            reinterpret_cast<uint4*>(d_zhat_out)[off8] = o_zh;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) dwe_acc[j] = fmaf(d_eff_logit, zhf[j], dwe_acc[j]);
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) s_dwe[warp][lane * 8 + j] = dwe_acc[j];
    if (lane == 0) s_dbe[warp] = dbe_acc;
    __syncthreads();

    float sw = s_dwe[0][tid] + s_dwe[1][tid] + s_dwe[2][tid] + s_dwe[3][tid] +
               s_dwe[4][tid] + s_dwe[5][tid] + s_dwe[6][tid] + s_dwe[7][tid];
    if (sw != 0.0f) red_global_add_f32_oq7(&d_w_e[tid], sw);
    if (tid == 0) {
        const float sb = (s_dbe[0] + s_dbe[1] + s_dbe[2] + s_dbe[3]) +
                         (s_dbe[4] + s_dbe[5] + s_dbe[6] + s_dbe[7]);
        s_dwe_p[0] = sb;
        if (sb != 0.0f) red_global_add_f32_oq7(d_b_e, sb);
    }
    __syncthreads();
    if (tid < d_phase) {
        const float sb = s_dwe_p[0];
        if (sb != 0.0f) {
            red_global_add_f32_oq7(&d_w_e[256 + tid], sb * clock_phase_val(tid, d_phase, k, k_ref_phase));
        }
    }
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

/* Fast 2-token x 4-expert register-tiled router fwd for d_inp == 272 (256 + 16 phase):
 * Decodes x ONCE outside the expert loop and processes 4 experts in parallel!
 */
template <int K_EXP>
__global__ void __launch_bounds__(256) k_router_fwd_fp32_d256_t2e4(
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
    __shared__ float s_logits[8][2][OSAI_QUARTZ_V7_MAX_EXPERTS];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int e = tid; e < E; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();

    const int bt0 = (blockIdx.x * 8 + warp) * 2;
    if (bt0 < BT) {
        const int n_tok = min(2, BT - bt0);
        const bool has_tail = (d_inp == 272 && lane < 2);
        float4 x0a = make_float4(0,0,0,0), x0b = make_float4(0,0,0,0);
        float4 x1a = make_float4(0,0,0,0), x1b = make_float4(0,0,0,0);
        float4 x0ta = make_float4(0,0,0,0), x0tb = make_float4(0,0,0,0);
        float4 x1ta = make_float4(0,0,0,0), x1tb = make_float4(0,0,0,0);
        auto unpack_u4 = [](uint4 raw, float4& oa, float4& ob) {
            __nv_bfloat162 p0, p1, p2, p3;
            std::memcpy(&p0, &raw.x, 4); std::memcpy(&p1, &raw.y, 4);
            std::memcpy(&p2, &raw.z, 4); std::memcpy(&p3, &raw.w, 4);
            float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
            float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
            oa = make_float4(f0.x, f0.y, f1.x, f1.y);
            ob = make_float4(f2.x, f2.y, f3.x, f3.y);
        };
        unpack_u4(__ldg(reinterpret_cast<const uint4*>(inp_pad + (size_t)bt0 * d_inp_pad) + lane), x0a, x0b);
        if (has_tail) unpack_u4(__ldg(reinterpret_cast<const uint4*>(inp_pad + (size_t)bt0 * d_inp_pad + 256) + lane), x0ta, x0tb);
        if (n_tok > 1) {
            unpack_u4(__ldg(reinterpret_cast<const uint4*>(inp_pad + (size_t)(bt0 + 1) * d_inp_pad) + lane), x1a, x1b);
            if (has_tail) unpack_u4(__ldg(reinterpret_cast<const uint4*>(inp_pad + (size_t)(bt0 + 1) * d_inp_pad + 256) + lane), x1ta, x1tb);
        }
        for (int e0 = 0; e0 < E; e0 += 4) {
            const int ne = min(4, E - e0);
            float a0[4] = {0,0,0,0};
            float a1[4] = {0,0,0,0};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < ne) {
                    const float* wrow = w_router + (size_t)(e0 + j) * d_inp_pad;
                    const float4* wr4 = reinterpret_cast<const float4*>(wrow) + (lane * 2);
                    const float4 w0 = __ldg(wr4);
                    const float4 w1 = __ldg(wr4 + 1);
                    float s0 = fmaf(x0a.x, w0.x, fmaf(x0a.y, w0.y, fmaf(x0a.z, w0.z, fmaf(x0a.w, w0.w,
                               fmaf(x0b.x, w1.x, fmaf(x0b.y, w1.y, fmaf(x0b.z, w1.z, x0b.w * w1.w)))))));
                    float s1 = (n_tok > 1)
                        ? fmaf(x1a.x, w0.x, fmaf(x1a.y, w0.y, fmaf(x1a.z, w0.z, fmaf(x1a.w, w0.w,
                          fmaf(x1b.x, w1.x, fmaf(x1b.y, w1.y, fmaf(x1b.z, w1.z, x1b.w * w1.w)))))))
                        : 0.0f;
                    if (has_tail) {
                        const float4* wt4 = reinterpret_cast<const float4*>(wrow + 256) + (lane * 2);
                        const float4 t0 = __ldg(wt4);
                        const float4 t1 = __ldg(wt4 + 1);
                        s0 = fmaf(x0ta.x, t0.x, fmaf(x0ta.y, t0.y, fmaf(x0ta.z, t0.z, fmaf(x0ta.w, t0.w,
                             fmaf(x0tb.x, t1.x, fmaf(x0tb.y, t1.y, fmaf(x0tb.z, t1.z, fmaf(x0tb.w, t1.w, s0))))))));
                        if (n_tok > 1) {
                            s1 = fmaf(x1ta.x, t0.x, fmaf(x1ta.y, t0.y, fmaf(x1ta.z, t0.z, fmaf(x1ta.w, t0.w,
                                 fmaf(x1tb.x, t1.x, fmaf(x1tb.y, t1.y, fmaf(x1tb.z, t1.z, fmaf(x1tb.w, t1.w, s1))))))));
                        }
                    }
                    a0[j] = s0;
                    a1[j] = s1;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j < ne) {
                    const float s0 = warp_reduce_sum(a0[j]);
                    const float s1 = (n_tok > 1) ? warp_reduce_sum(a1[j]) : 0.0f;
                    if (lane == 0) {
                        const float be = __ldg(b_router + e0 + j);
                        s_logits[warp][0][e0 + j] = s0 + be;
                        if (n_tok > 1) s_logits[warp][1][e0 + j] = s1 + be;
                    }
                }
            }
        }
        __syncwarp();

        const int e0 = lane;
        const int e1 = lane + 32;
        const float eb0 = (e0 < E) ? __ldg(expert_bias + e0) : 0.0f;
        const float eb1 = (e1 < E) ? __ldg(expert_bias + e1) : 0.0f;
        for (int r = 0; r < n_tok; ++r) {
            const float sig0 = (e0 < E) ? (1.0f / (1.0f + __expf(-s_logits[warp][r][e0]))) : 0.0f;
            const float sig1 = (e1 < E) ? (1.0f / (1.0f + __expf(-s_logits[warp][r][e1]))) : 0.0f;
            float sel0 = (e0 < E) ? (sig0 + eb0) : -INFINITY;
            float sel1 = (e1 < E) ? (sig1 + eb1) : -INFINITY;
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
                const size_t base = (size_t)(bt0 + r) * K_EXP;
                #pragma unroll
                for (int j = 0; j < K_EXP; ++j) {
                    top_idx[base + j] = (int32_t)sel_e[j];
                    top_sig[base + j] = sel_s[j];
                    top_w[base + j] = sel_s[j] * inv_s;
                }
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
    int32_t* __restrict__ pad_off,
    int32_t* __restrict__ write_pos
) {
    if (threadIdx.x == 0) {
        int run = 0;
        int pad_run = 0;
        for (int e = 0; e < E; ++e) {
            off[e] = run;
            if (pad_off) pad_off[e] = pad_run;
            const int c = cnt[e];
            run += (c + 15) & ~15;
            if (c > 0) pad_run += (c + 63) & ~63;
            write_pos[e] = 0;
        }
        off[E] = run;
        if (pad_off) pad_off[E] = pad_run;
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
    /* Single-pass SMEM atomicAdd across ALL E<=64 experts (8 KB SMEM, 1x HBM read of inp_pad!). */
    __shared__ float s_acc[OSAI_QUARTZ_V7_MAX_EXPERTS][32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = blockIdx.x * 32 + lane;
    const bool valid_col = (col < d_inp);

    for (int e = warp; e < E; e += 4) s_acc[e][lane] = 0.0f;
    __syncthreads();

    const int stride = gridDim.y * 4;
    for (int bt = blockIdx.y * 4 + warp; bt < BT; bt += stride) {
        const float xv = valid_col ? __bfloat162float(__ldg(inp_pad + (size_t)bt * d_inp_pad + col)) : 0.0f;
        const size_t pbase = (size_t)bt * K_exp;
        int my_e = -1;
        float my_dl = 0.0f;
        if (lane < K_exp) {
            my_dl = __ldg(d_r_logit_sel + pbase + lane);
            my_e = (my_dl != 0.0f) ? __ldg(top_idx + pbase + lane) : -1;
        }
        for (int j = 0; j < K_exp; ++j) {
            const int ej = __shfl_sync(0xffffffffu, my_e, j);
            const float dl = __shfl_sync(0xffffffffu, my_dl, j);
            if (valid_col && ej >= 0 && ej < E) {
                atomicAdd(&s_acc[ej][lane], dl * xv);
            }
        }
    }
    __syncthreads();

    if (valid_col) {
        for (int e = warp; e < E; e += 4) {
            const float sum = s_acc[e][lane];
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
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    const unsigned long long* __restrict__ expert_load,
    float* __restrict__ expert_bias
) {
    if (threadIdx.x == 0) {
        const float eff_lr = d_sp ? d_sp->expert_bias_lr : bias_lr;
        if (!(eff_lr > 0.0f)) return;
        double tot = 0.0;
        for (int e = 0; e < E; ++e) tot += (double)expert_load[e];
        if (tot > 0.0) {
            const double avg = tot / (double)E;
            for (int e = 0; e < E; ++e) {
                const double diff = avg - (double)expert_load[e];
                const float sgn = (diff > 0.0) ? 1.0f : ((diff < 0.0) ? -1.0f : 0.0f);
                float b = expert_bias[e] + eff_lr * sgn;
                if (b > 4.0f) b = 4.0f;
                if (b < -4.0f) b = -4.0f;
                expert_bias[e] = b;
            }
        }
    }
}

__global__ void __launch_bounds__(32) k_update_tick_ctrl(
    const double* __restrict__ metrics_d11,
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    float* __restrict__ d_ema_ticks,
    float* __restrict__ d_ctrl_beta_tick
) {
    if (threadIdx.x == 0 && d_sp) {
        const double act = metrics_d11[8];
        if (act > 0.0) {
            const float tks = (float)(metrics_d11[3] / act);
            const float ema = d_sp->init_ema ? tks : (0.9f * (*d_ema_ticks) + 0.1f * tks);
            *d_ema_ticks = ema;
            if (d_sp->ctrl_active && d_sp->target_ticks > 0.0f) {
                const double err = (double)ema - (double)d_sp->target_ticks;
                const double next_bt = (double)(*d_ctrl_beta_tick) * exp(0.05 * err);
                const double clamped = next_bt < 1e-4 ? 1e-4 : (next_bt > 0.25 ? 0.25 : next_bt);
                *d_ctrl_beta_tick = (float)clamped;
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

__device__ __forceinline__ float fast_tanh_f32(float x) {
    return tanhf(x);
}

/* Fast 1-warp-per-token uint4 ODE softcap fwd/bwd (optional fused RMSNorm!) & persistent fire/gain bwd. */
__global__ void __launch_bounds__(256) k_ode_softcap_fwd_d256(
    int BT, float settle_eps, float rms_eps, int do_rms,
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
    float* __restrict__ settle_out,
    __nv_bfloat16* __restrict__ z_out_hat,
    float* __restrict__ inv_rms_out
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const size_t off8 = (size_t)bt * 32u + lane;
    const uint4 zkr = __ldg(reinterpret_cast<const uint4*>(z_k) + off8);
    const uint4 zmr = __ldg(reinterpret_cast<const uint4*>(z_mem) + off8);
    const uint4 cpr = __ldg(reinterpret_cast<const uint4*>(cand_pre) + off8);
    const uint4 gpr = __ldg(reinterpret_cast<const uint4*>(gate_pre) + off8);
    const __nv_bfloat162* zkb = reinterpret_cast<const __nv_bfloat162*>(&zkr);
    const __nv_bfloat162* zmb = reinterpret_cast<const __nv_bfloat162*>(&zmr);
    const __nv_bfloat162* cpb = reinterpret_cast<const __nv_bfloat162*>(&cpr);
    const __nv_bfloat162* gpb = reinterpret_cast<const __nv_bfloat162*>(&gpr);
    uint4 oc, og, odz, ozn;
    uint32_t* pc = reinterpret_cast<uint32_t*>(&oc);
    uint32_t* pg = reinterpret_cast<uint32_t*>(&og);
    uint32_t* pdz = reinterpret_cast<uint32_t*>(&odz);
    uint32_t* pzn = reinterpret_cast<uint32_t*>(&ozn);
    float zn_bf[8];
    float dz_sq = 0.0f, z_sq = 0.0f, zn_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 zk = __bfloat1622float2(zkb[i]);
        const float2 zm = __bfloat1622float2(zmb[i]);
        const float2 cp = __bfloat1622float2(cpb[i]);
        const float2 gp = __bfloat1622float2(gpb[i]);
        const float c0 = kSoftcap * fast_tanh_f32(cp.x * kInvSoftcap);
        const float c1 = kSoftcap * fast_tanh_f32(cp.y * kInvSoftcap);
        const float g0 = sigmoid_f32(gp.x);
        const float g1 = sigmoid_f32(gp.y);
        const float zn0 = fmaf(g0, c0 - zm.x, zm.x);
        const float zn1 = fmaf(g1, c1 - zm.y, zm.y);
        const float d0 = zn0 - zk.x;
        const float d1 = zn1 - zk.y;
        pc[i] = pack_bf16x2_oq7(c0, c1);
        pg[i] = pack_bf16x2_oq7(g0, g1);
        pdz[i] = pack_bf16x2_oq7(d0, d1);
        pzn[i] = pack_bf16x2_oq7(zn0, zn1);
        dz_sq = fmaf(d0, d0, fmaf(d1, d1, dz_sq));
        z_sq = fmaf(zk.x, zk.x, fmaf(zk.y, zk.y, z_sq));
        if (do_rms) {
            __nv_bfloat162 zb;
            std::memcpy(&zb, &pzn[i], 4);
            const float2 zf = __bfloat1622float2(zb);
            zn_bf[i * 2 + 0] = zf.x;
            zn_bf[i * 2 + 1] = zf.y;
            zn_sq = fmaf(zf.x, zf.x, fmaf(zf.y, zf.y, zn_sq));
        }
    }
    if (cand_out) reinterpret_cast<uint4*>(cand_out)[off8] = oc;
    if (gate_out) reinterpret_cast<uint4*>(gate_out)[off8] = og;
    if (dz_out) reinterpret_cast<uint4*>(dz_out)[off8] = odz;
    reinterpret_cast<uint4*>(z_next_out)[off8] = ozn;
    dz_sq = warp_reduce_sum(dz_sq);
    z_sq = warp_reduce_sum(z_sq);
    if (lane == 0) {
        const float dz_n = sqrtf(dz_sq);
        const float z_n = sqrtf(z_sq);
        dz_norm_out[bt] = dz_n;
        z_norm_out[bt] = z_n;
        settle_out[bt] = dz_n / (z_n + settle_eps);
    }
    if (do_rms) {
        zn_sq = warp_reduce_sum(zn_sq);
        const float inv = rsqrtf(zn_sq * (1.0f / 256.0f) + rms_eps);
        if (lane == 0) inv_rms_out[bt] = inv;
        uint4 oh;
        uint32_t* ph = reinterpret_cast<uint32_t*>(&oh);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ph[i] = pack_bf16x2_oq7(zn_bf[i * 2 + 0] * inv, zn_bf[i * 2 + 1] * inv);
        reinterpret_cast<uint4*>(z_out_hat)[off8] = oh;
    }
}

__global__ void __launch_bounds__(256, 3) k_ode_softcap_bwd_d256(
    int BT, float settle_eps, int do_rms_bwd,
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
    const __nv_bfloat16* __restrict__ z_next_for_rms,
    const float* __restrict__ inv_rms_for_rms,
    const __nv_bfloat16* __restrict__ d_z_out_hat_for_rms,
    __nv_bfloat16* __restrict__ d_cand_pre,
    __nv_bfloat16* __restrict__ d_gate_pre,
    __nv_bfloat16* __restrict__ d_z_mem_out,
    __nv_bfloat16* __restrict__ d_z_k_out,
    const __nv_bfloat16* __restrict__ cand_pre = nullptr,
    const __nv_bfloat16* __restrict__ gate_pre = nullptr
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const size_t off8 = (size_t)bt * 32u + lane;
    const float d_set = __ldg(d_settle_in + bt);
    const float zn = __ldg(z_norm + bt);
    const float dzn = __ldg(dz_norm + bt);
    const float set_v = __ldg(settle + bt);
    const float denom = zn + settle_eps;
    const float scale_dz = (d_set != 0.0f && dzn > 0.0f) ? (d_set / (denom * dzn)) : 0.0f;
    const float scale_z = (d_set != 0.0f && zn > 0.0f) ? (-d_set * set_v / (denom * zn)) : 0.0f;

    const uint4 dznr = __ldg(reinterpret_cast<const uint4*>(d_z_next_in) + off8);
    const __nv_bfloat162* dznb = reinterpret_cast<const __nv_bfloat162*>(&dznr);
    float d_in[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(dznb[i]);
        d_in[i * 2 + 0] = f.x;
        d_in[i * 2 + 1] = f.y;
    }
    if (do_rms_bwd) {
        const float inv = __ldg(inv_rms_for_rms + bt);
        const uint4 xnr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(z_next_for_rms) + off8);
        const uint4 dyr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(d_z_out_hat_for_rms) + off8);
        const __nv_bfloat162* xnb = reinterpret_cast<const __nv_bfloat162*>(&xnr);
        const __nv_bfloat162* dyb = reinterpret_cast<const __nv_bfloat162*>(&dyr);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xv = __bfloat1622float2(xnb[i]);
            const float2 dv = __bfloat1622float2(dyb[i]);
            dot = fmaf(dv.x, xv.x, fmaf(dv.y, xv.y, dot));
        }
        dot = warp_reduce_sum(dot);
        const float coeff = (inv * inv * inv) * dot * (1.0f / 256.0f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xv = __bfloat1622float2(xnb[i]);
            const float2 dv = __bfloat1622float2(dyb[i]);
            d_in[i * 2 + 0] += fmaf(dv.x, inv, -xv.x * coeff);
            d_in[i * 2 + 1] += fmaf(dv.y, inv, -xv.y * coeff);
        }
    }

    const bool recompute = (cand == nullptr);
    const uint4 zkr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(z_k) + off8);
    const uint4 zmr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(z_mem) + off8);
    const uint4 cr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(recompute ? cand_pre : cand) + off8);
    const uint4 gr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(recompute ? gate_pre : gate) + off8);
    const uint4 dzr = recompute ? uint4{0u, 0u, 0u, 0u} : qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(dz) + off8);
    const __nv_bfloat162* zkb = reinterpret_cast<const __nv_bfloat162*>(&zkr);
    const __nv_bfloat162* zmb = reinterpret_cast<const __nv_bfloat162*>(&zmr);
    const __nv_bfloat162* cb = reinterpret_cast<const __nv_bfloat162*>(&cr);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
    const __nv_bfloat162* dzb = reinterpret_cast<const __nv_bfloat162*>(&dzr);
    uint4 ocp, ogp, ozm, ozk;
    uint32_t* pcp = reinterpret_cast<uint32_t*>(&ocp);
    uint32_t* pgp = reinterpret_cast<uint32_t*>(&ogp);
    uint32_t* pzm = reinterpret_cast<uint32_t*>(&ozm);
    uint32_t* pzk = reinterpret_cast<uint32_t*>(&ozk);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 zk = __bfloat1622float2(zkb[i]);
        const float2 zm = __bfloat1622float2(zmb[i]);
        const float2 c_raw = __bfloat1622float2(cb[i]);
        const float2 g_raw = __bfloat1622float2(gb[i]);
        const float c0 = recompute ? (kSoftcap * fast_tanh_f32(c_raw.x * kInvSoftcap)) : c_raw.x;
        const float c1 = recompute ? (kSoftcap * fast_tanh_f32(c_raw.y * kInvSoftcap)) : c_raw.y;
        const float g0 = recompute ? sigmoid_f32(g_raw.x) : g_raw.x;
        const float g1 = recompute ? sigmoid_f32(g_raw.y) : g_raw.y;
        const float2 d_raw = recompute ? make_float2(0.0f, 0.0f) : __bfloat1622float2(dzb[i]);
        const float disp0 = recompute ? (fmaf(g0, c0 - zm.x, zm.x) - zk.x) : d_raw.x;
        const float disp1 = recompute ? (fmaf(g1, c1 - zm.y, zm.y) - zk.y) : d_raw.y;
        const float dt0 = fmaf(scale_dz, disp0, d_in[i * 2 + 0]);
        const float dt1 = fmaf(scale_dz, disp1, d_in[i * 2 + 1]);
        const float dc0 = (dt0 * g0) * (1.0f - c0 * c0 * kInvSoftcapSq);
        const float dc1 = (dt1 * g1) * (1.0f - c1 * c1 * kInvSoftcapSq);
        const float dg0 = (dt0 * (c0 - zm.x)) * g0 * (1.0f - g0);
        const float dg1 = (dt1 * (c1 - zm.y)) * g1 * (1.0f - g1);
        pcp[i] = pack_bf16x2_oq7(dc0, dc1);
        pgp[i] = pack_bf16x2_oq7(dg0, dg1);
        pzm[i] = pack_bf16x2_oq7(dt0 * (1.0f - g0), dt1 * (1.0f - g1));
        pzk[i] = pack_bf16x2_oq7(fmaf(-scale_dz, disp0, scale_z * zk.x),
                                 fmaf(-scale_dz, disp1, scale_z * zk.y));
    }
    reinterpret_cast<uint4*>(d_cand_pre)[off8] = ocp;
    reinterpret_cast<uint4*>(d_gate_pre)[off8] = ogp;
    reinterpret_cast<uint4*>(d_z_mem_out)[off8] = ozm;
    reinterpret_cast<uint4*>(d_z_k_out)[off8] = ozk;
}

__global__ void __launch_bounds__(256) k_fire_hazard_and_gain_fwd_d256(
    int BT, int d_phase, int k, int k_ref_phase,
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
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const size_t off8 = (size_t)bt * 32u + lane;
    const uint4 zhr = __ldg(reinterpret_cast<const uint4*>(z_out_hat) + off8);
    const __nv_bfloat162* zhb = reinterpret_cast<const __nv_bfloat162*>(&zhr);
    float zh[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(zhb[i]);
        zh[i * 2 + 0] = f.x;
        zh[i * 2 + 1] = f.y;
    }
    if (do_readout && out_h) {
        const float4* og4 = reinterpret_cast<const float4*>(out_gain + lane * 8);
        const float4 g0 = __ldg(og4);
        const float4 g1 = __ldg(og4 + 1);
        uint4 o4;
        uint32_t* op = reinterpret_cast<uint32_t*>(&o4);
        op[0] = pack_bf16x2_oq7(zh[0] * g0.x, zh[1] * g0.y);
        op[1] = pack_bf16x2_oq7(zh[2] * g0.z, zh[3] * g0.w);
        op[2] = pack_bf16x2_oq7(zh[4] * g1.x, zh[5] * g1.y);
        op[3] = pack_bf16x2_oq7(zh[6] * g1.z, zh[7] * g1.w);
        reinterpret_cast<uint4*>(out_h)[off8] = o4;
    }
    if (can_pop) {
        const float4* wp4 = reinterpret_cast<const float4*>(w_pop + lane * 8);
        const float4 w0 = __ldg(wp4);
        const float4 w1 = __ldg(wp4 + 1);
        float pop_dot = fmaf(w0.x, zh[0], fmaf(w0.y, zh[1], fmaf(w0.z, zh[2], fmaf(w0.w, zh[3],
                        fmaf(w1.x, zh[4], fmaf(w1.y, zh[5], fmaf(w1.z, zh[6], w1.w * zh[7])))))));
        if (lane < d_phase) {
            pop_dot = fmaf(__ldg(w_pop + 256 + lane), clock_phase_val(lane, d_phase, k, k_ref_phase), pop_dot);
        }
        pop_dot = warp_reduce_sum(pop_dot);
        if (lane == 0) {
            const float gamma = expf(*log_gamma);
            hazard_out[bt] = sigmoid_f32(gamma * (1.0f - __ldg(settle + bt)) + pop_dot + *b_pop);
        }
    } else if (lane == 0 && hazard_out) {
        hazard_out[bt] = is_last ? 1.0f : 0.0f;
    }
}

__global__ void __launch_bounds__(256) k_out_gain_and_fire_bwd_d256(
    int BT, int d_phase, int k, int k_ref_phase, int can_pop,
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
    __shared__ float s_dog[8][256];
    __shared__ float s_dwp[8][256];
    __shared__ float s_dlg[8];
    __shared__ float s_dbp[8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float gamma = can_pop ? expf(*log_gamma) : 0.0f;
    const float4* og4 = reinterpret_cast<const float4*>(out_gain + lane * 8);
    const float4 g0 = __ldg(og4);
    const float4 g1 = __ldg(og4 + 1);
    const float og[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
    float wp[8] = { 0,0,0,0,0,0,0,0 };
    if (can_pop) {
        const float4* wp4 = reinterpret_cast<const float4*>(w_pop + lane * 8);
        const float4 w0 = __ldg(wp4);
        const float4 w1 = __ldg(wp4 + 1);
        wp[0] = w0.x; wp[1] = w0.y; wp[2] = w0.z; wp[3] = w0.w;
        wp[4] = w1.x; wp[5] = w1.y; wp[6] = w1.z; wp[7] = w1.w;
    }

    float dog_acc[8] = {0,0,0,0,0,0,0,0};
    float dwp_acc[8] = {0,0,0,0,0,0,0,0};
    float dlg_acc = 0.0f;
    float dbp_acc = 0.0f;

    const int bt_stride = (int)gridDim.x * 8;
    for (int bt = (int)blockIdx.x * 8 + warp; bt < BT; bt += bt_stride) {
        float d_pop_logit = 0.0f;
        if (can_pop) {
            const float set_v = __ldg(settle + bt);
            const float h = __ldg(hazard + bt);
            const float dh = __ldg(d_hazard_scaled + bt);
            d_pop_logit = (dh != 0.0f) ? (dh * h * (1.0f - h)) : 0.0f;
            dlg_acc = fmaf(d_pop_logit * gamma, 1.0f - set_v, dlg_acc);
            dbp_acc += d_pop_logit;
            if (lane == 0) d_settle_out[bt] = -gamma * d_pop_logit;
        } else if (lane == 0) {
            d_settle_out[bt] = 0.0f;
        }

        const size_t off8 = (size_t)bt * 32u + lane;
        const uint4 zhr = __ldg(reinterpret_cast<const uint4*>(z_out_hat) + off8);
        const uint4 dohr = __ldg(reinterpret_cast<const uint4*>(d_out_h) + off8);
        const __nv_bfloat162* zhb = reinterpret_cast<const __nv_bfloat162*>(&zhr);
        const __nv_bfloat162* dohb = reinterpret_cast<const __nv_bfloat162*>(&dohr);
        uint4 o_zh;
        uint32_t* pzh = reinterpret_cast<uint32_t*>(&o_zh);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 zh = __bfloat1622float2(zhb[i]);
            const float2 doh = __bfloat1622float2(dohb[i]);
            const int j0 = i * 2 + 0;
            const int j1 = i * 2 + 1;
            dog_acc[j0] = fmaf(doh.x, zh.x, dog_acc[j0]);
            dog_acc[j1] = fmaf(doh.y, zh.y, dog_acc[j1]);
            float dz0 = doh.x * og[j0];
            float dz1 = doh.y * og[j1];
            if (can_pop) {
                dwp_acc[j0] = fmaf(d_pop_logit, zh.x, dwp_acc[j0]);
                dwp_acc[j1] = fmaf(d_pop_logit, zh.y, dwp_acc[j1]);
                dz0 = fmaf(d_pop_logit, wp[j0], dz0);
                dz1 = fmaf(d_pop_logit, wp[j1], dz1);
            }
            pzh[i] = pack_bf16x2_oq7(dz0, dz1);
        }
        reinterpret_cast<uint4*>(d_z_out_hat)[off8] = o_zh;
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_dog[warp][lane * 8 + j] = dog_acc[j];
        if (can_pop) s_dwp[warp][lane * 8 + j] = dwp_acc[j];
    }
    if (can_pop && lane == 0) {
        s_dlg[warp] = dlg_acc;
        s_dbp[warp] = dbp_acc;
    }
    __syncthreads();

    const float sod = s_dog[0][tid] + s_dog[1][tid] + s_dog[2][tid] + s_dog[3][tid] +
                      s_dog[4][tid] + s_dog[5][tid] + s_dog[6][tid] + s_dog[7][tid];
    if (sod != 0.0f) red_global_add_f32_oq7(&d_out_gain[tid], sod);
    if (can_pop) {
        const float swp = s_dwp[0][tid] + s_dwp[1][tid] + s_dwp[2][tid] + s_dwp[3][tid] +
                          s_dwp[4][tid] + s_dwp[5][tid] + s_dwp[6][tid] + s_dwp[7][tid];
        if (swp != 0.0f) red_global_add_f32_oq7(&d_w_pop[tid], swp);
        if (tid == 0) {
            const float slg = (s_dlg[0] + s_dlg[1] + s_dlg[2] + s_dlg[3]) +
                              (s_dlg[4] + s_dlg[5] + s_dlg[6] + s_dlg[7]);
            const float sbp = (s_dbp[0] + s_dbp[1] + s_dbp[2] + s_dbp[3]) +
                              (s_dbp[4] + s_dbp[5] + s_dbp[6] + s_dbp[7]);
            s_dlg[0] = sbp;
            if (slg != 0.0f) red_global_add_f32_oq7(d_log_gamma, slg);
            if (sbp != 0.0f) red_global_add_f32_oq7(d_b_pop, sbp);
        }
        __syncthreads();
        if (tid < d_phase) {
            const float sbp = s_dlg[0];
            if (sbp != 0.0f) {
                red_global_add_f32_oq7(&d_w_pop[256 + tid], sbp * clock_phase_val(tid, d_phase, k, k_ref_phase));
            }
        }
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

/* 1-pass uint4 online-softmax CE forward (cuts logits_tmp HBM reads 2x!).
 * Optionally emits max_err_out[bt] = max(max_v prob[v], 1 - prob[tgt]) so
 * k_ce_bwd_to_fp8_and_tr computes the exact FP8 scale with ZERO extra HBM pass!
 */

/* ============================================================================
 * Wave 2c: Fused sm_120a FP8 Flash-CCE Output Head (d_z == 256, V % 64 == 0)
 * Eliminates logits_tmp (134 MB x 12!) and fp8_b (67 MB x 6!) HBM traffic!
 * ============================================================================ */
namespace qv7_oh {

__device__ __forceinline__ float fast_exp2f_oh(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ bool better_pair_oh(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void quad_reduce_lse_argmax(float& m, int& a, float& l) {
    #pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const int oa = __shfl_xor_sync(0xffffffffu, a, off);
        const float ol = __shfl_xor_sync(0xffffffffu, l, off);
        if (om != -FLT_MAX) {
            if (m == -FLT_MAX) {
                m = om; a = oa; l = ol;
            } else if (better_pair_oh(om, oa, m, a)) {
                l = l * fast_exp2f_oh((m - om) * kLog2e) + ol;
                m = om; a = oa;
            } else {
                l = l + ol * fast_exp2f_oh((om - m) * kLog2e);
            }
        }
    }
}

__device__ __forceinline__ uint16_t pack_e4m3x2_oh(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(v0), "f"(v1));
    return out;
#else
    __nv_fp8_e4m3 q0(v0), q1(v1);
    uint8_t b[2];
    std::memcpy(&b[0], &q0, 1);
    std::memcpy(&b[1], &q1, 1);
    uint16_t out;
    std::memcpy(&out, b, 2);
    return out;
#endif
}

/* Fused OutHead Forward + Online-Softmax CE (d_z == 256, V % 64 == 0).
 * BM=128, BN=64, BK=64, 256 threads (8 warps, 16 tokens/warp).
 * Static SMEM = 41,216 B (~40.25 KB -> 2 CTAs/SM on sm_120a). ZERO logits_tmp!
 */
__global__ void __launch_bounds__(256, 2) k_qv7_outhead_fwd_ce_fp8(
    int BT, int V,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ s_x_ptr,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ s_w_ptr,
    const float* __restrict__ bias_f32,
    const uint32_t* __restrict__ targets,
    float* __restrict__ ce_out,
    float* __restrict__ lse_out,
    uint32_t* __restrict__ pred_out,
    float* __restrict__ max_err_out
) {
    struct __align__(16) SmemOhFwd {
        uint8_t sX[4][128 * 64]; /* 32,768 B: full [128, 256] query tile */
        uint8_t sW[2][64 * 64];  /*  8,192 B: double-buffered [64, 64] weight tile */
        float s_bias[64];        /*    256 B */
    };
    __shared__ SmemOhFwd smem;
    static_assert(sizeof(SmemOhFwd) == 41216, "OhFwd static smem must be 41216 B");

    const int tok0 = static_cast<int>(blockIdx.x) * 128;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
    const int gt0 = tok0 + r0;
    const int gt1 = tok0 + r1;

    const float scale = __ldg(s_x_ptr) * __ldg(s_w_ptr);
    const uint32_t tgt0 = (gt0 < BT) ? __ldg(targets + gt0) : OSAI_QUARTZ_V7_IGNORE_TARGET;
    const uint32_t tgt1 = (gt1 < BT) ? __ldg(targets + gt1) : OSAI_QUARTZ_V7_IGNORE_TARGET;
    const bool full_m = (tok0 + 128 <= BT);

    /* Load full [128, 256] X_fp8 tile once into SMEM */
    if (full_m) {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            qv7_moe::load_rx64_swz64b<128, 256, true, true>(smem.sX[kt], X_fp8, 256u, tok0, BT, kt * 64, 256);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            qv7_moe::load_rx64_swz64b<128, 256, false, true>(smem.sX[kt], X_fp8, 256u, tok0, BT, kt * 64, 256);
        }
    }
    const int n_tiles = V >> 6;
    /* Prefetch first W tile (nt=0, kt=0) */
    qv7_moe::load_rx64_swz64b<64, 256, true, true>(smem.sW[0], W_fp8, 256u, 0, V, 0, 256);
    qv7_moe::cp_async_commit();
    qv7_moe::cp_async_wait<0>();
    __syncthreads();

    float m_r0 = -FLT_MAX, m_r1 = -FLT_MAX;
    int a_r0 = 0x7fffffff, a_r1 = 0x7fffffff;
    float l_r0 = 0.0f, l_r1 = 0.0f;
    float lt_r0 = -FLT_MAX, lt_r1 = -FLT_MAX;

    int stage = 0;
    for (int nt = 0; nt < n_tiles; ++nt) {
        const int v0 = nt << 6;
        if (threadIdx.x < 64) {
            smem.s_bias[threadIdx.x] = bias_f32 ? __ldg(bias_f32 + v0 + threadIdx.x) : 0.0f;
        }
        float acc[8][4];
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            acc[n8][0] = 0.0f; acc[n8][1] = 0.0f;
            acc[n8][2] = 0.0f; acc[n8][3] = 0.0f;
        }

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int nxt_kt = (kt + 1) & 3;
            const int nxt_nt = nt + ((kt == 3) ? 1 : 0);
            if (nxt_nt < n_tiles) {
                qv7_moe::load_rx64_swz64b<64, 256, true, true>(
                    smem.sW[stage ^ 1], W_fp8, 256u, nxt_nt << 6, V, nxt_kt * 64, 256
                );
            }
            qv7_moe::cp_async_commit();

            const uint8_t* sX_cur = smem.sX[kt];
            const uint8_t* sW_cur = smem.sW[stage];
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_reg[4];
                qv7_moe::ldmatrix_a_16x32_swz64b(a_reg, sX_cur, warp * 16, ks * 2);
                #pragma unroll
                for (int n16 = 0; n16 < 4; ++n16) {
                    uint32_t b0[2], b1[2];
                    qv7_moe::ldmatrix_b_nt_16x32_swz64b(b0, b1, sW_cur, n16 * 16, ks * 2);
                    qv7_moe::mma_m16n8k32_e4m3(acc[n16 * 2 + 0], a_reg, b0);
                    qv7_moe::mma_m16n8k32_e4m3(acc[n16 * 2 + 1], a_reg, b1);
                }
            }
            qv7_moe::cp_async_wait<0>();
            __syncthreads();
            stage ^= 1;
        }

        /* Online softmax update for rows r0 and r1 over 64 vocab cols */
        float tm0 = -FLT_MAX, tm1 = -FLT_MAX;
        int ta0 = 0x7fffffff, ta1 = 0x7fffffff;
        float s0_vals[16], s1_vals[16];
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int lc0 = (n8 << 3) + tid * 2;
            const int lc1 = lc0 + 1;
            const float b0 = smem.s_bias[lc0];
            const float b1 = smem.s_bias[lc1];
            const float v00 = fmaf(acc[n8][0], scale, b0);
            const float v01 = fmaf(acc[n8][1], scale, b1);
            const float v10 = fmaf(acc[n8][2], scale, b0);
            const float v11 = fmaf(acc[n8][3], scale, b1);
            s0_vals[n8 * 2 + 0] = v00; s0_vals[n8 * 2 + 1] = v01;
            s1_vals[n8 * 2 + 0] = v10; s1_vals[n8 * 2 + 1] = v11;
            const int gc0 = v0 + lc0;
            const int gc1 = v0 + lc1;
            if ((uint32_t)gc0 == tgt0) lt_r0 = v00;
            if ((uint32_t)gc1 == tgt0) lt_r0 = v01;
            if ((uint32_t)gc0 == tgt1) lt_r1 = v10;
            if ((uint32_t)gc1 == tgt1) lt_r1 = v11;
            if (better_pair_oh(v00, gc0, tm0, ta0)) { tm0 = v00; ta0 = gc0; }
            if (better_pair_oh(v01, gc1, tm0, ta0)) { tm0 = v01; ta0 = gc1; }
            if (better_pair_oh(v10, gc0, tm1, ta1)) { tm1 = v10; ta1 = gc0; }
            if (better_pair_oh(v11, gc1, tm1, ta1)) { tm1 = v11; ta1 = gc1; }
        }
        if (m_r0 == -FLT_MAX || better_pair_oh(tm0, ta0, m_r0, a_r0)) {
            const float alpha0 = (m_r0 == -FLT_MAX) ? 0.0f : fast_exp2f_oh((m_r0 - tm0) * kLog2e);
            l_r0 *= alpha0;
            m_r0 = tm0; a_r0 = ta0;
        }
        if (m_r1 == -FLT_MAX || better_pair_oh(tm1, ta1, m_r1, a_r1)) {
            const float alpha1 = (m_r1 == -FLT_MAX) ? 0.0f : fast_exp2f_oh((m_r1 - tm1) * kLog2e);
            l_r1 *= alpha1;
            m_r1 = tm1; a_r1 = ta1;
        }
        float td0 = 0.0f, td1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            td0 += fast_exp2f_oh((s0_vals[j] - m_r0) * kLog2e);
            td1 += fast_exp2f_oh((s1_vals[j] - m_r1) * kLog2e);
        }
        l_r0 += td0;
        l_r1 += td1;
    }

    quad_reduce_lse_argmax(m_r0, a_r0, l_r0);
    quad_reduce_lse_argmax(m_r1, a_r1, l_r1);
    lt_r0 = fmaxf(lt_r0, __shfl_xor_sync(0xffffffffu, lt_r0, 1));
    lt_r0 = fmaxf(lt_r0, __shfl_xor_sync(0xffffffffu, lt_r0, 2));
    lt_r1 = fmaxf(lt_r1, __shfl_xor_sync(0xffffffffu, lt_r1, 1));
    lt_r1 = fmaxf(lt_r1, __shfl_xor_sync(0xffffffffu, lt_r1, 2));

    if (tid == 0) {
        if (gt0 < BT) {
            const float lse0 = m_r0 + logf(l_r0);
            lse_out[gt0] = lse0;
            pred_out[gt0] = static_cast<uint32_t>(a_r0);
            if (tgt0 != OSAI_QUARTZ_V7_IGNORE_TARGET && tgt0 < static_cast<uint32_t>(V)) {
                const float ce0 = lse0 - lt_r0;
                ce_out[gt0] = ce0;
                if (max_err_out) {
                    const float p_max = expf(m_r0 - lse0);
                    const float p_tgt = expf(-ce0);
                    max_err_out[gt0] = fmaxf(p_max, 1.0f - p_tgt);
                }
            } else {
                ce_out[gt0] = 0.0f;
                if (max_err_out) max_err_out[gt0] = 0.0f;
            }
        }
        if (gt1 < BT) {
            const float lse1 = m_r1 + logf(l_r1);
            lse_out[gt1] = lse1;
            pred_out[gt1] = static_cast<uint32_t>(a_r1);
            if (tgt1 != OSAI_QUARTZ_V7_IGNORE_TARGET && tgt1 < static_cast<uint32_t>(V)) {
                const float ce1 = lse1 - lt_r1;
                ce_out[gt1] = ce1;
                if (max_err_out) {
                    const float p_max = expf(m_r1 - lse1);
                    const float p_tgt = expf(-ce1);
                    max_err_out[gt1] = fmaxf(p_max, 1.0f - p_tgt);
                }
            } else {
                ce_out[gt1] = 0.0f;
                if (max_err_out) max_err_out[gt1] = 0.0f;
            }
        }
    }
}

/* Fused OutHead Backward dL Emitter: Recomputes S = X @ W^T in FP8 Tensor Cores,
 * computes exact dL = d_ce*(prob - ind) in FP32 registers, emits BOTH L2-resident
 * fp8_b [c_len, V] AND fp8_b_tr [V, c_len] (32 MB total < 48 MB L2 at c_len=4096!),
 * plus 64x-reduced red.relaxed d_b_out. ZERO logits_tmp!
 * BM=64, BN=64, BK=64, 128 threads (4 warps, 16 tokens x 64 vocab/warp).
 * Static SMEM = 30,720 B (30 KB -> 3 CTAs/SM max smem on sm_120a!).
 */
__global__ void __launch_bounds__(128, 3) k_qv7_outhead_bwd_dL_tr_fp8(
    int c_len, int V, int v_tiles_per_cta, float loss_scale,
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    const uint8_t* __restrict__ X_fp8_chunk,
    const float* __restrict__ s_x_ptr,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ s_w_ptr,
    const float* __restrict__ bias_f32,
    const uint32_t* __restrict__ targets_chunk,
    const float* __restrict__ lse_chunk,
    const float* __restrict__ p_ce_chunk,
    const float* __restrict__ inv_dl_ptr,
    uint8_t* __restrict__ dst_rm,
    uint8_t* __restrict__ dst_tr,
    float* __restrict__ d_b_out
) {
    /* Single 4 KB XOR-swizzled s_rm[64][64] stages 100%-coalesced uint4 stores to BOTH dst_rm AND dst_tr! */
    struct __align__(16) SmemOhDL {
        uint8_t sX[4][64 * 64];  /* 16,384 B */
        uint8_t sW[2][64 * 64];  /*  8,192 B */
        uint8_t s_rm[64][64];    /*  4,096 B XOR-swizzled staging (0 write bank conflicts, 16B coalesced flushes!) */
        float s_lse[64];         /*    256 B */
        float s_dce[64];         /*    256 B */
        uint32_t s_tgt[64];      /*    256 B */
        float s_bias[64];        /*    256 B */
    };
    __shared__ SmemOhDL smem;
    static_assert(sizeof(SmemOhDL) == 29696, "OhDL static smem must be 29696 B");

    const int tok0 = static_cast<int>(blockIdx.x) * 64;
    const int n_tiles_tot = V >> 6;
    const int nt_start = static_cast<int>(blockIdx.y) * v_tiles_per_cta;
    const int nt_end = min(n_tiles_tot, nt_start + v_tiles_per_cta);
    if (nt_start >= nt_end) return;

    const int warp = threadIdx.x >> 5; /* 0..3 -> 16 tokens */
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;         /* 0..7 */
    const int tid = lane & 3;          /* 0..3 */
    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;

    const float eff_ls = d_sp ? d_sp->loss_scale : loss_scale;
    const float s_fwd_l2 = (__ldg(s_x_ptr) * __ldg(s_w_ptr)) * kLog2e;
    const float inv_dl = __ldg(inv_dl_ptr);

    if (threadIdx.x < 64) {
        const int r = static_cast<int>(threadIdx.x);
        const int gt = tok0 + r;
        if (gt < c_len) {
            const uint32_t tg = __ldg(targets_chunk + gt);
            smem.s_tgt[r] = tg;
            if (tg != OSAI_QUARTZ_V7_IGNORE_TARGET && tg < static_cast<uint32_t>(V)) {
                smem.s_lse[r] = __ldg(lse_chunk + gt) * kLog2e;
                smem.s_dce[r] = eff_ls * __ldg(p_ce_chunk + gt);
            } else {
                smem.s_lse[r] = 0.0f;
                smem.s_dce[r] = 0.0f;
            }
        } else {
            smem.s_tgt[r] = OSAI_QUARTZ_V7_IGNORE_TARGET;
            smem.s_lse[r] = 0.0f;
            smem.s_dce[r] = 0.0f;
        }
    }
    const bool full_m = (tok0 + 64 <= c_len);
    if (full_m) {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            qv7_moe::load_rx64_swz64b<64, 128, true, true>(smem.sX[kt], X_fp8_chunk, 256u, tok0, c_len, kt * 64, 256);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            qv7_moe::load_rx64_swz64b<64, 128, false, true>(smem.sX[kt], X_fp8_chunk, 256u, tok0, c_len, kt * 64, 256);
        }
    }
    qv7_moe::load_rx64_swz64b<64, 128, true, true>(smem.sW[0], W_fp8, 256u, nt_start << 6, V, 0, 256);
    qv7_moe::cp_async_commit();
    qv7_moe::cp_async_wait<0>();
    __syncthreads();

    const float lse0_l2 = smem.s_lse[r0], lse1_l2 = smem.s_lse[r1];
    const float dce0 = smem.s_dce[r0], dce1 = smem.s_dce[r1];
    const uint32_t tgt0 = smem.s_tgt[r0], tgt1 = smem.s_tgt[r1];
    const int swz0 = (r0 & 7) << 3;
    const int swz1 = (r1 & 7) << 3;

    int stage = 0;
    for (int nt = nt_start; nt < nt_end; ++nt) {
        const int v0 = nt << 6;
        if (threadIdx.x < 64) {
            const float bv = bias_f32 ? __ldg(bias_f32 + v0 + threadIdx.x) : 0.0f;
            smem.s_bias[threadIdx.x] = bv * kLog2e;
        }
        float acc[8][4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i][0] = 0.0f; acc[i][1] = 0.0f;
            acc[i][2] = 0.0f; acc[i][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int nxt_kt = (kt + 1) & 3;
            const int nxt_nt = nt + ((kt == 3) ? 1 : 0);
            if (nxt_nt < nt_end) {
                qv7_moe::load_rx64_swz64b<64, 128, true, true>(
                    smem.sW[stage ^ 1], W_fp8, 256u, nxt_nt << 6, V, nxt_kt * 64, 256
                );
            }
            qv7_moe::cp_async_commit();
            const uint8_t* sX_cur = smem.sX[kt];
            const uint8_t* sW_cur = smem.sW[stage];
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_reg[4];
                qv7_moe::ldmatrix_a_16x32_swz64b(a_reg, sX_cur, warp * 16, ks * 2);
                #pragma unroll
                for (int n16 = 0; n16 < 4; ++n16) {
                    uint32_t b0[2], b1[2];
                    qv7_moe::ldmatrix_b_nt_16x32_swz64b(b0, b1, sW_cur, n16 * 16, ks * 2);
                    qv7_moe::mma_m16n8k32_e4m3(acc[n16 * 2 + 0], a_reg, b0);
                    qv7_moe::mma_m16n8k32_e4m3(acc[n16 * 2 + 1], a_reg, b1);
                }
            }
            qv7_moe::cp_async_wait<0>();
            __syncthreads();
            stage ^= 1;
        }

        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int lc0 = (n8 << 3) + tid * 2;
            const int gc0 = v0 + lc0;
            const float b0_l2 = smem.s_bias[lc0];
            const float b1_l2 = smem.s_bias[lc0 + 1];

            const float dv00 = (dce0 != 0.0f) ? (dce0 * (fast_exp2f_oh(fmaf(acc[n8][0], s_fwd_l2, b0_l2 - lse0_l2)) - (((uint32_t)gc0 == tgt0) ? 1.0f : 0.0f))) : 0.0f;
            const float dv01 = (dce0 != 0.0f) ? (dce0 * (fast_exp2f_oh(fmaf(acc[n8][1], s_fwd_l2, b1_l2 - lse0_l2)) - (((uint32_t)(gc0 + 1) == tgt0) ? 1.0f : 0.0f))) : 0.0f;
            const float dv10 = (dce1 != 0.0f) ? (dce1 * (fast_exp2f_oh(fmaf(acc[n8][2], s_fwd_l2, b0_l2 - lse1_l2)) - (((uint32_t)gc0 == tgt1) ? 1.0f : 0.0f))) : 0.0f;
            const float dv11 = (dce1 != 0.0f) ? (dce1 * (fast_exp2f_oh(fmaf(acc[n8][3], s_fwd_l2, b1_l2 - lse1_l2)) - (((uint32_t)(gc0 + 1) == tgt1) ? 1.0f : 0.0f))) : 0.0f;

            const uint16_t q0 = pack_e4m3x2_oh(dv00 * inv_dl, dv01 * inv_dl);
            const uint16_t q1 = pack_e4m3x2_oh(dv10 * inv_dl, dv11 * inv_dl);
            *reinterpret_cast<uint16_t*>(&smem.s_rm[r0][lc0 ^ swz0]) = q0;
            *reinterpret_cast<uint16_t*>(&smem.s_rm[r1][lc0 ^ swz1]) = q1;

            if (d_b_out) {
                float db0 = dv00 + dv10;
                float db1 = dv01 + dv11;
                #pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    db0 += __shfl_xor_sync(0xffffffffu, db0, off);
                    db1 += __shfl_xor_sync(0xffffffffu, db1, off);
                }
                if (gid == 0) {
                    if (db0 != 0.0f) red_global_add_f32_oq7(&d_b_out[gc0], db0);
                    if (db1 != 0.0f) red_global_add_f32_oq7(&d_b_out[gc0 + 1], db1);
                }
            }
        }
        __syncthreads();

        /* Coalesced 16B uint4 writes to dst_rm [c_len, V] (100% sector efficiency vs 25%!) */
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int idx = static_cast<int>(threadIdx.x) + hf * 128;
            const int rr = idx >> 2;
            const int cc16 = (idx & 3) << 4;
            const int swz_r = (rr & 7) << 3;
            const uint2 lo = *reinterpret_cast<const uint2*>(&smem.s_rm[rr][cc16 ^ swz_r]);
            const uint2 hi = *reinterpret_cast<const uint2*>(&smem.s_rm[rr][(cc16 + 8) ^ swz_r]);
            const uint4 out4 = make_uint4(lo.x, lo.y, hi.x, hi.y);
            if (full_m || tok0 + rr < c_len) {
                *reinterpret_cast<uint4*>(dst_rm + static_cast<size_t>(tok0 + rr) * V + v0 + cc16) = out4;
            }
        }
        /* Coalesced 16B uint4 writes to dst_tr [V, c_len] */
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int idx = static_cast<int>(threadIdx.x) + hf * 128;
            const int tr_v = idx >> 2;
            const int tr_t16 = (idx & 3) << 4;
            uint8_t b[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int rr = tr_t16 + j;
                b[j] = smem.s_rm[rr][tr_v ^ ((rr & 7) << 3)];
            }
            uint4 out4;
            std::memcpy(&out4, b, 16);
            if (full_m || tok0 + tr_t16 + 16 <= c_len) {
                *reinterpret_cast<uint4*>(dst_tr + static_cast<size_t>(v0 + tr_v) * c_len + tok0 + tr_t16) = out4;
            } else {
                uint8_t* dp = dst_tr + static_cast<size_t>(v0 + tr_v) * c_len + tok0 + tr_t16;
                for (int j = 0; j < 16; ++j) if (tok0 + tr_t16 + j < c_len) dp[j] = b[j];
            }
        }
        __syncthreads();
    }
}

} /* namespace qv7_oh */

/* Packed Working-Weight FP8 Helpers (W_q3 = [W_qep; W_qlt; W_gmem], W_gsh = [W_g; W_sh1]).
 * Leaves all ParamTensors and QRTZ07 checkpoints 100% untouched! */
__device__ __forceinline__ void atomic_max_nonneg_f32_oq7(float* addr, float val) {
    atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
}

__device__ __forceinline__ float block_reduce_max8_oq7(float v) {
    __shared__ float s_bm[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) s_bm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? s_bm[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) s_bm[0] = v;
    }
    __syncthreads();
    return s_bm[0];
}

__global__ void __launch_bounds__(256) k_amax_3_bf16(
    const __nv_bfloat16* __restrict__ a, size_t na,
    const __nv_bfloat16* __restrict__ b, size_t nb,
    const __nv_bfloat16* __restrict__ c, size_t nc,
    float* __restrict__ out_amax
) {
    float mx = 0.0f;
    const size_t n8a = na >> 3, n8b = nb >> 3, n8c = nc >> 3;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8a + n8b + n8c; i += stride) {
        uint4 raw;
        if (i < n8a) raw = __ldg(reinterpret_cast<const uint4*>(a) + i);
        else if (i < n8a + n8b) raw = __ldg(reinterpret_cast<const uint4*>(b) + (i - n8a));
        else raw = __ldg(reinterpret_cast<const uint4*>(c) + (i - n8a - n8b));
        mx = fmaxf(mx, qv7_moe::bf16x8_amax(raw));
    }
    mx = block_reduce_max8_oq7(mx);
    if (threadIdx.x == 0 && mx > 0.0f) atomic_max_nonneg_f32_oq7(out_amax, mx);
}


/* Quantize & transpose 3 stacked [256, K] matrices into contiguous FP8 [R_tot, K] and [K, R_tot]. */
__global__ void __launch_bounds__(128) k_quant_tr_packed_256(
    const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2,
    uint8_t* __restrict__ dst_rm,
    uint8_t* __restrict__ dst_tr,
    int R_tot, int K,
    const float* __restrict__ inv_scale_ptr
) {
    __shared__ __align__(16) uint8_t s_tile[32][36];
    const float inv_s = *inv_scale_ptr;
    const int n_rt = (R_tot + 31) >> 5;
    const int n_kt = (K + 31) >> 5;
    const int n_tiles = n_rt * n_kt;
    const int tid = threadIdx.x;
    const int r_in = tid >> 2;
    const int c_in = (tid & 3) << 3;
    const int c_out = tid >> 2;
    const int r_out = (tid & 3) << 3;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int rt = tile / n_kt;
        const int kt = tile - rt * n_kt;
        const int r0 = rt << 5;
        const int k0 = kt << 5;
        const int gr = r0 + r_in;
        const int gk = k0 + c_in;
        uint32_t p0 = 0u, p1 = 0u;
        if (gr < R_tot && gk + 8 <= K) {
            const __nv_bfloat16* src = (gr < 256) ? (w0 + (size_t)gr * K + gk)
                                     : (gr < 512) ? (w1 + (size_t)(gr - 256) * K + gk)
                                                  : (w2 + (size_t)(gr - 512) * K + gk);
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src));
            qv7_moe::BF16x8 v;
            std::memcpy(&v, &raw, 16);
            const uint2 q = qv7_moe::bf16x8_to_fp8x8(v, inv_s);
            p0 = q.x; p1 = q.y;
            *reinterpret_cast<uint2*>(dst_rm + (size_t)gr * K + gk) = q;
        } else if (gr < R_tot) {
            uint8_t b[8] = {0,0,0,0,0,0,0,0};
            const __nv_bfloat16* src = (gr < 256) ? (w0 + (size_t)gr * K)
                                     : (gr < 512) ? (w1 + (size_t)(gr - 256) * K)
                                                  : (w2 + (size_t)(gr - 512) * K);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (gk + j < K) {
                    b[j] = (uint8_t)__nv_cvt_float_to_fp8(__bfloat162float(src[gk + j]) * inv_s, __NV_SATFINITE, __NV_E4M3);
                    dst_rm[(size_t)gr * K + gk + j] = b[j];
                }
            }
            std::memcpy(&p0, b, 4); std::memcpy(&p1, b + 4, 4);
        }
        *reinterpret_cast<uint32_t*>(&s_tile[r_in][c_in]) = p0;
        *reinterpret_cast<uint32_t*>(&s_tile[r_in][c_in + 4]) = p1;
        __syncthreads();
        const int ok = k0 + c_out;
        if (ok < K) {
            const int or0 = r0 + r_out;
            if (or0 + 8 <= R_tot && ((R_tot & 7) == 0)) {
                uint32_t lo = ((uint32_t)s_tile[r_out+0][c_out]) | ((uint32_t)s_tile[r_out+1][c_out]<<8) |
                              ((uint32_t)s_tile[r_out+2][c_out]<<16) | ((uint32_t)s_tile[r_out+3][c_out]<<24);
                uint32_t hi = ((uint32_t)s_tile[r_out+4][c_out]) | ((uint32_t)s_tile[r_out+5][c_out]<<8) |
                              ((uint32_t)s_tile[r_out+6][c_out]<<16) | ((uint32_t)s_tile[r_out+7][c_out]<<24);
                *reinterpret_cast<uint2*>(dst_tr + (size_t)ok * R_tot + or0) = make_uint2(lo, hi);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (or0 + j < R_tot) dst_tr[(size_t)ok * R_tot + or0 + j] = s_tile[r_out + j][c_out];
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_split_q3_rope_bias_fwd_d256(
    int BT, int T, int H_ep,
    const __nv_bfloat16* __restrict__ q3,
    const float* __restrict__ inv_freq,
    const float* __restrict__ b_gmem,
    __nv_bfloat16* __restrict__ q_ep_out,
    __nv_bfloat16* __restrict__ q_lt_out,
    __nv_bfloat16* __restrict__ g_mem_pre_out
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const int t = bt % T;
    const size_t q3_base = (size_t)bt * 768u;
    const size_t o_base = (size_t)bt * 256u;

    /* Copy q_lt & g_mem_pre (+ bias) with uint4 coalesced 16B */
    const uint4 ltv = __ldg(reinterpret_cast<const uint4*>(q3 + q3_base + 256u) + lane);
    reinterpret_cast<uint4*>(q_lt_out + o_base)[lane] = ltv;
    const uint4 gmv = __ldg(reinterpret_cast<const uint4*>(q3 + q3_base + 512u) + lane);
    const float4 bg0 = __ldg(reinterpret_cast<const float4*>(b_gmem + lane * 8));
    const float4 bg1 = __ldg(reinterpret_cast<const float4*>(b_gmem + lane * 8 + 4));
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gmv);
    uint4 go;
    uint32_t* gop = reinterpret_cast<uint32_t*>(&go);
    const float b_arr[8] = {bg0.x, bg0.y, bg0.z, bg0.w, bg1.x, bg1.y, bg1.z, bg1.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(gb[i]);
        gop[i] = pack_bf16x2_oq7(f.x + b_arr[i * 2 + 0], f.y + b_arr[i * 2 + 1]);
    }
    reinterpret_cast<uint4*>(g_mem_pre_out + o_base)[lane] = go;

    /* Fused RoPE on q_ep (H_ep == 4, d_h == 64 -> 4 heads * 32 pairs = 4 pairs/lane) */
    const float theta = (float)t * __ldg(inv_freq + lane);
    float sn, cs;
    __sincosf(theta, &sn, &cs);
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const size_t hb = (size_t)h * 64u;
        const float x0 = __bfloat162float(__ldg(q3 + q3_base + hb + lane));
        const float x1 = __bfloat162float(__ldg(q3 + q3_base + hb + 32u + lane));
        q_ep_out[o_base + hb + lane] = __float2bfloat16_rn(fmaf(x0, cs, -x1 * sn));
        q_ep_out[o_base + hb + 32u + lane] = __float2bfloat16_rn(fmaf(x0, sn, x1 * cs));
    }
    (void)H_ep;
}

/* Direct amax + d_b_gmem + fused inverse-RoPE quant+transpose for packed W_q3 backward (ZERO q3_tmp_bf16!). */
__global__ void __launch_bounds__(256) k_amax_dq3_rope_bwd_d256(
    int BT, int T, int d_qin_pad,
    const __nv_bfloat16* __restrict__ q_in_k,
    const __nv_bfloat16* __restrict__ d_qep,
    const __nv_bfloat16* __restrict__ d_qlt,
    const __nv_bfloat16* __restrict__ d_gmem,
    const float* __restrict__ inv_freq,
    float* __restrict__ d_b_gmem,
    float* __restrict__ out_amax_a,
    float* __restrict__ out_amax_b
) {
    __shared__ float s_dbg[8][256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float mx_a = 0.0f;
    float mx = 0.0f;
    float dbg[8] = {0,0,0,0,0,0,0,0};
    const int n8_a = d_qin_pad >> 3;
    const int stride = (int)gridDim.x * 8;
    for (int bt = (int)blockIdx.x * 8 + warp; bt < BT; bt += stride) {
        if (q_in_k && out_amax_a) {
            const uint4* qp = reinterpret_cast<const uint4*>(q_in_k + (size_t)bt * d_qin_pad);
            for (int c8 = lane; c8 < n8_a; c8 += 32) {
                mx_a = fmaxf(mx_a, qv7_moe::bf16x8_amax(__ldg(qp + c8)));
            }
        }
        const int t = bt % T;
        const size_t ib = (size_t)bt * 256u;
        const uint4 ltv = __ldg(reinterpret_cast<const uint4*>(d_qlt + ib) + lane);
        const uint4 gmv = __ldg(reinterpret_cast<const uint4*>(d_gmem + ib) + lane);
        mx = fmaxf(mx, fmaxf(qv7_moe::bf16x8_amax(ltv), qv7_moe::bf16x8_amax(gmv)));
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gmv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(gb[i]);
            dbg[i * 2 + 0] += f.x; dbg[i * 2 + 1] += f.y;
        }
        const float theta = (float)t * __ldg(inv_freq + lane);
        float sn, cs;
        __sincosf(theta, &sn, &cs);
        sn = -sn;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const size_t hb = (size_t)h * 64u;
            const float x0 = __bfloat162float(__ldg(d_qep + ib + hb + lane));
            const float x1 = __bfloat162float(__ldg(d_qep + ib + hb + 32u + lane));
            mx = fmaxf(mx, fmaxf(fabsf(fmaf(x0, cs, -x1 * sn)), fabsf(fmaf(x0, sn, x1 * cs))));
        }
    }
    mx_a = block_reduce_max8_oq7(mx_a);
    if (tid == 0 && out_amax_a && mx_a > 0.0f) atomic_max_nonneg_f32_oq7(out_amax_a, mx_a);
    mx = block_reduce_max8_oq7(mx);
    if (tid == 0 && mx > 0.0f) atomic_max_nonneg_f32_oq7(out_amax_b, mx);
    if (d_b_gmem) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_dbg[warp][lane * 8 + j] = dbg[j];
        __syncthreads();
        const float sb = (s_dbg[0][tid] + s_dbg[1][tid]) + (s_dbg[2][tid] + s_dbg[3][tid]) +
                         (s_dbg[4][tid] + s_dbg[5][tid]) + (s_dbg[6][tid] + s_dbg[7][tid]);
        if (sb != 0.0f) red_global_add_f32_oq7(&d_b_gmem[tid], sb);
    }
}

/* Direct quant+transpose from 3 [BT, 256] tensors (with inverse RoPE on src0 if inv_freq!=nullptr!)
 * into fp8_b [BT, R_tot] and fp8_b_tr [R_tot, BT]. R_tot in {512, 768}. */
template <bool ROPE0>
__global__ void __launch_bounds__(128) k_quant_tr_concat256_bwd(
    int BT, int T, int R_tot,
    const __nv_bfloat16* __restrict__ src0,
    const __nv_bfloat16* __restrict__ src1,
    const __nv_bfloat16* __restrict__ src2,
    const float* __restrict__ inv_freq,
    const float* __restrict__ inv_scale_ptr,
    uint8_t* __restrict__ dst_rm,
    uint8_t* __restrict__ dst_tr
) {
    __shared__ __align__(16) uint8_t s_tile[32][36];
    const float inv_s = *inv_scale_ptr;
    const int n_rt = (BT + 31) >> 5;
    const int n_ct = R_tot >> 5;
    const int n_tiles = n_rt * n_ct;
    const int tid = threadIdx.x;
    const int r_in = tid >> 2;
    const int c_in = (tid & 3) << 3;
    const int c_out = tid >> 2;
    const int r_out = (tid & 3) << 3;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        const int rt = tile / n_ct;
        const int ct = tile - rt * n_ct;
        const int r0 = rt << 5;
        const int c0 = ct << 5;
        const int gr = r0 + r_in;
        const int gc = c0 + c_in;
        uint32_t p0 = 0u, p1 = 0u;
        if (gr < BT) {
            const int part = c0 >> 8; /* 0, 1, or 2 */
            const int lc = (c0 & 255) + c_in;
            const __nv_bfloat16* sp = (part == 0) ? src0 : ((part == 1) ? src1 : src2);
            const size_t ib = (size_t)gr * 256u;
            if constexpr (ROPE0) {
                if (part == 0) {
                    const int t = gr % T;
                    const int h = lc >> 6;
                    const int d = lc & 63;
                    const int half = d & 31;
                    const int hi = d >> 5;
                    const size_t hb = ib + (size_t)h * 64u + (size_t)half;
                    const uint4 r0 = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(sp + hb));
                    const uint4 r1 = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(sp + hb + 32u));
                    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                    const float4 f0 = __ldg(reinterpret_cast<const float4*>(inv_freq + half));
                    const float4 f1 = __ldg(reinterpret_cast<const float4*>(inv_freq + half + 4));
                    const float fr[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
                    float qf[8];
                    const float tf = (float)t;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 v0 = __bfloat1622float2(b0[i]);
                        const float2 v1 = __bfloat1622float2(b1[i]);
                        float sn0, cs0, sn1, cs1;
                        __sincosf(tf * fr[i * 2 + 0], &sn0, &cs0); sn0 = -sn0;
                        __sincosf(tf * fr[i * 2 + 1], &sn1, &cs1); sn1 = -sn1;
                        qf[i * 2 + 0] = (hi == 0 ? fmaf(v0.x, cs0, -v1.x * sn0) : fmaf(v0.x, sn0, v1.x * cs0)) * inv_s;
                        qf[i * 2 + 1] = (hi == 0 ? fmaf(v0.y, cs1, -v1.y * sn1) : fmaf(v0.y, sn1, v1.y * cs1)) * inv_s;
                    }
                    p0 = qv7_moe::pack_e4m3x4(qf[0], qf[1], qf[2], qf[3]);
                    p1 = qv7_moe::pack_e4m3x4(qf[4], qf[5], qf[6], qf[7]);
                } else {
                    const uint4 raw = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(sp + ib + lc));
                    qv7_moe::BF16x8 v; std::memcpy(&v, &raw, 16);
                    const uint2 q = qv7_moe::bf16x8_to_fp8x8(v, inv_s);
                    p0 = q.x; p1 = q.y;
                }
            } else {
                const uint4 raw = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(sp + ib + lc));
                qv7_moe::BF16x8 v; std::memcpy(&v, &raw, 16);
                const uint2 q = qv7_moe::bf16x8_to_fp8x8(v, inv_s);
                p0 = q.x; p1 = q.y;
            }
            *reinterpret_cast<uint2*>(dst_rm + (size_t)gr * R_tot + gc) = make_uint2(p0, p1);
        }
        *reinterpret_cast<uint32_t*>(&s_tile[r_in][c_in]) = p0;
        *reinterpret_cast<uint32_t*>(&s_tile[r_in][c_in + 4]) = p1;
        __syncthreads();
        const int oc = c0 + c_out;
        const int or0 = r0 + r_out;
        if (or0 + 8 <= BT && ((BT & 7) == 0)) {
            uint32_t lo = ((uint32_t)s_tile[r_out+0][c_out]) | ((uint32_t)s_tile[r_out+1][c_out]<<8) |
                          ((uint32_t)s_tile[r_out+2][c_out]<<16) | ((uint32_t)s_tile[r_out+3][c_out]<<24);
            uint32_t hi = ((uint32_t)s_tile[r_out+4][c_out]) | ((uint32_t)s_tile[r_out+5][c_out]<<8) |
                          ((uint32_t)s_tile[r_out+6][c_out]<<16) | ((uint32_t)s_tile[r_out+7][c_out]<<24);
            *reinterpret_cast<uint2*>(dst_tr + (size_t)oc * BT + or0) = make_uint2(lo, hi);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) if (or0 + j < BT) dst_tr[(size_t)oc * BT + or0 + j] = s_tile[r_out + j][c_out];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_swiglu_bwd_amax_dgsh_d256(
    int BT, int d_inp_pad,
    const __nv_bfloat16* __restrict__ sh_gu_pre,
    const __nv_bfloat16* __restrict__ d_sh_h,
    __nv_bfloat16* __restrict__ d_sh_gu,
    const __nv_bfloat16* __restrict__ inp_k,
    const __nv_bfloat16* __restrict__ d_gate,
    float* __restrict__ d_b_g,
    float* __restrict__ d_b_sh1,
    float* __restrict__ out_amax_a,
    float* __restrict__ out_amax_b
) {
    __shared__ float s_db[8][256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int half = lane >> 4; /* 0 = gate, 1 = up (d_shared == 128) */
    const int c8_s = lane & 15;
    float mx_a = 0.0f;
    float mx = 0.0f;
    float dbg[8] = {0,0,0,0,0,0,0,0};
    float dbs[8] = {0,0,0,0,0,0,0,0};
    const int n8_a = d_inp_pad >> 3;
    const int stride = (int)gridDim.x * 8;
    for (int bt = (int)blockIdx.x * 8 + warp; bt < BT; bt += stride) {
        if (inp_k && out_amax_a) {
            const uint4* ip = reinterpret_cast<const uint4*>(inp_k + (size_t)bt * d_inp_pad);
            for (int c8 = lane; c8 < n8_a; c8 += 32) {
                mx_a = fmaxf(mx_a, qv7_moe::bf16x8_amax(__ldg(ip + c8)));
            }
        }
        const size_t ib = (size_t)bt * 256u;
        const size_t ih = (size_t)bt * 128u;
        const uint4 gpr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(sh_gu_pre + ib) + c8_s);
        const uint4 upr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(sh_gu_pre + ib) + c8_s + 16);
        const uint4 dhr = qv7_moe::ld_cs_u4(reinterpret_cast<const uint4*>(d_sh_h + ih) + c8_s);
        const __nv_bfloat162* gb_s = reinterpret_cast<const __nv_bfloat162*>(&gpr);
        const __nv_bfloat162* ub_s = reinterpret_cast<const __nv_bfloat162*>(&upr);
        const __nv_bfloat162* dhb_s = reinterpret_cast<const __nv_bfloat162*>(&dhr);
        uint4 sv;
        uint32_t* sp = reinterpret_cast<uint32_t*>(&sv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb_s[i]);
            const float2 uf = __bfloat1622float2(ub_s[i]);
            const float2 dhf = __bfloat1622float2(dhb_s[i]);
            const float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
            float y0, y1;
            if (half == 0) {
                y0 = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0));
                y1 = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1));
            } else {
                y0 = dhf.x * gf.x * s0;
                y1 = dhf.y * gf.y * s1;
            }
            dbs[i * 2 + 0] += y0;
            dbs[i * 2 + 1] += y1;
            sp[i] = pack_bf16x2_oq7(y0, y1);
        }
        reinterpret_cast<uint4*>(d_sh_gu + ib)[lane] = sv;
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(d_gate + ib) + lane);
        mx = fmaxf(mx, fmaxf(qv7_moe::bf16x8_amax(gv), qv7_moe::bf16x8_amax(sv)));
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            dbg[i * 2 + 0] += gf.x;
            dbg[i * 2 + 1] += gf.y;
        }
    }
    mx_a = block_reduce_max8_oq7(mx_a);
    if (tid == 0 && out_amax_a && mx_a > 0.0f) atomic_max_nonneg_f32_oq7(out_amax_a, mx_a);
    mx = block_reduce_max8_oq7(mx);
    if (tid == 0 && mx > 0.0f) atomic_max_nonneg_f32_oq7(out_amax_b, mx);
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_db[warp][lane * 8 + j] = dbg[j];
    __syncthreads();
    if (d_b_g) {
        const float sb = (s_db[0][tid] + s_db[1][tid]) + (s_db[2][tid] + s_db[3][tid]) +
                         (s_db[4][tid] + s_db[5][tid]) + (s_db[6][tid] + s_db[7][tid]);
        if (sb != 0.0f) red_global_add_f32_oq7(&d_b_g[tid], sb);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_db[warp][lane * 8 + j] = dbs[j];
    __syncthreads();
    if (d_b_sh1) {
        const float sb = (s_db[0][tid] + s_db[1][tid]) + (s_db[2][tid] + s_db[3][tid]) +
                         (s_db[4][tid] + s_db[5][tid]) + (s_db[6][tid] + s_db[7][tid]);
        if (sb != 0.0f) red_global_add_f32_oq7(&d_b_sh1[tid], sb);
    }
}

__global__ void __launch_bounds__(256) k_amax_dgsh_bwd_only(
    int BT, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_k,
    const __nv_bfloat16* __restrict__ d_gate,
    const __nv_bfloat16* __restrict__ d_sh_gu,
    float* __restrict__ d_b_g,
    float* __restrict__ d_b_sh1,
    float* __restrict__ out_amax_a,
    float* __restrict__ out_amax_b
) {
    __shared__ float s_db[8][256];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float mx_a = 0.0f;
    float mx = 0.0f;
    float dbg[8] = {0,0,0,0,0,0,0,0};
    float dbs[8] = {0,0,0,0,0,0,0,0};
    const int n8_a = d_inp_pad >> 3;
    const int stride = (int)gridDim.x * 8;
    for (int bt = (int)blockIdx.x * 8 + warp; bt < BT; bt += stride) {
        if (inp_k && out_amax_a) {
            const uint4* ip = reinterpret_cast<const uint4*>(inp_k + (size_t)bt * d_inp_pad);
            for (int c8 = lane; c8 < n8_a; c8 += 32) {
                mx_a = fmaxf(mx_a, qv7_moe::bf16x8_amax(__ldg(ip + c8)));
            }
        }
        const size_t ib = (size_t)bt * 256u;
        const uint4 gv = __ldg(reinterpret_cast<const uint4*>(d_gate + ib) + lane);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(d_sh_gu + ib) + lane);
        mx = fmaxf(mx, fmaxf(qv7_moe::bf16x8_amax(gv), qv7_moe::bf16x8_amax(sv)));
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 gf = __bfloat1622float2(gb[i]);
            const float2 sf = __bfloat1622float2(sb[i]);
            dbg[i*2+0] += gf.x; dbg[i*2+1] += gf.y;
            dbs[i*2+0] += sf.x; dbs[i*2+1] += sf.y;
        }
    }
    mx_a = block_reduce_max8_oq7(mx_a);
    if (tid == 0 && out_amax_a && mx_a > 0.0f) atomic_max_nonneg_f32_oq7(out_amax_a, mx_a);
    mx = block_reduce_max8_oq7(mx);
    if (tid == 0 && mx > 0.0f) atomic_max_nonneg_f32_oq7(out_amax_b, mx);
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_db[warp][lane * 8 + j] = dbg[j];
    __syncthreads();
    if (d_b_g) {
        const float sb = (s_db[0][tid] + s_db[1][tid]) + (s_db[2][tid] + s_db[3][tid]) +
                         (s_db[4][tid] + s_db[5][tid]) + (s_db[6][tid] + s_db[7][tid]);
        if (sb != 0.0f) red_global_add_f32_oq7(&d_b_g[tid], sb);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_db[warp][lane * 8 + j] = dbs[j];
    __syncthreads();
    if (d_b_sh1) {
        const float sb = (s_db[0][tid] + s_db[1][tid]) + (s_db[2][tid] + s_db[3][tid]) +
                         (s_db[4][tid] + s_db[5][tid]) + (s_db[6][tid] + s_db[7][tid]);
        if (sb != 0.0f) red_global_add_f32_oq7(&d_b_sh1[tid], sb);
    }
}

__global__ void __launch_bounds__(256) k_split_accum_dw_parts_f32(
    const float* __restrict__ src,
    float* __restrict__ dst0, size_t n0,
    float* __restrict__ dst1, size_t n1,
    float* __restrict__ dst2, size_t n2
) {
    if (((n0 | n1 | n2) & 3u) == 0u && is_aligned(src, 16u) && is_aligned(dst0, 16u) &&
        is_aligned(dst1, 16u) && (!dst2 || is_aligned(dst2, 16u))) {
        const size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        const size_t a4 = n0 >> 2, b4 = n1 >> 2, c4 = n2 >> 2;
        if (i4 < a4) {
            float4 d = reinterpret_cast<float4*>(dst0)[i4];
            const float4 s = __ldg(reinterpret_cast<const float4*>(src) + i4);
            reinterpret_cast<float4*>(dst0)[i4] = make_float4(d.x + s.x, d.y + s.y, d.z + s.z, d.w + s.w);
        } else if (i4 < a4 + b4) {
            const size_t j = i4 - a4;
            float4 d = reinterpret_cast<float4*>(dst1)[j];
            const float4 s = __ldg(reinterpret_cast<const float4*>(src) + i4);
            reinterpret_cast<float4*>(dst1)[j] = make_float4(d.x + s.x, d.y + s.y, d.z + s.z, d.w + s.w);
        } else if (dst2 && i4 < a4 + b4 + c4) {
            const size_t j = i4 - a4 - b4;
            float4 d = reinterpret_cast<float4*>(dst2)[j];
            const float4 s = __ldg(reinterpret_cast<const float4*>(src) + i4);
            reinterpret_cast<float4*>(dst2)[j] = make_float4(d.x + s.x, d.y + s.y, d.z + s.z, d.w + s.w);
        }
        return;
    }
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n0) dst0[i] += src[i];
    else if (i < n0 + n1) dst1[i - n0] += src[i];
    else if (dst2 && i < n0 + n1 + n2) dst2[i - n0 - n1] += src[i];
}

__global__ void __launch_bounds__(256) k_split_gsh_bias_fwd(
    int BT, int d_z, int d_sh_gu,
    const __nv_bfloat16* __restrict__ gsh,
    const float* __restrict__ b_g,
    const float* __restrict__ b_sh1,
    __nv_bfloat16* __restrict__ gate_pre_out,
    __nv_bfloat16* __restrict__ sh_gu_pre_out
) {
    const int tot = d_z + d_sh_gu;
    const int n8_z = d_z >> 3;
    const int n8_sh = d_sh_gu >> 3;
    const int n8_tot = n8_z + n8_sh;
    const size_t idx8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total8 = (size_t)BT * n8_tot;
    if (idx8 >= total8) return;
    const int bt = (int)(idx8 / n8_tot);
    const int c8 = (int)(idx8 - (size_t)bt * n8_tot);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(gsh + (size_t)bt * tot) + c8);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 o;
    uint32_t* op = reinterpret_cast<uint32_t*>(&o);
    if (c8 < n8_z) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(b_g + c8 * 8));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(b_g + c8 * 8 + 4));
        const float ba[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(bp[i]); op[i] = pack_bf16x2_oq7(f.x + ba[i*2], f.y + ba[i*2+1]); }
        reinterpret_cast<uint4*>(gate_pre_out + (size_t)bt * d_z)[c8] = o;
    } else {
        const int s8 = c8 - n8_z;
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(b_sh1 + s8 * 8));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(b_sh1 + s8 * 8 + 4));
        const float ba[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(bp[i]); op[i] = pack_bf16x2_oq7(f.x + ba[i*2], f.y + ba[i*2+1]); }
        reinterpret_cast<uint4*>(sh_gu_pre_out + (size_t)bt * d_sh_gu)[s8] = o;
    }
}

__global__ void __launch_bounds__(256) k_ce_fwd_tick(
    int BT, int V,
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ bias_f32,
    const uint32_t* __restrict__ targets,
    float* __restrict__ ce_out,
    float* __restrict__ lse_out,
    uint32_t* __restrict__ pred_out,
    float* __restrict__ max_err_out = nullptr
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const __nv_bfloat16* row = logits + (size_t)bt * V;
    float lm = -FLT_MAX;
    float ld = 0.0f;
    int la = 0x7fffffff;

    const bool vec8 = ((V & 7) == 0) && is_aligned(logits, 16u) && (!bias_f32 || is_aligned(bias_f32, 16u));
    if (vec8) {
        const int n8 = V >> 3;
        const uint4* r8 = reinterpret_cast<const uint4*>(row);
        const float4* b4 = bias_f32 ? reinterpret_cast<const float4*>(bias_f32) : nullptr;
        for (int c8 = threadIdx.x; c8 < n8; c8 += blockDim.x) {
            uint4 raw = __ldg(r8 + c8);
            __nv_bfloat162 p0, p1, p2, p3;
            std::memcpy(&p0, &raw.x, 4);
            std::memcpy(&p1, &raw.y, 4);
            std::memcpy(&p2, &raw.z, 4);
            std::memcpy(&p3, &raw.w, 4);
            float2 f0 = __bfloat1622float2(p0);
            float2 f1 = __bfloat1622float2(p1);
            float2 f2 = __bfloat1622float2(p2);
            float2 f3 = __bfloat1622float2(p3);
            float vals[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            if (b4) {
                float4 bv0 = __ldg(b4 + c8 * 2);
                float4 bv1 = __ldg(b4 + c8 * 2 + 1);
                vals[0] += bv0.x; vals[1] += bv0.y; vals[2] += bv0.z; vals[3] += bv0.w;
                vals[4] += bv1.x; vals[5] += bv1.y; vals[6] += bv1.z; vals[7] += bv1.w;
            }
            const int v0 = c8 << 3;
            float tm = vals[0]; int ta = v0;
            #pragma unroll
            for (int k = 1; k < 8; ++k) {
                if (better_pair(vals[k], v0 + k, tm, ta)) { tm = vals[k]; ta = v0 + k; }
            }
            float td = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) td += __expf(vals[k] - tm);
            if (lm == -FLT_MAX) {
                lm = tm; la = ta; ld = td;
            } else if (better_pair(tm, ta, lm, la)) {
                ld = ld * __expf(lm - tm) + td;
                lm = tm; la = ta;
            } else {
                ld = ld + td * __expf(tm - lm);
            }
        }
    } else {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float lv = __bfloat162float(row[v]) + (bias_f32 ? bias_f32[v] : 0.0f);
            if (lm == -FLT_MAX) {
                lm = lv; la = v; ld = 1.0f;
            } else if (better_pair(lv, v, lm, la)) {
                ld = ld * expf(lm - lv) + 1.0f;
                lm = lv; la = v;
            } else {
                ld += expf(lv - lm);
            }
        }
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ int s_arg[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float wm = lm, wd = ld;
    int wa = la;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, wm, off);
        float od = __shfl_xor_sync(0xffffffffu, wd, off);
        int oa = __shfl_xor_sync(0xffffffffu, wa, off);
        if (om != -FLT_MAX) {
            if (wm == -FLT_MAX) { wm = om; wd = od; wa = oa; }
            else if (better_pair(om, oa, wm, wa)) { wd = wd * expf(wm - om) + od; wm = om; wa = oa; }
            else { wd = wd + od * expf(om - wm); }
        }
    }
    if (lane == 0) { s_max[warp] = wm; s_sum[warp] = wd; s_arg[warp] = wa; }
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < 8) ? s_max[lane] : -FLT_MAX;
        float bd = (lane < 8) ? s_sum[lane] : 0.0f;
        int ba = (lane < 8) ? s_arg[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, bm, off);
            float od = __shfl_xor_sync(0xffffffffu, bd, off);
            int oa = __shfl_xor_sync(0xffffffffu, ba, off);
            if (om != -FLT_MAX) {
                if (bm == -FLT_MAX) { bm = om; bd = od; ba = oa; }
                else if (better_pair(om, oa, bm, ba)) { bd = bd * expf(bm - om) + od; bm = om; ba = oa; }
                else { bd = bd + od * expf(om - bm); }
            }
        }
        if (lane == 0) {
            const float lse = bm + logf(bd);
            lse_out[bt] = lse;
            pred_out[bt] = (uint32_t)ba;
            const uint32_t tgt = targets[bt];
            if (tgt != OSAI_QUARTZ_V7_IGNORE_TARGET && tgt < (uint32_t)V) {
                const float lt = __bfloat162float(row[tgt]) + (bias_f32 ? bias_f32[tgt] : 0.0f);
                const float ce = lse - lt;
                ce_out[bt] = ce;
                if (max_err_out) {
                    const float p_max = expf(bm - lse);
                    const float p_tgt = expf(-ce);
                    max_err_out[bt] = fmaxf(p_max, 1.0f - p_tgt);
                }
            } else {
                ce_out[bt] = 0.0f;
                if (max_err_out) max_err_out[bt] = 0.0f;
            }
        }
    }
}

/* Exact FP8 scale for d_logits computed from tiny BT-length max_err_out (ZERO HBM logits read!). */
__global__ void __launch_bounds__(256) k_ce_bwd_scale_from_err(
    int BT, float loss_scale,
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ p_ce,
    const float* __restrict__ max_err,
    float* __restrict__ out_amax,
    float* __restrict__ out_scale,
    float* __restrict__ out_inv
) {
    const float eff_ls = d_sp ? d_sp->loss_scale : loss_scale;
    float local_max = 0.0f;
    for (int bt = threadIdx.x; bt < BT; bt += blockDim.x) {
        const uint32_t tgt = targets[bt];
        if (tgt != OSAI_QUARTZ_V7_IGNORE_TARGET) {
            const float am = fabsf(eff_ls * p_ce[bt]) * max_err[bt];
            if (am > local_max) local_max = am;
        }
    }
    local_max = warp_reduce_max(local_max);
    __shared__ float s_max[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? s_max[lane] : 0.0f;
        w = warp_reduce_max(w);
        if (lane == 0) {
            *out_amax = w;
            finalize_one_scale(out_amax, out_scale, out_inv);
        }
    }
}

/* Fused OutHead backward: reads logits_tmp ONCE in [32, 32] tiles, computes
 * d_val = d_ce * (exp(lv - lse) - ind), emits BOTH fp8_b (row-major) and fp8_b_tr
 * (transposed) AND accumulates d_b_out[v] via 1 atomicAdd per (bt_stripe, v)!
 * Eliminates BF16 d_logits write (134MB) + read (134MB) + b_out col_sum (1.33ms)!
 */
__global__ void __launch_bounds__(128, 4) k_ce_bwd_to_fp8_and_tr(
    int BT, int V, float loss_scale,
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ bias_f32,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ lse,
    const float* __restrict__ p_ce,
    const float* __restrict__ inv_scale_ptr,
    uint8_t* __restrict__ dst_rm,
    uint8_t* __restrict__ dst_tr,
    float* __restrict__ d_b_out
) {
    /* [64 BT, 32 V] tile -> 8-byte uint2 coalesced dst_tr writes (2x fewer cache sectors!). */
    __shared__ __align__(16) uint8_t s_tile[64][36];
    __shared__ float s_db[4][32];

    const float eff_ls = d_sp ? d_sp->loss_scale : loss_scale;
    const float inv_scale = *inv_scale_ptr;
    const int tid = threadIdx.x;
    const int r_l = tid >> 2;          /* 0..31 */
    const int c4 = tid & 3;            /* 0..3 */
    const int c_l = c4 << 3;           /* 0, 8, 16, 24 */
    const int v0 = (int)blockIdx.x * 32;
    const int gv = v0 + c_l;
    const int n_bt_tiles = (BT + 63) >> 6;
    const bool col_full = (gv + 8 <= V);

    float b_val[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (bias_f32 && col_full) {
        const float4 bv0 = __ldg(reinterpret_cast<const float4*>(bias_f32 + gv));
        const float4 bv1 = __ldg(reinterpret_cast<const float4*>(bias_f32 + gv + 4));
        b_val[0] = bv0.x; b_val[1] = bv0.y; b_val[2] = bv0.z; b_val[3] = bv0.w;
        b_val[4] = bv1.x; b_val[5] = bv1.y; b_val[6] = bv1.z; b_val[7] = bv1.w;
    } else if (bias_f32) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) if (gv + k < V) b_val[k] = __ldg(bias_f32 + gv + k);
    }

    float db_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int out_r = tid >> 2;        /* 0..31 */
    const int out_c8 = (tid & 3) << 3; /* 0, 8, 16, 24 */

    for (int bt_t = (int)blockIdx.y; bt_t < n_bt_tiles; bt_t += (int)gridDim.y) {
        const int r0 = bt_t << 6;
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int sr = r_l + hf * 32;
            const int gr = r0 + sr;
            uint32_t q0 = 0u, q1 = 0u;
            if (gr < BT && col_full) {
                const uint32_t tgt = __ldg(targets + gr);
                if (tgt != OSAI_QUARTZ_V7_IGNORE_TARGET && tgt < (uint32_t)V) {
                    const float lse_v = __ldg(lse + gr);
                    const float d_ce = eff_ls * __ldg(p_ce + gr);
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(logits + (size_t)gr * V + gv));
                    __nv_bfloat162 p0, p1, p2, p3;
                    std::memcpy(&p0, &raw.x, 4); std::memcpy(&p1, &raw.y, 4);
                    std::memcpy(&p2, &raw.z, 4); std::memcpy(&p3, &raw.w, 4);
                    float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                    float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
                    float dv[8];
                    dv[0] = d_ce * (__expf(f0.x + b_val[0] - lse_v) - (((uint32_t)(gv + 0) == tgt) ? 1.0f : 0.0f));
                    dv[1] = d_ce * (__expf(f0.y + b_val[1] - lse_v) - (((uint32_t)(gv + 1) == tgt) ? 1.0f : 0.0f));
                    dv[2] = d_ce * (__expf(f1.x + b_val[2] - lse_v) - (((uint32_t)(gv + 2) == tgt) ? 1.0f : 0.0f));
                    dv[3] = d_ce * (__expf(f1.y + b_val[3] - lse_v) - (((uint32_t)(gv + 3) == tgt) ? 1.0f : 0.0f));
                    dv[4] = d_ce * (__expf(f2.x + b_val[4] - lse_v) - (((uint32_t)(gv + 4) == tgt) ? 1.0f : 0.0f));
                    dv[5] = d_ce * (__expf(f2.y + b_val[5] - lse_v) - (((uint32_t)(gv + 5) == tgt) ? 1.0f : 0.0f));
                    dv[6] = d_ce * (__expf(f3.x + b_val[6] - lse_v) - (((uint32_t)(gv + 6) == tgt) ? 1.0f : 0.0f));
                    dv[7] = d_ce * (__expf(f3.y + b_val[7] - lse_v) - (((uint32_t)(gv + 7) == tgt) ? 1.0f : 0.0f));
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) db_acc[k] += dv[k];
                    q0 = qv7_moe::pack_e4m3x4(dv[0] * inv_scale, dv[1] * inv_scale, dv[2] * inv_scale, dv[3] * inv_scale);
                    q1 = qv7_moe::pack_e4m3x4(dv[4] * inv_scale, dv[5] * inv_scale, dv[6] * inv_scale, dv[7] * inv_scale);
                }
                uint2 pk{q0, q1};
                *reinterpret_cast<uint2*>(dst_rm + (size_t)gr * V + gv) = pk;
            } else if (gr < BT) {
                const uint32_t tgt = __ldg(targets + gr);
                const bool active = (tgt != OSAI_QUARTZ_V7_IGNORE_TARGET && tgt < (uint32_t)V);
                const float lse_v = active ? __ldg(lse + gr) : 0.0f;
                const float d_ce = active ? (eff_ls * __ldg(p_ce + gr)) : 0.0f;
                uint8_t bytes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (gv + k < V && active) {
                        float lv = __bfloat162float(logits[(size_t)gr * V + gv + k]) + b_val[k];
                        float dv = d_ce * (expf(lv - lse_v) - (((uint32_t)(gv + k) == tgt) ? 1.0f : 0.0f));
                        db_acc[k] += dv;
                        bytes[k] = (uint8_t)__nv_cvt_float_to_fp8(dv * inv_scale, __NV_SATFINITE, __NV_E4M3);
                        dst_rm[(size_t)gr * V + gv + k] = bytes[k];
                    }
                }
                std::memcpy(&q0, bytes, 4);
                std::memcpy(&q1, bytes + 4, 4);
            }
            *reinterpret_cast<uint32_t*>(&s_tile[sr][c_l]) = q0;
            *reinterpret_cast<uint32_t*>(&s_tile[sr][c_l + 4]) = q1;
        }
        __syncthreads();

        const int orow = v0 + out_r;
        const bool full = (r0 + 64 <= BT) && (v0 + 32 <= V);
        if (full && ((BT & 7) == 0)) {
            #pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int sc = out_c8 + hf * 32;
                const uint32_t lo =
                    ((uint32_t)s_tile[sc + 0][out_r]) |
                    ((uint32_t)s_tile[sc + 1][out_r] << 8) |
                    ((uint32_t)s_tile[sc + 2][out_r] << 16) |
                    ((uint32_t)s_tile[sc + 3][out_r] << 24);
                const uint32_t hi =
                    ((uint32_t)s_tile[sc + 4][out_r]) |
                    ((uint32_t)s_tile[sc + 5][out_r] << 8) |
                    ((uint32_t)s_tile[sc + 6][out_r] << 16) |
                    ((uint32_t)s_tile[sc + 7][out_r] << 24);
                *reinterpret_cast<uint2*>(dst_tr + (size_t)orow * BT + r0 + sc) = make_uint2(lo, hi);
            }
        } else if (orow < V) {
            #pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const int sc = out_c8 + hf * 32;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (r0 + sc + k < BT) {
                        dst_tr[(size_t)orow * BT + r0 + sc + k] = s_tile[sc + k][out_r];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (d_b_out) {
        const int warp = tid >> 5;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float s = db_acc[k];
            #pragma unroll
            for (int off = 16; off >= 4; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if ((r_l & 7) == 0) s_db[warp][c_l + k] = s;
        }
        __syncthreads();
        if (tid < 32 && v0 + tid < V) {
            float total = s_db[0][tid] + s_db[1][tid] + s_db[2][tid] + s_db[3][tid];
            if (total != 0.0f) red_global_add_f32_oq7(&d_b_out[v0 + tid], total);
        }
    }
}

__global__ void __launch_bounds__(256) k_ce_bwd_inplace(
    int BT, int V, float loss_scale,
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ bias_f32,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ lse,
    const float* __restrict__ p_ce,
    __nv_bfloat16* __restrict__ d_logits,
    float* __restrict__ out_amax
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
    const float eff_ls = d_sp ? d_sp->loss_scale : loss_scale;
    const float lse_v = lse[bt];
    const float d_ce = eff_ls * p_ce[bt];
    float local_max = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        const float lv = __bfloat162float(logits[base + v]) + (bias_f32 ? bias_f32[v] : 0.0f);
        const float prob = expf(lv - lse_v);
        const float ind = ((uint32_t)v == tgt) ? 1.0f : 0.0f;
        const __nv_bfloat16 bf = __float2bfloat16_rn(d_ce * (prob - ind));
        d_logits[base + v] = bf;
        if (out_amax) local_max = fmaxf(local_max, fabsf(__bfloat162float(bf)));
    }
    if (out_amax) {
        __shared__ float s_max[8];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        local_max = warp_reduce_max(local_max);
        if (lane == 0) s_max[warp] = local_max;
        __syncthreads();
        if (warp == 0) {
            float w = (lane < 8) ? s_max[lane] : 0.0f;
            w = warp_reduce_max(w);
            if (lane == 0) atomic_max_nonneg_f32(out_amax, w);
        }
    }
}

/* Metrics layout in device double[11]:
 * [0]=loss, [1]=ce_pop, [2]=ce_final, [3]=ticks, [4]=effort, [5]=settle,
 * [6]=correct_pop, [7]=correct_final, [8]=active, [9]=grad_sq_norm, [10]=ce_discrete */
__global__ void __launch_bounds__(256) k_survival_and_loss_bwd(
    int BT, int k_max, int halt_k0,
    float alpha_final, float beta_tick, float beta_effort, float pop_threshold,
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    const float* __restrict__ d_ctrl_beta_tick,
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
    const float eff_alpha = d_sp ? d_sp->alpha_final : alpha_final;
    const float eff_bt = d_sp ? (d_sp->use_device_beta_tick ? (*d_ctrl_beta_tick) : d_sp->beta_tick) : beta_tick;
    const float eff_be = d_sp ? d_sp->beta_effort : beta_effort;
    double l_loss = 0.0, l_ce = 0.0, l_ce_f = 0.0, l_ce_d = 0.0, l_ticks = 0.0, l_eff = 0.0, l_set = 0.0;
    double l_corr = 0.0, l_corr_f = 0.0, l_act = 0.0;

    if (bt < BT) {
        const float one_m_alpha = 1.0f - eff_alpha;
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
                p_ce_all[idx] = one_m_alpha * s + eff_alpha;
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
                d_effort_loss_all[idx] = eff_be * surv_k;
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
            l_loss = (double)one_m_alpha * (double)ce_pos + (double)eff_alpha * (double)ce_final
                   + (double)eff_bt * (double)tk_pos + (double)eff_be * (double)ef_pos;

            const size_t last_idx = (size_t)(k_max - 1) * BT + bt;
            const float d_p_last = one_m_alpha * ce_all[last_idx] + eff_bt * (float)k_max;
            const float d_s_last = eff_be * effort_all[last_idx];
            float d_s_carry = d_p_last + d_s_last;
            d_h_all[last_idx] = 0.0f;
            for (int k = k_max - 2; k >= halt_k0; --k) {
                const size_t idx = (size_t)k * BT + bt;
                const float d_pk = one_m_alpha * ce_all[idx] + eff_bt * (float)(k + 1);
                const float d_sk = eff_be * effort_all[idx];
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

__global__ void k_scale_slice_f32(
    const float* __restrict__ src, float* __restrict__ dst, float s,
    const OsaiQuartzV7StepParams* __restrict__ d_sp, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * (d_sp ? d_sp->loss_scale : s);
}

struct GradNormDesc {
    const float* ptr;
    size_t n;
};

__global__ void __launch_bounds__(256) k_grad_sq_norm_all_f32(
    const GradNormDesc* __restrict__ descs, int n_descs, double* __restrict__ out_sq
) {
    double s = 0.0;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int d = 0; d < n_descs; ++d) {
        const float* g = descs[d].ptr;
        const size_t n = descs[d].n;
        if (!g || n == 0) continue;
        if (is_aligned(g, 16u)) {
            const size_t n4 = n >> 2;
            const float4* g4 = reinterpret_cast<const float4*>(g);
            for (size_t i = tid; i < n4; i += stride) {
                const float4 v = __ldg(g4 + i);
                s += (double)v.x * (double)v.x + (double)v.y * (double)v.y +
                     (double)v.z * (double)v.z + (double)v.w * (double)v.w;
            }
            const size_t tail = n4 << 2;
            for (size_t i = tail + tid; i < n; i += stride) {
                const double gv = (double)g[i];
                s += gv * gv;
            }
        } else {
            for (size_t i = tid; i < n; i += stride) {
                const double gv = (double)g[i];
                s += gv * gv;
            }
        }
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
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    int is_ltm, int apply_wd,
    const double* __restrict__ grad_sq_norm_ptr
) {
    if (d_sp) {
        const float lm = (d_sp->ltm_lr_mult > 0.0f) ? d_sp->ltm_lr_mult : 1.0f;
        lr = is_ltm ? (d_sp->lr * lm) : d_sp->lr;
        beta1 = d_sp->beta1;
        beta2 = d_sp->beta2;
        eps = d_sp->eps;
        wd = apply_wd ? d_sp->wd : 0.0f;
        max_grad_norm = d_sp->grad_clip;
        inv_bc1 = d_sp->inv_bc1;
        inv_bc2 = d_sp->inv_bc2;
    }
    const float gnorm = (float)sqrt(*grad_sq_norm_ptr);
    const float clip = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;
    const float omb1 = 1.0f - beta1;
    const float omb2 = 1.0f - beta2;
    const float wd_scale = 1.0f - lr * wd;

    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n4 = n >> 2;
    if (is_aligned(w, 16u) && is_aligned(g_buf, 16u) && is_aligned(m_buf, 16u) && is_aligned(v_buf, 16u) &&
        (!w_bf16 || is_aligned(w_bf16, 8u))) {
        if (tid < n4) {
            float4 gv = reinterpret_cast<const float4*>(g_buf)[tid];
            float4 mv = reinterpret_cast<float4*>(m_buf)[tid];
            float4 vv = reinterpret_cast<float4*>(v_buf)[tid];
            float4 wv = reinterpret_cast<float4*>(w)[tid];
            auto upd = [&](float& w_e, float& m_e, float& v_e, float g_e) {
                const float gc = g_e * clip;
                m_e = fmaf(beta1, m_e, omb1 * gc);
                v_e = fmaf(beta2, v_e, omb2 * gc * gc);
                const float mh = m_e * inv_bc1;
                const float vh = v_e * inv_bc2;
                if (wd != 0.0f) w_e *= wd_scale;
                w_e -= lr * mh / (sqrtf(vh) + eps);
            };
            upd(wv.x, mv.x, vv.x, gv.x);
            upd(wv.y, mv.y, vv.y, gv.y);
            upd(wv.z, mv.z, vv.z, gv.z);
            upd(wv.w, mv.w, vv.w, gv.w);
            reinterpret_cast<float4*>(m_buf)[tid] = mv;
            reinterpret_cast<float4*>(v_buf)[tid] = vv;
            reinterpret_cast<float4*>(w)[tid] = wv;
            if (w_bf16) {
                uint2 bo;
                bo.x = pack_bf16x2_oq7(wv.x, wv.y);
                bo.y = pack_bf16x2_oq7(wv.z, wv.w);
                reinterpret_cast<uint2*>(w_bf16)[tid] = bo;
            }
            return;
        }
        const size_t i = (n4 << 2) + (tid - n4);
        if (tid >= n4 && i < n) {
            const float g = g_buf[i] * clip;
            float mv = fmaf(beta1, m_buf[i], omb1 * g);
            float vv = fmaf(beta2, v_buf[i], omb2 * g * g);
            m_buf[i] = mv;
            v_buf[i] = vv;
            float wv = w[i];
            if (wd != 0.0f) wv *= wd_scale;
            wv -= lr * (mv * inv_bc1) / (sqrtf(vv * inv_bc2) + eps);
            w[i] = wv;
            if (w_bf16) w_bf16[i] = __float2bfloat16_rn(wv);
        }
        return;
    }
    if (tid >= n) return;
    const float g = g_buf[tid] * clip;
    float mv = beta1 * m_buf[tid] + omb1 * g;
    float vv = beta2 * v_buf[tid] + omb2 * g * g;
    m_buf[tid] = mv;
    v_buf[tid] = vv;
    float wv = w[tid];
    if (wd != 0.0f) wv -= lr * wd * wv;
    wv -= lr * (mv * inv_bc1) / (sqrtf(vv * inv_bc2) + eps);
    w[tid] = wv;
    if (w_bf16) w_bf16[tid] = __float2bfloat16_rn(wv);
}

/* Strictly sparse masked-WD AdamW for dormant LTM value slots:
 * skips BOTH weight decay and moment updates on untouched/zero-grad rows,
 * float4 vectorized + uint2 BF16 store + fast exp(rs * log(beta)) bias correction! */
__global__ void __launch_bounds__(256) k_build_ltm_bc_lut(
    float beta1_in, float beta2_in,
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    float* __restrict__ bc1_lut,
    float* __restrict__ bc2_lut,
    float* __restrict__ meta
) {
    const float b1 = d_sp ? d_sp->beta1 : beta1_in;
    const float b2 = d_sp ? d_sp->beta2 : beta2_in;
    if (meta[0] == b1 && meta[1] == b2) return;
    const double lb1 = log((double)b1);
    const double lb2 = log((double)b2);
    for (int rs = threadIdx.x; rs < kLtmBcLutLen; rs += 256) {
        if (rs == 0) {
            bc1_lut[0] = 1.0f;
            bc2_lut[0] = 1.0f;
        } else if (rs == 1) {
            bc1_lut[1] = (float)(1.0 / (1.0 - (double)b1));
            bc2_lut[1] = (float)(1.0 / (1.0 - (double)b2));
        } else {
            const double td = (double)rs;
            bc1_lut[rs] = (float)(1.0 / (1.0 - exp(td * lb1)));
            bc2_lut[rs] = (float)(1.0 / (1.0 - exp(td * lb2)));
        }
    }
    if (threadIdx.x == 0) {
        meta[0] = b1;
        meta[1] = b2;
    }
}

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
    const OsaiQuartzV7StepParams* __restrict__ d_sp,
    int apply_wd,
    const double* __restrict__ grad_sq_norm_ptr,
    const float* __restrict__ bc1_lut,
    const float* __restrict__ bc2_lut
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (d_sp) {
        const float lm = (d_sp->ltm_lr_mult > 0.0f) ? d_sp->ltm_lr_mult : 1.0f;
        lr = d_sp->lr * lm;
        beta1 = d_sp->beta1;
        beta2 = d_sp->beta2;
        eps = d_sp->eps;
        wd = apply_wd ? d_sp->wd : 0.0f;
        max_grad_norm = d_sp->grad_clip;
    }

    const bool vec4 = ((row_dim & 3) == 0) && is_aligned(w, 16u) && is_aligned(g_buf, 16u) &&
                      is_aligned(m_buf, 16u) && is_aligned(v_buf, 16u) && (!w_bf16 || is_aligned(w_bf16, 8u));
    if (vec4 && (row_dim == 64 || row_dim == 32)) {
        /* 16 lanes per row -> 2 rows/warp, 16 rows/CTA, 100% coalesced float4! */
        const int half = lane >> 4;
        const int hl = lane & 15;
        const int r = (int)blockIdx.x * 16 + warp * 2 + half;
        if (r >= n_rows) return;
        if (__ldg(row_touched + r) == 0) return;

        const int n4 = row_dim >> 2; /* 16 or 8 */
        const size_t base4 = (size_t)r * (size_t)n4;
        float4 gv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool nz = false;
        if (hl < n4) {
            gv = reinterpret_cast<const float4*>(g_buf)[base4 + hl];
            nz = (gv.x != 0.0f || gv.y != 0.0f || gv.z != 0.0f || gv.w != 0.0f);
        }
        const unsigned mask = half ? 0xffff0000u : 0x0000ffffu;
        if (!__any_sync(mask, nz)) return;

        float inv_bc1 = 1.0f, inv_bc2 = 1.0f;
        if (hl == 0) {
            const int32_t rs = row_step[r] + 1;
            row_step[r] = rs;
            if (bc1_lut && bc2_lut && rs > 0 && rs < kLtmBcLutLen) {
                inv_bc1 = __ldg(bc1_lut + rs);
                inv_bc2 = __ldg(bc2_lut + rs);
            } else if (rs == 1) {
                inv_bc1 = 1.0f / (1.0f - beta1);
                inv_bc2 = 1.0f / (1.0f - beta2);
            } else {
                const double td = (double)rs;
                inv_bc1 = (float)(1.0 / (1.0 - exp(td * log((double)beta1))));
                inv_bc2 = (float)(1.0 / (1.0 - exp(td * log((double)beta2))));
            }
        }
        const int src_lane = half * 16;
        inv_bc1 = __shfl_sync(mask, inv_bc1, src_lane);
        inv_bc2 = __shfl_sync(mask, inv_bc2, src_lane);

        if (hl < n4) {
            const float gnorm = (float)sqrt(*grad_sq_norm_ptr);
            const float clip = (max_grad_norm > 0.0f && gnorm > max_grad_norm) ? (max_grad_norm / gnorm) : 1.0f;
            const float omb1 = 1.0f - beta1;
            const float omb2 = 1.0f - beta2;
            const float wd_scale = 1.0f - lr * wd;
            float4 mv = reinterpret_cast<float4*>(m_buf)[base4 + hl];
            float4 vv = reinterpret_cast<float4*>(v_buf)[base4 + hl];
            float4 wv = reinterpret_cast<float4*>(w)[base4 + hl];
            auto upd = [&](float& w_e, float& m_e, float& v_e, float g_e) {
                const float gc = g_e * clip;
                m_e = fmaf(beta1, m_e, omb1 * gc);
                v_e = fmaf(beta2, v_e, omb2 * gc * gc);
                if (wd != 0.0f) w_e *= wd_scale;
                w_e -= lr * (m_e * inv_bc1) / (sqrtf(v_e * inv_bc2) + eps);
            };
            upd(wv.x, mv.x, vv.x, gv.x);
            upd(wv.y, mv.y, vv.y, gv.y);
            upd(wv.z, mv.z, vv.z, gv.z);
            upd(wv.w, mv.w, vv.w, gv.w);
            reinterpret_cast<float4*>(m_buf)[base4 + hl] = mv;
            reinterpret_cast<float4*>(v_buf)[base4 + hl] = vv;
            reinterpret_cast<float4*>(w)[base4 + hl] = wv;
            if (w_bf16) {
                uint2 bo;
                bo.x = pack_bf16x2_oq7(wv.x, wv.y);
                bo.y = pack_bf16x2_oq7(wv.z, wv.w);
                reinterpret_cast<uint2*>(w_bf16)[base4 + hl] = bo;
            }
        }
        return;
    }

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
    uint8_t* fp8 = nullptr;
    uint8_t* fp8_t = nullptr;
    float* fp8_amax = nullptr;
    float* fp8_scale = nullptr;
    float* fp8_inv_scale = nullptr;
    float* fp8_t_scale = nullptr; /* MoE per-expert transposed column scales [E * K] */
    uint8_t* fp8_scale_mx = nullptr;   /* MoE MXFP8 block-32 ue8m0 row scales [E * N * k_blks] */
    uint8_t* fp8_t_scale_mx = nullptr; /* MoE MXFP8 block-32 ue8m0 col scales [E * K * n_blks] */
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
    bool is_linear_weight = false;
    bool is_moe_weight = false;
};

struct LtCacheKey {
    int m = 0, n = 0, k = 0;
    int ldA = 0, ldB = 0, ldD = 0;
    int ta = 0, tb = 0, prec = 0, beta_one = 0;
    const float* scale_a = nullptr;
    const float* scale_b = nullptr;
    bool operator==(const LtCacheKey& o) const noexcept {
        return m == o.m && n == o.n && k == o.k &&
               ldA == o.ldA && ldB == o.ldB && ldD == o.ldD &&
               ta == o.ta && tb == o.tb && prec == o.prec && beta_one == o.beta_one &&
               scale_a == o.scale_a && scale_b == o.scale_b;
    }
};

struct LtCacheEntry {
    bool valid = false;
    bool supported = false;
    LtCacheKey key{};
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

inline uint32_t hash_lt_key(const LtCacheKey& k) noexcept {
    uint32_t h = (uint32_t)k.m * 2654435761u;
    h ^= (uint32_t)k.n * 2246822519u;
    h ^= (uint32_t)k.k * 3266489917u;
    h ^= (uint32_t)(k.ldA * 31 + k.ldB * 17 + k.ldD * 7) * 668265263u;
    h ^= (uint32_t)(k.prec * 131 + k.ta * 19 + k.tb * 3 + k.beta_one * 53) * 2246822519u;
    uintptr_t pa = reinterpret_cast<uintptr_t>(k.scale_a);
    uintptr_t pb = reinterpret_cast<uintptr_t>(k.scale_b);
    h ^= (uint32_t)(pa ^ (pa >> 17)) * 3266489917u;
    h ^= (uint32_t)(pb ^ (pb >> 13)) * 668265263u;
    h ^= h >> 16;
    return h & (kCtxLtCacheSize - 1);
}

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
    int moe_pad_cap = 0;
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
    LtCacheEntry lt_cache[kCtxLtCacheSize]{};

    /* CUDA Graph + double-buffered pinned host staging + device scalar state */
    uint32_t* h_in_pin[2]{};
    uint32_t* h_tgt_pin[2]{};
    OsaiQuartzV7StepParams* h_sp_pin[2]{};
    cudaEvent_t h2d_done[2]{};
    int pin_slot = 0;
    bool pin_in_flight[2]{};
    OsaiQuartzV7StepParams* d_sp = nullptr;
    float* d_ema_ticks = nullptr;
    float* d_ctrl_beta_tick = nullptr;
    cudaGraph_t train_graph = nullptr;
    cudaGraphExec_t train_graph_exec = nullptr;
    int graph_B = 0;
    int graph_T = 0;
    int graph_prec = -1;
    int graph_ep_mode = -1;
    int graph_mlp_act = -1;
    int graph_bwd_prec = -1;
    int graph_ep_stride = -1;
    int warmed_B = 0;
    int warmed_T = 0;
    int warmed_prec = -1;
    int warmed_ep_mode = -1;
    int warmed_mlp_act = -1;
    int warmed_bwd_prec = -1;
    int warmed_ep_stride = -1;
    qv7_sub1x::Scratch s1x{};
    bool has_s1x = false;

    /* EXP-0131: Quartz-Native Same-Precision Selective Backprop state (default NONE = untouched!) */
    static constexpr int kMaxSelGraphs = 16;
    OsaiQuartzV7SelBwdConfig sel_cfg{};
    qv7_selbwd::SelWorkspace sel_ws{};
    qv7_selbwd::SelGradDesc* d_sel_grad_descs = nullptr;
    int n_sel_grad_descs = 0;
    OsaiQuartzV7SelBwdStats sel_stats{};
    uint64_t sel_host_step = 0;
    uint64_t sel_seed_state = 0x5E1B0D1310000001ULL;
    cudaGraph_t sel_graphs[kMaxSelGraphs]{};
    cudaGraphExec_t sel_graph_execs[kMaxSelGraphs]{};
    uint64_t sel_graph_key[kMaxSelGraphs]{};
    int sel_graph_B = 0;
    int sel_graph_T = 0;
    int sel_graph_prec = -1;
    int sel_graph_ep_mode = -1;
    int sel_graph_mlp_act = -1;
    int sel_graph_bwd_prec = -1;
    int sel_graph_ep_stride = -1;
    uint32_t sel_cur_tick_mask = 0xFFFFFFFFu;
    float sel_cur_rr_p = 1.0f;
    int sel_cur_variant = 0;
    int sel_cur_strat_idx = 0;
    int last_sel_bt = 0;
    int last_sel_k_max = 0;

    float* rope_inv_freq = nullptr;

    /* Sparse LTM AdamW metadata [H_lt * G * G] + partitioned LTM bwd accumulators */
    int32_t* ltm_row_touched = nullptr;
    int32_t* ltm_row_step = nullptr;
    int ltm_key_parts = 1;
    int ltm_val_parts = 1;
    float* d_ltm_k1_parts = nullptr;
    float* d_ltm_k2_parts = nullptr;
    float* d_ltm_v_parts = nullptr;
    float* d_ltm_bc1_lut = nullptr;
    float* d_ltm_bc2_lut = nullptr;
    float* d_ltm_lut_meta = nullptr; /* [beta1, beta2] sentinel for zero-sync graph refresh */
    int ce_chunk_tok = kCeChunkTok;
    int logits_cap_rows = 0;
    int ce_bwd_chunk = 4096;
    bool use_fused_d256 = false;
    bool use_packed_q3 = false;
    bool use_packed_gsh = false;
    bool has_mxfp8 = false;
    uint8_t* w_q3_fp8 = nullptr;
    uint8_t* w_q3_fp8_t = nullptr;
    float* w_q3_amax = nullptr;
    float* w_q3_scale = nullptr;
    float* w_q3_inv = nullptr;
    uint8_t* w_gsh_fp8 = nullptr;
    uint8_t* w_gsh_fp8_t = nullptr;
    float* w_gsh_amax = nullptr;
    float* w_gsh_scale = nullptr;
    float* w_gsh_inv = nullptr;
    __nv_bfloat16* q3_tmp_bf16 = nullptr;
    __nv_bfloat16* gsh_tmp_bf16 = nullptr;
    float* dw_q3_tmp_f32 = nullptr;
    float* dw_gsh_tmp_f32 = nullptr;

    /* Aux-loss-free MoE balancing state (non-gradient) & GPU-dynamic routing metadata */
    float* expert_bias = nullptr;              /* [E] */
    unsigned long long* expert_load = nullptr; /* [E] */
    unsigned long long* expert_load_tick = nullptr; /* [k_max * E] */
    int32_t* tk_moe_cnt = nullptr;             /* [k_max * E] */
    int32_t* tk_moe_off = nullptr;             /* [k_max * (E + 1)] */
    int32_t* tk_moe_pad_off = nullptr;         /* [k_max * (E + 1)] (ceil_64 padded for FP8 bwd_dw) */
    int32_t* tk_moe_perm_tok = nullptr;        /* [k_max * moe_cap] */
    int32_t* moe_write_pos = nullptr;          /* [E] */
    int32_t* h_inf_moe_idx_pin = nullptr;      /* pinned [K_exp] */
    float* moe_s_a = nullptr;                  /* [moe_cap] per-row activation scale */
    float* moe_s_dy = nullptr;                 /* [E * max(d_z, d_exp_gu)] */
    float* moe_s_x = nullptr;                  /* [E * max(d_exp, d_inp_pad)] */
    float* moe_s_dy_exp = nullptr;             /* [E] */
    float* moe_s_x_exp = nullptr;              /* [E] */
    uint8_t* tk_moe_h_fp8 = nullptr;           /* [k_max * moe_cap * d_exp] */
    float* tk_moe_s_h = nullptr;               /* [k_max * moe_cap] */
    float* tk_moe_s_inp = nullptr;             /* [k_max * moe_cap] */
    uint8_t* moe_s_a_mx = nullptr;             /* [moe_cap * max_kb] MXFP8 ue8m0 */
    uint8_t* tk_moe_s_h_mx = nullptr;          /* [k_max * moe_cap * kb_exp] MXFP8 ue8m0 */
    uint8_t* moe_s_inp_mx = nullptr;           /* [moe_cap * kb_inp] MXFP8 ue8m0 */
    uint8_t* moe_s_dy_t_mx = nullptr;          /* [(moe_pad_cap/32) * max(d_z, d_exp_gu)] MXFP8 ue8m0 */
    uint8_t* moe_s_x_t_mx = nullptr;           /* [(moe_pad_cap/32) * max(d_exp, d_inp_pad)] MXFP8 ue8m0 */
    float* router_logits_f32 = nullptr;        /* [max_bt, E] for TC router fwd */
    __nv_bfloat16* d_r_logits_bf16 = nullptr;  /* [max_bt, E] for TC router dW */

    /* Dynamic FP8 scratch & scale state */
    size_t fp8_scratch_bytes = 0;
    size_t out_bf16_scratch_elems = 0;
    uint8_t* fp8_a = nullptr;
    uint8_t* fp8_b = nullptr;
    uint8_t* fp8_a_tr = nullptr;
    uint8_t* fp8_b_tr = nullptr;
    uint8_t* act_fp8_qin_tr = nullptr;         /* [max_bt, d_q_in_pad] shared bwd_dw cache */
    uint8_t* act_fp8_inp_tr = nullptr;         /* [max_bt, d_inp_pad] shared bwd_dw cache */
    float* act_amax_qin = nullptr;
    float* act_scale_qin = nullptr;
    float* act_inv_qin = nullptr;
    float* act_amax_inp = nullptr;
    float* act_scale_inp = nullptr;
    float* act_inv_inp = nullptr;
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
    GradNormDesc* d_grad_norm_descs = nullptr;
    int n_grad_norm_descs = 0;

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
    __nv_bfloat16* tk_g_mem_pre = nullptr;/* [k_max, max_bt, d_z] (fused_d256) */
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
    __nv_bfloat16* tk_cand_pre = nullptr; /* [k_max, max_bt, d_z] (fused_d256) */
    __nv_bfloat16* tk_gate_pre = nullptr; /* [k_max, max_bt, d_z] (fused_d256) */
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
    float* tk_ce_max_err = nullptr;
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
    float* d_eff_logit_tmp = nullptr;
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

    int alloc_param(int id, int rows, int log_cols, int phys_cols, bool apply_wd, bool needs_bf16,
                    bool is_linear_weight = false, bool is_moe_weight = false) {
        ParamTensor& p = params[id];
        p.rows = rows;
        p.log_cols = log_cols;
        p.phys_cols = phys_cols;
        p.log_len = (size_t)rows * (size_t)log_cols;
        p.phys_len = (size_t)rows * (size_t)phys_cols;
        p.apply_wd = apply_wd;
        p.needs_bf16 = needs_bf16;
        p.is_linear_weight = false;
        p.is_moe_weight = false;
        if (p.phys_len == 0) return 0;
        int rc = 0;
        if ((rc = alloc(p.f32, p.phys_len)) != 0) return rc;
        if (needs_bf16 && (rc = alloc(p.bf16, p.phys_len)) != 0) return rc;
        if ((rc = alloc(p.grad, p.phys_len)) != 0) return rc;
        if ((rc = alloc(p.m, p.phys_len)) != 0) return rc;
        if ((rc = alloc(p.v, p.phys_len)) != 0) return rc;
        if (is_moe_weight && needs_bf16) {
            const int E = cfg.n_experts;
            const int n_exp = rows / E;
            if (n_exp >= 16 && phys_cols >= 16 && (n_exp & 15) == 0 && (phys_cols & 15) == 0) {
                p.is_moe_weight = true;
                if ((rc = alloc(p.fp8, p.phys_len)) != 0) return rc;
                if ((rc = alloc(p.fp8_t, p.phys_len)) != 0) return rc;
                if ((rc = alloc(p.fp8_scale, (size_t)E * n_exp)) != 0) return rc;
                if ((rc = alloc(p.fp8_t_scale, (size_t)E * phys_cols)) != 0) return rc;
                if ((rc = alloc(p.fp8_scale_mx, (size_t)E * n_exp * ((phys_cols + 31) >> 5))) != 0) return rc;
                if ((rc = alloc(p.fp8_t_scale_mx, (size_t)E * phys_cols * ((n_exp + 31) >> 5))) != 0) return rc;
            }
        } else if (is_linear_weight && needs_bf16) {
            if (rows >= 16 && phys_cols >= 16 && (rows & 15) == 0 && (phys_cols & 15) == 0) {
                p.is_linear_weight = true;
                if ((rc = alloc(p.fp8, p.phys_len)) != 0) return rc;
                if ((rc = alloc(p.fp8_t, p.phys_len)) != 0) return rc;
                if ((rc = alloc(p.fp8_amax, 1)) != 0) return rc;
                if ((rc = alloc(p.fp8_scale, 1)) != 0) return rc;
                if ((rc = alloc(p.fp8_inv_scale, 1)) != 0) return rc;
            }
        }
        return 0;
    }
};

namespace {

struct DenseWeightBatch {
    int count = 0;
    float* amax[24]{};
    float* scale[24]{};
    float* inv_scale[24]{};
};

__global__ void __launch_bounds__(32) k_reset_dense_amax_batch(DenseWeightBatch b) {
    const int i = threadIdx.x;
    if (i < b.count) *b.amax[i] = 0.0f;
}

__global__ void __launch_bounds__(32) k_finalize_dense_scales_batch(DenseWeightBatch b) {
    const int i = threadIdx.x;
    if (i < b.count) finalize_one_scale(b.amax[i], b.scale[i], b.inv_scale[i]);
}

void destroy_lt_cache(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return;
    for (int i = 0; i < kCtxLtCacheSize; ++i) {
        LtCacheEntry& e = ctx->lt_cache[i];
        if (e.d_desc) { cublasLtMatrixLayoutDestroy(e.d_desc); e.d_desc = nullptr; }
        if (e.b_desc) { cublasLtMatrixLayoutDestroy(e.b_desc); e.b_desc = nullptr; }
        if (e.a_desc) { cublasLtMatrixLayoutDestroy(e.a_desc); e.a_desc = nullptr; }
        if (e.op_desc) { cublasLtMatmulDescDestroy(e.op_desc); e.op_desc = nullptr; }
        e.valid = false;
        e.supported = false;
    }
}

static constexpr float kLtAlpha = 1.0f;
static constexpr float kLtBeta = 0.0f;
static constexpr float kLtBetaOne = 1.0f;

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
    int prec_tag,
    bool beta_one = false
) {
    const float* sa_key = (ab_type == CUDA_R_8F_E4M3) ? d_scale_a : nullptr;
    const float* sb_key = (ab_type == CUDA_R_8F_E4M3) ? d_scale_b : nullptr;
    const float* beta_ptr = beta_one ? &kLtBetaOne : &kLtBeta;
    const int b1 = beta_one ? 1 : 0;
    LtCacheKey lkey{M, N, K, ldA, ldB, ldD, (int)opA, (int)opB, prec_tag, b1, sa_key, sb_key};
    const uint32_t base_slot = hash_lt_key(lkey);
    LtCacheEntry* hit = nullptr;
    LtCacheEntry* empty_slot = nullptr;
    for (int probe = 0; probe < 16; ++probe) {
        LtCacheEntry& e = ctx->lt_cache[(base_slot + probe) & (kCtxLtCacheSize - 1)];
        if (e.valid && e.key == lkey) {
            hit = &e;
            break;
        }
        if (!e.valid && !empty_slot) empty_slot = &e;
    }

    if (hit) {
        if (!hit->supported) return -42;
        cublasStatus_t st = cublasLtMatmul(
            ctx->lt, hit->op_desc, &kLtAlpha,
            A, hit->a_desc, B, hit->b_desc,
            beta_ptr, D, hit->d_desc, D, hit->d_desc,
            &hit->algo, ctx->lt_ws, kCublasWsBytes, ctx->stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "[OSAI-Quartz-v7] cublasLtMatmul(cached) failed st=%d (M=%d N=%d K=%d prec=%d b1=%d)\n",
                         (int)st, M, N, K, prec_tag, b1);
            return 10000 + (int)st;
        }
        return 0;
    }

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

    PlanKey pkey{M, N, K, prec_tag, (int)opA, (int)opB, b1};
    cublasLtMatmulAlgo_t algo{};
    bool found = false;
    bool supported = false;
    {
        SpinGuard guard(g_plan_lock);
        uint32_t slot = hash_plan_key(pkey);
        for (int probe = 0; probe < 8; ++probe) {
            const PlanEntry& e = g_plan_cache[(slot + probe) & (kPlanCacheSize - 1)];
            if (e.valid && e.key == pkey) {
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
        uint32_t slot = hash_plan_key(pkey);
        for (int probe = 0; probe < 8; ++probe) {
            PlanEntry& e = g_plan_cache[(slot + probe) & (kPlanCacheSize - 1)];
            if (!e.valid || e.key == pkey) {
                e.valid = true;
                e.key = pkey;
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
        cublasStatus_t st = cublasLtMatmul(
            ctx->lt, op_desc, &kLtAlpha,
            A, a_desc, B, b_desc,
            beta_ptr, D, d_desc, D, d_desc,
            &algo, ctx->lt_ws, kCublasWsBytes, ctx->stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "[OSAI-Quartz-v7] cublasLtMatmul failed st=%d (M=%d N=%d K=%d prec=%d b1=%d)\n",
                         (int)st, M, N, K, prec_tag, b1);
            rc = 10000 + (int)st;
        }
    }

    if (empty_slot && rc <= 0) {
        empty_slot->valid = true;
        empty_slot->supported = supported;
        empty_slot->key = lkey;
        empty_slot->op_desc = op_desc;
        empty_slot->a_desc = a_desc;
        empty_slot->b_desc = b_desc;
        empty_slot->d_desc = d_desc;
        empty_slot->algo = algo;
    } else {
        cublasLtMatrixLayoutDestroy(d_desc);
        cublasLtMatrixLayoutDestroy(b_desc);
        cublasLtMatrixLayoutDestroy(a_desc);
        cublasLtMatmulDescDestroy(op_desc);
    }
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

inline bool can_use_qv7_moe_mxfp8(const OsaiQuartzV7Ctx* ctx, int prec) {
    if (!ctx->has_mxfp8 || prec != OSAI_QUARTZ_V7_PREC_FP8) return false;
    const OsaiQuartzV7Config& c = ctx->cfg;
    const ParamTensor& wc1 = ctx->params[OQV7_PARAM_W_C1];
    const ParamTensor& wc2 = ctx->params[OQV7_PARAM_W_C2];
    return wc1.is_moe_weight && wc2.is_moe_weight &&
           wc1.fp8_scale_mx && wc1.fp8_t_scale_mx &&
           wc2.fp8_scale_mx && wc2.fp8_t_scale_mx &&
           ctx->moe_s_a_mx && ctx->tk_moe_s_h_mx && ctx->moe_s_inp_mx &&
           ctx->moe_s_dy_t_mx && ctx->moe_s_x_t_mx &&
           ((c.d_exp & 31) == 0) && ((c.d_z & 31) == 0) && ((ctx->d_inp_pad & 7) == 0);
}

void quant_single_moe_weight(OsaiQuartzV7Ctx* ctx, const ParamTensor& p) {
    if (!p.is_moe_weight || !p.fp8 || !p.fp8_t) return;
    const int E = ctx->cfg.n_experts;
    const int N = p.rows / E;
    const int K = p.phys_cols;
    const int sm = get_sm_count();
    const int row_blocks = (E * N + 7) / 8 < sm * 4 ? ((E * N + 7) / 8) : (sm * 4);
    const int k_tiles = (K + 31) >> 5;
    const int wt_blocks = (E * k_tiles < sm * 4) ? (E * k_tiles) : (sm * 4);
    const int rb = row_blocks < 1 ? 1 : row_blocks;
    const int wb = wt_blocks < 1 ? 1 : wt_blocks;
    if (ctx->has_mxfp8 && p.fp8_scale_mx && p.fp8_t_scale_mx && ((N & 15) == 0) && ((K & 15) == 0)) {
        qv7_moe::k_qv7_quant_experts_row_and_t_mxfp8<<<rb + wb, 256, 0, ctx->stream>>>(
            p.bf16, p.fp8, p.fp8_scale_mx, p.fp8_t, p.fp8_t_scale_mx, E, N, K, rb
        );
    } else {
        qv7_moe::k_qv7_quant_experts_row_and_t<<<rb + wb, 256, 0, ctx->stream>>>(
            p.bf16, p.fp8, p.fp8_scale, p.fp8_t, p.fp8_t_scale, E, N, K, rb
        );
    }
}

void quant_single_dense_weight(OsaiQuartzV7Ctx* ctx, const ParamTensor& p) {
    if (!p.is_linear_weight || !p.fp8 || !p.fp8_t) return;
    k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(p.fp8_amax, nullptr);
    k_amax_bf16_single<<<grid_1d(p.phys_len), 256, 0, ctx->stream>>>(p.bf16, p.phys_len, p.fp8_amax);
    k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(p.fp8_amax, p.fp8_scale, p.fp8_inv_scale, nullptr, nullptr, nullptr);
    k_quant_and_transpose_bf16_to_fp8<<<grid_transpose(p.rows, p.phys_cols), 128, 0, ctx->stream>>>(
        p.bf16, p.fp8, p.fp8_t, p.rows, p.phys_cols, p.fp8_inv_scale
    );
}

void quant_all_working_weights(OsaiQuartzV7Ctx* ctx) {
    DenseWeightBatch b{};
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
        const ParamTensor& p = ctx->params[i];
        if (p.is_linear_weight && p.fp8 && p.fp8_t && b.count < 24) {
            b.amax[b.count] = p.fp8_amax;
            b.scale[b.count] = p.fp8_scale;
            b.inv_scale[b.count] = p.fp8_inv_scale;
            b.count += 1;
        }
    }
    if (b.count > 0) {
        k_reset_dense_amax_batch<<<1, 32, 0, ctx->stream>>>(b);
        for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
            const ParamTensor& p = ctx->params[i];
            if (p.is_linear_weight && p.fp8 && p.fp8_t) {
                k_amax_bf16_single<<<grid_1d(p.phys_len), 256, 0, ctx->stream>>>(p.bf16, p.phys_len, p.fp8_amax);
            }
        }
        k_finalize_dense_scales_batch<<<1, 32, 0, ctx->stream>>>(b);
        for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
            const ParamTensor& p = ctx->params[i];
            if (p.is_linear_weight && p.fp8 && p.fp8_t) {
                k_quant_and_transpose_bf16_to_fp8<<<grid_transpose(p.rows, p.phys_cols), 128, 0, ctx->stream>>>(
                    p.bf16, p.fp8, p.fp8_t, p.rows, p.phys_cols, p.fp8_inv_scale
                );
            }
        }
    }
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
        const ParamTensor& p = ctx->params[i];
        if (p.is_moe_weight && p.fp8 && p.fp8_t) {
            quant_single_moe_weight(ctx, p);
        }
    }
    if (ctx->use_packed_q3) {
        const ParamTensor& w1 = ctx->params[OQV7_PARAM_W_QEP];
        const ParamTensor& w2 = ctx->params[OQV7_PARAM_W_QLT];
        const ParamTensor& w3 = ctx->params[OQV7_PARAM_W_GMEM];
        k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->w_q3_amax, nullptr);
        k_amax_3_bf16<<<grid_1d(w1.phys_len + w2.phys_len + w3.phys_len), 256, 0, ctx->stream>>>(
            w1.bf16, w1.phys_len, w2.bf16, w2.phys_len, w3.bf16, w3.phys_len, ctx->w_q3_amax
        );
        k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
            ctx->w_q3_amax, ctx->w_q3_scale, ctx->w_q3_inv, nullptr, nullptr, nullptr
        );
        const int K = ctx->d_q_in_pad;
        k_quant_tr_packed_256<<<grid_transpose(768, K), 128, 0, ctx->stream>>>(
            w1.bf16, w2.bf16, w3.bf16, ctx->w_q3_fp8, ctx->w_q3_fp8_t, 768, K, ctx->w_q3_inv
        );
    }
    if (ctx->use_packed_gsh) {
        const ParamTensor& w1 = ctx->params[OQV7_PARAM_W_G];
        const ParamTensor& w2 = ctx->params[OQV7_PARAM_W_SH1];
        k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->w_gsh_amax, nullptr);
        k_amax_3_bf16<<<grid_1d(w1.phys_len + w2.phys_len), 256, 0, ctx->stream>>>(
            w1.bf16, w1.phys_len, w2.bf16, w2.phys_len, w1.bf16, 0, ctx->w_gsh_amax
        );
        k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
            ctx->w_gsh_amax, ctx->w_gsh_scale, ctx->w_gsh_inv, nullptr, nullptr, nullptr
        );
        const int K = ctx->d_inp_pad;
        k_quant_tr_packed_256<<<grid_transpose(512, K), 128, 0, ctx->stream>>>(
            w1.bf16, w2.bf16, nullptr, ctx->w_gsh_fp8, ctx->w_gsh_fp8_t, 512, K, ctx->w_gsh_inv
        );
    }
}

void quant_act_rowmajor_to_b(OsaiQuartzV7Ctx* ctx, const __nv_bfloat16* X, size_t nX) {
    k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(nullptr, ctx->fp8_amax_b);
    k_amax_bf16_single<<<grid_1d(nX), 256, 0, ctx->stream>>>(X, nX, ctx->fp8_amax_b);
    k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(nullptr, nullptr, nullptr, ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b);
    k_quant_bf16_to_fp8<<<grid_1d(nX), 256, 0, ctx->stream>>>(X, ctx->fp8_b, nX, ctx->fp8_inv_b);
}

void quant_act_transpose_into(
    OsaiQuartzV7Ctx* ctx,
    const __nv_bfloat16* X, int R, int C,
    uint8_t* dst_tr, float* d_amax, float* d_scale, float* d_inv
) {
    const size_t nX = (size_t)R * (size_t)C;
    k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(d_amax, nullptr);
    k_amax_bf16_single<<<grid_1d(nX), 256, 0, ctx->stream>>>(X, nX, d_amax);
    k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(d_amax, d_scale, d_inv, nullptr, nullptr, nullptr);
    k_quant_transpose_bf16_to_fp8<<<grid_transpose(R, C), 128, 0, ctx->stream>>>(X, dst_tr, R, C, d_inv);
}

int linear_fwd_prequant(
    OsaiQuartzV7Ctx* ctx,
    int M, int N, int K,
    const __nv_bfloat16* X,
    const ParamTensor& Wp,
    const float* bias_f32,
    __nv_bfloat16* Y,
    int precision,
    bool reuse_x_fp8_b
) {
    if (precision == OSAI_QUARTZ_V7_PREC_FP8 && Wp.is_linear_weight && Wp.fp8 &&
        can_use_fp8(ctx, M, N, K, X, Wp.bf16, precision)) {
        if (!reuse_x_fp8_b) {
            quant_act_rowmajor_to_b(ctx, X, (size_t)M * (size_t)K);
        }
        int rc = launch_lt_matmul(
            ctx, N, M, K,
            Wp.fp8, K, CUBLAS_OP_T,
            ctx->fp8_b, K, CUBLAS_OP_N,
            Y, N,
            CUDA_R_8F_E4M3, CUDA_R_16BF,
            Wp.fp8_scale, ctx->fp8_scale_b,
            OSAI_QUARTZ_V7_PREC_FP8
        );
        if (rc == 0) {
            if (bias_f32) {
                const size_t total = (size_t)M * N;
                k_add_bias_bf16<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(Y, bias_f32, M, N);
            }
            OQ7_CUDA_CHECK(cudaGetLastError());
            return 0;
        }
        if (rc > 0) return rc;
    }
    return osai_quartz_v7_linear_fwd(ctx, M, N, K, X, Wp.bf16, bias_f32, Y, precision);
}

int linear_bwd_dw_dx_prequant(
    OsaiQuartzV7Ctx* ctx,
    int M, int N, int K,
    const __nv_bfloat16* dY,
    const __nv_bfloat16* X,
    const ParamTensor& Wp,
    float* dW_f32,
    float* dBias_f32,
    __nv_bfloat16* dX,
    int accum_dx,
    int precision,
    const uint8_t* x_tr_cached = nullptr,
    const float* x_scale_cached = nullptr,
    bool dy_amax_ready_in_b = false,
    bool dy_fp8_ready_in_b = false,
    bool x_amax_ready_in_a = false,
    int dw_stride_override = 1
) {
    const size_t dw_n = (size_t)N * (size_t)K;
    const size_t dx_n = (size_t)M * (size_t)K;
    if (dw_n > ctx->out_bf16_scratch_elems || (accum_dx && dx_n > ctx->out_bf16_scratch_elems)) return -2;

    if (ctx->cfg.bwd_prec == OSAI_QUARTZ_V7_BWD_NVFP4_SR && ctx->has_s1x &&
        M >= 32 && N >= 32 && K >= 32 && (M & 31) == 0 && (N & 31) == 0 && (K & 31) == 0 &&
        M <= ctx->s1x.max_m && N <= ctx->s1x.max_n && K <= ctx->s1x.max_k) {
        int rc4 = qv7_sub1x::linear_bwd_nvfp4_sr(
            ctx->stream, ctx->lt, ctx->lt_ws, kCublasWsBytes,
            ctx->s1x, ctx->lin_tmp_bf16,
            M, N, K, dY, nullptr, X, Wp.bf16,
            dW_f32, dBias_f32, dX, accum_dx,
            dw_stride_override > 1 ? dw_stride_override : 1,
            0x9E3779B97F4A7C15ull ^ (uint64_t)(N * 131 + K), (uint32_t)(ctx->step_count + 1)
        );
        if (rc4 == 0) {
            OQ7_CUDA_CHECK(cudaGetLastError());
            return 0;
        }
        if (rc4 > 0) return rc4;
    }
    if (ctx->cfg.bwd_prec == OSAI_QUARTZ_V7_BWD_BF16) {
        precision = OSAI_QUARTZ_V7_PREC_BF16;
    } else if (ctx->cfg.bwd_prec == OSAI_QUARTZ_V7_BWD_FP8) {
        precision = OSAI_QUARTZ_V7_PREC_FP8;
    }

    if (precision == OSAI_QUARTZ_V7_PREC_FP8 && Wp.is_linear_weight && Wp.fp8_t &&
        can_use_fp8(ctx, M, N, K, dY, X, precision)) {
        const uint8_t* a_tr_ptr = x_tr_cached ? x_tr_cached : ctx->fp8_a_tr;
        const float* a_scale_ptr = x_scale_cached ? x_scale_cached : ctx->fp8_scale_a;

        if (dy_fp8_ready_in_b) {
            if (!x_tr_cached) {
                k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, nullptr);
                k_amax_bf16_single<<<grid_1d((size_t)M * K), 256, 0, ctx->stream>>>(X, (size_t)M * K, ctx->fp8_amax_a);
                k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                    ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a,
                    nullptr, nullptr, nullptr
                );
                k_quant_transpose_bf16_to_fp8<<<grid_transpose(M, K), 128, 0, ctx->stream>>>(
                    X, ctx->fp8_a_tr, M, K, ctx->fp8_inv_a
                );
            }
        } else {
            if (!x_tr_cached && !dy_amax_ready_in_b && x_amax_ready_in_a) {
                k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(nullptr, ctx->fp8_amax_b);
                k_amax_bf16_single<<<grid_1d((size_t)M * N), 256, 0, ctx->stream>>>(dY, (size_t)M * N, ctx->fp8_amax_b);
                k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                    ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a,
                    ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
                );
                k_quant_transpose_bf16_to_fp8<<<grid_transpose(M, K), 128, 0, ctx->stream>>>(
                    X, ctx->fp8_a_tr, M, K, ctx->fp8_inv_a
                );
            } else if (!x_tr_cached && !dy_amax_ready_in_b) {
                k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_amax_b);
                k_amax_bf16_single<<<grid_1d((size_t)M * K), 256, 0, ctx->stream>>>(X, (size_t)M * K, ctx->fp8_amax_a);
                k_amax_bf16_single<<<grid_1d((size_t)M * N), 256, 0, ctx->stream>>>(dY, (size_t)M * N, ctx->fp8_amax_b);
                k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                    ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a,
                    ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
                );
                k_quant_transpose_bf16_to_fp8<<<grid_transpose(M, K), 128, 0, ctx->stream>>>(
                    X, ctx->fp8_a_tr, M, K, ctx->fp8_inv_a
                );
            } else if (!x_tr_cached && dy_amax_ready_in_b) {
                k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, nullptr);
                k_amax_bf16_single<<<grid_1d((size_t)M * K), 256, 0, ctx->stream>>>(X, (size_t)M * K, ctx->fp8_amax_a);
                k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                    ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a,
                    ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
                );
                k_quant_transpose_bf16_to_fp8<<<grid_transpose(M, K), 128, 0, ctx->stream>>>(
                    X, ctx->fp8_a_tr, M, K, ctx->fp8_inv_a
                );
            } else if (x_tr_cached && !dy_amax_ready_in_b) {
                k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(nullptr, ctx->fp8_amax_b);
                k_amax_bf16_single<<<grid_1d((size_t)M * N), 256, 0, ctx->stream>>>(dY, (size_t)M * N, ctx->fp8_amax_b);
                k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                    nullptr, nullptr, nullptr,
                    ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
                );
            } else {
                k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                    nullptr, nullptr, nullptr,
                    ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
                );
            }
            k_quant_and_transpose_bf16_to_fp8<<<grid_transpose(M, N), 128, 0, ctx->stream>>>(
                dY, ctx->fp8_b, ctx->fp8_b_tr, M, N, ctx->fp8_inv_b
            );
        }

        /* Direct FP8->FP32 beta=1.0 dW (eliminates lin_tmp_bf16 write/read + k_accum_bf16_to_f32!). */
        int rc_dw = launch_lt_matmul(
            ctx, K, N, M,
            a_tr_ptr, M, CUBLAS_OP_T,
            ctx->fp8_b_tr, M, CUBLAS_OP_N,
            dW_f32, K,
            CUDA_R_8F_E4M3, CUDA_R_32F,
            a_scale_ptr, ctx->fp8_scale_b,
            OSAI_QUARTZ_V7_PREC_FP8 + 10, true
        );
        if (rc_dw > 0) return rc_dw;
        bool need_dw_accum = false;
        if (rc_dw == -42) {
            rc_dw = launch_lt_matmul(
                ctx, K, N, M,
                a_tr_ptr, M, CUBLAS_OP_T,
                ctx->fp8_b_tr, M, CUBLAS_OP_N,
                ctx->lin_tmp_bf16, K,
                CUDA_R_8F_E4M3, CUDA_R_16BF,
                a_scale_ptr, ctx->fp8_scale_b,
                OSAI_QUARTZ_V7_PREC_FP8
            );
            if (rc_dw > 0) return rc_dw;
            need_dw_accum = (rc_dw == 0);
        }
        if (rc_dw == 0) {
            if (need_dw_accum) {
                const size_t dw_t = is_aligned(dW_f32, 16u) ? ((dw_n >> 2) + 3u) : dw_n;
                k_accum_bf16_to_f32<<<(int)((dw_t + 255u) / 256u), 256, 0, ctx->stream>>>(
                    dW_f32, ctx->lin_tmp_bf16, dw_n
                );
            }
            if (dBias_f32) {
                k_col_sum_bf16_to_f32<<<grid_col_sum(M, N), 256, 0, ctx->stream>>>(dY, dBias_f32, M, N);
            }
            /* Direct FP8->BF16 beta=1.0 dX when accum_dx=1 (eliminates k_add_bf16_inplace!). */
            int rc_dx = launch_lt_matmul(
                ctx, K, M, N,
                Wp.fp8_t, N, CUBLAS_OP_T,
                ctx->fp8_b, N, CUBLAS_OP_N,
                dX, K,
                CUDA_R_8F_E4M3, CUDA_R_16BF,
                Wp.fp8_scale, ctx->fp8_scale_b,
                OSAI_QUARTZ_V7_PREC_FP8, (accum_dx != 0)
            );
            if (rc_dx > 0) return rc_dx;
            if (rc_dx == -42 && accum_dx) {
                rc_dx = launch_lt_matmul(
                    ctx, K, M, N,
                    Wp.fp8_t, N, CUBLAS_OP_T,
                    ctx->fp8_b, N, CUBLAS_OP_N,
                    ctx->lin_tmp_bf16, K,
                    CUDA_R_8F_E4M3, CUDA_R_16BF,
                    Wp.fp8_scale, ctx->fp8_scale_b,
                    OSAI_QUARTZ_V7_PREC_FP8
                );
                if (rc_dx > 0) return rc_dx;
                if (rc_dx == 0) {
                    const size_t dx_t = is_aligned(dX, 16u) ? ((dx_n >> 3) + 7u) : dx_n;
                    k_add_bf16_inplace<<<(int)((dx_t + 255u) / 256u), 256, 0, ctx->stream>>>(
                        dX, ctx->lin_tmp_bf16, dx_n
                    );
                }
            }
            if (rc_dx == 0) {
                OQ7_CUDA_CHECK(cudaGetLastError());
                return 0;
            }
            return osai_quartz_v7_linear_bwd_dx(ctx, M, N, K, dY, Wp.bf16, dX, accum_dx, OSAI_QUARTZ_V7_PREC_BF16);
        }
    }
    int rc = osai_quartz_v7_linear_bwd_dw(ctx, M, N, K, dY, X, dW_f32, dBias_f32, precision);
    if (rc != 0) return rc;
    return osai_quartz_v7_linear_bwd_dx(ctx, M, N, K, dY, Wp.bf16, dX, accum_dx, precision);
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

inline bool can_use_qv7_moe_fp8(const OsaiQuartzV7Ctx* ctx, int prec) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    return prec == OSAI_QUARTZ_V7_PREC_FP8 &&
           c.d_exp >= 32 && (c.d_exp & 15) == 0 &&
           (c.d_z & 15) == 0 &&
           (ctx->d_inp_pad & 15) == 0 &&
           ctx->params[OQV7_PARAM_W_C1].is_moe_weight &&
           ctx->params[OQV7_PARAM_W_C2].is_moe_weight &&
           ctx->params[OQV7_PARAM_W_C1].fp8 != nullptr &&
           ctx->params[OQV7_PARAM_W_C2].fp8 != nullptr;
}

int moe_fwd_tick(
    OsaiQuartzV7Ctx* ctx,
    int k, int BT,
    const __nv_bfloat16* inp_k,
    __nv_bfloat16* sh_gu_pre_k,
    __nv_bfloat16* cand_pre_out,
    int prec,
    bool reuse_inp_fp8_b = false,
    bool skip_sh1_fwd = false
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
    int32_t* pad_off_k = ctx->tk_moe_pad_off + (size_t)k * (E + 1);
    int32_t* perm_tok_k = ctx->tk_moe_perm_tok + (size_t)k * ctx->moe_cap;
    int32_t* top_idx_k = ctx->tk_moe_top_idx + k_pair;
    int32_t* perm_slot_k = ctx->tk_moe_perm_slot + k_pair;
    float* top_sig_k = ctx->tk_moe_top_sig + k_pair;
    float* top_w_k = ctx->tk_moe_top_w + k_pair;
    __nv_bfloat16* gu_pre_perm_k = ctx->tk_moe_gu_pre + k_m_gu;
    __nv_bfloat16* out_perm_k = ctx->tk_moe_out_perm + k_m_out;

    int rc = 0;
    const int has_shared = (c.d_shared > 0) ? 1 : 0;
    if (has_shared) {
        if (!skip_sh1_fwd) {
            if ((rc = linear_fwd_prequant(
                    ctx, BT, ctx->d_sh_gu, ctx->d_inp_pad, inp_k,
                    ctx->params[OQV7_PARAM_W_SH1], ctx->params[OQV7_PARAM_B_SH1].f32,
                    sh_gu_pre_k, prec, reuse_inp_fp8_b)) != 0) return rc;
        }
        const bool is_relu2 = (c.mlp_act == OSAI_QUARTZ_V7_ACT_RELU2);
        const ParamTensor& wsh2 = ctx->params[OQV7_PARAM_W_SH2];
        const bool fuse_sh_amax = (!is_relu2 && prec == OSAI_QUARTZ_V7_PREC_FP8 && wsh2.is_linear_weight && wsh2.fp8 &&
                                   can_use_fp8(ctx, BT, c.d_z, c.d_shared, ctx->sh_h_tmp, wsh2.bf16, prec));
        if (is_relu2) {
            if (ctx->has_s1x && ctx->s1x.sh_row_mask && (c.d_shared & 31) == 0) {
                const int n_fw_sh = c.d_shared >> 5;
                uint32_t* sh_mask_k = ctx->s1x.sh_row_mask + (size_t)k * BT * n_fw_sh;
                const int sh_g = (BT + 7) / 8;
                if (c.sub1x_alpha > 0.0f) {
                    qv7_sub1x::k_s1x_relu2_fwd_rowmask<true><<<sh_g, 256, 0, ctx->stream>>>(
                        sh_gu_pre_k, ctx->sh_h_tmp, sh_mask_k,
                        ctx->s1x.stats_u64 + 0, ctx->s1x.stats_u64 + 1,
                        BT, c.d_shared, c.sub1x_alpha
                    );
                } else {
                    qv7_sub1x::k_s1x_relu2_fwd_rowmask<false><<<sh_g, 256, 0, ctx->stream>>>(
                        sh_gu_pre_k, ctx->sh_h_tmp, sh_mask_k,
                        ctx->s1x.stats_u64 + 0, ctx->s1x.stats_u64 + 1,
                        BT, c.d_shared, 0.0f
                    );
                }
            } else {
                const size_t n_sh = (size_t)BT * (size_t)c.d_shared;
                qv7_sub1x::k_s1x_relu2_fwd_plain<<<(int)((n_sh + 255u) / 256u), 256, 0, ctx->stream>>>(
                    sh_gu_pre_k, ctx->sh_h_tmp, n_sh
                );
            }
        } else if (fuse_sh_amax) {
            const int sm_sh = get_sm_count();
            const int sh_g = std::min((BT + 7) / 8, sm_sh * 4);
            k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(nullptr, ctx->fp8_amax_b);
            k_swiglu_fwd_amax<<<sh_g < 1 ? 1 : sh_g, 256, 0, ctx->stream>>>(
                BT, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp, ctx->fp8_amax_b
            );
            k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                nullptr, nullptr, nullptr, ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
            );
            const size_t n_sh = (size_t)BT * (size_t)c.d_shared;
            k_quant_bf16_to_fp8<<<grid_1d(n_sh), 256, 0, ctx->stream>>>(
                ctx->sh_h_tmp, ctx->fp8_b, n_sh, ctx->fp8_inv_b
            );
        } else {
            k_swiglu_fwd<<<grid_swiglu(BT, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp), 256, 0, ctx->stream>>>(
                BT, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp
            );
        }
        if ((rc = linear_fwd_prequant(
                ctx, BT, c.d_z, c.d_shared, ctx->sh_h_tmp,
                wsh2, ctx->params[OQV7_PARAM_B_SH2].f32,
                ctx->cand_sh_tmp, prec, fuse_sh_amax)) != 0) return rc;
    }

    OQ7_CUDA_CHECK(cudaMemsetAsync(cnt_k, 0, (size_t)E * sizeof(int32_t), ctx->stream));
    bool did_tc_router = false;
    if (BT >= 256 && E >= 8 && (E & 1) == 0 && (ctx->d_inp_pad & 7) == 0 &&
        ctx->router_logits_f32 && ctx->params[OQV7_PARAM_W_ROUTER].bf16) {
        int rc_r = launch_lt_matmul(
            ctx, E, BT, ctx->d_inp_pad,
            ctx->params[OQV7_PARAM_W_ROUTER].bf16, ctx->d_inp_pad, CUBLAS_OP_T,
            inp_k, ctx->d_inp_pad, CUBLAS_OP_N,
            ctx->router_logits_f32, E,
            CUDA_R_16BF, CUDA_R_32F,
            nullptr, nullptr,
            OSAI_QUARTZ_V7_PREC_BF16 + 10, false
        );
        if (rc_r > 0) return rc_r;
        if (rc_r == 0) {
            #define OQ7_LAUNCH_ROUTER_TC(KK) \
                qv7_moe::k_qv7_router_topk_from_f32_logits<KK><<<(BT + 7) / 8, 256, 0, ctx->stream>>>( \
                    BT, E, ctx->router_logits_f32, ctx->params[OQV7_PARAM_B_ROUTER].f32, \
                    ctx->expert_bias, top_idx_k, top_sig_k, top_w_k, \
                    cnt_k, ctx->expert_load, ctx->expert_load_tick + (size_t)k * E)
            switch (K_exp) {
                case 1: OQ7_LAUNCH_ROUTER_TC(1); break;
                case 2: OQ7_LAUNCH_ROUTER_TC(2); break;
                case 3: OQ7_LAUNCH_ROUTER_TC(3); break;
                case 4: OQ7_LAUNCH_ROUTER_TC(4); break;
                default: return -2;
            }
            #undef OQ7_LAUNCH_ROUTER_TC
            did_tc_router = true;
        }
    }
    if (!did_tc_router) {
        const bool fast_rtr = ((ctx->d_inp == 256 || ctx->d_inp == 272) && ((ctx->d_inp_pad & 7) == 0) &&
                               is_aligned(inp_k, 16u) && is_aligned(ctx->params[OQV7_PARAM_W_ROUTER].f32, 16u));
        if (fast_rtr) {
            #define OQ7_LAUNCH_ROUTER_T2E4(KK) \
                k_router_fwd_fp32_d256_t2e4<KK><<<(BT + 15) / 16, 256, 0, ctx->stream>>>( \
                    BT, E, ctx->d_inp, ctx->d_inp_pad, inp_k, \
                    ctx->params[OQV7_PARAM_W_ROUTER].f32, ctx->params[OQV7_PARAM_B_ROUTER].f32, \
                    ctx->expert_bias, top_idx_k, top_sig_k, top_w_k, \
                    cnt_k, ctx->expert_load, ctx->expert_load_tick + (size_t)k * E)
            switch (K_exp) {
                case 1: OQ7_LAUNCH_ROUTER_T2E4(1); break;
                case 2: OQ7_LAUNCH_ROUTER_T2E4(2); break;
                case 3: OQ7_LAUNCH_ROUTER_T2E4(3); break;
                case 4: OQ7_LAUNCH_ROUTER_T2E4(4); break;
                default: return -2;
            }
            #undef OQ7_LAUNCH_ROUTER_T2E4
        } else {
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
        }
    }
    k_moe_prefix_and_reset_pos<<<1, 32, 0, ctx->stream>>>(E, cnt_k, off_k, pad_off_k, ctx->moe_write_pos);
    const int total_pairs = BT * K_exp;
    const int sm = get_sm_count();

    if (can_use_qv7_moe_fp8(ctx, prec)) {
        const ParamTensor& wc1 = ctx->params[OQV7_PARAM_W_C1];
        const ParamTensor& wc2 = ctx->params[OQV7_PARAM_W_C2];
        const bool use_mxfp8 = can_use_qv7_moe_mxfp8(ctx, prec);
        const size_t k_m_off = (size_t)k * ctx->moe_cap;
        const int fwd_grid = sm * 2;
        const int sw_grid = ((total_pairs + 7) / 8) < sm * 8 ? ((total_pairs + 7) / 8) : (sm * 8);
        const bool c1_full_nk = ((ctx->d_exp_gu & 63) == 0) && ((ctx->d_inp_pad & 63) == 0);
        const bool c2_full_nk = ((c.d_z & 63) == 0) && ((c.d_exp & 63) == 0);
        uint8_t* h_fp8_k = ctx->tk_moe_h_fp8 + k_m_off * (size_t)c.d_exp;
        if (use_mxfp8) {
            uint8_t* s_h_mx_k = ctx->tk_moe_s_h_mx + k_m_off * (size_t)((c.d_exp + 31) >> 5);
            qv7_moe::k_qv7_moe_scatter_quant_inp_mxfp8<<<(total_pairs + 7) / 8, 256, 0, ctx->stream>>>(
                total_pairs, K_exp, ctx->d_inp_pad,
                inp_k, top_idx_k, off_k, ctx->moe_write_pos, perm_slot_k, perm_tok_k,
                ctx->fp8_a, ctx->moe_s_inp_mx
            );
            if (c1_full_nk) {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mxfp8<true, true><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    ctx->fp8_a, wc1.fp8, ctx->moe_s_inp_mx, wc1.fp8_scale_mx,
                    ctx->params[OQV7_PARAM_B_C1].f32, cnt_k, off_k,
                    gu_pre_perm_k, E, ctx->d_exp_gu, ctx->d_inp_pad
                );
            } else {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mxfp8<true, false><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    ctx->fp8_a, wc1.fp8, ctx->moe_s_inp_mx, wc1.fp8_scale_mx,
                    ctx->params[OQV7_PARAM_B_C1].f32, cnt_k, off_k,
                    gu_pre_perm_k, E, ctx->d_exp_gu, ctx->d_inp_pad
                );
            }
            if (c.mlp_act == OSAI_QUARTZ_V7_ACT_RELU2) {
                uint32_t* moe_mask_k = (ctx->has_s1x && ctx->s1x.moe_row_mask && (c.d_exp & 31) == 0)
                    ? (ctx->s1x.moe_row_mask + k_m_off * (size_t)(c.d_exp >> 5))
                    : nullptr;
                if (moe_mask_k) {
                    if (c.sub1x_alpha > 0.0f) {
                        qv7_sub1x::k_s1x_moe_relu2_fwd_rowmask_mxfp8<true><<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                            E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, h_fp8_k, s_h_mx_k, moe_mask_k,
                            ctx->s1x.stats_u64 + 2, ctx->s1x.stats_u64 + 3, c.sub1x_alpha
                        );
                    } else {
                        qv7_sub1x::k_s1x_moe_relu2_fwd_rowmask_mxfp8<false><<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                            E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, h_fp8_k, s_h_mx_k, moe_mask_k,
                            ctx->s1x.stats_u64 + 2, ctx->s1x.stats_u64 + 3, 0.0f
                        );
                    }
                } else {
                    return -4;
                }
            } else {
                qv7_moe::k_qv7_swiglu_fwd_to_mxfp8_grouped<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                    E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, h_fp8_k, s_h_mx_k
                );
            }
            if (c2_full_nk) {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mxfp8<true, true><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    h_fp8_k, wc2.fp8, s_h_mx_k, wc2.fp8_scale_mx,
                    ctx->params[OQV7_PARAM_B_C2].f32, cnt_k, off_k,
                    out_perm_k, E, c.d_z, c.d_exp
                );
            } else {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mxfp8<true, false><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    h_fp8_k, wc2.fp8, s_h_mx_k, wc2.fp8_scale_mx,
                    ctx->params[OQV7_PARAM_B_C2].f32, cnt_k, off_k,
                    out_perm_k, E, c.d_z, c.d_exp
                );
            }
        } else {
            float* s_inp_k = ctx->tk_moe_s_inp + k_m_off;
            float* s_h_k = ctx->tk_moe_s_h + k_m_off;
            qv7_moe::k_qv7_moe_scatter_quant_inp_fp8<<<(total_pairs + 7) / 8, 256, 0, ctx->stream>>>(
                total_pairs, K_exp, ctx->d_inp_pad,
                inp_k, top_idx_k, off_k, ctx->moe_write_pos, perm_slot_k, perm_tok_k,
                ctx->fp8_a, s_inp_k
            );
            if (c1_full_nk) {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mma<true, true><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    ctx->fp8_a, wc1.fp8, s_inp_k, wc1.fp8_scale,
                    ctx->params[OQV7_PARAM_B_C1].f32, cnt_k, off_k,
                    gu_pre_perm_k, E, ctx->d_exp_gu, ctx->d_inp_pad
                );
            } else {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mma<true, false><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    ctx->fp8_a, wc1.fp8, s_inp_k, wc1.fp8_scale,
                    ctx->params[OQV7_PARAM_B_C1].f32, cnt_k, off_k,
                    gu_pre_perm_k, E, ctx->d_exp_gu, ctx->d_inp_pad
                );
            }
            qv7_moe::k_qv7_swiglu_fwd_to_fp8_grouped<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, h_fp8_k, s_h_k
            );
            if (c2_full_nk) {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mma<true, true><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    h_fp8_k, wc2.fp8, s_h_k, wc2.fp8_scale,
                    ctx->params[OQV7_PARAM_B_C2].f32, cnt_k, off_k,
                    out_perm_k, E, c.d_z, c.d_exp
                );
            } else {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mma<true, false><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    h_fp8_k, wc2.fp8, s_h_k, wc2.fp8_scale,
                    ctx->params[OQV7_PARAM_B_C2].f32, cnt_k, off_k,
                    out_perm_k, E, c.d_z, c.d_exp
                );
            }
        }
    } else {
        qv7_moe::k_qv7_moe_scatter_inp_bf16<<<(total_pairs + 7) / 8, 256, 0, ctx->stream>>>(
            total_pairs, K_exp, ctx->d_inp_pad,
            inp_k, top_idx_k, off_k, ctx->moe_write_pos, perm_slot_k, perm_tok_k, ctx->moe_inp_perm_tmp
        );
        const int g_fb = (total_pairs + 3) / 4 < sm * 8 ? ((total_pairs + 3) / 4) : (sm * 8);
        qv7_moe::k_qv7_moe_grouped_bf16_fwd_dx<true><<<g_fb < 1 ? 1 : g_fb, 128, 0, ctx->stream>>>(
            ctx->moe_inp_perm_tmp, ctx->params[OQV7_PARAM_W_C1].bf16,
            ctx->params[OQV7_PARAM_B_C1].f32, cnt_k, off_k,
            gu_pre_perm_k, E, ctx->d_exp_gu, ctx->d_inp_pad, 0
        );
        const int sw_grid = ((total_pairs + 7) / 8) < sm * 8 ? ((total_pairs + 7) / 8) : (sm * 8);
        if (c.mlp_act == OSAI_QUARTZ_V7_ACT_RELU2) {
            uint32_t* moe_mask_k = (ctx->has_s1x && ctx->s1x.moe_row_mask && (c.d_exp & 31) == 0)
                ? (ctx->s1x.moe_row_mask + (size_t)k * ctx->moe_cap * (size_t)(c.d_exp >> 5))
                : nullptr;
            if (c.sub1x_alpha > 0.0f) {
                qv7_sub1x::k_s1x_moe_relu2_fwd_bf16<true><<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                    E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_h_perm_tmp, moe_mask_k,
                    ctx->has_s1x ? (ctx->s1x.stats_u64 + 2) : nullptr,
                    ctx->has_s1x ? (ctx->s1x.stats_u64 + 3) : nullptr,
                    c.sub1x_alpha
                );
            } else {
                qv7_sub1x::k_s1x_moe_relu2_fwd_bf16<false><<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                    E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_h_perm_tmp, moe_mask_k,
                    ctx->has_s1x ? (ctx->s1x.stats_u64 + 2) : nullptr,
                    ctx->has_s1x ? (ctx->s1x.stats_u64 + 3) : nullptr,
                    0.0f
                );
            }
        } else {
            qv7_moe::k_qv7_swiglu_fwd_grouped<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_h_perm_tmp
            );
        }
        qv7_moe::k_qv7_moe_grouped_bf16_fwd_dx<true><<<g_fb < 1 ? 1 : g_fb, 128, 0, ctx->stream>>>(
            ctx->moe_h_perm_tmp, ctx->params[OQV7_PARAM_W_C2].bf16,
            ctx->params[OQV7_PARAM_B_C2].f32, cnt_k, off_k,
            out_perm_k, E, c.d_z, c.d_exp, 0
        );
    }

    if (c.d_z == 256 && is_aligned(out_perm_k, 16u) && is_aligned(cand_pre_out, 16u) &&
        (!has_shared || is_aligned(ctx->cand_sh_tmp, 16u))) {
        #define OQ7_LAUNCH_COMB_FWD256(KK) \
            qv7_moe::k_qv7_moe_combine_fwd_dz256<KK><<<(BT + 7) / 8, 256, 0, ctx->stream>>>( \
                BT, has_shared, has_shared ? ctx->cand_sh_tmp : nullptr, \
                out_perm_k, perm_slot_k, top_w_k, cand_pre_out)
        switch (K_exp) {
            case 1: OQ7_LAUNCH_COMB_FWD256(1); break;
            case 2: OQ7_LAUNCH_COMB_FWD256(2); break;
            case 3: OQ7_LAUNCH_COMB_FWD256(3); break;
            case 4: OQ7_LAUNCH_COMB_FWD256(4); break;
            default: return -2;
        }
        #undef OQ7_LAUNCH_COMB_FWD256
    } else {
        #define OQ7_LAUNCH_COMB_FWD(KK) \
            qv7_moe::k_qv7_moe_combine_fwd<KK><<<BT, 256, 0, ctx->stream>>>( \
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
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

struct SelMoeOverride {
    int moe_cap = 0;
    const int32_t* cnt_k = nullptr;
    const int32_t* off_k = nullptr;
    const int32_t* pad_off_k = nullptr;
    const int32_t* perm_tok_k = nullptr;
    const int32_t* top_idx_k = nullptr;
    const int32_t* perm_slot_k = nullptr;
    const float* top_sig_k = nullptr;
    const float* top_w_k = nullptr;
    const __nv_bfloat16* gu_pre_perm_k = nullptr;
    const __nv_bfloat16* out_perm_k = nullptr;
    const uint8_t* h_fp8_k = nullptr;
    const float* s_h_k = nullptr;
    const uint8_t* s_h_mx_k = nullptr;
};

int moe_bwd_tick(
    OsaiQuartzV7Ctx* ctx,
    int k, int BT,
    const __nv_bfloat16* inp_k,
    const __nv_bfloat16* sh_gu_pre_k,
    const __nv_bfloat16* d_cand_raw,
    __nv_bfloat16* d_inp_pad_tmp,
    int prec,
    const uint8_t* inp_tr_cached = nullptr,
    const float* inp_scale_cached = nullptr,
    bool skip_shared_bwd = false,
    bool accum_to_dinp = true,
    const SelMoeOverride* ov = nullptr
) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int E = c.n_experts;
    const int K_exp = c.top_k_exp;
    const size_t k_bt = (size_t)k * BT;
    const size_t k_pair = k_bt * K_exp;
    const size_t k_m_gu = (size_t)k * ctx->moe_cap * ctx->d_exp_gu;
    const size_t k_m_out = (size_t)k * ctx->moe_cap * c.d_z;

    const int32_t* cnt_k = ov ? ov->cnt_k : (ctx->tk_moe_cnt + (size_t)k * E);
    const int32_t* off_k = ov ? ov->off_k : (ctx->tk_moe_off + (size_t)k * (E + 1));
    const int32_t* pad_off_k = ov ? ov->pad_off_k : (ctx->tk_moe_pad_off + (size_t)k * (E + 1));
    const int32_t* perm_tok_k = ov ? ov->perm_tok_k : (ctx->tk_moe_perm_tok + (size_t)k * ctx->moe_cap);
    const int32_t* top_idx_k = ov ? ov->top_idx_k : (ctx->tk_moe_top_idx + k_pair);
    const int32_t* perm_slot_k = ov ? ov->perm_slot_k : (ctx->tk_moe_perm_slot + k_pair);
    const float* top_sig_k = ov ? ov->top_sig_k : (ctx->tk_moe_top_sig + k_pair);
    const float* top_w_k = ov ? ov->top_w_k : (ctx->tk_moe_top_w + k_pair);
    const __nv_bfloat16* gu_pre_perm_k = ov ? ov->gu_pre_perm_k : (ctx->tk_moe_gu_pre + k_m_gu);
    const __nv_bfloat16* out_perm_k = ov ? ov->out_perm_k : (ctx->tk_moe_out_perm + k_m_out);

    int rc = 0;
    const bool is_relu2 = (c.mlp_act == OSAI_QUARTZ_V7_ACT_RELU2);
    if (c.d_shared > 0 && !skip_shared_bwd) {
        if (is_relu2) {
            const size_t n_sh = (size_t)BT * (size_t)c.d_shared;
            qv7_sub1x::k_s1x_relu2_fwd_plain<<<(int)((n_sh + 255u) / 256u), 256, 0, ctx->stream>>>(
                sh_gu_pre_k, ctx->sh_h_tmp, n_sh
            );
            const bool use_sh_csr = (!ov && ctx->has_s1x && c.bwd_prec == OSAI_QUARTZ_V7_BWD_NVFP4_SR &&
                                     c.sub1x_alpha > 0.0f && c.d_z <= 256 && ctx->d_inp_pad <= 320 &&
                                     (c.d_shared & 31) == 0 && ctx->s1x.sh_row_mask != nullptr);
            if (use_sh_csr) {
                uint32_t* sh_mask_k = ctx->s1x.sh_row_mask + (size_t)k * BT * (c.d_shared >> 5);
                qv7_sub1x::k_s1x_shared_relu2_csr_bwd<<<(BT + 3) / 4, 128, 0, ctx->stream>>>(
                    inp_k, d_cand_raw, ctx->sh_h_tmp,
                    ctx->params[OQV7_PARAM_W_SH1].bf16,
                    ctx->params[OQV7_PARAM_W_SH2].bf16,
                    sh_mask_k, d_inp_pad_tmp,
                    ctx->params[OQV7_PARAM_W_SH1].grad, ctx->params[OQV7_PARAM_B_SH1].grad,
                    ctx->params[OQV7_PARAM_W_SH2].grad, ctx->params[OQV7_PARAM_B_SH2].grad,
                    BT, c.d_z, ctx->d_inp_pad, c.d_shared
                );
                if (ctx->s1x.stats_u64) {
                    /* Tracked lazily via sh_row_mask nnz counters on fwd. */
                }
            } else {
                if ((rc = linear_bwd_dw_dx_prequant(
                        ctx, BT, c.d_z, c.d_shared,
                        d_cand_raw, ctx->sh_h_tmp, ctx->params[OQV7_PARAM_W_SH2],
                        ctx->params[OQV7_PARAM_W_SH2].grad, ctx->params[OQV7_PARAM_B_SH2].grad,
                        ctx->d_sh_h_tmp, 0, prec)) != 0) return rc;
                qv7_sub1x::k_s1x_relu2_bwd_from_h<<<(int)((n_sh + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->sh_h_tmp, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp, n_sh
                );
                if ((rc = linear_bwd_dw_dx_prequant(
                        ctx, BT, ctx->d_sh_gu, ctx->d_inp_pad,
                        ctx->d_sh_gu_pre_tmp, inp_k, ctx->params[OQV7_PARAM_W_SH1],
                        ctx->params[OQV7_PARAM_W_SH1].grad, ctx->params[OQV7_PARAM_B_SH1].grad,
                        d_inp_pad_tmp, 1, prec, inp_tr_cached, inp_scale_cached, false)) != 0) return rc;
            }
        } else {
            k_swiglu_fwd<<<grid_swiglu(BT, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp), 256, 0, ctx->stream>>>(
                BT, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp
            );
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_z, c.d_shared,
                    d_cand_raw, ctx->sh_h_tmp, ctx->params[OQV7_PARAM_W_SH2],
                    ctx->params[OQV7_PARAM_W_SH2].grad, ctx->params[OQV7_PARAM_B_SH2].grad,
                    ctx->d_sh_h_tmp, 0, prec)) != 0) return rc;
            k_swiglu_bwd<<<grid_swiglu(BT, c.d_shared, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp), 256, 0, ctx->stream>>>(
                BT, c.d_shared, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp
            );
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, ctx->d_sh_gu, ctx->d_inp_pad,
                    ctx->d_sh_gu_pre_tmp, inp_k, ctx->params[OQV7_PARAM_W_SH1],
                    ctx->params[OQV7_PARAM_W_SH1].grad, ctx->params[OQV7_PARAM_B_SH1].grad,
                    d_inp_pad_tmp, 1, prec, inp_tr_cached, inp_scale_cached, false)) != 0) return rc;
        }
    }

    const bool need_bf16_dout = (c.bwd_prec == OSAI_QUARTZ_V7_BWD_NVFP4_SR && ctx->has_s1x);
    const bool use_fp8_moe = can_use_qv7_moe_fp8(ctx, prec) && !need_bf16_dout;
    const bool use_mxfp8_moe = can_use_qv7_moe_mxfp8(ctx, prec) && !need_bf16_dout;
    const bool fast_comb256 = (c.d_z == 256 && is_aligned(d_cand_raw, 16u) &&
                               is_aligned(out_perm_k, 16u) && is_aligned(ctx->moe_d_out_perm_tmp, 16u));
    const bool use_tc_router_dw = fast_comb256 && (BT >= 256 && E >= 8 && (E & 1) == 0 && (ctx->d_inp_pad & 7) == 0 &&
                                  ctx->d_r_logits_bf16 != nullptr && ctx->params[OQV7_PARAM_W_ROUTER].bf16 != nullptr);
    const int sm = get_sm_count();
    const int total_pairs = BT * K_exp;

    /* Persistent grid-stride Combine backward -> ~10.6x fewer d_b_router atomics, hot w_router! */
    if (fast_comb256) {
        const int cb_grid = ((BT + 7) / 8 < sm * 4) ? ((BT + 7) / 8) : (sm * 4);
        #define OQ7_LAUNCH_COMB_BWD256(KK, EMIT, WBF, WDRL) \
            qv7_moe::k_qv7_moe_combine_bwd_dz256<KK, EMIT, WBF, WDRL><<<cb_grid < 1 ? 1 : cb_grid, 256, 0, ctx->stream>>>( \
                BT, E, ctx->d_inp, ctx->d_inp_pad, d_cand_raw, out_perm_k, \
                top_idx_k, perm_slot_k, top_sig_k, top_w_k, \
                ctx->params[OQV7_PARAM_W_ROUTER].f32, WBF ? ctx->moe_d_out_perm_tmp : nullptr, \
                EMIT ? ctx->fp8_a : nullptr, EMIT ? ctx->moe_s_a : nullptr, \
                WDRL ? nullptr : ctx->moe_d_r_logit_sel_tmp, \
                WDRL ? ctx->d_r_logits_bf16 : nullptr, \
                ctx->params[OQV7_PARAM_B_ROUTER].grad, d_inp_pad_tmp, \
                WDRL ? ctx->params[OQV7_PARAM_W_ROUTER].bf16 : nullptr)
        if (use_mxfp8_moe) {
            #define OQ7_LAUNCH_COMB_BWD256_MX(KK, WDRL)                 qv7_moe::k_qv7_moe_combine_bwd_dz256_mxfp8<KK, WDRL><<<cb_grid < 1 ? 1 : cb_grid, 256, 0, ctx->stream>>>(                     BT, E, ctx->d_inp, ctx->d_inp_pad, d_cand_raw, out_perm_k,                     top_idx_k, perm_slot_k, top_sig_k, top_w_k,                     ctx->params[OQV7_PARAM_W_ROUTER].f32, ctx->fp8_a, ctx->moe_s_a_mx,                     WDRL ? nullptr : ctx->moe_d_r_logit_sel_tmp,                     WDRL ? ctx->d_r_logits_bf16 : nullptr,                     ctx->params[OQV7_PARAM_B_ROUTER].grad, d_inp_pad_tmp,                     WDRL ? ctx->params[OQV7_PARAM_W_ROUTER].bf16 : nullptr)
            if (use_tc_router_dw) {
                switch (K_exp) {
                    case 1: OQ7_LAUNCH_COMB_BWD256_MX(1, true); break;
                    case 2: OQ7_LAUNCH_COMB_BWD256_MX(2, true); break;
                    case 3: OQ7_LAUNCH_COMB_BWD256_MX(3, true); break;
                    case 4: OQ7_LAUNCH_COMB_BWD256_MX(4, true); break;
                    default: return -2;
                }
            } else {
                switch (K_exp) {
                    case 1: OQ7_LAUNCH_COMB_BWD256_MX(1, false); break;
                    case 2: OQ7_LAUNCH_COMB_BWD256_MX(2, false); break;
                    case 3: OQ7_LAUNCH_COMB_BWD256_MX(3, false); break;
                    case 4: OQ7_LAUNCH_COMB_BWD256_MX(4, false); break;
                    default: return -2;
                }
            }
            #undef OQ7_LAUNCH_COMB_BWD256_MX
        } else if (use_fp8_moe && use_tc_router_dw) {
            switch (K_exp) {
                case 1: OQ7_LAUNCH_COMB_BWD256(1, true, false, true); break;
                case 2: OQ7_LAUNCH_COMB_BWD256(2, true, false, true); break;
                case 3: OQ7_LAUNCH_COMB_BWD256(3, true, false, true); break;
                case 4: OQ7_LAUNCH_COMB_BWD256(4, true, false, true); break;
                default: return -2;
            }
        } else if (use_fp8_moe) {
            switch (K_exp) {
                case 1: OQ7_LAUNCH_COMB_BWD256(1, true, false, false); break;
                case 2: OQ7_LAUNCH_COMB_BWD256(2, true, false, false); break;
                case 3: OQ7_LAUNCH_COMB_BWD256(3, true, false, false); break;
                case 4: OQ7_LAUNCH_COMB_BWD256(4, true, false, false); break;
                default: return -2;
            }
        } else if (use_tc_router_dw) {
            switch (K_exp) {
                case 1: OQ7_LAUNCH_COMB_BWD256(1, false, true, true); break;
                case 2: OQ7_LAUNCH_COMB_BWD256(2, false, true, true); break;
                case 3: OQ7_LAUNCH_COMB_BWD256(3, false, true, true); break;
                case 4: OQ7_LAUNCH_COMB_BWD256(4, false, true, true); break;
                default: return -2;
            }
        } else {
            switch (K_exp) {
                case 1: OQ7_LAUNCH_COMB_BWD256(1, false, true, false); break;
                case 2: OQ7_LAUNCH_COMB_BWD256(2, false, true, false); break;
                case 3: OQ7_LAUNCH_COMB_BWD256(3, false, true, false); break;
                case 4: OQ7_LAUNCH_COMB_BWD256(4, false, true, false); break;
                default: return -2;
            }
        }
        #undef OQ7_LAUNCH_COMB_BWD256
    } else {
        #define OQ7_LAUNCH_COMB_BWD(KK, EMIT) \
            qv7_moe::k_qv7_moe_combine_bwd<KK, EMIT><<<BT, 256, 0, ctx->stream>>>( \
                BT, c.d_z, ctx->d_inp, ctx->d_inp_pad, d_cand_raw, out_perm_k, \
                top_idx_k, perm_slot_k, top_sig_k, top_w_k, \
                ctx->params[OQV7_PARAM_W_ROUTER].f32, ctx->moe_d_out_perm_tmp, \
                EMIT ? ctx->fp8_a : nullptr, EMIT ? ctx->moe_s_a : nullptr, \
                ctx->moe_d_r_logit_sel_tmp, ctx->params[OQV7_PARAM_B_ROUTER].grad, d_inp_pad_tmp)
        if (use_mxfp8_moe) {
            #define OQ7_LAUNCH_COMB_BWD_MX(KK)                 qv7_moe::k_qv7_moe_combine_bwd_mxfp8<KK><<<BT, 256, 0, ctx->stream>>>(                     BT, c.d_z, ctx->d_inp, ctx->d_inp_pad, d_cand_raw, out_perm_k,                     top_idx_k, perm_slot_k, top_sig_k, top_w_k,                     ctx->params[OQV7_PARAM_W_ROUTER].f32, ctx->fp8_a, ctx->moe_s_a_mx,                     ctx->moe_d_r_logit_sel_tmp, ctx->params[OQV7_PARAM_B_ROUTER].grad, d_inp_pad_tmp)
            switch (K_exp) {
                case 1: OQ7_LAUNCH_COMB_BWD_MX(1); break;
                case 2: OQ7_LAUNCH_COMB_BWD_MX(2); break;
                case 3: OQ7_LAUNCH_COMB_BWD_MX(3); break;
                case 4: OQ7_LAUNCH_COMB_BWD_MX(4); break;
                default: return -2;
            }
            #undef OQ7_LAUNCH_COMB_BWD_MX
        } else if (use_fp8_moe) {
            switch (K_exp) {
                case 1: OQ7_LAUNCH_COMB_BWD(1, true); break;
                case 2: OQ7_LAUNCH_COMB_BWD(2, true); break;
                case 3: OQ7_LAUNCH_COMB_BWD(3, true); break;
                case 4: OQ7_LAUNCH_COMB_BWD(4, true); break;
                default: return -2;
            }
        } else {
            switch (K_exp) {
                case 1: OQ7_LAUNCH_COMB_BWD(1, false); break;
                case 2: OQ7_LAUNCH_COMB_BWD(2, false); break;
                case 3: OQ7_LAUNCH_COMB_BWD(3, false); break;
                case 4: OQ7_LAUNCH_COMB_BWD(4, false); break;
                default: return -2;
            }
        }
        #undef OQ7_LAUNCH_COMB_BWD
    }

    /* Router dW: Tensor-Core BF16->FP32 (beta=1.0) GEMM directly into W_router.grad when dense d_r_logits_bf16 emitted! */
    bool did_tc_rdw = false;
    if (use_tc_router_dw) {
        int rc_rdw = launch_lt_matmul(
            ctx, ctx->d_inp_pad, E, BT,
            inp_k, ctx->d_inp_pad, CUBLAS_OP_N,
            ctx->d_r_logits_bf16, E, CUBLAS_OP_T,
            ctx->params[OQV7_PARAM_W_ROUTER].grad, ctx->d_inp_pad,
            CUDA_R_16BF, CUDA_R_32F,
            nullptr, nullptr,
            OSAI_QUARTZ_V7_PREC_BF16 + 10, true
        );
        if (rc_rdw > 0) return rc_rdw;
        if (rc_rdw == 0) did_tc_rdw = true;
    }
    if (!did_tc_rdw) {
        if (use_tc_router_dw) {
            /* Should not trigger on sm_120a, safety fallback would need d_r_logit_sel. */
            return -42;
        }
        const int gx = (ctx->d_inp + 31) / 32;
        int gy = (BT + 255) / 256;
        if (gy < 1) gy = 1;
        if (gy > 16) gy = 16;
        dim3 g_rdw((unsigned int)gx, (unsigned int)gy);
        k_router_dw_fp32<<<g_rdw, 128, 0, ctx->stream>>>(
            BT, E, K_exp, ctx->d_inp, ctx->d_inp_pad,
            inp_k, top_idx_k, ctx->moe_d_r_logit_sel_tmp,
            ctx->params[OQV7_PARAM_W_ROUTER].grad
        );
    }

    const int sw_grid = ((total_pairs + 7) / 8) < sm * 8 ? ((total_pairs + 7) / 8) : (sm * 8);
    if (!use_fp8_moe) {
        if (c.mlp_act == OSAI_QUARTZ_V7_ACT_RELU2) {
            /* gu_pre_perm_k already holds h = relu(z)^2 in-place from forward_impl! */
            const size_t cap_cur = (size_t)(ov ? ov->moe_cap : ctx->moe_cap);
            OQ7_CUDA_CHECK(cudaMemcpyAsync(
                ctx->moe_h_perm_tmp, gu_pre_perm_k,
                cap_cur * (size_t)c.d_exp * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToDevice, ctx->stream
            ));
        } else {
            qv7_moe::k_qv7_swiglu_fwd_grouped<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_h_perm_tmp
            );
        }
    }

    (void)accum_to_dinp;
    if (use_fp8_moe) {
        const ParamTensor& wc1 = ctx->params[OQV7_PARAM_W_C1];
        const ParamTensor& wc2 = ctx->params[OQV7_PARAM_W_C2];
        const size_t k_m_off = (size_t)k * ctx->moe_cap;
        const float* s_h_k = ov ? ov->s_h_k : (ctx->tk_moe_s_h + k_m_off);
        const uint8_t* h_fp8_k = ov ? ov->h_fp8_k : (ctx->tk_moe_h_fp8 + k_m_off * (size_t)c.d_exp);
        const int fwd_grid = sm * 2;
        const int dw_grid_ns = sm * 3;
        const int dw_grid_sp = sm * 3;
        const int m_splits = (E <= 16) ? 4 : 1;

        const uint8_t* s_h_mx_k = use_mxfp8_moe
            ? (ov ? ov->s_h_mx_k : (ctx->tk_moe_s_h_mx + k_m_off * (size_t)((c.d_exp + 31) >> 5)))
            : nullptr;

        /* W_c2 bwd_dw: 1-pass MXFP8 (sm_120a) or 2-pass per-col FP8 fallback. */
        {
            const int dy_ft = (c.d_z + 31) >> 5;
            const int x_ft = (c.d_exp + 31) >> 5;
            const int dy_blk = E * dy_ft;
            const int x_blk = E * x_ft;
            const bool c2_dw_full = ((c.d_z & 63) == 0) && ((c.d_exp & 63) == 0);
            if (use_mxfp8_moe) {
                const int m_sp_q = 4;
                dim3 g_q((unsigned int)(dy_blk + x_blk), (unsigned int)m_sp_q);
                qv7_moe::k_qv7_moe_dw_1pass_quant_tr_mxfp8<false, true, true><<<g_q, 256, 0, ctx->stream>>>(
                    nullptr, nullptr, cnt_k, off_k, pad_off_k,
                    ctx->fp8_b_tr, ctx->moe_s_dy_t_mx,
                    ctx->fp8_a_tr, ctx->moe_s_x_t_mx,
                    ctx->params[OQV7_PARAM_B_C2].grad,
                    E, c.d_z, c.d_exp, dy_ft, x_ft, dy_blk,
                    ctx->fp8_a, ctx->moe_s_a_mx, h_fp8_k, s_h_mx_k
                );
                if (c2_dw_full) {
                    qv7_moe::k_qv7_moe_grouped_fp8_dw_mma_splitm_mxfp8<true, 16><<<dw_grid_sp, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                        ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy_t_mx, ctx->moe_s_x_t_mx,
                        cnt_k, pad_off_k, wc2.grad, E, c.d_z, c.d_exp
                    );
                } else {
                    qv7_moe::k_qv7_moe_grouped_fp8_dw_mma_splitm_mxfp8<false, 16><<<dw_grid_sp, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                        ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy_t_mx, ctx->moe_s_x_t_mx,
                        cnt_k, pad_off_k, wc2.grad, E, c.d_z, c.d_exp
                    );
                }
            } else {
                dim3 g_q((unsigned int)(dy_blk + x_blk), (unsigned int)m_splits);
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->moe_s_dy, 0, (size_t)E * c.d_z * sizeof(float), ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->moe_s_x, 0, (size_t)E * c.d_exp * sizeof(float), ctx->stream));
                qv7_moe::k_qv7_moe_dw_amax_dbias<false, false, true, true><<<g_q, 256, 0, ctx->stream>>>(
                    nullptr, nullptr, nullptr, cnt_k, off_k, pad_off_k,
                    ctx->moe_s_dy, ctx->moe_s_x, ctx->params[OQV7_PARAM_B_C2].grad,
                    E, c.d_z, c.d_exp, dy_ft, x_ft, dy_blk,
                    ctx->fp8_a, ctx->moe_s_a, h_fp8_k, s_h_k, nullptr, nullptr
                );
                qv7_moe::k_qv7_moe_dw_quant_tr<false, false, true, true><<<g_q, 256, 0, ctx->stream>>>(
                    nullptr, nullptr, nullptr, cnt_k, off_k, pad_off_k,
                    ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy, ctx->moe_s_x,
                    E, c.d_z, c.d_exp, dy_ft, x_ft, dy_blk,
                    ctx->fp8_a, ctx->moe_s_a, h_fp8_k, s_h_k, nullptr, nullptr
                );
                if (c2_dw_full) {
                    qv7_moe::k_qv7_moe_grouped_fp8_dw_mma<true><<<dw_grid_ns, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                        ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy, ctx->moe_s_x,
                        cnt_k, pad_off_k, wc2.grad, E, c.d_z, c.d_exp
                    );
                } else {
                    qv7_moe::k_qv7_moe_grouped_fp8_dw_mma<false><<<dw_grid_ns, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                        ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy, ctx->moe_s_x,
                        cnt_k, pad_off_k, wc2.grad, E, c.d_z, c.d_exp
                    );
                }
            }
        }

        /* W_c2 bwd_dx: uses d_out_fp8 already emitted by k_qv7_moe_combine_bwd! */
        {
            const bool c2_dx_full = ((c.d_exp & 63) == 0) && ((c.d_z & 63) == 0);
            if (use_mxfp8_moe) {
                if (c2_dx_full) {
                    qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mxfp8<false, true><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                        ctx->fp8_a, wc2.fp8_t, ctx->moe_s_a_mx, wc2.fp8_t_scale_mx,
                        nullptr, cnt_k, off_k,
                        ctx->moe_d_h_perm_tmp, E, c.d_exp, c.d_z
                    );
                } else {
                    qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mxfp8<false, false><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                        ctx->fp8_a, wc2.fp8_t, ctx->moe_s_a_mx, wc2.fp8_t_scale_mx,
                        nullptr, cnt_k, off_k,
                        ctx->moe_d_h_perm_tmp, E, c.d_exp, c.d_z
                    );
                }
            } else if (c2_dx_full) {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mma<false, true><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    ctx->fp8_a, wc2.fp8_t, ctx->moe_s_a, wc2.fp8_t_scale,
                    nullptr, cnt_k, off_k,
                    ctx->moe_d_h_perm_tmp, E, c.d_exp, c.d_z
                );
            } else {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mma<false, false><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    ctx->fp8_a, wc2.fp8_t, ctx->moe_s_a, wc2.fp8_t_scale,
                    nullptr, cnt_k, off_k,
                    ctx->moe_d_h_perm_tmp, E, c.d_exp, c.d_z
                );
            }
        }

        /* Fused SwiGLU or ReLU^2 bwd emitting ONLY FP8 d_gu_fp8 (skips 42 MB/tick BF16 d_gu_perm write!). */
        if (is_relu2) {
            if (use_mxfp8_moe) {
                qv7_sub1x::k_s1x_moe_relu2_bwd_to_mxfp8<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                    E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_d_h_perm_tmp,
                    ctx->fp8_a, ctx->moe_s_a_mx
                );
            } else {
                qv7_sub1x::k_s1x_moe_relu2_bwd_bf16<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                    E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_d_h_perm_tmp,
                    ctx->moe_d_gu_perm_tmp
                );
                /* Fallback MXFP8/FP8 path not expected here without use_mxfp8_moe; guard cleanly. */
                return -42;
            }
        } else if (use_mxfp8_moe) {
            qv7_moe::k_qv7_swiglu_bwd_to_mxfp8_grouped<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_d_h_perm_tmp,
                ctx->fp8_a, ctx->moe_s_a_mx
            );
        } else {
            qv7_moe::k_qv7_swiglu_bwd_to_fp8_grouped<false><<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_d_h_perm_tmp,
                nullptr, ctx->fp8_a, ctx->moe_s_a
            );
        }

        /* W_c1 bwd_dw: 1-pass MXFP8 (sm_120a) or 2-pass per-col FP8 fallback, Split-M skew balance! */
        {
            const int dy_ft = (ctx->d_exp_gu + 31) >> 5;
            const int x_ft = (ctx->d_inp_pad + 31) >> 5;
            const int dy_blk = E * dy_ft;
            const int x_blk = E * x_ft;
            const bool c1_dw_full = ((ctx->d_exp_gu & 63) == 0) && ((ctx->d_inp_pad & 63) == 0);
            if (use_mxfp8_moe) {
                const int m_sp_q = 4;
                dim3 g_q((unsigned int)(dy_blk + x_blk), (unsigned int)m_sp_q);
                qv7_moe::k_qv7_moe_dw_1pass_quant_tr_mxfp8<true, true, false><<<g_q, 256, 0, ctx->stream>>>(
                    inp_k, perm_tok_k, cnt_k, off_k, pad_off_k,
                    ctx->fp8_b_tr, ctx->moe_s_dy_t_mx,
                    ctx->fp8_a_tr, ctx->moe_s_x_t_mx,
                    ctx->params[OQV7_PARAM_B_C1].grad,
                    E, ctx->d_exp_gu, ctx->d_inp_pad, dy_ft, x_ft, dy_blk,
                    ctx->fp8_a, ctx->moe_s_a_mx, nullptr, nullptr
                );
                if (c1_dw_full) {
                    if (E > 16) {
                        qv7_moe::k_qv7_moe_grouped_fp8_dw_mma_splitm_mxfp8<true, 8><<<dw_grid_sp, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                            ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy_t_mx, ctx->moe_s_x_t_mx,
                            cnt_k, pad_off_k, wc1.grad, E, ctx->d_exp_gu, ctx->d_inp_pad
                        );
                    } else {
                        qv7_moe::k_qv7_moe_grouped_fp8_dw_mma_splitm_mxfp8<true, 16><<<dw_grid_sp, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                            ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy_t_mx, ctx->moe_s_x_t_mx,
                            cnt_k, pad_off_k, wc1.grad, E, ctx->d_exp_gu, ctx->d_inp_pad
                        );
                    }
                } else {
                    if (E > 16) {
                        qv7_moe::k_qv7_moe_grouped_fp8_dw_mma_splitm_mxfp8<false, 8><<<dw_grid_sp, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                            ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy_t_mx, ctx->moe_s_x_t_mx,
                            cnt_k, pad_off_k, wc1.grad, E, ctx->d_exp_gu, ctx->d_inp_pad
                        );
                    } else {
                        qv7_moe::k_qv7_moe_grouped_fp8_dw_mma_splitm_mxfp8<false, 16><<<dw_grid_sp, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                            ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy_t_mx, ctx->moe_s_x_t_mx,
                            cnt_k, pad_off_k, wc1.grad, E, ctx->d_exp_gu, ctx->d_inp_pad
                        );
                    }
                }
            } else {
                dim3 g_q((unsigned int)(dy_blk + x_blk), (unsigned int)m_splits);
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->moe_s_dy, 0, (size_t)E * ctx->d_exp_gu * sizeof(float), ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->moe_s_x, 0, (size_t)E * ctx->d_inp_pad * sizeof(float), ctx->stream));
                qv7_moe::k_qv7_moe_dw_amax_dbias<true, false, true, false><<<g_q, 256, 0, ctx->stream>>>(
                    nullptr, inp_k, perm_tok_k, cnt_k, off_k, pad_off_k,
                    ctx->moe_s_dy, ctx->moe_s_x, ctx->params[OQV7_PARAM_B_C1].grad,
                    E, ctx->d_exp_gu, ctx->d_inp_pad, dy_ft, x_ft, dy_blk,
                    ctx->fp8_a, ctx->moe_s_a, nullptr, nullptr, nullptr, nullptr
                );
                qv7_moe::k_qv7_moe_dw_quant_tr<true, false, true, false><<<g_q, 256, 0, ctx->stream>>>(
                    nullptr, inp_k, perm_tok_k, cnt_k, off_k, pad_off_k,
                    ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy, ctx->moe_s_x,
                    E, ctx->d_exp_gu, ctx->d_inp_pad, dy_ft, x_ft, dy_blk,
                    ctx->fp8_a, ctx->moe_s_a, nullptr, nullptr, nullptr, nullptr
                );
                if (c1_dw_full) {
                    qv7_moe::k_qv7_moe_grouped_fp8_dw_mma_splitm<true, 16><<<dw_grid_sp, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                        ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy, ctx->moe_s_x,
                        cnt_k, pad_off_k, wc1.grad, E, ctx->d_exp_gu, ctx->d_inp_pad
                    );
                } else {
                    qv7_moe::k_qv7_moe_grouped_fp8_dw_mma_splitm<false, 16><<<dw_grid_sp, qv7_moe::kDwThreads, 0, ctx->stream>>>(
                        ctx->fp8_b_tr, ctx->fp8_a_tr, ctx->moe_s_dy, ctx->moe_s_x,
                        cnt_k, pad_off_k, wc1.grad, E, ctx->d_exp_gu, ctx->d_inp_pad
                    );
                }
            }
        }

        /* W_c1 bwd_dx: uses d_gu_fp8 already emitted by k_qv7_swiglu_bwd_to_fp8_grouped! */
        {
            const bool c1_dx_full = ((ctx->d_inp_pad & 63) == 0) && ((ctx->d_exp_gu & 63) == 0);
            if (use_mxfp8_moe) {
                if (c1_dx_full) {
                    qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mxfp8<false, true><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                        ctx->fp8_a, wc1.fp8_t, ctx->moe_s_a_mx, wc1.fp8_t_scale_mx,
                        nullptr, cnt_k, off_k,
                        ctx->moe_d_inp_perm_tmp, E, ctx->d_inp_pad, ctx->d_exp_gu
                    );
                } else {
                    qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mxfp8<false, false><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                        ctx->fp8_a, wc1.fp8_t, ctx->moe_s_a_mx, wc1.fp8_t_scale_mx,
                        nullptr, cnt_k, off_k,
                        ctx->moe_d_inp_perm_tmp, E, ctx->d_inp_pad, ctx->d_exp_gu
                    );
                }
            } else if (c1_dx_full) {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mma<false, true><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    ctx->fp8_a, wc1.fp8_t, ctx->moe_s_a, wc1.fp8_t_scale,
                    nullptr, cnt_k, off_k,
                    ctx->moe_d_inp_perm_tmp, E, ctx->d_inp_pad, ctx->d_exp_gu
                );
            } else {
                qv7_moe::k_qv7_moe_grouped_fp8_fwd_dx_mma<false, false><<<fwd_grid, qv7_moe::kFwdThreads, 0, ctx->stream>>>(
                    ctx->fp8_a, wc1.fp8_t, ctx->moe_s_a, wc1.fp8_t_scale,
                    nullptr, cnt_k, off_k,
                    ctx->moe_d_inp_perm_tmp, E, ctx->d_inp_pad, ctx->d_exp_gu
                );
            }
        }
    } else if (need_bf16_dout) {
        const ParamTensor& wc1 = ctx->params[OQV7_PARAM_W_C1];
        const ParamTensor& wc2 = ctx->params[OQV7_PARAM_W_C2];
        const bool use_moe_csr = (!ov && is_relu2 && c.sub1x_alpha > 0.0f &&
                                  c.d_z <= 256 && ctx->d_inp_pad <= 320 &&
                                  (c.d_exp & 31) == 0 && ctx->s1x.moe_row_mask != nullptr);
        if (use_moe_csr) {
            uint32_t* moe_mask_k = ctx->s1x.moe_row_mask + (size_t)k * ctx->moe_cap * (size_t)(c.d_exp >> 5);
            const int g_csr = std::min((total_pairs + 3) / 4, sm * 8);
            qv7_sub1x::k_s1x_moe_relu2_csr_bwd<<<g_csr < 1 ? 1 : g_csr, 128, 0, ctx->stream>>>(
                inp_k, perm_tok_k, cnt_k, off_k, gu_pre_perm_k, ctx->moe_d_out_perm_tmp,
                wc1.bf16, wc2.bf16, moe_mask_k, ctx->moe_d_inp_perm_tmp,
                wc1.grad, ctx->params[OQV7_PARAM_B_C1].grad,
                wc2.grad, ctx->params[OQV7_PARAM_B_C2].grad,
                E, c.d_z, ctx->d_inp_pad, c.d_exp
            );
        } else {
            /* Native Blackwell sm_120a OMMA.SF.16864 NVFP4-SR grouped MoE backward (W_c2 then W_c1)! */
            const uint64_t seed_b = 0x517CC1B727220A95ull ^ (uint64_t)(k * 131 + 1);
            const uint32_t step_s = (uint32_t)(ctx->step_count + 1);
            qv7_sub1x::k_s1x_moe_pad128_prefix<<<1, 32, 0, ctx->stream>>>(E, cnt_k, ctx->s1x.moe_pad128_off);
            const int fwd_g = sm * 2;
            const int q_g = std::min(std::max(E * 4, 16), sm * 4);
            const int a_blocks = std::max(1, sm);

            /* --- W_c2 bwd_dx + bwd_dw --- */
            {
                const int k_pad2 = (c.d_z + 127) & ~127;
                const int sf_st2 = ((k_pad2 / 16) + 7) & ~7;
                qv7_sub1x::k_s1x_moe_reset_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->s1x.mctrl);
                qv7_sub1x::k_s1x_moe_amax_pair<false><<<a_blocks * 2, 256, 0, ctx->stream>>>(
                    ctx->moe_d_out_perm_tmp, nullptr, off_k, E, c.d_z, a_blocks,
                    wc2.bf16, (size_t)E * c.d_z * c.d_exp, ctx->s1x.mctrl
                );
                qv7_sub1x::k_s1x_moe_finalize_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->s1x.mctrl);
                qv7_sub1x::k_s1x_moe_quant_row_nvfp4<false, false><<<q_g, 256, 0, ctx->stream>>>(
                    ctx->moe_d_out_perm_tmp, nullptr, ctx->s1x.moe_a_fp4, ctx->s1x.moe_sf_a,
                    off_k, E, c.d_z, k_pad2, sf_st2, ctx->s1x.mctrl, 0, 0ull, 0u
                );
                qv7_sub1x::k_s1x_moe_quant_wt_nvfp4<<<q_g, 256, 0, ctx->stream>>>(
                    wc2.bf16, ctx->s1x.moe_wt_fp4, ctx->s1x.moe_sf_wt,
                    E, c.d_z, c.d_exp, k_pad2, sf_st2, ctx->s1x.mctrl
                );
                if ((c.d_exp & 63) == 0) {
                    qv7_sub1x::k_s1x_moe_grouped_nvfp4_dx_omma<true><<<fwd_g, qv7_sub1x::kFp4Threads, 0, ctx->stream>>>(
                        ctx->s1x.moe_a_fp4, ctx->s1x.moe_wt_fp4, ctx->s1x.moe_sf_a, ctx->s1x.moe_sf_wt,
                        ctx->s1x.mctrl, cnt_k, off_k, ctx->moe_d_h_perm_tmp, E, c.d_exp, k_pad2, sf_st2
                    );
                } else {
                    qv7_sub1x::k_s1x_moe_grouped_nvfp4_dx_omma<false><<<fwd_g, qv7_sub1x::kFp4Threads, 0, ctx->stream>>>(
                        ctx->s1x.moe_a_fp4, ctx->s1x.moe_wt_fp4, ctx->s1x.moe_sf_a, ctx->s1x.moe_sf_wt,
                        ctx->s1x.mctrl, cnt_k, off_k, ctx->moe_d_h_perm_tmp, E, c.d_exp, k_pad2, sf_st2
                    );
                }
                qv7_sub1x::k_s1x_moe_reset_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->s1x.mctrl);
                qv7_sub1x::k_s1x_moe_amax_pair<false><<<a_blocks * 2, 256, 0, ctx->stream>>>(
                    ctx->moe_d_out_perm_tmp, nullptr, off_k, E, c.d_z, a_blocks,
                    ctx->moe_h_perm_tmp, (size_t)total_pairs * c.d_exp, ctx->s1x.mctrl
                );
                qv7_sub1x::k_s1x_moe_finalize_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->s1x.mctrl);
                dim3 g_tr2((unsigned int)qv7_sub1x::ceil_div_i(c.d_z + c.d_exp, 8), (unsigned int)E);
                qv7_sub1x::k_s1x_moe_quant_tr_nvfp4_sr_dw<true, false, false><<<g_tr2, 256, 0, ctx->stream>>>(
                    ctx->moe_d_out_perm_tmp, nullptr, ctx->moe_h_perm_tmp, nullptr,
                    cnt_k, off_k, ctx->s1x.moe_pad128_off,
                    ctx->s1x.moe_dyt_fp4, ctx->s1x.moe_sf_dyt,
                    ctx->s1x.moe_xt_fp4, ctx->s1x.moe_sf_xt,
                    ctx->params[OQV7_PARAM_B_C2].grad, ctx->s1x.mctrl,
                    E, c.d_z, c.d_exp, ctx->s1x.max_pad_m, ctx->s1x.moe_dw_sf_stride, seed_b, step_s
                );
                qv7_sub1x::k_s1x_moe_grouped_nvfp4_dw_omma<<<fwd_g, qv7_sub1x::kFp4Threads, 0, ctx->stream>>>(
                    ctx->s1x.moe_dyt_fp4, ctx->s1x.moe_xt_fp4, ctx->s1x.moe_sf_dyt, ctx->s1x.moe_sf_xt,
                    ctx->s1x.mctrl, ctx->s1x.moe_pad128_off, wc2.grad,
                    E, c.d_z, c.d_exp, ctx->s1x.max_pad_m, ctx->s1x.moe_dw_sf_stride
                );
            }

            /* --- W_c1 bwd_dx + bwd_dw (fused 2*sqrt(h)*dh when relu2!) --- */
            if (!is_relu2) {
                qv7_moe::k_qv7_swiglu_bwd_grouped<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                    E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_d_h_perm_tmp, ctx->moe_d_gu_perm_tmp
                );
            }
            {
                const int k_pad1 = (ctx->d_exp_gu + 127) & ~127;
                const int sf_st1 = ((k_pad1 / 16) + 7) & ~7;
                const __nv_bfloat16* a1_src = is_relu2 ? ctx->moe_d_h_perm_tmp : ctx->moe_d_gu_perm_tmp;
                const __nv_bfloat16* h1_opt = is_relu2 ? gu_pre_perm_k : nullptr;
                qv7_sub1x::k_s1x_moe_reset_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->s1x.mctrl);
                if (is_relu2) {
                    qv7_sub1x::k_s1x_moe_amax_pair<true><<<a_blocks * 2, 256, 0, ctx->stream>>>(
                        a1_src, h1_opt, off_k, E, ctx->d_exp_gu, a_blocks,
                        wc1.bf16, (size_t)E * ctx->d_exp_gu * ctx->d_inp_pad, ctx->s1x.mctrl
                    );
                } else {
                    qv7_sub1x::k_s1x_moe_amax_pair<false><<<a_blocks * 2, 256, 0, ctx->stream>>>(
                        a1_src, nullptr, off_k, E, ctx->d_exp_gu, a_blocks,
                        wc1.bf16, (size_t)E * ctx->d_exp_gu * ctx->d_inp_pad, ctx->s1x.mctrl
                    );
                }
                qv7_sub1x::k_s1x_moe_finalize_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->s1x.mctrl);
                if (is_relu2) {
                    qv7_sub1x::k_s1x_moe_quant_row_nvfp4<true, false><<<q_g, 256, 0, ctx->stream>>>(
                        a1_src, h1_opt, ctx->s1x.moe_a_fp4, ctx->s1x.moe_sf_a,
                        off_k, E, ctx->d_exp_gu, k_pad1, sf_st1, ctx->s1x.mctrl, 0, 0ull, 0u
                    );
                } else {
                    qv7_sub1x::k_s1x_moe_quant_row_nvfp4<false, false><<<q_g, 256, 0, ctx->stream>>>(
                        a1_src, nullptr, ctx->s1x.moe_a_fp4, ctx->s1x.moe_sf_a,
                        off_k, E, ctx->d_exp_gu, k_pad1, sf_st1, ctx->s1x.mctrl, 0, 0ull, 0u
                    );
                }
                qv7_sub1x::k_s1x_moe_quant_wt_nvfp4<<<q_g, 256, 0, ctx->stream>>>(
                    wc1.bf16, ctx->s1x.moe_wt_fp4, ctx->s1x.moe_sf_wt,
                    E, ctx->d_exp_gu, ctx->d_inp_pad, k_pad1, sf_st1, ctx->s1x.mctrl
                );
                if ((ctx->d_inp_pad & 63) == 0) {
                    qv7_sub1x::k_s1x_moe_grouped_nvfp4_dx_omma<true><<<fwd_g, qv7_sub1x::kFp4Threads, 0, ctx->stream>>>(
                        ctx->s1x.moe_a_fp4, ctx->s1x.moe_wt_fp4, ctx->s1x.moe_sf_a, ctx->s1x.moe_sf_wt,
                        ctx->s1x.mctrl, cnt_k, off_k, ctx->moe_d_inp_perm_tmp, E, ctx->d_inp_pad, k_pad1, sf_st1
                    );
                } else {
                    qv7_sub1x::k_s1x_moe_grouped_nvfp4_dx_omma<false><<<fwd_g, qv7_sub1x::kFp4Threads, 0, ctx->stream>>>(
                        ctx->s1x.moe_a_fp4, ctx->s1x.moe_wt_fp4, ctx->s1x.moe_sf_a, ctx->s1x.moe_sf_wt,
                        ctx->s1x.mctrl, cnt_k, off_k, ctx->moe_d_inp_perm_tmp, E, ctx->d_inp_pad, k_pad1, sf_st1
                    );
                }
                qv7_sub1x::k_s1x_moe_reset_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->s1x.mctrl);
                if (is_relu2) {
                    qv7_sub1x::k_s1x_moe_amax_pair<true><<<a_blocks * 2, 256, 0, ctx->stream>>>(
                        a1_src, h1_opt, off_k, E, ctx->d_exp_gu, a_blocks,
                        inp_k, (size_t)BT * ctx->d_inp_pad, ctx->s1x.mctrl
                    );
                } else {
                    qv7_sub1x::k_s1x_moe_amax_pair<false><<<a_blocks * 2, 256, 0, ctx->stream>>>(
                        a1_src, nullptr, off_k, E, ctx->d_exp_gu, a_blocks,
                        inp_k, (size_t)BT * ctx->d_inp_pad, ctx->s1x.mctrl
                    );
                }
                qv7_sub1x::k_s1x_moe_finalize_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->s1x.mctrl);
                dim3 g_tr1((unsigned int)qv7_sub1x::ceil_div_i(ctx->d_exp_gu + ctx->d_inp_pad, 8), (unsigned int)E);
                if (is_relu2) {
                    qv7_sub1x::k_s1x_moe_quant_tr_nvfp4_sr_dw<true, true, true><<<g_tr1, 256, 0, ctx->stream>>>(
                        a1_src, h1_opt, inp_k, perm_tok_k,
                        cnt_k, off_k, ctx->s1x.moe_pad128_off,
                        ctx->s1x.moe_dyt_fp4, ctx->s1x.moe_sf_dyt,
                        ctx->s1x.moe_xt_fp4, ctx->s1x.moe_sf_xt,
                        ctx->params[OQV7_PARAM_B_C1].grad, ctx->s1x.mctrl,
                        E, ctx->d_exp_gu, ctx->d_inp_pad, ctx->s1x.max_pad_m, ctx->s1x.moe_dw_sf_stride, seed_b ^ 12345ull, step_s
                    );
                } else {
                    qv7_sub1x::k_s1x_moe_quant_tr_nvfp4_sr_dw<true, true, false><<<g_tr1, 256, 0, ctx->stream>>>(
                        a1_src, nullptr, inp_k, perm_tok_k,
                        cnt_k, off_k, ctx->s1x.moe_pad128_off,
                        ctx->s1x.moe_dyt_fp4, ctx->s1x.moe_sf_dyt,
                        ctx->s1x.moe_xt_fp4, ctx->s1x.moe_sf_xt,
                        ctx->params[OQV7_PARAM_B_C1].grad, ctx->s1x.mctrl,
                        E, ctx->d_exp_gu, ctx->d_inp_pad, ctx->s1x.max_pad_m, ctx->s1x.moe_dw_sf_stride, seed_b ^ 12345ull, step_s
                    );
                }
                qv7_sub1x::k_s1x_moe_grouped_nvfp4_dw_omma<<<fwd_g, qv7_sub1x::kFp4Threads, 0, ctx->stream>>>(
                    ctx->s1x.moe_dyt_fp4, ctx->s1x.moe_xt_fp4, ctx->s1x.moe_sf_dyt, ctx->s1x.moe_sf_xt,
                    ctx->s1x.mctrl, ctx->s1x.moe_pad128_off, wc1.grad,
                    E, ctx->d_exp_gu, ctx->d_inp_pad, ctx->s1x.max_pad_m, ctx->s1x.moe_dw_sf_stride
                );
            }
        }
    } else {
        const int g_fb = (total_pairs + 3) / 4 < sm * 8 ? ((total_pairs + 3) / 4) : (sm * 8);
        qv7_moe::k_qv7_moe_grouped_bf16_dw<<<E * c.d_z < sm * 8 ? E * c.d_z : sm * 8, 128, 0, ctx->stream>>>(
            ctx->moe_d_out_perm_tmp, ctx->moe_h_perm_tmp, nullptr, cnt_k, off_k,
            ctx->params[OQV7_PARAM_W_C2].grad, ctx->params[OQV7_PARAM_B_C2].grad,
            E, c.d_z, c.d_exp, 0
        );
        qv7_moe::k_qv7_moe_grouped_bf16_fwd_dx<false><<<g_fb < 1 ? 1 : g_fb, 128, 0, ctx->stream>>>(
            ctx->moe_d_out_perm_tmp, ctx->params[OQV7_PARAM_W_C2].bf16,
            nullptr, cnt_k, off_k, ctx->moe_d_h_perm_tmp, E, c.d_exp, c.d_z, 1
        );
        if (is_relu2) {
            qv7_sub1x::k_s1x_moe_relu2_bwd_bf16<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_d_h_perm_tmp, ctx->moe_d_gu_perm_tmp
            );
        } else {
            qv7_moe::k_qv7_swiglu_bwd_grouped<<<sw_grid < 1 ? 1 : sw_grid, 256, 0, ctx->stream>>>(
                E, c.d_exp, cnt_k, off_k, gu_pre_perm_k, ctx->moe_d_h_perm_tmp, ctx->moe_d_gu_perm_tmp
            );
        }
        qv7_moe::k_qv7_moe_grouped_bf16_dw<<<E * ctx->d_exp_gu < sm * 8 ? E * ctx->d_exp_gu : sm * 8, 128, 0, ctx->stream>>>(
            ctx->moe_d_gu_perm_tmp, inp_k, perm_tok_k, cnt_k, off_k,
            ctx->params[OQV7_PARAM_W_C1].grad, ctx->params[OQV7_PARAM_B_C1].grad,
            E, ctx->d_exp_gu, ctx->d_inp_pad, 1
        );
        qv7_moe::k_qv7_moe_grouped_bf16_fwd_dx<false><<<g_fb < 1 ? 1 : g_fb, 128, 0, ctx->stream>>>(
            ctx->moe_d_gu_perm_tmp, ctx->params[OQV7_PARAM_W_C1].bf16,
            nullptr, cnt_k, off_k, ctx->moe_d_inp_perm_tmp, E, ctx->d_inp_pad, ctx->d_exp_gu, 1
        );
    }

    if (((ctx->d_inp & 7) == 0) && ((ctx->d_inp_pad & 7) == 0) &&
        is_aligned(ctx->moe_d_inp_perm_tmp, 16u) && is_aligned(d_inp_pad_tmp, 16u)) {
        #define OQ7_LAUNCH_SCAT_ADD256(KK) \
            qv7_moe::k_qv7_moe_scatter_add_dinp_d256<KK><<<(BT + 7) / 8, 256, 0, ctx->stream>>>( \
                BT, ctx->d_inp, ctx->d_inp_pad, ctx->moe_d_inp_perm_tmp, perm_slot_k, d_inp_pad_tmp)
        switch (K_exp) {
            case 1: OQ7_LAUNCH_SCAT_ADD256(1); break;
            case 2: OQ7_LAUNCH_SCAT_ADD256(2); break;
            case 3: OQ7_LAUNCH_SCAT_ADD256(3); break;
            case 4: OQ7_LAUNCH_SCAT_ADD256(4); break;
            default: return -2;
        }
        #undef OQ7_LAUNCH_SCAT_ADD256
    } else {
        #define OQ7_LAUNCH_SCAT_ADD(KK) \
            qv7_moe::k_qv7_moe_scatter_add_dinp<KK><<<BT, 256, 0, ctx->stream>>>( \
                BT, ctx->d_inp, ctx->d_inp_pad, ctx->moe_d_inp_perm_tmp, perm_slot_k, d_inp_pad_tmp)
        switch (K_exp) {
            case 1: OQ7_LAUNCH_SCAT_ADD(1); break;
            case 2: OQ7_LAUNCH_SCAT_ADD(2); break;
            case 3: OQ7_LAUNCH_SCAT_ADD(3); break;
            case 4: OQ7_LAUNCH_SCAT_ADD(4); break;
            default: return -2;
        }
        #undef OQ7_LAUNCH_SCAT_ADD
    }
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
    if (n_scales == 4) {
        dim3 grid32((unsigned int)((d_mem + 31) / 32), (unsigned int)B);
        k_echo_phrase_fwd_fixed<4><<<grid32, 32, 0, ctx->stream>>>(
            B, T, d_mem, d_bind_pad,
            static_cast<const __nv_bfloat16*>(e_bf16),
            conv_w_f32, logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<__nv_bfloat16*>(bind_in_pad_bf16)
        );
    } else {
        dim3 grid((unsigned int)((d_mem + 127) / 128), (unsigned int)B);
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
    if (n_scales == 4) {
        dim3 grid32((unsigned int)((d_mem + 31) / 32), (unsigned int)B);
        k_echo_phrase_bwd_fixed<4><<<grid32, 32, 0, ctx->stream>>>(
            B, T, d_mem, d_bind_pad,
            static_cast<const __nv_bfloat16*>(e_bf16),
            conv_w_f32, logit_lambda_f32, scale_mix_f32, s_all_f32,
            static_cast<const __nv_bfloat16*>(d_bind_in_pad_bf16),
            static_cast<const __nv_bfloat16*>(d_u_res_bf16),
            d_e_f32, d_conv_w_f32, d_logit_lambda_f32, d_scale_mix_f32
        );
    } else {
        dim3 grid((unsigned int)((d_mem + 127) / 128), (unsigned int)B);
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
    if (d_h == 64) {
        const int BT = B * T;
        dim3 grid((unsigned int)((BT + 7) / 8), (unsigned int)H_ep);
        k_rope_half_d64_bf16<<<grid, 256, 0, ctx->stream>>>(
            BT, T, H_ep, ctx->rope_inv_freq, static_cast<__nv_bfloat16*>(x_bf16), inverse
        );
        OQ7_CUDA_CHECK(cudaGetLastError());
        return 0;
    }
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
    const bool align_tc = qv7_ep::is_aligned16(q_rot_bf16) && qv7_ep::is_aligned16(k_rot_bf16) &&
                          qv7_ep::is_aligned16(v_bf16) && qv7_ep::is_aligned16(out_r_bf16) &&
                          (m_ep == 0 || n_chunks == 0 || (qv7_ep::is_aligned16(land_k_rot_bf16) && qv7_ep::is_aligned16(land_v_bf16)));
    const bool use_tc = (d_k_h == 64 && d_v_h == 64 && W <= 64 && n_chunks <= 64 && m_ep <= 16 && align_tc);
    if (use_tc) {
        dim3 g_tc((unsigned int)((T + qv7_ep::kBR - 1) / qv7_ep::kBR), (unsigned int)H_ep, (unsigned int)B);
        if (ep_mode == OSAI_QUARTZ_V7_EP_NULL_SOFTMAX) {
            qv7_ep::k_qv7_ep_fwd_d64_tc<0><<<g_tc, qv7_ep::kThreads, 0, ctx->stream>>>(
                B, T, H_ep, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32,
                static_cast<__nv_bfloat16*>(out_r_bf16), lse_or_z_f32, top_land_idx_i32
            );
        } else {
            qv7_ep::k_qv7_ep_fwd_d64_tc<1><<<g_tc, qv7_ep::kThreads, 0, ctx->stream>>>(
                B, T, H_ep, W, C, n_chunks, m_ep,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                static_cast<const __nv_bfloat16*>(land_k_rot_bf16),
                static_cast<const __nv_bfloat16*>(land_v_bf16),
                log_decay_f32, b_null_f32,
                static_cast<__nv_bfloat16*>(out_r_bf16), lse_or_z_f32, top_land_idx_i32
            );
        }
        OQ7_CUDA_CHECK(cudaGetLastError());
        return 0;
    }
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
    const bool align_tc = qv7_ep::is_aligned16(q_rot_bf16) && qv7_ep::is_aligned16(k_rot_bf16) &&
                          qv7_ep::is_aligned16(v_bf16) && qv7_ep::is_aligned16(out_r_bf16) &&
                          qv7_ep::is_aligned16(d_out_r_bf16) && qv7_ep::is_aligned16(d_q_rot_bf16) &&
                          is_aligned(d_k_rot_f32, 8u) && is_aligned(d_v_f32, 8u) &&
                          (m_ep == 0 || n_chunks == 0 ||
                           (qv7_ep::is_aligned16(land_k_rot_bf16) && qv7_ep::is_aligned16(land_v_bf16) &&
                            (!d_land_k_rot_f32 || is_aligned(d_land_k_rot_f32, 8u)) &&
                            (!d_land_v_f32 || is_aligned(d_land_v_f32, 8u))));
    const bool use_tc = (d_k_h == 64 && d_v_h == 64 && W <= 64 && n_chunks <= 64 && m_ep <= 16 && align_tc);
    if (use_tc) {
        dim3 g_p((unsigned int)((T + 31) / 32), (unsigned int)H_ep, (unsigned int)B);
        qv7_ep::k_qv7_ep_bwd_prep_D_d64<<<g_p, 256, 0, ctx->stream>>>(
            B, T, H_ep,
            static_cast<const __nv_bfloat16*>(out_r_bf16),
            static_cast<const __nv_bfloat16*>(d_out_r_bf16),
            ctx->ep_D_tmp
        );
        dim3 g_tc((unsigned int)((T + qv7_ep::kBR - 1) / qv7_ep::kBR), (unsigned int)H_ep, (unsigned int)B);
        if (ep_mode == OSAI_QUARTZ_V7_EP_NULL_SOFTMAX) {
            qv7_ep::k_qv7_ep_bwd_dq_d64_tc<0><<<g_tc, qv7_ep::kThreads, 0, ctx->stream>>>(
                B, T, H_ep, W, C, n_chunks, m_ep,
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
            qv7_ep::k_qv7_ep_bwd_dkv_d64_tc<0><<<g_tc, qv7_ep::kThreads, 0, ctx->stream>>>(
                B, T, H_ep, W,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                log_decay_f32, b_null_f32, lse_or_z_f32, ctx->ep_D_tmp,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                d_k_rot_f32, d_v_f32
            );
        } else {
            qv7_ep::k_qv7_ep_bwd_dq_d64_tc<1><<<g_tc, qv7_ep::kThreads, 0, ctx->stream>>>(
                B, T, H_ep, W, C, n_chunks, m_ep,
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
            qv7_ep::k_qv7_ep_bwd_dkv_d64_tc<1><<<g_tc, qv7_ep::kThreads, 0, ctx->stream>>>(
                B, T, H_ep, W,
                static_cast<const __nv_bfloat16*>(q_rot_bf16),
                static_cast<const __nv_bfloat16*>(k_rot_bf16),
                static_cast<const __nv_bfloat16*>(v_bf16),
                log_decay_f32, b_null_f32, lse_or_z_f32, ctx->ep_D_tmp,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                d_k_rot_f32, d_v_f32
            );
        }
        OQ7_CUDA_CHECK(cudaGetLastError());
        return 0;
    }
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
    __nv_bfloat16* d_v_bf16,
    bool write_carry = true
) {
    const int n_chunks = T / C;
    const int d_v = H_ep * d_v_h;
    if (d_k_h == 64 && is_aligned(d_k_rot_f32, 16u) && is_aligned(d_k_raw_carry_f32, 16u) && is_aligned(d_k_raw_bf16, 16u)) {
        dim3 gk((unsigned int)((T + 7) / 8), (unsigned int)H_ep, (unsigned int)B);
        if (write_carry) {
            k_finalize_tape_k_bwd_accum_d64<true><<<gk, 256, 0, ctx->stream>>>(
                B, T, n_chunks, C, H_ep, ctx->rope_inv_freq,
                d_k_rot_f32, n_chunks > 0 ? d_land_k_rot_f32 : nullptr,
                d_k_raw_carry_f32, d_k_raw_bf16
            );
        } else {
            k_finalize_tape_k_bwd_accum_d64<false><<<gk, 256, 0, ctx->stream>>>(
                B, T, n_chunks, C, H_ep, ctx->rope_inv_freq,
                d_k_rot_f32, n_chunks > 0 ? d_land_k_rot_f32 : nullptr,
                d_k_raw_carry_f32, d_k_raw_bf16
            );
        }
    } else {
        dim3 gk((unsigned int)T, (unsigned int)H_ep, (unsigned int)B);
        k_finalize_tape_k_bwd_accum<<<gk, 128, 0, ctx->stream>>>(
            B, T, n_chunks, C, H_ep, d_k_h, ctx->rope_inv_freq,
            d_k_rot_f32, n_chunks > 0 ? d_land_k_rot_f32 : nullptr,
            d_k_raw_carry_f32, d_k_raw_bf16
        );
    }
    const size_t nv = (size_t)B * T * d_v;
    const bool vec_v = ((d_v & 3) == 0) && is_aligned(d_v_f32, 16u) && is_aligned(d_v_carry_f32, 16u) &&
                       is_aligned(d_v_bf16, 8u) && (!d_land_v_f32 || is_aligned(d_land_v_f32, 16u));
    const size_t v_threads = vec_v ? ((nv >> 2) + 3u) : nv;
    if (write_carry) {
        k_finalize_tape_v_bwd_accum<true><<<(int)((v_threads + 255u) / 256u), 256, 0, ctx->stream>>>(
            B, T, n_chunks, C, d_v,
            d_v_f32, n_chunks > 0 ? d_land_v_f32 : nullptr,
            d_v_carry_f32, d_v_bf16
        );
    } else {
        k_finalize_tape_v_bwd_accum<false><<<(int)((v_threads + 255u) / 256u), 256, 0, ctx->stream>>>(
            B, T, n_chunks, C, d_v,
            d_v_f32, n_chunks > 0 ? d_land_v_f32 : nullptr,
            d_v_carry_f32, d_v_bf16
        );
    }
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
    const bool align_ok = qv7_ltm::is_aligned16(q_bf16) && qv7_ltm::is_aligned16(k1_bf16) &&
                          qv7_ltm::is_aligned16(k2_bf16) && qv7_ltm::is_aligned16(v_mem_bf16) &&
                          qv7_ltm::is_aligned16(out_r_bf16);
    bool launched_tc = false;
    if (BT >= 8 && align_ok && (d_pk_h == 32 || d_pk_h == 64) && G >= 8 && (G & 7) == 0 && (d_v_lt & 7) == 0 && cand_w <= 16 && top_m <= 16) {
        const int G_pad = (G + 15) & ~15;
        const bool cw8 = (cand_w <= 8 && top_m <= 8);
        dim3 grid((unsigned int)((BT + qv7_ltm::kBM - 1) / qv7_ltm::kBM), (unsigned int)H_lt);
        if (d_pk_h == 32) {
            if (cw8) {
                const size_t sm = qv7_ltm::ltm_tc_smem_bytes<1, 8>(G_pad);
                if (sm <= 46080u) {
                    qv7_ltm::k_ltm_sparse_fwd_tc<1, 8><<<grid, qv7_ltm::kThreads, sm, ctx->stream>>>(
                        BT, H_lt, G, G_pad, d_v_lt, top_m, cand_w,
                        static_cast<const __nv_bfloat16*>(q_bf16),
                        static_cast<const __nv_bfloat16*>(k1_bf16),
                        static_cast<const __nv_bfloat16*>(k2_bf16),
                        static_cast<const __nv_bfloat16*>(v_mem_bf16),
                        static_cast<__nv_bfloat16*>(out_r_bf16),
                        top_slot_i32, top_i_u16, top_j_u16, top_w_f32
                    );
                    launched_tc = true;
                }
            } else {
                const size_t sm = qv7_ltm::ltm_tc_smem_bytes<1, 16>(G_pad);
                if (sm <= 46080u) {
                    qv7_ltm::k_ltm_sparse_fwd_tc<1, 16><<<grid, qv7_ltm::kThreads, sm, ctx->stream>>>(
                        BT, H_lt, G, G_pad, d_v_lt, top_m, cand_w,
                        static_cast<const __nv_bfloat16*>(q_bf16),
                        static_cast<const __nv_bfloat16*>(k1_bf16),
                        static_cast<const __nv_bfloat16*>(k2_bf16),
                        static_cast<const __nv_bfloat16*>(v_mem_bf16),
                        static_cast<__nv_bfloat16*>(out_r_bf16),
                        top_slot_i32, top_i_u16, top_j_u16, top_w_f32
                    );
                    launched_tc = true;
                }
            }
        } else if (d_pk_h == 64) {
            if (cw8) {
                const size_t sm = qv7_ltm::ltm_tc_smem_bytes<2, 8>(G_pad);
                if (sm <= 46080u) {
                    qv7_ltm::k_ltm_sparse_fwd_tc<2, 8><<<grid, qv7_ltm::kThreads, sm, ctx->stream>>>(
                        BT, H_lt, G, G_pad, d_v_lt, top_m, cand_w,
                        static_cast<const __nv_bfloat16*>(q_bf16),
                        static_cast<const __nv_bfloat16*>(k1_bf16),
                        static_cast<const __nv_bfloat16*>(k2_bf16),
                        static_cast<const __nv_bfloat16*>(v_mem_bf16),
                        static_cast<__nv_bfloat16*>(out_r_bf16),
                        top_slot_i32, top_i_u16, top_j_u16, top_w_f32
                    );
                    launched_tc = true;
                }
            } else {
                const size_t sm = qv7_ltm::ltm_tc_smem_bytes<2, 16>(G_pad);
                if (sm <= 46080u) {
                    qv7_ltm::k_ltm_sparse_fwd_tc<2, 16><<<grid, qv7_ltm::kThreads, sm, ctx->stream>>>(
                        BT, H_lt, G, G_pad, d_v_lt, top_m, cand_w,
                        static_cast<const __nv_bfloat16*>(q_bf16),
                        static_cast<const __nv_bfloat16*>(k1_bf16),
                        static_cast<const __nv_bfloat16*>(k2_bf16),
                        static_cast<const __nv_bfloat16*>(v_mem_bf16),
                        static_cast<__nv_bfloat16*>(out_r_bf16),
                        top_slot_i32, top_i_u16, top_j_u16, top_w_f32
                    );
                    launched_tc = true;
                }
            }
        }
    }
    if (launched_tc) {
        /* Handled by BF16-SMEM Tensor Core kernel. */
    } else if (d_pk_h <= 64 && smem_fast <= 46080u) {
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
    const bool fast_dp32 = (d_pk_h == 32 && (d_v_lt == 32 || d_v_lt == 64) &&
                            is_aligned(q_bf16, 16u) && is_aligned(k1_bf16, 16u) &&
                            is_aligned(k2_bf16, 16u) && is_aligned(v_mem_bf16, 16u) &&
                            is_aligned(d_out_r_bf16, 16u) && is_aligned(d_q_bf16, 16u) &&
                            is_aligned(d_v_mem_f32, 8u));
    if (fast_dp32) {
        dim3 grid((unsigned int)((BT + 7) / 8), (unsigned int)H_lt);
        if (d_v_lt == 64) {
            qv7_ltm::k_ltm_sparse_bwd_part_dp32<64, 0, 0><<<grid, 256, 0, ctx->stream>>>(
                BT, H_lt, G, top_m,
                static_cast<const __nv_bfloat16*>(q_bf16),
                static_cast<const __nv_bfloat16*>(k1_bf16),
                static_cast<const __nv_bfloat16*>(k2_bf16),
                static_cast<const __nv_bfloat16*>(v_mem_bf16),
                top_slot_i32, top_i_u16, top_j_u16, top_w_f32,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                static_cast<__nv_bfloat16*>(d_q_bf16),
                d_k1_f32, d_k2_f32, d_v_mem_f32, row_touched_i32
            );
        } else {
            qv7_ltm::k_ltm_sparse_bwd_part_dp32<32, 0, 0><<<grid, 256, 0, ctx->stream>>>(
                BT, H_lt, G, top_m,
                static_cast<const __nv_bfloat16*>(q_bf16),
                static_cast<const __nv_bfloat16*>(k1_bf16),
                static_cast<const __nv_bfloat16*>(k2_bf16),
                static_cast<const __nv_bfloat16*>(v_mem_bf16),
                top_slot_i32, top_i_u16, top_j_u16, top_w_f32,
                static_cast<const __nv_bfloat16*>(d_out_r_bf16),
                static_cast<__nv_bfloat16*>(d_q_bf16),
                d_k1_f32, d_k2_f32, d_v_mem_f32, row_touched_i32
            );
        }
        OQ7_CUDA_CHECK(cudaGetLastError());
        return 0;
    }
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
    const bool is_relu2 = (cfg->mlp_act == OSAI_QUARTZ_V7_ACT_RELU2);
    ctx->d_exp_gu = is_relu2 ? cfg->d_exp : (2 * cfg->d_exp);
    ctx->d_sh_gu = is_relu2 ? cfg->d_shared : (2 * cfg->d_shared);
    ctx->cand_w = cfg->ltm_cand_w > 0 ? cfg->ltm_cand_w : (cfg->ltm_top_m >= 8 ? cfg->ltm_top_m : 4);
    if (ctx->cand_w > cfg->ltm_grid) ctx->cand_w = cfg->ltm_grid;
    if (ctx->cand_w > 16) ctx->cand_w = 16;
    ctx->max_chunks = cfg->max_seq_len / cfg->landmark_stride;
    ctx->ltm_rows = cfg->h_lt * cfg->ltm_grid * cfg->ltm_grid;
    ctx->max_bt = cfg->max_batch * cfg->max_seq_len;
    ctx->moe_cap = ctx->max_bt * cfg->top_k_exp + 16 * cfg->n_experts;
    ctx->moe_pad_cap = ctx->max_bt * cfg->top_k_exp + 64 * cfg->n_experts;

    cudaError_t ce = cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking);
    if (ce != cudaSuccess) {
        if (out_err) *out_err = (int)ce;
        delete ctx;
        return nullptr;
    }
    {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            ctx->has_mxfp8 = (maj >= 12);
        }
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
    if ((rc = ctx->alloc(ctx->d_ltm_bc1_lut, (size_t)kLtmBcLutLen)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_ltm_bc2_lut, (size_t)kLtmBcLutLen)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_ltm_lut_meta, 2u)) != 0) goto fail;
    {
        const float init_meta[2] = {-1.0f, -1.0f};
        cudaMemcpyAsync(ctx->d_ltm_lut_meta, init_meta, sizeof(init_meta), cudaMemcpyHostToDevice, ctx->stream);
    }
    if (ctx->d_pk_h == 32 && (ctx->d_v_lt == 32 || ctx->d_v_lt == 64) && cfg->ltm_grid >= 32) {
        ctx->ltm_key_parts = kLtmKeyParts;
        const size_t k_elems = (size_t)cfg->h_lt * (size_t)cfg->ltm_grid * 32u;
        if ((rc = ctx->alloc(ctx->d_ltm_k1_parts, (size_t)ctx->ltm_key_parts * k_elems)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->d_ltm_k2_parts, (size_t)ctx->ltm_key_parts * k_elems)) != 0) goto fail;
    }
    if (ctx->d_pk_h == 32 && ctx->d_v_lt == 32 && cfg->ltm_grid <= 64) {
        ctx->ltm_val_parts = kLtmValParts;
        const size_t v_elems = (size_t)ctx->ltm_rows * 32u;
        if ((rc = ctx->alloc(ctx->d_ltm_v_parts, (size_t)ctx->ltm_val_parts * v_elems)) != 0) goto fail;
    }

    if ((rc = ctx->alloc(ctx->expert_bias, (size_t)cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->expert_load, (size_t)cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->expert_load_tick, (size_t)cfg->k_max * cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->tk_moe_cnt, (size_t)cfg->k_max * cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->tk_moe_off, (size_t)cfg->k_max * (cfg->n_experts + 1))) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->tk_moe_pad_off, (size_t)cfg->k_max * (cfg->n_experts + 1))) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->tk_moe_perm_tok, (size_t)cfg->k_max * ctx->moe_cap)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->moe_write_pos, (size_t)cfg->n_experts)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->moe_s_a, (size_t)ctx->moe_cap)) != 0) goto fail;
    {
        const int max_n_dy = (cfg->d_z > ctx->d_exp_gu) ? cfg->d_z : ctx->d_exp_gu;
        const int max_k_x = (cfg->d_exp > ctx->d_inp_pad) ? cfg->d_exp : ctx->d_inp_pad;
        if ((rc = ctx->alloc(ctx->moe_s_dy, (size_t)cfg->n_experts * max_n_dy)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_s_x, (size_t)cfg->n_experts * max_k_x)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_s_dy_exp, (size_t)cfg->n_experts)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->moe_s_x_exp, (size_t)cfg->n_experts)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_moe_h_fp8, (size_t)cfg->k_max * (size_t)ctx->moe_cap * (size_t)cfg->d_exp)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_moe_s_h, (size_t)cfg->k_max * (size_t)ctx->moe_cap)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_moe_s_inp, (size_t)cfg->k_max * (size_t)ctx->moe_cap)) != 0) goto fail;
        {
            const int kb_z = (cfg->d_z + 31) >> 5;
            const int kb_gu = (ctx->d_exp_gu + 31) >> 5;
            const int kb_exp = (cfg->d_exp + 31) >> 5;
            const int kb_inp = (ctx->d_inp_pad + 31) >> 5;
            const int max_kb = std::max(std::max(kb_z, kb_gu), kb_inp);
            if ((rc = ctx->alloc(ctx->moe_s_a_mx, (size_t)ctx->moe_cap * (size_t)max_kb)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tk_moe_s_h_mx, (size_t)cfg->k_max * (size_t)ctx->moe_cap * (size_t)kb_exp)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->moe_s_inp_mx, (size_t)ctx->moe_cap * (size_t)kb_inp)) != 0) goto fail;
            const size_t pad_blks = (size_t)((ctx->moe_pad_cap + 31) >> 5);
            if ((rc = ctx->alloc(ctx->moe_s_dy_t_mx, pad_blks * (size_t)max_n_dy)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->moe_s_x_t_mx, pad_blks * (size_t)max_k_x)) != 0) goto fail;
        }
        if (cfg->n_experts >= 8 && (cfg->n_experts & 1) == 0 && (ctx->d_inp_pad & 7) == 0) {
            if ((rc = ctx->alloc(ctx->router_logits_f32, (size_t)ctx->max_bt * cfg->n_experts)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->d_r_logits_bf16, (size_t)ctx->max_bt * cfg->n_experts)) != 0) goto fail;
        }
    }
    if ((ce = cudaHostAlloc((void**)&ctx->h_inf_moe_idx_pin, (size_t)cfg->top_k_exp * sizeof(int32_t), cudaHostAllocDefault)) != cudaSuccess) { rc = (int)ce; goto fail; }
    for (int s = 0; s < 2; ++s) {
        if ((ce = cudaHostAlloc((void**)&ctx->h_in_pin[s], (size_t)ctx->max_bt * sizeof(uint32_t), cudaHostAllocDefault)) != cudaSuccess) { rc = (int)ce; goto fail; }
        if ((ce = cudaHostAlloc((void**)&ctx->h_tgt_pin[s], (size_t)ctx->max_bt * sizeof(uint32_t), cudaHostAllocDefault)) != cudaSuccess) { rc = (int)ce; goto fail; }
        if ((ce = cudaHostAlloc((void**)&ctx->h_sp_pin[s], sizeof(OsaiQuartzV7StepParams), cudaHostAllocDefault)) != cudaSuccess) { rc = (int)ce; goto fail; }
        if ((ce = cudaEventCreateWithFlags(&ctx->h2d_done[s], cudaEventDisableTiming)) != cudaSuccess) { rc = (int)ce; goto fail; }
    }
    if ((rc = ctx->alloc(ctx->d_sp, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_ema_ticks, 1)) != 0) goto fail;
    if ((rc = ctx->alloc(ctx->d_ctrl_beta_tick, 1)) != 0) goto fail;
    {
        const float init_ema = (float)cfg->k_max;
        const float init_bt = (cfg->beta_tick > 0.0f) ? cfg->beta_tick : 0.015f;
        cudaMemcpyAsync(ctx->d_ema_ticks, &init_ema, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->d_ctrl_beta_tick, &init_bt, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    }

    /* Size FP8 scratch and BF16 linear temp across all GEMM shapes (chunked CCE keeps logits in L2!). */
    ctx->ce_chunk_tok = kCeChunkTok;
    ctx->logits_cap_rows = (ctx->max_bt > ctx->ce_chunk_tok && cfg->vocab_size >= 2048) ? ctx->ce_chunk_tok : ctx->max_bt;
    {
        size_t max_mat = (size_t)ctx->logits_cap_rows * (size_t)cfg->vocab_size;
        auto bump = [&](size_t s) { if (s > max_mat) max_mat = s; };
        bump((size_t)ctx->max_bt * (size_t)cfg->d_z);
        bump((size_t)ctx->max_bt * (size_t)ctx->d_bind_pad);
        bump((size_t)ctx->max_bt * (size_t)ctx->d_q_in_pad);
        bump((size_t)ctx->max_bt * (size_t)ctx->d_inp_pad);
        if (cfg->d_z == 256 && cfg->d_k == 256) bump((size_t)ctx->max_bt * 768u);
        bump((size_t)ctx->max_bt * (size_t)ctx->d_sh_gu);
        bump((size_t)ctx->max_bt * (size_t)cfg->d_shared);
        bump((size_t)ctx->moe_pad_cap * (size_t)ctx->d_inp_pad);
        bump((size_t)ctx->moe_pad_cap * (size_t)ctx->d_exp_gu);
        bump((size_t)ctx->moe_pad_cap * (size_t)cfg->d_exp);
        bump((size_t)ctx->moe_pad_cap * (size_t)cfg->d_z);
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
        ctx->ce_bwd_chunk = (ctx->max_bt >= 4096 && cfg->d_z == 256 && (cfg->vocab_size & 63) == 0) ? 4096 : ctx->logits_cap_rows;
        size_t max_b_tr = max_mat;
        const size_t need_b_tr = (size_t)ctx->ce_bwd_chunk * (size_t)cfg->vocab_size;
        if (need_b_tr > max_b_tr) max_b_tr = need_b_tr;
        if ((rc = ctx->alloc(ctx->fp8_a, max_mat)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_b, max_b_tr)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_a_tr, max_mat)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->fp8_b_tr, max_b_tr)) != 0) goto fail;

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
        if ((rc = ctx->alloc(ctx->act_fp8_qin_tr, (size_t)ctx->max_bt * (size_t)ctx->d_q_in_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->act_fp8_inp_tr, (size_t)ctx->max_bt * (size_t)ctx->d_inp_pad)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->act_amax_qin, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->act_scale_qin, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->act_inv_qin, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->act_amax_inp, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->act_scale_inp, 1)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->act_inv_inp, 1)) != 0) goto fail;
    }

    /* Parameters (44 tensors, decoupled d_lt + pre-quantized FP8 linear & MoE weights!) */
    if ((rc = ctx->alloc_param(OQV7_PARAM_EMBED, cfg->vocab_size, cfg->d_mem, cfg->d_mem, true, true, cfg->tie_embed != 0, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_CONV_W, 4, cfg->d_mem, cfg->d_mem, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LOGIT_LAMBDA, 1, cfg->n_scales, cfg->n_scales, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_SCALE_MIX, cfg->n_scales, cfg->d_mem, cfg->d_mem, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_BIND, cfg->d_mem, ctx->d_bind_in, ctx->d_bind_pad, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_BIND, 1, cfg->d_mem, cfg->d_mem, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_K0, cfg->d_k, cfg->d_mem, cfg->d_mem, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_V0, cfg->d_v, cfg->d_mem, cfg->d_mem, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_SEED, cfg->d_z, cfg->d_mem, cfg->d_mem, true, true, true, false)) != 0) goto fail;
    if (cfg->k_bind > 0) {
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_K1, cfg->d_k, cfg->d_z, cfg->d_z, true, true, true, false)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_V1, cfg->d_v, cfg->d_z, cfg->d_z, true, true, true, false)) != 0) goto fail;
    }
    if (cfg->k_bind2 > 0) {
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_K2, cfg->d_k, cfg->d_z, cfg->d_z, true, true, true, false)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_V2, cfg->d_v, cfg->d_z, cfg->d_z, true, true, true, false)) != 0) goto fail;
    }
    if ((rc = ctx->alloc_param(OQV7_PARAM_LOG_DECAY, 1, cfg->h_ep, cfg->h_ep, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_NULL, 1, cfg->h_ep, cfg->h_ep, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LTM_K1, cfg->h_lt * cfg->ltm_grid, ctx->d_pk_h, ctx->d_pk_h, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LTM_K2, cfg->h_lt * cfg->ltm_grid, ctx->d_pk_h, ctx->d_pk_h, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LTM_VMEM, ctx->ltm_rows, ctx->d_v_lt, ctx->d_v_lt, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_QEP, cfg->d_k, ctx->d_q_in, ctx->d_q_in_pad, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_QLT, cfg->d_k, ctx->d_q_in, ctx->d_q_in_pad, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_E, 1, ctx->d_q_in, ctx->d_q_in, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_E, 1, 1, 1, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_EP_OUT, cfg->d_z, cfg->d_v, cfg->d_v, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_LT_OUT, cfg->d_z, cfg->d_lt, cfg->d_lt, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_GMEM, cfg->d_z, ctx->d_q_in, ctx->d_q_in_pad, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_GMEM, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_ROUTER, cfg->n_experts, ctx->d_inp, ctx->d_inp_pad, true, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_ROUTER, 1, cfg->n_experts, cfg->n_experts, false, false)) != 0) goto fail;
    if (cfg->d_shared > 0) {
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_SH1, ctx->d_sh_gu, ctx->d_inp, ctx->d_inp_pad, true, true, true, false)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_B_SH1, 1, ctx->d_sh_gu, ctx->d_sh_gu, false, false)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_SH2, cfg->d_z, cfg->d_shared, cfg->d_shared, true, true, true, false)) != 0) goto fail;
        if ((rc = ctx->alloc_param(OQV7_PARAM_B_SH2, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    }
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_C1, cfg->n_experts * ctx->d_exp_gu, ctx->d_inp, ctx->d_inp_pad, true, true, false, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_C1, 1, cfg->n_experts * ctx->d_exp_gu, cfg->n_experts * ctx->d_exp_gu, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_C2, cfg->n_experts * cfg->d_z, cfg->d_exp, cfg->d_exp, true, true, false, true)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_C2, 1, cfg->n_experts * cfg->d_z, cfg->n_experts * cfg->d_z, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_G, cfg->d_z, ctx->d_inp, ctx->d_inp_pad, true, true, true, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_G, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_W_POP, 1, ctx->d_q_in, ctx->d_q_in, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_LOG_GAMMA, 1, 1, 1, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_POP, 1, 1, 1, false, false)) != 0) goto fail;
    if ((rc = ctx->alloc_param(OQV7_PARAM_OUT_GAIN, 1, cfg->d_z, cfg->d_z, false, false)) != 0) goto fail;
    if (!cfg->tie_embed) {
        if ((rc = ctx->alloc_param(OQV7_PARAM_W_OUT, cfg->vocab_size, cfg->d_z, cfg->d_z, true, true, true, false)) != 0) goto fail;
    }
    if ((rc = ctx->alloc_param(OQV7_PARAM_B_OUT, 1, cfg->vocab_size, cfg->vocab_size, false, false)) != 0) goto fail;
    {
        GradNormDesc h_descs[OQV7_PARAM_COUNT]{};
        int nd = 0;
        for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
            if (ctx->params[i].phys_len > 0 && ctx->params[i].grad != nullptr) {
                h_descs[nd].ptr = ctx->params[i].grad;
                h_descs[nd].n = ctx->params[i].phys_len;
                ++nd;
            }
        }
        ctx->n_grad_norm_descs = nd;
        if (nd > 0) {
            if ((rc = ctx->alloc(ctx->d_grad_norm_descs, (size_t)nd)) != 0) goto fail;
            cudaError_t ge = cudaMemcpyAsync(ctx->d_grad_norm_descs, h_descs, (size_t)nd * sizeof(GradNormDesc),
                                             cudaMemcpyHostToDevice, ctx->stream);
            if (ge != cudaSuccess) { rc = (int)ge; goto fail; }
        }
    }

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
        ctx->use_fused_d256 = (cfg->d_z == 256 && ((ctx->d_q_in_pad & 7) == 0) && ((ctx->d_inp_pad & 7) == 0) &&
                               is_aligned(ctx->params[OQV7_PARAM_W_E].f32, 16u));
        if (ctx->use_fused_d256) {
            if ((rc = ctx->alloc(ctx->tk_g_mem_pre, kbt * cfg->d_z)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tk_z_mem, kbt * cfg->d_z)) != 0) goto fail;
        } else {
            if ((rc = ctx->alloc(ctx->tk_g_mem, kbt * cfg->d_z)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tk_z_mem, kbt * cfg->d_z)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tk_z_mem_hat, kbt * cfg->d_z)) != 0) goto fail;
        }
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
        if (ctx->use_fused_d256) {
            if ((rc = ctx->alloc(ctx->tk_cand_pre, kbt * cfg->d_z)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tk_gate_pre, kbt * cfg->d_z)) != 0) goto fail;
        } else {
            if ((rc = ctx->alloc(ctx->tk_cand, kbt * cfg->d_z)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tk_gate, kbt * cfg->d_z)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->tk_dz, kbt * cfg->d_z)) != 0) goto fail;
        }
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
        if ((rc = ctx->alloc(ctx->tk_ce_max_err, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_pred, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_d_effort_loss, kbt)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->tk_d_h, kbt)) != 0) goto fail;
    }

    /* Shared scratch */
    {
        const size_t land_bc = (size_t)cfg->max_batch * (size_t)ctx->max_chunks;
        if ((rc = ctx->alloc(ctx->out_h_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        if ((rc = ctx->alloc(ctx->logits_tmp, (size_t)ctx->logits_cap_rows * cfg->vocab_size)) != 0) goto fail;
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
        if (ctx->use_fused_d256) {
            if ((rc = ctx->alloc(ctx->d_eff_logit_tmp, (size_t)ctx->max_bt)) != 0) goto fail;
        } else {
            if ((rc = ctx->alloc(ctx->d_zhat_tmp, (size_t)ctx->max_bt * cfg->d_z)) != 0) goto fail;
        }
        ctx->use_packed_q3 = (ctx->use_fused_d256 && cfg->d_k == 256 && cfg->d_z == 256 && cfg->h_ep == 4 &&
                              cfg->bwd_prec != OSAI_QUARTZ_V7_BWD_NVFP4_SR &&
                              ctx->params[OQV7_PARAM_W_QEP].is_linear_weight &&
                              ctx->params[OQV7_PARAM_W_QLT].is_linear_weight &&
                              ctx->params[OQV7_PARAM_W_GMEM].is_linear_weight);
        if (ctx->use_packed_q3) {
            const size_t wq3_n = (size_t)768 * (size_t)ctx->d_q_in_pad;
            if ((rc = ctx->alloc(ctx->w_q3_fp8, wq3_n)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->w_q3_fp8_t, wq3_n)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->w_q3_amax, 1)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->w_q3_scale, 1)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->w_q3_inv, 1)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->q3_tmp_bf16, (size_t)ctx->max_bt * 768u)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->dw_q3_tmp_f32, wq3_n)) != 0) goto fail;
        }
        ctx->use_packed_gsh = (ctx->use_fused_d256 && cfg->d_z == 256 && cfg->d_shared == 128 &&
                               cfg->mlp_act != OSAI_QUARTZ_V7_ACT_RELU2 &&
                               cfg->bwd_prec != OSAI_QUARTZ_V7_BWD_NVFP4_SR &&
                               ctx->params[OQV7_PARAM_W_G].is_linear_weight &&
                               ctx->params[OQV7_PARAM_W_SH1].is_linear_weight);
        if (ctx->use_packed_gsh) {
            const size_t wgsh_n = (size_t)512 * (size_t)ctx->d_inp_pad;
            if ((rc = ctx->alloc(ctx->w_gsh_fp8, wgsh_n)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->w_gsh_fp8_t, wgsh_n)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->w_gsh_amax, 1)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->w_gsh_scale, 1)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->w_gsh_inv, 1)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->gsh_tmp_bf16, (size_t)ctx->max_bt * 512u)) != 0) goto fail;
            if ((rc = ctx->alloc(ctx->dw_gsh_tmp_f32, wgsh_n)) != 0) goto fail;
        }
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
    /* Allocate optional Sub-1x scratch once at init (zero runtime cudaMalloc, zero overhead when off). */
    if (cfg->mlp_act == OSAI_QUARTZ_V7_ACT_RELU2 || cfg->bwd_prec == OSAI_QUARTZ_V7_BWD_NVFP4_SR) {
        const int max_n_d = std::max(std::max(cfg->d_k, cfg->d_v), std::max(cfg->d_z, std::max(ctx->d_sh_gu, std::max(ctx->d_inp_pad, ctx->d_bind_pad))));
        rc = qv7_sub1x::init_scratch(
            ctx->s1x, ctx->max_bt, max_n_d, max_n_d,
            cfg->k_max, cfg->n_experts, ctx->moe_cap,
            cfg->d_shared, cfg->d_exp, cfg->d_z, ctx->d_inp_pad
        );
        if (rc != 0) goto fail;
        ctx->has_s1x = true;
    }

    return ctx;

fail:
    if (out_err) *out_err = rc;
    osai_quartz_v7_destroy(ctx);
    return nullptr;
}

extern "C" void osai_quartz_v7_destroy(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    if (ctx->train_graph_exec) { cudaGraphExecDestroy(ctx->train_graph_exec); ctx->train_graph_exec = nullptr; }
    if (ctx->train_graph) { cudaGraphDestroy(ctx->train_graph); ctx->train_graph = nullptr; }
    for (int i = 0; i < OsaiQuartzV7Ctx::kMaxSelGraphs; ++i) {
        if (ctx->sel_graph_execs[i]) { cudaGraphExecDestroy(ctx->sel_graph_execs[i]); ctx->sel_graph_execs[i] = nullptr; }
        if (ctx->sel_graphs[i]) { cudaGraphDestroy(ctx->sel_graphs[i]); ctx->sel_graphs[i] = nullptr; }
    }
    if (ctx->d_sel_grad_descs) { cudaFree(ctx->d_sel_grad_descs); ctx->d_sel_grad_descs = nullptr; }
    ctx->sel_ws.destroy();
    if (ctx->has_s1x) { qv7_sub1x::destroy_scratch(ctx->s1x); ctx->has_s1x = false; }
    qv7_sub1x::clear_lt_cache();
    destroy_lt_cache(ctx);
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(ctx->lt_ws);
    f(ctx->rope_inv_freq);
    f(ctx->ltm_row_touched); f(ctx->ltm_row_step);
    f(ctx->d_ltm_k1_parts); f(ctx->d_ltm_k2_parts); f(ctx->d_ltm_v_parts);
    f(ctx->d_ltm_bc1_lut); f(ctx->d_ltm_bc2_lut); f(ctx->d_ltm_lut_meta);
    f(ctx->expert_bias); f(ctx->expert_load); f(ctx->expert_load_tick);
    f(ctx->tk_moe_cnt); f(ctx->tk_moe_off); f(ctx->tk_moe_pad_off); f(ctx->tk_moe_perm_tok); f(ctx->moe_write_pos);
    f(ctx->moe_s_a); f(ctx->moe_s_dy); f(ctx->moe_s_x);
    f(ctx->moe_s_dy_exp); f(ctx->moe_s_x_exp);
    f(ctx->tk_moe_h_fp8); f(ctx->tk_moe_s_h); f(ctx->tk_moe_s_inp);
    f(ctx->moe_s_a_mx); f(ctx->tk_moe_s_h_mx); f(ctx->moe_s_inp_mx);
    f(ctx->moe_s_dy_t_mx); f(ctx->moe_s_x_t_mx);
    f(ctx->router_logits_f32); f(ctx->d_r_logits_bf16);
    if (ctx->h_inf_moe_idx_pin) { cudaFreeHost(ctx->h_inf_moe_idx_pin); ctx->h_inf_moe_idx_pin = nullptr; }
    for (int s = 0; s < 2; ++s) {
        if (ctx->h_in_pin[s]) { cudaFreeHost(ctx->h_in_pin[s]); ctx->h_in_pin[s] = nullptr; }
        if (ctx->h_tgt_pin[s]) { cudaFreeHost(ctx->h_tgt_pin[s]); ctx->h_tgt_pin[s] = nullptr; }
        if (ctx->h_sp_pin[s]) { cudaFreeHost(ctx->h_sp_pin[s]); ctx->h_sp_pin[s] = nullptr; }
        if (ctx->h2d_done[s]) { cudaEventDestroy(ctx->h2d_done[s]); ctx->h2d_done[s] = nullptr; }
    }
    f(ctx->d_sp); f(ctx->d_ema_ticks); f(ctx->d_ctrl_beta_tick);
    f(ctx->fp8_a); f(ctx->fp8_b); f(ctx->fp8_a_tr); f(ctx->fp8_b_tr);
    f(ctx->act_fp8_qin_tr); f(ctx->act_fp8_inp_tr);
    f(ctx->act_amax_qin); f(ctx->act_scale_qin); f(ctx->act_inv_qin);
    f(ctx->act_amax_inp); f(ctx->act_scale_inp); f(ctx->act_inv_inp);
    f(ctx->lin_tmp_bf16);
    f(ctx->fp8_amax_a); f(ctx->fp8_amax_b); f(ctx->fp8_amax_c);
    f(ctx->fp8_scale_a); f(ctx->fp8_scale_b); f(ctx->fp8_scale_c);
    f(ctx->fp8_inv_a); f(ctx->fp8_inv_b); f(ctx->fp8_inv_c);
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
        f(ctx->params[i].f32); f(ctx->params[i].bf16);
        f(ctx->params[i].fp8); f(ctx->params[i].fp8_t);
        f(ctx->params[i].fp8_amax); f(ctx->params[i].fp8_scale);
        f(ctx->params[i].fp8_inv_scale); f(ctx->params[i].fp8_t_scale);
        f(ctx->params[i].fp8_scale_mx); f(ctx->params[i].fp8_t_scale_mx);
        f(ctx->params[i].grad); f(ctx->params[i].m); f(ctx->params[i].v);
    }
    f(ctx->d_grad_norm_descs);
    f(ctx->d_inputs); f(ctx->d_targets); f(ctx->d_metrics);
    f(ctx->e_bf16); f(ctx->s_all_f32); f(ctx->bind_in_pad_bf16);
    f(ctx->u_pre_bf16); f(ctx->u_bf16);
    f(ctx->tape_k_raw_bf16);
    f(ctx->tape_k0_bf16); f(ctx->tape_v0_bf16); f(ctx->land_k0_bf16); f(ctx->land_v0_bf16);
    f(ctx->tape_k1_bf16); f(ctx->tape_v1_bf16); f(ctx->land_k1_bf16); f(ctx->land_v1_bf16);
    f(ctx->tape_k2_bf16); f(ctx->tape_v2_bf16); f(ctx->land_k2_bf16); f(ctx->land_v2_bf16);
    f(ctx->z0_bf16);
    f(ctx->tk_z_hat); f(ctx->tk_inv_rms_z);
    f(ctx->tk_q_in_pad); f(ctx->tk_q_ep); f(ctx->tk_ep_stat); f(ctx->tk_ep_land_idx); f(ctx->tk_r_ep); f(ctx->tk_effort);
    f(ctx->tk_q_lt); f(ctx->tk_ltm_slot); f(ctx->tk_ltm_i); f(ctx->tk_ltm_j); f(ctx->tk_ltm_w);
    f(ctx->tk_r_lt_raw); f(ctx->tk_ep_proj); f(ctx->tk_lt_proj);
    f(ctx->tk_g_mem_pre); f(ctx->tk_g_mem); f(ctx->tk_z_mem); f(ctx->tk_z_mem_hat); f(ctx->tk_inv_rms_zmem);
    f(ctx->tk_inp_pad);
    f(ctx->tk_sh_gu_pre); f(ctx->tk_moe_gu_pre); f(ctx->tk_moe_out_perm);
    f(ctx->tk_moe_top_idx); f(ctx->tk_moe_perm_slot); f(ctx->tk_moe_top_sig); f(ctx->tk_moe_top_w);
    f(ctx->tk_cand_pre); f(ctx->tk_gate_pre); f(ctx->tk_cand); f(ctx->tk_gate); f(ctx->tk_dz); f(ctx->tk_z_next);
    f(ctx->tk_dz_norm); f(ctx->tk_z_norm); f(ctx->tk_settle); f(ctx->tk_hazard);
    f(ctx->tk_survival); f(ctx->tk_p_pop); f(ctx->tk_p_ce);
    f(ctx->tk_z_out_hat); f(ctx->tk_inv_rms_out);
    f(ctx->tk_ce); f(ctx->tk_lse_out); f(ctx->tk_ce_max_err); f(ctx->tk_pred);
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
    f(ctx->w_q3_fp8); f(ctx->w_q3_fp8_t); f(ctx->w_q3_amax); f(ctx->w_q3_scale); f(ctx->w_q3_inv);
    f(ctx->w_gsh_fp8); f(ctx->w_gsh_fp8_t); f(ctx->w_gsh_amax); f(ctx->w_gsh_scale); f(ctx->w_gsh_inv);
    f(ctx->q3_tmp_bf16); f(ctx->gsh_tmp_bf16); f(ctx->dw_q3_tmp_f32); f(ctx->dw_gsh_tmp_f32);
    f(ctx->d_z_carry); f(ctx->d_z_in_tmp); f(ctx->d_zhat_tmp); f(ctx->d_eff_logit_tmp); f(ctx->d_z_out_hat_tmp); f(ctx->d_out_h_tmp);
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
    if (p.is_moe_weight) quant_single_moe_weight(ctx, p);
    else if (p.is_linear_weight) quant_single_dense_weight(ctx, p);
    if ((param_id == OQV7_PARAM_W_QEP || param_id == OQV7_PARAM_W_QLT || param_id == OQV7_PARAM_W_GMEM) && ctx->use_packed_q3) {
        const ParamTensor& w1 = ctx->params[OQV7_PARAM_W_QEP];
        const ParamTensor& w2 = ctx->params[OQV7_PARAM_W_QLT];
        const ParamTensor& w3 = ctx->params[OQV7_PARAM_W_GMEM];
        k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->w_q3_amax, nullptr);
        k_amax_3_bf16<<<grid_1d(w1.phys_len + w2.phys_len + w3.phys_len), 256, 0, ctx->stream>>>(
            w1.bf16, w1.phys_len, w2.bf16, w2.phys_len, w3.bf16, w3.phys_len, ctx->w_q3_amax
        );
        k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->w_q3_amax, ctx->w_q3_scale, ctx->w_q3_inv, nullptr, nullptr, nullptr);
        k_quant_tr_packed_256<<<grid_transpose(768, ctx->d_q_in_pad), 128, 0, ctx->stream>>>(
            w1.bf16, w2.bf16, w3.bf16, ctx->w_q3_fp8, ctx->w_q3_fp8_t, 768, ctx->d_q_in_pad, ctx->w_q3_inv
        );
    } else if ((param_id == OQV7_PARAM_W_G || param_id == OQV7_PARAM_W_SH1) && ctx->use_packed_gsh) {
        const ParamTensor& w1 = ctx->params[OQV7_PARAM_W_G];
        const ParamTensor& w2 = ctx->params[OQV7_PARAM_W_SH1];
        k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->w_gsh_amax, nullptr);
        k_amax_3_bf16<<<grid_1d(w1.phys_len + w2.phys_len), 256, 0, ctx->stream>>>(
            w1.bf16, w1.phys_len, w2.bf16, w2.phys_len, w1.bf16, 0, ctx->w_gsh_amax
        );
        k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->w_gsh_amax, ctx->w_gsh_scale, ctx->w_gsh_inv, nullptr, nullptr, nullptr);
        k_quant_tr_packed_256<<<grid_transpose(512, ctx->d_inp_pad), 128, 0, ctx->stream>>>(
            w1.bf16, w2.bf16, nullptr, ctx->w_gsh_fp8, ctx->w_gsh_fp8_t, 512, ctx->d_inp_pad, ctx->w_gsh_inv
        );
    }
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
    quant_all_working_weights(ctx);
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

namespace {

int forward_impl(OsaiQuartzV7Ctx* ctx, int B, int T, int compute_loss, const OsaiQuartzV7StepParams* d_sp) {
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

    if ((rc = linear_fwd_prequant(
            ctx, BT, c.d_mem, ctx->d_bind_pad,
            ctx->bind_in_pad_bf16, ctx->params[OQV7_PARAM_W_BIND],
            ctx->params[OQV7_PARAM_B_BIND].f32, ctx->u_pre_bf16, prec, false)) != 0) return rc;

    k_res_silu_fwd<<<(int)(((size_t)BT * c.d_mem + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->e_bf16, ctx->u_pre_bf16, ctx->u_bf16, (size_t)BT * c.d_mem
    );

    /* Reuse quantized u_bf16 across W_k0, W_v0, W_seed! */
    const bool reuse_u = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                          ctx->params[OQV7_PARAM_W_K0].is_linear_weight &&
                          ctx->params[OQV7_PARAM_W_V0].is_linear_weight &&
                          ctx->params[OQV7_PARAM_W_SEED].is_linear_weight);
    if ((rc = linear_fwd_prequant(
            ctx, BT, c.d_k, c.d_mem, ctx->u_bf16, ctx->params[OQV7_PARAM_W_K0], nullptr, ctx->tape_k_raw_bf16, prec, false)) != 0) return rc;
    if ((rc = linear_fwd_prequant(
            ctx, BT, c.d_v, c.d_mem, ctx->u_bf16, ctx->params[OQV7_PARAM_W_V0], nullptr, ctx->tape_v0_bf16, prec, reuse_u)) != 0) return rc;
    if ((rc = linear_fwd_prequant(
            ctx, BT, c.d_z, c.d_mem, ctx->u_bf16, ctx->params[OQV7_PARAM_W_SEED], nullptr, ctx->z0_bf16, prec, reuse_u)) != 0) return rc;
    if (n_chunks > 0 && c.landmark_top_m > 0) {
        if ((rc = osai_quartz_v7_build_landmarks_fwd(
                ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                ctx->tape_k_raw_bf16, ctx->tape_v0_bf16, ctx->land_k0_bf16, ctx->land_v0_bf16)) != 0) return rc;
    }
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->tape_k0_bf16, ctx->tape_k_raw_bf16, (size_t)BT * c.d_k * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
    if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->tape_k0_bf16, 0)) != 0) return rc;

    const ParamTensor& w_out_p = c.tie_embed ? ctx->params[OQV7_PARAM_EMBED] : ctx->params[OQV7_PARAM_W_OUT];
    const int halt_k0 = (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind;
    const bool fast_d256 = ctx->use_fused_d256;
    const bool fast_out_fp8 = (prec == OSAI_QUARTZ_V7_PREC_FP8 && w_out_p.is_linear_weight && w_out_p.fp8 &&
                               (c.vocab_size & 15) == 0 && (c.d_z & 15) == 0 &&
                               (ctx->logits_cap_rows & 15) == 0 && (BT & 15) == 0 &&
                               can_use_fp8(ctx, std::min(BT, ctx->logits_cap_rows), c.vocab_size, c.d_z,
                                           ctx->logits_tmp, ctx->out_h_tmp, prec));

    /* 2. K_max recurrent latent ticks (Zero-Copy z_in_k + fused RMSNorm/Pack/Effort + L2-chunked OutHead!). */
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

        const __nv_bfloat16* z_in_k = (k == 0) ? ctx->z0_bf16 : (ctx->tk_z_next + (size_t)(k - 1) * BT * c.d_z);
        __nv_bfloat16* z_hat_k = ctx->tk_z_hat + k_bt_z;
        __nv_bfloat16* q_in_k = ctx->tk_q_in_pad + k_bt_qin;

        if (fast_d256 && is_aligned(ctx->params[OQV7_PARAM_W_E].f32, 16u)) {
            k_rms_norm_and_pack_q_in_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                z_in_k, z_hat_k, ctx->tk_inv_rms_z + k_bt, q_in_k,
                BT, c.d_phase, ctx->d_q_in_pad, k, c.k_ref_phase, c.rms_eps,
                ctx->params[OQV7_PARAM_W_E].f32, ctx->params[OQV7_PARAM_B_E].f32, ctx->tk_effort + k_bt
            );
        } else {
            k_rms_norm_fwd<<<BT, 256, 0, ctx->stream>>>(z_in_k, z_hat_k, ctx->tk_inv_rms_z + k_bt, BT, c.d_z, c.rms_eps);
            k_pack_q_in<<<BT, 256, 0, ctx->stream>>>(BT, c.d_z, c.d_phase, ctx->d_q_in_pad, k, c.k_ref_phase, z_hat_k, q_in_k);
        }

        const int tape_stage = (c.k_bind2 > 0 && k >= c.k_bind2) ? 2 : ((c.k_bind > 0 && k >= c.k_bind) ? 1 : 0);
        const __nv_bfloat16* active_k = (tape_stage == 2) ? ctx->tape_k2_bf16 : ((tape_stage == 1) ? ctx->tape_k1_bf16 : ctx->tape_k0_bf16);
        const __nv_bfloat16* active_v = (tape_stage == 2) ? ctx->tape_v2_bf16 : ((tape_stage == 1) ? ctx->tape_v1_bf16 : ctx->tape_v0_bf16);
        const __nv_bfloat16* active_lk = (tape_stage == 2) ? ctx->land_k2_bf16 : ((tape_stage == 1) ? ctx->land_k1_bf16 : ctx->land_k0_bf16);
        const __nv_bfloat16* active_lv = (tape_stage == 2) ? ctx->land_v2_bf16 : ((tape_stage == 1) ? ctx->land_v1_bf16 : ctx->land_v0_bf16);

        __nv_bfloat16* q_ep_k = ctx->tk_q_ep + k_bt_k;
        __nv_bfloat16* q_lt_k = ctx->tk_q_lt + k_bt_k;
        __nv_bfloat16* g_mem_pre_k = fast_d256 ? (ctx->tk_g_mem_pre + k_bt_z) : ctx->cand_pre_tmp;
        const bool do_packed_q3_f = (ctx->use_packed_q3 && prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                     can_use_fp8(ctx, BT, 768, ctx->d_q_in_pad, q_in_k, ctx->q3_tmp_bf16, prec));
        if (do_packed_q3_f) {
            quant_act_rowmajor_to_b(ctx, q_in_k, (size_t)BT * ctx->d_q_in_pad);
            rc = launch_lt_matmul(
                ctx, 768, BT, ctx->d_q_in_pad,
                ctx->w_q3_fp8, ctx->d_q_in_pad, CUBLAS_OP_T,
                ctx->fp8_b, ctx->d_q_in_pad, CUBLAS_OP_N,
                ctx->q3_tmp_bf16, 768,
                CUDA_R_8F_E4M3, CUDA_R_16BF,
                ctx->w_q3_scale, ctx->fp8_scale_b,
                OSAI_QUARTZ_V7_PREC_FP8
            );
            if (rc != 0) return rc;
            k_split_q3_rope_bias_fwd_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                BT, T, c.h_ep, ctx->q3_tmp_bf16, ctx->rope_inv_freq,
                ctx->params[OQV7_PARAM_B_GMEM].f32, q_ep_k, q_lt_k, g_mem_pre_k
            );
        } else {
            const bool reuse_qin = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                    ctx->params[OQV7_PARAM_W_QEP].is_linear_weight &&
                                    ctx->params[OQV7_PARAM_W_QLT].is_linear_weight &&
                                    ctx->params[OQV7_PARAM_W_GMEM].is_linear_weight);
            if ((rc = linear_fwd_prequant(
                    ctx, BT, c.d_k, ctx->d_q_in_pad, q_in_k, ctx->params[OQV7_PARAM_W_QEP], nullptr, q_ep_k, prec, false)) != 0) return rc;
            if ((rc = linear_fwd_prequant(
                    ctx, BT, c.d_k, ctx->d_q_in_pad, q_in_k, ctx->params[OQV7_PARAM_W_QLT], nullptr, q_lt_k, prec, reuse_qin)) != 0) return rc;
            if ((rc = linear_fwd_prequant(
                    ctx, BT, c.d_z, ctx->d_q_in_pad, q_in_k, ctx->params[OQV7_PARAM_W_GMEM],
                    ctx->params[OQV7_PARAM_B_GMEM].f32, g_mem_pre_k, prec, reuse_qin)) != 0) return rc;
            if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, q_ep_k, 0)) != 0) return rc;
        }
        if ((rc = osai_quartz_v7_subquad_episodic_fwd(
                ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                c.window_size, c.landmark_stride, c.landmark_top_m, c.ep_mode,
                q_ep_k, active_k, active_v, active_lk, active_lv,
                ctx->params[OQV7_PARAM_LOG_DECAY].f32, ctx->params[OQV7_PARAM_B_NULL].f32,
                ctx->tk_r_ep + k_bt_v, ctx->tk_ep_stat + k_bt * c.h_ep,
                c.landmark_top_m > 0 ? (ctx->tk_ep_land_idx + k_bt_epm) : nullptr)) != 0) return rc;

        if (!(fast_d256 && is_aligned(ctx->params[OQV7_PARAM_W_E].f32, 16u))) {
            k_effort_fwd<<<BT, 256, 0, ctx->stream>>>(
                BT, c.d_z, c.d_phase, k, c.k_ref_phase,
                z_hat_k, ctx->params[OQV7_PARAM_W_E].f32, ctx->params[OQV7_PARAM_B_E].f32,
                ctx->tk_effort + k_bt
            );
        }

        if ((rc = osai_quartz_v7_ltm_sparse_fwd(
                ctx, BT, c.h_lt, c.ltm_grid, ctx->d_pk_h, ctx->d_v_lt, c.ltm_top_m, ctx->cand_w,
                q_lt_k, ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16,
                ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                ctx->tk_r_lt_raw + k_bt_lt,
                ctx->tk_ltm_slot + k_bt_hm, ctx->tk_ltm_i + k_bt_hm,
                ctx->tk_ltm_j + k_bt_hm, ctx->tk_ltm_w + k_bt_hm)) != 0) return rc;

        /* Decoupled Memory Assimilation */
        __nv_bfloat16* ep_proj_k = ctx->tk_ep_proj + k_bt_z;
        __nv_bfloat16* lt_proj_k = ctx->tk_lt_proj + k_bt_z;
        __nv_bfloat16* z_mem_k = ctx->tk_z_mem + k_bt_z;
        __nv_bfloat16* inp_k = ctx->tk_inp_pad + k_bt_inp;
        if ((rc = linear_fwd_prequant(
                ctx, BT, c.d_z, c.d_v, ctx->tk_r_ep + k_bt_v, ctx->params[OQV7_PARAM_W_EP_OUT],
                nullptr, ep_proj_k, prec, false)) != 0) return rc;
        if ((rc = linear_fwd_prequant(
                ctx, BT, c.d_z, c.d_lt, ctx->tk_r_lt_raw + k_bt_lt, ctx->params[OQV7_PARAM_W_LT_OUT],
                nullptr, lt_proj_k, prec, false)) != 0) return rc;
        if (fast_d256) {
            k_mem_assim_fwd_and_rms_pack_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                BT, c.d_phase, ctx->d_inp_pad, k, c.k_ref_phase, c.rms_eps,
                z_in_k, ep_proj_k, lt_proj_k, g_mem_pre_k,
                ctx->tk_effort + k_bt, nullptr, z_mem_k,
                nullptr, ctx->tk_inv_rms_zmem + k_bt, inp_k
            );
        } else {
            __nv_bfloat16* g_mem_k = ctx->tk_g_mem + k_bt_z;
            __nv_bfloat16* z_mem_hat_k = ctx->tk_z_mem_hat + k_bt_z;
            k_mem_assim_fwd<<<BT, 256, 0, ctx->stream>>>(
                BT, c.d_z, z_in_k, ep_proj_k, lt_proj_k, g_mem_pre_k,
                ctx->tk_effort + k_bt, g_mem_k, z_mem_k
            );
            k_rms_norm_fwd<<<BT, 256, 0, ctx->stream>>>(
                z_mem_k, z_mem_hat_k, ctx->tk_inv_rms_zmem + k_bt, BT, c.d_z, c.rms_eps
            );
            k_pack_q_in<<<BT, 256, 0, ctx->stream>>>(BT, c.d_z, c.d_phase, ctx->d_inp_pad, k, c.k_ref_phase, z_mem_hat_k, inp_k);
        }

        __nv_bfloat16* cand_pre_k = fast_d256 ? (ctx->tk_cand_pre + k_bt_z) : ctx->cand_pre_tmp;
        __nv_bfloat16* gate_pre_k = fast_d256 ? (ctx->tk_gate_pre + k_bt_z) : ctx->gate_pre_tmp;
        __nv_bfloat16* sh_gu_pre_k = (c.d_shared > 0) ? (ctx->tk_sh_gu_pre + k_bt_sh) : nullptr;
        const bool do_packed_gsh_f = (ctx->use_packed_gsh && prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                      can_use_fp8(ctx, BT, 512, ctx->d_inp_pad, inp_k, ctx->gsh_tmp_bf16, prec));
        if (do_packed_gsh_f) {
            quant_act_rowmajor_to_b(ctx, inp_k, (size_t)BT * ctx->d_inp_pad);
            rc = launch_lt_matmul(
                ctx, 512, BT, ctx->d_inp_pad,
                ctx->w_gsh_fp8, ctx->d_inp_pad, CUBLAS_OP_T,
                ctx->fp8_b, ctx->d_inp_pad, CUBLAS_OP_N,
                ctx->gsh_tmp_bf16, 512,
                CUDA_R_8F_E4M3, CUDA_R_16BF,
                ctx->w_gsh_scale, ctx->fp8_scale_b,
                OSAI_QUARTZ_V7_PREC_FP8
            );
            if (rc != 0) return rc;
            const size_t tot8 = (size_t)BT * 64u;
            k_split_gsh_bias_fwd<<<(int)((tot8 + 255u) / 256u), 256, 0, ctx->stream>>>(
                BT, 256, 256, ctx->gsh_tmp_bf16,
                ctx->params[OQV7_PARAM_B_G].f32, ctx->params[OQV7_PARAM_B_SH1].f32,
                gate_pre_k, sh_gu_pre_k
            );
            if ((rc = moe_fwd_tick(ctx, k, BT, inp_k, sh_gu_pre_k, cand_pre_k, prec, false, true)) != 0) return rc;
        } else {
            const bool reuse_inp = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                    c.d_shared > 0 &&
                                    ctx->params[OQV7_PARAM_W_G].is_linear_weight &&
                                    ctx->params[OQV7_PARAM_W_SH1].is_linear_weight);
            if ((rc = linear_fwd_prequant(
                    ctx, BT, c.d_z, ctx->d_inp_pad, inp_k, ctx->params[OQV7_PARAM_W_G],
                    ctx->params[OQV7_PARAM_B_G].f32, gate_pre_k, prec, false)) != 0) return rc;
            if ((rc = moe_fwd_tick(ctx, k, BT, inp_k, sh_gu_pre_k, cand_pre_k, prec, reuse_inp, false)) != 0) return rc;
        }

        const bool write_t1 = (c.k_bind > 0 && k == c.k_bind - 1);
        const bool write_t2 = (c.k_bind2 > 0 && k == c.k_bind2 - 1);
        const bool need_z_out_hat = (k >= halt_k0 || write_t1 || write_t2);
        __nv_bfloat16* z_out_hat_k = ctx->tk_z_out_hat + k_bt_z;
        if (fast_d256) {
            k_ode_softcap_fwd_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                BT, c.settle_eps, c.rms_eps, need_z_out_hat ? 1 : 0,
                z_in_k, z_mem_k, cand_pre_k, gate_pre_k,
                nullptr, nullptr, nullptr, ctx->tk_z_next + k_bt_z,
                ctx->tk_dz_norm + k_bt, ctx->tk_z_norm + k_bt, ctx->tk_settle + k_bt,
                z_out_hat_k, ctx->tk_inv_rms_out + k_bt
            );
        } else {
            k_ode_softcap_fwd<<<BT, 256, 0, ctx->stream>>>(
                BT, c.d_z, c.settle_eps,
                z_in_k, z_mem_k, ctx->cand_pre_tmp, ctx->gate_pre_tmp,
                ctx->tk_cand + k_bt_z, ctx->tk_gate + k_bt_z, ctx->tk_dz + k_bt_z, ctx->tk_z_next + k_bt_z,
                ctx->tk_dz_norm + k_bt, ctx->tk_z_norm + k_bt, ctx->tk_settle + k_bt
            );
            if (need_z_out_hat) {
                k_rms_norm_fwd<<<BT, 256, 0, ctx->stream>>>(
                    ctx->tk_z_next + k_bt_z, z_out_hat_k, ctx->tk_inv_rms_out + k_bt, BT, c.d_z, c.rms_eps
                );
            }
        }
        if (write_t1) {
            const bool reuse_z1 = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                   ctx->params[OQV7_PARAM_W_K1].is_linear_weight &&
                                   ctx->params[OQV7_PARAM_W_V1].is_linear_weight);
            if ((rc = linear_fwd_prequant(
                    ctx, BT, c.d_k, c.d_z, z_out_hat_k, ctx->params[OQV7_PARAM_W_K1], nullptr, ctx->tape_k1_bf16, prec, false)) != 0) return rc;
            if ((rc = linear_fwd_prequant(
                    ctx, BT, c.d_v, c.d_z, z_out_hat_k, ctx->params[OQV7_PARAM_W_V1], nullptr, ctx->tape_v1_bf16, prec, reuse_z1)) != 0) return rc;
            {
                const size_t nk = (size_t)BT * c.d_k;
                const size_t nv = (size_t)BT * c.d_v;
                const size_t tk = is_aligned(ctx->tape_k_raw_bf16, 16u) && is_aligned(ctx->tape_k1_bf16, 16u) ? ((nk >> 3) + 7u) : nk;
                const size_t tv = is_aligned(ctx->tape_v1_bf16, 16u) && is_aligned(ctx->tape_v0_bf16, 16u) ? ((nv >> 3) + 7u) : nv;
                k_add_bf16_inplace<<<(int)((tk + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->tape_k_raw_bf16, ctx->tape_k1_bf16, nk);
                k_add_bf16_inplace<<<(int)((tv + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->tape_v1_bf16, ctx->tape_v0_bf16, nv);
            }
            if (n_chunks > 0 && c.landmark_top_m > 0) {
                if ((rc = osai_quartz_v7_build_landmarks_fwd(
                        ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                        ctx->tape_k_raw_bf16, ctx->tape_v1_bf16, ctx->land_k1_bf16, ctx->land_v1_bf16)) != 0) return rc;
            }
            OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->tape_k1_bf16, ctx->tape_k_raw_bf16, (size_t)BT * c.d_k * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
            if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->tape_k1_bf16, 0)) != 0) return rc;
        }
        if (write_t2) {
            const bool reuse_z2 = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                   ctx->params[OQV7_PARAM_W_K2].is_linear_weight &&
                                   ctx->params[OQV7_PARAM_W_V2].is_linear_weight);
            if ((rc = linear_fwd_prequant(
                    ctx, BT, c.d_k, c.d_z, z_out_hat_k, ctx->params[OQV7_PARAM_W_K2], nullptr, ctx->tape_k2_bf16, prec, false)) != 0) return rc;
            if ((rc = linear_fwd_prequant(
                    ctx, BT, c.d_v, c.d_z, z_out_hat_k, ctx->params[OQV7_PARAM_W_V2], nullptr, ctx->tape_v2_bf16, prec, reuse_z2)) != 0) return rc;
            {
                const size_t nk = (size_t)BT * c.d_k;
                const size_t nv = (size_t)BT * c.d_v;
                const size_t tk = is_aligned(ctx->tape_k_raw_bf16, 16u) && is_aligned(ctx->tape_k2_bf16, 16u) ? ((nk >> 3) + 7u) : nk;
                const size_t tv = is_aligned(ctx->tape_v2_bf16, 16u) && is_aligned(ctx->tape_v1_bf16, 16u) ? ((nv >> 3) + 7u) : nv;
                k_add_bf16_inplace<<<(int)((tk + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->tape_k_raw_bf16, ctx->tape_k2_bf16, nk);
                k_add_bf16_inplace<<<(int)((tv + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->tape_v2_bf16, ctx->tape_v1_bf16, nv);
            }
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
            if (fast_d256 && is_aligned(ctx->params[OQV7_PARAM_OUT_GAIN].f32, 16u) &&
                is_aligned(ctx->params[OQV7_PARAM_W_POP].f32, 16u)) {
                k_fire_hazard_and_gain_fwd_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                    BT, c.d_phase, k, c.k_ref_phase,
                    can_pop, is_last, do_readout,
                    z_out_hat_k, ctx->tk_settle + k_bt,
                    ctx->params[OQV7_PARAM_W_POP].f32,
                    ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                    ctx->params[OQV7_PARAM_B_POP].f32,
                    ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                    ctx->out_h_tmp, ctx->tk_hazard + k_bt
                );
            } else {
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
            }
            if (ctx->sel_cfg.pop_prune_fwd != 0 && ctx->sel_ws.allocated && ctx->sel_ws.fwd_alive_mask) {
                uint8_t* am_k = ctx->sel_ws.fwd_alive_mask + k_bt;
                if (k == halt_k0) {
                    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->sel_ws.d_fwd_alive_cnt, 0, (size_t)c.k_max * sizeof(int32_t), ctx->stream));
                }
                qv7_selbwd::k_sb_update_fwd_survival<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
                    BT, k, halt_k0, ctx->sel_cfg.pop_eps,
                    ctx->tk_hazard + k_bt, ctx->sel_ws.fwd_surv_run,
                    am_k, ctx->sel_ws.d_fwd_alive_cnt + k
                );
                if (k >= ((c.k_bind2 > 0) ? (c.k_bind2 + 1) : (halt_k0 + 1))) {
                    qv7_selbwd::k_sb_pack_d256_zero_dead<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                        BT, c.d_z, am_k, ctx->out_h_tmp
                    );
                }
            }
            if (do_readout) {
                /* Fused sm_120a FP8 Flash-CCE OutHead Forward (ZERO logits_tmp bytes!) */
                const bool use_fused_oh_f = (fast_out_fp8 && c.d_z == 256 && (c.vocab_size & 63) == 0 &&
                                             BT >= 64 && is_aligned(ctx->fp8_a, 16u) && is_aligned(w_out_p.fp8, 16u) &&
                                             (!ctx->params[OQV7_PARAM_B_OUT].f32 || is_aligned(ctx->params[OQV7_PARAM_B_OUT].f32, 16u)));
                if (use_fused_oh_f) {
                    const size_t n_oh = (size_t)BT * 256u;
                    k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, nullptr);
                    k_amax_bf16_single<<<grid_1d(n_oh), 256, 0, ctx->stream>>>(ctx->out_h_tmp, n_oh, ctx->fp8_amax_a);
                    k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                        ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a, nullptr, nullptr, nullptr
                    );
                    k_quant_bf16_to_fp8<<<grid_1d(n_oh), 256, 0, ctx->stream>>>(ctx->out_h_tmp, ctx->fp8_a, n_oh, ctx->fp8_inv_a);
                    qv7_oh::k_qv7_outhead_fwd_ce_fp8<<<(BT + 127) / 128, 256, 0, ctx->stream>>>(
                        BT, c.vocab_size, ctx->fp8_a, ctx->fp8_scale_a,
                        w_out_p.fp8, w_out_p.fp8_scale, ctx->params[OQV7_PARAM_B_OUT].f32,
                        ctx->d_targets, ctx->tk_ce + k_bt, ctx->tk_lse_out + k_bt,
                        ctx->tk_pred + k_bt, ctx->tk_ce_max_err + k_bt
                    );
                } else {
                    const int chunk_rows = ctx->logits_cap_rows;
                    if (fast_out_fp8) {
                        const size_t n_oh = (size_t)BT * c.d_z;
                        k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, nullptr);
                        k_amax_bf16_single<<<grid_1d(n_oh), 256, 0, ctx->stream>>>(ctx->out_h_tmp, n_oh, ctx->fp8_amax_a);
                        k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                            ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a, nullptr, nullptr, nullptr
                        );
                        k_quant_bf16_to_fp8<<<grid_1d(n_oh), 256, 0, ctx->stream>>>(ctx->out_h_tmp, ctx->fp8_a, n_oh, ctx->fp8_inv_a);
                    }
                    for (int tok0 = 0; tok0 < BT; tok0 += chunk_rows) {
                        const int c_len = (BT - tok0 < chunk_rows) ? (BT - tok0) : chunk_rows;
                        if (fast_out_fp8 && (c_len & 15) == 0) {
                            rc = launch_lt_matmul(
                                ctx, c.vocab_size, c_len, c.d_z,
                                w_out_p.fp8, c.d_z, CUBLAS_OP_T,
                                ctx->fp8_a + (size_t)tok0 * c.d_z, c.d_z, CUBLAS_OP_N,
                                ctx->logits_tmp, c.vocab_size,
                                CUDA_R_8F_E4M3, CUDA_R_16BF,
                                w_out_p.fp8_scale, ctx->fp8_scale_a,
                                OSAI_QUARTZ_V7_PREC_FP8
                            );
                            if (rc != 0) return rc;
                        } else {
                            if ((rc = linear_fwd_prequant(
                                    ctx, c_len, c.vocab_size, c.d_z,
                                    ctx->out_h_tmp + (size_t)tok0 * c.d_z, w_out_p,
                                    nullptr, ctx->logits_tmp, prec, false)) != 0) return rc;
                        }
                        k_ce_fwd_tick<<<c_len, 256, 0, ctx->stream>>>(
                            c_len, c.vocab_size, ctx->logits_tmp, ctx->params[OQV7_PARAM_B_OUT].f32,
                            ctx->d_targets + tok0, ctx->tk_ce + k_bt + tok0,
                            ctx->tk_lse_out + k_bt + tok0, ctx->tk_pred + k_bt + tok0,
                            ctx->tk_ce_max_err + k_bt + tok0
                        );
                    }
                }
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
            d_sp, ctx->d_ctrl_beta_tick,
            ctx->d_targets,
            ctx->tk_hazard, ctx->tk_effort, ctx->tk_settle, ctx->tk_ce, ctx->tk_pred,
            ctx->tk_survival, ctx->tk_p_pop, ctx->tk_p_ce,
            ctx->tk_d_effort_loss, ctx->tk_d_h, ctx->d_metrics
        );
    }
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int backward_impl(OsaiQuartzV7Ctx* ctx, int B, int T, float loss_scale_override, const OsaiQuartzV7StepParams* d_sp) {
    if (!ctx || B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -1;
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int BT = B * T;
    const int prec = c.precision;
    const int n_chunks = T / c.landmark_stride;
    const size_t land_bc = (size_t)B * (size_t)n_chunks;
    const int halt_k0 = (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind;
    int rc = 0;

    float loss_scale = loss_scale_override;
    if (!d_sp && loss_scale <= 0.0f) {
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
    const size_t ltm_k_elems = (size_t)c.h_lt * (size_t)c.ltm_grid * 32u;
    const size_t ltm_v_elems = (size_t)ctx->ltm_rows * 32u;
    const bool use_ltm_k_part = (ctx->ltm_key_parts == kLtmKeyParts && ctx->d_ltm_k1_parts != nullptr &&
                                 ctx->d_ltm_k2_parts != nullptr && ctx->d_pk_h == 32 &&
                                 (ctx->d_v_lt == 32 || ctx->d_v_lt == 64) &&
                                 is_aligned(ctx->params[OQV7_PARAM_LTM_VMEM].grad, 8u));
    const bool use_ltm_v_part = (use_ltm_k_part && ctx->ltm_val_parts == kLtmValParts &&
                                 ctx->d_ltm_v_parts != nullptr && ctx->d_v_lt == 32);
    if (use_ltm_k_part) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_k1_parts, 0, (size_t)ctx->ltm_key_parts * ltm_k_elems * sizeof(float), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_k2_parts, 0, (size_t)ctx->ltm_key_parts * ltm_k_elems * sizeof(float), ctx->stream));
    }
    if (use_ltm_v_part) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_v_parts, 0, (size_t)ctx->ltm_val_parts * ltm_v_elems * sizeof(float), ctx->stream));
    }

    const ParamTensor& w_out_p = c.tie_embed ? ctx->params[OQV7_PARAM_EMBED] : ctx->params[OQV7_PARAM_W_OUT];
    float* dw_out_f32 = w_out_p.grad;
    const bool fast_d256 = ctx->use_fused_d256;
    const int ce_chunk = ctx->logits_cap_rows;
    const bool use_out_fp8 = (prec == OSAI_QUARTZ_V7_PREC_FP8 && w_out_p.is_linear_weight && w_out_p.fp8 && w_out_p.fp8_t &&
                              (c.vocab_size & 15) == 0 && (c.d_z & 15) == 0 &&
                              (BT & 15) == 0 && (ce_chunk & 15) == 0 &&
                              can_use_fp8(ctx, std::min(BT, ce_chunk), c.vocab_size, c.d_z,
                                          ctx->logits_tmp, ctx->out_h_tmp, prec));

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
            if (fast_d256 && is_aligned(ctx->params[OQV7_PARAM_OUT_GAIN].f32, 16u) &&
                is_aligned(ctx->params[OQV7_PARAM_W_POP].f32, 16u)) {
                k_fire_hazard_and_gain_fwd_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                    BT, c.d_phase, k, c.k_ref_phase,
                    0, (k + 1 == c.k_max) ? 1 : 0, 1,
                    z_out_hat_k, ctx->tk_settle + k_bt,
                    ctx->params[OQV7_PARAM_W_POP].f32,
                    ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                    ctx->params[OQV7_PARAM_B_POP].f32,
                    ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                    ctx->out_h_tmp, nullptr
                );
            } else {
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
            }

            /* L2-Chunked OutHead Backward (recomputes logits_chunk in L2, ZERO 134 MB HBM thrash!). */
            const bool fast_ce_fp8 = use_out_fp8 &&
                                     is_aligned(ctx->logits_tmp, 16u) &&
                                     is_aligned(ctx->params[OQV7_PARAM_B_OUT].f32, 16u);
            if (fast_ce_fp8) {
                const size_t n_oh = (size_t)BT * c.d_z;
                k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, nullptr);
                k_amax_bf16_single<<<grid_1d(n_oh), 256, 0, ctx->stream>>>(ctx->out_h_tmp, n_oh, ctx->fp8_amax_a);
                k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                    ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a, nullptr, nullptr, nullptr
                );
                k_quant_and_transpose_bf16_to_fp8<<<grid_transpose(BT, c.d_z), 128, 0, ctx->stream>>>(
                    ctx->out_h_tmp, ctx->fp8_a, ctx->fp8_a_tr, BT, c.d_z, ctx->fp8_inv_a
                );
                k_ce_bwd_scale_from_err<<<1, 256, 0, ctx->stream>>>(
                    BT, loss_scale, d_sp, ctx->d_targets, ctx->tk_p_ce + k_bt,
                    ctx->tk_ce_max_err + k_bt,
                    ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
                );
                const bool use_fused_oh_b = (c.d_z == 256 && (c.vocab_size & 63) == 0 && (BT & 63) == 0 &&
                                             BT >= 64 && ctx->ce_bwd_chunk >= 64 && ((ctx->ce_bwd_chunk & 63) == 0) &&
                                             is_aligned(ctx->fp8_a, 16u) && is_aligned(w_out_p.fp8, 16u) &&
                                             is_aligned(w_out_p.fp8_t, 16u) && is_aligned(ctx->fp8_b_tr, 16u));
                if (use_fused_oh_b) {
                    const int ch_b = ctx->ce_bwd_chunk;
                    const int n_vt = c.vocab_size >> 6;
                    const int vt_per_cta = (n_vt >= 16) ? 8 : n_vt;
                    const int gy_dl = (n_vt + vt_per_cta - 1) / vt_per_cta;
                    for (int tok0 = 0; tok0 < BT; tok0 += ch_b) {
                        const int c_len = (BT - tok0 < ch_b) ? (BT - tok0) : ch_b;
                        dim3 g_dl((unsigned int)((c_len + 63) / 64), (unsigned int)gy_dl);
                        qv7_oh::k_qv7_outhead_bwd_dL_tr_fp8<<<g_dl, 128, 0, ctx->stream>>>(
                            c_len, c.vocab_size, vt_per_cta, loss_scale, d_sp,
                            ctx->fp8_a + (size_t)tok0 * 256u, ctx->fp8_scale_a,
                            w_out_p.fp8, w_out_p.fp8_scale,
                            ctx->params[OQV7_PARAM_B_OUT].f32,
                            ctx->d_targets + tok0, ctx->tk_lse_out + k_bt + tok0,
                            ctx->tk_p_ce + k_bt + tok0, ctx->fp8_inv_b,
                            ctx->fp8_b, ctx->fp8_b_tr,
                            ctx->params[OQV7_PARAM_B_OUT].grad
                        );
                        if ((rc = launch_lt_matmul(
                                ctx, 256, c_len, c.vocab_size,
                                w_out_p.fp8_t, c.vocab_size, CUBLAS_OP_T,
                                ctx->fp8_b, c.vocab_size, CUBLAS_OP_N,
                                ctx->d_out_h_tmp + (size_t)tok0 * 256u, 256,
                                CUDA_R_8F_E4M3, CUDA_R_16BF,
                                w_out_p.fp8_scale, ctx->fp8_scale_b,
                                OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                        int rc_dw = launch_lt_matmul(
                            ctx, 256, c.vocab_size, c_len,
                            ctx->fp8_a_tr + tok0, BT, CUBLAS_OP_T,
                            ctx->fp8_b_tr, c_len, CUBLAS_OP_N,
                            dw_out_f32, 256,
                            CUDA_R_8F_E4M3, CUDA_R_32F,
                            ctx->fp8_scale_a, ctx->fp8_scale_b,
                            OSAI_QUARTZ_V7_PREC_FP8 + 10, true
                        );
                        if (rc_dw > 0) return rc_dw;
                        if (rc_dw == -42) {
                            if ((rc = launch_lt_matmul(
                                    ctx, 256, c.vocab_size, c_len,
                                    ctx->fp8_a_tr + tok0, BT, CUBLAS_OP_T,
                                    ctx->fp8_b_tr, c_len, CUBLAS_OP_N,
                                    ctx->lin_tmp_bf16, 256,
                                    CUDA_R_8F_E4M3, CUDA_R_16BF,
                                    ctx->fp8_scale_a, ctx->fp8_scale_b,
                                    OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                            const size_t dw_n = (size_t)c.vocab_size * 256u;
                            const size_t dw_t = is_aligned(dw_out_f32, 16u) ? ((dw_n >> 2) + 3u) : dw_n;
                            k_accum_bf16_to_f32<<<(int)((dw_t + 255u) / 256u), 256, 0, ctx->stream>>>(
                                dw_out_f32, ctx->lin_tmp_bf16, dw_n
                            );
                        }
                    }
                } else {
                    for (int tok0 = 0; tok0 < BT; tok0 += ce_chunk) {
                        const int c_len = (BT - tok0 < ce_chunk) ? (BT - tok0) : ce_chunk;
                        if ((rc = launch_lt_matmul(
                                ctx, c.vocab_size, c_len, c.d_z,
                                w_out_p.fp8, c.d_z, CUBLAS_OP_T,
                                ctx->fp8_a + (size_t)tok0 * c.d_z, c.d_z, CUBLAS_OP_N,
                                ctx->logits_tmp, c.vocab_size,
                                CUDA_R_8F_E4M3, CUDA_R_16BF,
                                w_out_p.fp8_scale, ctx->fp8_scale_a,
                                OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                        const int gx_ce = (c.vocab_size + 31) >> 5;
                        int gy_ce = (c_len + 63) >> 6;
                        if (gy_ce > 16) gy_ce = 16;
                        if (gy_ce < 1) gy_ce = 1;
                        dim3 g_ce((unsigned int)gx_ce, (unsigned int)gy_ce);
                        k_ce_bwd_to_fp8_and_tr<<<g_ce, 128, 0, ctx->stream>>>(
                            c_len, c.vocab_size, loss_scale, d_sp,
                            ctx->logits_tmp, ctx->params[OQV7_PARAM_B_OUT].f32,
                            ctx->d_targets + tok0, ctx->tk_lse_out + k_bt + tok0,
                            ctx->tk_p_ce + k_bt + tok0,
                            ctx->fp8_inv_b, ctx->fp8_b, ctx->fp8_b_tr,
                            ctx->params[OQV7_PARAM_B_OUT].grad
                        );
                        if ((rc = launch_lt_matmul(
                                ctx, c.d_z, c_len, c.vocab_size,
                                w_out_p.fp8_t, c.vocab_size, CUBLAS_OP_T,
                                ctx->fp8_b, c.vocab_size, CUBLAS_OP_N,
                                ctx->d_out_h_tmp + (size_t)tok0 * c.d_z, c.d_z,
                                CUDA_R_8F_E4M3, CUDA_R_16BF,
                                w_out_p.fp8_scale, ctx->fp8_scale_b,
                                OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                        int rc_dw = launch_lt_matmul(
                            ctx, c.d_z, c.vocab_size, c_len,
                            ctx->fp8_a_tr + tok0, BT, CUBLAS_OP_T,
                            ctx->fp8_b_tr, c_len, CUBLAS_OP_N,
                            dw_out_f32, c.d_z,
                            CUDA_R_8F_E4M3, CUDA_R_32F,
                            ctx->fp8_scale_a, ctx->fp8_scale_b,
                            OSAI_QUARTZ_V7_PREC_FP8 + 10, true
                        );
                        if (rc_dw > 0) return rc_dw;
                        if (rc_dw == -42) {
                            if ((rc = launch_lt_matmul(
                                    ctx, c.d_z, c.vocab_size, c_len,
                                    ctx->fp8_a_tr + tok0, BT, CUBLAS_OP_T,
                                    ctx->fp8_b_tr, c_len, CUBLAS_OP_N,
                                    ctx->lin_tmp_bf16, c.d_z,
                                    CUDA_R_8F_E4M3, CUDA_R_16BF,
                                    ctx->fp8_scale_a, ctx->fp8_scale_b,
                                    OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                            const size_t dw_n = (size_t)c.vocab_size * c.d_z;
                            const size_t dw_t = is_aligned(dw_out_f32, 16u) ? ((dw_n >> 2) + 3u) : dw_n;
                            k_accum_bf16_to_f32<<<(int)((dw_t + 255u) / 256u), 256, 0, ctx->stream>>>(
                                dw_out_f32, ctx->lin_tmp_bf16, dw_n
                            );
                        }
                    }
                }
            } else {
                for (int tok0 = 0; tok0 < BT; tok0 += ce_chunk) {
                    const int c_len = (BT - tok0 < ce_chunk) ? (BT - tok0) : ce_chunk;
                    if ((rc = linear_fwd_prequant(
                            ctx, c_len, c.vocab_size, c.d_z,
                            ctx->out_h_tmp + (size_t)tok0 * c.d_z, w_out_p,
                            nullptr, ctx->logits_tmp, prec, false)) != 0) return rc;
                    k_ce_bwd_inplace<<<c_len, 256, 0, ctx->stream>>>(
                        c_len, c.vocab_size, loss_scale, d_sp,
                        ctx->logits_tmp, ctx->params[OQV7_PARAM_B_OUT].f32,
                        ctx->d_targets + tok0, ctx->tk_lse_out + k_bt + tok0,
                        ctx->tk_p_ce + k_bt + tok0,
                        ctx->logits_tmp, nullptr
                    );
                    k_col_sum_bf16_to_f32<<<grid_col_sum(c_len, c.vocab_size), 256, 0, ctx->stream>>>(
                        ctx->logits_tmp, ctx->params[OQV7_PARAM_B_OUT].grad, c_len, c.vocab_size
                    );
                    if ((rc = linear_bwd_dw_dx_prequant(
                            ctx, c_len, c.vocab_size, c.d_z,
                            ctx->logits_tmp, ctx->out_h_tmp + (size_t)tok0 * c.d_z, w_out_p,
                            dw_out_f32, nullptr, ctx->d_out_h_tmp + (size_t)tok0 * c.d_z, 0, prec,
                            nullptr, nullptr, false, false)) != 0) return rc;
                }
            }

            const int can_pop = (k + 1 < c.k_max) ? 1 : 0;
            if (can_pop) {
                k_scale_slice_f32<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
                    ctx->tk_d_h + k_bt, ctx->d_h_scaled_tmp, loss_scale, d_sp, BT
                );
            }
            if (fast_d256 && is_aligned(ctx->params[OQV7_PARAM_OUT_GAIN].f32, 16u) &&
                is_aligned(ctx->params[OQV7_PARAM_W_POP].f32, 16u)) {
                const int sm = get_sm_count();
                const int og_grid = ((BT + 7) / 8 < sm * 4) ? ((BT + 7) / 8) : (sm * 4);
                k_out_gain_and_fire_bwd_d256<<<og_grid < 1 ? 1 : og_grid, 256, 0, ctx->stream>>>(
                    BT, c.d_phase, k, c.k_ref_phase, can_pop,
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
            }
        } else {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_settle_tmp, 0, (size_t)BT * sizeof(float), ctx->stream));
            if (need_z_out_hat) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_out_hat_tmp, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
            }
        }

        if (write_t2) {
            if ((rc = finalize_tape_grads_accum(
                    ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                    ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                    ctx->d_land_k_f32, ctx->d_land_v_f32,
                    ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                    ctx->d_tape_k_bf16, ctx->d_tape_v_bf16)) != 0) return rc;
            const bool reuse_z2t = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                    ctx->params[OQV7_PARAM_W_K2].is_linear_weight &&
                                    ctx->params[OQV7_PARAM_W_V2].is_linear_weight);
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_k, c.d_z, ctx->d_tape_k_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_K2],
                    ctx->params[OQV7_PARAM_W_K2].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                    nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_v, c.d_z, ctx->d_tape_v_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_V2],
                    ctx->params[OQV7_PARAM_W_V2].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                    reuse_z2t ? ctx->fp8_a_tr : nullptr, reuse_z2t ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
            if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
            }
        }
        if (write_t1) {
            if ((rc = finalize_tape_grads_accum(
                    ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                    ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                    ctx->d_land_k_f32, ctx->d_land_v_f32,
                    ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                    ctx->d_tape_k_bf16, ctx->d_tape_v_bf16)) != 0) return rc;
            const bool reuse_z1t = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                    ctx->params[OQV7_PARAM_W_K1].is_linear_weight &&
                                    ctx->params[OQV7_PARAM_W_V1].is_linear_weight);
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_k, c.d_z, ctx->d_tape_k_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_K1],
                    ctx->params[OQV7_PARAM_W_K1].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                    nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_v, c.d_z, ctx->d_tape_v_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_V1],
                    ctx->params[OQV7_PARAM_W_V1].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                    reuse_z1t ? ctx->fp8_a_tr : nullptr, reuse_z1t ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
            if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
            }
        }
        const __nv_bfloat16* z_in_k = (k == 0) ? ctx->z0_bf16 : (ctx->tk_z_next + (size_t)(k - 1) * BT * c.d_z);
        __nv_bfloat16* z_mem_k = ctx->tk_z_mem + k_bt_z;
        if (fast_d256) {
            k_ode_softcap_bwd_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                BT, c.settle_eps, need_z_out_hat ? 1 : 0,
                z_in_k, z_mem_k, nullptr, nullptr, nullptr,
                ctx->tk_dz_norm + k_bt, ctx->tk_z_norm + k_bt, ctx->tk_settle + k_bt,
                ctx->d_z_carry, ctx->d_settle_tmp,
                ctx->tk_z_next + k_bt_z, ctx->tk_inv_rms_out + k_bt, ctx->d_z_out_hat_tmp,
                ctx->d_cand_pre_tmp, ctx->d_gate_pre_tmp, ctx->d_z_mem_tmp, ctx->d_z_in_tmp,
                ctx->tk_cand_pre + k_bt_z, ctx->tk_gate_pre + k_bt_z
            );
        } else {
            if (need_z_out_hat) {
                k_rms_norm_bwd_accum<<<BT, 256, 0, ctx->stream>>>(
                    ctx->tk_z_next + k_bt_z, ctx->tk_inv_rms_out + k_bt,
                    ctx->d_z_out_hat_tmp, ctx->d_z_carry, BT, c.d_z, c.d_z
                );
            }
            k_ode_softcap_bwd<<<BT, 256, 0, ctx->stream>>>(
                BT, c.d_z, c.settle_eps,
                z_in_k, z_mem_k, ctx->tk_cand + k_bt_z, ctx->tk_gate + k_bt_z, ctx->tk_dz + k_bt_z,
                ctx->tk_dz_norm + k_bt, ctx->tk_z_norm + k_bt, ctx->tk_settle + k_bt,
                ctx->d_z_carry, ctx->d_settle_tmp,
                ctx->d_cand_pre_tmp, ctx->d_gate_pre_tmp, ctx->d_z_mem_tmp, ctx->d_z_in_tmp
            );
        }

        __nv_bfloat16* inp_k = ctx->tk_inp_pad + k_bt_inp;
        __nv_bfloat16* sh_gu_pre_k = (c.d_shared > 0) ? (ctx->tk_sh_gu_pre + k_bt_sh) : nullptr;
        const bool do_packed_gsh_b = (ctx->use_packed_gsh && prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                      can_use_fp8(ctx, BT, 512, ctx->d_inp_pad, ctx->gsh_tmp_bf16, inp_k, prec));
        if (do_packed_gsh_b) {
            /* Run shared MLP tail first, then 1 packed [512, d_inp_pad] GEMM for W_g + W_sh1 (beta=0 to d_inp_pad_tmp)! */
            const int sm_sh = get_sm_count();
            const int sh_g = std::min((BT + 7) / 8, sm_sh * 4);
            k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, nullptr);
            k_swiglu_fwd_amax<<<sh_g < 1 ? 1 : sh_g, 256, 0, ctx->stream>>>(
                BT, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp, ctx->fp8_amax_a
            );
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_z, c.d_shared,
                    ctx->d_cand_pre_tmp, ctx->sh_h_tmp, ctx->params[OQV7_PARAM_W_SH2],
                    ctx->params[OQV7_PARAM_W_SH2].grad, ctx->params[OQV7_PARAM_B_SH2].grad,
                    ctx->d_sh_h_tmp, 0, prec, nullptr, nullptr, false, false, true)) != 0) return rc;
            const int sm = get_sm_count();
            const int pk_grid = ((BT + 7) / 8 < sm * 4) ? ((BT + 7) / 8) : (sm * 4);
            k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_amax_b);
            if (c.d_shared == 128 && is_aligned(sh_gu_pre_k, 16u) && is_aligned(ctx->d_sh_h_tmp, 16u) &&
                is_aligned(ctx->d_sh_gu_pre_tmp, 16u)) {
                k_swiglu_bwd_amax_dgsh_d256<<<pk_grid < 1 ? 1 : pk_grid, 256, 0, ctx->stream>>>(
                    BT, ctx->d_inp_pad, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp,
                    inp_k, ctx->d_gate_pre_tmp,
                    ctx->params[OQV7_PARAM_B_G].grad, ctx->params[OQV7_PARAM_B_SH1].grad,
                    ctx->fp8_amax_a, ctx->fp8_amax_b
                );
            } else {
                k_swiglu_bwd<<<grid_swiglu(BT, c.d_shared, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp), 256, 0, ctx->stream>>>(
                    BT, c.d_shared, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp
                );
                k_amax_dgsh_bwd_only<<<pk_grid < 1 ? 1 : pk_grid, 256, 0, ctx->stream>>>(
                    BT, ctx->d_inp_pad, inp_k, ctx->d_gate_pre_tmp, ctx->d_sh_gu_pre_tmp,
                    ctx->params[OQV7_PARAM_B_G].grad, ctx->params[OQV7_PARAM_B_SH1].grad,
                    ctx->fp8_amax_a, ctx->fp8_amax_b
                );
            }
            k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a,
                ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
            );
            k_quant_transpose_bf16_to_fp8<<<grid_transpose(BT, ctx->d_inp_pad), 128, 0, ctx->stream>>>(
                inp_k, ctx->fp8_a_tr, BT, ctx->d_inp_pad, ctx->fp8_inv_a
            );
            k_quant_tr_concat256_bwd<false><<<grid_transpose(BT, 512), 128, 0, ctx->stream>>>(
                BT, T, 512, ctx->d_gate_pre_tmp, ctx->d_sh_gu_pre_tmp, nullptr,
                nullptr, ctx->fp8_inv_b, ctx->fp8_b, ctx->fp8_b_tr
            );
            rc = launch_lt_matmul(
                ctx, ctx->d_inp_pad, 512, BT,
                ctx->fp8_a_tr, BT, CUBLAS_OP_T,
                ctx->fp8_b_tr, BT, CUBLAS_OP_N,
                ctx->dw_gsh_tmp_f32, ctx->d_inp_pad,
                CUDA_R_8F_E4M3, CUDA_R_32F,
                ctx->fp8_scale_a, ctx->fp8_scale_b,
                OSAI_QUARTZ_V7_PREC_FP8 + 10, false
            );
            if (rc == -42) {
                if ((rc = launch_lt_matmul(
                        ctx, ctx->d_inp_pad, 512, BT,
                        ctx->fp8_a_tr, BT, CUBLAS_OP_T,
                        ctx->fp8_b_tr, BT, CUBLAS_OP_N,
                        ctx->lin_tmp_bf16, ctx->d_inp_pad,
                        CUDA_R_8F_E4M3, CUDA_R_16BF,
                        ctx->fp8_scale_a, ctx->fp8_scale_b,
                        OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                const size_t n0 = (size_t)256 * ctx->d_inp_pad;
                k_accum_bf16_to_f32<<<(int)(((n0 >> 2) + 258u) / 256u), 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_G].grad, ctx->lin_tmp_bf16, n0);
                k_accum_bf16_to_f32<<<(int)(((n0 >> 2) + 258u) / 256u), 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_SH1].grad, ctx->lin_tmp_bf16 + n0, n0);
            } else if (rc > 0) return rc;
            else {
                const size_t n0 = (size_t)256 * ctx->d_inp_pad;
                const size_t nt = ((n0 & 3u) == 0u) ? ((n0 * 2) >> 2) : (n0 * 2);
                k_split_accum_dw_parts_f32<<<(int)((nt + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->dw_gsh_tmp_f32, ctx->params[OQV7_PARAM_W_G].grad, n0, ctx->params[OQV7_PARAM_W_SH1].grad, n0, nullptr, 0
                );
            }
            if ((rc = launch_lt_matmul(
                    ctx, ctx->d_inp_pad, BT, 512,
                    ctx->w_gsh_fp8_t, 512, CUBLAS_OP_T,
                    ctx->fp8_b, 512, CUBLAS_OP_N,
                    ctx->d_inp_pad_tmp, ctx->d_inp_pad,
                    CUDA_R_8F_E4M3, CUDA_R_16BF,
                    ctx->w_gsh_scale, ctx->fp8_scale_b,
                    OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
            if ((rc = moe_bwd_tick(ctx, k, BT, inp_k, sh_gu_pre_k, ctx->d_cand_pre_tmp, ctx->d_inp_pad_tmp, prec,
                                   nullptr, nullptr, true, true)) != 0) return rc;
        } else {
            const bool cache_inp_tr = (prec == OSAI_QUARTZ_V7_PREC_FP8 && c.d_shared > 0 &&
                                       ctx->params[OQV7_PARAM_W_G].is_linear_weight &&
                                       ctx->params[OQV7_PARAM_W_SH1].is_linear_weight &&
                                       can_use_fp8(ctx, BT, c.d_z, ctx->d_inp_pad, ctx->d_gate_pre_tmp, inp_k, prec));
            if (cache_inp_tr) {
                quant_act_transpose_into(ctx, inp_k, BT, ctx->d_inp_pad,
                                         ctx->act_fp8_inp_tr, ctx->act_amax_inp, ctx->act_scale_inp, ctx->act_inv_inp);
            }
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_z, ctx->d_inp_pad,
                    ctx->d_gate_pre_tmp, inp_k, ctx->params[OQV7_PARAM_W_G],
                    ctx->params[OQV7_PARAM_W_G].grad, ctx->params[OQV7_PARAM_B_G].grad,
                    ctx->d_inp_pad_tmp, 0, prec,
                    cache_inp_tr ? ctx->act_fp8_inp_tr : nullptr,
                    cache_inp_tr ? ctx->act_scale_inp : nullptr, false)) != 0) return rc;

            if ((rc = moe_bwd_tick(ctx, k, BT, inp_k, sh_gu_pre_k, ctx->d_cand_pre_tmp, ctx->d_inp_pad_tmp, prec,
                                   cache_inp_tr ? ctx->act_fp8_inp_tr : nullptr,
                                   cache_inp_tr ? ctx->act_scale_inp : nullptr, false, true)) != 0) return rc;
        }

        if (!fast_d256) {
            k_rms_norm_bwd_accum<<<BT, 256, 0, ctx->stream>>>(
                z_mem_k, ctx->tk_inv_rms_zmem + k_bt,
                ctx->d_inp_pad_tmp, ctx->d_z_mem_tmp, BT, c.d_z, ctx->d_inp_pad
            );
        }

        k_scale_slice_f32<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
            ctx->tk_d_effort_loss + k_bt, ctx->d_effort_scaled_tmp, loss_scale, d_sp, BT
        );
        __nv_bfloat16* z_hat_k = ctx->tk_z_hat + k_bt_z;
        if (fast_d256) {
            const int sm = get_sm_count();
            const int ma_grid = ((BT + 7) / 8 < sm * 4) ? ((BT + 7) / 8) : (sm * 4);
            k_mem_assim_bwd_d256<<<ma_grid < 1 ? 1 : ma_grid, 256, 0, ctx->stream>>>(
                BT, c.d_phase, k, c.k_ref_phase,
                ctx->d_z_mem_tmp, z_hat_k,
                ctx->tk_ep_proj + k_bt_z, ctx->tk_lt_proj + k_bt_z, nullptr,
                ctx->tk_effort + k_bt, ctx->d_effort_scaled_tmp, ctx->params[OQV7_PARAM_W_E].f32,
                ctx->d_z_in_tmp, ctx->d_g_mem_pre_tmp, ctx->d_ep_proj_tmp, ctx->d_lt_proj_tmp,
                nullptr, ctx->params[OQV7_PARAM_W_E].grad, ctx->params[OQV7_PARAM_B_E].grad,
                z_mem_k, ctx->tk_inv_rms_zmem + k_bt, ctx->d_inp_pad_tmp, ctx->d_inp_pad,
                ctx->tk_g_mem_pre + k_bt_z, ctx->d_eff_logit_tmp
            );
        } else {
            k_mem_assim_bwd<<<BT, 256, 0, ctx->stream>>>(
                BT, c.d_z, c.d_phase, k, c.k_ref_phase,
                ctx->d_z_mem_tmp, z_hat_k,
                ctx->tk_ep_proj + k_bt_z, ctx->tk_lt_proj + k_bt_z, ctx->tk_g_mem + k_bt_z,
                ctx->tk_effort + k_bt, ctx->d_effort_scaled_tmp, ctx->params[OQV7_PARAM_W_E].f32,
                ctx->d_z_in_tmp, ctx->d_g_mem_pre_tmp, ctx->d_ep_proj_tmp, ctx->d_lt_proj_tmp,
                ctx->d_zhat_tmp, ctx->params[OQV7_PARAM_W_E].grad, ctx->params[OQV7_PARAM_B_E].grad
            );
        }

        __nv_bfloat16* q_in_k = ctx->tk_q_in_pad + k_bt_qin;
        const bool do_packed_q3_b = (ctx->use_packed_q3 && prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                     can_use_fp8(ctx, BT, 768, ctx->d_q_in_pad, ctx->q3_tmp_bf16, q_in_k, prec));
        const bool cache_qin_tr = (!do_packed_q3_b && prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                   ctx->params[OQV7_PARAM_W_GMEM].is_linear_weight &&
                                   ctx->params[OQV7_PARAM_W_QLT].is_linear_weight &&
                                   ctx->params[OQV7_PARAM_W_QEP].is_linear_weight &&
                                   can_use_fp8(ctx, BT, c.d_z, ctx->d_q_in_pad, ctx->d_g_mem_pre_tmp, q_in_k, prec));
        if (!do_packed_q3_b) {
            if (cache_qin_tr) {
                quant_act_transpose_into(ctx, q_in_k, BT, ctx->d_q_in_pad,
                                         ctx->act_fp8_qin_tr, ctx->act_amax_qin, ctx->act_scale_qin, ctx->act_inv_qin);
            }
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_z, ctx->d_q_in_pad,
                    ctx->d_g_mem_pre_tmp, q_in_k, ctx->params[OQV7_PARAM_W_GMEM],
                    ctx->params[OQV7_PARAM_W_GMEM].grad, ctx->params[OQV7_PARAM_B_GMEM].grad,
                    ctx->d_q_in_pad_tmp, 0, prec,
                    cache_qin_tr ? ctx->act_fp8_qin_tr : nullptr,
                    cache_qin_tr ? ctx->act_scale_qin : nullptr, false)) != 0) return rc;
        }

        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_z, c.d_lt,
                ctx->d_lt_proj_tmp, ctx->tk_r_lt_raw + k_bt_lt, ctx->params[OQV7_PARAM_W_LT_OUT],
                ctx->params[OQV7_PARAM_W_LT_OUT].grad, nullptr,
                ctx->d_rlt_raw_tmp, 0, prec)) != 0) return rc;
        if (use_ltm_k_part) {
            if (use_ltm_v_part) {
                constexpr int kLtmTokCtaV = 32;
                dim3 g_lt((unsigned int)((BT + kLtmTokCtaV - 1) / kLtmTokCtaV), (unsigned int)c.h_lt);
                qv7_ltm::k_ltm_sparse_bwd_coalesced_dp32<32, kLtmTokCtaV, kLtmKeyParts - 1, kLtmValParts - 1, 32, 64, true><<<g_lt, 256, 0, ctx->stream>>>(
                    BT, c.h_lt, c.ltm_grid, c.ltm_top_m,
                    ctx->tk_q_lt + k_bt_k,
                    ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16,
                    ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                    ctx->tk_ltm_slot + k_bt_hm, ctx->tk_ltm_i + k_bt_hm,
                    ctx->tk_ltm_j + k_bt_hm, ctx->tk_ltm_w + k_bt_hm,
                    ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                    ctx->d_ltm_k1_parts, ctx->d_ltm_k2_parts, ctx->d_ltm_v_parts,
                    ctx->ltm_row_touched
                );
            } else if (ctx->d_v_lt == 64) {
                constexpr int kLtmTokCta = 64;
                dim3 g_lt((unsigned int)((BT + kLtmTokCta - 1) / kLtmTokCta), (unsigned int)c.h_lt);
                qv7_ltm::k_ltm_sparse_bwd_coalesced_dp32<64, kLtmTokCta, kLtmKeyParts - 1, 0, 32, 32, false><<<g_lt, 256, 0, ctx->stream>>>(
                    BT, c.h_lt, c.ltm_grid, c.ltm_top_m,
                    ctx->tk_q_lt + k_bt_k,
                    ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16,
                    ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                    ctx->tk_ltm_slot + k_bt_hm, ctx->tk_ltm_i + k_bt_hm,
                    ctx->tk_ltm_j + k_bt_hm, ctx->tk_ltm_w + k_bt_hm,
                    ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                    ctx->d_ltm_k1_parts, ctx->d_ltm_k2_parts, ctx->params[OQV7_PARAM_LTM_VMEM].grad,
                    ctx->ltm_row_touched
                );
            } else {
                constexpr int kLtmTokCta = 64;
                dim3 g_lt((unsigned int)((BT + kLtmTokCta - 1) / kLtmTokCta), (unsigned int)c.h_lt);
                qv7_ltm::k_ltm_sparse_bwd_coalesced_dp32<32, kLtmTokCta, kLtmKeyParts - 1, 0, 32, 32, false><<<g_lt, 256, 0, ctx->stream>>>(
                    BT, c.h_lt, c.ltm_grid, c.ltm_top_m,
                    ctx->tk_q_lt + k_bt_k,
                    ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16,
                    ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                    ctx->tk_ltm_slot + k_bt_hm, ctx->tk_ltm_i + k_bt_hm,
                    ctx->tk_ltm_j + k_bt_hm, ctx->tk_ltm_w + k_bt_hm,
                    ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                    ctx->d_ltm_k1_parts, ctx->d_ltm_k2_parts, ctx->params[OQV7_PARAM_LTM_VMEM].grad,
                    ctx->ltm_row_touched
                );
            }
        } else {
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
        }
        if (!do_packed_q3_b) {
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_k, ctx->d_q_in_pad,
                    ctx->d_qlt_tmp, q_in_k, ctx->params[OQV7_PARAM_W_QLT],
                    ctx->params[OQV7_PARAM_W_QLT].grad, nullptr, ctx->d_q_in_pad_tmp, 1, prec,
                    cache_qin_tr ? ctx->act_fp8_qin_tr : nullptr,
                    cache_qin_tr ? ctx->act_scale_qin : nullptr, false)) != 0) return rc;
        }

        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_z, c.d_v,
                ctx->d_ep_proj_tmp, ctx->tk_r_ep + k_bt_v, ctx->params[OQV7_PARAM_W_EP_OUT],
                ctx->params[OQV7_PARAM_W_EP_OUT].grad, nullptr,
                ctx->d_rep_tmp, 0, prec, nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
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
        if (do_packed_q3_b) {
            const int sm = get_sm_count();
            const int pk_grid = ((BT + 7) / 8 < sm * 4) ? ((BT + 7) / 8) : (sm * 4);
            k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_amax_b);
            k_amax_dq3_rope_bwd_d256<<<pk_grid < 1 ? 1 : pk_grid, 256, 0, ctx->stream>>>(
                BT, T, ctx->d_q_in_pad, q_in_k, ctx->d_qep_tmp, ctx->d_qlt_tmp, ctx->d_g_mem_pre_tmp,
                ctx->rope_inv_freq, ctx->params[OQV7_PARAM_B_GMEM].grad,
                ctx->fp8_amax_a, ctx->fp8_amax_b
            );
            k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(
                ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a,
                ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
            );
            k_quant_transpose_bf16_to_fp8<<<grid_transpose(BT, ctx->d_q_in_pad), 128, 0, ctx->stream>>>(
                q_in_k, ctx->fp8_a_tr, BT, ctx->d_q_in_pad, ctx->fp8_inv_a
            );
            k_quant_tr_concat256_bwd<true><<<grid_transpose(BT, 768), 128, 0, ctx->stream>>>(
                BT, T, 768, ctx->d_qep_tmp, ctx->d_qlt_tmp, ctx->d_g_mem_pre_tmp,
                ctx->rope_inv_freq, ctx->fp8_inv_b, ctx->fp8_b, ctx->fp8_b_tr
            );
            rc = launch_lt_matmul(
                ctx, ctx->d_q_in_pad, 768, BT,
                ctx->fp8_a_tr, BT, CUBLAS_OP_T,
                ctx->fp8_b_tr, BT, CUBLAS_OP_N,
                ctx->dw_q3_tmp_f32, ctx->d_q_in_pad,
                CUDA_R_8F_E4M3, CUDA_R_32F,
                ctx->fp8_scale_a, ctx->fp8_scale_b,
                OSAI_QUARTZ_V7_PREC_FP8 + 10, false
            );
            const size_t n0 = (size_t)256 * ctx->d_q_in_pad;
            if (rc == -42) {
                if ((rc = launch_lt_matmul(
                        ctx, ctx->d_q_in_pad, 768, BT,
                        ctx->fp8_a_tr, BT, CUBLAS_OP_T,
                        ctx->fp8_b_tr, BT, CUBLAS_OP_N,
                        ctx->lin_tmp_bf16, ctx->d_q_in_pad,
                        CUDA_R_8F_E4M3, CUDA_R_16BF,
                        ctx->fp8_scale_a, ctx->fp8_scale_b,
                        OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                const int gb = (int)(((n0 >> 2) + 258u) / 256u);
                k_accum_bf16_to_f32<<<gb, 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_QEP].grad, ctx->lin_tmp_bf16, n0);
                k_accum_bf16_to_f32<<<gb, 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_QLT].grad, ctx->lin_tmp_bf16 + n0, n0);
                k_accum_bf16_to_f32<<<gb, 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_GMEM].grad, ctx->lin_tmp_bf16 + n0 * 2, n0);
            } else if (rc > 0) return rc;
            else {
                const size_t nt = ((n0 & 3u) == 0u) ? ((n0 * 3) >> 2) : (n0 * 3);
                k_split_accum_dw_parts_f32<<<(int)((nt + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->dw_q3_tmp_f32,
                    ctx->params[OQV7_PARAM_W_QEP].grad, n0,
                    ctx->params[OQV7_PARAM_W_QLT].grad, n0,
                    ctx->params[OQV7_PARAM_W_GMEM].grad, n0
                );
            }
            if ((rc = launch_lt_matmul(
                    ctx, ctx->d_q_in_pad, BT, 768,
                    ctx->w_q3_fp8_t, 768, CUBLAS_OP_T,
                    ctx->fp8_b, 768, CUBLAS_OP_N,
                    ctx->d_q_in_pad_tmp, ctx->d_q_in_pad,
                    CUDA_R_8F_E4M3, CUDA_R_16BF,
                    ctx->w_q3_scale, ctx->fp8_scale_b,
                    OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
        } else {
            if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_qep_tmp, 1)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_k, ctx->d_q_in_pad,
                    ctx->d_qep_tmp, q_in_k, ctx->params[OQV7_PARAM_W_QEP],
                    ctx->params[OQV7_PARAM_W_QEP].grad, nullptr, ctx->d_q_in_pad_tmp, 1, prec,
                    cache_qin_tr ? ctx->act_fp8_qin_tr : nullptr,
                    cache_qin_tr ? ctx->act_scale_qin : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        }

        if (fast_d256) {
            k_rms_norm_bwd_accum_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                z_in_k, ctx->tk_inv_rms_z + k_bt,
                ctx->d_q_in_pad_tmp, ctx->d_z_in_tmp, BT, ctx->d_q_in_pad,
                ctx->d_eff_logit_tmp, ctx->params[OQV7_PARAM_W_E].f32
            );
        } else {
            k_add_slice_bf16<<<(int)(((size_t)BT * c.d_z + 255u) / 256u), 256, 0, ctx->stream>>>(
                BT, c.d_z, ctx->d_q_in_pad, c.d_z, ctx->d_zhat_tmp, ctx->d_q_in_pad_tmp
            );
            k_rms_norm_bwd_accum<<<BT, 256, 0, ctx->stream>>>(
                z_in_k, ctx->tk_inv_rms_z + k_bt,
                ctx->d_zhat_tmp, ctx->d_z_in_tmp, BT, c.d_z, c.d_z
            );
        }
        std::swap(ctx->d_z_carry, ctx->d_z_in_tmp);
    }

    if (use_ltm_k_part) {
        const size_t tk = (ltm_k_elems >> 2) + 3u;
        qv7_ltm::k_ltm_reduce_parts_f32<<<(int)((tk + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_ltm_k1_parts, ctx->params[OQV7_PARAM_LTM_K1].grad, ltm_k_elems, ctx->ltm_key_parts
        );
        qv7_ltm::k_ltm_reduce_parts_f32<<<(int)((tk + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_ltm_k2_parts, ctx->params[OQV7_PARAM_LTM_K2].grad, ltm_k_elems, ctx->ltm_key_parts
        );
    }
    if (use_ltm_v_part) {
        const size_t tv = (ltm_v_elems >> 2) + 3u;
        qv7_ltm::k_ltm_reduce_parts_f32<<<(int)((tv + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_ltm_v_parts, ctx->params[OQV7_PARAM_LTM_VMEM].grad, ltm_v_elems, ctx->ltm_val_parts
        );
    }

    if ((rc = finalize_tape_grads_accum(
            ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
            ctx->d_tape_k_f32, ctx->d_tape_v_f32,
            ctx->d_land_k_f32, ctx->d_land_v_f32,
            ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
            ctx->d_tape_k_bf16, ctx->d_tape_v_bf16, false)) != 0) return rc;
    const bool reuse_ut = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                           ctx->params[OQV7_PARAM_W_K0].is_linear_weight &&
                           ctx->params[OQV7_PARAM_W_V0].is_linear_weight &&
                           ctx->params[OQV7_PARAM_W_SEED].is_linear_weight);
    if ((rc = linear_bwd_dw_dx_prequant(
            ctx, BT, c.d_k, c.d_mem, ctx->d_tape_k_bf16, ctx->u_bf16, ctx->params[OQV7_PARAM_W_K0],
            ctx->params[OQV7_PARAM_W_K0].grad, nullptr, ctx->d_u_tmp, 0, prec, nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
    if ((rc = linear_bwd_dw_dx_prequant(
            ctx, BT, c.d_v, c.d_mem, ctx->d_tape_v_bf16, ctx->u_bf16, ctx->params[OQV7_PARAM_W_V0],
            ctx->params[OQV7_PARAM_W_V0].grad, nullptr, ctx->d_u_tmp, 1, prec,
            reuse_ut ? ctx->fp8_a_tr : nullptr, reuse_ut ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
    if ((rc = linear_bwd_dw_dx_prequant(
            ctx, BT, c.d_z, c.d_mem, ctx->d_z_carry, ctx->u_bf16, ctx->params[OQV7_PARAM_W_SEED],
            ctx->params[OQV7_PARAM_W_SEED].grad, nullptr, ctx->d_u_tmp, 1, prec,
            reuse_ut ? ctx->fp8_a_tr : nullptr, reuse_ut ? ctx->fp8_scale_a : nullptr, false)) != 0) return rc;

    k_res_silu_bwd<<<(int)(((size_t)BT * c.d_mem + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->u_pre_bf16, ctx->d_u_tmp, ctx->d_u_pre_tmp, (size_t)BT * c.d_mem
    );
    if ((rc = linear_bwd_dw_dx_prequant(
            ctx, BT, c.d_mem, ctx->d_bind_pad,
            ctx->d_u_pre_tmp, ctx->bind_in_pad_bf16, ctx->params[OQV7_PARAM_W_BIND],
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

/* ============================================================================
 * EXP-0131: Quartz-Native Same-Precision Selective Backprop Implementation
 * (Default mode == OSAI_QUARTZ_V7_SELBWD_NONE never enters these paths!)
 * ============================================================================ */

void selbwd_invalidate_graphs(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return;
    for (int i = 0; i < OsaiQuartzV7Ctx::kMaxSelGraphs; ++i) {
        if (ctx->sel_graph_execs[i]) { cudaGraphExecDestroy(ctx->sel_graph_execs[i]); ctx->sel_graph_execs[i] = nullptr; }
        if (ctx->sel_graphs[i]) { cudaGraphDestroy(ctx->sel_graphs[i]); ctx->sel_graphs[i] = nullptr; }
        ctx->sel_graph_key[i] = 0;
    }
    ctx->sel_graph_B = 0;
    ctx->sel_graph_T = 0;
    ctx->sel_graph_prec = -1;
    ctx->sel_graph_ep_mode = -1;
    ctx->sel_graph_mlp_act = -1;
    ctx->sel_graph_bwd_prec = -1;
    ctx->sel_graph_ep_stride = -1;
}

int selbwd_alloc_ws(OsaiQuartzV7Ctx* ctx) {
    if (ctx->sel_ws.allocated) return 0;
    const OsaiQuartzV7Config& c = ctx->cfg;
    qv7_selbwd::SelWorkspace& w = ctx->sel_ws;
    w.max_bt = ctx->max_bt;
    w.max_b = c.max_batch;
    w.max_t = c.max_seq_len;
    w.k_max = c.k_max;
    w.d_z = c.d_z;
    w.d_k = c.d_k;
    w.d_v = c.d_v;
    w.d_lt = c.d_lt;
    w.d_q_in_pad = ctx->d_q_in_pad;
    w.d_inp_pad = ctx->d_inp_pad;
    w.d_sh_gu = ctx->d_sh_gu;
    w.d_exp = c.d_exp;
    w.d_exp_gu = ctx->d_exp_gu;
    w.n_experts = c.n_experts;
    w.top_k_exp = c.top_k_exp;
    w.h_ep = c.h_ep;
    w.h_lt = c.h_lt;
    w.ltm_top_m = c.ltm_top_m;
    w.land_top_m = c.landmark_top_m;
    w.moe_cap = ctx->moe_cap;

    const size_t bt = (size_t)w.max_bt;
    const size_t kbt = (size_t)w.k_max * bt;
    const size_t mcap = (size_t)w.moe_cap;
    const int kb_exp = (w.d_exp + 31) >> 5;
    cudaStream_t st = ctx->stream;
    int rc = 0;

    if ((rc = w.alloc_buf(w.tok_score, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.tok_hist, qv7_selbwd::kHistBins, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.tok_thr_bin, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.tok_above_cnt, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.tok_write_top, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.tok_write_rem, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.tok_write_alive, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.rem_indices, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_idx, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_w, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.tok_mask, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.tok_w_full, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.d_n_sel, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.d_n_sel_pad, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.d_rng_step, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.d_alive_cnt_tk, (size_t)w.k_max, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.d_fwd_alive_cnt, (size_t)w.k_max, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.fwd_alive_mask, kbt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.fwd_surv_run, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.pop_mask_tk, kbt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.pop_w_tk, kbt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.pop_idx_tk, kbt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.d_sel_stats_u64, 64, st)) != 0) goto fail;
    if (cudaHostAlloc((void**)&w.h_n_sel_pin, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) { rc = -101; goto fail; }
    if (cudaHostAlloc((void**)&w.h_alive_pin, (size_t)w.k_max * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) { rc = -102; goto fail; }
    if (cudaHostAlloc((void**)&w.h_fwd_alive_pin, (size_t)w.k_max * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) { rc = -103; goto fail; }

    if ((rc = w.alloc_buf(w.sel_targets, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_z_in, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_z_hat, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_inv_rms_z, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_q_in_pad, bt * w.d_q_in_pad, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_q_ep, bt * w.d_k, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_r_ep, bt * w.d_v, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_effort, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_q_lt, bt * w.d_k, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_ltm_slot, bt * w.h_lt * w.ltm_top_m, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_ltm_i, bt * w.h_lt * w.ltm_top_m, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_ltm_j, bt * w.h_lt * w.ltm_top_m, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_ltm_w, bt * w.h_lt * w.ltm_top_m, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_r_lt_raw, bt * w.d_lt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_ep_proj, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_lt_proj, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_g_mem_pre, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_z_mem, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_inv_rms_zmem, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_inp_pad, bt * w.d_inp_pad, st)) != 0) goto fail;
    if (w.d_sh_gu > 0 && (rc = w.alloc_buf(w.sel_sh_gu_pre, bt * w.d_sh_gu, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_cand_pre, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_gate_pre, bt * w.d_z, st)) != 0) goto fail;
    if (!ctx->use_fused_d256) {
        if ((rc = w.alloc_buf(w.sel_g_mem, bt * w.d_z, st)) != 0) goto fail;
        if ((rc = w.alloc_buf(w.sel_z_mem_hat, bt * w.d_z, st)) != 0) goto fail;
        if ((rc = w.alloc_buf(w.sel_cand, bt * w.d_z, st)) != 0) goto fail;
        if ((rc = w.alloc_buf(w.sel_gate, bt * w.d_z, st)) != 0) goto fail;
        if ((rc = w.alloc_buf(w.sel_dz, bt * w.d_z, st)) != 0) goto fail;
    }
    if ((rc = w.alloc_buf(w.sel_z_next, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_dz_norm, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_z_norm, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_settle, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_hazard, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_p_ce, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_z_out_hat, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_inv_rms_out, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_lse_out, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_ce_max_err, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_d_effort_loss, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_d_h, bt, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_d_z_carry, bt * w.d_z, st)) != 0) goto fail;

    if ((rc = w.alloc_buf(w.sel_moe_cnt, (size_t)w.n_experts, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_off, (size_t)w.n_experts + 1u, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_pad_off, (size_t)w.n_experts + 1u, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_write, (size_t)w.n_experts, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_perm_tok, mcap, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_top_idx, bt * w.top_k_exp, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_perm_slot, bt * w.top_k_exp, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_top_sig, bt * w.top_k_exp, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_top_w, bt * w.top_k_exp, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_gu_pre, mcap * w.d_exp_gu, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_out_perm, mcap * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_h_fp8, mcap * w.d_exp, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_s_h, mcap, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.sel_moe_s_h_mx, mcap * kb_exp, st)) != 0) goto fail;

    if ((rc = w.alloc_buf(w.bridge_dz_tmp, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.bridge_dz_seed, bt * w.d_z, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.ep_d_out_full, bt * w.d_v, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.ep_d_q_full, bt * w.d_k, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.d_ce_renorm_scale, 1, st)) != 0) goto fail;
    if ((rc = w.alloc_buf(w.d_ce_mass_sum, 2, st)) != 0) goto fail;

    if (!ctx->d_sel_grad_descs) {
        qv7_selbwd::SelGradDesc h_gd[OQV7_PARAM_COUNT]{};
        int nd = 0;
        for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
            if (ctx->params[i].phys_len > 0 && ctx->params[i].grad != nullptr) {
                h_gd[nd].ptr = ctx->params[i].grad;
                h_gd[nd].n = ctx->params[i].phys_len;
                ++nd;
            }
        }
        ctx->n_sel_grad_descs = nd;
        if (nd > 0) {
            if ((rc = ctx->alloc(ctx->d_sel_grad_descs, (size_t)nd)) != 0) goto fail;
            cudaError_t ge = cudaMemcpyAsync(ctx->d_sel_grad_descs, h_gd, (size_t)nd * sizeof(qv7_selbwd::SelGradDesc),
                                             cudaMemcpyHostToDevice, st);
            if (ge != cudaSuccess) { rc = (int)ge; goto fail; }
        }
    }
    w.allocated = true;
    ctx->vram_bytes += w.vram_bytes;
    return 0;

fail:
    w.destroy();
    return rc;
}

/* Compute exact causal-averaged episodic FLOPs per token for one tick. */
double selbwd_ep_fwd_flops_per_tok(const OsaiQuartzV7Config& c, int T) {
    const double w = (double)std::min(c.window_size, T);
    const double w_avg = (T > 0) ? (w - (w * (w - 1.0)) / (2.0 * (double)T)) : w;
    double eff_land = 0.0;
    double elig_avg = 0.0;
    if (c.landmark_top_m > 0 && c.landmark_stride > 0 && T >= c.window_size) {
        const int n_chunks = T / c.landmark_stride;
        double e_sum = 0.0, l_sum = 0.0;
        for (int t = 0; t < T; ++t) {
            const int max_end = t - c.window_size + 1;
            const int n_el = (max_end >= 0) ? std::min(n_chunks, (max_end / c.landmark_stride) + 1) : 0;
            e_sum += (double)n_el;
            l_sum += (double)std::min(c.landmark_top_m, n_el);
        }
        elig_avg = e_sum / (double)T;
        eff_land = l_sum / (double)T;
    }
    return 2.0 * w_avg * (double)(c.d_k + c.d_v) + 2.0 * elig_avg * (double)c.d_k + 2.0 * eff_land * (double)c.d_v;
}

void selbwd_compute_model_unit_flops(
    const OsaiQuartzV7Ctx* ctx, int T,
    double* out_echo_fwd, double* out_t1_fwd, double* out_t2_fwd,
    double* out_tick_lin_fwd, double* out_tick_moe_fwd,
    double* out_tick_ep_fwd, double* out_tick_ltm_fwd, double* out_oh_fwd
) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const double dm = (double)c.d_mem;
    const double dk = (double)c.d_k;
    const double dv = (double)c.d_v;
    const double dlt = (double)c.d_lt;
    const double dz = (double)c.d_z;
    const double d_bind = (double)(3 * c.d_mem);
    const double d_qin = (double)(c.d_z + c.d_phase);
    const double d_inp = (double)(c.d_z + c.d_phase);
    const double d_sh = (double)c.d_shared;
    const double d_sh_gu = (double)ctx->d_sh_gu;
    const double d_exp = (double)c.d_exp;
    const double d_exp_gu = (double)ctx->d_exp_gu;
    const double E = (double)c.n_experts;
    const double K_exp = (double)c.top_k_exp;
    const double hlt = (double)c.h_lt;
    const double G = (double)c.ltm_grid;
    const double d_pk_h = (double)ctx->d_pk_h;
    const double d_v_lt = (double)ctx->d_v_lt;
    const double top_m = (double)c.ltm_top_m;

    *out_echo_fwd = 2.0 * (dm * d_bind + dk * dm + dv * dm + dz * dm);
    *out_t1_fwd = (c.k_bind > 0) ? (2.0 * (dk * dz + dv * dz)) : 0.0;
    *out_t2_fwd = (c.k_bind2 > 0) ? (2.0 * (dk * dz + dv * dz)) : 0.0;
    *out_tick_lin_fwd = 2.0 * (2.0 * dk * d_qin + dz * d_qin + dz * dv + dz * dlt + dz * d_inp +
                               (d_sh > 0.0 ? (d_sh_gu * d_inp + dz * d_sh) : 0.0));
    *out_tick_moe_fwd = 2.0 * (E * d_inp + K_exp * (d_exp_gu * d_inp + dz * d_exp));
    *out_tick_ep_fwd = selbwd_ep_fwd_flops_per_tok(c, T);
    *out_tick_ltm_fwd = 2.0 * hlt * (2.0 * G * d_pk_h + top_m * d_v_lt);
    *out_oh_fwd = 2.0 * (double)c.vocab_size * dz;
}

int selbwd_reduce_ltm_parts(OsaiQuartzV7Ctx* ctx, bool zero_after) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const size_t ltm_k_elems = (size_t)c.h_lt * (size_t)c.ltm_grid * 32u;
    const size_t ltm_v_elems = (size_t)ctx->ltm_rows * 32u;
    const bool use_ltm_k_part = (ctx->ltm_key_parts == kLtmKeyParts && ctx->d_ltm_k1_parts != nullptr &&
                                 ctx->d_ltm_k2_parts != nullptr && ctx->d_pk_h == 32 &&
                                 (ctx->d_v_lt == 32 || ctx->d_v_lt == 64) &&
                                 is_aligned(ctx->params[OQV7_PARAM_LTM_VMEM].grad, 8u));
    const bool use_ltm_v_part = (use_ltm_k_part && ctx->ltm_val_parts == kLtmValParts &&
                                 ctx->d_ltm_v_parts != nullptr && ctx->d_v_lt == 32);
    if (use_ltm_k_part) {
        const size_t tk = (ltm_k_elems >> 2) + 3u;
        qv7_ltm::k_ltm_reduce_parts_f32<<<(int)((tk + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_ltm_k1_parts, ctx->params[OQV7_PARAM_LTM_K1].grad, ltm_k_elems, ctx->ltm_key_parts
        );
        qv7_ltm::k_ltm_reduce_parts_f32<<<(int)((tk + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_ltm_k2_parts, ctx->params[OQV7_PARAM_LTM_K2].grad, ltm_k_elems, ctx->ltm_key_parts
        );
        if (zero_after) {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_k1_parts, 0, (size_t)ctx->ltm_key_parts * ltm_k_elems * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_k2_parts, 0, (size_t)ctx->ltm_key_parts * ltm_k_elems * sizeof(float), ctx->stream));
        }
    }
    if (use_ltm_v_part) {
        const size_t tv = (ltm_v_elems >> 2) + 3u;
        qv7_ltm::k_ltm_reduce_parts_f32<<<(int)((tv + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_ltm_v_parts, ctx->params[OQV7_PARAM_LTM_VMEM].grad, ltm_v_elems, ctx->ltm_val_parts
        );
        if (zero_after) {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_v_parts, 0, (size_t)ctx->ltm_val_parts * ltm_v_elems * sizeof(float), ctx->stream));
        }
    }
    return 0;
}

int selbwd_scale_all_grads_device(OsaiQuartzV7Ctx* ctx, float scale) {
    if (!ctx->d_sel_grad_descs || ctx->n_sel_grad_descs <= 0) return 0;
    qv7_selbwd::k_sb_scale_all_grads_f32<<<ctx->n_sel_grad_descs, 256, 0, ctx->stream>>>(
        ctx->d_sel_grad_descs, ctx->n_sel_grad_descs, scale
    );
    ctx->sel_stats.bwd_flops_overhead += (double)ctx->n_sel_grad_descs * 0.0;
    size_t tot_p = 0;
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) tot_p += ctx->params[i].phys_len;
    ctx->sel_stats.bwd_flops_overhead += (double)tot_p;
    return 0;
}

/* Compute exact tick mask & variant parameters for step_idx / variant. */
void selbwd_build_schedule(
    const OsaiQuartzV7Ctx* ctx, uint64_t step_idx, int force_variant,
    uint32_t* out_mask, bool* out_run_echo, bool* out_is_full,
    int* out_variant, float* out_rr_p, float* out_bucket_early_w, float* out_bucket_late_w
) {
    const OsaiQuartzV7SelBwdConfig& sb = ctx->sel_cfg;
    const int K = ctx->cfg.k_max;
    const int bt_cfg = std::max(1, std::min(K, sb.bwd_ticks > 0 ? sb.bwd_ticks : 2));
    uint32_t mask = 0u;
    bool run_echo = false;
    bool is_full = false;
    int variant = 0;
    float rr_p = 1.0f;
    float w_early = 1.0f, w_late = 1.0f;

    if (sb.mode == OSAI_QUARTZ_V7_SELBWD_POST_TAPE_TOK || sb.mode == OSAI_QUARTZ_V7_SELBWD_POP_MASK) {
        mask = (K >= 32) ? 0xFFFFFFFFu : ((1u << K) - 1u);
        run_echo = true;
        is_full = true;
        variant = 0;
    } else if (sb.mode == OSAI_QUARTZ_V7_SELBWD_STRAT_TICK) {
        if (sb.strat_mode == OSAI_QUARTZ_V7_STRAT_RR) {
            const float p = std::max(0.02f, std::min(1.0f, sb.rr_full_prob > 0.0f ? sb.rr_full_prob : 0.15f));
            rr_p = p;
            if (force_variant >= 0) {
                variant = (force_variant != 0) ? 1 : 0;
            } else {
                const uint64_t h = qv7_selbwd::splitmix64_hash(ctx->sel_seed_state ^ (step_idx * 0x9E3779B97F4A7C15ULL));
                variant = (qv7_selbwd::u64_to_unit_f32(h) < p) ? 1 : 0;
            }
            if (variant == 1 || bt_cfg >= K) {
                mask = (K >= 32) ? 0xFFFFFFFFu : ((1u << K) - 1u);
                run_echo = true;
                is_full = true;
            } else {
                for (int k = K - bt_cfg; k < K; ++k) mask |= (1u << k);
                run_echo = ((mask & 1u) != 0u);
                is_full = false;
            }
        } else if (sb.strat_mode == OSAI_QUARTZ_V7_STRAT_GEOM) {
            /* 4-level exact unbiased suffix RR: L in {1, 2, 3, K}, probs = {0.45, 0.30, 0.125, 0.125} -> E[L]=2.425! */
            int v = 0;
            if (force_variant >= 0) {
                v = force_variant & 3;
            } else {
                const uint64_t h = qv7_selbwd::splitmix64_hash(ctx->sel_seed_state ^ (step_idx * 0xBF58476D1CE4E5B9ULL));
                const float u = qv7_selbwd::u64_to_unit_f32(h);
                if (u < 0.45f) v = 0;
                else if (u < 0.75f) v = 1;
                else if (u < 0.875f) v = 2;
                else v = 3;
            }
            variant = v;
            const int L = (v == 0) ? 1 : ((v == 1) ? std::min(2, K) : ((v == 2) ? std::min(3, K) : K));
            for (int k = K - L; k < K; ++k) mask |= (1u << k);
            run_echo = (L == K);
            is_full = (L == K);
        } else {
            /* TWO_BUCKET: exact cyclic 15-pattern coverage of {0..2} x {3..7} (exact marginal HT weights!). */
            const int n_pat = 15;
            const int p = (force_variant >= 0) ? (force_variant % n_pat) : (int)(qv7_selbwd::splitmix64_hash(ctx->sel_seed_state ^ step_idx) % (uint64_t)n_pat);
            variant = p;
            const int k_early = p % 3;
            mask |= (1u << k_early);
            w_early = 3.0f;
            if (bt_cfg <= 2) {
                const int k_late = 3 + ((p / 3) % 5);
                mask |= (1u << k_late);
                w_late = 5.0f;
            } else {
                const int l1 = 3 + ((p * 2) % 5);
                const int l2 = 3 + ((p * 2 + 1) % 5);
                mask |= (1u << l1) | (1u << l2);
                w_late = 2.5f;
                if (bt_cfg >= 4) {
                    const int l3 = 3 + ((p * 2 + 2) % 5);
                    mask |= (1u << l3);
                    w_late = 5.0f / 3.0f;
                }
            }
            run_echo = ((mask & 1u) != 0u);
            is_full = false;
        }
    } else {
        /* S1 (TRUNC_BRIDGE) and S5 (STACKED) */
        const int wm = sb.window_mode;
        if (wm == OSAI_QUARTZ_V7_SELWIN_CENTER) {
            const int center = std::max(0, std::min(K - 1, 4));
            int k0 = center - (bt_cfg - 1) / 2;
            if (k0 < 0) k0 = 0;
            if (k0 + bt_cfg > K) k0 = K - bt_cfg;
            for (int k = k0; k < k0 + bt_cfg; ++k) mask |= (1u << k);
            variant = 0;
        } else if (wm == OSAI_QUARTZ_V7_SELWIN_ROTATE) {
            const int n_rot = (bt_cfg == 1) ? K : ((bt_cfg == 2) ? 4 : ((bt_cfg == 3) ? 4 : 2));
            const int v = (force_variant >= 0) ? (force_variant % n_rot) : (int)(step_idx % (uint64_t)n_rot);
            variant = v;
            int k0 = 0;
            if (bt_cfg == 1) k0 = v;
            else if (bt_cfg == 2) k0 = (v * 2) % std::max(1, K - 1);
            else if (bt_cfg == 3) k0 = (v == 0) ? 0 : ((v == 1) ? 2 : ((v == 2) ? 4 : std::max(0, K - 3)));
            else k0 = (v == 0) ? 0 : std::max(0, K - bt_cfg);
            for (int k = k0; k < std::min(K, k0 + bt_cfg); ++k) mask |= (1u << k);
        } else if (wm == OSAI_QUARTZ_V7_SELWIN_ANCHOR) {
            variant = 0;
            if (bt_cfg == 1) mask |= (1u << (K - 1));
            else if (bt_cfg == 2) mask |= (1u << std::min(K - 1, 2)) | (1u << (K - 1));
            else if (bt_cfg == 3) mask |= (1u << std::min(K - 1, 2)) | (1u << std::min(K - 1, 5)) | (1u << (K - 1));
            else {
                mask |= 1u | (1u << std::min(K - 1, 2)) | (1u << std::min(K - 1, 5)) | (1u << (K - 1));
                for (int k = K - 1; k >= 0 && __builtin_popcount(mask) < bt_cfg; --k) mask |= (1u << k);
            }
        } else if (wm == OSAI_QUARTZ_V7_SELWIN_HEAD) {
            variant = 0;
            for (int k = 0; k < std::min(K, bt_cfg); ++k) mask |= (1u << k);
        } else if (wm == OSAI_QUARTZ_V7_SELWIN_LIVE_ANCHOR) {
            variant = 0;
            if (bt_cfg == 1) mask |= (1u << std::min(K - 1, 2));
            else if (bt_cfg == 2) mask |= 1u | (1u << std::min(K - 1, 2));
            else if (bt_cfg == 3) mask |= 1u | (1u << std::min(K - 1, 2)) | (1u << std::min(K - 1, 4));
            else if (bt_cfg == 4) mask |= 1u | (1u << std::min(K - 1, 1)) | (1u << std::min(K - 1, 2)) | (1u << std::min(K - 1, 4));
            else {
                mask |= 1u | (1u << std::min(K - 1, 1)) | (1u << std::min(K - 1, 2)) | (1u << std::min(K - 1, 4)) | (1u << std::min(K - 1, 6));
                for (int k = 0; k < K && __builtin_popcount(mask) < bt_cfg; ++k) mask |= (1u << k);
            }
        } else {
            /* TAIL: [K - bt_cfg .. K - 1] */
            variant = 0;
            for (int k = K - bt_cfg; k < K; ++k) mask |= (1u << k);
        }
        run_echo = ((mask & 1u) != 0u);
        is_full = (bt_cfg >= K);
    }

    *out_mask = mask;
    *out_run_echo = run_echo;
    *out_is_full = is_full;
    *out_variant = variant;
    *out_rr_p = rr_p;
    *out_bucket_early_w = w_early;
    *out_bucket_late_w = w_late;
}

/* Forward helper to run ONE backward tick on M rows (either full BT or compacted BT_sel!).
 * When compacted == true:
 *   - Uses sel_ws compacted buffers & sel_moe_* buffers
 *   - Calls k_sb_ep_bwd_sel_d64 (1 warp / live query-head, exact zero-skip on dropped tokens!)
 *   - Calls qv7_ltm::k_ltm_sparse_bwd_coalesced_dp32 on M rows
 *   - Runs OutHead bwd on M rows with exact pre-scaled sel_p_ce
 */
int selbwd_run_one_tick(
    OsaiQuartzV7Ctx* ctx,
    int k, int B, int T, int M_full, int M_cur, bool compacted,
    bool do_oh_bwd, bool write_t1, bool write_t2,
    float loss_scale, const OsaiQuartzV7StepParams* d_sp,
    float tick_dw_mult,
    bool use_ltm_k_part, bool use_ltm_v_part,
    const __nv_bfloat16* z_carry_in, __nv_bfloat16* z_in_out,
    bool use_d_n_sel_guard,
    double* acc_bwd_ga, double* acc_bwd_ov,
    int* out_counted_oh_toks, int* out_counted_body_toks
) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int prec = c.precision;
    const int n_chunks = T / c.landmark_stride;
    const size_t land_bc = (size_t)B * (size_t)n_chunks;
    const int halt_k0 = (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind;
    const bool fast_d256 = ctx->use_fused_d256;
    const bool need_z_out_hat = (k >= halt_k0 || write_t1 || write_t2);
    const size_t k_bt = (size_t)k * M_full;
    const size_t k_bt_z = k_bt * c.d_z;
    const size_t k_bt_k = k_bt * c.d_k;
    const size_t k_bt_v = k_bt * c.d_v;
    const size_t k_bt_lt = k_bt * c.d_lt;
    const size_t k_bt_qin = k_bt * ctx->d_q_in_pad;
    const size_t k_bt_inp = k_bt * ctx->d_inp_pad;
    const size_t k_bt_sh = k_bt * ctx->d_sh_gu;
    const size_t k_bt_hm = k_bt * c.h_lt * c.ltm_top_m;
    const size_t k_bt_epm = k_bt * c.h_ep * c.landmark_top_m;
    const int32_t* d_n_sel_ptr = (compacted && use_d_n_sel_guard) ? ctx->sel_ws.d_n_sel : nullptr;

    qv7_selbwd::SelWorkspace& sw = ctx->sel_ws;
    const float eff_ls = loss_scale * tick_dw_mult;
    int rc = 0;

    /* Select pointers: compacted vs full */
    const __nv_bfloat16* z_in_k = compacted ? sw.sel_z_in : ((k == 0) ? ctx->z0_bf16 : (ctx->tk_z_next + (size_t)(k - 1) * M_full * c.d_z));
    const __nv_bfloat16* z_hat_k = compacted ? sw.sel_z_hat : (ctx->tk_z_hat + k_bt_z);
    const float* inv_rms_z_k = compacted ? sw.sel_inv_rms_z : (ctx->tk_inv_rms_z + k_bt);
    const __nv_bfloat16* q_in_k = compacted ? sw.sel_q_in_pad : (ctx->tk_q_in_pad + k_bt_qin);
    const __nv_bfloat16* r_ep_k = compacted ? sw.sel_r_ep : (ctx->tk_r_ep + k_bt_v);
    const float* eff_k = compacted ? sw.sel_effort : (ctx->tk_effort + k_bt);
    const __nv_bfloat16* q_lt_k = compacted ? sw.sel_q_lt : (ctx->tk_q_lt + k_bt_k);
    const int32_t* ltm_slot_k = compacted ? sw.sel_ltm_slot : (ctx->tk_ltm_slot + k_bt_hm);
    const uint16_t* ltm_i_k = compacted ? sw.sel_ltm_i : (ctx->tk_ltm_i + k_bt_hm);
    const uint16_t* ltm_j_k = compacted ? sw.sel_ltm_j : (ctx->tk_ltm_j + k_bt_hm);
    const float* ltm_w_k = compacted ? sw.sel_ltm_w : (ctx->tk_ltm_w + k_bt_hm);
    const __nv_bfloat16* r_lt_k = compacted ? sw.sel_r_lt_raw : (ctx->tk_r_lt_raw + k_bt_lt);
    const __nv_bfloat16* ep_proj_k = compacted ? sw.sel_ep_proj : (ctx->tk_ep_proj + k_bt_z);
    const __nv_bfloat16* lt_proj_k = compacted ? sw.sel_lt_proj : (ctx->tk_lt_proj + k_bt_z);
    const __nv_bfloat16* g_mem_pre_k = compacted ? sw.sel_g_mem_pre : (ctx->tk_g_mem_pre + k_bt_z);
    const __nv_bfloat16* g_mem_k = compacted ? sw.sel_g_mem : (ctx->tk_g_mem + k_bt_z);
    const __nv_bfloat16* z_mem_k = compacted ? sw.sel_z_mem : (ctx->tk_z_mem + k_bt_z);
    const float* inv_rms_zm_k = compacted ? sw.sel_inv_rms_zmem : (ctx->tk_inv_rms_zmem + k_bt);
    const __nv_bfloat16* inp_k = compacted ? sw.sel_inp_pad : (ctx->tk_inp_pad + k_bt_inp);
    const __nv_bfloat16* sh_gu_pre_k = (c.d_shared > 0) ? (compacted ? sw.sel_sh_gu_pre : (ctx->tk_sh_gu_pre + k_bt_sh)) : nullptr;
    const __nv_bfloat16* cand_pre_k = compacted ? sw.sel_cand_pre : (ctx->tk_cand_pre + k_bt_z);
    const __nv_bfloat16* gate_pre_k = compacted ? sw.sel_gate_pre : (ctx->tk_gate_pre + k_bt_z);
    const __nv_bfloat16* cand_k = compacted ? sw.sel_cand : (ctx->tk_cand + k_bt_z);
    const __nv_bfloat16* gate_k = compacted ? sw.sel_gate : (ctx->tk_gate + k_bt_z);
    const __nv_bfloat16* dz_k = compacted ? sw.sel_dz : (ctx->tk_dz + k_bt_z);
    const __nv_bfloat16* z_next_k = compacted ? sw.sel_z_next : (ctx->tk_z_next + k_bt_z);
    const float* dz_norm_k = compacted ? sw.sel_dz_norm : (ctx->tk_dz_norm + k_bt);
    const float* z_norm_k = compacted ? sw.sel_z_norm : (ctx->tk_z_norm + k_bt);
    const float* settle_k = compacted ? sw.sel_settle : (ctx->tk_settle + k_bt);
    const float* hazard_k = compacted ? sw.sel_hazard : (ctx->tk_hazard + k_bt);
    const __nv_bfloat16* z_out_hat_k = compacted ? sw.sel_z_out_hat : (ctx->tk_z_out_hat + k_bt_z);
    const float* inv_rms_out_k = compacted ? sw.sel_inv_rms_out : (ctx->tk_inv_rms_out + k_bt);
    const uint32_t* tgt_k = compacted ? sw.sel_targets : ctx->d_targets;
    const float* lse_k = compacted ? sw.sel_lse_out : (ctx->tk_lse_out + k_bt);
    const float* p_ce_k = compacted ? sw.sel_p_ce : (ctx->tk_p_ce + k_bt);
    const float* ce_err_k = compacted ? sw.sel_ce_max_err : (ctx->tk_ce_max_err + k_bt);
    const float* d_eff_k = compacted ? sw.sel_d_effort_loss : (ctx->tk_d_effort_loss + k_bt);
    const float* d_h_k = compacted ? sw.sel_d_h : (ctx->tk_d_h + k_bt);

    if (compacted) {
        /* Gather all needed per-tick activations for M_cur rows (graph-safe via d_n_sel_ptr). */
        const int g_rows = (M_cur + 7) / 8;
        const int g_1d = (M_cur + 255) / 256;
        const int g_hm = (M_cur + 7) / 8;
        const __nv_bfloat16* src_zin = (k == 0) ? ctx->z0_bf16 : (ctx->tk_z_next + (size_t)(k - 1) * M_full * c.d_z);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, src_zin, sw.sel_z_in);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_z_hat + k_bt_z, sw.sel_z_hat);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_inv_rms_z + k_bt, sw.sel_inv_rms_z);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, ctx->d_q_in_pad, sw.sel_idx, ctx->tk_q_in_pad + k_bt_qin, sw.sel_q_in_pad);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_k, sw.sel_idx, ctx->tk_q_ep + k_bt_k, sw.sel_q_ep);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_v, sw.sel_idx, ctx->tk_r_ep + k_bt_v, sw.sel_r_ep);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_effort + k_bt, sw.sel_effort);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_k, sw.sel_idx, ctx->tk_q_lt + k_bt_k, sw.sel_q_lt);
        qv7_selbwd::k_sb_gather_ltm_meta<<<g_hm, 256, 0, ctx->stream>>>(
            M_cur, d_n_sel_ptr, c.h_lt * c.ltm_top_m, sw.sel_idx,
            ctx->tk_ltm_slot + k_bt_hm, sw.sel_ltm_slot,
            ctx->tk_ltm_i + k_bt_hm, sw.sel_ltm_i,
            ctx->tk_ltm_j + k_bt_hm, sw.sel_ltm_j,
            ctx->tk_ltm_w + k_bt_hm, sw.sel_ltm_w
        );
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_lt, sw.sel_idx, ctx->tk_r_lt_raw + k_bt_lt, sw.sel_r_lt_raw);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_ep_proj + k_bt_z, sw.sel_ep_proj);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_lt_proj + k_bt_z, sw.sel_lt_proj);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_z_mem + k_bt_z, sw.sel_z_mem);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_inv_rms_zmem + k_bt, sw.sel_inv_rms_zmem);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, ctx->d_inp_pad, sw.sel_idx, ctx->tk_inp_pad + k_bt_inp, sw.sel_inp_pad);
        if (c.d_shared > 0) {
            qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, ctx->d_sh_gu, sw.sel_idx, ctx->tk_sh_gu_pre + k_bt_sh, sw.sel_sh_gu_pre);
        }
        if (fast_d256) {
            qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_g_mem_pre + k_bt_z, sw.sel_g_mem_pre);
            qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_cand_pre + k_bt_z, sw.sel_cand_pre);
            qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_gate_pre + k_bt_z, sw.sel_gate_pre);
        } else {
            qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_g_mem + k_bt_z, sw.sel_g_mem);
            qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_cand + k_bt_z, sw.sel_cand);
            qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_gate + k_bt_z, sw.sel_gate);
            qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_dz + k_bt_z, sw.sel_dz);
        }
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_z_next + k_bt_z, sw.sel_z_next);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_dz_norm + k_bt, sw.sel_dz_norm);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_z_norm + k_bt, sw.sel_z_norm);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_settle + k_bt, sw.sel_settle);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_hazard + k_bt, sw.sel_hazard);
        qv7_selbwd::k_sb_gather_bf16_rows<<<g_rows, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, c.d_z, sw.sel_idx, ctx->tk_z_out_hat + k_bt_z, sw.sel_z_out_hat);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_inv_rms_out + k_bt, sw.sel_inv_rms_out);
        qv7_selbwd::k_sb_gather_u32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, sw.sel_idx, ctx->d_targets, sw.sel_targets);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_lse_out + k_bt, sw.sel_lse_out);
        qv7_selbwd::k_sb_gather_f32<<<g_1d, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, 1, sw.sel_idx, nullptr, ctx->tk_ce_max_err + k_bt, sw.sel_ce_max_err);
        if (ctx->sel_cfg.ce_mode == OSAI_QUARTZ_V7_SELCE_RENORM) {
            qv7_selbwd::k_sb_gather_and_scale_ce_meta_dev<<<g_1d, 256, 0, ctx->stream>>>(
                M_cur, d_n_sel_ptr, sw.sel_idx, sw.sel_w, sw.d_ce_renorm_scale,
                ctx->tk_p_ce + k_bt, ctx->tk_d_h + k_bt, ctx->tk_d_effort_loss + k_bt,
                sw.sel_p_ce, sw.sel_d_h, sw.sel_d_effort_loss
            );
        } else {
            qv7_selbwd::k_sb_gather_and_scale_ce_meta<<<g_1d, 256, 0, ctx->stream>>>(
                M_cur, d_n_sel_ptr, sw.sel_idx, sw.sel_w, 1.0f,
                ctx->tk_p_ce + k_bt, ctx->tk_d_h + k_bt, ctx->tk_d_effort_loss + k_bt,
                sw.sel_p_ce, sw.sel_d_h, sw.sel_d_effort_loss
            );
        }
        /* Re-bucket MoE metadata for selected rows (graph-safe!). */
        OQ7_CUDA_CHECK(cudaMemsetAsync(sw.sel_moe_cnt, 0, (size_t)c.n_experts * sizeof(int32_t), ctx->stream));
        qv7_selbwd::k_sb_moe_repack_count<<<g_1d, 256, 0, ctx->stream>>>(
            M_cur, d_n_sel_ptr, c.top_k_exp, sw.sel_idx, ctx->tk_moe_top_idx + k_bt * c.top_k_exp, sw.sel_moe_cnt
        );
        qv7_selbwd::k_sb_moe_repack_prefix<<<1, 32, 0, ctx->stream>>>(
            c.n_experts, sw.sel_moe_cnt, sw.sel_moe_off, sw.sel_moe_pad_off, sw.sel_moe_write
        );
        const bool has_h_fp8 = can_use_qv7_moe_fp8(ctx, prec);
        const bool has_h_mx = can_use_qv7_moe_mxfp8(ctx, prec);
        const size_t k_m_off = (size_t)k * ctx->moe_cap;
        const int kb_exp = (c.d_exp + 31) >> 5;
        qv7_selbwd::k_sb_moe_repack_scatter<<<(M_cur * c.top_k_exp + 7) / 8, 256, 0, ctx->stream>>>(
            M_cur, d_n_sel_ptr, c.top_k_exp, ctx->d_exp_gu, c.d_exp, c.d_z, has_h_fp8 ? 1 : 0, has_h_mx ? 1 : 0,
            sw.sel_idx,
            ctx->tk_moe_top_idx + k_bt * c.top_k_exp,
            ctx->tk_moe_perm_slot + k_bt * c.top_k_exp,
            ctx->tk_moe_top_sig + k_bt * c.top_k_exp,
            ctx->tk_moe_top_w + k_bt * c.top_k_exp,
            ctx->tk_moe_gu_pre + k_m_off * ctx->d_exp_gu,
            ctx->tk_moe_out_perm + k_m_off * c.d_z,
            has_h_fp8 ? (ctx->tk_moe_h_fp8 + k_m_off * c.d_exp) : nullptr,
            has_h_fp8 ? (ctx->tk_moe_s_h + k_m_off) : nullptr,
            has_h_mx ? (ctx->tk_moe_s_h_mx + k_m_off * kb_exp) : nullptr,
            sw.sel_moe_write, sw.sel_moe_perm_tok, sw.sel_moe_top_idx, sw.sel_moe_perm_slot,
            sw.sel_moe_top_sig, sw.sel_moe_top_w,
            sw.sel_moe_gu_pre, sw.sel_moe_out_perm,
            sw.sel_moe_h_fp8, sw.sel_moe_s_h, sw.sel_moe_s_h_mx
        );
        /* Count gather/repack overhead honestly (read + write = 2 ops/elem, approximated as 1x per copied float/bf16). */
        const double per_row_copy = (double)(11 * c.d_z + 2 * c.d_k + c.d_v + c.d_lt + ctx->d_q_in_pad + ctx->d_inp_pad +
                                             ctx->d_sh_gu + c.top_k_exp * (ctx->d_exp_gu + c.d_z + c.d_exp));
        *acc_bwd_ov += (double)M_cur * per_row_copy;
    }

    const int tape_stage = (c.k_bind2 > 0 && k >= c.k_bind2) ? 2 : ((c.k_bind > 0 && k >= c.k_bind) ? 1 : 0);
    const __nv_bfloat16* active_k = (tape_stage == 2) ? ctx->tape_k2_bf16 : ((tape_stage == 1) ? ctx->tape_k1_bf16 : ctx->tape_k0_bf16);
    const __nv_bfloat16* active_v = (tape_stage == 2) ? ctx->tape_v2_bf16 : ((tape_stage == 1) ? ctx->tape_v1_bf16 : ctx->tape_v0_bf16);
    const __nv_bfloat16* active_lk = (tape_stage == 2) ? ctx->land_k2_bf16 : ((tape_stage == 1) ? ctx->land_k1_bf16 : ctx->land_k0_bf16);
    const __nv_bfloat16* active_lv = (tape_stage == 2) ? ctx->land_v2_bf16 : ((tape_stage == 1) ? ctx->land_v1_bf16 : ctx->land_v0_bf16);

    const ParamTensor& w_out_p = c.tie_embed ? ctx->params[OQV7_PARAM_EMBED] : ctx->params[OQV7_PARAM_W_OUT];
    float* dw_out_f32 = w_out_p.grad;
    const int ce_chunk = std::min(ctx->logits_cap_rows, M_cur);
    const bool use_out_fp8 = (prec == OSAI_QUARTZ_V7_PREC_FP8 && w_out_p.is_linear_weight && w_out_p.fp8 && w_out_p.fp8_t &&
                              (c.vocab_size & 15) == 0 && (c.d_z & 15) == 0 &&
                              (M_cur & 15) == 0 && (ce_chunk & 15) == 0 &&
                              can_use_fp8(ctx, ce_chunk, c.vocab_size, c.d_z, ctx->logits_tmp, ctx->out_h_tmp, prec));

    if (k >= halt_k0 && do_oh_bwd) {
        if (fast_d256 && is_aligned(ctx->params[OQV7_PARAM_OUT_GAIN].f32, 16u) &&
            is_aligned(ctx->params[OQV7_PARAM_W_POP].f32, 16u)) {
            k_fire_hazard_and_gain_fwd_d256<<<(M_cur + 7) / 8, 256, 0, ctx->stream>>>(
                M_cur, c.d_phase, k, c.k_ref_phase,
                0, (k + 1 == c.k_max) ? 1 : 0, 1,
                z_out_hat_k, settle_k,
                ctx->params[OQV7_PARAM_W_POP].f32,
                ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                ctx->params[OQV7_PARAM_B_POP].f32,
                ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                ctx->out_h_tmp, nullptr
            );
        } else {
            k_fire_hazard_and_gain_fwd<<<M_cur, 256, 0, ctx->stream>>>(
                M_cur, c.d_z, c.d_phase, k, c.k_ref_phase,
                0, (k + 1 == c.k_max) ? 1 : 0, 1,
                z_out_hat_k, settle_k,
                ctx->params[OQV7_PARAM_W_POP].f32,
                ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                ctx->params[OQV7_PARAM_B_POP].f32,
                ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                ctx->out_h_tmp, nullptr
            );
        }
        const float* active_pce = p_ce_k;
        const bool do_renorm_full = (!compacted && ctx->sel_cfg.ce_mode == OSAI_QUARTZ_V7_SELCE_RENORM);
        if (do_renorm_full) {
            qv7_selbwd::k_sb_scale_pce_by_dev<<<(M_cur + 255) / 256, 256, 0, ctx->stream>>>(
                M_cur, sw.sel_p_ce, p_ce_k, sw.d_ce_renorm_scale
            );
            active_pce = sw.sel_p_ce;
            *acc_bwd_ov += (double)M_cur;
        }

        const bool fast_ce_fp8 = use_out_fp8 && is_aligned(ctx->logits_tmp, 16u) && is_aligned(ctx->params[OQV7_PARAM_B_OUT].f32, 16u);
        if (fast_ce_fp8) {
            const size_t n_oh = (size_t)M_cur * c.d_z;
            k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, nullptr);
            k_amax_bf16_single<<<grid_1d(n_oh), 256, 0, ctx->stream>>>(ctx->out_h_tmp, n_oh, ctx->fp8_amax_a);
            k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a, nullptr, nullptr, nullptr);
            k_quant_and_transpose_bf16_to_fp8<<<grid_transpose(M_cur, c.d_z), 128, 0, ctx->stream>>>(
                ctx->out_h_tmp, ctx->fp8_a, ctx->fp8_a_tr, M_cur, c.d_z, ctx->fp8_inv_a
            );
            k_ce_bwd_scale_from_err<<<1, 256, 0, ctx->stream>>>(
                M_cur, eff_ls, d_sp, tgt_k, active_pce, ce_err_k,
                ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b
            );
            const bool use_fused_oh_b = (c.d_z == 256 && (c.vocab_size & 63) == 0 && (M_cur & 63) == 0 &&
                                         M_cur >= 64 && ctx->ce_bwd_chunk >= 64 && ((ctx->ce_bwd_chunk & 63) == 0) &&
                                         is_aligned(ctx->fp8_a, 16u) && is_aligned(w_out_p.fp8, 16u) &&
                                         is_aligned(w_out_p.fp8_t, 16u) && is_aligned(ctx->fp8_b_tr, 16u));
            if (use_fused_oh_b) {
                const int ch_b = std::min(ctx->ce_bwd_chunk, M_cur);
                const int n_vt = c.vocab_size >> 6;
                const int vt_per_cta = (n_vt >= 16) ? 8 : n_vt;
                const int gy_dl = (n_vt + vt_per_cta - 1) / vt_per_cta;
                for (int tok0 = 0; tok0 < M_cur; tok0 += ch_b) {
                    const int c_len = (M_cur - tok0 < ch_b) ? (M_cur - tok0) : ch_b;
                    dim3 g_dl((unsigned int)((c_len + 63) / 64), (unsigned int)gy_dl);
                    qv7_oh::k_qv7_outhead_bwd_dL_tr_fp8<<<g_dl, 128, 0, ctx->stream>>>(
                        c_len, c.vocab_size, vt_per_cta, eff_ls, d_sp,
                        ctx->fp8_a + (size_t)tok0 * 256u, ctx->fp8_scale_a,
                        w_out_p.fp8, w_out_p.fp8_scale,
                        ctx->params[OQV7_PARAM_B_OUT].f32,
                        tgt_k + tok0, lse_k + tok0, active_pce + tok0, ctx->fp8_inv_b,
                        ctx->fp8_b, ctx->fp8_b_tr, ctx->params[OQV7_PARAM_B_OUT].grad
                    );
                    if ((rc = launch_lt_matmul(
                            ctx, 256, c_len, c.vocab_size,
                            w_out_p.fp8_t, c.vocab_size, CUBLAS_OP_T,
                            ctx->fp8_b, c.vocab_size, CUBLAS_OP_N,
                            ctx->d_out_h_tmp + (size_t)tok0 * 256u, 256,
                            CUDA_R_8F_E4M3, CUDA_R_16BF,
                            w_out_p.fp8_scale, ctx->fp8_scale_b,
                            OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                    int rc_dw = launch_lt_matmul(
                        ctx, 256, c.vocab_size, c_len,
                        ctx->fp8_a_tr + tok0, M_cur, CUBLAS_OP_T,
                        ctx->fp8_b_tr, c_len, CUBLAS_OP_N,
                        dw_out_f32, 256,
                        CUDA_R_8F_E4M3, CUDA_R_32F,
                        ctx->fp8_scale_a, ctx->fp8_scale_b,
                        OSAI_QUARTZ_V7_PREC_FP8 + 10, true
                    );
                    if (rc_dw > 0) return rc_dw;
                    if (rc_dw == -42) {
                        if ((rc = launch_lt_matmul(
                                ctx, 256, c.vocab_size, c_len,
                                ctx->fp8_a_tr + tok0, M_cur, CUBLAS_OP_T,
                                ctx->fp8_b_tr, c_len, CUBLAS_OP_N,
                                ctx->lin_tmp_bf16, 256,
                                CUDA_R_8F_E4M3, CUDA_R_16BF,
                                ctx->fp8_scale_a, ctx->fp8_scale_b,
                                OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                        const size_t dw_n = (size_t)c.vocab_size * 256u;
                        const size_t dw_t = is_aligned(dw_out_f32, 16u) ? ((dw_n >> 2) + 3u) : dw_n;
                        k_accum_bf16_to_f32<<<(int)((dw_t + 255u) / 256u), 256, 0, ctx->stream>>>(dw_out_f32, ctx->lin_tmp_bf16, dw_n);
                    }
                }
            } else {
                for (int tok0 = 0; tok0 < M_cur; tok0 += ce_chunk) {
                    const int c_len = (M_cur - tok0 < ce_chunk) ? (M_cur - tok0) : ce_chunk;
                    if ((rc = launch_lt_matmul(
                            ctx, c.vocab_size, c_len, c.d_z,
                            w_out_p.fp8, c.d_z, CUBLAS_OP_T,
                            ctx->fp8_a + (size_t)tok0 * c.d_z, c.d_z, CUBLAS_OP_N,
                            ctx->logits_tmp, c.vocab_size,
                            CUDA_R_8F_E4M3, CUDA_R_16BF,
                            w_out_p.fp8_scale, ctx->fp8_scale_a,
                            OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                    dim3 g_ce((unsigned int)((c.vocab_size + 31) >> 5), (unsigned int)std::max(1, std::min(16, (c_len + 63) >> 6)));
                    k_ce_bwd_to_fp8_and_tr<<<g_ce, 128, 0, ctx->stream>>>(
                        c_len, c.vocab_size, eff_ls, d_sp,
                        ctx->logits_tmp, ctx->params[OQV7_PARAM_B_OUT].f32,
                        tgt_k + tok0, lse_k + tok0, active_pce + tok0,
                        ctx->fp8_inv_b, ctx->fp8_b, ctx->fp8_b_tr, ctx->params[OQV7_PARAM_B_OUT].grad
                    );
                    if ((rc = launch_lt_matmul(
                            ctx, c.d_z, c_len, c.vocab_size,
                            w_out_p.fp8_t, c.vocab_size, CUBLAS_OP_T,
                            ctx->fp8_b, c.vocab_size, CUBLAS_OP_N,
                            ctx->d_out_h_tmp + (size_t)tok0 * c.d_z, c.d_z,
                            CUDA_R_8F_E4M3, CUDA_R_16BF,
                            w_out_p.fp8_scale, ctx->fp8_scale_b,
                            OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                    int rc_dw = launch_lt_matmul(
                        ctx, c.d_z, c.vocab_size, c_len,
                        ctx->fp8_a_tr + tok0, M_cur, CUBLAS_OP_T,
                        ctx->fp8_b_tr, c_len, CUBLAS_OP_N,
                        dw_out_f32, c.d_z,
                        CUDA_R_8F_E4M3, CUDA_R_32F,
                        ctx->fp8_scale_a, ctx->fp8_scale_b,
                        OSAI_QUARTZ_V7_PREC_FP8 + 10, true
                    );
                    if (rc_dw > 0) return rc_dw;
                    if (rc_dw == -42) {
                        if ((rc = launch_lt_matmul(
                                ctx, c.d_z, c.vocab_size, c_len,
                                ctx->fp8_a_tr + tok0, M_cur, CUBLAS_OP_T,
                                ctx->fp8_b_tr, c_len, CUBLAS_OP_N,
                                ctx->lin_tmp_bf16, c.d_z,
                                CUDA_R_8F_E4M3, CUDA_R_16BF,
                                ctx->fp8_scale_a, ctx->fp8_scale_b,
                                OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
                        const size_t dw_n = (size_t)c.vocab_size * c.d_z;
                        const size_t dw_t = is_aligned(dw_out_f32, 16u) ? ((dw_n >> 2) + 3u) : dw_n;
                        k_accum_bf16_to_f32<<<(int)((dw_t + 255u) / 256u), 256, 0, ctx->stream>>>(dw_out_f32, ctx->lin_tmp_bf16, dw_n);
                    }
                }
            }
        } else {
            for (int tok0 = 0; tok0 < M_cur; tok0 += ce_chunk) {
                const int c_len = (M_cur - tok0 < ce_chunk) ? (M_cur - tok0) : ce_chunk;
                if ((rc = linear_fwd_prequant(
                        ctx, c_len, c.vocab_size, c.d_z,
                        ctx->out_h_tmp + (size_t)tok0 * c.d_z, w_out_p,
                        nullptr, ctx->logits_tmp, prec, false)) != 0) return rc;
                k_ce_bwd_inplace<<<c_len, 256, 0, ctx->stream>>>(
                    c_len, c.vocab_size, eff_ls, d_sp,
                    ctx->logits_tmp, ctx->params[OQV7_PARAM_B_OUT].f32,
                    tgt_k + tok0, lse_k + tok0, active_pce + tok0,
                    ctx->logits_tmp, nullptr
                );
                k_col_sum_bf16_to_f32<<<grid_col_sum(c_len, c.vocab_size), 256, 0, ctx->stream>>>(
                    ctx->logits_tmp, ctx->params[OQV7_PARAM_B_OUT].grad, c_len, c.vocab_size
                );
                if ((rc = linear_bwd_dw_dx_prequant(
                        ctx, c_len, c.vocab_size, c.d_z,
                        ctx->logits_tmp, ctx->out_h_tmp + (size_t)tok0 * c.d_z, w_out_p,
                        dw_out_f32, nullptr, ctx->d_out_h_tmp + (size_t)tok0 * c.d_z, 0, prec,
                        nullptr, nullptr, false, false)) != 0) return rc;
            }
        }
        *out_counted_oh_toks += M_cur;
        ctx->sel_stats.oh_exec_count[k] += 1;
        ctx->sel_stats.oh_bwd_toks += (uint64_t)M_cur;

        const int can_pop = (k + 1 < c.k_max) ? 1 : 0;
        if (can_pop) {
            k_scale_slice_f32<<<(M_cur + 255) / 256, 256, 0, ctx->stream>>>(
                d_h_k, ctx->d_h_scaled_tmp, eff_ls, d_sp, M_cur
            );
        }
        if (fast_d256 && is_aligned(ctx->params[OQV7_PARAM_OUT_GAIN].f32, 16u) &&
            is_aligned(ctx->params[OQV7_PARAM_W_POP].f32, 16u)) {
            const int sm = get_sm_count();
            const int og_grid = std::max(1, std::min((M_cur + 7) / 8, sm * 4));
            k_out_gain_and_fire_bwd_d256<<<og_grid, 256, 0, ctx->stream>>>(
                M_cur, c.d_phase, k, c.k_ref_phase, can_pop,
                z_out_hat_k, ctx->d_out_h_tmp, ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                settle_k, hazard_k, ctx->d_h_scaled_tmp,
                ctx->params[OQV7_PARAM_W_POP].f32, ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                ctx->d_z_out_hat_tmp, ctx->params[OQV7_PARAM_OUT_GAIN].grad,
                ctx->params[OQV7_PARAM_W_POP].grad,
                ctx->params[OQV7_PARAM_LOG_GAMMA].grad,
                ctx->params[OQV7_PARAM_B_POP].grad,
                ctx->d_settle_tmp
            );
        } else {
            k_out_gain_and_fire_bwd<<<M_cur, 256, 0, ctx->stream>>>(
                M_cur, c.d_z, c.d_phase, k, c.k_ref_phase, can_pop,
                z_out_hat_k, ctx->d_out_h_tmp, ctx->params[OQV7_PARAM_OUT_GAIN].f32,
                settle_k, hazard_k, ctx->d_h_scaled_tmp,
                ctx->params[OQV7_PARAM_W_POP].f32, ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                ctx->d_z_out_hat_tmp, ctx->params[OQV7_PARAM_OUT_GAIN].grad,
                ctx->params[OQV7_PARAM_W_POP].grad,
                ctx->params[OQV7_PARAM_LOG_GAMMA].grad,
                ctx->params[OQV7_PARAM_B_POP].grad,
                ctx->d_settle_tmp
            );
        }
    } else {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_settle_tmp, 0, (size_t)M_cur * sizeof(float), ctx->stream));
        if (need_z_out_hat) {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_out_hat_tmp, 0, (size_t)M_cur * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
        }
    }

    if (write_t2 && !compacted) {
        if ((rc = finalize_tape_grads_accum(
                ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                ctx->d_land_k_f32, ctx->d_land_v_f32,
                ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                ctx->d_tape_k_bf16, ctx->d_tape_v_bf16)) != 0) return rc;
        const bool reuse_z2t = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                ctx->params[OQV7_PARAM_W_K2].is_linear_weight &&
                                ctx->params[OQV7_PARAM_W_V2].is_linear_weight);
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_full, c.d_k, c.d_z, ctx->d_tape_k_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_K2],
                ctx->params[OQV7_PARAM_W_K2].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_full, c.d_v, c.d_z, ctx->d_tape_v_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_V2],
                ctx->params[OQV7_PARAM_W_V2].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                reuse_z2t ? ctx->fp8_a_tr : nullptr, reuse_z2t ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)M_full * c.d_k * sizeof(float), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)M_full * c.d_v * sizeof(float), ctx->stream));
        if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
        }
        *acc_bwd_ga += (double)M_full * 4.0 * (double)(c.d_k * c.d_z + c.d_v * c.d_z);
    }
    if (write_t1 && !compacted) {
        if ((rc = finalize_tape_grads_accum(
                ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                ctx->d_land_k_f32, ctx->d_land_v_f32,
                ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                ctx->d_tape_k_bf16, ctx->d_tape_v_bf16)) != 0) return rc;
        const bool reuse_z1t = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                ctx->params[OQV7_PARAM_W_K1].is_linear_weight &&
                                ctx->params[OQV7_PARAM_W_V1].is_linear_weight);
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_full, c.d_k, c.d_z, ctx->d_tape_k_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_K1],
                ctx->params[OQV7_PARAM_W_K1].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_full, c.d_v, c.d_z, ctx->d_tape_v_bf16, z_out_hat_k, ctx->params[OQV7_PARAM_W_V1],
                ctx->params[OQV7_PARAM_W_V1].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                reuse_z1t ? ctx->fp8_a_tr : nullptr, reuse_z1t ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)M_full * c.d_k * sizeof(float), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)M_full * c.d_v * sizeof(float), ctx->stream));
        if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
        }
        *acc_bwd_ga += (double)M_full * 4.0 * (double)(c.d_k * c.d_z + c.d_v * c.d_z);
    }

    if (fast_d256) {
        k_ode_softcap_bwd_d256<<<(M_cur + 7) / 8, 256, 0, ctx->stream>>>(
            M_cur, c.settle_eps, need_z_out_hat ? 1 : 0,
            z_in_k, z_mem_k, nullptr, nullptr, nullptr,
            dz_norm_k, z_norm_k, settle_k,
            z_carry_in, ctx->d_settle_tmp,
            z_next_k, inv_rms_out_k, ctx->d_z_out_hat_tmp,
            ctx->d_cand_pre_tmp, ctx->d_gate_pre_tmp, ctx->d_z_mem_tmp, z_in_out,
            cand_pre_k, gate_pre_k
        );
    } else {
        if (need_z_out_hat) {
            k_rms_norm_bwd_accum<<<M_cur, 256, 0, ctx->stream>>>(
                z_next_k, inv_rms_out_k, ctx->d_z_out_hat_tmp,
                const_cast<__nv_bfloat16*>(z_carry_in), M_cur, c.d_z, c.d_z
            );
        }
        k_ode_softcap_bwd<<<M_cur, 256, 0, ctx->stream>>>(
            M_cur, c.d_z, c.settle_eps,
            z_in_k, z_mem_k, cand_k, gate_k, dz_k,
            dz_norm_k, z_norm_k, settle_k,
            z_carry_in, ctx->d_settle_tmp,
            ctx->d_cand_pre_tmp, ctx->d_gate_pre_tmp, ctx->d_z_mem_tmp, z_in_out
        );
    }

    SelMoeOverride ov{};
    const SelMoeOverride* ov_ptr = nullptr;
    if (compacted) {
        ov.moe_cap = M_cur * c.top_k_exp;
        ov.cnt_k = sw.sel_moe_cnt;
        ov.off_k = sw.sel_moe_off;
        ov.pad_off_k = sw.sel_moe_pad_off;
        ov.perm_tok_k = sw.sel_moe_perm_tok;
        ov.top_idx_k = sw.sel_moe_top_idx;
        ov.perm_slot_k = sw.sel_moe_perm_slot;
        ov.top_sig_k = sw.sel_moe_top_sig;
        ov.top_w_k = sw.sel_moe_top_w;
        ov.gu_pre_perm_k = sw.sel_moe_gu_pre;
        ov.out_perm_k = sw.sel_moe_out_perm;
        ov.h_fp8_k = sw.sel_moe_h_fp8;
        ov.s_h_k = sw.sel_moe_s_h;
        ov.s_h_mx_k = sw.sel_moe_s_h_mx;
        ov_ptr = &ov;
    }

    const bool do_packed_gsh_b = (ctx->use_packed_gsh && prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                  can_use_fp8(ctx, M_cur, 512, ctx->d_inp_pad, ctx->gsh_tmp_bf16, inp_k, prec));
    if (do_packed_gsh_b) {
        const int sm_sh = get_sm_count();
        const int sh_g = std::max(1, std::min((M_cur + 7) / 8, sm_sh * 4));
        k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, nullptr);
        k_swiglu_fwd_amax<<<sh_g, 256, 0, ctx->stream>>>(M_cur, c.d_shared, sh_gu_pre_k, ctx->sh_h_tmp, ctx->fp8_amax_a);
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_cur, c.d_z, c.d_shared,
                ctx->d_cand_pre_tmp, ctx->sh_h_tmp, ctx->params[OQV7_PARAM_W_SH2],
                ctx->params[OQV7_PARAM_W_SH2].grad, ctx->params[OQV7_PARAM_B_SH2].grad,
                ctx->d_sh_h_tmp, 0, prec, nullptr, nullptr, false, false, true)) != 0) return rc;
        const int pk_grid = std::max(1, std::min((M_cur + 7) / 8, sm_sh * 4));
        k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_amax_b);
        if (c.d_shared == 128 && is_aligned(sh_gu_pre_k, 16u) && is_aligned(ctx->d_sh_h_tmp, 16u) && is_aligned(ctx->d_sh_gu_pre_tmp, 16u)) {
            k_swiglu_bwd_amax_dgsh_d256<<<pk_grid, 256, 0, ctx->stream>>>(
                M_cur, ctx->d_inp_pad, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp,
                inp_k, ctx->d_gate_pre_tmp,
                ctx->params[OQV7_PARAM_B_G].grad, ctx->params[OQV7_PARAM_B_SH1].grad,
                ctx->fp8_amax_a, ctx->fp8_amax_b
            );
        } else {
            k_swiglu_bwd<<<grid_swiglu(M_cur, c.d_shared, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp), 256, 0, ctx->stream>>>(
                M_cur, c.d_shared, sh_gu_pre_k, ctx->d_sh_h_tmp, ctx->d_sh_gu_pre_tmp
            );
            k_amax_dgsh_bwd_only<<<pk_grid, 256, 0, ctx->stream>>>(
                M_cur, ctx->d_inp_pad, inp_k, ctx->d_gate_pre_tmp, ctx->d_sh_gu_pre_tmp,
                ctx->params[OQV7_PARAM_B_G].grad, ctx->params[OQV7_PARAM_B_SH1].grad,
                ctx->fp8_amax_a, ctx->fp8_amax_b
            );
        }
        k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a, ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b);
        k_quant_transpose_bf16_to_fp8<<<grid_transpose(M_cur, ctx->d_inp_pad), 128, 0, ctx->stream>>>(inp_k, ctx->fp8_a_tr, M_cur, ctx->d_inp_pad, ctx->fp8_inv_a);
        k_quant_tr_concat256_bwd<false><<<grid_transpose(M_cur, 512), 128, 0, ctx->stream>>>(
            M_cur, T, 512, ctx->d_gate_pre_tmp, ctx->d_sh_gu_pre_tmp, nullptr, nullptr, ctx->fp8_inv_b, ctx->fp8_b, ctx->fp8_b_tr
        );
        rc = launch_lt_matmul(ctx, ctx->d_inp_pad, 512, M_cur, ctx->fp8_a_tr, M_cur, CUBLAS_OP_T, ctx->fp8_b_tr, M_cur, CUBLAS_OP_N,
                              ctx->dw_gsh_tmp_f32, ctx->d_inp_pad, CUDA_R_8F_E4M3, CUDA_R_32F, ctx->fp8_scale_a, ctx->fp8_scale_b, OSAI_QUARTZ_V7_PREC_FP8 + 10, false);
        if (rc == -42) {
            if ((rc = launch_lt_matmul(ctx, ctx->d_inp_pad, 512, M_cur, ctx->fp8_a_tr, M_cur, CUBLAS_OP_T, ctx->fp8_b_tr, M_cur, CUBLAS_OP_N,
                                       ctx->lin_tmp_bf16, ctx->d_inp_pad, CUDA_R_8F_E4M3, CUDA_R_16BF, ctx->fp8_scale_a, ctx->fp8_scale_b, OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
            const size_t n0 = (size_t)256 * ctx->d_inp_pad;
            k_accum_bf16_to_f32<<<(int)(((n0 >> 2) + 258u) / 256u), 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_G].grad, ctx->lin_tmp_bf16, n0);
            k_accum_bf16_to_f32<<<(int)(((n0 >> 2) + 258u) / 256u), 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_SH1].grad, ctx->lin_tmp_bf16 + n0, n0);
        } else if (rc > 0) return rc;
        else {
            const size_t n0 = (size_t)256 * ctx->d_inp_pad;
            const size_t nt = ((n0 & 3u) == 0u) ? ((n0 * 2) >> 2) : (n0 * 2);
            k_split_accum_dw_parts_f32<<<(int)((nt + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->dw_gsh_tmp_f32, ctx->params[OQV7_PARAM_W_G].grad, n0, ctx->params[OQV7_PARAM_W_SH1].grad, n0, nullptr, 0
            );
        }
        if ((rc = launch_lt_matmul(ctx, ctx->d_inp_pad, M_cur, 512, ctx->w_gsh_fp8_t, 512, CUBLAS_OP_T, ctx->fp8_b, 512, CUBLAS_OP_N,
                                   ctx->d_inp_pad_tmp, ctx->d_inp_pad, CUDA_R_8F_E4M3, CUDA_R_16BF, ctx->w_gsh_scale, ctx->fp8_scale_b, OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
        if ((rc = moe_bwd_tick(ctx, k, M_cur, inp_k, sh_gu_pre_k, ctx->d_cand_pre_tmp, ctx->d_inp_pad_tmp, prec, nullptr, nullptr, true, true, ov_ptr)) != 0) return rc;
    } else {
        const bool cache_inp_tr = (prec == OSAI_QUARTZ_V7_PREC_FP8 && c.d_shared > 0 &&
                                   ctx->params[OQV7_PARAM_W_G].is_linear_weight &&
                                   ctx->params[OQV7_PARAM_W_SH1].is_linear_weight &&
                                   can_use_fp8(ctx, M_cur, c.d_z, ctx->d_inp_pad, ctx->d_gate_pre_tmp, inp_k, prec));
        if (cache_inp_tr) {
            quant_act_transpose_into(ctx, inp_k, M_cur, ctx->d_inp_pad, ctx->act_fp8_inp_tr, ctx->act_amax_inp, ctx->act_scale_inp, ctx->act_inv_inp);
        }
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_cur, c.d_z, ctx->d_inp_pad,
                ctx->d_gate_pre_tmp, inp_k, ctx->params[OQV7_PARAM_W_G],
                ctx->params[OQV7_PARAM_W_G].grad, ctx->params[OQV7_PARAM_B_G].grad,
                ctx->d_inp_pad_tmp, 0, prec,
                cache_inp_tr ? ctx->act_fp8_inp_tr : nullptr, cache_inp_tr ? ctx->act_scale_inp : nullptr, false)) != 0) return rc;
        if ((rc = moe_bwd_tick(ctx, k, M_cur, inp_k, sh_gu_pre_k, ctx->d_cand_pre_tmp, ctx->d_inp_pad_tmp, prec,
                               cache_inp_tr ? ctx->act_fp8_inp_tr : nullptr, cache_inp_tr ? ctx->act_scale_inp : nullptr, false, true, ov_ptr)) != 0) return rc;
    }
    if (compacted && use_d_n_sel_guard) {
        qv7_selbwd::k_sb_zero_tail_bf16<<<(M_cur + 7) / 8, 256, 0, ctx->stream>>>(M_cur, d_n_sel_ptr, ctx->d_inp_pad, ctx->d_inp_pad_tmp);
    }

    if (!fast_d256) {
        k_rms_norm_bwd_accum<<<M_cur, 256, 0, ctx->stream>>>(
            z_mem_k, inv_rms_zm_k, ctx->d_inp_pad_tmp, ctx->d_z_mem_tmp, M_cur, c.d_z, ctx->d_inp_pad
        );
    }
    k_scale_slice_f32<<<(M_cur + 255) / 256, 256, 0, ctx->stream>>>(
        d_eff_k, ctx->d_effort_scaled_tmp, eff_ls, d_sp, M_cur
    );
    if (fast_d256) {
        const int sm = get_sm_count();
        const int ma_grid = std::max(1, std::min((M_cur + 7) / 8, sm * 4));
        k_mem_assim_bwd_d256<<<ma_grid, 256, 0, ctx->stream>>>(
            M_cur, c.d_phase, k, c.k_ref_phase,
            ctx->d_z_mem_tmp, z_hat_k, ep_proj_k, lt_proj_k, nullptr,
            eff_k, ctx->d_effort_scaled_tmp, ctx->params[OQV7_PARAM_W_E].f32,
            z_in_out, ctx->d_g_mem_pre_tmp, ctx->d_ep_proj_tmp, ctx->d_lt_proj_tmp,
            nullptr, ctx->params[OQV7_PARAM_W_E].grad, ctx->params[OQV7_PARAM_B_E].grad,
            z_mem_k, inv_rms_zm_k, ctx->d_inp_pad_tmp, ctx->d_inp_pad,
            g_mem_pre_k, ctx->d_eff_logit_tmp
        );
    } else {
        k_mem_assim_bwd<<<M_cur, 256, 0, ctx->stream>>>(
            M_cur, c.d_z, c.d_phase, k, c.k_ref_phase,
            ctx->d_z_mem_tmp, z_hat_k, ep_proj_k, lt_proj_k, g_mem_k,
            eff_k, ctx->d_effort_scaled_tmp, ctx->params[OQV7_PARAM_W_E].f32,
            z_in_out, ctx->d_g_mem_pre_tmp, ctx->d_ep_proj_tmp, ctx->d_lt_proj_tmp,
            ctx->d_zhat_tmp, ctx->params[OQV7_PARAM_W_E].grad, ctx->params[OQV7_PARAM_B_E].grad
        );
    }

    const bool do_packed_q3_b = (ctx->use_packed_q3 && prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                 can_use_fp8(ctx, M_cur, 768, ctx->d_q_in_pad, ctx->q3_tmp_bf16, q_in_k, prec));
    const bool cache_qin_tr = (!do_packed_q3_b && prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                               ctx->params[OQV7_PARAM_W_GMEM].is_linear_weight &&
                               ctx->params[OQV7_PARAM_W_QLT].is_linear_weight &&
                               ctx->params[OQV7_PARAM_W_QEP].is_linear_weight &&
                               can_use_fp8(ctx, M_cur, c.d_z, ctx->d_q_in_pad, ctx->d_g_mem_pre_tmp, q_in_k, prec));
    if (!do_packed_q3_b) {
        if (cache_qin_tr) {
            quant_act_transpose_into(ctx, q_in_k, M_cur, ctx->d_q_in_pad, ctx->act_fp8_qin_tr, ctx->act_amax_qin, ctx->act_scale_qin, ctx->act_inv_qin);
        }
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_cur, c.d_z, ctx->d_q_in_pad,
                ctx->d_g_mem_pre_tmp, q_in_k, ctx->params[OQV7_PARAM_W_GMEM],
                ctx->params[OQV7_PARAM_W_GMEM].grad, ctx->params[OQV7_PARAM_B_GMEM].grad,
                ctx->d_q_in_pad_tmp, 0, prec,
                cache_qin_tr ? ctx->act_fp8_qin_tr : nullptr, cache_qin_tr ? ctx->act_scale_qin : nullptr, false)) != 0) return rc;
    }

    if ((rc = linear_bwd_dw_dx_prequant(
            ctx, M_cur, c.d_z, c.d_lt,
            ctx->d_lt_proj_tmp, r_lt_k, ctx->params[OQV7_PARAM_W_LT_OUT],
            ctx->params[OQV7_PARAM_W_LT_OUT].grad, nullptr,
            ctx->d_rlt_raw_tmp, 0, prec)) != 0) return rc;
    if (use_ltm_k_part) {
        if (use_ltm_v_part) {
            constexpr int kLtmTokCtaV = 32;
            dim3 g_lt((unsigned int)((M_cur + kLtmTokCtaV - 1) / kLtmTokCtaV), (unsigned int)c.h_lt);
            qv7_ltm::k_ltm_sparse_bwd_coalesced_dp32<32, kLtmTokCtaV, kLtmKeyParts - 1, kLtmValParts - 1, 32, 64, true><<<g_lt, 256, 0, ctx->stream>>>(
                M_cur, c.h_lt, c.ltm_grid, c.ltm_top_m, q_lt_k,
                ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16, ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                ltm_slot_k, ltm_i_k, ltm_j_k, ltm_w_k,
                ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                ctx->d_ltm_k1_parts, ctx->d_ltm_k2_parts, ctx->d_ltm_v_parts, ctx->ltm_row_touched
            );
        } else if (ctx->d_v_lt == 64) {
            constexpr int kLtmTokCta = 64;
            dim3 g_lt((unsigned int)((M_cur + kLtmTokCta - 1) / kLtmTokCta), (unsigned int)c.h_lt);
            qv7_ltm::k_ltm_sparse_bwd_coalesced_dp32<64, kLtmTokCta, kLtmKeyParts - 1, 0, 32, 32, false><<<g_lt, 256, 0, ctx->stream>>>(
                M_cur, c.h_lt, c.ltm_grid, c.ltm_top_m, q_lt_k,
                ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16, ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                ltm_slot_k, ltm_i_k, ltm_j_k, ltm_w_k,
                ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                ctx->d_ltm_k1_parts, ctx->d_ltm_k2_parts, ctx->params[OQV7_PARAM_LTM_VMEM].grad, ctx->ltm_row_touched
            );
        } else {
            constexpr int kLtmTokCta = 64;
            dim3 g_lt((unsigned int)((M_cur + kLtmTokCta - 1) / kLtmTokCta), (unsigned int)c.h_lt);
            qv7_ltm::k_ltm_sparse_bwd_coalesced_dp32<32, kLtmTokCta, kLtmKeyParts - 1, 0, 32, 32, false><<<g_lt, 256, 0, ctx->stream>>>(
                M_cur, c.h_lt, c.ltm_grid, c.ltm_top_m, q_lt_k,
                ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16, ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                ltm_slot_k, ltm_i_k, ltm_j_k, ltm_w_k,
                ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                ctx->d_ltm_k1_parts, ctx->d_ltm_k2_parts, ctx->params[OQV7_PARAM_LTM_VMEM].grad, ctx->ltm_row_touched
            );
        }
    } else {
        if ((rc = osai_quartz_v7_ltm_sparse_bwd(
                ctx, M_cur, c.h_lt, c.ltm_grid, ctx->d_pk_h, ctx->d_v_lt, c.ltm_top_m, q_lt_k,
                ctx->params[OQV7_PARAM_LTM_K1].bf16, ctx->params[OQV7_PARAM_LTM_K2].bf16, ctx->params[OQV7_PARAM_LTM_VMEM].bf16,
                ltm_slot_k, ltm_i_k, ltm_j_k, ltm_w_k,
                ctx->d_rlt_raw_tmp, ctx->d_qlt_tmp,
                ctx->params[OQV7_PARAM_LTM_K1].grad, ctx->params[OQV7_PARAM_LTM_K2].grad, ctx->params[OQV7_PARAM_LTM_VMEM].grad,
                ctx->ltm_row_touched)) != 0) return rc;
    }
    if (!do_packed_q3_b) {
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_cur, c.d_k, ctx->d_q_in_pad,
                ctx->d_qlt_tmp, q_in_k, ctx->params[OQV7_PARAM_W_QLT],
                ctx->params[OQV7_PARAM_W_QLT].grad, nullptr, ctx->d_q_in_pad_tmp, 1, prec,
                cache_qin_tr ? ctx->act_fp8_qin_tr : nullptr, cache_qin_tr ? ctx->act_scale_qin : nullptr, false)) != 0) return rc;
    }

    if ((rc = linear_bwd_dw_dx_prequant(
            ctx, M_cur, c.d_z, c.d_v,
            ctx->d_ep_proj_tmp, r_ep_k, ctx->params[OQV7_PARAM_W_EP_OUT],
            ctx->params[OQV7_PARAM_W_EP_OUT].grad, nullptr,
            ctx->d_rep_tmp, 0, prec, nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;

    int ep_toks_counted = M_cur;
    if (compacted) {
        /* Fast zero-contention Tensor-Core episodic backward via scatter -> TC ep_bwd -> gather!
         * Eliminates 8.4M contending FP32 global atomics; honestly counts FULL M_full episodic bwd FLOPs!
         */
        OQ7_CUDA_CHECK(cudaMemsetAsync(sw.ep_d_out_full, 0, (size_t)M_full * c.d_v * sizeof(__nv_bfloat16), ctx->stream));
        qv7_selbwd::k_sb_scatter_bf16_rows<<<(M_cur + 7) / 8, 256, 0, ctx->stream>>>(
            M_cur, d_n_sel_ptr, c.d_v, sw.sel_idx, ctx->d_rep_tmp, sw.ep_d_out_full
        );
        if ((rc = osai_quartz_v7_subquad_episodic_bwd(
                ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                c.window_size, c.landmark_stride, c.landmark_top_m, c.ep_mode,
                ctx->tk_q_ep + k_bt_k, active_k, active_v, active_lk, active_lv,
                ctx->params[OQV7_PARAM_LOG_DECAY].f32, ctx->params[OQV7_PARAM_B_NULL].f32,
                ctx->tk_r_ep + k_bt_v, ctx->tk_ep_stat + k_bt * c.h_ep,
                c.landmark_top_m > 0 ? (ctx->tk_ep_land_idx + k_bt_epm) : nullptr,
                sw.ep_d_out_full, sw.ep_d_q_full,
                ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                ctx->d_land_k_f32, ctx->d_land_v_f32,
                ctx->params[OQV7_PARAM_LOG_DECAY].grad, ctx->params[OQV7_PARAM_B_NULL].grad)) != 0) return rc;
        qv7_selbwd::k_sb_gather_bf16_rows<<<(M_cur + 7) / 8, 256, 0, ctx->stream>>>(
            M_cur, d_n_sel_ptr, c.d_k, sw.sel_idx, sw.ep_d_q_full, ctx->d_qep_tmp
        );
        ep_toks_counted = M_full;
        *acc_bwd_ov += (double)M_cur * (double)(c.d_v + c.d_k);
    } else {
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
                ctx->params[OQV7_PARAM_LOG_DECAY].grad, ctx->params[OQV7_PARAM_B_NULL].grad)) != 0) return rc;
    }

    if (do_packed_q3_b) {
        const int sm = get_sm_count();
        const int pk_grid = std::max(1, std::min((M_cur + 7) / 8, sm * 4));
        k_reset_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_amax_b);
        if (compacted) {
            /* Compacted rows are non-contiguous in original T -> invert RoPE via sel_idx, then run plain amax+concat! */
            const size_t tot_r = (size_t)M_cur * c.h_ep * (ctx->d_k_h_ep >> 1);
            qv7_selbwd::k_sb_rope_half_sel<<<(int)((tot_r + 255u) / 256u), 256, 0, ctx->stream>>>(
                M_cur, d_n_sel_ptr, T, c.h_ep, ctx->d_k_h_ep, 1, sw.sel_idx, ctx->rope_inv_freq, ctx->d_qep_tmp
            );
            k_amax_bf16_single<<<grid_1d((size_t)M_cur * ctx->d_q_in_pad), 256, 0, ctx->stream>>>(q_in_k, (size_t)M_cur * ctx->d_q_in_pad, ctx->fp8_amax_a);
            k_amax_bf16_single<<<grid_1d((size_t)M_cur * 256u), 256, 0, ctx->stream>>>(ctx->d_qep_tmp, (size_t)M_cur * 256u, ctx->fp8_amax_b);
            k_amax_bf16_single<<<grid_1d((size_t)M_cur * 256u), 256, 0, ctx->stream>>>(ctx->d_qlt_tmp, (size_t)M_cur * 256u, ctx->fp8_amax_b);
            k_amax_bf16_single<<<grid_1d((size_t)M_cur * 256u), 256, 0, ctx->stream>>>(ctx->d_g_mem_pre_tmp, (size_t)M_cur * 256u, ctx->fp8_amax_b);
            k_col_sum_bf16_to_f32<<<grid_col_sum(M_cur, c.d_z), 256, 0, ctx->stream>>>(ctx->d_g_mem_pre_tmp, ctx->params[OQV7_PARAM_B_GMEM].grad, M_cur, c.d_z);
            k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a, ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b);
            k_quant_transpose_bf16_to_fp8<<<grid_transpose(M_cur, ctx->d_q_in_pad), 128, 0, ctx->stream>>>(q_in_k, ctx->fp8_a_tr, M_cur, ctx->d_q_in_pad, ctx->fp8_inv_a);
            k_quant_tr_concat256_bwd<false><<<grid_transpose(M_cur, 768), 128, 0, ctx->stream>>>(
                M_cur, T, 768, ctx->d_qep_tmp, ctx->d_qlt_tmp, ctx->d_g_mem_pre_tmp, nullptr, ctx->fp8_inv_b, ctx->fp8_b, ctx->fp8_b_tr
            );
        } else {
            k_amax_dq3_rope_bwd_d256<<<pk_grid, 256, 0, ctx->stream>>>(
                M_cur, T, ctx->d_q_in_pad, q_in_k, ctx->d_qep_tmp, ctx->d_qlt_tmp, ctx->d_g_mem_pre_tmp,
                ctx->rope_inv_freq, ctx->params[OQV7_PARAM_B_GMEM].grad, ctx->fp8_amax_a, ctx->fp8_amax_b
            );
            k_finalize_fp8_scales<<<1, 32, 0, ctx->stream>>>(ctx->fp8_amax_a, ctx->fp8_scale_a, ctx->fp8_inv_a, ctx->fp8_amax_b, ctx->fp8_scale_b, ctx->fp8_inv_b);
            k_quant_transpose_bf16_to_fp8<<<grid_transpose(M_cur, ctx->d_q_in_pad), 128, 0, ctx->stream>>>(q_in_k, ctx->fp8_a_tr, M_cur, ctx->d_q_in_pad, ctx->fp8_inv_a);
            k_quant_tr_concat256_bwd<true><<<grid_transpose(M_cur, 768), 128, 0, ctx->stream>>>(
                M_cur, T, 768, ctx->d_qep_tmp, ctx->d_qlt_tmp, ctx->d_g_mem_pre_tmp, ctx->rope_inv_freq, ctx->fp8_inv_b, ctx->fp8_b, ctx->fp8_b_tr
            );
        }
        rc = launch_lt_matmul(ctx, ctx->d_q_in_pad, 768, M_cur, ctx->fp8_a_tr, M_cur, CUBLAS_OP_T, ctx->fp8_b_tr, M_cur, CUBLAS_OP_N,
                              ctx->dw_q3_tmp_f32, ctx->d_q_in_pad, CUDA_R_8F_E4M3, CUDA_R_32F, ctx->fp8_scale_a, ctx->fp8_scale_b, OSAI_QUARTZ_V7_PREC_FP8 + 10, false);
        const size_t n0 = (size_t)256 * ctx->d_q_in_pad;
        if (rc == -42) {
            if ((rc = launch_lt_matmul(ctx, ctx->d_q_in_pad, 768, M_cur, ctx->fp8_a_tr, M_cur, CUBLAS_OP_T, ctx->fp8_b_tr, M_cur, CUBLAS_OP_N,
                                       ctx->lin_tmp_bf16, ctx->d_q_in_pad, CUDA_R_8F_E4M3, CUDA_R_16BF, ctx->fp8_scale_a, ctx->fp8_scale_b, OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
            const int gb = (int)(((n0 >> 2) + 258u) / 256u);
            k_accum_bf16_to_f32<<<gb, 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_QEP].grad, ctx->lin_tmp_bf16, n0);
            k_accum_bf16_to_f32<<<gb, 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_QLT].grad, ctx->lin_tmp_bf16 + n0, n0);
            k_accum_bf16_to_f32<<<gb, 256, 0, ctx->stream>>>(ctx->params[OQV7_PARAM_W_GMEM].grad, ctx->lin_tmp_bf16 + n0 * 2, n0);
        } else if (rc > 0) return rc;
        else {
            const size_t nt = ((n0 & 3u) == 0u) ? ((n0 * 3) >> 2) : (n0 * 3);
            k_split_accum_dw_parts_f32<<<(int)((nt + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->dw_q3_tmp_f32,
                ctx->params[OQV7_PARAM_W_QEP].grad, n0,
                ctx->params[OQV7_PARAM_W_QLT].grad, n0,
                ctx->params[OQV7_PARAM_W_GMEM].grad, n0
            );
        }
        if ((rc = launch_lt_matmul(ctx, ctx->d_q_in_pad, M_cur, 768, ctx->w_q3_fp8_t, 768, CUBLAS_OP_T, ctx->fp8_b, 768, CUBLAS_OP_N,
                                   ctx->d_q_in_pad_tmp, ctx->d_q_in_pad, CUDA_R_8F_E4M3, CUDA_R_16BF, ctx->w_q3_scale, ctx->fp8_scale_b, OSAI_QUARTZ_V7_PREC_FP8)) != 0) return rc;
    } else {
        if (compacted) {
            const size_t tot_r = (size_t)M_cur * c.h_ep * (ctx->d_k_h_ep >> 1);
            qv7_selbwd::k_sb_rope_half_sel<<<(int)((tot_r + 255u) / 256u), 256, 0, ctx->stream>>>(
                M_cur, d_n_sel_ptr, T, c.h_ep, ctx->d_k_h_ep, 1, sw.sel_idx, ctx->rope_inv_freq, ctx->d_qep_tmp
            );
        } else {
            if ((rc = osai_quartz_v7_rope_half(ctx, B, T, c.h_ep, ctx->d_k_h_ep, ctx->d_qep_tmp, 1)) != 0) return rc;
        }
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, M_cur, c.d_k, ctx->d_q_in_pad,
                ctx->d_qep_tmp, q_in_k, ctx->params[OQV7_PARAM_W_QEP],
                ctx->params[OQV7_PARAM_W_QEP].grad, nullptr, ctx->d_q_in_pad_tmp, 1, prec,
                cache_qin_tr ? ctx->act_fp8_qin_tr : nullptr, cache_qin_tr ? ctx->act_scale_qin : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
    }

    if (fast_d256) {
        k_rms_norm_bwd_accum_d256<<<(M_cur + 7) / 8, 256, 0, ctx->stream>>>(
            z_in_k, inv_rms_z_k, ctx->d_q_in_pad_tmp, z_in_out, M_cur, ctx->d_q_in_pad,
            ctx->d_eff_logit_tmp, ctx->params[OQV7_PARAM_W_E].f32
        );
    } else {
        k_add_slice_bf16<<<(int)(((size_t)M_cur * c.d_z + 255u) / 256u), 256, 0, ctx->stream>>>(
            M_cur, c.d_z, ctx->d_q_in_pad, c.d_z, ctx->d_zhat_tmp, ctx->d_q_in_pad_tmp
        );
        k_rms_norm_bwd_accum<<<M_cur, 256, 0, ctx->stream>>>(
            z_in_k, inv_rms_z_k, ctx->d_zhat_tmp, z_in_out, M_cur, c.d_z, c.d_z
        );
    }

    ctx->sel_stats.tick_exec_count[k] += 1;
    ctx->sel_stats.lin_bwd_toks += (uint64_t)M_cur;
    ctx->sel_stats.moe_bwd_toks += (uint64_t)M_cur;
    ctx->sel_stats.ep_bwd_toks += (uint64_t)ep_toks_counted;
    ctx->sel_stats.ltm_bwd_toks += (uint64_t)M_cur;
    *out_counted_body_toks += M_cur;
    if (ep_toks_counted > M_cur) {
        double d_ep_extra = selbwd_ep_fwd_flops_per_tok(c, T) * 2.0 * (double)(ep_toks_counted - M_cur);
        *acc_bwd_ga += d_ep_extra;
    }
    return 0;
}

int backward_selbwd_impl(
    OsaiQuartzV7Ctx* ctx, int B, int T, float loss_scale_override,
    const OsaiQuartzV7StepParams* d_sp, bool allow_host_sync_pop
) {
    const OsaiQuartzV7Config& c = ctx->cfg;
    const OsaiQuartzV7SelBwdConfig& sb = ctx->sel_cfg;
    const int BT = B * T;
    const int prec = c.precision;
    const int n_chunks = T / c.landmark_stride;
    const size_t land_bc = (size_t)B * (size_t)n_chunks;
    const int halt_k0 = (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind;
    const int k_post = (c.k_bind2 > 0) ? c.k_bind2 : (c.k_bind > 0 ? c.k_bind : 0);
    int rc = 0;

    if (!ctx->sel_ws.allocated && (rc = selbwd_alloc_ws(ctx)) != 0) return rc;
    qv7_selbwd::SelWorkspace& sw = ctx->sel_ws;
    ctx->last_sel_bt = BT;
    ctx->last_sel_k_max = c.k_max;

    float loss_scale = loss_scale_override;
    if (!d_sp && loss_scale <= 0.0f) {
        if (ctx->last_active_tokens <= 0) return 0;
        loss_scale = 1.0f / (float)ctx->last_active_tokens;
    }

    uint32_t tick_mask = ctx->sel_cur_tick_mask;
    const bool is_rr_full = (sb.mode == OSAI_QUARTZ_V7_SELBWD_STRAT_TICK &&
                             sb.strat_mode == OSAI_QUARTZ_V7_STRAT_RR &&
                             ctx->sel_cur_variant == 1 && sb.bwd_ticks < c.k_max);
    const bool is_geom = (sb.mode == OSAI_QUARTZ_V7_SELBWD_STRAT_TICK &&
                          sb.strat_mode == OSAI_QUARTZ_V7_STRAT_GEOM);
    const bool is_two_bucket = (sb.mode == OSAI_QUARTZ_V7_SELBWD_STRAT_TICK &&
                                sb.strat_mode == OSAI_QUARTZ_V7_STRAT_TWO_BUCKET);
    const bool use_tok_sel = (sb.mode == OSAI_QUARTZ_V7_SELBWD_POST_TAPE_TOK) ||
                             (sb.mode == OSAI_QUARTZ_V7_SELBWD_STACKED && sb.use_tok_in_s5 == 1);
    const bool use_pop_mask = (sb.mode == OSAI_QUARTZ_V7_SELBWD_POP_MASK) ||
                              (sb.mode == OSAI_QUARTZ_V7_SELBWD_STACKED && sb.use_tok_in_s5 == 2);

    const float rr_p = std::max(0.02f, std::min(1.0f, ctx->sel_cur_rr_p));
    const int k_base = std::max(1, std::min(c.k_max, sb.bwd_ticks > 0 ? sb.bwd_ticks : 2));
    const bool run_echo = ((tick_mask & 1u) != 0u);
    const int first_active_k = __builtin_ctz(tick_mask);

    /* Zero carries & partitioned LTM accumulators */
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_raw_carry_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_carry_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
    if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
    }
    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_carry, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
    OQ7_CUDA_CHECK(cudaMemsetAsync(sw.bridge_dz_seed, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));

    const size_t ltm_k_elems = (size_t)c.h_lt * (size_t)c.ltm_grid * 32u;
    const size_t ltm_v_elems = (size_t)ctx->ltm_rows * 32u;
    const bool use_ltm_k_part = (ctx->ltm_key_parts == kLtmKeyParts && ctx->d_ltm_k1_parts != nullptr &&
                                 ctx->d_ltm_k2_parts != nullptr && ctx->d_pk_h == 32 &&
                                 (ctx->d_v_lt == 32 || ctx->d_v_lt == 64) &&
                                 is_aligned(ctx->params[OQV7_PARAM_LTM_VMEM].grad, 8u));
    const bool use_ltm_v_part = (use_ltm_k_part && ctx->ltm_val_parts == kLtmValParts &&
                                 ctx->d_ltm_v_parts != nullptr && ctx->d_v_lt == 32);
    if (use_ltm_k_part) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_k1_parts, 0, (size_t)ctx->ltm_key_parts * ltm_k_elems * sizeof(float), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_k2_parts, 0, (size_t)ctx->ltm_key_parts * ltm_k_elems * sizeof(float), ctx->stream));
    }
    if (use_ltm_v_part) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_ltm_v_parts, 0, (size_t)ctx->ltm_val_parts * ltm_v_elems * sizeof(float), ctx->stream));
    }

    qv7_selbwd::k_sb_bump_step<<<1, 32, 0, ctx->stream>>>(sw.d_rng_step);

    /* Compute FLOP unit costs for exact honest accounting. */
    double echo_f = 0, t1_f = 0, t2_f = 0, lin_f = 0, moe_f = 0, ep_f = 0, ltm_f = 0, oh_f = 0;
    selbwd_compute_model_unit_flops(ctx, T, &echo_f, &t1_f, &t2_f, &lin_f, &moe_f, &ep_f, &ltm_f, &oh_f);
    double bwd_ga = 0.0, bwd_ov = 0.0;
    int counted_oh_toks = 0, counted_body_toks = 0;

    /* Compute active OutHead mask & optional CE renormalization. */
    uint32_t active_oh_mask = 0u;
    for (int k = halt_k0; k < c.k_max; ++k) {
        const bool tick_on = ((tick_mask >> k) & 1u) != 0u;
        if (tick_on || sb.oh_mode == OSAI_QUARTZ_V7_SELOH_ALL) active_oh_mask |= (1u << k);
    }
    if (sb.ce_mode == OSAI_QUARTZ_V7_SELCE_RENORM && active_oh_mask != 0u && !is_rr_full && !is_geom && !is_two_bucket) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(sw.d_ce_mass_sum, 0, 2 * sizeof(float), ctx->stream));
        qv7_selbwd::k_sb_compute_ce_renorm<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
            BT, c.k_max, active_oh_mask, ctx->tk_p_ce, ctx->d_targets, sw.d_ce_mass_sum, sw.d_ce_renorm_scale
        );
        qv7_selbwd::k_sb_finalize_ce_renorm<<<1, 32, 0, ctx->stream>>>(sw.d_ce_mass_sum, sw.d_ce_renorm_scale);
        bwd_ov += (double)BT * (double)c.k_max * 2.0;
    } else {
        qv7_selbwd::k_sb_set_f32<<<1, 32, 0, ctx->stream>>>(sw.d_ce_renorm_scale, 1.0f);
    }

    /* Pre-select static BT_sel tokens ONCE per step for S3 / S5-S3 (zero redundant scoring across k>=3!). */
    int bt_sel_static = BT;
    if (use_tok_sel) {
        const float frac = std::max(0.05f, std::min(1.0f, sb.tok_bwd_frac > 0.0f ? sb.tok_bwd_frac : 0.50f));
        bt_sel_static = (int)(frac * (float)BT);
        bt_sel_static = (bt_sel_static + 63) & ~63;
        if (bt_sel_static < 64) bt_sel_static = std::min(BT, 64);
        if (bt_sel_static > BT) bt_sel_static = BT;
        const int g_1d = (BT + 255) / 256;
        if (sb.tok_policy == OSAI_QUARTZ_V7_TOKPOL_UNIFORM) {
            OQ7_CUDA_CHECK(cudaMemsetAsync(sw.tok_mask, 0, (size_t)BT * sizeof(uint8_t), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(sw.tok_w_full, 0, (size_t)BT * sizeof(float), ctx->stream));
            qv7_selbwd::k_sb_sample_uniform_direct<<<(bt_sel_static + 255) / 256, 256, 0, ctx->stream>>>(
                BT, bt_sel_static, sb.seed, sw.d_rng_step,
                sw.sel_idx, sw.sel_w, sw.tok_mask, sw.tok_w_full, sw.d_n_sel
            );
            bwd_ov += (double)bt_sel_static * 4.0;
        } else {
            const int target_top = (sb.tok_policy == OSAI_QUARTZ_V7_TOKPOL_STRAT_HT || sb.tok_policy == OSAI_QUARTZ_V7_TOKPOL_HAZARD) ? (bt_sel_static / 2) : bt_sel_static;
            OQ7_CUDA_CHECK(cudaMemsetAsync(sw.tok_hist, 0, qv7_selbwd::kHistBins * sizeof(uint32_t), ctx->stream));
            qv7_selbwd::k_sb_score_and_hist<<<g_1d, 256, 0, ctx->stream>>>(
                BT, c.k_max, halt_k0, active_oh_mask ? active_oh_mask : 0xFFFFFFFFu,
                sb.tok_policy, sb.seed, sw.d_rng_step,
                ctx->d_targets, ctx->tk_ce, ctx->tk_p_ce, ctx->tk_hazard, ctx->tk_survival, sw.tok_score, sw.tok_hist
            );
            qv7_selbwd::k_sb_hist_find_thr<<<1, 32, 0, ctx->stream>>>(
                target_top, sw.tok_hist, sw.tok_thr_bin, sw.tok_above_cnt, sw.tok_write_top, sw.tok_write_rem
            );
            qv7_selbwd::k_sb_partition_above<<<g_1d, 256, 0, ctx->stream>>>(
                BT, target_top, sb.tok_policy, bt_sel_static,
                sw.tok_score, sw.tok_thr_bin, sw.tok_write_top,
                sw.sel_idx, sw.sel_w, sw.tok_mask, sw.tok_w_full
            );
            qv7_selbwd::k_sb_partition_eq_and_rem<<<g_1d, 256, 0, ctx->stream>>>(
                BT, target_top, sb.tok_policy, bt_sel_static,
                sw.tok_score, sw.tok_thr_bin, sw.tok_write_top, sw.tok_write_rem,
                sw.sel_idx, sw.sel_w, sw.rem_indices, sw.tok_mask, sw.tok_w_full
            );
            if ((sb.tok_policy == OSAI_QUARTZ_V7_TOKPOL_STRAT_HT || sb.tok_policy == OSAI_QUARTZ_V7_TOKPOL_HAZARD) && bt_sel_static > target_top) {
                const int R = bt_sel_static - target_top;
                qv7_selbwd::k_sb_sample_rem_ht<<<(R + 255) / 256, 256, 0, ctx->stream>>>(
                    target_top, bt_sel_static, BT, sb.seed, sw.d_rng_step,
                    sw.tok_write_rem, sw.rem_indices, sw.sel_idx, sw.sel_w,
                    sw.tok_mask, sw.tok_w_full, sw.d_n_sel
                );
            } else {
                qv7_selbwd::k_sb_set_i32<<<1, 32, 0, ctx->stream>>>(sw.d_n_sel, bt_sel_static);
            }
            bwd_ov += (double)BT * 24.0;
        }
    }

    int pop_cap_bt = BT;
    if (sb.mode == OSAI_QUARTZ_V7_SELBWD_STACKED && use_pop_mask && sb.tok_bwd_frac > 0.0f && sb.tok_bwd_frac < 1.0f) {
        pop_cap_bt = (int)(sb.tok_bwd_frac * (float)BT);
        pop_cap_bt = (pop_cap_bt + 63) & ~63;
        if (pop_cap_bt < 64) pop_cap_bt = std::min(BT, 64);
        if (pop_cap_bt > BT) pop_cap_bt = BT;
    }

    /* Main backward tick loop (k = k_max - 1 down to 0). */
    const int k_rr_split = c.k_max - k_base;
    bool geom_s1 = false, geom_s2 = false, geom_s3 = false;
    bool rr_scaled = false;
    bool carry_is_compact_s3 = false;
    bool saw_post_t2_read = false;
    bool saw_post_t1_read = false;
    bool t2_written_by_loop = false;
    bool t1_written_by_loop = false;
    int prev_active_k = -1;

    if (use_tok_sel) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(sw.sel_d_z_carry, 0, (size_t)bt_sel_static * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
    }

    for (int k = c.k_max - 1; k >= 0; --k) {
        const size_t k_bt = (size_t)k * BT;
        const size_t k_bt_z = k_bt * c.d_z;
        const bool tick_on = ((tick_mask >> k) & 1u) != 0u;
        const bool write_t1 = (c.k_bind > 0 && k == c.k_bind - 1);
        const bool write_t2 = (c.k_bind2 > 0 && k == c.k_bind2 - 1);

        /* Exact multi-stage unbiased Russian Roulette scaling BEFORE descending past split points! */
        if (is_rr_full && !rr_scaled && k == k_rr_split - 1) {
            if ((rc = selbwd_reduce_ltm_parts(ctx, true)) != 0) return rc;
            if ((rc = selbwd_scale_all_grads_device(ctx, rr_p)) != 0) return rc;
            rr_scaled = true;
        }
        if (is_geom) {
            /* Survival q for L in {1,2,3,K} with p={0.45, 0.30, 0.125, 0.125}: q={1.0, 0.55, 0.25, 0.125} */
            if (!geom_s1 && k == c.k_max - 2) {
                if ((rc = selbwd_reduce_ltm_parts(ctx, true)) != 0) return rc;
                if ((rc = selbwd_scale_all_grads_device(ctx, 0.55f)) != 0) return rc;
                geom_s1 = true;
            }
            if (!geom_s2 && k == c.k_max - 3) {
                if ((rc = selbwd_reduce_ltm_parts(ctx, true)) != 0) return rc;
                if ((rc = selbwd_scale_all_grads_device(ctx, 0.25f / 0.55f)) != 0) return rc;
                geom_s2 = true;
            }
            if (!geom_s3 && k == c.k_max - 4) {
                if ((rc = selbwd_reduce_ltm_parts(ctx, true)) != 0) return rc;
                if ((rc = selbwd_scale_all_grads_device(ctx, 0.125f / 0.25f)) != 0) return rc;
                geom_s3 = true;
            }
        }

        if (!tick_on) {
            /* Keep halting gate W_pop / log_gamma / b_pop 100% accurately supervised on skipped ticks! */
            if (sb.keep_fire_grads && k >= halt_k0 && k + 1 < c.k_max) {
                k_scale_slice_f32<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
                    ctx->tk_d_h + k_bt, ctx->d_h_scaled_tmp, loss_scale, d_sp, BT
                );
                const int sm = get_sm_count();
                const int fg = std::max(1, std::min((BT + 7) / 8, sm * 4));
                qv7_selbwd::k_sb_fire_bwd_only_d256<<<fg, 256, 0, ctx->stream>>>(
                    BT, c.d_phase, k, c.k_ref_phase,
                    ctx->tk_z_out_hat + k_bt_z, ctx->tk_settle + k_bt,
                    ctx->tk_hazard + k_bt, ctx->d_h_scaled_tmp,
                    ctx->params[OQV7_PARAM_LOG_GAMMA].f32,
                    ctx->params[OQV7_PARAM_W_POP].grad,
                    ctx->params[OQV7_PARAM_LOG_GAMMA].grad,
                    ctx->params[OQV7_PARAM_B_POP].grad
                );
                ctx->sel_stats.fire_only_calls += 1;
                bwd_ov += (double)BT * 12.0;
            }
            /* Optional SELOH_ALL: even on skipped ticks, run OutHead bwd if explicitly requested. */
            if (sb.oh_mode == OSAI_QUARTZ_V7_SELOH_ALL && k >= halt_k0) {
                /* Rare ablation mode: simply zero body or use standard full tick only when requested. */
            }
            continue;
        }

        /* Non-contiguous gap damping for S1 ANCHOR / S2 TWO_BUCKET */
        if (prev_active_k >= 0 && prev_active_k > k + 1 && !use_tok_sel) {
            const int gap = prev_active_k - (k + 1);
            if (sb.bridge_neumann == 1 && ctx->use_fused_d256) {
                /* Damp d_z_carry in-place via (1 - g)^gap */
                qv7_selbwd::k_sb_bridge_accum_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                    BT, gap, 1, sb.bridge_alpha, ctx->d_z_carry,
                    ctx->tk_gate_pre + (size_t)(k + 1) * BT * c.d_z, sw.bridge_dz_tmp
                );
                OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_z_carry, sw.bridge_dz_tmp, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(sw.bridge_dz_tmp, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
                bwd_ov += (double)BT * c.d_z * 6.0;
            } else if (sb.bridge_neumann == 2) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_carry, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
            }
        }

        float tick_dw_mult = 1.0f;
        if (is_two_bucket) {
            tick_dw_mult = (k < 3) ? 3.0f : ((k_base <= 2) ? 5.0f : ((k_base == 3) ? 2.5f : (5.0f / 3.0f)));
        }

        const bool is_post_tape = (k >= k_post);
        const bool compact_this_tick = is_post_tape && ((use_tok_sel && bt_sel_static < BT) || use_pop_mask);

        if (compact_this_tick && use_pop_mask) {
            /* Dynamic S4 pop-survival compaction for tick k */
            OQ7_CUDA_CHECK(cudaMemsetAsync(sw.tok_write_alive, 0, sizeof(int32_t), ctx->stream));
            qv7_selbwd::k_sb_compact_pop_alive<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
                BT, k, c.k_max, pop_cap_bt, sb.pop_eps, sb.pop_mask_final,
                ctx->tk_survival + k_bt, ctx->tk_p_ce + k_bt, ctx->d_targets,
                sw.tok_write_alive, sw.sel_idx, sw.sel_w, sw.tok_mask, sw.tok_w_full
            );
            qv7_selbwd::k_sb_finalize_pop_count<<<1, 32, 0, ctx->stream>>>(
                pop_cap_bt, sw.tok_write_alive, sw.d_n_sel, sw.d_n_sel_pad, sw.d_alive_cnt_tk + k, sw.sel_idx, sw.sel_w
            );
            qv7_selbwd::k_sb_bump_alive_stat<<<1, 32, 0, ctx->stream>>>(
                sw.d_n_sel, sw.d_sel_stats_u64 + k, sw.d_sel_stats_u64 + 16 + k, BT
            );
            bwd_ov += (double)BT * 6.0;
            int m_launch = pop_cap_bt;
            bool guard_d_n_sel = true;
            if (allow_host_sync_pop && pop_cap_bt == BT) {
                /* Exact dynamic M_cur in --graph 0 for pure S4 wallclock savings! */
                OQ7_CUDA_CHECK(cudaMemcpyAsync(sw.h_n_sel_pin, sw.d_n_sel_pad, sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream));
                OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
                m_launch = *sw.h_n_sel_pin;
                if (m_launch <= 0) {
                    /* All tokens popped at tick k -> 0 work! */
                    continue;
                }
                if (m_launch > BT) m_launch = BT;
            }
            /* Save snapshot for parity verification */
            qv7_selbwd::k_sb_save_sel_info<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
                BT, k, sw.d_n_sel, sw.tok_mask, sw.tok_w_full, sw.sel_idx,
                sw.pop_mask_tk, sw.pop_w_tk, sw.pop_idx_tk, sw.d_alive_cnt_tk
            );
            /* Gather tick k's incoming d_z_carry from full buffer (preserving alive carry from k+1 if any). */
            qv7_selbwd::k_sb_gather_bf16_rows<<<(m_launch + 7) / 8, 256, 0, ctx->stream>>>(
                m_launch, sw.d_n_sel, c.d_z, sw.sel_idx, ctx->d_z_carry, sw.sel_d_z_carry
            );
            if ((rc = selbwd_run_one_tick(
                    ctx, k, B, T, BT, m_launch, true,
                    true, false, false, loss_scale, d_sp, tick_dw_mult,
                    use_ltm_k_part, use_ltm_v_part,
                    sw.sel_d_z_carry, ctx->d_z_in_tmp, guard_d_n_sel,
                    &bwd_ga, &bwd_ov, &counted_oh_toks, &counted_body_toks)) != 0) return rc;
            /* Scatter back updated d_z_in_tmp[0..n_sel-1] -> d_z_carry[sel_idx]. */
            qv7_selbwd::k_sb_scatter_bf16_rows<<<(m_launch + 7) / 8, 256, 0, ctx->stream>>>(
                m_launch, sw.d_n_sel, c.d_z, sw.sel_idx, ctx->d_z_in_tmp, ctx->d_z_carry
            );
            if (c.k_bind2 > 0 && k >= c.k_bind2) saw_post_t2_read = true;
            else if (c.k_bind > 0 && k >= c.k_bind) saw_post_t1_read = true;
        } else if (compact_this_tick && use_tok_sel) {
            /* Static BT_sel S3 compaction: 100% CUDA-Graph fast, zero D2H sync! */
            qv7_selbwd::k_sb_save_sel_info<<<(BT + 255) / 256, 256, 0, ctx->stream>>>(
                BT, k, sw.d_n_sel, sw.tok_mask, sw.tok_w_full, sw.sel_idx,
                sw.pop_mask_tk, sw.pop_w_tk, sw.pop_idx_tk, sw.d_alive_cnt_tk
            );
            qv7_selbwd::k_sb_bump_alive_stat<<<1, 32, 0, ctx->stream>>>(
                sw.d_n_sel, sw.d_sel_stats_u64 + k, sw.d_sel_stats_u64 + 16 + k, BT
            );
            __nv_bfloat16* z_out_buf = ctx->d_z_in_tmp;
            if ((rc = selbwd_run_one_tick(
                    ctx, k, B, T, BT, bt_sel_static, true,
                    true, false, false, loss_scale, d_sp, tick_dw_mult,
                    use_ltm_k_part, use_ltm_v_part,
                    sw.sel_d_z_carry, z_out_buf, false,
                    &bwd_ga, &bwd_ov, &counted_oh_toks, &counted_body_toks)) != 0) return rc;
            std::swap(sw.sel_d_z_carry, ctx->d_z_in_tmp);
            carry_is_compact_s3 = true;
            if (c.k_bind2 > 0 && k >= c.k_bind2) saw_post_t2_read = true;
            else if (c.k_bind > 0 && k >= c.k_bind) saw_post_t1_read = true;
        } else {
            /* Transition out of S3 compacted post-tape zone -> scatter compacted carry back to full d_z_carry! */
            if (carry_is_compact_s3) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_carry, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
                qv7_selbwd::k_sb_scatter_bf16_rows<<<(bt_sel_static + 7) / 8, 256, 0, ctx->stream>>>(
                    bt_sel_static, nullptr, c.d_z, sw.sel_idx, sw.sel_d_z_carry, ctx->d_z_carry
                );
                carry_is_compact_s3 = false;
                bwd_ov += (double)bt_sel_static * c.d_z;
            }
            if ((rc = selbwd_run_one_tick(
                    ctx, k, B, T, BT, BT, false,
                    true, write_t1, write_t2, loss_scale, d_sp, tick_dw_mult,
                    use_ltm_k_part, use_ltm_v_part,
                    ctx->d_z_carry, ctx->d_z_in_tmp, false,
                    &bwd_ga, &bwd_ov, &counted_oh_toks, &counted_body_toks)) != 0) return rc;
            std::swap(ctx->d_z_carry, ctx->d_z_in_tmp);
            if (write_t2) t2_written_by_loop = true;
            if (write_t1) t1_written_by_loop = true;
            if (c.k_bind2 > 0 && k >= c.k_bind2) saw_post_t2_read = true;
            else if (c.k_bind > 0 && k >= c.k_bind) saw_post_t1_read = true;
        }
        prev_active_k = k;
    }

    /* If loop finished while still in compacted S3 zone, scatter carry back for Echo/Seed bridge! */
    if (carry_is_compact_s3) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_z_carry, 0, (size_t)BT * c.d_z * sizeof(__nv_bfloat16), ctx->stream));
        qv7_selbwd::k_sb_scatter_bf16_rows<<<(bt_sel_static + 7) / 8, 256, 0, ctx->stream>>>(
            bt_sel_static, nullptr, c.d_z, sw.sel_idx, sw.sel_d_z_carry, ctx->d_z_carry
        );
        carry_is_compact_s3 = false;
        bwd_ov += (double)bt_sel_static * c.d_z;
    }

    /* Reduce partitioned LTM gradients. */
    if ((rc = selbwd_reduce_ltm_parts(ctx, false)) != 0) return rc;

    /* ========================================================================
     * Direct Tape_2 / Tape_1 / Tape_0 & Contractive Echo Bridge
     * Prevents naive Phantom-BPTT starvation when early ticks are skipped!
     * ======================================================================== */
    const bool do_bridge = (!run_echo) && (sb.use_tape_bridge != 0) && !(is_geom || (is_rr_full && sb.use_tape_bridge == 0));
    const bool is_rr_short = (sb.mode == OSAI_QUARTZ_V7_SELBWD_STRAT_TICK && sb.strat_mode == OSAI_QUARTZ_V7_STRAT_RR && ctx->sel_cur_variant == 0);
    const bool skip_bridge_for_exact_unbiased = (is_rr_short || is_rr_full || is_geom) && (sb.use_tape_bridge == 0);

    if (run_echo) {
        if ((rc = finalize_tape_grads_accum(
                ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                ctx->d_land_k_f32, ctx->d_land_v_f32,
                ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                ctx->d_tape_k_bf16, ctx->d_tape_v_bf16, false)) != 0) return rc;
        const bool reuse_ut = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                               ctx->params[OQV7_PARAM_W_K0].is_linear_weight &&
                               ctx->params[OQV7_PARAM_W_V0].is_linear_weight &&
                               ctx->params[OQV7_PARAM_W_SEED].is_linear_weight);
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_k, c.d_mem, ctx->d_tape_k_bf16, ctx->u_bf16, ctx->params[OQV7_PARAM_W_K0],
                ctx->params[OQV7_PARAM_W_K0].grad, nullptr, ctx->d_u_tmp, 0, prec, nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_v, c.d_mem, ctx->d_tape_v_bf16, ctx->u_bf16, ctx->params[OQV7_PARAM_W_V0],
                ctx->params[OQV7_PARAM_W_V0].grad, nullptr, ctx->d_u_tmp, 1, prec,
                reuse_ut ? ctx->fp8_a_tr : nullptr, reuse_ut ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_z, c.d_mem, ctx->d_z_carry, ctx->u_bf16, ctx->params[OQV7_PARAM_W_SEED],
                ctx->params[OQV7_PARAM_W_SEED].grad, nullptr, ctx->d_u_tmp, 1, prec,
                reuse_ut ? ctx->fp8_a_tr : nullptr, reuse_ut ? ctx->fp8_scale_a : nullptr, false)) != 0) return rc;
        k_res_silu_bwd<<<(int)(((size_t)BT * c.d_mem + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->u_pre_bf16, ctx->d_u_tmp, ctx->d_u_pre_tmp, (size_t)BT * c.d_mem
        );
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_mem, ctx->d_bind_pad,
                ctx->d_u_pre_tmp, ctx->bind_in_pad_bf16, ctx->params[OQV7_PARAM_W_BIND],
                ctx->params[OQV7_PARAM_W_BIND].grad, ctx->params[OQV7_PARAM_B_BIND].grad,
                ctx->d_bind_in_pad_tmp, 0, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_echo_phrase_bwd(
                ctx, B, T, c.n_scales, c.d_mem, ctx->d_bind_pad,
                ctx->e_bf16, ctx->params[OQV7_PARAM_CONV_W].f32, ctx->params[OQV7_PARAM_LOGIT_LAMBDA].f32,
                ctx->params[OQV7_PARAM_SCALE_MIX].f32, ctx->s_all_f32, ctx->d_bind_in_pad_tmp, ctx->d_u_tmp,
                ctx->d_e_f32, ctx->params[OQV7_PARAM_CONV_W].grad, ctx->params[OQV7_PARAM_LOGIT_LAMBDA].grad,
                ctx->params[OQV7_PARAM_SCALE_MIX].grad)) != 0) return rc;
        const size_t total = (size_t)BT * c.d_mem;
        k_embed_bwd_accum<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_inputs, ctx->d_e_f32, ctx->params[OQV7_PARAM_EMBED].grad, BT, c.d_mem
        );
        bwd_ga += (double)BT * 2.0 * echo_f;
    } else if (do_bridge && !skip_bridge_for_exact_unbiased) {
        /* 1. Direct Tape_2 bridge (flushes d_tape from ticks k>=3 through W_k2/W_v2 -> bridge_dz_seed!) */
        if (c.k_bind2 > 0 && saw_post_t2_read && !t2_written_by_loop) {
            if ((rc = finalize_tape_grads_accum(
                    ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                    ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                    ctx->d_land_k_f32, ctx->d_land_v_f32,
                    ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                    ctx->d_tape_k_bf16, ctx->d_tape_v_bf16, true)) != 0) return rc;
            const __nv_bfloat16* z_t2 = ctx->tk_z_out_hat + (size_t)(c.k_bind2 - 1) * BT * c.d_z;
            const bool reuse_z2t = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                    ctx->params[OQV7_PARAM_W_K2].is_linear_weight &&
                                    ctx->params[OQV7_PARAM_W_V2].is_linear_weight);
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_k, c.d_z, ctx->d_tape_k_bf16, z_t2, ctx->params[OQV7_PARAM_W_K2],
                    ctx->params[OQV7_PARAM_W_K2].grad, nullptr, ctx->d_z_out_hat_tmp, 0, prec,
                    nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_v, c.d_z, ctx->d_tape_v_bf16, z_t2, ctx->params[OQV7_PARAM_W_V2],
                    ctx->params[OQV7_PARAM_W_V2].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                    reuse_z2t ? ctx->fp8_a_tr : nullptr, reuse_z2t ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
            const int k_t2 = c.k_bind2 - 1;
            if (ctx->use_fused_d256 && sb.bridge_alpha > 0.0f) {
                qv7_selbwd::k_sb_rms_bwd_accum_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                    BT, ctx->tk_z_next + (size_t)k_t2 * BT * c.d_z, ctx->tk_inv_rms_out + (size_t)k_t2 * BT,
                    ctx->d_z_out_hat_tmp, sw.bridge_dz_seed, sb.bridge_alpha
                );
            }
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
            if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
            }
            ctx->sel_stats.bridge_t2_calls += 1;
            bwd_ga += (double)BT * 2.0 * t2_f;
            bwd_ov += (double)BT * c.d_z * 8.0;
        }
        /* 2. Direct Tape_1 bridge (if Tape_2 or ticks 1..2 contributed raw carry or tape reads and k=0 was skipped!) */
        if (c.k_bind > 0 && !t1_written_by_loop && (saw_post_t1_read || saw_post_t2_read)) {
            if ((rc = finalize_tape_grads_accum(
                    ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                    ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                    ctx->d_land_k_f32, ctx->d_land_v_f32,
                    ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                    ctx->d_tape_k_bf16, ctx->d_tape_v_bf16, true)) != 0) return rc;
            const __nv_bfloat16* z_t1 = ctx->tk_z_out_hat + (size_t)(c.k_bind - 1) * BT * c.d_z;
            const bool reuse_z1t = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                                    ctx->params[OQV7_PARAM_W_K1].is_linear_weight &&
                                    ctx->params[OQV7_PARAM_W_V1].is_linear_weight);
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_k, c.d_z, ctx->d_tape_k_bf16, z_t1, ctx->params[OQV7_PARAM_W_K1],
                    ctx->params[OQV7_PARAM_W_K1].grad, nullptr, ctx->d_z_out_hat_tmp, 0, prec,
                    nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
            if ((rc = linear_bwd_dw_dx_prequant(
                    ctx, BT, c.d_v, c.d_z, ctx->d_tape_v_bf16, z_t1, ctx->params[OQV7_PARAM_W_V1],
                    ctx->params[OQV7_PARAM_W_V1].grad, nullptr, ctx->d_z_out_hat_tmp, 1, prec,
                    reuse_z1t ? ctx->fp8_a_tr : nullptr, reuse_z1t ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
            const int k_t1 = c.k_bind - 1;
            if (ctx->use_fused_d256 && sb.bridge_alpha > 0.0f) {
                qv7_selbwd::k_sb_rms_bwd_accum_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                    BT, ctx->tk_z_next + (size_t)k_t1 * BT * c.d_z, ctx->tk_inv_rms_out + (size_t)k_t1 * BT,
                    ctx->d_z_out_hat_tmp, sw.bridge_dz_seed, sb.bridge_alpha
                );
            }
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_k_f32, 0, (size_t)BT * c.d_k * sizeof(float), ctx->stream));
            OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_tape_v_f32, 0, (size_t)BT * c.d_v * sizeof(float), ctx->stream));
            if (land_bc > 0 && ctx->d_land_k_f32 && ctx->d_land_v_f32) {
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_k_f32, 0, land_bc * c.d_k * sizeof(float), ctx->stream));
                OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_land_v_f32, 0, land_bc * c.d_v * sizeof(float), ctx->stream));
            }
            ctx->sel_stats.bridge_t1_calls += 1;
            bwd_ga += (double)BT * 2.0 * t1_f;
            bwd_ov += (double)BT * c.d_z * 8.0;
        }
        /* 3. Contractive fixed-point z_carry -> z_0 bridge (scalar or gate-damped (1-g)^gap!) */
        if (sb.bridge_alpha > 0.0f && sb.bridge_neumann != 2 && ctx->use_fused_d256) {
            const int use_gate = (sb.bridge_neumann == 1) ? 1 : 0;
            const __nv_bfloat16* gp = (first_active_k < c.k_max) ? (ctx->tk_gate_pre + (size_t)first_active_k * BT * c.d_z) : nullptr;
            qv7_selbwd::k_sb_bridge_accum_d256<<<(BT + 7) / 8, 256, 0, ctx->stream>>>(
                BT, first_active_k, use_gate, sb.bridge_alpha, ctx->d_z_carry, gp, sw.bridge_dz_seed
            );
            bwd_ov += (double)BT * c.d_z * (use_gate ? 10.0 : 2.0);
        }
        /* 4. Flush Tape_0 + W_seed + W_bind + EchoBinder + EMBED! */
        if ((rc = finalize_tape_grads_accum(
                ctx, B, T, c.landmark_stride, c.h_ep, ctx->d_k_h_ep, ctx->d_v_h_ep,
                ctx->d_tape_k_f32, ctx->d_tape_v_f32,
                ctx->d_land_k_f32, ctx->d_land_v_f32,
                ctx->d_tape_k_raw_carry_f32, ctx->d_tape_v_carry_f32,
                ctx->d_tape_k_bf16, ctx->d_tape_v_bf16, false)) != 0) return rc;
        const bool reuse_ut = (prec == OSAI_QUARTZ_V7_PREC_FP8 &&
                               ctx->params[OQV7_PARAM_W_K0].is_linear_weight &&
                               ctx->params[OQV7_PARAM_W_V0].is_linear_weight &&
                               ctx->params[OQV7_PARAM_W_SEED].is_linear_weight);
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_k, c.d_mem, ctx->d_tape_k_bf16, ctx->u_bf16, ctx->params[OQV7_PARAM_W_K0],
                ctx->params[OQV7_PARAM_W_K0].grad, nullptr, ctx->d_u_tmp, 0, prec, nullptr, nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_v, c.d_mem, ctx->d_tape_v_bf16, ctx->u_bf16, ctx->params[OQV7_PARAM_W_V0],
                ctx->params[OQV7_PARAM_W_V0].grad, nullptr, ctx->d_u_tmp, 1, prec,
                reuse_ut ? ctx->fp8_a_tr : nullptr, reuse_ut ? ctx->fp8_scale_a : nullptr, false, false, false, c.ep_dw_stride)) != 0) return rc;
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_z, c.d_mem, sw.bridge_dz_seed, ctx->u_bf16, ctx->params[OQV7_PARAM_W_SEED],
                ctx->params[OQV7_PARAM_W_SEED].grad, nullptr, ctx->d_u_tmp, 1, prec,
                reuse_ut ? ctx->fp8_a_tr : nullptr, reuse_ut ? ctx->fp8_scale_a : nullptr, false)) != 0) return rc;
        k_res_silu_bwd<<<(int)(((size_t)BT * c.d_mem + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->u_pre_bf16, ctx->d_u_tmp, ctx->d_u_pre_tmp, (size_t)BT * c.d_mem
        );
        if ((rc = linear_bwd_dw_dx_prequant(
                ctx, BT, c.d_mem, ctx->d_bind_pad,
                ctx->d_u_pre_tmp, ctx->bind_in_pad_bf16, ctx->params[OQV7_PARAM_W_BIND],
                ctx->params[OQV7_PARAM_W_BIND].grad, ctx->params[OQV7_PARAM_B_BIND].grad,
                ctx->d_bind_in_pad_tmp, 0, prec)) != 0) return rc;
        if ((rc = osai_quartz_v7_echo_phrase_bwd(
                ctx, B, T, c.n_scales, c.d_mem, ctx->d_bind_pad,
                ctx->e_bf16, ctx->params[OQV7_PARAM_CONV_W].f32, ctx->params[OQV7_PARAM_LOGIT_LAMBDA].f32,
                ctx->params[OQV7_PARAM_SCALE_MIX].f32, ctx->s_all_f32, ctx->d_bind_in_pad_tmp, ctx->d_u_tmp,
                ctx->d_e_f32, ctx->params[OQV7_PARAM_CONV_W].grad, ctx->params[OQV7_PARAM_LOGIT_LAMBDA].grad,
                ctx->params[OQV7_PARAM_SCALE_MIX].grad)) != 0) return rc;
        const size_t total = (size_t)BT * c.d_mem;
        k_embed_bwd_accum<<<(int)((total + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_inputs, ctx->d_e_f32, ctx->params[OQV7_PARAM_EMBED].grad, BT, c.d_mem
        );
        ctx->sel_stats.bridge_z0_calls += 1;
        bwd_ga += (double)BT * 2.0 * echo_f;
    }

    /* Final exact inverse-probability scaling for RR / Geom! */
    if (is_rr_full && rr_scaled) {
        if ((rc = selbwd_scale_all_grads_device(ctx, 1.0f / rr_p)) != 0) return rc;
    } else if (is_geom) {
        const float final_inv = geom_s3 ? (1.0f / 0.125f) : (geom_s2 ? (1.0f / 0.25f) : (geom_s1 ? (1.0f / 0.55f) : 1.0f));
        if (final_inv != 1.0f) {
            if ((rc = selbwd_scale_all_grads_device(ctx, final_inv)) != 0) return rc;
        }
    }

    /* Accumulate honest FLOP accounting. */
    bwd_ga += (double)counted_body_toks * 2.0 * (lin_f + moe_f + ep_f + ltm_f);
    bwd_ga += (double)counted_oh_toks * 3.0 * oh_f;
    const double n_oh_fwd_ticks = (double)(c.k_max - halt_k0);
    const double fwd_ga = (double)BT * (echo_f + t1_f + t2_f +
                                        (double)c.k_max * (lin_f + moe_f + ep_f + ltm_f) +
                                        n_oh_fwd_ticks * oh_f);
    ctx->sel_stats.steps += 1;
    if (run_echo && (tick_mask == ((c.k_max >= 32) ? 0xFFFFFFFFu : ((1u << c.k_max) - 1u)))) {
        ctx->sel_stats.full_bwd_steps += 1;
    }
    ctx->sel_stats.fwd_tick_toks += (uint64_t)c.k_max * (uint64_t)BT;
    ctx->sel_stats.fwd_oh_toks += (uint64_t)(c.k_max - halt_k0) * (uint64_t)BT;
    ctx->sel_stats.bwd_flops_gemm_attn += bwd_ga;
    ctx->sel_stats.bwd_flops_overhead += bwd_ov;
    ctx->sel_stats.fwd_flops_gemm_attn += fwd_ga;
    ctx->sel_stats.total_bt_seen += (double)BT;

    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int adamw_impl(
    OsaiQuartzV7Ctx* ctx,
    float lr, float beta1, float beta2, float eps,
    float weight_decay, float max_grad_norm, float ltm_lr_mult, float expert_bias_lr,
    float inv_bc1, float inv_bc2,
    const OsaiQuartzV7StepParams* d_sp
) {
    const float ltm_mult = (ltm_lr_mult > 0.0f) ? ltm_lr_mult : 1.0f;

    OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->d_metrics + 9, 0, sizeof(double), ctx->stream));
    if (ctx->d_grad_norm_descs && ctx->n_grad_norm_descs > 0) {
        const int gn_grid = get_sm_count() * 4;
        k_grad_sq_norm_all_f32<<<gn_grid, 256, 0, ctx->stream>>>(
            ctx->d_grad_norm_descs, ctx->n_grad_norm_descs, ctx->d_metrics + 9
        );
    }
    for (int i = 0; i < OQV7_PARAM_COUNT; ++i) {
        const ParamTensor& p = ctx->params[i];
        if (p.phys_len == 0) continue;
        const int is_ltm = (i == OQV7_PARAM_LTM_K1 || i == OQV7_PARAM_LTM_K2 || i == OQV7_PARAM_LTM_VMEM) ? 1 : 0;
        const int apply_wd = p.apply_wd ? 1 : 0;
        const float wd = p.apply_wd ? weight_decay : 0.0f;
        const float eff_lr = is_ltm ? (lr * ltm_mult) : lr;
        if (i == OQV7_PARAM_LTM_VMEM) {
            const bool v4_ltm = ((ctx->d_v_lt == 64 || ctx->d_v_lt == 32) &&
                                 is_aligned(p.f32, 16u) && is_aligned(p.grad, 16u) &&
                                 is_aligned(p.m, 16u) && is_aligned(p.v, 16u) &&
                                 (!p.needs_bf16 || is_aligned(p.bf16, 8u)));
            const int blocks = v4_ltm ? ((ctx->ltm_rows + 15) / 16) : ((ctx->ltm_rows + 7) / 8);
            if (ctx->d_ltm_bc1_lut && ctx->d_ltm_bc2_lut && ctx->d_ltm_lut_meta) {
                k_build_ltm_bc_lut<<<1, 256, 0, ctx->stream>>>(
                    beta1, beta2, d_sp, ctx->d_ltm_bc1_lut, ctx->d_ltm_bc2_lut, ctx->d_ltm_lut_meta
                );
            }
            k_adamw_ltm_sparse_rows<<<blocks, 256, 0, ctx->stream>>>(
                p.f32, p.needs_bf16 ? p.bf16 : nullptr, p.grad, p.m, p.v,
                ctx->ltm_row_touched, ctx->ltm_row_step,
                ctx->ltm_rows, ctx->d_v_lt,
                eff_lr, beta1, beta2, eps, wd, max_grad_norm, d_sp, apply_wd, ctx->d_metrics + 9,
                ctx->d_ltm_bc1_lut, ctx->d_ltm_bc2_lut
            );
        } else {
            const bool v4_d = (is_aligned(p.f32, 16u) && is_aligned(p.grad, 16u) &&
                               is_aligned(p.m, 16u) && is_aligned(p.v, 16u) &&
                               (!p.needs_bf16 || is_aligned(p.bf16, 8u)));
            const size_t n_thr = v4_d ? ((p.phys_len >> 2) + 3u) : p.phys_len;
            const int blocks = (int)((n_thr + 255u) / 256u);
            k_adamw_update_f32_bf16<<<blocks, 256, 0, ctx->stream>>>(
                p.f32, p.needs_bf16 ? p.bf16 : nullptr, p.grad, p.m, p.v,
                p.phys_len, eff_lr, beta1, beta2, eps, wd, max_grad_norm,
                inv_bc1, inv_bc2, d_sp, is_ltm, apply_wd, ctx->d_metrics + 9
            );
        }
    }
    if (d_sp || expert_bias_lr > 0.0f) {
        k_update_expert_bias<<<1, 32, 0, ctx->stream>>>(
            ctx->cfg.n_experts, expert_bias_lr, d_sp, ctx->expert_load, ctx->expert_bias
        );
    }
    /* Refresh pre-quantized FP8 linear & MoE weights ONCE per step! */
    quant_all_working_weights(ctx);
    OQ7_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int record_train_step_body(OsaiQuartzV7Ctx* ctx, int B, int T, bool allow_host_sync_pop = false) {
    int rc = 0;
    if ((rc = osai_quartz_v7_zero_grad(ctx)) != 0) return rc;
    if ((rc = forward_impl(ctx, B, T, 1, ctx->d_sp)) != 0) return rc;
    if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
        if ((rc = backward_selbwd_impl(ctx, B, T, 0.0f, ctx->d_sp, allow_host_sync_pop)) != 0) return rc;
    } else {
        if ((rc = backward_impl(ctx, B, T, 0.0f, ctx->d_sp)) != 0) return rc;
    }
    if ((rc = adamw_impl(ctx, 0.0f, 0.9f, 0.95f, 1e-8f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, ctx->d_sp)) != 0) return rc;
    k_update_tick_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->d_metrics, ctx->d_sp, ctx->d_ema_ticks, ctx->d_ctrl_beta_tick);
    return 0;
}

} /* anonymous namespace */

extern "C" int osai_quartz_v7_forward(OsaiQuartzV7Ctx* ctx, int B, int T, int compute_loss) {
    return forward_impl(ctx, B, T, compute_loss, nullptr);
}

extern "C" int osai_quartz_v7_backward(OsaiQuartzV7Ctx* ctx, int B, int T, float loss_scale_override) {
    if (!ctx) return -1;
    if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
        bool run_echo = false, is_full = false;
        int variant = 0;
        float rr_p = 1.0f, we = 1.0f, wl = 1.0f;
        uint32_t mask = 0u;
        selbwd_build_schedule(ctx, ctx->sel_host_step, -1, &mask, &run_echo, &is_full, &variant, &rr_p, &we, &wl);
        ctx->sel_cur_tick_mask = mask;
        ctx->sel_cur_variant = variant;
        ctx->sel_cur_rr_p = rr_p;
        ctx->sel_host_step += 1;
        return backward_selbwd_impl(ctx, B, T, loss_scale_override, nullptr, true);
    }
    return backward_impl(ctx, B, T, loss_scale_override, nullptr);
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
    return adamw_impl(ctx, lr, beta1, beta2, eps, weight_decay, max_grad_norm, ltm_lr_mult, expert_bias_lr, inv_bc1, inv_bc2, nullptr);
}

extern "C" int osai_quartz_v7_set_ctrl_state(OsaiQuartzV7Ctx* ctx, float ema_ticks, float ctrl_beta_tick) {
    if (!ctx) return -1;
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_ema_ticks, &ema_ticks, sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_ctrl_beta_tick, &ctrl_beta_tick, sizeof(float), cudaMemcpyHostToDevice, ctx->stream));
    return 0;
}

extern "C" int osai_quartz_v7_get_ctrl_state(OsaiQuartzV7Ctx* ctx, float* out_ema_ticks, float* out_ctrl_beta_tick) {
    if (!ctx) return -1;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_ema_ticks) {
        OQ7_CUDA_CHECK(cudaMemcpy(out_ema_ticks, ctx->d_ema_ticks, sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (out_ctrl_beta_tick) {
        OQ7_CUDA_CHECK(cudaMemcpy(out_ctrl_beta_tick, ctx->d_ctrl_beta_tick, sizeof(float), cudaMemcpyDeviceToHost));
    }
    return 0;
}

extern "C" int osai_quartz_v7_train_step(
    OsaiQuartzV7Ctx* ctx,
    const uint32_t* host_inputs,
    const uint32_t* host_targets,
    int B, int T,
    const OsaiQuartzV7StepParams* sp,
    int use_cuda_graph
) {
    if (!ctx || !host_inputs || !host_targets || !sp) return -1;
    if (B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -2;
    const size_t bt = (size_t)B * (size_t)T;
    const int slot = ctx->pin_slot;
    ctx->pin_slot ^= 1;

    if (ctx->pin_in_flight[slot]) {
        OQ7_CUDA_CHECK(cudaEventSynchronize(ctx->h2d_done[slot]));
    }
    std::memcpy(ctx->h_in_pin[slot], host_inputs, bt * sizeof(uint32_t));
    std::memcpy(ctx->h_tgt_pin[slot], host_targets, bt * sizeof(uint32_t));
    std::memcpy(ctx->h_sp_pin[slot], sp, sizeof(OsaiQuartzV7StepParams));

    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_inputs, ctx->h_in_pin[slot], bt * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_targets, ctx->h_tgt_pin[slot], bt * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_sp, ctx->h_sp_pin[slot], sizeof(OsaiQuartzV7StepParams), cudaMemcpyHostToDevice, ctx->stream));
    OQ7_CUDA_CHECK(cudaEventRecord(ctx->h2d_done[slot], ctx->stream));
    ctx->pin_in_flight[slot] = true;
    ctx->step_count += 1;

    const int prec = ctx->cfg.precision;
    const int ep_mode = ctx->cfg.ep_mode;
    const int mlp_act = ctx->cfg.mlp_act;
    const int bwd_prec = ctx->cfg.bwd_prec;
    const int ep_stride = ctx->cfg.ep_dw_stride;

    /* EXP-0131: Selective Backprop CUDA Graph bank (100% isolated from mode == NONE!). */
    if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
        if (!ctx->sel_ws.allocated) {
            int rca = selbwd_alloc_ws(ctx);
            if (rca != 0) return rca;
        }
        bool run_echo = false, is_full = false;
        int variant = 0;
        float rr_p = 1.0f, we = 1.0f, wl = 1.0f;
        uint32_t mask = 0u;
        selbwd_build_schedule(ctx, ctx->sel_host_step, -1, &mask, &run_echo, &is_full, &variant, &rr_p, &we, &wl);
        ctx->sel_cur_tick_mask = mask;
        ctx->sel_cur_variant = variant;
        ctx->sel_cur_rr_p = rr_p;
        ctx->sel_host_step += 1;

        if (!use_cuda_graph) {
            int rc = record_train_step_body(ctx, B, T, true);
            if (rc != 0) return rc;
            OQ7_CUDA_CHECK(cudaGetLastError());
            return 0;
        }

        const bool cfg_match = (ctx->sel_graph_B == B && ctx->sel_graph_T == T &&
                                ctx->sel_graph_prec == prec && ctx->sel_graph_ep_mode == ep_mode &&
                                ctx->sel_graph_mlp_act == mlp_act && ctx->sel_graph_bwd_prec == bwd_prec &&
                                ctx->sel_graph_ep_stride == ep_stride);
        if (!cfg_match) {
            selbwd_invalidate_graphs(ctx);
            ctx->sel_graph_B = B; ctx->sel_graph_T = T; ctx->sel_graph_prec = prec;
            ctx->sel_graph_ep_mode = ep_mode; ctx->sel_graph_mlp_act = mlp_act;
            ctx->sel_graph_bwd_prec = bwd_prec; ctx->sel_graph_ep_stride = ep_stride;
        }
        const int gslot = variant % OsaiQuartzV7Ctx::kMaxSelGraphs;
        const uint64_t gkey = ((uint64_t)mask) | ((uint64_t)(variant + 1) << 32) | ((uint64_t)ctx->sel_cfg.mode << 48);
        if (ctx->sel_graph_execs[gslot] == nullptr || ctx->sel_graph_key[gslot] != gkey) {
            /* Warmup this variant eagerly once before capturing its graph! */
            int rcw = record_train_step_body(ctx, B, T, false);
            if (rcw != 0) return rcw;
            if (ctx->sel_graph_execs[gslot]) { cudaGraphExecDestroy(ctx->sel_graph_execs[gslot]); ctx->sel_graph_execs[gslot] = nullptr; }
            if (ctx->sel_graphs[gslot]) { cudaGraphDestroy(ctx->sel_graphs[gslot]); ctx->sel_graphs[gslot] = nullptr; }
            OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
            OQ7_CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal));
            int rc = record_train_step_body(ctx, B, T, false);
            cudaGraph_t g = nullptr;
            cudaError_t ce_end = cudaStreamEndCapture(ctx->stream, &g);
            if (rc != 0) { if (g) cudaGraphDestroy(g); return rc; }
            if (ce_end != cudaSuccess) {
                if (g) cudaGraphDestroy(g);
                std::fprintf(stderr, "[OSAI-Quartz-v7] selbwd cudaStreamEndCapture failed: %s\n", cudaGetErrorString(ce_end));
                return (int)ce_end;
            }
            cudaGraphExec_t gexec = nullptr;
            cudaError_t ce_inst = cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0);
            if (ce_inst != cudaSuccess) {
                cudaGraphDestroy(g);
                std::fprintf(stderr, "[OSAI-Quartz-v7] selbwd cudaGraphInstantiate failed: %s\n", cudaGetErrorString(ce_inst));
                return (int)ce_inst;
            }
            ctx->sel_graphs[gslot] = g;
            ctx->sel_graph_execs[gslot] = gexec;
            ctx->sel_graph_key[gslot] = gkey;
            /* Warmup already executed this step! */
            OQ7_CUDA_CHECK(cudaGetLastError());
            return 0;
        }
        OQ7_CUDA_CHECK(cudaGraphLaunch(ctx->sel_graph_execs[gslot], ctx->stream));
        OQ7_CUDA_CHECK(cudaGetLastError());
        return 0;
    }

    if (!use_cuda_graph) {
        int rc = record_train_step_body(ctx, B, T);
        if (rc != 0) return rc;
        ctx->warmed_B = B; ctx->warmed_T = T; ctx->warmed_prec = prec; ctx->warmed_ep_mode = ep_mode;
        ctx->warmed_mlp_act = mlp_act; ctx->warmed_bwd_prec = bwd_prec; ctx->warmed_ep_stride = ep_stride;
        OQ7_CUDA_CHECK(cudaGetLastError());
        return 0;
    }

    const bool shape_warmed = (ctx->warmed_B == B && ctx->warmed_T == T &&
                               ctx->warmed_prec == prec && ctx->warmed_ep_mode == ep_mode &&
                               ctx->warmed_mlp_act == mlp_act && ctx->warmed_bwd_prec == bwd_prec &&
                               ctx->warmed_ep_stride == ep_stride);
    if (!shape_warmed) {
        int rc = record_train_step_body(ctx, B, T);
        if (rc != 0) return rc;
        ctx->warmed_B = B; ctx->warmed_T = T; ctx->warmed_prec = prec; ctx->warmed_ep_mode = ep_mode;
        ctx->warmed_mlp_act = mlp_act; ctx->warmed_bwd_prec = bwd_prec; ctx->warmed_ep_stride = ep_stride;
        OQ7_CUDA_CHECK(cudaGetLastError());
        return 0;
    }

    const bool graph_matches = (ctx->train_graph_exec != nullptr &&
                                ctx->graph_B == B && ctx->graph_T == T &&
                                ctx->graph_prec == prec && ctx->graph_ep_mode == ep_mode &&
                                ctx->graph_mlp_act == mlp_act && ctx->graph_bwd_prec == bwd_prec &&
                                ctx->graph_ep_stride == ep_stride);
    if (!graph_matches) {
        if (ctx->train_graph_exec) { cudaGraphExecDestroy(ctx->train_graph_exec); ctx->train_graph_exec = nullptr; }
        if (ctx->train_graph) { cudaGraphDestroy(ctx->train_graph); ctx->train_graph = nullptr; }
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        OQ7_CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal));
        int rc = record_train_step_body(ctx, B, T);
        cudaGraph_t g = nullptr;
        cudaError_t ce_end = cudaStreamEndCapture(ctx->stream, &g);
        if (rc != 0) {
            if (g) cudaGraphDestroy(g);
            return rc;
        }
        if (ce_end != cudaSuccess) {
            if (g) cudaGraphDestroy(g);
            std::fprintf(stderr, "[OSAI-Quartz-v7] cudaStreamEndCapture failed: %s\n", cudaGetErrorString(ce_end));
            return (int)ce_end;
        }
        cudaGraphExec_t gexec = nullptr;
        cudaError_t ce_inst = cudaGraphInstantiate(&gexec, g, nullptr, nullptr, 0);
        if (ce_inst != cudaSuccess) {
            cudaGraphDestroy(g);
            std::fprintf(stderr, "[OSAI-Quartz-v7] cudaGraphInstantiate failed: %s\n", cudaGetErrorString(ce_inst));
            return (int)ce_inst;
        }
        ctx->train_graph = g;
        ctx->train_graph_exec = gexec;
        ctx->graph_B = B; ctx->graph_T = T; ctx->graph_prec = prec; ctx->graph_ep_mode = ep_mode;
        ctx->graph_mlp_act = mlp_act; ctx->graph_bwd_prec = bwd_prec; ctx->graph_ep_stride = ep_stride;
    }
    OQ7_CUDA_CHECK(cudaGraphLaunch(ctx->train_graph_exec, ctx->stream));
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
            if (c.mlp_act == OSAI_QUARTZ_V7_ACT_RELU2) {
                qv7_sub1x::k_s1x_relu2_fwd_plain<<<(c.d_shared + 255) / 256, 256, 0, ctx->stream>>>(ctx->inf_sh_gu_pre, ctx->inf_sh_h, (size_t)c.d_shared);
            } else {
                k_swiglu_fwd<<<(c.d_shared + 255) / 256, 256, 0, ctx->stream>>>(1, c.d_shared, ctx->inf_sh_gu_pre, ctx->inf_sh_h);
            }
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
            if (c.mlp_act == OSAI_QUARTZ_V7_ACT_RELU2) {
                qv7_sub1x::k_s1x_relu2_fwd_plain<<<(c.d_exp + 255) / 256, 256, 0, ctx->stream>>>(ctx->inf_moe_gu_pre, ctx->inf_moe_h, (size_t)c.d_exp);
            } else {
                k_swiglu_fwd<<<(c.d_exp + 255) / 256, 256, 0, ctx->stream>>>(1, c.d_exp, ctx->inf_moe_gu_pre, ctx->inf_moe_h);
            }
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

extern "C" int osai_quartz_v7_get_sub1x_stats(const OsaiQuartzV7Ctx* ctx, OsaiQuartzV7Sub1xStats* out_stats) {
    if (!ctx || !out_stats) return -1;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx->has_s1x || !ctx->s1x.stats_u64) return 0;
    unsigned long long tmp[7]{};
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    OQ7_CUDA_CHECK(cudaMemcpy(tmp, ctx->s1x.stats_u64, sizeof(tmp), cudaMemcpyDeviceToHost));
    out_stats->sh_nnz_sum = tmp[0];
    out_stats->sh_elem_sum = tmp[1];
    out_stats->moe_nnz_sum = tmp[2];
    out_stats->moe_elem_sum = tmp[3];
    out_stats->sh_csr_hits = tmp[4];
    out_stats->moe_sparse_calls = tmp[5];
    out_stats->total_calls = tmp[6];
    return 0;
}

/* ============================================================================
 * EXP-0131 Public C API: Selective Backprop Config, Stats, Parity & Profiling
 * ============================================================================ */

extern "C" int osai_quartz_v7_set_selbwd(OsaiQuartzV7Ctx* ctx, const OsaiQuartzV7SelBwdConfig* sb_cfg) {
    if (!ctx || !sb_cfg) return -1;
    if (sb_cfg->mode < 0 || sb_cfg->mode > OSAI_QUARTZ_V7_SELBWD_STACKED) return -2;
    selbwd_invalidate_graphs(ctx);
    ctx->sel_cfg = *sb_cfg;
    ctx->sel_host_step = 0;
    ctx->sel_seed_state = (sb_cfg->seed != 0) ? sb_cfg->seed : 0x5E1B0D1310000001ULL;
    std::memset(&ctx->sel_stats, 0, sizeof(ctx->sel_stats));
    if (sb_cfg->mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
        int rc = selbwd_alloc_ws(ctx);
        if (rc != 0) return rc;
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->sel_ws.d_rng_step, 0, sizeof(uint32_t), ctx->stream));
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->sel_ws.d_sel_stats_u64, 0, 64 * sizeof(uint64_t), ctx->stream));
    }
    return 0;
}

extern "C" int osai_quartz_v7_get_selbwd(const OsaiQuartzV7Ctx* ctx, OsaiQuartzV7SelBwdConfig* out_cfg) {
    if (!ctx || !out_cfg) return -1;
    *out_cfg = ctx->sel_cfg;
    return 0;
}

extern "C" int osai_quartz_v7_reset_selbwd_stats(OsaiQuartzV7Ctx* ctx) {
    if (!ctx) return -1;
    std::memset(&ctx->sel_stats, 0, sizeof(ctx->sel_stats));
    if (ctx->sel_ws.allocated && ctx->sel_ws.d_sel_stats_u64) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->sel_ws.d_sel_stats_u64, 0, 64 * sizeof(uint64_t), ctx->stream));
    }
    return 0;
}

extern "C" int osai_quartz_v7_get_selbwd_stats(const OsaiQuartzV7Ctx* ctx, OsaiQuartzV7SelBwdStats* out_stats) {
    if (!ctx || !out_stats) return -1;
    *out_stats = ctx->sel_stats;
    if (ctx->sel_ws.allocated && ctx->sel_ws.d_sel_stats_u64) {
        uint64_t h_st[64]{};
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        OQ7_CUDA_CHECK(cudaMemcpy(h_st, ctx->sel_ws.d_sel_stats_u64, sizeof(h_st), cudaMemcpyDeviceToHost));
        for (int k = 0; k < std::min(16, ctx->cfg.k_max); ++k) {
            out_stats->pop_alive_tok_sum[k] = h_st[k];
            out_stats->pop_alive_tok_den[k] = h_st[16 + k];
        }
    }
    return 0;
}

extern "C" int osai_quartz_v7_set_selbwd_seed(OsaiQuartzV7Ctx* ctx, uint64_t seed) {
    if (!ctx) return -1;
    ctx->sel_seed_state = (seed != 0) ? seed : 0x5E1B0D1310000001ULL;
    ctx->sel_cfg.seed = ctx->sel_seed_state;
    ctx->sel_host_step = 0;
    if (ctx->sel_ws.allocated && ctx->sel_ws.d_rng_step) {
        OQ7_CUDA_CHECK(cudaMemsetAsync(ctx->sel_ws.d_rng_step, 0, sizeof(uint32_t), ctx->stream));
    }
    return 0;
}

extern "C" int osai_quartz_v7_get_last_sel_info(
    OsaiQuartzV7Ctx* ctx,
    int k,
    uint8_t* host_mask,
    float* host_weights,
    int32_t* host_indices,
    int* out_n_sel
) {
    if (!ctx || !ctx->sel_ws.allocated) return -1;
    if (k < 0 || k >= ctx->cfg.k_max) return -2;
    const int BT = ctx->last_sel_bt > 0 ? ctx->last_sel_bt : ctx->max_bt;
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (out_n_sel) {
        int32_t n = 0;
        OQ7_CUDA_CHECK(cudaMemcpy(&n, ctx->sel_ws.d_alive_cnt_tk + k, sizeof(int32_t), cudaMemcpyDeviceToHost));
        *out_n_sel = (int)n;
    }
    const size_t off = (size_t)k * BT;
    if (host_mask) OQ7_CUDA_CHECK(cudaMemcpy(host_mask, ctx->sel_ws.pop_mask_tk + off, (size_t)BT * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    if (host_weights) OQ7_CUDA_CHECK(cudaMemcpy(host_weights, ctx->sel_ws.pop_w_tk + off, (size_t)BT * sizeof(float), cudaMemcpyDeviceToHost));
    if (host_indices) OQ7_CUDA_CHECK(cudaMemcpy(host_indices, ctx->sel_ws.pop_idx_tk + off, (size_t)BT * sizeof(int32_t), cudaMemcpyDeviceToHost));
    return 0;
}

extern "C" int osai_quartz_v7_scale_all_grads(OsaiQuartzV7Ctx* ctx, float scale) {
    if (!ctx) return -1;
    if (!ctx->sel_ws.allocated) {
        int rc = selbwd_alloc_ws(ctx);
        if (rc != 0) return rc;
    }
    return selbwd_scale_all_grads_device(ctx, scale);
}

extern "C" int osai_quartz_v7_profile_step(
    OsaiQuartzV7Ctx* ctx,
    int B, int T,
    const OsaiQuartzV7StepParams* sp,
    int use_cuda_graph,
    int warmup,
    int iters,
    OsaiQuartzV7Timing* out_timing
) {
    if (!ctx || !sp || !out_timing) return -1;
    if (B <= 0 || B > ctx->cfg.max_batch || T <= 0 || T > ctx->cfg.max_seq_len) return -2;
    if (warmup < 1) warmup = 1;
    if (iters < 1) iters = 1;
    std::memset(out_timing, 0, sizeof(*out_timing));

    const int BT = B * T;
    const OsaiQuartzV7Config& c = ctx->cfg;
    const int halt_k0 = (c.k_bind2 > 0) ? (c.k_bind2 - 1) : c.k_bind;
    int eff_bwd_prec = c.precision;
    if (c.bwd_prec == OSAI_QUARTZ_V7_BWD_BF16) eff_bwd_prec = OSAI_QUARTZ_V7_PREC_BF16;
    else if (c.bwd_prec == OSAI_QUARTZ_V7_BWD_FP8) eff_bwd_prec = OSAI_QUARTZ_V7_PREC_FP8;
    else if (c.bwd_prec == OSAI_QUARTZ_V7_BWD_NVFP4_SR) eff_bwd_prec = 3;
    out_timing->fwd_prec = c.precision;
    out_timing->bwd_prec = eff_bwd_prec;
    out_timing->used_graph = use_cuda_graph ? 1 : 0;

    OQ7_CUDA_CHECK(cudaMemcpyAsync(ctx->d_sp, sp, sizeof(OsaiQuartzV7StepParams), cudaMemcpyHostToDevice, ctx->stream));
    OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;
    OQ7_CUDA_CHECK(cudaEventCreate(&ev0));
    OQ7_CUDA_CHECK(cudaEventCreate(&ev1));
    OQ7_CUDA_CHECK(cudaEventCreate(&ev2));
    OQ7_CUDA_CHECK(cudaEventCreate(&ev3));

    double echo_f = 0, t1_f = 0, t2_f = 0, lin_f = 0, moe_f = 0, ep_f = 0, ltm_f = 0, oh_f = 0;
    selbwd_compute_model_unit_flops(ctx, T, &echo_f, &t1_f, &t2_f, &lin_f, &moe_f, &ep_f, &ltm_f, &oh_f);
    const double unit_fwd_ga = echo_f + t1_f + t2_f + (double)c.k_max * (lin_f + moe_f + ep_f + ltm_f) +
                               (double)(c.k_max - halt_k0) * oh_f;

    auto run_bwd_sel = [&](bool allow_sync) -> int {
        if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
            return backward_selbwd_impl(ctx, B, T, 0.0f, ctx->d_sp, allow_sync);
        }
        return backward_impl(ctx, B, T, 0.0f, ctx->d_sp);
    };

    double sum_fwd = 0.0, sum_bwd = 0.0, sum_opt = 0.0, sum_tot = 0.0, sum_whole = 0.0;
    double sum_bwd_ga_per_tok = 0.0, sum_bwd_ov_per_tok = 0.0;

    if (!use_cuda_graph) {
        for (int i = 0; i < warmup; ++i) {
            if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
                bool re = false, fl = false; int var = 0; float rrp = 1.0f, we = 1.0f, wl = 1.0f; uint32_t m = 0u;
                selbwd_build_schedule(ctx, ctx->sel_host_step, -1, &m, &re, &fl, &var, &rrp, &we, &wl);
                ctx->sel_cur_tick_mask = m; ctx->sel_cur_variant = var; ctx->sel_cur_rr_p = rrp; ctx->sel_host_step += 1;
            }
            int rc = record_train_step_body(ctx, B, T, true);
            if (rc != 0) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3); return rc; }
        }
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        osai_quartz_v7_reset_selbwd_stats(ctx);
        for (int i = 0; i < iters; ++i) {
            if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
                bool re = false, fl = false; int var = 0; float rrp = 1.0f, we = 1.0f, wl = 1.0f; uint32_t m = 0u;
                selbwd_build_schedule(ctx, ctx->sel_host_step, -1, &m, &re, &fl, &var, &rrp, &we, &wl);
                ctx->sel_cur_tick_mask = m; ctx->sel_cur_variant = var; ctx->sel_cur_rr_p = rrp; ctx->sel_host_step += 1;
            }
            int rc = osai_quartz_v7_zero_grad(ctx);
            if (rc == 0) OQ7_CUDA_CHECK(cudaEventRecord(ev0, ctx->stream));
            if (rc == 0) rc = forward_impl(ctx, B, T, 1, ctx->d_sp);
            if (rc == 0) OQ7_CUDA_CHECK(cudaEventRecord(ev1, ctx->stream));
            if (rc == 0) rc = run_bwd_sel(true);
            if (rc == 0) OQ7_CUDA_CHECK(cudaEventRecord(ev2, ctx->stream));
            if (rc == 0) rc = adamw_impl(ctx, 0.0f, 0.9f, 0.95f, 1e-8f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, ctx->d_sp);
            if (rc == 0) k_update_tick_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->d_metrics, ctx->d_sp, ctx->d_ema_ticks, ctx->d_ctrl_beta_tick);
            if (rc == 0) OQ7_CUDA_CHECK(cudaEventRecord(ev3, ctx->stream));
            if (rc == 0) OQ7_CUDA_CHECK(cudaEventSynchronize(ev3));
            if (rc != 0) { cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3); return rc; }
            float tf = 0, tb = 0, to = 0, tt = 0;
            cudaEventElapsedTime(&tf, ev0, ev1);
            cudaEventElapsedTime(&tb, ev1, ev2);
            cudaEventElapsedTime(&to, ev2, ev3);
            cudaEventElapsedTime(&tt, ev0, ev3);
            sum_fwd += tf; sum_bwd += tb; sum_opt += to; sum_tot += tt;
        }
        sum_whole = sum_tot;
        if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
            sum_bwd_ga_per_tok = ctx->sel_stats.bwd_flops_gemm_attn / std::max(1.0, ctx->sel_stats.total_bt_seen);
            sum_bwd_ov_per_tok = ctx->sel_stats.bwd_flops_overhead / std::max(1.0, ctx->sel_stats.total_bt_seen);
        } else {
            sum_bwd_ga_per_tok = 2.0 * (echo_f + t1_f + t2_f + (double)c.k_max * (lin_f + moe_f + ep_f + ltm_f)) +
                                 3.0 * (double)(c.k_max - halt_k0) * oh_f;
            sum_bwd_ov_per_tok = 0.0;
        }
    } else {
        constexpr int kMaxV = OsaiQuartzV7Ctx::kMaxSelGraphs;
        cudaGraph_t g_fwd = nullptr, g_opt = nullptr, g_whole = nullptr;
        cudaGraphExec_t ge_fwd = nullptr, ge_opt = nullptr, ge_whole = nullptr;
        cudaGraph_t g_bwd[kMaxV]{};
        cudaGraphExec_t ge_bwd[kMaxV]{};
        double var_bwd_ga[kMaxV]{};
        double var_bwd_ov[kMaxV]{};
        uint64_t var_key[kMaxV]{};
        int rc = 0;

        auto cleanup_graphs = [&]() {
            for (int v = 0; v < kMaxV; ++v) {
                if (ge_bwd[v]) cudaGraphExecDestroy(ge_bwd[v]);
                if (g_bwd[v]) cudaGraphDestroy(g_bwd[v]);
            }
            if (ge_fwd) cudaGraphExecDestroy(ge_fwd);
            if (g_fwd) cudaGraphDestroy(g_fwd);
            if (ge_opt) cudaGraphExecDestroy(ge_opt);
            if (g_opt) cudaGraphDestroy(g_opt);
            if (ge_whole) cudaGraphExecDestroy(ge_whole);
            if (g_whole) cudaGraphDestroy(g_whole);
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
        };

        if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
            bool re = false, fl = false; int var = 0; float rrp = 1.0f, we = 1.0f, wl = 1.0f; uint32_t m = 0u;
            selbwd_build_schedule(ctx, 0, 0, &m, &re, &fl, &var, &rrp, &we, &wl);
            ctx->sel_cur_tick_mask = m; ctx->sel_cur_variant = var; ctx->sel_cur_rr_p = rrp;
        }
        if ((rc = record_train_step_body(ctx, B, T, false)) != 0) { cleanup_graphs(); return rc; }
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

        OQ7_CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal));
        rc = osai_quartz_v7_zero_grad(ctx);
        if (rc == 0) rc = forward_impl(ctx, B, T, 1, ctx->d_sp);
        cudaError_t ce = cudaStreamEndCapture(ctx->stream, &g_fwd);
        if (rc != 0 || ce != cudaSuccess || cudaGraphInstantiate(&ge_fwd, g_fwd, nullptr, nullptr, 0) != cudaSuccess) {
            cleanup_graphs(); return rc ? rc : (int)ce;
        }
        OQ7_CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal));
        rc = adamw_impl(ctx, 0.0f, 0.9f, 0.95f, 1e-8f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, ctx->d_sp);
        if (rc == 0) k_update_tick_ctrl<<<1, 32, 0, ctx->stream>>>(ctx->d_metrics, ctx->d_sp, ctx->d_ema_ticks, ctx->d_ctrl_beta_tick);
        ce = cudaStreamEndCapture(ctx->stream, &g_opt);
        if (rc != 0 || ce != cudaSuccess || cudaGraphInstantiate(&ge_opt, g_opt, nullptr, nullptr, 0) != cudaSuccess) {
            cleanup_graphs(); return rc ? rc : (int)ce;
        }
        if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
            bool re = false, fl = false; int var = 0; float rrp = 1.0f, we = 1.0f, wl = 1.0f; uint32_t m = 0u;
            selbwd_build_schedule(ctx, 0, 0, &m, &re, &fl, &var, &rrp, &we, &wl);
            ctx->sel_cur_tick_mask = m; ctx->sel_cur_variant = var; ctx->sel_cur_rr_p = rrp;
        }
        OQ7_CUDA_CHECK(cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal));
        rc = record_train_step_body(ctx, B, T, false);
        ce = cudaStreamEndCapture(ctx->stream, &g_whole);
        if (rc != 0 || ce != cudaSuccess || cudaGraphInstantiate(&ge_whole, g_whole, nullptr, nullptr, 0) != cudaSuccess) {
            cleanup_graphs(); return rc ? rc : (int)ce;
        }

        auto ensure_bwd_graph = [&](uint64_t step_idx) -> int {
            int slot = 0;
            uint32_t m = 0xFFFFFFFFu;
            int var = 0;
            float rrp = 1.0f;
            if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
                bool re = false, fl = false; float we = 1.0f, wl = 1.0f;
                selbwd_build_schedule(ctx, step_idx, -1, &m, &re, &fl, &var, &rrp, &we, &wl);
                slot = var % kMaxV;
            }
            uint64_t gkey = ((uint64_t)m) | ((uint64_t)(var + 1) << 32);
            if (ge_bwd[slot] != nullptr && var_key[slot] == gkey) return slot;
            ctx->sel_cur_tick_mask = m; ctx->sel_cur_variant = var; ctx->sel_cur_rr_p = rrp;
            int rcw = run_bwd_sel(false);
            if (rcw != 0) return -1;
            OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
            if (ge_bwd[slot]) { cudaGraphExecDestroy(ge_bwd[slot]); ge_bwd[slot] = nullptr; }
            if (g_bwd[slot]) { cudaGraphDestroy(g_bwd[slot]); g_bwd[slot] = nullptr; }
            osai_quartz_v7_reset_selbwd_stats(ctx);
            cudaError_t cb = cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal);
            if (cb != cudaSuccess) return -1;
            int rcb = run_bwd_sel(false);
            cudaError_t ce2 = cudaStreamEndCapture(ctx->stream, &g_bwd[slot]);
            if (rcb != 0 || ce2 != cudaSuccess || cudaGraphInstantiate(&ge_bwd[slot], g_bwd[slot], nullptr, nullptr, 0) != cudaSuccess) {
                return -1;
            }
            var_key[slot] = gkey;
            if (ctx->sel_cfg.mode != OSAI_QUARTZ_V7_SELBWD_NONE) {
                var_bwd_ga[slot] = ctx->sel_stats.bwd_flops_gemm_attn / (double)BT;
                var_bwd_ov[slot] = ctx->sel_stats.bwd_flops_overhead / (double)BT;
            } else {
                var_bwd_ga[slot] = 2.0 * (echo_f + t1_f + t2_f + (double)c.k_max * (lin_f + moe_f + ep_f + ltm_f)) +
                                   3.0 * (double)(c.k_max - halt_k0) * oh_f;
                var_bwd_ov[slot] = 0.0;
            }
            return slot;
        };

        for (int i = 0; i < warmup; ++i) {
            int slot = ensure_bwd_graph((uint64_t)i);
            if (slot < 0) { cleanup_graphs(); return -1; }
            OQ7_CUDA_CHECK(cudaGraphLaunch(ge_fwd, ctx->stream));
            OQ7_CUDA_CHECK(cudaGraphLaunch(ge_bwd[slot], ctx->stream));
            OQ7_CUDA_CHECK(cudaGraphLaunch(ge_opt, ctx->stream));
        }
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

        for (int i = 0; i < iters; ++i) {
            int slot = ensure_bwd_graph((uint64_t)(warmup + i));
            if (slot < 0) { cleanup_graphs(); return -1; }
            OQ7_CUDA_CHECK(cudaEventRecord(ev0, ctx->stream));
            OQ7_CUDA_CHECK(cudaGraphLaunch(ge_fwd, ctx->stream));
            OQ7_CUDA_CHECK(cudaEventRecord(ev1, ctx->stream));
            OQ7_CUDA_CHECK(cudaGraphLaunch(ge_bwd[slot], ctx->stream));
            OQ7_CUDA_CHECK(cudaEventRecord(ev2, ctx->stream));
            OQ7_CUDA_CHECK(cudaGraphLaunch(ge_opt, ctx->stream));
            OQ7_CUDA_CHECK(cudaEventRecord(ev3, ctx->stream));
            OQ7_CUDA_CHECK(cudaEventSynchronize(ev3));
            float tf = 0, tb = 0, to = 0, tt = 0;
            cudaEventElapsedTime(&tf, ev0, ev1);
            cudaEventElapsedTime(&tb, ev1, ev2);
            cudaEventElapsedTime(&to, ev2, ev3);
            cudaEventElapsedTime(&tt, ev0, ev3);
            sum_fwd += tf; sum_bwd += tb; sum_opt += to; sum_tot += tt;
            sum_bwd_ga_per_tok += var_bwd_ga[slot];
            sum_bwd_ov_per_tok += var_bwd_ov[slot];
        }
        sum_bwd_ga_per_tok /= (double)iters;
        sum_bwd_ov_per_tok /= (double)iters;

        for (int i = 0; i < 3; ++i) OQ7_CUDA_CHECK(cudaGraphLaunch(ge_whole, ctx->stream));
        OQ7_CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
        OQ7_CUDA_CHECK(cudaEventRecord(ev0, ctx->stream));
        for (int i = 0; i < iters; ++i) OQ7_CUDA_CHECK(cudaGraphLaunch(ge_whole, ctx->stream));
        OQ7_CUDA_CHECK(cudaEventRecord(ev3, ctx->stream));
        OQ7_CUDA_CHECK(cudaEventSynchronize(ev3));
        float tw = 0;
        cudaEventElapsedTime(&tw, ev0, ev3);
        sum_whole = tw;
        cleanup_graphs();
    }

    if (!use_cuda_graph) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
    }

    out_timing->fwd_ms = sum_fwd / (double)iters;
    out_timing->bwd_ms = sum_bwd / (double)iters;
    out_timing->opt_ms = sum_opt / (double)iters;
    out_timing->total_ms = sum_tot / (double)iters;
    out_timing->graph_whole_ms = sum_whole / (double)iters;
    out_timing->bwd_over_fwd = (out_timing->fwd_ms > 0.0) ? (out_timing->bwd_ms / out_timing->fwd_ms) : 0.0;
    out_timing->fwd_flops_per_tok = unit_fwd_ga;
    out_timing->bwd_flops_per_tok = sum_bwd_ga_per_tok + sum_bwd_ov_per_tok;
    out_timing->bwd_overhead_flops_per_tok = sum_bwd_ov_per_tok;
    out_timing->bwd_over_fwd_flops = (unit_fwd_ga > 0.0) ? (out_timing->bwd_flops_per_tok / unit_fwd_ga) : 0.0;
    out_timing->tok_per_sec = (out_timing->total_ms > 0.0) ? ((double)BT / (out_timing->total_ms / 1000.0)) : 0.0;
    return 0;
}
