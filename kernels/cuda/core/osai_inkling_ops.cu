#include "osai_inkling_ops.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

/* ---------------------------------------------------------------------------
 * Constants & Low-Level Helpers
 * --------------------------------------------------------------------------- */
constexpr float kLog2e               = 1.4426950408889634f;
constexpr float kNeg2Log2e           = -2.8853900817779268f;
constexpr float kLn2                 = 0.6931471805599453f;
constexpr float kInvLowTemp          = 6.666666666666667f; /* 1 / 0.15 */
constexpr int   kMaxPersistentBlocks = 264;
constexpr int   kMaxGridRows         = 65535;
constexpr int   kMaxBarS             = 15;
constexpr int   kMaxBarFastS         = 6;
constexpr int   kMaxBarFastNWarps    = 9;
constexpr int   kMaxBarK             = 16; /* S + 1 <= 16 */
constexpr int   kMaxBarQ             = 4;
constexpr int   kMaxBarSmemDqFloats  = 10240; /* 40 KB dynamic smem (< 48 KB limit) */
constexpr int   kPlanCacheSlots      = 128;

std::atomic<int> g_cached_sm_count[64]{};

__host__ __forceinline__ int get_cached_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 132;
    if (dev >= 0 && dev < 64) {
        const int cached = g_cached_sm_count[dev].load(std::memory_order_relaxed);
        if (cached > 0) return cached;
    }
    int sc = 0;
    if (cudaDeviceGetAttribute(&sc, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sc <= 0) {
        sc = 132;
    }
    if (dev >= 0 && dev < 64) {
        g_cached_sm_count[dev].store(sc, std::memory_order_relaxed);
    }
    return sc;
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u);
}

__host__ __device__ __forceinline__ bool is_aligned4(const void* ptr) {
    return ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u);
}

__host__ __forceinline__ size_t align_up16(size_t x) {
    return (x + 15u) & ~static_cast<size_t>(15u);
}

__host__ __forceinline__ bool is_pow2_pos(int x) {
    return (x > 0) && ((x & (x - 1)) == 0);
}

__host__ __forceinline__ int launch_check() {
    return static_cast<int>(cudaGetLastError());
}

struct __align__(16) BF16x8 {
    __nv_bfloat162 p[4];
};

static_assert(sizeof(BF16x8) == 16, "BF16x8 must be 16 bytes");

__device__ __forceinline__ BF16x8 load_bf16x8(const __nv_bfloat16* ptr) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    BF16x8 out;
    std::memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const BF16x8& val) {
    uint4 raw;
    std::memcpy(&raw, &val, sizeof(raw));
    *reinterpret_cast<uint4*>(ptr) = raw;
}

__device__ __forceinline__ void store_bf16x8_cs(__nv_bfloat16* ptr, const BF16x8& val) {
    uint4 raw;
    std::memcpy(&raw, &val, sizeof(raw));
    __stcs(reinterpret_cast<uint4*>(ptr), raw);
}

__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

/* Overflow-safe branchless sigmoid: exp2(-|x| * log2e) always in [0, 1]. */
__device__ __forceinline__ float fast_sigmoid(float x) {
    const float e = fast_exp2(-fabsf(x) * kLog2e);
    const float inv = 1.0f / (1.0f + e);
    return (x >= 0.0f) ? inv : (e * inv);
}

__device__ __forceinline__ float fast_tanh_prescaled(float x_times_neg2log2e, float sign_src) {
    const float e = fast_exp2(-fabsf(x_times_neg2log2e));
    const float t = (1.0f - e) / (1.0f + e);
    return copysignf(t, sign_src);
}

__device__ __forceinline__ float fast_tanh_and_deriv_prescaled(
    float x_times_neg2log2e, float sign_src, float& deriv_out
) {
    const float e = fast_exp2(-fabsf(x_times_neg2log2e));
    const float inv_1pe = 1.0f / (1.0f + e);
    const float t = (1.0f - e) * inv_1pe;
    deriv_out = (4.0f * e) * (inv_1pe * inv_1pe);
    return copysignf(t, sign_src);
}

/* Native Hopper/Blackwell MUFU tanh.approx.f32 (1 instruction vs 8 for ex2/rcp). */
__device__ __forceinline__ float fast_tanh_hw(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return fast_tanh_prescaled(x * kNeg2Log2e, x);
#endif
}

__device__ __forceinline__ float fast_tanh_hw_and_deriv(float x, float& deriv_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
    deriv_out = fmaf(-t, t, 1.0f);
    return t;
#else
    return fast_tanh_and_deriv_prescaled(x * kNeg2Log2e, x, deriv_out);
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum16(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max16(float v) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_online_exp2(float& m_log2, float& s) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m_log2, offset);
        const float os = __shfl_xor_sync(0xffffffffu, s, offset);
        const float nm = fmaxf(m_log2, om);
        s = s * fast_exp2(m_log2 - nm) + os * fast_exp2(om - nm);
        m_log2 = nm;
    }
}

__device__ __forceinline__ float block_reduce_sum(float v, float* s_red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < nwarps) ? s_red[lane] : 0.0f;
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_red[0] = acc;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ void bf16_atomic_add_scalar(__nv_bfloat16* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    atomicAdd(addr, __float2bfloat16_rn(val));
#else
    (void)addr;
    (void)val;
#endif
}

__device__ __forceinline__ void bf16x2_atomic_add(__nv_bfloat162* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    atomicAdd(addr, __float22bfloat162_rn(make_float2(v0, v1)));
#else
    (void)addr;
    (void)v0;
    (void)v1;
#endif
}

__device__ __forceinline__ float load_query_elem(const void* ptr, bool is_f32, size_t idx) {
    return is_f32
        ? static_cast<const float*>(ptr)[idx]
        : __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ void load_query_8(
    const void* ptr, bool is_f32, size_t base_idx, float (&out)[8]
) {
    if (is_f32) {
        const float* fp = static_cast<const float*>(ptr) + base_idx;
        const float4 a = *reinterpret_cast<const float4*>(fp);
        const float4 b = *reinterpret_cast<const float4*>(fp + 4);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        const BF16x8 raw = load_bf16x8(static_cast<const __nv_bfloat16*>(ptr) + base_idx);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(raw.p[k]);
            out[2 * k]     = f.x;
            out[2 * k + 1] = f.y;
        }
    }
}

__device__ __forceinline__ void load_bf16x8_to_f32(
    const __nv_bfloat16* ptr, float (&out)[8]
) {
    const BF16x8 raw = load_bf16x8(ptr);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(raw.p[k]);
        out[2 * k]     = f.x;
        out[2 * k + 1] = f.y;
    }
}

__device__ __forceinline__ BF16x8 load_bf16x8_ldg(const __nv_bfloat16* ptr) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    BF16x8 out;
    std::memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ BF16x8 zero_bf16x8() {
    uint4 z{0u, 0u, 0u, 0u};
    BF16x8 out;
    std::memcpy(&out, &z, sizeof(z));
    return out;
}

__device__ __forceinline__ void unpack_bf16x8(const BF16x8& raw, float (&out)[8]) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(raw.p[k]);
        out[2 * k]     = f.x;
        out[2 * k + 1] = f.y;
    }
}

__device__ __forceinline__ void load_query_8_ldg(
    const void* ptr, bool is_f32, size_t base_idx, float (&out)[8]
) {
    if (is_f32) {
        const float* fp = static_cast<const float*>(ptr) + base_idx;
        const float4 a = __ldg(reinterpret_cast<const float4*>(fp));
        const float4 b = __ldg(reinterpret_cast<const float4*>(fp + 4));
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        const BF16x8 raw = load_bf16x8_ldg(static_cast<const __nv_bfloat16*>(ptr) + base_idx);
        unpack_bf16x8(raw, out);
    }
}

__device__ __forceinline__ void block_reduce_sum2(
    float& v0, float& v1, float* s_red0, float* s_red1
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    v0 = warp_reduce_sum(v0);
    v1 = warp_reduce_sum(v1);
    if (lane == 0) {
        s_red0[warp] = v0;
        s_red1[warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        float a0 = (lane < nwarps) ? s_red0[lane] : 0.0f;
        float a1 = (lane < nwarps) ? s_red1[lane] : 0.0f;
        a0 = warp_reduce_sum(a0);
        a1 = warp_reduce_sum(a1);
        if (lane == 0) {
            s_red0[0] = a0;
            s_red1[0] = a1;
        }
    }
    __syncthreads();
    v0 = s_red0[0];
    v1 = s_red1[0];
}

__device__ __forceinline__ void store_f32_to_bf16x8(
    __nv_bfloat16* ptr, const float (&val)[8]
) {
    BF16x8 out;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out.p[k] = __float22bfloat162_rn(make_float2(val[2 * k], val[2 * k + 1]));
    }
    store_bf16x8(ptr, out);
}

__device__ __forceinline__ void store_f32_to_bf16x8_cs(
    __nv_bfloat16* ptr, const float (&val)[8]
) {
    BF16x8 out;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out.p[k] = __float22bfloat162_rn(make_float2(val[2 * k], val[2 * k + 1]));
    }
    store_bf16x8_cs(ptr, out);
}

__device__ __forceinline__ void add_f32_to_bf16x8(
    __nv_bfloat16* ptr, const float (&val)[8]
) {
    const BF16x8 cur = load_bf16x8(ptr);
    BF16x8 out;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 cf = __bfloat1622float2(cur.p[k]);
        out.p[k] = __float22bfloat162_rn(make_float2(cf.x + val[2 * k], cf.y + val[2 * k + 1]));
    }
    store_bf16x8(ptr, out);
}

/* ===========================================================================
 * 1a. Unweighted RMSNorm Kernels
 * =========================================================================== */

/* D == 128 fast path: 16 threads/row (half-warp), 16 rows/256-thread block,
 * 1 HBM read, 0 shared memory, 0 __syncthreads(). */
__global__ void k_unweighted_rmsnorm_fwd_d128(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd_out,
    int BT,
    float eps
) {
    constexpr int kRowsPerBlock = 16;
    constexpr float kInvD = 1.0f / 128.0f;
    const int lane_r = threadIdx.x & 15;
    const int row_b  = threadIdx.x >> 4;
    const unsigned int row_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const size_t col = static_cast<size_t>(lane_r) << 3;
    const int step_rows = gridDim.x * kRowsPerBlock;

    for (int row = blockIdx.x * kRowsPerBlock + row_b; row < BT; row += step_rows) {
        const size_t off = static_cast<size_t>(row) * 128u + col;
        float xf[8];
        load_bf16x8_to_f32(x + off, xf);
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum_sq += xf[i] * xf[i];
        }
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            sum_sq += __shfl_xor_sync(row_mask, sum_sq, offset);
        }
        const float rstd = rsqrtf(sum_sq * kInvD + eps);
        if (rstd_out && lane_r == 0) {
            rstd_out[row] = rstd;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            xf[i] *= rstd;
        }
        store_f32_to_bf16x8(y + off, xf);
    }
}

template <bool ADD_TO_EXISTING>
__global__ void k_unweighted_rmsnorm_bwd_d128(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    int BT,
    float eps
) {
    constexpr int kRowsPerBlock = 16;
    constexpr float kInvD = 1.0f / 128.0f;
    const int lane_r = threadIdx.x & 15;
    const int row_b  = threadIdx.x >> 4;
    const unsigned int row_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const size_t col = static_cast<size_t>(lane_r) << 3;
    const int step_rows = gridDim.x * kRowsPerBlock;

    for (int row = blockIdx.x * kRowsPerBlock + row_b; row < BT; row += step_rows) {
        const size_t off = static_cast<size_t>(row) * 128u + col;
        float xf[8], dyf[8], dxf[8];
        load_bf16x8_to_f32(x + off, xf);
        load_bf16x8_to_f32(dy + off, dyf);

        float dot_dy_x = 0.0f;
        float sum_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot_dy_x += dyf[i] * xf[i];
            if (!rstd_in) sum_sq += xf[i] * xf[i];
        }
        float rstd;
        if (rstd_in) {
            rstd = rstd_in[row];
        } else {
            #pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                sum_sq += __shfl_xor_sync(row_mask, sum_sq, offset);
            }
            rstd = rsqrtf(sum_sq * kInvD + eps);
        }
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            dot_dy_x += __shfl_xor_sync(row_mask, dot_dy_x, offset);
        }
        const float coeff = (dot_dy_x * rstd) * (rstd * kInvD);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dxf[i] = rstd * (dyf[i] - coeff * xf[i]);
        }
        if constexpr (ADD_TO_EXISTING) {
            add_f32_to_bf16x8(dx + off, dxf);
        } else {
            store_f32_to_bf16x8(dx + off, dxf);
        }
    }
}

/* D % 8 == 0 && D <= 256 (D != 128): 1 warp/row, 8 rows/256-thread block,
 * 1 HBM read, 0 shared memory, 0 __syncthreads(). */
__global__ void k_unweighted_rmsnorm_fwd_w32(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd_out,
    int BT,
    int D8,
    float inv_d,
    float eps
) {
    constexpr int kRowsPerBlock = 8;
    const size_t D = static_cast<size_t>(D8) << 3;
    const int lane = threadIdx.x & 31;
    const int row_b = threadIdx.x >> 5;
    const int step_rows = gridDim.x * kRowsPerBlock;

    for (int row = blockIdx.x * kRowsPerBlock + row_b; row < BT; row += step_rows) {
        const size_t off = static_cast<size_t>(row) * D + (static_cast<size_t>(lane) << 3);
        float xf[8];
        float sum_sq = 0.0f;
        if (lane < D8) {
            load_bf16x8_to_f32(x + off, xf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum_sq += xf[i] * xf[i];
        }
        sum_sq = warp_reduce_sum(sum_sq);
        const float rstd = rsqrtf(sum_sq * inv_d + eps);
        if (rstd_out && lane == 0) {
            rstd_out[row] = rstd;
        }
        if (lane < D8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) xf[i] *= rstd;
            store_f32_to_bf16x8(y + off, xf);
        }
    }
}

template <bool ADD_TO_EXISTING>
__global__ void k_unweighted_rmsnorm_bwd_w32(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    int BT,
    int D8,
    float inv_d,
    float eps
) {
    constexpr int kRowsPerBlock = 8;
    const size_t D = static_cast<size_t>(D8) << 3;
    const int lane = threadIdx.x & 31;
    const int row_b = threadIdx.x >> 5;
    const int step_rows = gridDim.x * kRowsPerBlock;

    for (int row = blockIdx.x * kRowsPerBlock + row_b; row < BT; row += step_rows) {
        const size_t off = static_cast<size_t>(row) * D + (static_cast<size_t>(lane) << 3);
        float xf[8], dyf[8];
        float dot_dy_x = 0.0f;
        float sum_sq = 0.0f;
        if (lane < D8) {
            load_bf16x8_to_f32(x + off, xf);
            load_bf16x8_to_f32(dy + off, dyf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_dy_x += dyf[i] * xf[i];
                if (!rstd_in) sum_sq += xf[i] * xf[i];
            }
        }
        float rstd;
        if (rstd_in) {
            rstd = rstd_in[row];
        } else {
            sum_sq = warp_reduce_sum(sum_sq);
            rstd = rsqrtf(sum_sq * inv_d + eps);
        }
        dot_dy_x = warp_reduce_sum(dot_dy_x);
        if (lane < D8) {
            const float coeff = (dot_dy_x * rstd) * (rstd * inv_d);
            float dxf[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dxf[i] = rstd * (dyf[i] - coeff * xf[i]);
            }
            if constexpr (ADD_TO_EXISTING) {
                add_f32_to_bf16x8(dx + off, dxf);
            } else {
                store_f32_to_bf16x8(dx + off, dxf);
            }
        }
    }
}

/* 1-pass register-cached path for D % 8 == 0 && 256 < D <= 4096 (including D == 2304). */
template <int MAX_VECS, bool EXACT>
__global__ void k_unweighted_rmsnorm_fwd_reg(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd_out,
    int BT,
    int D8,
    float inv_d,
    float eps
) {
    const size_t D = static_cast<size_t>(D8) << 3;
    __shared__ float s_red[32];

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        const size_t row_off = static_cast<size_t>(row) * D;
        const __nv_bfloat16* xr = x + row_off;
        __nv_bfloat16* yr = y + row_off;

        float sum_sq = 0.0f;
        if constexpr (MAX_VECS == 1) {
            float xf[8];
            const int d8 = threadIdx.x;
            if (EXACT || d8 < D8) {
                load_bf16x8_to_f32(xr + (static_cast<size_t>(d8) << 3), xf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) sum_sq += xf[i] * xf[i];
            }
            const float tot_sq = block_reduce_sum(sum_sq, s_red);
            const float rstd = rsqrtf(tot_sq * inv_d + eps);
            if (rstd_out && threadIdx.x == 0) rstd_out[row] = rstd;
            if (EXACT || d8 < D8) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) xf[i] *= rstd;
                store_f32_to_bf16x8(yr + (static_cast<size_t>(d8) << 3), xf);
            }
        } else {
            BF16x8 x_raw[MAX_VECS];
            #pragma unroll
            for (int v = 0; v < MAX_VECS; ++v) {
                const int d8 = threadIdx.x + v * blockDim.x;
                if (EXACT || d8 < D8) {
                    x_raw[v] = load_bf16x8(xr + (static_cast<size_t>(d8) << 3));
                    float xf[8];
                    unpack_bf16x8(x_raw[v], xf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sum_sq += xf[i] * xf[i];
                }
            }
            const float tot_sq = block_reduce_sum(sum_sq, s_red);
            const float rstd = rsqrtf(tot_sq * inv_d + eps);
            if (rstd_out && threadIdx.x == 0) rstd_out[row] = rstd;
            #pragma unroll
            for (int v = 0; v < MAX_VECS; ++v) {
                const int d8 = threadIdx.x + v * blockDim.x;
                if (EXACT || d8 < D8) {
                    float xf[8];
                    unpack_bf16x8(x_raw[v], xf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) xf[i] *= rstd;
                    store_f32_to_bf16x8(yr + (static_cast<size_t>(d8) << 3), xf);
                }
            }
        }
        if (row + gridDim.x < BT) __syncthreads();
    }
}

template <int MAX_VECS, bool EXACT, bool ADD_TO_EXISTING>
__global__ void k_unweighted_rmsnorm_bwd_reg(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    int BT,
    int D8,
    float inv_d,
    float eps
) {
    const size_t D = static_cast<size_t>(D8) << 3;
    __shared__ float s_red0[32];
    __shared__ float s_red1[32];

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        const size_t row_off = static_cast<size_t>(row) * D;
        const __nv_bfloat16* xr = x + row_off;
        const __nv_bfloat16* dyr = dy + row_off;
        __nv_bfloat16* dxr = dx + row_off;

        float sum_sq = 0.0f;
        float dot_dy_x = 0.0f;
        if constexpr (MAX_VECS == 1) {
            float xf[8], dyf[8];
            const int d8 = threadIdx.x;
            const size_t off = static_cast<size_t>(d8) << 3;
            if (EXACT || d8 < D8) {
                load_bf16x8_to_f32(xr + off, xf);
                load_bf16x8_to_f32(dyr + off, dyf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dot_dy_x += dyf[i] * xf[i];
                    if (!rstd_in) sum_sq += xf[i] * xf[i];
                }
            }
            float rstd;
            if (rstd_in) {
                rstd = rstd_in[row];
                dot_dy_x = block_reduce_sum(dot_dy_x, s_red0);
            } else {
                block_reduce_sum2(sum_sq, dot_dy_x, s_red0, s_red1);
                rstd = rsqrtf(sum_sq * inv_d + eps);
            }
            if (EXACT || d8 < D8) {
                const float coeff = (dot_dy_x * rstd) * (rstd * inv_d);
                float dxf[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) dxf[i] = rstd * (dyf[i] - coeff * xf[i]);
                if constexpr (ADD_TO_EXISTING) {
                    add_f32_to_bf16x8(dxr + off, dxf);
                } else {
                    store_f32_to_bf16x8(dxr + off, dxf);
                }
            }
        } else {
            BF16x8 x_raw[MAX_VECS];
            BF16x8 dy_raw[MAX_VECS];
            #pragma unroll
            for (int v = 0; v < MAX_VECS; ++v) {
                const int d8 = threadIdx.x + v * blockDim.x;
                if (EXACT || d8 < D8) {
                    const size_t off = static_cast<size_t>(d8) << 3;
                    x_raw[v]  = load_bf16x8(xr + off);
                    dy_raw[v] = load_bf16x8(dyr + off);
                    float xf[8], dyf[8];
                    unpack_bf16x8(x_raw[v], xf);
                    unpack_bf16x8(dy_raw[v], dyf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dot_dy_x += dyf[i] * xf[i];
                        if (!rstd_in) sum_sq += xf[i] * xf[i];
                    }
                }
            }
            float rstd;
            if (rstd_in) {
                rstd = rstd_in[row];
                dot_dy_x = block_reduce_sum(dot_dy_x, s_red0);
            } else {
                block_reduce_sum2(sum_sq, dot_dy_x, s_red0, s_red1);
                rstd = rsqrtf(sum_sq * inv_d + eps);
            }
            const float coeff = (dot_dy_x * rstd) * (rstd * inv_d);
            #pragma unroll
            for (int v = 0; v < MAX_VECS; ++v) {
                const int d8 = threadIdx.x + v * blockDim.x;
                if (EXACT || d8 < D8) {
                    const size_t off = static_cast<size_t>(d8) << 3;
                    float xf[8], dyf[8], dxf[8];
                    unpack_bf16x8(x_raw[v], xf);
                    unpack_bf16x8(dy_raw[v], dyf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dxf[i] = rstd * (dyf[i] - coeff * xf[i]);
                    if constexpr (ADD_TO_EXISTING) {
                        add_f32_to_bf16x8(dxr + off, dxf);
                    } else {
                        store_f32_to_bf16x8(dxr + off, dxf);
                    }
                }
            }
        }
        if (row + gridDim.x < BT) __syncthreads();
    }
}

__global__ void k_unweighted_rmsnorm_fwd_vec8(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd_out,
    int BT,
    int D8,
    float inv_d,
    float eps
) {
    const size_t D = static_cast<size_t>(D8) << 3;
    __shared__ float s_red[32];

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        const size_t row_off = static_cast<size_t>(row) * D;
        const __nv_bfloat16* xr = x + row_off;
        __nv_bfloat16* yr = y + row_off;

        float sum_sq = 0.0f;
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            float xf[8];
            load_bf16x8_to_f32(xr + (static_cast<size_t>(d8) << 3), xf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum_sq += xf[i] * xf[i];
            }
        }
        const float tot_sq = block_reduce_sum(sum_sq, s_red);
        const float rstd = rsqrtf(tot_sq * inv_d + eps);
        if (rstd_out && threadIdx.x == 0) {
            rstd_out[row] = rstd;
        }
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            const size_t off = static_cast<size_t>(d8) << 3;
            float xf[8];
            load_bf16x8_to_f32(xr + off, xf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                xf[i] *= rstd;
            }
            store_f32_to_bf16x8(yr + off, xf);
        }
        __syncthreads();
    }
}

__global__ void k_unweighted_rmsnorm_fwd_scalar(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd_out,
    int BT,
    int D,
    float inv_d,
    float eps
) {
    const size_t d_sz = static_cast<size_t>(D);
    __shared__ float s_red[32];

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        const size_t row_off = static_cast<size_t>(row) * d_sz;
        const __nv_bfloat16* xr = x + row_off;
        __nv_bfloat16* yr = y + row_off;

        float sum_sq = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float xv = __bfloat162float(xr[d]);
            sum_sq += xv * xv;
        }
        const float tot_sq = block_reduce_sum(sum_sq, s_red);
        const float rstd = rsqrtf(tot_sq * inv_d + eps);
        if (rstd_out && threadIdx.x == 0) {
            rstd_out[row] = rstd;
        }
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            yr[d] = __float2bfloat16_rn(__bfloat162float(xr[d]) * rstd);
        }
        __syncthreads();
    }
}

template <bool ADD_TO_EXISTING>
__global__ void k_unweighted_rmsnorm_bwd_vec8(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    int BT,
    int D8,
    float inv_d,
    float eps
) {
    const size_t D = static_cast<size_t>(D8) << 3;
    __shared__ float s_red[32];

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        const size_t row_off = static_cast<size_t>(row) * D;
        const __nv_bfloat16* xr = x + row_off;
        const __nv_bfloat16* dyr = dy + row_off;
        __nv_bfloat16* dxr = dx + row_off;

        float rstd = 0.0f;
        if (rstd_in) {
            rstd = rstd_in[row];
        } else {
            float sum_sq = 0.0f;
            for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
                float xf[8];
                load_bf16x8_to_f32(xr + (static_cast<size_t>(d8) << 3), xf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum_sq += xf[i] * xf[i];
                }
            }
            const float tot_sq = block_reduce_sum(sum_sq, s_red);
            rstd = rsqrtf(tot_sq * inv_d + eps);
        }

        float dot_dy_y = 0.0f;
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            const size_t off = static_cast<size_t>(d8) << 3;
            float xf[8], dyf[8];
            load_bf16x8_to_f32(xr + off, xf);
            load_bf16x8_to_f32(dyr + off, dyf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_dy_y += dyf[i] * (xf[i] * rstd);
            }
        }
        const float coeff = block_reduce_sum(dot_dy_y, s_red) * inv_d;

        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            const size_t off = static_cast<size_t>(d8) << 3;
            float xf[8], dyf[8], dxf[8];
            load_bf16x8_to_f32(xr + off, xf);
            load_bf16x8_to_f32(dyr + off, dyf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float yv = xf[i] * rstd;
                dxf[i] = rstd * (dyf[i] - coeff * yv);
            }
            if constexpr (ADD_TO_EXISTING) {
                add_f32_to_bf16x8(dxr + off, dxf);
            } else {
                store_f32_to_bf16x8(dxr + off, dxf);
            }
        }
        __syncthreads();
    }
}

template <bool ADD_TO_EXISTING>
__global__ void k_unweighted_rmsnorm_bwd_scalar(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    int BT,
    int D,
    float inv_d,
    float eps
) {
    const size_t d_sz = static_cast<size_t>(D);
    __shared__ float s_red[32];

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        const size_t row_off = static_cast<size_t>(row) * d_sz;
        const __nv_bfloat16* xr = x + row_off;
        const __nv_bfloat16* dyr = dy + row_off;
        __nv_bfloat16* dxr = dx + row_off;

        float rstd = 0.0f;
        if (rstd_in) {
            rstd = rstd_in[row];
        } else {
            float sum_sq = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                const float xv = __bfloat162float(xr[d]);
                sum_sq += xv * xv;
            }
            const float tot_sq = block_reduce_sum(sum_sq, s_red);
            rstd = rsqrtf(tot_sq * inv_d + eps);
        }

        float dot_dy_y = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dot_dy_y += __bfloat162float(dyr[d]) * (__bfloat162float(xr[d]) * rstd);
        }
        const float coeff = block_reduce_sum(dot_dy_y, s_red) * inv_d;

        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float yv = __bfloat162float(xr[d]) * rstd;
            const float g = rstd * (__bfloat162float(dyr[d]) - coeff * yv);
            if constexpr (ADD_TO_EXISTING) {
                dxr[d] = __float2bfloat16_rn(__bfloat162float(dxr[d]) + g);
            } else {
                dxr[d] = __float2bfloat16_rn(g);
            }
        }
        __syncthreads();
    }
}

/* ===========================================================================
 * 1b. Exact Inkling-2 BlockAttnRes / MessageAttnRes Kernels
 *     S in [0, 15], Q in [1, 4], zero local arrays with runtime indices.
 * =========================================================================== */
template <int Q_T, bool Q_IS_F32>
__global__ void k_bar_fwd_vec8(
    const __nv_bfloat16* __restrict__ normed_blocks,
    const __nv_bfloat16* __restrict__ partial,
    const void* __restrict__ queries,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ weights_out,
    int BT,
    int D8,
    int S,
    float inv_d,
    float inv_sqrt_d,
    float eps
) {
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t bt_sz = static_cast<size_t>(BT);
    const size_t block_stride = bt_sz * D;
    const int S1 = S + 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_red[32 * Q_T];
    __shared__ float s_scores[Q_T][kMaxBarK];
    __shared__ float s_w[Q_T][kMaxBarK];

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t tok_off = static_cast<size_t>(t) * D;
        const __nv_bfloat16* part_t = partial + tok_off;

        /* 1. Compute rstd of partial[t, :] */
        float sum_sq = 0.0f;
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            float pf[8];
            load_bf16x8_to_f32(part_t + (static_cast<size_t>(d8) << 3), pf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum_sq += pf[i] * pf[i];
            }
        }
        const float tot_sq = block_reduce_sum(sum_sq, s_red);
        const float rstd_p = rsqrtf(tot_sq * inv_d + eps);

        /* 2. scores[q, s] = dot(K[s, t], queries[q]) * inv_sqrt_d */
        for (int s = 0; s < S1; ++s) {
            const __nv_bfloat16* k_src = (s < S)
                ? (normed_blocks + static_cast<size_t>(s) * block_stride + tok_off)
                : part_t;
            const float k_scale = (s < S) ? 1.0f : rstd_p;

            float dot[Q_T];
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                dot[q] = 0.0f;
            }
            for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
                const size_t off = static_cast<size_t>(d8) << 3;
                float kf[8];
                load_bf16x8_to_f32(k_src + off, kf);
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    float qf[8];
                    load_query_8(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                    float acc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc += kf[i] * qf[i];
                    }
                    dot[q] += acc;
                }
            }
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float wv = warp_reduce_sum(dot[q]);
                if (lane == 0) s_red[q * 32 + warp] = wv;
            }
            __syncthreads();
            if (warp < Q_T) {
                float bv = (lane < nwarps) ? s_red[warp * 32 + lane] : 0.0f;
                bv = warp_reduce_sum(bv);
                if (lane == 0) {
                    s_scores[warp][s] = bv * k_scale * inv_sqrt_d;
                }
            }
            __syncthreads();
        }

        /* 3. Softmax over s in [0, S] (one warp per query, lane < 16) */
        if (warp < Q_T) {
            const float sc = (lane < S1) ? s_scores[warp][lane] : -1e30f;
            const float m = warp_reduce_max16(sc);
            const float ex = (lane < S1) ? fast_exp2((sc - m) * kLog2e) : 0.0f;
            const float inv_sum = 1.0f / fmaxf(warp_reduce_sum16(ex), 1e-30f);
            if (lane < S1) {
                const float wv = ex * inv_sum;
                s_w[warp][lane] = wv;
                if (weights_out) {
                    weights_out[(static_cast<size_t>(t) * Q_T + warp) * S1 + lane] = wv;
                }
            }
        }
        __syncthreads();

        /* 4. out[q, t, d] = sum_{s=0..S} w[q, s] * K[s, t, d] */
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            const size_t off = static_cast<size_t>(d8) << 3;
            float acc[Q_T][8];
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[q][i] = 0.0f;
                }
            }
            for (int s = 0; s < S1; ++s) {
                const __nv_bfloat16* k_src = (s < S)
                    ? (normed_blocks + static_cast<size_t>(s) * block_stride + tok_off)
                    : part_t;
                const float k_scale = (s < S) ? 1.0f : rstd_p;
                float kf[8];
                load_bf16x8_to_f32(k_src + off, kf);
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    const float wq = s_w[q][s] * k_scale;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[q][i] += wq * kf[i];
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                store_f32_to_bf16x8(out + static_cast<size_t>(q) * block_stride + tok_off + off, acc[q]);
            }
        }
        __syncthreads();
    }
}

template <int Q_T, bool Q_IS_F32>
__global__ void k_bar_fwd_scalar(
    const __nv_bfloat16* __restrict__ normed_blocks,
    const __nv_bfloat16* __restrict__ partial,
    const void* __restrict__ queries,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ weights_out,
    int BT,
    int D,
    int S,
    float inv_d,
    float inv_sqrt_d,
    float eps
) {
    const size_t d_sz = static_cast<size_t>(D);
    const size_t block_stride = static_cast<size_t>(BT) * d_sz;
    const int S1 = S + 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_red[32 * Q_T];
    __shared__ float s_scores[Q_T][kMaxBarK];
    __shared__ float s_w[Q_T][kMaxBarK];

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t tok_off = static_cast<size_t>(t) * d_sz;
        const __nv_bfloat16* part_t = partial + tok_off;

        float sum_sq = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float pv = __bfloat162float(part_t[d]);
            sum_sq += pv * pv;
        }
        const float rstd_p = rsqrtf(block_reduce_sum(sum_sq, s_red) * inv_d + eps);

        for (int s = 0; s < S1; ++s) {
            const __nv_bfloat16* k_src = (s < S)
                ? (normed_blocks + static_cast<size_t>(s) * block_stride + tok_off)
                : part_t;
            const float k_scale = (s < S) ? 1.0f : rstd_p;

            float dot[Q_T];
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) dot[q] = 0.0f;

            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                const float kv = __bfloat162float(k_src[d]);
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    dot[q] += kv * load_query_elem(queries, Q_IS_F32, static_cast<size_t>(q) * d_sz + d);
                }
            }
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float wv = warp_reduce_sum(dot[q]);
                if (lane == 0) s_red[q * 32 + warp] = wv;
            }
            __syncthreads();
            if (warp < Q_T) {
                float bv = (lane < nwarps) ? s_red[warp * 32 + lane] : 0.0f;
                bv = warp_reduce_sum(bv);
                if (lane == 0) s_scores[warp][s] = bv * k_scale * inv_sqrt_d;
            }
            __syncthreads();
        }

        if (warp < Q_T) {
            const float sc = (lane < S1) ? s_scores[warp][lane] : -1e30f;
            const float m = warp_reduce_max16(sc);
            const float ex = (lane < S1) ? fast_exp2((sc - m) * kLog2e) : 0.0f;
            const float inv_sum = 1.0f / fmaxf(warp_reduce_sum16(ex), 1e-30f);
            if (lane < S1) {
                const float wv = ex * inv_sum;
                s_w[warp][lane] = wv;
                if (weights_out) {
                    weights_out[(static_cast<size_t>(t) * Q_T + warp) * S1 + lane] = wv;
                }
            }
        }
        __syncthreads();

        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc[Q_T];
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) acc[q] = 0.0f;

            for (int s = 0; s < S1; ++s) {
                const __nv_bfloat16* k_src = (s < S)
                    ? (normed_blocks + static_cast<size_t>(s) * block_stride + tok_off)
                    : part_t;
                const float kv = __bfloat162float(k_src[d]) * ((s < S) ? 1.0f : rstd_p);
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    acc[q] += s_w[q][s] * kv;
                }
            }
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                out[static_cast<size_t>(q) * block_stride + tok_off + d] = __float2bfloat16_rn(acc[q]);
            }
        }
        __syncthreads();
    }
}

template <int Q_T, bool Q_IS_F32, bool ADD_TO_EXISTING, bool USE_SMEM_DQ>
__global__ void k_bar_bwd_vec8(
    const __nv_bfloat16* __restrict__ normed_blocks,
    const __nv_bfloat16* __restrict__ partial,
    const void* __restrict__ queries,
    const float* __restrict__ weights_in,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_normed_blocks,
    __nv_bfloat16* __restrict__ d_partial,
    float* __restrict__ d_queries_f32,
    int BT,
    int D8,
    int S,
    float inv_d,
    float inv_sqrt_d,
    float eps
) {
    extern __shared__ float s_dq[];
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t block_stride = static_cast<size_t>(BT) * D;
    const int S1 = S + 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_red[32 * (2 * Q_T)];
    __shared__ float s_scores[Q_T][kMaxBarK];
    __shared__ float s_w[Q_T][kMaxBarK];
    __shared__ float s_dw[Q_T][kMaxBarK];
    __shared__ float s_ds[Q_T][kMaxBarK];

    if constexpr (USE_SMEM_DQ) {
        const int tot_dq = Q_T * (D8 << 3);
        for (int i = threadIdx.x; i < tot_dq; i += blockDim.x) {
            s_dq[i] = 0.0f;
        }
        __syncthreads();
    }

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t tok_off = static_cast<size_t>(t) * D;
        const __nv_bfloat16* part_t = partial + tok_off;

        /* 1. Recompute rstd_p of partial[t, :] */
        float sum_sq = 0.0f;
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            float pf[8];
            load_bf16x8_to_f32(part_t + (static_cast<size_t>(d8) << 3), pf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum_sq += pf[i] * pf[i];
        }
        const float rstd_p = rsqrtf(block_reduce_sum(sum_sq, s_red) * inv_d + eps);

        /* 2. Single fused pass over K[s]: compute dw[q, s] and (if weights_in==NULL) scores[q, s] */
        for (int s = 0; s < S1; ++s) {
            const __nv_bfloat16* k_src = (s < S)
                ? (normed_blocks + static_cast<size_t>(s) * block_stride + tok_off)
                : part_t;
            const float k_scale = (s < S) ? 1.0f : rstd_p;

            float dw_acc[Q_T];
            float sc_acc[Q_T];
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                dw_acc[q] = 0.0f;
                sc_acc[q] = 0.0f;
            }
            for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
                const size_t off = static_cast<size_t>(d8) << 3;
                float kf[8];
                load_bf16x8_to_f32(k_src + off, kf);
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    float dof[8];
                    load_bf16x8_to_f32(d_out + static_cast<size_t>(q) * block_stride + tok_off + off, dof);
                    float d_local = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d_local += kf[i] * dof[i];
                    dw_acc[q] += d_local;
                    if (!weights_in) {
                        float qf[8];
                        load_query_8(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                        float s_local = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) s_local += kf[i] * qf[i];
                        sc_acc[q] += s_local;
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float w_dw = warp_reduce_sum(dw_acc[q]);
                if (lane == 0) s_red[q * 32 + warp] = w_dw;
                if (!weights_in) {
                    const float w_sc = warp_reduce_sum(sc_acc[q]);
                    if (lane == 0) s_red[(Q_T + q) * 32 + warp] = w_sc;
                }
            }
            __syncthreads();
            if (warp < Q_T) {
                float b_dw = (lane < nwarps) ? s_red[warp * 32 + lane] : 0.0f;
                b_dw = warp_reduce_sum(b_dw);
                if (lane == 0) s_dw[warp][s] = b_dw * k_scale;
                if (!weights_in) {
                    float b_sc = (lane < nwarps) ? s_red[(Q_T + warp) * 32 + lane] : 0.0f;
                    b_sc = warp_reduce_sum(b_sc);
                    if (lane == 0) s_scores[warp][s] = b_sc * k_scale * inv_sqrt_d;
                }
            }
            __syncthreads();
        }

        /* 3. Softmax weights (if needed) + d_scores[q, s] = w[q, s] * (dw[q, s] - sum(w*dw)) */
        if (warp < Q_T) {
            float wv = 0.0f;
            if (weights_in) {
                wv = (lane < S1) ? weights_in[(static_cast<size_t>(t) * Q_T + warp) * S1 + lane] : 0.0f;
            } else {
                const float sc = (lane < S1) ? s_scores[warp][lane] : -1e30f;
                const float m = warp_reduce_max16(sc);
                const float ex = (lane < S1) ? fast_exp2((sc - m) * kLog2e) : 0.0f;
                const float inv_sum = 1.0f / fmaxf(warp_reduce_sum16(ex), 1e-30f);
                wv = (lane < S1) ? (ex * inv_sum) : 0.0f;
            }
            const float dwv = (lane < S1) ? s_dw[warp][lane] : 0.0f;
            const float w_dot_dw = warp_reduce_sum16(wv * dwv);
            if (lane < S1) {
                s_w[warp][lane] = wv;
                s_ds[warp][lane] = wv * (dwv - w_dot_dw);
            }
        }
        __syncthreads();

        /* 4a. d_normed_blocks[0..S-1], d_queries, and dot(d_p_norm, p_norm) */
        float dot_dp_pnorm = 0.0f;
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            const size_t off = static_cast<size_t>(d8) << 3;
            for (int s = 0; s < S; ++s) {
                const size_t nb_off = static_cast<size_t>(s) * block_stride + tok_off + off;
                float kf[8], dk[8];
                load_bf16x8_to_f32(normed_blocks + nb_off, kf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) dk[i] = 0.0f;

                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    const float wqs = s_w[q][s];
                    const float ds_sc = s_ds[q][s] * inv_sqrt_d;
                    float dof[8], qf[8];
                    load_bf16x8_to_f32(d_out + static_cast<size_t>(q) * block_stride + tok_off + off, dof);
                    load_query_8(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        dk[i] += wqs * dof[i] + ds_sc * qf[i];
                        if constexpr (USE_SMEM_DQ) {
                            s_dq[(q * 8 + i) * D8 + d8] += ds_sc * kf[i];
                        } else if (ds_sc != 0.0f) {
                            atomicAdd(&d_queries_f32[static_cast<size_t>(q) * D + off + i], ds_sc * kf[i]);
                        }
                    }
                }
                if constexpr (ADD_TO_EXISTING) {
                    add_f32_to_bf16x8(d_normed_blocks + nb_off, dk);
                } else {
                    store_f32_to_bf16x8(d_normed_blocks + nb_off, dk);
                }
            }

            /* s == S: p_norm = partial * rstd_p */
            float pf[8], dpn[8];
            load_bf16x8_to_f32(part_t + off, pf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                pf[i] *= rstd_p;
                dpn[i] = 0.0f;
            }
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float wqS = s_w[q][S];
                const float ds_sc = s_ds[q][S] * inv_sqrt_d;
                float dof[8], qf[8];
                load_bf16x8_to_f32(d_out + static_cast<size_t>(q) * block_stride + tok_off + off, dof);
                load_query_8(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dpn[i] += wqS * dof[i] + ds_sc * qf[i];
                    if constexpr (USE_SMEM_DQ) {
                        s_dq[(q * 8 + i) * D8 + d8] += ds_sc * pf[i];
                    } else if (ds_sc != 0.0f) {
                        atomicAdd(&d_queries_f32[static_cast<size_t>(q) * D + off + i], ds_sc * pf[i]);
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot_dp_pnorm += dpn[i] * pf[i];
            }
        }

        const float coeff = block_reduce_sum(dot_dp_pnorm, s_red) * inv_d;

        /* 4b. Push d_p_norm through unweighted RMSNorm Jacobian into d_partial (do NOT touch d_queries) */
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            const size_t off = static_cast<size_t>(d8) << 3;
            float pf[8], dpn[8], dpart[8];
            load_bf16x8_to_f32(part_t + off, pf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                pf[i] *= rstd_p;
                dpn[i] = 0.0f;
            }
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float wqS = s_w[q][S];
                const float ds_sc = s_ds[q][S] * inv_sqrt_d;
                float dof[8], qf[8];
                load_bf16x8_to_f32(d_out + static_cast<size_t>(q) * block_stride + tok_off + off, dof);
                load_query_8(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dpn[i] += wqS * dof[i] + ds_sc * qf[i];
                }
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                dpart[i] = rstd_p * (dpn[i] - coeff * pf[i]);
            }
            if constexpr (ADD_TO_EXISTING) {
                add_f32_to_bf16x8(d_partial + tok_off + off, dpart);
            } else {
                store_f32_to_bf16x8(d_partial + tok_off + off, dpart);
            }
        }
        __syncthreads();
    }

    if constexpr (USE_SMEM_DQ) {
        __syncthreads();
        for (int d8 = threadIdx.x; d8 < D8; d8 += blockDim.x) {
            const size_t off = static_cast<size_t>(d8) << 3;
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float val = s_dq[(q * 8 + i) * D8 + d8];
                    if (val != 0.0f) {
                        atomicAdd(&d_queries_f32[static_cast<size_t>(q) * D + off + i], val);
                    }
                }
            }
        }
    }
}

template <int Q_T, bool Q_IS_F32, bool ADD_TO_EXISTING, bool USE_SMEM_DQ>
__global__ void k_bar_bwd_scalar(
    const __nv_bfloat16* __restrict__ normed_blocks,
    const __nv_bfloat16* __restrict__ partial,
    const void* __restrict__ queries,
    const float* __restrict__ weights_in,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_normed_blocks,
    __nv_bfloat16* __restrict__ d_partial,
    float* __restrict__ d_queries_f32,
    int BT,
    int D,
    int S,
    float inv_d,
    float inv_sqrt_d,
    float eps
) {
    extern __shared__ float s_dq[];
    const size_t d_sz = static_cast<size_t>(D);
    const size_t block_stride = static_cast<size_t>(BT) * d_sz;
    const int S1 = S + 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_red[32 * (2 * Q_T)];
    __shared__ float s_scores[Q_T][kMaxBarK];
    __shared__ float s_w[Q_T][kMaxBarK];
    __shared__ float s_dw[Q_T][kMaxBarK];
    __shared__ float s_ds[Q_T][kMaxBarK];

    if constexpr (USE_SMEM_DQ) {
        const int tot_dq = Q_T * D;
        for (int i = threadIdx.x; i < tot_dq; i += blockDim.x) {
            s_dq[i] = 0.0f;
        }
        __syncthreads();
    }

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t tok_off = static_cast<size_t>(t) * d_sz;
        const __nv_bfloat16* part_t = partial + tok_off;

        float sum_sq = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float pv = __bfloat162float(part_t[d]);
            sum_sq += pv * pv;
        }
        const float rstd_p = rsqrtf(block_reduce_sum(sum_sq, s_red) * inv_d + eps);

        for (int s = 0; s < S1; ++s) {
            const __nv_bfloat16* k_src = (s < S)
                ? (normed_blocks + static_cast<size_t>(s) * block_stride + tok_off)
                : part_t;
            const float k_scale = (s < S) ? 1.0f : rstd_p;

            float dw_acc[Q_T];
            float sc_acc[Q_T];
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                dw_acc[q] = 0.0f;
                sc_acc[q] = 0.0f;
            }
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                const float kv = __bfloat162float(k_src[d]);
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    const float dov = __bfloat162float(d_out[static_cast<size_t>(q) * block_stride + tok_off + d]);
                    dw_acc[q] += kv * dov;
                    if (!weights_in) {
                        sc_acc[q] += kv * load_query_elem(queries, Q_IS_F32, static_cast<size_t>(q) * d_sz + d);
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float w_dw = warp_reduce_sum(dw_acc[q]);
                if (lane == 0) s_red[q * 32 + warp] = w_dw;
                if (!weights_in) {
                    const float w_sc = warp_reduce_sum(sc_acc[q]);
                    if (lane == 0) s_red[(Q_T + q) * 32 + warp] = w_sc;
                }
            }
            __syncthreads();
            if (warp < Q_T) {
                float b_dw = (lane < nwarps) ? s_red[warp * 32 + lane] : 0.0f;
                b_dw = warp_reduce_sum(b_dw);
                if (lane == 0) s_dw[warp][s] = b_dw * k_scale;
                if (!weights_in) {
                    float b_sc = (lane < nwarps) ? s_red[(Q_T + warp) * 32 + lane] : 0.0f;
                    b_sc = warp_reduce_sum(b_sc);
                    if (lane == 0) s_scores[warp][s] = b_sc * k_scale * inv_sqrt_d;
                }
            }
            __syncthreads();
        }

        if (warp < Q_T) {
            float wv = 0.0f;
            if (weights_in) {
                wv = (lane < S1) ? weights_in[(static_cast<size_t>(t) * Q_T + warp) * S1 + lane] : 0.0f;
            } else {
                const float sc = (lane < S1) ? s_scores[warp][lane] : -1e30f;
                const float m = warp_reduce_max16(sc);
                const float ex = (lane < S1) ? fast_exp2((sc - m) * kLog2e) : 0.0f;
                const float inv_sum = 1.0f / fmaxf(warp_reduce_sum16(ex), 1e-30f);
                wv = (lane < S1) ? (ex * inv_sum) : 0.0f;
            }
            const float dwv = (lane < S1) ? s_dw[warp][lane] : 0.0f;
            const float w_dot_dw = warp_reduce_sum16(wv * dwv);
            if (lane < S1) {
                s_w[warp][lane] = wv;
                s_ds[warp][lane] = wv * (dwv - w_dot_dw);
            }
        }
        __syncthreads();

        float dot_dp_pnorm = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            for (int s = 0; s < S; ++s) {
                const size_t nb_off = static_cast<size_t>(s) * block_stride + tok_off + d;
                const float kv = __bfloat162float(normed_blocks[nb_off]);
                float dk = 0.0f;
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    const float ds_sc = s_ds[q][s] * inv_sqrt_d;
                    const float dov = __bfloat162float(d_out[static_cast<size_t>(q) * block_stride + tok_off + d]);
                    const float qv = load_query_elem(queries, Q_IS_F32, static_cast<size_t>(q) * d_sz + d);
                    dk += s_w[q][s] * dov + ds_sc * qv;
                    if constexpr (USE_SMEM_DQ) {
                        s_dq[static_cast<size_t>(q) * d_sz + d] += ds_sc * kv;
                    } else if (ds_sc != 0.0f) {
                        atomicAdd(&d_queries_f32[static_cast<size_t>(q) * d_sz + d], ds_sc * kv);
                    }
                }
                if constexpr (ADD_TO_EXISTING) {
                    d_normed_blocks[nb_off] = __float2bfloat16_rn(__bfloat162float(d_normed_blocks[nb_off]) + dk);
                } else {
                    d_normed_blocks[nb_off] = __float2bfloat16_rn(dk);
                }
            }

            const float pv = __bfloat162float(part_t[d]) * rstd_p;
            float dpn = 0.0f;
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float ds_sc = s_ds[q][S] * inv_sqrt_d;
                const float dov = __bfloat162float(d_out[static_cast<size_t>(q) * block_stride + tok_off + d]);
                const float qv = load_query_elem(queries, Q_IS_F32, static_cast<size_t>(q) * d_sz + d);
                dpn += s_w[q][S] * dov + ds_sc * qv;
                if constexpr (USE_SMEM_DQ) {
                    s_dq[static_cast<size_t>(q) * d_sz + d] += ds_sc * pv;
                } else if (ds_sc != 0.0f) {
                    atomicAdd(&d_queries_f32[static_cast<size_t>(q) * d_sz + d], ds_sc * pv);
                }
            }
            dot_dp_pnorm += dpn * pv;
        }

        const float coeff = block_reduce_sum(dot_dp_pnorm, s_red) * inv_d;

        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float pv = __bfloat162float(part_t[d]) * rstd_p;
            float dpn = 0.0f;
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float ds_sc = s_ds[q][S] * inv_sqrt_d;
                const float dov = __bfloat162float(d_out[static_cast<size_t>(q) * block_stride + tok_off + d]);
                const float qv = load_query_elem(queries, Q_IS_F32, static_cast<size_t>(q) * d_sz + d);
                dpn += s_w[q][S] * dov + ds_sc * qv;
            }
            const float dpart = rstd_p * (dpn - coeff * pv);
            if constexpr (ADD_TO_EXISTING) {
                d_partial[tok_off + d] = __float2bfloat16_rn(__bfloat162float(d_partial[tok_off + d]) + dpart);
            } else {
                d_partial[tok_off + d] = __float2bfloat16_rn(dpart);
            }
        }
        __syncthreads();
    }

    if constexpr (USE_SMEM_DQ) {
        __syncthreads();
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            #pragma unroll
            for (int q = 0; q < Q_T; ++q) {
                const float val = s_dq[static_cast<size_t>(q) * d_sz + d];
                if (val != 0.0f) {
                    atomicAdd(&d_queries_f32[static_cast<size_t>(q) * d_sz + d], val);
                }
            }
        }
    }
}

/* ---------------------------------------------------------------------------
 * 1-Pass Register-Cached Fast Paths for BlockAttnRes / MessageAttnRes
 *   - S in [0, 6], Q in [1, 4], D % 8 == 0 && D <= 4096, 16B-aligned.
 *   - Reads partial, normed_blocks[0..S-1], and d_out[0..Q-1] ONCE from HBM.
 *   - Reads queries from __ldg (fits 100% in L1/L2, <= 36 KB for Q=4, D=2304).
 *   - Compile-time S_CAP with #pragma unroll keeps k_raw[] strictly in registers
 *     (0 bytes stack frame, 0 spills).
 * --------------------------------------------------------------------------- */
template <int Q_T, bool Q_IS_F32, int S_CAP, int MAX_VECS>
__global__ void k_bar_fwd_reg(
    const __nv_bfloat16* __restrict__ normed_blocks,
    const __nv_bfloat16* __restrict__ partial,
    const void* __restrict__ queries,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ weights_out,
    int BT,
    int D8,
    int S,
    float inv_d,
    float inv_sqrt_d,
    float eps
) {
    constexpr int kArrS = (S_CAP > 0) ? S_CAP : 1;
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t block_stride = static_cast<size_t>(BT) * D;
    const int S1 = S + 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_sum_sq[kMaxBarFastNWarps];
    __shared__ float s_dot[Q_T][S_CAP + 1][kMaxBarFastNWarps];
    __shared__ float s_w[Q_T][S_CAP + 1];
    __shared__ float s_rstd;

    /* For Q_T == 1, MAX_VECS == 1, hoist query into registers once per CTA */
    [[maybe_unused]] float q0_reg[(Q_T == 1 && MAX_VECS == 1) ? 8 : 1];
    if constexpr (Q_T == 1 && MAX_VECS == 1) {
        if (threadIdx.x < D8) {
            load_query_8_ldg(queries, Q_IS_F32, static_cast<size_t>(threadIdx.x) << 3, q0_reg);
        }
    }

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t tok_off = static_cast<size_t>(t) * D;
        const __nv_bfloat16* part_t = partial + tok_off;

        BF16x8 p_raw[MAX_VECS];
        BF16x8 k_raw[kArrS][MAX_VECS];

        /* 1. Pre-issue ALL HBM loads (partial + normed_blocks[0..S-1]) in parallel for max MLP */
        #pragma unroll
        for (int v = 0; v < MAX_VECS; ++v) {
            const int d8 = threadIdx.x + v * blockDim.x;
            if (d8 < D8) {
                p_raw[v] = load_bf16x8(part_t + (static_cast<size_t>(d8) << 3));
            }
        }
        #pragma unroll
        for (int s = 0; s < S_CAP; ++s) {
            if (s < S) {
                const __nv_bfloat16* nb_t = normed_blocks + static_cast<size_t>(s) * block_stride + tok_off;
                #pragma unroll
                for (int v = 0; v < MAX_VECS; ++v) {
                    const int d8 = threadIdx.x + v * blockDim.x;
                    if (d8 < D8) {
                        k_raw[s][v] = load_bf16x8(nb_t + (static_cast<size_t>(d8) << 3));
                    }
                }
            }
        }

        /* 2. Compute sum_sq + dot(partial, q) from register cache */
        float sum_sq = 0.0f;
        float dot_p[Q_T];
        #pragma unroll
        for (int q = 0; q < Q_T; ++q) dot_p[q] = 0.0f;

        #pragma unroll
        for (int v = 0; v < MAX_VECS; ++v) {
            const int d8 = threadIdx.x + v * blockDim.x;
            if (d8 < D8) {
                [[maybe_unused]] const size_t off = static_cast<size_t>(d8) << 3;
                float pf[8];
                unpack_bf16x8(p_raw[v], pf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) sum_sq = fmaf(pf[i], pf[i], sum_sq);
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    float acc = 0.0f;
                    if constexpr (Q_T == 1 && MAX_VECS == 1) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc = fmaf(pf[i], q0_reg[i], acc);
                    } else {
                        float qf[8];
                        load_query_8_ldg(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) acc = fmaf(pf[i], qf[i], acc);
                    }
                    dot_p[q] += acc;
                }
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) s_sum_sq[warp] = sum_sq;
        #pragma unroll
        for (int q = 0; q < Q_T; ++q) {
            const float wv = warp_reduce_sum(dot_p[q]);
            if (lane == 0) s_dot[q][S_CAP][warp] = wv;
        }

        /* 3. Compute dot(K[s], q) from register cache */
        #pragma unroll
        for (int s = 0; s < S_CAP; ++s) {
            if (s < S) {
                float dot_s[Q_T];
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) dot_s[q] = 0.0f;

                #pragma unroll
                for (int v = 0; v < MAX_VECS; ++v) {
                    const int d8 = threadIdx.x + v * blockDim.x;
                    if (d8 < D8) {
                        [[maybe_unused]] const size_t off = static_cast<size_t>(d8) << 3;
                        float kf[8];
                        unpack_bf16x8(k_raw[s][v], kf);
                        #pragma unroll
                        for (int q = 0; q < Q_T; ++q) {
                            float acc = 0.0f;
                            if constexpr (Q_T == 1 && MAX_VECS == 1) {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) acc = fmaf(kf[i], q0_reg[i], acc);
                            } else {
                                float qf[8];
                                load_query_8_ldg(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) acc = fmaf(kf[i], qf[i], acc);
                            }
                            dot_s[q] += acc;
                        }
                    }
                }
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    const float wv = warp_reduce_sum(dot_s[q]);
                    if (lane == 0) s_dot[q][s][warp] = wv;
                }
            }
        }
        __syncthreads();

        /* 4. Reduce sum_sq, scores, and softmax over s in [0, S] (zero extra barrier for weights_out) */
        if (warp < Q_T) {
            float tot_sq = (lane < nwarps) ? s_sum_sq[lane] : 0.0f;
            tot_sq = warp_reduce_sum16(tot_sq);
            const float rstd_p = rsqrtf(tot_sq * inv_d + eps);
            if (warp == 0 && lane == 0) s_rstd = rstd_p;

            for (int q = warp; q < Q_T; q += nwarps) {
                float my_sc = -1e30f;
                #pragma unroll
                for (int s = 0; s < S_CAP; ++s) {
                    if (s < S) {
                        float bv = (lane < nwarps) ? s_dot[q][s][lane] : 0.0f;
                        bv = warp_reduce_sum16(bv) * inv_sqrt_d;
                        if (lane == s) my_sc = bv;
                    }
                }
                {
                    float bv = (lane < nwarps) ? s_dot[q][S_CAP][lane] : 0.0f;
                    bv = warp_reduce_sum16(bv) * rstd_p * inv_sqrt_d;
                    if (lane == S) my_sc = bv;
                }
                const float m = warp_reduce_max16(my_sc);
                const float ex = (lane <= S) ? fast_exp2((my_sc - m) * kLog2e) : 0.0f;
                const float inv_sum = 1.0f / fmaxf(warp_reduce_sum16(ex), 1e-30f);
                if (lane <= S) {
                    const float wv = ex * inv_sum;
                    s_w[q][lane] = wv;
                    if (weights_out) {
                        weights_out[(static_cast<size_t>(t) * Q_T + q) * S1 + lane] = wv;
                    }
                }
            }
        }
        __syncthreads();

        /* 5. Streaming mix out[q, t, d] directly from register-cached p_raw & k_raw */
        const float rstd_p = s_rstd;
        #pragma unroll
        for (int q = 0; q < Q_T; ++q) {
            const float wp = s_w[q][S] * rstd_p;
            #pragma unroll
            for (int v = 0; v < MAX_VECS; ++v) {
                const int d8 = threadIdx.x + v * blockDim.x;
                if (d8 < D8) {
                    const size_t off = static_cast<size_t>(d8) << 3;
                    float pf[8], acc[8];
                    unpack_bf16x8(p_raw[v], pf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = wp * pf[i];
                    #pragma unroll
                    for (int s = 0; s < S_CAP; ++s) {
                        if (s < S) {
                            const float ws = s_w[q][s];
                            float kf[8];
                            unpack_bf16x8(k_raw[s][v], kf);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) acc[i] = fmaf(ws, kf[i], acc[i]);
                        }
                    }
                    store_f32_to_bf16x8_cs(out + static_cast<size_t>(q) * block_stride + tok_off + off, acc);
                }
            }
        }
        if (t + gridDim.x < BT) __syncthreads();
    }
}

template <int Q_T, bool Q_IS_F32, bool ADD_EX, bool HAS_WEIGHTS, int S_CAP, int MAX_VECS, bool USE_SMEM_DQ, bool USE_SMEM_RAW = false>
__global__ void __launch_bounds__(
    (MAX_VECS == 1) ? 288 : 256,
    (MAX_VECS == 1 && USE_SMEM_RAW && (Q_T == 3 || (Q_T == 4 && HAS_WEIGHTS)) && S_CAP <= 4) ? 2 :
    ((MAX_VECS == 1 && Q_T == 1 && S_CAP <= 4) ? 3 : 1)
) k_bar_bwd_reg(
    const __nv_bfloat16* __restrict__ normed_blocks,
    const __nv_bfloat16* __restrict__ partial,
    const void* __restrict__ queries,
    const float* __restrict__ weights_in,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_normed_blocks,
    __nv_bfloat16* __restrict__ d_partial,
    float* __restrict__ d_queries_f32,
    int BT,
    int D8,
    int S,
    float inv_d,
    float inv_sqrt_d,
    float eps
) {
    constexpr int kArrS = (S_CAP > 0) ? S_CAP : 1;
    extern __shared__ float s_dq[];
    BF16x8* s_raw = reinterpret_cast<BF16x8*>(s_dq);
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t block_stride = static_cast<size_t>(BT) * D;
    [[maybe_unused]] const int S1 = S + 1;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    const int stride_d8 = MAX_VECS * blockDim.x;

    __shared__ float s_sum_sq[kMaxBarFastNWarps];
    __shared__ float s_coeff_red[kMaxBarFastNWarps];
    __shared__ float s_dw_red[Q_T][S_CAP + 1][kMaxBarFastNWarps];
    [[maybe_unused]] __shared__ float s_sc_red[HAS_WEIGHTS ? 1 : Q_T][HAS_WEIGHTS ? 1 : (S_CAP + 1)][HAS_WEIGHTS ? 1 : kMaxBarFastNWarps];
    __shared__ float s_w[Q_T][S_CAP + 1];
    __shared__ float s_ds[Q_T][S_CAP + 1];
    __shared__ float s_rstd;

    float dq_acc[USE_SMEM_DQ ? 1 : Q_T][USE_SMEM_DQ ? 1 : MAX_VECS][USE_SMEM_DQ ? 1 : 8];
    if constexpr (USE_SMEM_DQ) {
        #pragma unroll
        for (int q = 0; q < Q_T; ++q) {
            #pragma unroll
            for (int v = 0; v < MAX_VECS; ++v) {
                const int d8 = threadIdx.x + v * blockDim.x;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_dq[(q * 8 + i) * stride_d8 + d8] = 0.0f;
                }
            }
        }
    } else {
        #pragma unroll
        for (int q = 0; q < Q_T; ++q) {
            #pragma unroll
            for (int v = 0; v < MAX_VECS; ++v) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dq_acc[q][v][i] = 0.0f;
                }
            }
        }
    }

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t tok_off = static_cast<size_t>(t) * D;
        const __nv_bfloat16* part_t = partial + tok_off;

        [[maybe_unused]] BF16x8 p_raw[USE_SMEM_RAW ? 1 : MAX_VECS];
        [[maybe_unused]] BF16x8 k_raw[USE_SMEM_RAW ? 1 : kArrS][USE_SMEM_RAW ? 1 : MAX_VECS];
        [[maybe_unused]] BF16x8 do_raw[(USE_SMEM_RAW || USE_SMEM_DQ) ? 1 : Q_T][(USE_SMEM_RAW || USE_SMEM_DQ) ? 1 : MAX_VECS];

        /* 1. Pre-issue ALL HBM reads (d_out[0..Q-1], partial, normed_blocks[0..S-1]) in parallel! */
        if constexpr (USE_SMEM_RAW) {
            const int d8 = threadIdx.x;
            if (d8 < D8) {
                const size_t off = static_cast<size_t>(d8) << 3;
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    s_raw[(1 + S_CAP + q) * stride_d8 + d8] =
                        load_bf16x8(d_out + static_cast<size_t>(q) * block_stride + tok_off + off);
                }
                s_raw[d8] = load_bf16x8(part_t + off);
                #pragma unroll
                for (int s = 0; s < S_CAP; ++s) {
                    if (s < S) {
                        s_raw[(1 + s) * stride_d8 + d8] =
                            load_bf16x8(normed_blocks + static_cast<size_t>(s) * block_stride + tok_off + off);
                    }
                }
            }
        } else {
            if constexpr (!USE_SMEM_DQ) {
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    const __nv_bfloat16* do_q = d_out + static_cast<size_t>(q) * block_stride + tok_off;
                    #pragma unroll
                    for (int v = 0; v < MAX_VECS; ++v) {
                        const int d8 = threadIdx.x + v * blockDim.x;
                        if (d8 < D8) {
                            do_raw[q][v] = load_bf16x8(do_q + (static_cast<size_t>(d8) << 3));
                        }
                    }
                }
            }
            #pragma unroll
            for (int v = 0; v < MAX_VECS; ++v) {
                const int d8 = threadIdx.x + v * blockDim.x;
                if (d8 < D8) {
                    p_raw[v] = load_bf16x8(part_t + (static_cast<size_t>(d8) << 3));
                }
            }
            #pragma unroll
            for (int s = 0; s < S_CAP; ++s) {
                if (s < S) {
                    const __nv_bfloat16* nb_t = normed_blocks + static_cast<size_t>(s) * block_stride + tok_off;
                    #pragma unroll
                    for (int v = 0; v < MAX_VECS; ++v) {
                        const int d8 = threadIdx.x + v * blockDim.x;
                        if (d8 < D8) {
                            k_raw[s][v] = load_bf16x8(nb_t + (static_cast<size_t>(d8) << 3));
                        }
                    }
                }
            }
        }

        /* 2a. sum_sq + dw (and scores only when !HAS_WEIGHTS) for partial */
        float sum_sq = 0.0f;
        float dw_q[Q_T];
        [[maybe_unused]] float sc_q[HAS_WEIGHTS ? 1 : Q_T];
        #pragma unroll
        for (int q = 0; q < Q_T; ++q) {
            dw_q[q] = 0.0f;
            if constexpr (!HAS_WEIGHTS) sc_q[q] = 0.0f;
        }
        #pragma unroll
        for (int v = 0; v < MAX_VECS; ++v) {
            const int d8 = threadIdx.x + v * blockDim.x;
            if (d8 < D8) {
                [[maybe_unused]] const size_t off = static_cast<size_t>(d8) << 3;
                const BF16x8 pv = USE_SMEM_RAW ? s_raw[d8] : p_raw[v];
                float pf[8];
                unpack_bf16x8(pv, pf);
                #pragma unroll
                for (int i = 0; i < 8; ++i) sum_sq += pf[i] * pf[i];
                #pragma unroll
                for (int q = 0; q < Q_T; ++q) {
                    const BF16x8 dov = USE_SMEM_RAW
                        ? s_raw[(1 + S_CAP + q) * stride_d8 + d8]
                        : (USE_SMEM_DQ
                            ? load_bf16x8(d_out + static_cast<size_t>(q) * block_stride + tok_off + off)
                            : do_raw[USE_SMEM_RAW || USE_SMEM_DQ ? 0 : q][USE_SMEM_RAW || USE_SMEM_DQ ? 0 : v]);
                    float dof[8];
                    unpack_bf16x8(dov, dof);
                    float d_loc = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) d_loc += pf[i] * dof[i];
                    dw_q[q] += d_loc;
                    if constexpr (!HAS_WEIGHTS) {
                        float qf[8];
                        load_query_8_ldg(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                        float s_loc = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) s_loc += pf[i] * qf[i];
                        sc_q[q] += s_loc;
                    }
                }
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0) s_sum_sq[warp] = sum_sq;
        #pragma unroll
        for (int q = 0; q < Q_T; ++q) {
            const float w_dw = warp_reduce_sum(dw_q[q]);
            if (lane == 0) s_dw_red[q][S_CAP][warp] = w_dw;
            if constexpr (!HAS_WEIGHTS) {
                const float w_sc = warp_reduce_sum(sc_q[q]);
                if (lane == 0) s_sc_red[q][S_CAP][warp] = w_sc;
            }
        }

        /* 2b. dw (and scores only when !HAS_WEIGHTS) for normed_blocks[0..S-1] */
        if constexpr (S_CAP > 0) {
            if constexpr (USE_SMEM_RAW) {
                #pragma unroll 1
                for (int s = 0; s < S; ++s) {
                    #pragma unroll
                    for (int q = 0; q < Q_T; ++q) {
                        dw_q[q] = 0.0f;
                        if constexpr (!HAS_WEIGHTS) sc_q[q] = 0.0f;
                    }
                    const int d8 = threadIdx.x;
                    if (d8 < D8) {
                        [[maybe_unused]] const size_t off = static_cast<size_t>(d8) << 3;
                        const BF16x8 kv = s_raw[(1 + s) * stride_d8 + d8];
                        float kf[8];
                        unpack_bf16x8(kv, kf);
                        for (int q = 0; q < Q_T; ++q) {
                            const BF16x8 dov = s_raw[(1 + S_CAP + q) * stride_d8 + d8];
                            float dof[8];
                            unpack_bf16x8(dov, dof);
                            float d_loc = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) d_loc += kf[i] * dof[i];
                            dw_q[q] += d_loc;
                            if constexpr (!HAS_WEIGHTS) {
                                float qf[8];
                                load_query_8_ldg(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                                float s_loc = 0.0f;
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) s_loc += kf[i] * qf[i];
                                sc_q[q] += s_loc;
                            }
                        }
                    }
                    #pragma unroll
                    for (int q = 0; q < Q_T; ++q) {
                        const float w_dw = warp_reduce_sum(dw_q[q]);
                        if (lane == 0) s_dw_red[q][s][warp] = w_dw;
                        if constexpr (!HAS_WEIGHTS) {
                            const float w_sc = warp_reduce_sum(sc_q[q]);
                            if (lane == 0) s_sc_red[q][s][warp] = w_sc;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int s = 0; s < S_CAP; ++s) {
                    if (s < S) {
                        #pragma unroll
                        for (int q = 0; q < Q_T; ++q) {
                            dw_q[q] = 0.0f;
                            if constexpr (!HAS_WEIGHTS) sc_q[q] = 0.0f;
                        }
                        #pragma unroll
                        for (int v = 0; v < MAX_VECS; ++v) {
                            const int d8 = threadIdx.x + v * blockDim.x;
                            if (d8 < D8) {
                                [[maybe_unused]] const size_t off = static_cast<size_t>(d8) << 3;
                                float kf[8];
                                unpack_bf16x8(k_raw[s][v], kf);
                                #pragma unroll
                                for (int q = 0; q < Q_T; ++q) {
                                    float dof[8];
                                    const BF16x8 dov = USE_SMEM_DQ
                                        ? load_bf16x8(d_out + static_cast<size_t>(q) * block_stride + tok_off + off)
                                        : do_raw[USE_SMEM_RAW || USE_SMEM_DQ ? 0 : q][USE_SMEM_RAW || USE_SMEM_DQ ? 0 : v];
                                    unpack_bf16x8(dov, dof);
                                    float d_loc = 0.0f;
                                    #pragma unroll
                                    for (int i = 0; i < 8; ++i) d_loc += kf[i] * dof[i];
                                    dw_q[q] += d_loc;
                                    if constexpr (!HAS_WEIGHTS) {
                                        float qf[8];
                                        load_query_8_ldg(queries, Q_IS_F32, static_cast<size_t>(q) * D + off, qf);
                                        float s_loc = 0.0f;
                                        #pragma unroll
                                        for (int i = 0; i < 8; ++i) s_loc += kf[i] * qf[i];
                                        sc_q[q] += s_loc;
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int q = 0; q < Q_T; ++q) {
                            const float w_dw = warp_reduce_sum(dw_q[q]);
                            if (lane == 0) s_dw_red[q][s][warp] = w_dw;
                            if constexpr (!HAS_WEIGHTS) {
                                const float w_sc = warp_reduce_sum(sc_q[q]);
                                if (lane == 0) s_sc_red[q][s][warp] = w_sc;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        /* 3. Reduce rstd_p, dw, (scores/softmax only if !HAS_WEIGHTS), and d_scores * inv_sqrt_d */
        if (warp < Q_T) {
            float tot_sq = (lane < nwarps) ? s_sum_sq[lane] : 0.0f;
            tot_sq = warp_reduce_sum16(tot_sq);
            const float rstd_p = rsqrtf(tot_sq * inv_d + eps);
            if (warp == 0 && lane == 0) s_rstd = rstd_p;

            for (int q = warp; q < Q_T; q += nwarps) {
                float my_dw = 0.0f;
                [[maybe_unused]] float my_sc = -1e30f;
                #pragma unroll
                for (int s = 0; s < S_CAP; ++s) {
                    if (s < S) {
                        float b_dw = (lane < nwarps) ? s_dw_red[q][s][lane] : 0.0f;
                        b_dw = warp_reduce_sum16(b_dw);
                        if (lane == s) my_dw = b_dw;
                        if constexpr (!HAS_WEIGHTS) {
                            float b_sc = (lane < nwarps) ? s_sc_red[q][s][lane] : 0.0f;
                            b_sc = warp_reduce_sum16(b_sc) * inv_sqrt_d;
                            if (lane == s) my_sc = b_sc;
                        }
                    }
                }
                {
                    float b_dw = (lane < nwarps) ? s_dw_red[q][S_CAP][lane] : 0.0f;
                    b_dw = warp_reduce_sum16(b_dw) * rstd_p;
                    if (lane == S) my_dw = b_dw;
                    if constexpr (!HAS_WEIGHTS) {
                        float b_sc = (lane < nwarps) ? s_sc_red[q][S_CAP][lane] : 0.0f;
                        b_sc = warp_reduce_sum16(b_sc) * rstd_p * inv_sqrt_d;
                        if (lane == S) my_sc = b_sc;
                    }
                }

                float wv = 0.0f;
                if constexpr (HAS_WEIGHTS) {
                    wv = (lane <= S) ? __ldg(&weights_in[(static_cast<size_t>(t) * Q_T + q) * S1 + lane]) : 0.0f;
                } else {
                    const float m = warp_reduce_max16(my_sc);
                    const float ex = (lane <= S) ? fast_exp2((my_sc - m) * kLog2e) : 0.0f;
                    const float inv_sum = 1.0f / fmaxf(warp_reduce_sum16(ex), 1e-30f);
                    wv = (lane <= S) ? (ex * inv_sum) : 0.0f;
                }
                const float w_dot_dw = warp_reduce_sum16(wv * ((lane <= S) ? my_dw : 0.0f));
                if (lane <= S) {
                    s_w[q][lane] = wv;
                    s_ds[q][lane] = wv * (my_dw - w_dot_dw) * inv_sqrt_d;
                }
            }
        }
        __syncthreads();

        /* 4a. Write d_normed_blocks[0..S-1] & accumulate dq from cached raw tensors */
        const float rstd_p = s_rstd;
        if constexpr (S_CAP > 0) {
            if constexpr (USE_SMEM_RAW) {
                const int d8 = threadIdx.x;
                #pragma unroll 1
                for (int s = 0; s < S; ++s) {
                    if (d8 < D8) {
                        const size_t off = static_cast<size_t>(d8) << 3;
                        const size_t nb_base = static_cast<size_t>(s) * block_stride + tok_off;
                        const BF16x8 kv = s_raw[(1 + s) * stride_d8 + d8];
                        float dk[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) dk[i] = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < Q_T; ++q) {
                            const BF16x8 dov = s_raw[(1 + S_CAP + q) * stride_d8 + d8];
                            const float wqs = s_w[q][s];
                            const float ds_sc = s_ds[q][s];
                            const size_t q_base = static_cast<size_t>(q) * D + off;
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                float qf4[4];
                                if constexpr (Q_IS_F32) {
                                    const float4 qa = __ldg(reinterpret_cast<const float4*>(
                                        static_cast<const float*>(queries) + q_base + (h << 2)));
                                    qf4[0] = qa.x; qf4[1] = qa.y; qf4[2] = qa.z; qf4[3] = qa.w;
                                } else {
                                    const uint2 qb = __ldg(reinterpret_cast<const uint2*>(
                                        static_cast<const __nv_bfloat16*>(queries) + q_base + (h << 2)));
                                    __nv_bfloat162 qp0, qp1;
                                    std::memcpy(&qp0, &qb.x, 4);
                                    std::memcpy(&qp1, &qb.y, 4);
                                    const float2 f0 = __bfloat1622float2(qp0);
                                    const float2 f1 = __bfloat1622float2(qp1);
                                    qf4[0] = f0.x; qf4[1] = f0.y; qf4[2] = f1.x; qf4[3] = f1.y;
                                }
                                #pragma unroll
                                for (int k = 0; k < 2; ++k) {
                                    const float2 kf2  = __bfloat1622float2(kv.p[2 * h + k]);
                                    const float2 dof2 = __bfloat1622float2(dov.p[2 * h + k]);
                                    const int i0 = 4 * h + 2 * k;
                                    const int i1 = i0 + 1;
                                    dk[i0] += wqs * dof2.x + ds_sc * qf4[2 * k];
                                    dk[i1] += wqs * dof2.y + ds_sc * qf4[2 * k + 1];
                                    dq_acc[q][0][i0] += ds_sc * kf2.x;
                                    dq_acc[q][0][i1] += ds_sc * kf2.y;
                                }
                            }
                        }
                        if constexpr (ADD_EX) {
                            add_f32_to_bf16x8(d_normed_blocks + nb_base + off, dk);
                        } else {
                            store_f32_to_bf16x8_cs(d_normed_blocks + nb_base + off, dk);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int s = 0; s < S_CAP; ++s) {
                    if (s < S) {
                        const size_t nb_base = static_cast<size_t>(s) * block_stride + tok_off;
                        #pragma unroll
                        for (int v = 0; v < MAX_VECS; ++v) {
                            const int d8 = threadIdx.x + v * blockDim.x;
                            if (d8 < D8) {
                                const size_t off = static_cast<size_t>(d8) << 3;
                                const BF16x8 kv = k_raw[s][v];
                                float dk[8] = {};
                                #pragma unroll
                                for (int q = 0; q < Q_T; ++q) {
                                    const BF16x8 dov = USE_SMEM_DQ
                                        ? load_bf16x8(d_out + static_cast<size_t>(q) * block_stride + tok_off + off)
                                        : do_raw[USE_SMEM_RAW || USE_SMEM_DQ ? 0 : q][USE_SMEM_RAW || USE_SMEM_DQ ? 0 : v];
                                    const float wqs = s_w[q][s];
                                    const float ds_sc = s_ds[q][s];
                                    const size_t q_base = static_cast<size_t>(q) * D + off;
                                    #pragma unroll
                                    for (int h = 0; h < 2; ++h) {
                                        float qf4[4];
                                        if constexpr (Q_IS_F32) {
                                            const float4 qa = __ldg(reinterpret_cast<const float4*>(
                                                static_cast<const float*>(queries) + q_base + (h << 2)));
                                            qf4[0] = qa.x; qf4[1] = qa.y; qf4[2] = qa.z; qf4[3] = qa.w;
                                        } else {
                                            const uint2 qb = __ldg(reinterpret_cast<const uint2*>(
                                                static_cast<const __nv_bfloat16*>(queries) + q_base + (h << 2)));
                                            __nv_bfloat162 qp0, qp1;
                                            std::memcpy(&qp0, &qb.x, 4);
                                            std::memcpy(&qp1, &qb.y, 4);
                                            const float2 f0 = __bfloat1622float2(qp0);
                                            const float2 f1 = __bfloat1622float2(qp1);
                                            qf4[0] = f0.x; qf4[1] = f0.y; qf4[2] = f1.x; qf4[3] = f1.y;
                                        }
                                        #pragma unroll
                                        for (int k = 0; k < 2; ++k) {
                                            const float2 kf2  = __bfloat1622float2(kv.p[2 * h + k]);
                                            const float2 dof2 = __bfloat1622float2(dov.p[2 * h + k]);
                                            const int i0 = 4 * h + 2 * k;
                                            const int i1 = i0 + 1;
                                            dk[i0] += wqs * dof2.x + ds_sc * qf4[2 * k];
                                            dk[i1] += wqs * dof2.y + ds_sc * qf4[2 * k + 1];
                                            if constexpr (USE_SMEM_DQ) {
                                                s_dq[(q * 8 + i0) * stride_d8 + d8] += ds_sc * kf2.x;
                                                s_dq[(q * 8 + i1) * stride_d8 + d8] += ds_sc * kf2.y;
                                            } else {
                                                dq_acc[q][v][i0] += ds_sc * kf2.x;
                                                dq_acc[q][v][i1] += ds_sc * kf2.y;
                                            }
                                        }
                                    }
                                }
                                if constexpr (ADD_EX) {
                                    add_f32_to_bf16x8(d_normed_blocks + nb_base + off, dk);
                                } else {
                                    store_f32_to_bf16x8_cs(d_normed_blocks + nb_base + off, dk);
                                }
                            }
                        }
                    }
                }
            }
        }

        /* 4b. Compute d_p_norm in registers, 1-barrier coeff reduce, push through RMSNorm Jacobian */
        float dpn_reg[MAX_VECS][8] = {};
        float dot_dp_pnorm = 0.0f;
        #pragma unroll
        for (int v = 0; v < MAX_VECS; ++v) {
            const int d8 = threadIdx.x + v * blockDim.x;
            if (d8 < D8) {
                const size_t off = static_cast<size_t>(d8) << 3;
                const BF16x8 pv = USE_SMEM_RAW ? s_raw[d8] : p_raw[v];
                for (int q = 0; q < Q_T; ++q) {
                    const BF16x8 dov = USE_SMEM_RAW
                        ? s_raw[(1 + S_CAP + q) * stride_d8 + d8]
                        : (USE_SMEM_DQ
                            ? load_bf16x8(d_out + static_cast<size_t>(q) * block_stride + tok_off + off)
                            : do_raw[USE_SMEM_RAW || USE_SMEM_DQ ? 0 : q][USE_SMEM_RAW || USE_SMEM_DQ ? 0 : v]);
                    const float wqS = s_w[q][S];
                    const float ds_sc = s_ds[q][S];
                    const size_t q_base = static_cast<size_t>(q) * D + off;
                    for (int h = 0; h < 2; ++h) {
                        float qf4[4];
                        if constexpr (Q_IS_F32) {
                            const float4 qa = __ldg(reinterpret_cast<const float4*>(
                                static_cast<const float*>(queries) + q_base + (h << 2)));
                            qf4[0] = qa.x; qf4[1] = qa.y; qf4[2] = qa.z; qf4[3] = qa.w;
                        } else {
                            const uint2 qb = __ldg(reinterpret_cast<const uint2*>(
                                static_cast<const __nv_bfloat16*>(queries) + q_base + (h << 2)));
                            __nv_bfloat162 qp0, qp1;
                            std::memcpy(&qp0, &qb.x, 4);
                            std::memcpy(&qp1, &qb.y, 4);
                            const float2 f0 = __bfloat1622float2(qp0);
                            const float2 f1 = __bfloat1622float2(qp1);
                            qf4[0] = f0.x; qf4[1] = f0.y; qf4[2] = f1.x; qf4[3] = f1.y;
                        }
                        for (int k = 0; k < 2; ++k) {
                            const float2 pf2  = __bfloat1622float2(pv.p[2 * h + k]);
                            const float2 dof2 = __bfloat1622float2(dov.p[2 * h + k]);
                            const int i0 = 4 * h + 2 * k;
                            const int i1 = i0 + 1;
                            dpn_reg[v][i0] += wqS * dof2.x + ds_sc * qf4[2 * k];
                            dpn_reg[v][i1] += wqS * dof2.y + ds_sc * qf4[2 * k + 1];
                            if constexpr (USE_SMEM_DQ) {
                                s_dq[(q * 8 + i0) * stride_d8 + d8] += ds_sc * (pf2.x * rstd_p);
                                s_dq[(q * 8 + i1) * stride_d8 + d8] += ds_sc * (pf2.y * rstd_p);
                            } else {
                                dq_acc[q][v][i0] += ds_sc * (pf2.x * rstd_p);
                                dq_acc[q][v][i1] += ds_sc * (pf2.y * rstd_p);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 pf2 = __bfloat1622float2(pv.p[k]);
                    dot_dp_pnorm += dpn_reg[v][2 * k] * (pf2.x * rstd_p) + dpn_reg[v][2 * k + 1] * (pf2.y * rstd_p);
                }
            }
        }
        dot_dp_pnorm = warp_reduce_sum(dot_dp_pnorm);
        if (lane == 0) s_coeff_red[warp] = dot_dp_pnorm;
        __syncthreads();
        float tot_dp = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < kMaxBarFastNWarps; ++w_i) {
            if (w_i < nwarps) tot_dp += s_coeff_red[w_i];
        }
        const float coeff = tot_dp * inv_d;

        #pragma unroll
        for (int v = 0; v < MAX_VECS; ++v) {
            const int d8 = threadIdx.x + v * blockDim.x;
            if (d8 < D8) {
                const size_t off = static_cast<size_t>(d8) << 3;
                const BF16x8 pv = USE_SMEM_RAW ? s_raw[d8] : p_raw[v];
                float dpart[8];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 pf2 = __bfloat1622float2(pv.p[k]);
                    dpart[2 * k]     = rstd_p * (dpn_reg[v][2 * k]     - coeff * (pf2.x * rstd_p));
                    dpart[2 * k + 1] = rstd_p * (dpn_reg[v][2 * k + 1] - coeff * (pf2.y * rstd_p));
                }
                if constexpr (ADD_EX) {
                    add_f32_to_bf16x8(d_partial + tok_off + off, dpart);
                } else {
                    store_f32_to_bf16x8_cs(d_partial + tok_off + off, dpart);
                }
            }
        }
        if (t + gridDim.x < BT) __syncthreads();
    }

    /* 5. Single atomicAdd flush per element per CTA */
    #pragma unroll
    for (int q = 0; q < Q_T; ++q) {
        #pragma unroll
        for (int v = 0; v < MAX_VECS; ++v) {
            const int d8 = threadIdx.x + v * blockDim.x;
            if (d8 < D8) {
                const size_t off = static_cast<size_t>(q) * D + (static_cast<size_t>(d8) << 3);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float val = USE_SMEM_DQ
                        ? s_dq[(q * 8 + i) * stride_d8 + d8]
                        : dq_acc[q][v][i];
                    if (val != 0.0f) {
                        atomicAdd(&d_queries_f32[off + i], val);
                    }
                }
            }
        }
    }
}

template <int Q_T, bool Q_IS_F32>
void launch_bar_fwd_t(
    cudaStream_t stream,
    const __nv_bfloat16* nb,
    const __nv_bfloat16* partial,
    const void* queries,
    __nv_bfloat16* out,
    float* weights_out,
    int BT, int D, int S, float eps, bool vec_ok
) {
    const float inv_d = 1.0f / static_cast<float>(D);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    if (vec_ok && S <= kMaxBarFastS && D <= 4096) {
        const int D8 = D >> 3;
        const int max_fwd_blocks = get_cached_sm_count() * 8;
        const int grid = (BT < max_fwd_blocks) ? BT : max_fwd_blocks;
        if (D == 2304 || D <= 2048) {
            const int threads = (D == 2304) ? 288 : (((D8 + 31) >> 5) << 5);
            if (S == 0) {
                k_bar_fwd_reg<Q_T, Q_IS_F32, 0, 1><<<grid, threads, 0, stream>>>(
                    nb, partial, queries, out, weights_out, BT, D8, S, inv_d, inv_sqrt_d, eps);
            } else if (S == 1) {
                k_bar_fwd_reg<Q_T, Q_IS_F32, 1, 1><<<grid, threads, 0, stream>>>(
                    nb, partial, queries, out, weights_out, BT, D8, S, inv_d, inv_sqrt_d, eps);
            } else if (S <= 2) {
                k_bar_fwd_reg<Q_T, Q_IS_F32, 2, 1><<<grid, threads, 0, stream>>>(
                    nb, partial, queries, out, weights_out, BT, D8, S, inv_d, inv_sqrt_d, eps);
            } else if (S <= 4) {
                k_bar_fwd_reg<Q_T, Q_IS_F32, 4, 1><<<grid, threads, 0, stream>>>(
                    nb, partial, queries, out, weights_out, BT, D8, S, inv_d, inv_sqrt_d, eps);
            } else {
                k_bar_fwd_reg<Q_T, Q_IS_F32, 6, 1><<<grid, threads, 0, stream>>>(
                    nb, partial, queries, out, weights_out, BT, D8, S, inv_d, inv_sqrt_d, eps);
            }
        } else {
            const int threads = ((((D8 + 1) >> 1) + 31) >> 5) << 5;
            k_bar_fwd_reg<Q_T, Q_IS_F32, 6, 2><<<grid, threads, 0, stream>>>(
                nb, partial, queries, out, weights_out, BT, D8, S, inv_d, inv_sqrt_d, eps);
        }
        return;
    }

    const int grid = (BT < kMaxPersistentBlocks) ? BT : kMaxPersistentBlocks;
    const int threads = (D >= 1024) ? 256 : 128;
    if (vec_ok) {
        k_bar_fwd_vec8<Q_T, Q_IS_F32><<<grid, threads, 0, stream>>>(
            nb, partial, queries, out, weights_out, BT, D >> 3, S, inv_d, inv_sqrt_d, eps
        );
    } else {
        k_bar_fwd_scalar<Q_T, Q_IS_F32><<<grid, threads, 0, stream>>>(
            nb, partial, queries, out, weights_out, BT, D, S, inv_d, inv_sqrt_d, eps
        );
    }
}

template <int Q_T, bool Q_IS_F32, bool ADD_EX, bool HAS_WEIGHTS, int S_CAP, int MAX_VECS>
void launch_bar_bwd_reg_t(
    cudaStream_t stream,
    const __nv_bfloat16* nb,
    const __nv_bfloat16* partial,
    const void* queries,
    const float* weights_in,
    const __nv_bfloat16* d_out,
    __nv_bfloat16* d_nb,
    __nv_bfloat16* d_partial,
    float* d_queries_f32,
    int grid, int threads, int BT, int D8, int S,
    float inv_d, float inv_sqrt_d, float eps
) {
    if constexpr (MAX_VECS == 1 && Q_T >= 3 && S_CAP <= 4 && S_CAP > 0) {
        const size_t smem_bytes = static_cast<size_t>(1 + S_CAP + Q_T) * static_cast<size_t>(threads) * sizeof(BF16x8);
        k_bar_bwd_reg<Q_T, Q_IS_F32, ADD_EX, HAS_WEIGHTS, S_CAP, MAX_VECS, false, true><<<grid, threads, smem_bytes, stream>>>(
            nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32,
            BT, D8, S, inv_d, inv_sqrt_d, eps);
    } else if constexpr (MAX_VECS == 1 && Q_T == 4 && S_CAP == 6) {
        const size_t dq_floats = static_cast<size_t>(Q_T) * 8u * static_cast<size_t>(MAX_VECS * threads);
        k_bar_bwd_reg<Q_T, Q_IS_F32, ADD_EX, HAS_WEIGHTS, S_CAP, MAX_VECS, true, false><<<grid, threads, dq_floats * sizeof(float), stream>>>(
            nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32,
            BT, D8, S, inv_d, inv_sqrt_d, eps);
    } else {
        k_bar_bwd_reg<Q_T, Q_IS_F32, ADD_EX, HAS_WEIGHTS, S_CAP, MAX_VECS, false, false><<<grid, threads, 0, stream>>>(
            nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32,
            BT, D8, S, inv_d, inv_sqrt_d, eps);
    }
}

template <int Q_T, bool Q_IS_F32, bool ADD_EX>
void launch_bar_bwd_t(
    cudaStream_t stream,
    const __nv_bfloat16* nb,
    const __nv_bfloat16* partial,
    const void* queries,
    const float* weights_in,
    const __nv_bfloat16* d_out,
    __nv_bfloat16* d_nb,
    __nv_bfloat16* d_partial,
    float* d_queries_f32,
    int BT, int D, int S, float eps, bool vec_ok
) {
    const float inv_d = 1.0f / static_cast<float>(D);
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    if (vec_ok && S <= kMaxBarFastS && D <= 4096) {
        const int D8 = D >> 3;
        const int max_bwd_blocks = get_cached_sm_count() * 8;
        const int grid = (BT < max_bwd_blocks) ? BT : max_bwd_blocks;
        const bool has_w = (weights_in != nullptr);

#define DISPATCH_BAR_BWD_HW(SC, MV) \
        do { \
            if (has_w) launch_bar_bwd_reg_t<Q_T, Q_IS_F32, ADD_EX, true, SC, MV>( \
                stream, nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32, \
                grid, threads, BT, D8, S, inv_d, inv_sqrt_d, eps); \
            else       launch_bar_bwd_reg_t<Q_T, Q_IS_F32, ADD_EX, false, SC, MV>( \
                stream, nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32, \
                grid, threads, BT, D8, S, inv_d, inv_sqrt_d, eps); \
        } while (0)

        if (D == 2304 || D <= 2048) {
            const int threads = (D == 2304) ? 288 : (((D8 + 31) >> 5) << 5);
            if (S == 0) {
                DISPATCH_BAR_BWD_HW(0, 1);
            } else if (Q_IS_F32 && S == 1) {
                DISPATCH_BAR_BWD_HW(1, 1);
            } else if (S <= 2) {
                DISPATCH_BAR_BWD_HW(2, 1);
            } else if (S <= 4) {
                DISPATCH_BAR_BWD_HW(4, 1);
            } else {
                DISPATCH_BAR_BWD_HW(6, 1);
            }
        } else {
            const int threads = ((((D8 + 1) >> 1) + 31) >> 5) << 5;
            DISPATCH_BAR_BWD_HW(6, 2);
        }
#undef DISPATCH_BAR_BWD_HW
        return;
    }

    const int grid = (BT < kMaxPersistentBlocks) ? BT : kMaxPersistentBlocks;
    const int threads = (D >= 1024) ? 256 : 128;
    const size_t dq_elems = static_cast<size_t>(Q_T) * static_cast<size_t>(D);
    const bool use_smem = (dq_elems <= static_cast<size_t>(kMaxBarSmemDqFloats));
    const size_t smem_bytes = use_smem ? (dq_elems * sizeof(float)) : 0u;

    if (vec_ok) {
        if (use_smem) {
            k_bar_bwd_vec8<Q_T, Q_IS_F32, ADD_EX, true><<<grid, threads, smem_bytes, stream>>>(
                nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32,
                BT, D >> 3, S, inv_d, inv_sqrt_d, eps
            );
        } else {
            k_bar_bwd_vec8<Q_T, Q_IS_F32, ADD_EX, false><<<grid, threads, 0, stream>>>(
                nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32,
                BT, D >> 3, S, inv_d, inv_sqrt_d, eps
            );
        }
    } else {
        if (use_smem) {
            k_bar_bwd_scalar<Q_T, Q_IS_F32, ADD_EX, true><<<grid, threads, smem_bytes, stream>>>(
                nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32,
                BT, D, S, inv_d, inv_sqrt_d, eps
            );
        } else {
            k_bar_bwd_scalar<Q_T, Q_IS_F32, ADD_EX, false><<<grid, threads, 0, stream>>>(
                nb, partial, queries, weights_in, d_out, d_nb, d_partial, d_queries_f32,
                BT, D, S, inv_d, inv_sqrt_d, eps
            );
        }
    }
}

/* ===========================================================================
 * 2. Exact Inkling-2 MessageGate Kernels (uint4 vectorized + scalar fallback)
 * =========================================================================== */
__global__ void k_msggate_fwd_vec8(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ msg,
    const __nv_bfloat16* __restrict__ fg_pre,
    const __nv_bfloat16* __restrict__ mg_pre,
    __nv_bfloat16* __restrict__ out,
    size_t n8
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n8; idx += stride) {
        const size_t off = idx << 3;
        const BF16x8 h8 = load_bf16x8(h + off);
        const BF16x8 m8 = load_bf16x8(msg + off);
        const BF16x8 f8 = load_bf16x8(fg_pre + off);
        const BF16x8 g8 = load_bf16x8(mg_pre + off);
        BF16x8 o8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 hf = __bfloat1622float2(h8.p[k]);
            const float2 mf = __bfloat1622float2(m8.p[k]);
            const float2 ff = __bfloat1622float2(f8.p[k]);
            const float2 gf = __bfloat1622float2(g8.p[k]);
            const float fg0 = fast_tanh_hw(ff.x);
            const float fg1 = fast_tanh_hw(ff.y);
            const float mg0 = fast_tanh_hw(gf.x);
            const float mg1 = fast_tanh_hw(gf.y);
            o8.p[k] = __float22bfloat162_rn(make_float2(
                fmaf(mg0, mf.x, (1.0f - fg0) * hf.x),
                fmaf(mg1, mf.y, (1.0f - fg1) * hf.y)
            ));
        }
        store_bf16x8_cs(out + off, o8);
    }
}

__global__ void k_msggate_fwd_scalar(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ msg,
    const __nv_bfloat16* __restrict__ fg_pre,
    const __nv_bfloat16* __restrict__ mg_pre,
    __nv_bfloat16* __restrict__ out,
    size_t n
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float hv = __bfloat162float(h[i]);
        const float mv = __bfloat162float(msg[i]);
        const float fp = __bfloat162float(fg_pre[i]);
        const float mp = __bfloat162float(mg_pre[i]);
        const float fg = fast_tanh_hw(fp);
        const float mg = fast_tanh_hw(mp);
        out[i] = __float2bfloat16_rn(fmaf(mg, mv, (1.0f - fg) * hv));
    }
}

__global__ void k_msggate_bwd_vec8(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ msg,
    const __nv_bfloat16* __restrict__ fg_pre,
    const __nv_bfloat16* __restrict__ mg_pre,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_h,
    __nv_bfloat16* __restrict__ d_msg,
    __nv_bfloat16* __restrict__ d_fg_pre,
    __nv_bfloat16* __restrict__ d_mg_pre,
    size_t n8
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n8; idx += stride) {
        const size_t off = idx << 3;
        const BF16x8 h8  = load_bf16x8(h + off);
        const BF16x8 m8  = load_bf16x8(msg + off);
        const BF16x8 f8  = load_bf16x8(fg_pre + off);
        const BF16x8 g8  = load_bf16x8(mg_pre + off);
        const BF16x8 do8 = load_bf16x8(d_out + off);
        BF16x8 dh8, dm8, df8, dg8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 hf  = __bfloat1622float2(h8.p[k]);
            const float2 mf  = __bfloat1622float2(m8.p[k]);
            const float2 ff  = __bfloat1622float2(f8.p[k]);
            const float2 gf  = __bfloat1622float2(g8.p[k]);
            const float2 dof = __bfloat1622float2(do8.p[k]);
            float df0, df1, dg0, dg1;
            const float fg0 = fast_tanh_hw_and_deriv(ff.x, df0);
            const float fg1 = fast_tanh_hw_and_deriv(ff.y, df1);
            const float mg0 = fast_tanh_hw_and_deriv(gf.x, dg0);
            const float mg1 = fast_tanh_hw_and_deriv(gf.y, dg1);
            dh8.p[k] = __float22bfloat162_rn(make_float2((1.0f - fg0) * dof.x, (1.0f - fg1) * dof.y));
            dm8.p[k] = __float22bfloat162_rn(make_float2(mg0 * dof.x, mg1 * dof.y));
            df8.p[k] = __float22bfloat162_rn(make_float2((-hf.x * dof.x) * df0, (-hf.y * dof.y) * df1));
            dg8.p[k] = __float22bfloat162_rn(make_float2((mf.x * dof.x) * dg0, (mf.y * dof.y) * dg1));
        }
        store_bf16x8_cs(d_h + off, dh8);
        store_bf16x8_cs(d_msg + off, dm8);
        store_bf16x8_cs(d_fg_pre + off, df8);
        store_bf16x8_cs(d_mg_pre + off, dg8);
    }
}

__global__ void k_msggate_bwd_scalar(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ msg,
    const __nv_bfloat16* __restrict__ fg_pre,
    const __nv_bfloat16* __restrict__ mg_pre,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_h,
    __nv_bfloat16* __restrict__ d_msg,
    __nv_bfloat16* __restrict__ d_fg_pre,
    __nv_bfloat16* __restrict__ d_mg_pre,
    size_t n
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float hv  = __bfloat162float(h[i]);
        const float mv  = __bfloat162float(msg[i]);
        const float fp  = __bfloat162float(fg_pre[i]);
        const float mp  = __bfloat162float(mg_pre[i]);
        const float dov = __bfloat162float(d_out[i]);
        float df, dg;
        const float fg = fast_tanh_hw_and_deriv(fp, df);
        const float mg = fast_tanh_hw_and_deriv(mp, dg);
        d_h[i]      = __float2bfloat16_rn((1.0f - fg) * dov);
        d_msg[i]    = __float2bfloat16_rn(mg * dov);
        d_fg_pre[i] = __float2bfloat16_rn((-hv * dov) * df);
        d_mg_pre[i] = __float2bfloat16_rn((mv * dov) * dg);
    }
}

/* ===========================================================================
 * 3a. O_gate: out = x * sigmoid(gate)
 * =========================================================================== */
__global__ void k_ogate_fwd_vec8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    size_t n8
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n8; idx += stride) {
        const size_t off = idx << 3;
        const BF16x8 x8 = load_bf16x8(x + off);
        const BF16x8 g8 = load_bf16x8(gate + off);
        BF16x8 o8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 xf = __bfloat1622float2(x8.p[k]);
            const float2 gf = __bfloat1622float2(g8.p[k]);
            o8.p[k] = __float22bfloat162_rn(make_float2(
                xf.x * fast_sigmoid(gf.x),
                xf.y * fast_sigmoid(gf.y)
            ));
        }
        store_bf16x8_cs(out + off, o8);
    }
}

__global__ void k_ogate_fwd_scalar(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    size_t n
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        out[i] = __float2bfloat16_rn(__bfloat162float(x[i]) * fast_sigmoid(__bfloat162float(gate[i])));
    }
}

__global__ void k_ogate_bwd_vec8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_x,
    __nv_bfloat16* __restrict__ d_gate,
    size_t n8
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n8; idx += stride) {
        const size_t off = idx << 3;
        const BF16x8 x8  = load_bf16x8(x + off);
        const BF16x8 g8  = load_bf16x8(gate + off);
        const BF16x8 do8 = load_bf16x8(d_out + off);
        BF16x8 dx8, dg8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 xf  = __bfloat1622float2(x8.p[k]);
            const float2 gf  = __bfloat1622float2(g8.p[k]);
            const float2 dof = __bfloat1622float2(do8.p[k]);
            const float s0 = fast_sigmoid(gf.x);
            const float s1 = fast_sigmoid(gf.y);
            dx8.p[k] = __float22bfloat162_rn(make_float2(dof.x * s0, dof.y * s1));
            dg8.p[k] = __float22bfloat162_rn(make_float2(
                dof.x * xf.x * s0 * (1.0f - s0),
                dof.y * xf.y * s1 * (1.0f - s1)
            ));
        }
        store_bf16x8_cs(d_x + off, dx8);
        store_bf16x8_cs(d_gate + off, dg8);
    }
}

__global__ void k_ogate_bwd_scalar(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_x,
    __nv_bfloat16* __restrict__ d_gate,
    size_t n
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float xv  = __bfloat162float(x[i]);
        const float s   = fast_sigmoid(__bfloat162float(gate[i]));
        const float dov = __bfloat162float(d_out[i]);
        d_x[i]    = __float2bfloat16_rn(dov * s);
        d_gate[i] = __float2bfloat16_rn(dov * xv * s * (1.0f - s));
    }
}

/* ===========================================================================
 * 3b. Interleaved SITU: gu[n, 2*j] = g, gu[n, 2*j+1] = u
 *     act = (cg * tanh(g/cg) * sigmoid(g)) * (cu * tanh(u/cu))
 *     Each uint4 load of gu yields 4 consecutive (g, u) bf16x2 pairs!
 * =========================================================================== */
__device__ __forceinline__ float situ_pair_fwd(
    float g, float u, bool use_gc, float gc, float inv_gc,
    bool use_uc, float uc, float inv_uc
) {
    const float sg = fast_sigmoid(g);
    const float fg = use_gc
        ? (gc * fast_tanh_hw(g * inv_gc) * sg)
        : (g * sg);
    const float fu = use_uc
        ? (uc * fast_tanh_hw(u * inv_uc))
        : u;
    return fg * fu;
}

__device__ __forceinline__ void situ_pair_bwd(
    float g, float u, float d_act,
    bool use_gc, float gc, float inv_gc,
    bool use_uc, float uc, float inv_uc,
    float& dg_out, float& du_out
) {
    const float sg = fast_sigmoid(g);
    const float dsg = sg * (1.0f - sg);
    float fg, dfg_dg;
    if (use_gc) {
        float dtg;
        const float cg_tg = gc * fast_tanh_hw_and_deriv(g * inv_gc, dtg);
        fg = cg_tg * sg;
        dfg_dg = fmaf(cg_tg, dsg, dtg * sg);
    } else {
        fg = g * sg;
        dfg_dg = fmaf(g, dsg, sg);
    }
    float fu, dfu_du;
    if (use_uc) {
        float dtu;
        fu = uc * fast_tanh_hw_and_deriv(u * inv_uc, dtu);
        dfu_du = dtu;
    } else {
        fu = u;
        dfu_du = 1.0f;
    }
    dg_out = d_act * fu * dfg_dg;
    du_out = d_act * fg * dfu_du;
}

template <bool USE_GC, bool USE_UC>
__global__ void k_situ_interleaved_fwd_vec8(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    size_t tot8,
    float gc, float inv_gc,
    float uc, float inv_uc
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot8; idx += stride) {
        const size_t out_off = idx << 3;
        const size_t gu_off  = idx << 4;
        const BF16x8 raw0 = load_bf16x8(gu + gu_off);
        const BF16x8 raw1 = load_bf16x8(gu + gu_off + 8);
        BF16x8 o8;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float2 p0 = __bfloat1622float2(raw0.p[2 * k]);
            const float2 p1 = __bfloat1622float2(raw0.p[2 * k + 1]);
            o8.p[k] = __float22bfloat162_rn(make_float2(
                situ_pair_fwd(p0.x, p0.y, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc),
                situ_pair_fwd(p1.x, p1.y, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc)
            ));
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float2 p0 = __bfloat1622float2(raw1.p[2 * k]);
            const float2 p1 = __bfloat1622float2(raw1.p[2 * k + 1]);
            o8.p[2 + k] = __float22bfloat162_rn(make_float2(
                situ_pair_fwd(p0.x, p0.y, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc),
                situ_pair_fwd(p1.x, p1.y, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc)
            ));
        }
        store_bf16x8_cs(out + out_off, o8);
    }
}

template <bool USE_GC, bool USE_UC>
__global__ void k_situ_interleaved_fwd_scalar(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    size_t tot,
    float gc, float inv_gc,
    float uc, float inv_uc
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += stride) {
        const float g = __bfloat162float(gu[i << 1]);
        const float u = __bfloat162float(gu[(i << 1) + 1]);
        out[i] = __float2bfloat16_rn(
            situ_pair_fwd(g, u, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc)
        );
    }
}

template <bool USE_GC, bool USE_UC>
__global__ void k_situ_interleaved_bwd_vec8(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_gu,
    size_t tot8,
    float gc, float inv_gc,
    float uc, float inv_uc
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot8; idx += stride) {
        const size_t out_off = idx << 3;
        const size_t gu_off  = idx << 4;
        const BF16x8 raw0 = load_bf16x8(gu + gu_off);
        const BF16x8 raw1 = load_bf16x8(gu + gu_off + 8);
        const BF16x8 do8  = load_bf16x8(d_out + out_off);
        BF16x8 dgu0, dgu1;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float2 dof = __bfloat1622float2(do8.p[k]);
            const float2 p0 = __bfloat1622float2(raw0.p[2 * k]);
            const float2 p1 = __bfloat1622float2(raw0.p[2 * k + 1]);
            float dg0, du0, dg1, du1;
            situ_pair_bwd(p0.x, p0.y, dof.x, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc, dg0, du0);
            situ_pair_bwd(p1.x, p1.y, dof.y, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc, dg1, du1);
            dgu0.p[2 * k]     = __float22bfloat162_rn(make_float2(dg0, du0));
            dgu0.p[2 * k + 1] = __float22bfloat162_rn(make_float2(dg1, du1));
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float2 dof = __bfloat1622float2(do8.p[2 + k]);
            const float2 p0 = __bfloat1622float2(raw1.p[2 * k]);
            const float2 p1 = __bfloat1622float2(raw1.p[2 * k + 1]);
            float dg0, du0, dg1, du1;
            situ_pair_bwd(p0.x, p0.y, dof.x, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc, dg0, du0);
            situ_pair_bwd(p1.x, p1.y, dof.y, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc, dg1, du1);
            dgu1.p[2 * k]     = __float22bfloat162_rn(make_float2(dg0, du0));
            dgu1.p[2 * k + 1] = __float22bfloat162_rn(make_float2(dg1, du1));
        }
        store_bf16x8_cs(d_gu + gu_off, dgu0);
        store_bf16x8_cs(d_gu + gu_off + 8, dgu1);
    }
}

template <bool USE_GC, bool USE_UC>
__global__ void k_situ_interleaved_bwd_scalar(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_gu,
    size_t tot,
    float gc, float inv_gc,
    float uc, float inv_uc
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < tot; i += stride) {
        const float g = __bfloat162float(gu[i << 1]);
        const float u = __bfloat162float(gu[(i << 1) + 1]);
        const float d_act = __bfloat162float(d_out[i]);
        float dg, du;
        situ_pair_bwd(g, u, d_act, USE_GC, gc, inv_gc, USE_UC, uc, inv_uc, dg, du);
        d_gu[i << 1]       = __float2bfloat16_rn(dg);
        d_gu[(i << 1) + 1] = __float2bfloat16_rn(du);
    }
}

/* ===========================================================================
 * 3c. SharedSwiGLUHub (contiguous split): g = gu[n, j], u = gu[n, FF + j]
 * =========================================================================== */
__global__ void k_silu_mul_fwd_vec8(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int N,
    int FF8
) {
    const size_t FF = static_cast<size_t>(FF8) << 3;
    const size_t row_stride = FF << 1;
    const size_t tot8 = static_cast<size_t>(N) * static_cast<size_t>(FF8);
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot8; idx += stride) {
        const size_t n = idx / static_cast<size_t>(FF8);
        const size_t j8 = idx - n * static_cast<size_t>(FF8);
        const size_t gu_g = n * row_stride + (j8 << 3);
        const BF16x8 g8 = load_bf16x8(gu + gu_g);
        const BF16x8 u8 = load_bf16x8(gu + gu_g + FF);
        BF16x8 o8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 gf = __bfloat1622float2(g8.p[k]);
            const float2 uf = __bfloat1622float2(u8.p[k]);
            o8.p[k] = __float22bfloat162_rn(make_float2(
                (gf.x * fast_sigmoid(gf.x)) * uf.x,
                (gf.y * fast_sigmoid(gf.y)) * uf.y
            ));
        }
        store_bf16x8_cs(out + (n * FF) + (j8 << 3), o8);
    }
}

__global__ void k_silu_mul_fwd_scalar(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    int N,
    int FF
) {
    const size_t ff_sz = static_cast<size_t>(FF);
    const size_t tot = static_cast<size_t>(N) * ff_sz;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        const size_t n = idx / ff_sz;
        const size_t j = idx - n * ff_sz;
        const size_t gu_g = n * (ff_sz << 1) + j;
        const float g = __bfloat162float(gu[gu_g]);
        const float u = __bfloat162float(gu[gu_g + ff_sz]);
        out[idx] = __float2bfloat16_rn((g * fast_sigmoid(g)) * u);
    }
}

__global__ void k_silu_mul_bwd_vec8(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_gu,
    int N,
    int FF8
) {
    const size_t FF = static_cast<size_t>(FF8) << 3;
    const size_t row_stride = FF << 1;
    const size_t tot8 = static_cast<size_t>(N) * static_cast<size_t>(FF8);
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot8; idx += stride) {
        const size_t n = idx / static_cast<size_t>(FF8);
        const size_t j8 = idx - n * static_cast<size_t>(FF8);
        const size_t gu_g = n * row_stride + (j8 << 3);
        const BF16x8 g8  = load_bf16x8(gu + gu_g);
        const BF16x8 u8  = load_bf16x8(gu + gu_g + FF);
        const BF16x8 do8 = load_bf16x8(d_out + (n * FF) + (j8 << 3));
        BF16x8 dg8, du8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 gf  = __bfloat1622float2(g8.p[k]);
            const float2 uf  = __bfloat1622float2(u8.p[k]);
            const float2 dof = __bfloat1622float2(do8.p[k]);
            const float s0 = fast_sigmoid(gf.x);
            const float s1 = fast_sigmoid(gf.y);
            const float silu0 = gf.x * s0;
            const float silu1 = gf.y * s1;
            const float dsilu0 = s0 * (1.0f + gf.x * (1.0f - s0));
            const float dsilu1 = s1 * (1.0f + gf.y * (1.0f - s1));
            dg8.p[k] = __float22bfloat162_rn(make_float2(dof.x * uf.x * dsilu0, dof.y * uf.y * dsilu1));
            du8.p[k] = __float22bfloat162_rn(make_float2(dof.x * silu0, dof.y * silu1));
        }
        store_bf16x8_cs(d_gu + gu_g, dg8);
        store_bf16x8_cs(d_gu + gu_g + FF, du8);
    }
}

__global__ void k_silu_mul_bwd_scalar(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_gu,
    int N,
    int FF
) {
    const size_t ff_sz = static_cast<size_t>(FF);
    const size_t tot = static_cast<size_t>(N) * ff_sz;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += stride) {
        const size_t n = idx / ff_sz;
        const size_t j = idx - n * ff_sz;
        const size_t gu_g = n * (ff_sz << 1) + j;
        const float g = __bfloat162float(gu[gu_g]);
        const float u = __bfloat162float(gu[gu_g + ff_sz]);
        const float dov = __bfloat162float(d_out[idx]);
        const float s = fast_sigmoid(g);
        const float silu = g * s;
        const float dsilu = s * (1.0f + g * (1.0f - s));
        d_gu[gu_g]         = __float2bfloat16_rn(dov * u * dsilu);
        d_gu[gu_g + ff_sz] = __float2bfloat16_rn(dov * silu);
    }
}

/* ===========================================================================
 * 4a. Exact Inkling-2 MultiScaleEngram Hash & Gather / Scatter
 * =========================================================================== */
__device__ __forceinline__ void compute_engram_hashes_u64(
    const uint32_t* __restrict__ tok_ids,
    int bt_idx, int T, uint64_t mask,
    uint32_t& h_bi, uint32_t& h_tri, uint32_t& h_skip
) {
    const int b = bt_idx / T;
    const int t = bt_idx - b * T;
    const size_t row = static_cast<size_t>(b) * static_cast<size_t>(T);
    const uint64_t x0 = static_cast<uint64_t>(tok_ids[row + static_cast<size_t>(t)]);
    const uint64_t x1 = (t >= 1) ? static_cast<uint64_t>(tok_ids[row + static_cast<size_t>(t - 1)]) : 0ULL;
    const uint64_t x2 = (t >= 2) ? static_cast<uint64_t>(tok_ids[row + static_cast<size_t>(t - 2)]) : 0ULL;
    h_bi   = static_cast<uint32_t>(((x0 * 1000003ULL) ^ (x1 * 9176ULL + 17ULL)) & mask);
    h_tri  = static_cast<uint32_t>(((x0 * 1000003ULL) ^ (x1 * 9176ULL) ^ (x2 * 1315423911ULL + 31ULL)) & mask);
    h_skip = static_cast<uint32_t>(((x0 * 2654435761ULL) ^ (x2 * 2246822519ULL + 53ULL)) & mask);
}

__global__ void k_engram_gather_fwd_vec8(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ tab_bi,
    const __nv_bfloat16* __restrict__ tab_tri,
    const __nv_bfloat16* __restrict__ tab_skip,
    __nv_bfloat16* __restrict__ e_out,
    int BT, int T, uint64_t mask, int dh8
) {
    const size_t dh = static_cast<size_t>(dh8) << 3;
    const size_t stride_out = dh * 3u;
    const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(dh8);
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const int bt = static_cast<int>(idx / static_cast<size_t>(dh8));
        const size_t j8 = (idx - static_cast<size_t>(bt) * static_cast<size_t>(dh8)) << 3;
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes_u64(tok_ids, bt, T, mask, h_bi, h_tri, h_skip);
        __nv_bfloat16* dst = e_out + static_cast<size_t>(bt) * stride_out;
        store_bf16x8(dst + j8, load_bf16x8(tab_bi + static_cast<size_t>(h_bi) * dh + j8));
        store_bf16x8(dst + dh + j8, load_bf16x8(tab_tri + static_cast<size_t>(h_tri) * dh + j8));
        store_bf16x8(dst + 2u * dh + j8, load_bf16x8(tab_skip + static_cast<size_t>(h_skip) * dh + j8));
    }
}

__global__ void k_engram_gather_fwd_scalar(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ tab_bi,
    const __nv_bfloat16* __restrict__ tab_tri,
    const __nv_bfloat16* __restrict__ tab_skip,
    __nv_bfloat16* __restrict__ e_out,
    int BT, int T, uint64_t mask, int d_head
) {
    const size_t dh = static_cast<size_t>(d_head);
    const size_t stride_out = dh * 3u;
    const size_t tot = static_cast<size_t>(BT) * dh;
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const int bt = static_cast<int>(idx / dh);
        const size_t j = idx - static_cast<size_t>(bt) * dh;
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes_u64(tok_ids, bt, T, mask, h_bi, h_tri, h_skip);
        __nv_bfloat16* dst = e_out + static_cast<size_t>(bt) * stride_out;
        dst[j]          = tab_bi[static_cast<size_t>(h_bi) * dh + j];
        dst[dh + j]     = tab_tri[static_cast<size_t>(h_tri) * dh + j];
        dst[2u * dh + j] = tab_skip[static_cast<size_t>(h_skip) * dh + j];
    }
}

template <bool IS_F32>
__global__ void k_engram_gather_bwd_vec2(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ d_e,
    void* __restrict__ d_tab_bi,
    void* __restrict__ d_tab_tri,
    void* __restrict__ d_tab_skip,
    int BT, int T, uint64_t mask, int dh2
) {
    const size_t dh = static_cast<size_t>(dh2) << 1;
    const size_t stride_in = dh * 3u;
    const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(dh2);
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const int bt = static_cast<int>(idx / static_cast<size_t>(dh2));
        const size_t j2 = idx - static_cast<size_t>(bt) * static_cast<size_t>(dh2);
        const size_t j = j2 << 1;
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes_u64(tok_ids, bt, T, mask, h_bi, h_tri, h_skip);
        const __nv_bfloat16* src = d_e + static_cast<size_t>(bt) * stride_in;
        const float2 g_bi   = make_float2(__bfloat162float(src[j]), __bfloat162float(src[j + 1]));
        const float2 g_tri  = make_float2(__bfloat162float(src[dh + j]), __bfloat162float(src[dh + j + 1]));
        const float2 g_skip = make_float2(__bfloat162float(src[2u * dh + j]), __bfloat162float(src[2u * dh + j + 1]));

        const size_t off_bi   = static_cast<size_t>(h_bi) * dh + j;
        const size_t off_tri  = static_cast<size_t>(h_tri) * dh + j;
        const size_t off_skip = static_cast<size_t>(h_skip) * dh + j;
        if constexpr (IS_F32) {
            float* bi   = static_cast<float*>(d_tab_bi);
            float* tri  = static_cast<float*>(d_tab_tri);
            float* skip = static_cast<float*>(d_tab_skip);
            atomicAdd(bi + off_bi, g_bi.x);       atomicAdd(bi + off_bi + 1, g_bi.y);
            atomicAdd(tri + off_tri, g_tri.x);    atomicAdd(tri + off_tri + 1, g_tri.y);
            atomicAdd(skip + off_skip, g_skip.x); atomicAdd(skip + off_skip + 1, g_skip.y);
        } else {
            __nv_bfloat162* bi   = static_cast<__nv_bfloat162*>(d_tab_bi);
            __nv_bfloat162* tri  = static_cast<__nv_bfloat162*>(d_tab_tri);
            __nv_bfloat162* skip = static_cast<__nv_bfloat162*>(d_tab_skip);
            bf16x2_atomic_add(bi + (off_bi >> 1), g_bi.x, g_bi.y);
            bf16x2_atomic_add(tri + (off_tri >> 1), g_tri.x, g_tri.y);
            bf16x2_atomic_add(skip + (off_skip >> 1), g_skip.x, g_skip.y);
        }
    }
}

template <bool IS_F32>
__global__ void k_engram_gather_bwd_scalar(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ d_e,
    void* __restrict__ d_tab_bi,
    void* __restrict__ d_tab_tri,
    void* __restrict__ d_tab_skip,
    int BT, int T, uint64_t mask, int d_head
) {
    const size_t dh = static_cast<size_t>(d_head);
    const size_t stride_in = dh * 3u;
    const size_t tot = static_cast<size_t>(BT) * dh;
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const int bt = static_cast<int>(idx / dh);
        const size_t j = idx - static_cast<size_t>(bt) * dh;
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes_u64(tok_ids, bt, T, mask, h_bi, h_tri, h_skip);
        const __nv_bfloat16* src = d_e + static_cast<size_t>(bt) * stride_in;
        const float g_bi   = __bfloat162float(src[j]);
        const float g_tri  = __bfloat162float(src[dh + j]);
        const float g_skip = __bfloat162float(src[2u * dh + j]);
        if constexpr (IS_F32) {
            atomicAdd(static_cast<float*>(d_tab_bi) + static_cast<size_t>(h_bi) * dh + j, g_bi);
            atomicAdd(static_cast<float*>(d_tab_tri) + static_cast<size_t>(h_tri) * dh + j, g_tri);
            atomicAdd(static_cast<float*>(d_tab_skip) + static_cast<size_t>(h_skip) * dh + j, g_skip);
        } else {
            bf16_atomic_add_scalar(static_cast<__nv_bfloat16*>(d_tab_bi) + static_cast<size_t>(h_bi) * dh + j, g_bi);
            bf16_atomic_add_scalar(static_cast<__nv_bfloat16*>(d_tab_tri) + static_cast<size_t>(h_tri) * dh + j, g_tri);
            bf16_atomic_add_scalar(static_cast<__nv_bfloat16*>(d_tab_skip) + static_cast<size_t>(h_skip) * dh + j, g_skip);
        }
    }
}

/* ===========================================================================
 * 4b. Exact Inkling-2 Fused Engram Residual Inject
 *     out = h + (sigmoid(gate_lin + gate_bias) * proj_e) * res_scale
 * =========================================================================== */
template <bool BIAS_IS_F32>
__global__ void k_engram_inject_fwd_vec8(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ gate_lin,
    const void* __restrict__ gate_bias,
    const __nv_bfloat16* __restrict__ proj_e,
    const float* __restrict__ res_scale,
    __nv_bfloat16* __restrict__ out,
    int BT, int D8
) {
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t tot8 = static_cast<size_t>(BT) * static_cast<size_t>(D8);
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot8; idx += step) {
        const size_t t = idx / static_cast<size_t>(D8);
        const size_t col = (idx - t * static_cast<size_t>(D8)) << 3;
        const size_t off = t * D + col;

        float hf[8], glf[8], pef[8], bf[8], rsf[8], of[8];
        load_bf16x8_to_f32(h + off, hf);
        load_bf16x8_to_f32(gate_lin + off, glf);
        load_bf16x8_to_f32(proj_e + off, pef);
        load_query_8(res_scale, true, col, rsf);
        if (gate_bias) {
            load_query_8(gate_bias, BIAS_IS_F32, col, bf);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) bf[i] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = fast_sigmoid(glf[i] + bf[i]);
            of[i] = hf[i] + (g * pef[i]) * rsf[i];
        }
        store_f32_to_bf16x8(out + off, of);
    }
}

template <bool BIAS_IS_F32>
__global__ void k_engram_inject_fwd_scalar(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ gate_lin,
    const void* __restrict__ gate_bias,
    const __nv_bfloat16* __restrict__ proj_e,
    const float* __restrict__ res_scale,
    __nv_bfloat16* __restrict__ out,
    int BT, int D
) {
    const size_t d_sz = static_cast<size_t>(D);
    const size_t tot = static_cast<size_t>(BT) * d_sz;
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const size_t t = idx / d_sz;
        const size_t col = idx - t * d_sz;
        const float bv = gate_bias ? load_query_elem(gate_bias, BIAS_IS_F32, col) : 0.0f;
        const float g = fast_sigmoid(__bfloat162float(gate_lin[idx]) + bv);
        out[idx] = __float2bfloat16_rn(
            __bfloat162float(h[idx]) + (g * __bfloat162float(proj_e[idx])) * res_scale[col]
        );
    }
}

/* 2D grid: x tiles columns (D8), y tiles rows (BT); register-accumulates d_gb & d_rs! */
template <bool BIAS_IS_F32>
__global__ void k_engram_inject_bwd_vec8(
    const __nv_bfloat16* __restrict__ gate_lin,
    const void* __restrict__ gate_bias,
    const __nv_bfloat16* __restrict__ proj_e,
    const float* __restrict__ res_scale,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_h,
    __nv_bfloat16* __restrict__ d_gate_lin,
    float* __restrict__ d_gate_bias_f32,
    __nv_bfloat16* __restrict__ d_proj_e,
    float* __restrict__ d_res_scale_f32,
    int BT, int D8
) {
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d8 >= D8) return;
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t col = static_cast<size_t>(d8) << 3;

    float bf[8], rsf[8], acc_gb[8], acc_rs[8];
    load_query_8(res_scale, true, col, rsf);
    if (gate_bias) {
        load_query_8(gate_bias, BIAS_IS_F32, col, bf);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) bf[i] = 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc_gb[i] = 0.0f;
        acc_rs[i] = 0.0f;
    }

    const bool copy_dh = (d_h != nullptr && d_h != d_out);
    for (int t = blockIdx.y; t < BT; t += gridDim.y) {
        const size_t off = static_cast<size_t>(t) * D + col;
        float glf[8], pef[8], dof[8], dgl[8], dpe[8];
        load_bf16x8_to_f32(gate_lin + off, glf);
        load_bf16x8_to_f32(proj_e + off, pef);
        const BF16x8 do8 = load_bf16x8(d_out + off);
        if (copy_dh) store_bf16x8(d_h + off, do8);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(do8.p[k]);
            dof[2 * k]     = f.x;
            dof[2 * k + 1] = f.y;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = fast_sigmoid(glf[i] + bf[i]);
            const float do_pe = dof[i] * pef[i];
            const float g_pe = g * pef[i];
            dpe[i] = dof[i] * g * rsf[i];
            dgl[i] = do_pe * rsf[i] * g * (1.0f - g);
            acc_gb[i] += dgl[i];
            acc_rs[i] += dof[i] * g_pe;
        }
        store_f32_to_bf16x8(d_gate_lin + off, dgl);
        store_f32_to_bf16x8(d_proj_e + off, dpe);
    }

    if (d_gate_bias_f32) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (acc_gb[i] != 0.0f) atomicAdd(&d_gate_bias_f32[col + i], acc_gb[i]);
        }
    }
    if (d_res_scale_f32) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (acc_rs[i] != 0.0f) atomicAdd(&d_res_scale_f32[col + i], acc_rs[i]);
        }
    }
}

template <bool BIAS_IS_F32>
__global__ void k_engram_inject_bwd_scalar(
    const __nv_bfloat16* __restrict__ gate_lin,
    const void* __restrict__ gate_bias,
    const __nv_bfloat16* __restrict__ proj_e,
    const float* __restrict__ res_scale,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_h,
    __nv_bfloat16* __restrict__ d_gate_lin,
    float* __restrict__ d_gate_bias_f32,
    __nv_bfloat16* __restrict__ d_proj_e,
    float* __restrict__ d_res_scale_f32,
    int BT, int D
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= D) return;
    const size_t d_sz = static_cast<size_t>(D);
    const float bv = gate_bias ? load_query_elem(gate_bias, BIAS_IS_F32, static_cast<size_t>(col)) : 0.0f;
    const float rsv = res_scale[col];
    float acc_gb = 0.0f;
    float acc_rs = 0.0f;
    const bool copy_dh = (d_h != nullptr && d_h != d_out);

    for (int t = blockIdx.y; t < BT; t += gridDim.y) {
        const size_t off = static_cast<size_t>(t) * d_sz + static_cast<size_t>(col);
        const float gl = __bfloat162float(gate_lin[off]);
        const float pe = __bfloat162float(proj_e[off]);
        const float dv = __bfloat162float(d_out[off]);
        if (copy_dh) d_h[off] = d_out[off];
        const float g = fast_sigmoid(gl + bv);
        const float dpe = dv * g * rsv;
        const float dgl = (dv * pe) * rsv * g * (1.0f - g);
        d_gate_lin[off] = __float2bfloat16_rn(dgl);
        d_proj_e[off]   = __float2bfloat16_rn(dpe);
        acc_gb += dgl;
        acc_rs += dv * g * pe;
    }
    if (d_gate_bias_f32 && acc_gb != 0.0f) atomicAdd(&d_gate_bias_f32[col], acc_gb);
    if (d_res_scale_f32 && acc_rs != 0.0f) atomicAdd(&d_res_scale_f32[col], acc_rs);
}

/* ===========================================================================
 * 4c. Exact Inkling-2 Per-Layer Unigram PLE Gather / Scatter
 * =========================================================================== */
__global__ void k_ple_gather_fwd_vec8(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ emb,
    __nv_bfloat16* __restrict__ out,
    int BT, uint32_t mask, int dp8
) {
    const size_t dp = static_cast<size_t>(dp8) << 3;
    const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(dp8);
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const size_t t = idx / static_cast<size_t>(dp8);
        const size_t j8 = (idx - t * static_cast<size_t>(dp8)) << 3;
        const uint32_t bkt = tok_ids[t] & mask;
        store_bf16x8(out + t * dp + j8, load_bf16x8(emb + static_cast<size_t>(bkt) * dp + j8));
    }
}

__global__ void k_ple_gather_fwd_scalar(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ emb,
    __nv_bfloat16* __restrict__ out,
    int BT, uint32_t mask, int d_ple
) {
    const size_t dp = static_cast<size_t>(d_ple);
    const size_t tot = static_cast<size_t>(BT) * dp;
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const size_t t = idx / dp;
        const size_t j = idx - t * dp;
        const uint32_t bkt = tok_ids[t] & mask;
        out[idx] = emb[static_cast<size_t>(bkt) * dp + j];
    }
}

template <bool IS_F32>
__global__ void k_ple_gather_bwd_vec2(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ d_out,
    void* __restrict__ d_emb,
    int BT, uint32_t mask, int dp2
) {
    const size_t dp = static_cast<size_t>(dp2) << 1;
    const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(dp2);
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const size_t t = idx / static_cast<size_t>(dp2);
        const size_t j = (idx - t * static_cast<size_t>(dp2)) << 1;
        const uint32_t bkt = tok_ids[t] & mask;
        const size_t src_off = t * dp + j;
        const size_t dst_off = static_cast<size_t>(bkt) * dp + j;
        const float g0 = __bfloat162float(d_out[src_off]);
        const float g1 = __bfloat162float(d_out[src_off + 1]);
        if constexpr (IS_F32) {
            float* de = static_cast<float*>(d_emb);
            atomicAdd(de + dst_off, g0);
            atomicAdd(de + dst_off + 1, g1);
        } else {
            bf16x2_atomic_add(static_cast<__nv_bfloat162*>(d_emb) + (dst_off >> 1), g0, g1);
        }
    }
}

template <bool IS_F32>
__global__ void k_ple_gather_bwd_scalar(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ d_out,
    void* __restrict__ d_emb,
    int BT, uint32_t mask, int d_ple
) {
    const size_t dp = static_cast<size_t>(d_ple);
    const size_t tot = static_cast<size_t>(BT) * dp;
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const size_t t = idx / dp;
        const size_t j = idx - t * dp;
        const uint32_t bkt = tok_ids[t] & mask;
        const float g = __bfloat162float(d_out[idx]);
        if constexpr (IS_F32) {
            atomicAdd(static_cast<float*>(d_emb) + static_cast<size_t>(bkt) * dp + j, g);
        } else {
            bf16_atomic_add_scalar(static_cast<__nv_bfloat16*>(d_emb) + static_cast<size_t>(bkt) * dp + j, g);
        }
    }
}

/* ===========================================================================
 * 4d. Exact X0 / Backout Scaled Residual Add
 * =========================================================================== */
__global__ void k_scaled_add_fwd_vec8(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ alpha_f32,
    float sign,
    __nv_bfloat16* __restrict__ out,
    size_t n8
) {
    const float a = sign * alpha_f32[0];
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n8; idx += step) {
        const size_t off = idx << 3;
        const BF16x8 h8 = load_bf16x8(h + off);
        const BF16x8 s8 = load_bf16x8(src + off);
        BF16x8 o8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 hf = __bfloat1622float2(h8.p[k]);
            const float2 sf = __bfloat1622float2(s8.p[k]);
            o8.p[k] = __float22bfloat162_rn(make_float2(hf.x + a * sf.x, hf.y + a * sf.y));
        }
        store_bf16x8_cs(out + off, o8);
    }
}

__global__ void k_scaled_add_fwd_scalar(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ alpha_f32,
    float sign,
    __nv_bfloat16* __restrict__ out,
    size_t n
) {
    const float a = sign * alpha_f32[0];
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        out[i] = __float2bfloat16_rn(__bfloat162float(h[i]) + a * __bfloat162float(src[i]));
    }
}

template <bool ADD_SRC>
__global__ void k_scaled_add_bwd_vec8(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ d_out,
    const float* __restrict__ alpha_f32,
    float sign,
    __nv_bfloat16* __restrict__ d_h,
    __nv_bfloat16* __restrict__ d_src,
    float* __restrict__ d_alpha_f32,
    size_t n8
) {
    __shared__ float s_red[32];
    const float a = sign * alpha_f32[0];
    const bool copy_dh = (d_h != nullptr && d_h != d_out);
    const bool need_da = (d_alpha_f32 != nullptr);
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    float dot_acc = 0.0f;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n8; idx += step) {
        const size_t off = idx << 3;
        const BF16x8 do8 = load_bf16x8(d_out + off);
        if (copy_dh) store_bf16x8(d_h + off, do8);
        if (need_da) {
            const BF16x8 s8 = load_bf16x8(src + off);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 dof = __bfloat1622float2(do8.p[k]);
                const float2 sf  = __bfloat1622float2(s8.p[k]);
                dot_acc += dof.x * sf.x + dof.y * sf.y;
            }
        }
        if (d_src) {
            if constexpr (ADD_SRC) {
                const BF16x8 ds8 = load_bf16x8(d_src + off);
                BF16x8 out8;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 dof = __bfloat1622float2(do8.p[k]);
                    const float2 dsf = __bfloat1622float2(ds8.p[k]);
                    out8.p[k] = __float22bfloat162_rn(make_float2(dsf.x + a * dof.x, dsf.y + a * dof.y));
                }
                store_bf16x8(d_src + off, out8);
            } else {
                BF16x8 out8;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 dof = __bfloat1622float2(do8.p[k]);
                    out8.p[k] = __float22bfloat162_rn(make_float2(a * dof.x, a * dof.y));
                }
                store_bf16x8(d_src + off, out8);
            }
        }
    }

    if (need_da) {
        const float tot = block_reduce_sum(dot_acc, s_red);
        if (threadIdx.x == 0 && tot != 0.0f) {
            atomicAdd(d_alpha_f32, sign * tot);
        }
    }
}

template <bool ADD_SRC>
__global__ void k_scaled_add_bwd_scalar(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ d_out,
    const float* __restrict__ alpha_f32,
    float sign,
    __nv_bfloat16* __restrict__ d_h,
    __nv_bfloat16* __restrict__ d_src,
    float* __restrict__ d_alpha_f32,
    size_t n
) {
    __shared__ float s_red[32];
    const float a = sign * alpha_f32[0];
    const bool copy_dh = (d_h != nullptr && d_h != d_out);
    const bool need_da = (d_alpha_f32 != nullptr);
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    float dot_acc = 0.0f;

    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        const float dov = __bfloat162float(d_out[i]);
        if (copy_dh) d_h[i] = d_out[i];
        if (need_da) dot_acc += dov * __bfloat162float(src[i]);
        if (d_src) {
            if constexpr (ADD_SRC) {
                d_src[i] = __float2bfloat16_rn(__bfloat162float(d_src[i]) + a * dov);
            } else {
                d_src[i] = __float2bfloat16_rn(a * dov);
            }
        }
    }

    if (need_da) {
        const float tot = block_reduce_sum(dot_acc, s_red);
        if (threadIdx.x == 0 && tot != 0.0f) {
            atomicAdd(d_alpha_f32, sign * tot);
        }
    }
}

/* ===========================================================================
 * 4e. Exact Loop-MoE Pass Router Bias Add
 * =========================================================================== */
__global__ void k_add_row_bias_fwd_vec8(
    const __nv_bfloat16* __restrict__ in,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int BT, int E8
) {
    const size_t E = static_cast<size_t>(E8) << 3;
    const size_t tot8 = static_cast<size_t>(BT) * static_cast<size_t>(E8);
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot8; idx += step) {
        const size_t t = idx / static_cast<size_t>(E8);
        const size_t col = (idx - t * static_cast<size_t>(E8)) << 3;
        const size_t off = t * E + col;
        float xf[8], bf[8];
        load_bf16x8_to_f32(in + off, xf);
        load_query_8(bias, true, col, bf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) xf[i] += bf[i];
        store_f32_to_bf16x8(out + off, xf);
    }
}

__global__ void k_add_row_bias_fwd_scalar(
    const __nv_bfloat16* __restrict__ in,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int BT, int E
) {
    const size_t e_sz = static_cast<size_t>(E);
    const size_t tot = static_cast<size_t>(BT) * e_sz;
    const size_t step = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < tot; idx += step) {
        const size_t t = idx / e_sz;
        const size_t col = idx - t * e_sz;
        out[idx] = __float2bfloat16_rn(__bfloat162float(in[idx]) + bias[col]);
    }
}

/* Fast specialized path for E == 32 (Inkling-2 n_routed_experts = 32) */
__global__ void k_add_row_bias_bwd_e32(
    const __nv_bfloat16* __restrict__ d_logits,
    float* __restrict__ d_bias_f32,
    int BT
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    __shared__ float s_acc[8][32];

    const int global_warp = blockIdx.x * nwarps + warp;
    const int total_warps = gridDim.x * nwarps;

    float acc = 0.0f;
    for (int t = global_warp; t < BT; t += total_warps) {
        acc += __bfloat162float(d_logits[static_cast<size_t>(t) * 32u + static_cast<size_t>(lane)]);
    }
    s_acc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < nwarps) tot += s_acc[w][lane];
        }
        if (tot != 0.0f) atomicAdd(&d_bias_f32[lane], tot);
    }
}

__global__ void k_add_row_bias_bwd_general(
    const __nv_bfloat16* __restrict__ d_logits,
    float* __restrict__ d_bias_f32,
    int BT, int E
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= E) return;
    const size_t e_sz = static_cast<size_t>(E);
    float acc = 0.0f;
    for (int t = blockIdx.y; t < BT; t += gridDim.y) {
        acc += __bfloat162float(d_logits[static_cast<size_t>(t) * e_sz + static_cast<size_t>(col)]);
    }
    if (acc != 0.0f) atomicAdd(&d_bias_f32[col], acc);
}

/* ===========================================================================
 * 5. Chunked Cut-Cross-Entropy + Softcap + Online Goldilocks Weighting
 *    Handles arbitrary V (including unpadded V = 200058!) with aligned
 *    head-peel + uint4 streaming + tail-peel for full HBM bandwidth.
 * =========================================================================== */
__device__ __forceinline__ float cce_logit_to_log2(
    float raw, bool use_sc, float inv_sc_neg2log2e, float sc_log2e
) {
    return use_sc
        ? (sc_log2e * fast_tanh_prescaled(raw * inv_sc_neg2log2e, raw))
        : (raw * kLog2e);
}

__device__ __forceinline__ float cce_logit_to_log2_and_deriv(
    float raw, bool use_sc, float inv_sc_neg2log2e, float sc_log2e, float& dcap
) {
    if (use_sc) {
        return sc_log2e * fast_tanh_and_deriv_prescaled(raw * inv_sc_neg2log2e, raw, dcap);
    }
    dcap = 1.0f;
    return raw * kLog2e;
}

__device__ __forceinline__ void cce_zero_row_range(
    __nv_bfloat16* __restrict__ row_ptr, int start_v, int end_v
) {
    if (start_v >= end_v) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr + start_v);
    const int head = static_cast<int>((8u - ((addr >> 1) & 7u)) & 7u);
    const int rem = end_v - start_v;
    const int h_lim = start_v + ((head < rem) ? head : rem);
    const int n_vec = (end_v - h_lim) >> 3;
    const int tail_start = h_lim + (n_vec << 3);

    const BF16x8 z8 = zero_bf16x8();
    const __nv_bfloat16 z1 = __float2bfloat16_rn(0.0f);
    for (int v = start_v + threadIdx.x; v < h_lim; v += blockDim.x) {
        row_ptr[v] = z1;
    }
    __nv_bfloat16* mid_ptr = row_ptr + h_lim;
    for (int v8 = threadIdx.x; v8 < n_vec; v8 += blockDim.x) {
        store_bf16x8_cs(mid_ptr + (static_cast<size_t>(v8) << 3), z8);
    }
    for (int v = tail_start + threadIdx.x; v < end_v; v += blockDim.x) {
        row_ptr[v] = z1;
    }
}

template <bool USE_SOFTCAP, bool RECORD_GOLDILOCKS>
__global__ void k_cce_pass1_stats_peeled(
    const __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    float* __restrict__ loss_accum,
    float* __restrict__ chunk_lse_log2, /* nullable when !RECORD_GOLDILOCKS */
    float* __restrict__ chunk_w_raw,    /* nullable when !RECORD_GOLDILOCKS */
    int chunk_len,
    int V_valid,
    int V_stride,
    float inv_sc_neg2log2e,
    float sc_log2e,
    float inv_bt,
    float gl_floor,
    float gl_low_tau,
    float gl_high_tau
) {
    const size_t vs_sz = static_cast<size_t>(V_stride);
    const uint32_t v_valid_u = static_cast<uint32_t>(V_valid);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_m[32];
    __shared__ float s_s[32];

    float cta_loss = 0.0f;

    for (int row = blockIdx.x; row < chunk_len; row += gridDim.x) {
        const __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * vs_sz;
        const uint32_t tgt = targets[row];

        if (tgt >= v_valid_u) {
            if constexpr (RECORD_GOLDILOCKS) {
                if (threadIdx.x == 0) {
                    chunk_lse_log2[row] = 0.0f;
                    chunk_w_raw[row] = -1.0f; /* Sentinel for invalid/ignored target */
                }
            }
            continue;
        }

        float my_tgt_x = 0.0f;
        if (threadIdx.x == 0) {
            my_tgt_x = cce_logit_to_log2(
                __bfloat162float(row_ptr[tgt]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e
            );
        }

        const int head = static_cast<int>((8u - ((reinterpret_cast<uintptr_t>(row_ptr) >> 1) & 7u)) & 7u);
        const int h_lim = (head < V_valid) ? head : V_valid;
        const int n_vec = (V_valid - h_lim) >> 3;
        const int tail_start = h_lim + (n_vec << 3);

        float m_local = -1e30f;
        float s_local = 0.0f;

        /* Leading scalar peel (<= 7 elements) */
        for (int v = threadIdx.x; v < h_lim; v += blockDim.x) {
            const float x = cce_logit_to_log2(__bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            const float mn = fmaxf(m_local, x);
            s_local = s_local * fast_exp2(m_local - mn) + fast_exp2(x - mn);
            m_local = mn;
        }

        /* 16-byte aligned uint4 vectorized middle strictly within [0, V_valid) */
        const __nv_bfloat16* mid_ptr = row_ptr + h_lim;
        for (int v8 = threadIdx.x; v8 < n_vec; v8 += blockDim.x) {
            const BF16x8 raw8 = load_bf16x8(mid_ptr + (static_cast<size_t>(v8) << 3));
            float x[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 rf = __bfloat1622float2(raw8.p[k]);
                x[2 * k]     = cce_logit_to_log2(rf.x, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
                x[2 * k + 1] = cce_logit_to_log2(rf.y, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            }
            const float mv = fmaxf(
                fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])),
                fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))
            );
            const float mn = fmaxf(m_local, mv);
            s_local *= fast_exp2(m_local - mn);
            m_local = mn;
            float sv = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sv += fast_exp2(x[i] - m_local);
            s_local += sv;
        }

        /* Trailing scalar peel (<= 7 elements) strictly within [0, V_valid) */
        for (int v = tail_start + threadIdx.x; v < V_valid; v += blockDim.x) {
            const float x = cce_logit_to_log2(__bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            const float mn = fmaxf(m_local, x);
            s_local = s_local * fast_exp2(m_local - mn) + fast_exp2(x - mn);
            m_local = mn;
        }

        warp_reduce_online_exp2(m_local, s_local);
        if (lane == 0) {
            s_m[warp] = m_local;
            s_s[warp] = s_local;
        }
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < nwarps) ? s_m[lane] : -1e30f;
            float bs = (lane < nwarps) ? s_s[lane] : 0.0f;
            warp_reduce_online_exp2(bm, bs);
            if (lane == 0) {
                const float lse_log2 = bm + log2f(fmaxf(bs, 1e-12f));
                if constexpr (RECORD_GOLDILOCKS) {
                    chunk_lse_log2[row] = lse_log2;
                }
                const float nll = fmaxf(0.0f, (lse_log2 - my_tgt_x) * kLn2);
                cta_loss += nll * inv_bt;
                if constexpr (RECORD_GOLDILOCKS) {
                    const float g_lo = gl_floor + (1.0f - gl_floor) * fast_sigmoid((nll - gl_low_tau) * kInvLowTemp);
                    const float g_hi = 0.25f + 0.75f * fast_sigmoid(gl_high_tau - nll);
                    chunk_w_raw[row] = g_lo * g_hi;
                }
            }
        }
        if (row + gridDim.x < chunk_len) __syncthreads();
    }

    if (threadIdx.x == 0 && cta_loss != 0.0f) {
        atomicAdd(loss_accum, cta_loss);
    }
}

/* Single-CTA chunk normalization: scales valid w_raw to mean 1.0 * inv_bt */
__global__ void k_cce_normalize_goldilocks_w(
    float* __restrict__ chunk_w,
    int chunk_len,
    float inv_bt
) {
    __shared__ float s_sum[32];
    __shared__ int   s_cnt[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    float local_sum = 0.0f;
    int local_cnt = 0;
    for (int r = threadIdx.x; r < chunk_len; r += blockDim.x) {
        const float w = chunk_w[r];
        if (w >= 0.0f) {
            local_sum += w;
            local_cnt += 1;
        }
    }
    local_sum = warp_reduce_sum(local_sum);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, offset);
    }
    if (lane == 0) {
        s_sum[warp] = local_sum;
        s_cnt[warp] = local_cnt;
    }
    __syncthreads();
    if (warp == 0) {
        float bs = (lane < nwarps) ? s_sum[lane] : 0.0f;
        int bc = (lane < nwarps) ? s_cnt[lane] : 0;
        bs = warp_reduce_sum(bs);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            bc += __shfl_xor_sync(0xffffffffu, bc, offset);
        }
        if (lane == 0) {
            s_sum[0] = (bc > 0 && bs > 1e-20f) ? ((static_cast<float>(bc) / bs) * inv_bt) : 0.0f;
        }
    }
    __syncthreads();

    const float scale = s_sum[0];
    for (int r = threadIdx.x; r < chunk_len; r += blockDim.x) {
        const float w = chunk_w[r];
        chunk_w[r] = (w >= 0.0f) ? (w * scale) : 0.0f;
    }
}

/* Streaming pass-2 writer for Goldilocks mode (reads precomputed lse & w_eff) */
template <bool USE_SOFTCAP>
__global__ void k_cce_pass2_goldilocks_peeled(
    __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ chunk_lse_log2,
    const float* __restrict__ chunk_w_eff,
    int chunk_len,
    int V_valid,
    int V_stride,
    float inv_sc_neg2log2e,
    float sc_log2e
) {
    const size_t vs_sz = static_cast<size_t>(V_stride);
    const uint32_t v_valid_u = static_cast<uint32_t>(V_valid);

    for (int row = blockIdx.x; row < chunk_len; row += gridDim.x) {
        __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * vs_sz;
        const uint32_t tgt = targets[row];
        const float lse_log2 = chunk_lse_log2[row];
        const float w_eff = chunk_w_eff[row];

        if (w_eff == 0.0f || tgt >= v_valid_u) {
            cce_zero_row_range(row_ptr, 0, V_stride);
            continue;
        }

        const int head = static_cast<int>((8u - ((reinterpret_cast<uintptr_t>(row_ptr) >> 1) & 7u)) & 7u);
        const int h_lim = (head < V_valid) ? head : V_valid;
        const int n_vec = (V_valid - h_lim) >> 3;
        const int tail_start = h_lim + (n_vec << 3);

        for (int v = threadIdx.x; v < h_lim; v += blockDim.x) {
            float dcap;
            const float x = cce_logit_to_log2_and_deriv(
                __bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap
            );
            float g = w_eff * fast_exp2(x - lse_log2);
            if (static_cast<uint32_t>(v) == tgt) g -= w_eff;
            row_ptr[v] = __float2bfloat16_rn(g * dcap);
        }

        __nv_bfloat16* mid_ptr = row_ptr + h_lim;
        for (int v8 = threadIdx.x; v8 < n_vec; v8 += blockDim.x) {
            const int base_v = h_lim + (v8 << 3);
            const size_t off = static_cast<size_t>(v8) << 3;
            const BF16x8 raw8 = load_bf16x8(mid_ptr + off);
            const bool has_tgt = (tgt >= static_cast<uint32_t>(base_v) && tgt < static_cast<uint32_t>(base_v + 8));
            const int tl = has_tgt ? static_cast<int>(tgt - static_cast<uint32_t>(base_v)) : -1;
            BF16x8 out8;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 rf = __bfloat1622float2(raw8.p[k]);
                float dcap0, dcap1;
                const float x0 = cce_logit_to_log2_and_deriv(rf.x, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap0);
                const float x1 = cce_logit_to_log2_and_deriv(rf.y, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap1);
                float g0 = w_eff * fast_exp2(x0 - lse_log2);
                float g1 = w_eff * fast_exp2(x1 - lse_log2);
                if (has_tgt) {
                    if (2 * k == tl) g0 -= w_eff;
                    else if (2 * k + 1 == tl) g1 -= w_eff;
                }
                out8.p[k] = __float22bfloat162_rn(make_float2(g0 * dcap0, g1 * dcap1));
            }
            store_bf16x8_cs(mid_ptr + off, out8);
        }

        const bool has_straddle = (V_valid > tail_start) && (V_valid < V_stride) &&
                                  (head <= V_valid) && (tail_start + 8 <= V_stride);
        if (has_straddle) {
            if (threadIdx.x == 0) {
                const BF16x8 raw8 = load_bf16x8(row_ptr + tail_start);
                BF16x8 out8;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 rf = __bfloat1622float2(raw8.p[k]);
                    const int v0 = tail_start + 2 * k;
                    const int v1 = v0 + 1;
                    float r0 = 0.0f;
                    float r1 = 0.0f;
                    if (v0 < V_valid) {
                        float dcap0;
                        const float x0 = cce_logit_to_log2_and_deriv(rf.x, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap0);
                        float g0 = w_eff * fast_exp2(x0 - lse_log2);
                        if (static_cast<uint32_t>(v0) == tgt) g0 -= w_eff;
                        r0 = g0 * dcap0;
                    }
                    if (v1 < V_valid) {
                        float dcap1;
                        const float x1 = cce_logit_to_log2_and_deriv(rf.y, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap1);
                        float g1 = w_eff * fast_exp2(x1 - lse_log2);
                        if (static_cast<uint32_t>(v1) == tgt) g1 -= w_eff;
                        r1 = g1 * dcap1;
                    }
                    out8.p[k] = __float22bfloat162_rn(make_float2(r0, r1));
                }
                store_bf16x8_cs(row_ptr + tail_start, out8);
            }
            cce_zero_row_range(row_ptr, tail_start + 8, V_stride);
        } else {
            for (int v = tail_start + threadIdx.x; v < V_valid; v += blockDim.x) {
                float dcap;
                const float x = cce_logit_to_log2_and_deriv(
                    __bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap
                );
                float g = w_eff * fast_exp2(x - lse_log2);
                if (static_cast<uint32_t>(v) == tgt) g -= w_eff;
                row_ptr[v] = __float2bfloat16_rn(g * dcap);
            }
            cce_zero_row_range(row_ptr, V_valid, V_stride);
        }
    }
}

/* Fused 2-pass unweighted CCE kernel with aligned head/tail peel and strided zero-masking */
template <bool USE_SOFTCAP>
__global__ void k_cce_unweighted_fwd_bwd_peeled(
    __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    float* __restrict__ loss_accum,
    int chunk_len,
    int V_valid,
    int V_stride,
    float inv_sc_neg2log2e,
    float sc_log2e,
    float inv_bt
) {
    const size_t vs_sz = static_cast<size_t>(V_stride);
    const uint32_t v_valid_u = static_cast<uint32_t>(V_valid);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_m[32];
    __shared__ float s_s[32];

    float cta_loss = 0.0f;

    for (int row = blockIdx.x; row < chunk_len; row += gridDim.x) {
        __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * vs_sz;
        const uint32_t tgt = targets[row];

        if (tgt >= v_valid_u) {
            cce_zero_row_range(row_ptr, 0, V_stride);
            continue;
        }

        const int head = static_cast<int>((8u - ((reinterpret_cast<uintptr_t>(row_ptr) >> 1) & 7u)) & 7u);
        const int h_lim = (head < V_valid) ? head : V_valid;
        const int n_vec = (V_valid - h_lim) >> 3;
        const int tail_start = h_lim + (n_vec << 3);

        /* Pass 1: online max/sum in base-2 strictly within [0, V_valid) */
        float m_local = -1e30f;
        float s_local = 0.0f;
        for (int v = threadIdx.x; v < h_lim; v += blockDim.x) {
            const float x = cce_logit_to_log2(__bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            const float mn = fmaxf(m_local, x);
            s_local = s_local * fast_exp2(m_local - mn) + fast_exp2(x - mn);
            m_local = mn;
        }
        __nv_bfloat16* mid_ptr = row_ptr + h_lim;
        for (int v8 = threadIdx.x; v8 < n_vec; v8 += blockDim.x) {
            const BF16x8 raw8 = load_bf16x8(mid_ptr + (static_cast<size_t>(v8) << 3));
            float x[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 rf = __bfloat1622float2(raw8.p[k]);
                x[2 * k]     = cce_logit_to_log2(rf.x, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
                x[2 * k + 1] = cce_logit_to_log2(rf.y, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            }
            const float mv = fmaxf(
                fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])),
                fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))
            );
            const float mn = fmaxf(m_local, mv);
            s_local *= fast_exp2(m_local - mn);
            m_local = mn;
            float sv = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sv += fast_exp2(x[i] - m_local);
            s_local += sv;
        }
        for (int v = tail_start + threadIdx.x; v < V_valid; v += blockDim.x) {
            const float x = cce_logit_to_log2(__bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            const float mn = fmaxf(m_local, x);
            s_local = s_local * fast_exp2(m_local - mn) + fast_exp2(x - mn);
            m_local = mn;
        }

        warp_reduce_online_exp2(m_local, s_local);
        if (lane == 0) {
            s_m[warp] = m_local;
            s_s[warp] = s_local;
        }
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < nwarps) ? s_m[lane] : -1e30f;
            float bs = (lane < nwarps) ? s_s[lane] : 0.0f;
            warp_reduce_online_exp2(bm, bs);
            if (lane == 0) s_s[0] = bm + log2f(fmaxf(bs, 1e-12f));
        }
        __syncthreads();

        const float lse_log2 = s_s[0];

        /* Pass 2: streaming overwrite logits[0..V_valid-1] with dLogits, exact +0.0 on [V_valid..V_stride-1] */
        for (int v = threadIdx.x; v < h_lim; v += blockDim.x) {
            float dcap;
            const float x = cce_logit_to_log2_and_deriv(
                __bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap
            );
            float g = inv_bt * fast_exp2(x - lse_log2);
            if (static_cast<uint32_t>(v) == tgt) {
                cta_loss += fmaxf(0.0f, (lse_log2 - x) * kLn2) * inv_bt;
                g -= inv_bt;
            }
            row_ptr[v] = __float2bfloat16_rn(g * dcap);
        }
        for (int v8 = threadIdx.x; v8 < n_vec; v8 += blockDim.x) {
            const int base_v = h_lim + (v8 << 3);
            const size_t off = static_cast<size_t>(v8) << 3;
            const BF16x8 raw8 = load_bf16x8(mid_ptr + off);
            const bool has_tgt = (tgt >= static_cast<uint32_t>(base_v) && tgt < static_cast<uint32_t>(base_v + 8));
            const int tl = has_tgt ? static_cast<int>(tgt - static_cast<uint32_t>(base_v)) : -1;
            BF16x8 out8;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 rf = __bfloat1622float2(raw8.p[k]);
                float dcap0, dcap1;
                const float x0 = cce_logit_to_log2_and_deriv(rf.x, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap0);
                const float x1 = cce_logit_to_log2_and_deriv(rf.y, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap1);
                float g0 = inv_bt * fast_exp2(x0 - lse_log2);
                float g1 = inv_bt * fast_exp2(x1 - lse_log2);
                if (has_tgt) {
                    if (2 * k == tl) {
                        cta_loss += fmaxf(0.0f, (lse_log2 - x0) * kLn2) * inv_bt;
                        g0 -= inv_bt;
                    } else if (2 * k + 1 == tl) {
                        cta_loss += fmaxf(0.0f, (lse_log2 - x1) * kLn2) * inv_bt;
                        g1 -= inv_bt;
                    }
                }
                out8.p[k] = __float22bfloat162_rn(make_float2(g0 * dcap0, g1 * dcap1));
            }
            store_bf16x8_cs(mid_ptr + off, out8);
        }

        const bool has_straddle = (V_valid > tail_start) && (V_valid < V_stride) &&
                                  (head <= V_valid) && (tail_start + 8 <= V_stride);
        if (has_straddle) {
            if (threadIdx.x == 0) {
                const BF16x8 raw8 = load_bf16x8(row_ptr + tail_start);
                BF16x8 out8;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 rf = __bfloat1622float2(raw8.p[k]);
                    const int v0 = tail_start + 2 * k;
                    const int v1 = v0 + 1;
                    float r0 = 0.0f;
                    float r1 = 0.0f;
                    if (v0 < V_valid) {
                        float dcap0;
                        const float x0 = cce_logit_to_log2_and_deriv(rf.x, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap0);
                        float g0 = inv_bt * fast_exp2(x0 - lse_log2);
                        if (static_cast<uint32_t>(v0) == tgt) {
                            cta_loss += fmaxf(0.0f, (lse_log2 - x0) * kLn2) * inv_bt;
                            g0 -= inv_bt;
                        }
                        r0 = g0 * dcap0;
                    }
                    if (v1 < V_valid) {
                        float dcap1;
                        const float x1 = cce_logit_to_log2_and_deriv(rf.y, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap1);
                        float g1 = inv_bt * fast_exp2(x1 - lse_log2);
                        if (static_cast<uint32_t>(v1) == tgt) {
                            cta_loss += fmaxf(0.0f, (lse_log2 - x1) * kLn2) * inv_bt;
                            g1 -= inv_bt;
                        }
                        r1 = g1 * dcap1;
                    }
                    out8.p[k] = __float22bfloat162_rn(make_float2(r0, r1));
                }
                store_bf16x8_cs(row_ptr + tail_start, out8);
            }
            cce_zero_row_range(row_ptr, tail_start + 8, V_stride);
        } else {
            for (int v = tail_start + threadIdx.x; v < V_valid; v += blockDim.x) {
                float dcap;
                const float x = cce_logit_to_log2_and_deriv(
                    __bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e, dcap
                );
                float g = inv_bt * fast_exp2(x - lse_log2);
                if (static_cast<uint32_t>(v) == tgt) {
                    cta_loss += fmaxf(0.0f, (lse_log2 - x) * kLn2) * inv_bt;
                    g -= inv_bt;
                }
                row_ptr[v] = __float2bfloat16_rn(g * dcap);
            }
            cce_zero_row_range(row_ptr, V_valid, V_stride);
        }
        if (row + gridDim.x < chunk_len) __syncthreads();
    }

    const float tot = block_reduce_sum(cta_loss, s_s);
    if (threadIdx.x == 0 && tot != 0.0f) {
        atomicAdd(loss_accum, tot);
    }
}

/* Pass-1 RLVR / GRPO / DAPO + Masked-SFT kernel:
 * Computes exact base-2 LSE over [0, V_valid), optional logp_out[row],
 * combined signed logit gradient weight w_eff = pg_w + kl_w (stored into chunk_w_eff
 * for direct reuse by k_cce_pass2_goldilocks_peeled), and [4] device stats scalars:
 *   stats_out[0] = sum(pg_loss)
 *   stats_out[1] = sum(active_nll)
 *   stats_out[2] = sum(active_kl)
 *   stats_out[3] = sum(clipped_tokens)
 */
template <bool USE_SOFTCAP, bool WRITE_BWD>
__global__ void k_cce_rlvr_pass1_peeled(
    const __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ token_weights, /* nullable iff !WRITE_BWD */
    const float* __restrict__ old_logp_in,   /* nullable */
    const float* __restrict__ ref_logp_in,   /* nullable */
    float* __restrict__ logp_out,            /* nullable */
    float* __restrict__ stats_out,           /* [4] nullable */
    float* __restrict__ chunk_lse_log2,      /* nullable when !WRITE_BWD */
    float* __restrict__ chunk_w_eff,         /* nullable when !WRITE_BWD */
    int chunk_len,
    int V_valid,
    int V_stride,
    float inv_sc_neg2log2e,
    float sc_log2e,
    float clip_lo,
    float clip_hi,
    float kl_token_scale
) {
    const size_t vs_sz = static_cast<size_t>(V_stride);
    const uint32_t v_valid_u = static_cast<uint32_t>(V_valid);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_m[32];
    __shared__ float s_s[32];

    float cta_pg_loss = 0.0f;
    float cta_nll = 0.0f;
    float cta_kl = 0.0f;
    float cta_clipped = 0.0f;

    for (int row = blockIdx.x; row < chunk_len; row += gridDim.x) {
        const __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * vs_sz;
        const uint32_t tgt = targets[row];

        if (tgt >= v_valid_u) {
            if (threadIdx.x == 0) {
                if (logp_out) logp_out[row] = 0.0f;
                if constexpr (WRITE_BWD) {
                    chunk_lse_log2[row] = 0.0f;
                    chunk_w_eff[row] = 0.0f;
                }
            }
            continue;
        }

        float my_tgt_x = 0.0f;
        if (threadIdx.x == 0) {
            my_tgt_x = cce_logit_to_log2(
                __bfloat162float(row_ptr[tgt]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e
            );
        }

        const int head = static_cast<int>((8u - ((reinterpret_cast<uintptr_t>(row_ptr) >> 1) & 7u)) & 7u);
        const int h_lim = (head < V_valid) ? head : V_valid;
        const int n_vec = (V_valid - h_lim) >> 3;
        const int tail_start = h_lim + (n_vec << 3);

        float m_local = -1e30f;
        float s_local = 0.0f;

        for (int v = threadIdx.x; v < h_lim; v += blockDim.x) {
            const float x = cce_logit_to_log2(__bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            const float mn = fmaxf(m_local, x);
            s_local = s_local * fast_exp2(m_local - mn) + fast_exp2(x - mn);
            m_local = mn;
        }

        const __nv_bfloat16* mid_ptr = row_ptr + h_lim;
        for (int v8 = threadIdx.x; v8 < n_vec; v8 += blockDim.x) {
            const BF16x8 raw8 = load_bf16x8(mid_ptr + (static_cast<size_t>(v8) << 3));
            float x[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 rf = __bfloat1622float2(raw8.p[k]);
                x[2 * k]     = cce_logit_to_log2(rf.x, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
                x[2 * k + 1] = cce_logit_to_log2(rf.y, USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            }
            const float mv = fmaxf(
                fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])),
                fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))
            );
            const float mn = fmaxf(m_local, mv);
            s_local *= fast_exp2(m_local - mn);
            m_local = mn;
            float sv = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sv += fast_exp2(x[i] - m_local);
            s_local += sv;
        }

        for (int v = tail_start + threadIdx.x; v < V_valid; v += blockDim.x) {
            const float x = cce_logit_to_log2(__bfloat162float(row_ptr[v]), USE_SOFTCAP, inv_sc_neg2log2e, sc_log2e);
            const float mn = fmaxf(m_local, x);
            s_local = s_local * fast_exp2(m_local - mn) + fast_exp2(x - mn);
            m_local = mn;
        }

        warp_reduce_online_exp2(m_local, s_local);
        if (lane == 0) {
            s_m[warp] = m_local;
            s_s[warp] = s_local;
        }
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < nwarps) ? s_m[lane] : -1e30f;
            float bs = (lane < nwarps) ? s_s[lane] : 0.0f;
            warp_reduce_online_exp2(bm, bs);
            if (lane == 0) {
                const float lse_log2 = bm + log2f(fmaxf(bs, 1e-12f));
                const float logp = fminf(0.0f, (my_tgt_x - lse_log2) * kLn2);
                const float nll = -logp;
                if (logp_out) logp_out[row] = logp;

                const float w = token_weights ? token_weights[row] : 0.0f;
                const bool has_pg = (w != 0.0f);
                const bool has_kl = (ref_logp_in != nullptr) && (kl_token_scale > 0.0f) &&
                                    (has_pg || (ref_logp_in[row] < 0.0f));
                const bool is_active = (token_weights != nullptr) ? (has_pg || has_kl) : true;

                float pg_w = 0.0f;
                float pg_loss = 0.0f;
                float clipped = 0.0f;
                if (has_pg) {
                    if (old_logp_in == nullptr) {
                        if constexpr (WRITE_BWD) pg_w = w;
                        pg_loss = -w * logp;
                    } else {
                        const float log_r = fminf(fmaxf(logp - old_logp_in[row], -10.0f), 10.0f);
                        const float r = expf(log_r);
                        const bool is_clipped = (w > 0.0f && r > clip_hi) || (w < 0.0f && r < clip_lo);
                        const float r_clamp = fminf(fmaxf(r, clip_lo), clip_hi);
                        if constexpr (WRITE_BWD) pg_w = is_clipped ? 0.0f : (r * w);
                        pg_loss = -fminf(r * w, r_clamp * w);
                        clipped = is_clipped ? 1.0f : 0.0f;
                    }
                }

                float kl_w = 0.0f;
                float kl_val = 0.0f;
                if (has_kl) {
                    const float diff = fminf(fmaxf(ref_logp_in[row] - logp, -10.0f), 10.0f);
                    const float exp_diff = expf(diff);
                    kl_val = fmaxf(0.0f, exp_diff - diff - 1.0f);
                    if constexpr (WRITE_BWD) kl_w = kl_token_scale * (exp_diff - 1.0f);
                }

                if constexpr (WRITE_BWD) {
                    chunk_lse_log2[row] = lse_log2;
                    chunk_w_eff[row] = pg_w + kl_w;
                } else {
                    (void)pg_w;
                    (void)kl_w;
                }
                if (stats_out && is_active) {
                    cta_pg_loss += pg_loss;
                    cta_nll += nll;
                    cta_kl += kl_val;
                    cta_clipped += clipped;
                }
            }
        }
        if (row + gridDim.x < chunk_len) __syncthreads();
    }

    if (stats_out && threadIdx.x == 0) {
        if (cta_pg_loss != 0.0f) atomicAdd(&stats_out[0], cta_pg_loss);
        if (cta_nll != 0.0f)     atomicAdd(&stats_out[1], cta_nll);
        if (cta_kl != 0.0f)      atomicAdd(&stats_out[2], cta_kl);
        if (cta_clipped != 0.0f) atomicAdd(&stats_out[3], cta_clipped);
    }
}

/* ---------------------------------------------------------------------------
 * Fixed-Slot 128-Entry LRU cuBLASLt BF16 Plan Cache
 * Guarded strictly by lock-free std::atomic_flag SpinLock (ZERO std::mutex!).
 * --------------------------------------------------------------------------- */
struct InklingPlanKey {
    int device_id;
    int m_lt;
    int n_lt;
    int k_lt;
    int beta_nz;
    int ta_cm;
    int tb_cm;
    int align16;
    size_t ws_bytes;

    bool operator==(const InklingPlanKey& o) const {
        return device_id == o.device_id &&
               m_lt == o.m_lt &&
               n_lt == o.n_lt &&
               k_lt == o.k_lt &&
               beta_nz == o.beta_nz &&
               ta_cm == o.ta_cm &&
               tb_cm == o.tb_cm &&
               align16 == o.align16 &&
               ws_bytes == o.ws_bytes;
    }
};

struct InklingPlanEntry {
    int valid;
    uint64_t last_use;
    InklingPlanKey key;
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

struct InklingPlanCache {
    SpinLock mu;
    uint64_t clock_tick;
    InklingPlanEntry slots[kPlanCacheSlots];
};

InklingPlanCache g_inkling_plan_cache{};

void destroy_plan_entry(InklingPlanEntry& e) {
    if (!e.valid) return;
    if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
    if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
    if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
    if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
    std::memset(&e, 0, sizeof(e));
}

int build_plan_entry(cublasLtHandle_t lt_handle, const InklingPlanKey& key, InklingPlanEntry& out) {
    std::memset(&out, 0, sizeof(out));
    out.key = key;
    out.valid = 1;

    cublasStatus_t st = cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        out.op_desc = nullptr;
        out.valid = 0;
        return static_cast<int>(st);
    }

    const cublasOperation_t op_a = key.ta_cm ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = key.tb_cm ? CUBLAS_OP_T : CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return static_cast<int>(st);
    }

    const int64_t rows_a = key.ta_cm ? static_cast<int64_t>(key.k_lt) : static_cast<int64_t>(key.m_lt);
    const int64_t cols_a = key.ta_cm ? static_cast<int64_t>(key.m_lt) : static_cast<int64_t>(key.k_lt);
    const int64_t rows_b = key.tb_cm ? static_cast<int64_t>(key.n_lt) : static_cast<int64_t>(key.k_lt);
    const int64_t cols_b = key.tb_cm ? static_cast<int64_t>(key.k_lt) : static_cast<int64_t>(key.n_lt);

    st = cublasLtMatrixLayoutCreate(&out.a_desc, CUDA_R_16BF, rows_a, cols_a, rows_a);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&out.b_desc, CUDA_R_16BF, rows_b, cols_b, rows_b);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(
            &out.c_desc, CUDA_R_16BF,
            static_cast<int64_t>(key.m_lt),
            static_cast<int64_t>(key.n_lt),
            static_cast<int64_t>(key.m_lt)
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return static_cast<int>(st);
    }

    cublasLtMatmulPreference_t pref = nullptr;
    st = cublasLtMatmulPreferenceCreate(&pref);
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return static_cast<int>(st);
    }
    st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &key.ws_bytes, sizeof(key.ws_bytes)
    );
    if (st == CUBLAS_STATUS_SUCCESS && !key.align16) {
        const uint32_t min_align = 2u;
        st = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &min_align, sizeof(min_align)
        );
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &min_align, sizeof(min_align)
            );
        }
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &min_align, sizeof(min_align)
            );
        }
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &min_align, sizeof(min_align)
            );
        }
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        destroy_plan_entry(out);
        return static_cast<int>(st);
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
        return 0;
    }

    destroy_plan_entry(out);
    return static_cast<int>((st != CUBLAS_STATUS_SUCCESS) ? st : CUBLAS_STATUS_NOT_SUPPORTED);
}

InklingPlanEntry* lookup_or_create_plan(
    cublasLtHandle_t lt_handle,
    InklingPlanCache& cache,
    const InklingPlanKey& key,
    int* out_err
) {
    int free_idx = -1;
    int lru_idx = 0;
    uint64_t lru_tick = UINT64_MAX;
    for (int i = 0; i < kPlanCacheSlots; ++i) {
        InklingPlanEntry& e = cache.slots[i];
        if (e.valid && e.key == key) {
            e.last_use = ++cache.clock_tick;
            if (out_err) *out_err = 0;
            return &e;
        }
        if (!e.valid && free_idx < 0) free_idx = i;
        if (e.valid && e.last_use < lru_tick) {
            lru_tick = e.last_use;
            lru_idx = i;
        }
    }

    const int slot_idx = (free_idx >= 0) ? free_idx : lru_idx;
    if (cache.slots[slot_idx].valid) destroy_plan_entry(cache.slots[slot_idx]);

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
    const cudaError_t derr = cudaGetDevice(&device_id);
    if (derr != cudaSuccess) return static_cast<int>(derr);

    const int rows_a = ta_cm ? k_lt : m_lt;
    const int rows_b = tb_cm ? n_lt : k_lt;
    const size_t eff_ws_bytes = ws ? ws_bytes : 0u;
    const int align16 = (
        is_aligned16(a_lt) && is_aligned16(b_lt) && is_aligned16(c_lt) &&
        ((rows_a & 7) == 0) && ((rows_b & 7) == 0) && ((m_lt & 7) == 0)
    ) ? 1 : 0;

    const InklingPlanKey key{
        device_id, m_lt, n_lt, k_lt, (beta != 0.0f) ? 1 : 0, ta_cm, tb_cm, align16, eff_ws_bytes
    };

    SpinLockGuard lock(g_inkling_plan_cache.mu);
    int rc = 0;
    InklingPlanEntry* e = lookup_or_create_plan(lt_handle, g_inkling_plan_cache, key, &rc);
    if (!e) return (rc != 0) ? rc : static_cast<int>(CUBLAS_STATUS_NOT_SUPPORTED);

    const cublasStatus_t st = cublasLtMatmul(
        lt_handle, e->op_desc, &alpha,
        a_lt, e->a_desc,
        b_lt, e->b_desc,
        &beta,
        c_lt, e->c_desc,
        c_lt, e->c_desc,
        e->has_algo ? &e->algo : nullptr,
        ws, eff_ws_bytes, stream
    );
    return static_cast<int>(st);
}

__host__ __forceinline__ int resolve_chunk_tokens(int BT, int V, int chunk_tokens) {
    if (BT <= 0) return 0;
    int c = chunk_tokens;
    if (c <= 0) c = (V <= 65536) ? 2048 : 1024;
    if (c < 1) c = 1;
    if (c > BT) c = BT;
    return c;
}

__host__ __forceinline__ bool checked_cce_scratch_layout(
    int chunk_len, int V, size_t* out_stats_off, size_t* out_total_bytes
) {
    if (chunk_len <= 0 || V <= 0) {
        if (out_stats_off) *out_stats_off = 0u;
        if (out_total_bytes) *out_total_bytes = 0u;
        return false;
    }
    const size_t c = static_cast<size_t>(chunk_len);
    const size_t v = static_cast<size_t>(V);
    constexpr size_t kMax = static_cast<size_t>(-1);
    if (c > (kMax - 64u) / (v * sizeof(uint16_t))) {
        if (out_stats_off) *out_stats_off = 0u;
        if (out_total_bytes) *out_total_bytes = 0u;
        return false;
    }
    const size_t logits_bytes = c * v * sizeof(uint16_t);
    const size_t stats_off = align_up16(logits_bytes);
    const size_t stats_bytes = align_up16(c * 2u * sizeof(float));
    if (stats_off > kMax - stats_bytes) {
        if (out_stats_off) *out_stats_off = 0u;
        if (out_total_bytes) *out_total_bytes = 0u;
        return false;
    }
    if (out_stats_off) *out_stats_off = stats_off;
    if (out_total_bytes) *out_total_bytes = stats_off + stats_bytes;
    return true;
}

__host__ __forceinline__ int grid_1d(size_t n_items, int threads) {
    if (n_items == 0u) return 0;
    const size_t blocks = (n_items + static_cast<size_t>(threads) - 1u) / static_cast<size_t>(threads);
    const size_t cap = static_cast<size_t>(kMaxGridRows);
    return static_cast<int>((blocks < cap) ? blocks : cap);
}

__host__ __forceinline__ int grid_1d_atomic(size_t n_items, int threads) {
    if (n_items == 0u) return 0;
    const size_t blocks = (n_items + static_cast<size_t>(threads) - 1u) / static_cast<size_t>(threads);
    const size_t cap = static_cast<size_t>(get_cached_sm_count() * 8);
    return static_cast<int>((blocks < cap) ? blocks : cap);
}

} /* anonymous namespace */

/* ===========================================================================
 * Public C-ABI Entry Points
 * =========================================================================== */

extern "C" int osai_inkling_unweighted_rmsnorm_fwd(
    void* ctx_stream,
    const void* x_bf16,
    void* y_bf16,
    float* rstd_out_f32,
    int BT,
    int D,
    float eps
) {
    if (BT < 0 || D <= 0 || eps < 0.0f) return -1;
    if (BT == 0) return 0;
    if (!x_bf16 || !y_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const auto* xp = static_cast<const __nv_bfloat16*>(x_bf16);
    auto* yp = static_cast<__nv_bfloat16*>(y_bf16);
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool vec_ok = ((D & 7) == 0) && is_aligned16(x_bf16) && is_aligned16(y_bf16);

    if (vec_ok) {
        const int D8 = D >> 3;
        if (D == 128) {
            const int blocks = (BT + 15) >> 4;
            const int grid = (blocks < kMaxGridRows) ? blocks : kMaxGridRows;
            k_unweighted_rmsnorm_fwd_d128<<<grid, 256, 0, stream>>>(xp, yp, rstd_out_f32, BT, eps);
        } else if (D <= 256) {
            const int blocks = (BT + 7) >> 3;
            const int grid = (blocks < kMaxGridRows) ? blocks : kMaxGridRows;
            k_unweighted_rmsnorm_fwd_w32<<<grid, 256, 0, stream>>>(xp, yp, rstd_out_f32, BT, D8, inv_d, eps);
        } else if (D == 2304) {
            const int grid = (BT < kMaxGridRows) ? BT : kMaxGridRows;
            k_unweighted_rmsnorm_fwd_reg<1, true><<<grid, 288, 0, stream>>>(
                xp, yp, rstd_out_f32, BT, D8, inv_d, eps
            );
        } else if (D <= 2048) {
            const int threads = ((D8 + 31) >> 5) << 5;
            const int grid = (BT < kMaxGridRows) ? BT : kMaxGridRows;
            if (D8 == threads) {
                k_unweighted_rmsnorm_fwd_reg<1, true><<<grid, threads, 0, stream>>>(
                    xp, yp, rstd_out_f32, BT, D8, inv_d, eps
                );
            } else {
                k_unweighted_rmsnorm_fwd_reg<1, false><<<grid, threads, 0, stream>>>(
                    xp, yp, rstd_out_f32, BT, D8, inv_d, eps
                );
            }
        } else if (D <= 4096) {
            const int threads = ((((D8 + 1) >> 1) + 31) >> 5) << 5;
            const int grid = (BT < kMaxGridRows) ? BT : kMaxGridRows;
            if (D8 == (threads << 1)) {
                k_unweighted_rmsnorm_fwd_reg<2, true><<<grid, threads, 0, stream>>>(
                    xp, yp, rstd_out_f32, BT, D8, inv_d, eps
                );
            } else {
                k_unweighted_rmsnorm_fwd_reg<2, false><<<grid, threads, 0, stream>>>(
                    xp, yp, rstd_out_f32, BT, D8, inv_d, eps
                );
            }
        } else {
            const int grid = (BT < kMaxGridRows) ? BT : kMaxGridRows;
            k_unweighted_rmsnorm_fwd_vec8<<<grid, 256, 0, stream>>>(
                xp, yp, rstd_out_f32, BT, D8, inv_d, eps
            );
        }
    } else {
        const int grid = (BT < kMaxPersistentBlocks) ? BT : kMaxPersistentBlocks;
        const int threads = (D >= 1024) ? 256 : 128;
        k_unweighted_rmsnorm_fwd_scalar<<<grid, threads, 0, stream>>>(
            xp, yp, rstd_out_f32, BT, D, inv_d, eps
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_unweighted_rmsnorm_bwd(
    void* ctx_stream,
    const void* x_bf16,
    const float* rstd_in_f32,
    const void* dy_bf16,
    void* dx_bf16,
    int BT,
    int D,
    float eps,
    int add_to_existing
) {
    if (BT < 0 || D <= 0 || eps < 0.0f) return -1;
    if (BT == 0) return 0;
    if (!x_bf16 || !dy_bf16 || !dx_bf16) return -2;
    if (dx_bf16 == x_bf16) return -3;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const auto* xp  = static_cast<const __nv_bfloat16*>(x_bf16);
    const auto* dyp = static_cast<const __nv_bfloat16*>(dy_bf16);
    auto* dxp       = static_cast<__nv_bfloat16*>(dx_bf16);
    const float inv_d = 1.0f / static_cast<float>(D);
    const bool vec_ok = ((D & 7) == 0) && is_aligned16(x_bf16) && is_aligned16(dy_bf16) && is_aligned16(dx_bf16);

#define LAUNCH_RMSNORM_BWD_ALL(ADD_EX) \
    do { \
        if (vec_ok) { \
            const int D8 = D >> 3; \
            if (D == 128) { \
                const int blocks = (BT + 15) >> 4; \
                const int grid = (blocks < kMaxGridRows) ? blocks : kMaxGridRows; \
                k_unweighted_rmsnorm_bwd_d128<ADD_EX><<<grid, 256, 0, stream>>>(xp, rstd_in_f32, dyp, dxp, BT, eps); \
            } else if (D <= 256) { \
                const int blocks = (BT + 7) >> 3; \
                const int grid = (blocks < kMaxGridRows) ? blocks : kMaxGridRows; \
                k_unweighted_rmsnorm_bwd_w32<ADD_EX><<<grid, 256, 0, stream>>>(xp, rstd_in_f32, dyp, dxp, BT, D8, inv_d, eps); \
            } else if (D == 2304) { \
                const int grid = (BT < kMaxGridRows) ? BT : kMaxGridRows; \
                k_unweighted_rmsnorm_bwd_reg<1, true, ADD_EX><<<grid, 288, 0, stream>>>( \
                    xp, rstd_in_f32, dyp, dxp, BT, D8, inv_d, eps \
                ); \
            } else if (D <= 2048) { \
                const int threads = ((D8 + 31) >> 5) << 5; \
                const int grid = (BT < kMaxGridRows) ? BT : kMaxGridRows; \
                if (D8 == threads) { \
                    k_unweighted_rmsnorm_bwd_reg<1, true, ADD_EX><<<grid, threads, 0, stream>>>( \
                        xp, rstd_in_f32, dyp, dxp, BT, D8, inv_d, eps \
                    ); \
                } else { \
                    k_unweighted_rmsnorm_bwd_reg<1, false, ADD_EX><<<grid, threads, 0, stream>>>( \
                        xp, rstd_in_f32, dyp, dxp, BT, D8, inv_d, eps \
                    ); \
                } \
            } else if (D <= 4096) { \
                const int threads = ((((D8 + 1) >> 1) + 31) >> 5) << 5; \
                const int grid = (BT < kMaxGridRows) ? BT : kMaxGridRows; \
                if (D8 == (threads << 1)) { \
                    k_unweighted_rmsnorm_bwd_reg<2, true, ADD_EX><<<grid, threads, 0, stream>>>( \
                        xp, rstd_in_f32, dyp, dxp, BT, D8, inv_d, eps \
                    ); \
                } else { \
                    k_unweighted_rmsnorm_bwd_reg<2, false, ADD_EX><<<grid, threads, 0, stream>>>( \
                        xp, rstd_in_f32, dyp, dxp, BT, D8, inv_d, eps \
                    ); \
                } \
            } else { \
                const int grid = (BT < kMaxGridRows) ? BT : kMaxGridRows; \
                k_unweighted_rmsnorm_bwd_vec8<ADD_EX><<<grid, 256, 0, stream>>>( \
                    xp, rstd_in_f32, dyp, dxp, BT, D8, inv_d, eps \
                ); \
            } \
        } else { \
            const int grid = (BT < kMaxPersistentBlocks) ? BT : kMaxPersistentBlocks; \
            const int threads = (D >= 1024) ? 256 : 128; \
            k_unweighted_rmsnorm_bwd_scalar<ADD_EX><<<grid, threads, 0, stream>>>( \
                xp, rstd_in_f32, dyp, dxp, BT, D, inv_d, eps \
            ); \
        } \
    } while (0)

    if (add_to_existing) LAUNCH_RMSNORM_BWD_ALL(true);
    else                 LAUNCH_RMSNORM_BWD_ALL(false);
#undef LAUNCH_RMSNORM_BWD_ALL
    return launch_check();
}

extern "C" int osai_inkling_bar_fwd(
    void* ctx_stream,
    const void* normed_blocks_bf16,
    const void* partial_bf16,
    const void* queries,
    void* out_bf16,
    float* weights_out_f32,
    int BT,
    int D,
    int S,
    int Q,
    int queries_is_f32,
    float eps
) {
    if (BT < 0 || D <= 0 || S < 0 || S > kMaxBarS || Q < 1 || Q > kMaxBarQ || eps < 0.0f) return -1;
    if (BT == 0) return 0;
    if (!partial_bf16 || !queries || !out_bf16) return -2;
    if (S > 0 && !normed_blocks_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const auto* nb = static_cast<const __nv_bfloat16*>(normed_blocks_bf16);
    const auto* pt = static_cast<const __nv_bfloat16*>(partial_bf16);
    auto* out = static_cast<__nv_bfloat16*>(out_bf16);
    const bool vec_ok = ((D & 7) == 0) &&
                        (S == 0 || is_aligned16(normed_blocks_bf16)) &&
                        is_aligned16(partial_bf16) &&
                        is_aligned16(queries) &&
                        is_aligned16(out_bf16);

#define DISPATCH_BAR_FWD(QV) \
    do { \
        if (queries_is_f32) launch_bar_fwd_t<QV, true>(stream, nb, pt, queries, out, weights_out_f32, BT, D, S, eps, vec_ok); \
        else                launch_bar_fwd_t<QV, false>(stream, nb, pt, queries, out, weights_out_f32, BT, D, S, eps, vec_ok); \
    } while (0)

    switch (Q) {
        case 1: DISPATCH_BAR_FWD(1); break;
        case 2: DISPATCH_BAR_FWD(2); break;
        case 3: DISPATCH_BAR_FWD(3); break;
        case 4: DISPATCH_BAR_FWD(4); break;
        default: return -1;
    }
#undef DISPATCH_BAR_FWD
    return launch_check();
}

extern "C" int osai_inkling_bar_bwd(
    void* ctx_stream,
    const void* normed_blocks_bf16,
    const void* partial_bf16,
    const void* queries,
    const float* weights_in_f32,
    const void* d_out_bf16,
    void* d_normed_blocks_bf16,
    void* d_partial_bf16,
    float* d_queries_f32,
    int BT,
    int D,
    int S,
    int Q,
    int queries_is_f32,
    float eps,
    int add_to_existing
) {
    if (BT < 0 || D <= 0 || S < 0 || S > kMaxBarS || Q < 1 || Q > kMaxBarQ || eps < 0.0f) return -1;
    if (BT == 0) return 0;
    if (!partial_bf16 || !queries || !d_out_bf16 || !d_partial_bf16 || !d_queries_f32) return -2;
    if (S > 0 && (!normed_blocks_bf16 || !d_normed_blocks_bf16)) return -2;
    if (d_partial_bf16 == partial_bf16 || (S > 0 && d_normed_blocks_bf16 == normed_blocks_bf16)) return -3;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const auto* nb = static_cast<const __nv_bfloat16*>(normed_blocks_bf16);
    const auto* pt = static_cast<const __nv_bfloat16*>(partial_bf16);
    const auto* dout = static_cast<const __nv_bfloat16*>(d_out_bf16);
    auto* dnb = static_cast<__nv_bfloat16*>(d_normed_blocks_bf16);
    auto* dpt = static_cast<__nv_bfloat16*>(d_partial_bf16);
    const bool vec_ok = ((D & 7) == 0) &&
                        (S == 0 || (is_aligned16(normed_blocks_bf16) && is_aligned16(d_normed_blocks_bf16))) &&
                        is_aligned16(partial_bf16) &&
                        is_aligned16(queries) &&
                        is_aligned16(d_out_bf16) &&
                        is_aligned16(d_partial_bf16);

#define DISPATCH_BAR_BWD(QV) \
    do { \
        if (queries_is_f32) { \
            if (add_to_existing) launch_bar_bwd_t<QV, true, true>(stream, nb, pt, queries, weights_in_f32, dout, dnb, dpt, d_queries_f32, BT, D, S, eps, vec_ok); \
            else                 launch_bar_bwd_t<QV, true, false>(stream, nb, pt, queries, weights_in_f32, dout, dnb, dpt, d_queries_f32, BT, D, S, eps, vec_ok); \
        } else { \
            if (add_to_existing) launch_bar_bwd_t<QV, false, true>(stream, nb, pt, queries, weights_in_f32, dout, dnb, dpt, d_queries_f32, BT, D, S, eps, vec_ok); \
            else                 launch_bar_bwd_t<QV, false, false>(stream, nb, pt, queries, weights_in_f32, dout, dnb, dpt, d_queries_f32, BT, D, S, eps, vec_ok); \
        } \
    } while (0)

    switch (Q) {
        case 1: DISPATCH_BAR_BWD(1); break;
        case 2: DISPATCH_BAR_BWD(2); break;
        case 3: DISPATCH_BAR_BWD(3); break;
        case 4: DISPATCH_BAR_BWD(4); break;
        default: return -1;
    }
#undef DISPATCH_BAR_BWD
    return launch_check();
}

extern "C" int osai_inkling_msggate_fwd(
    void* ctx_stream,
    const void* h_bf16,
    const void* msg_bf16,
    const void* fg_pre_bf16,
    const void* mg_pre_bf16,
    void* out_bf16,
    int BT,
    int D
) {
    if (BT < 0 || D <= 0) return -1;
    if (BT == 0) return 0;
    if (!h_bf16 || !msg_bf16 || !fg_pre_bf16 || !mg_pre_bf16 || !out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const size_t n = static_cast<size_t>(BT) * static_cast<size_t>(D);
    const int threads = 256;
    const bool vec_ok = ((n & 7u) == 0u) &&
                        is_aligned16(h_bf16) && is_aligned16(msg_bf16) &&
                        is_aligned16(fg_pre_bf16) && is_aligned16(mg_pre_bf16) &&
                        is_aligned16(out_bf16);
    if (vec_ok) {
        const size_t n8 = n >> 3;
        k_msggate_fwd_vec8<<<grid_1d(n8, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(h_bf16),
            static_cast<const __nv_bfloat16*>(msg_bf16),
            static_cast<const __nv_bfloat16*>(fg_pre_bf16),
            static_cast<const __nv_bfloat16*>(mg_pre_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), n8
        );
    } else {
        k_msggate_fwd_scalar<<<grid_1d(n, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(h_bf16),
            static_cast<const __nv_bfloat16*>(msg_bf16),
            static_cast<const __nv_bfloat16*>(fg_pre_bf16),
            static_cast<const __nv_bfloat16*>(mg_pre_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), n
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_msggate_bwd(
    void* ctx_stream,
    const void* h_bf16,
    const void* msg_bf16,
    const void* fg_pre_bf16,
    const void* mg_pre_bf16,
    const void* d_out_bf16,
    void* d_h_bf16,
    void* d_msg_bf16,
    void* d_fg_pre_bf16,
    void* d_mg_pre_bf16,
    int BT,
    int D
) {
    if (BT < 0 || D <= 0) return -1;
    if (BT == 0) return 0;
    if (!h_bf16 || !msg_bf16 || !fg_pre_bf16 || !mg_pre_bf16 || !d_out_bf16 ||
        !d_h_bf16 || !d_msg_bf16 || !d_fg_pre_bf16 || !d_mg_pre_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const size_t n = static_cast<size_t>(BT) * static_cast<size_t>(D);
    const int threads = 256;
    const bool vec_ok = ((n & 7u) == 0u) &&
                        is_aligned16(h_bf16) && is_aligned16(msg_bf16) &&
                        is_aligned16(fg_pre_bf16) && is_aligned16(mg_pre_bf16) &&
                        is_aligned16(d_out_bf16) && is_aligned16(d_h_bf16) &&
                        is_aligned16(d_msg_bf16) && is_aligned16(d_fg_pre_bf16) &&
                        is_aligned16(d_mg_pre_bf16);
    if (vec_ok) {
        const size_t n8 = n >> 3;
        k_msggate_bwd_vec8<<<grid_1d(n8, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(h_bf16),
            static_cast<const __nv_bfloat16*>(msg_bf16),
            static_cast<const __nv_bfloat16*>(fg_pre_bf16),
            static_cast<const __nv_bfloat16*>(mg_pre_bf16),
            static_cast<const __nv_bfloat16*>(d_out_bf16),
            static_cast<__nv_bfloat16*>(d_h_bf16),
            static_cast<__nv_bfloat16*>(d_msg_bf16),
            static_cast<__nv_bfloat16*>(d_fg_pre_bf16),
            static_cast<__nv_bfloat16*>(d_mg_pre_bf16), n8
        );
    } else {
        k_msggate_bwd_scalar<<<grid_1d(n, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(h_bf16),
            static_cast<const __nv_bfloat16*>(msg_bf16),
            static_cast<const __nv_bfloat16*>(fg_pre_bf16),
            static_cast<const __nv_bfloat16*>(mg_pre_bf16),
            static_cast<const __nv_bfloat16*>(d_out_bf16),
            static_cast<__nv_bfloat16*>(d_h_bf16),
            static_cast<__nv_bfloat16*>(d_msg_bf16),
            static_cast<__nv_bfloat16*>(d_fg_pre_bf16),
            static_cast<__nv_bfloat16*>(d_mg_pre_bf16), n
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_ogate_fwd(
    void* ctx_stream,
    const void* x_bf16,
    const void* gate_bf16,
    void* out_bf16,
    size_t n
) {
    if (n == 0u) return 0;
    if (!x_bf16 || !gate_bf16 || !out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const bool vec_ok = ((n & 7u) == 0u) &&
                        is_aligned16(x_bf16) && is_aligned16(gate_bf16) && is_aligned16(out_bf16);
    if (vec_ok) {
        const size_t n8 = n >> 3;
        k_ogate_fwd_vec8<<<grid_1d(n8, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), n8
        );
    } else {
        k_ogate_fwd_scalar<<<grid_1d(n, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), n
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_ogate_bwd(
    void* ctx_stream,
    const void* x_bf16,
    const void* gate_bf16,
    const void* d_out_bf16,
    void* d_x_bf16,
    void* d_gate_bf16,
    size_t n
) {
    if (n == 0u) return 0;
    if (!x_bf16 || !gate_bf16 || !d_out_bf16 || !d_x_bf16 || !d_gate_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const bool vec_ok = ((n & 7u) == 0u) &&
                        is_aligned16(x_bf16) && is_aligned16(gate_bf16) &&
                        is_aligned16(d_out_bf16) && is_aligned16(d_x_bf16) && is_aligned16(d_gate_bf16);
    if (vec_ok) {
        const size_t n8 = n >> 3;
        k_ogate_bwd_vec8<<<grid_1d(n8, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<const __nv_bfloat16*>(d_out_bf16),
            static_cast<__nv_bfloat16*>(d_x_bf16),
            static_cast<__nv_bfloat16*>(d_gate_bf16), n8
        );
    } else {
        k_ogate_bwd_scalar<<<grid_1d(n, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(gate_bf16),
            static_cast<const __nv_bfloat16*>(d_out_bf16),
            static_cast<__nv_bfloat16*>(d_x_bf16),
            static_cast<__nv_bfloat16*>(d_gate_bf16), n
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_situ_interleaved_fwd(
    void* ctx_stream,
    const void* gu_bf16,
    void* out_bf16,
    int N,
    int FF,
    float gate_softcap,
    float up_softcap
) {
    if (N < 0 || FF <= 0) return -1;
    if (N == 0) return 0;
    if (!gu_bf16 || !out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(FF);
    const bool use_gc = (gate_softcap > 0.0f);
    const bool use_uc = (up_softcap > 0.0f);
    const float inv_gc = use_gc ? (1.0f / gate_softcap) : 0.0f;
    const float inv_uc = use_uc ? (1.0f / up_softcap) : 0.0f;
    const int threads = 256;
    const bool vec_ok = ((tot & 7u) == 0u) && is_aligned16(gu_bf16) && is_aligned16(out_bf16);

#define LAUNCH_SITU_FWD(UG, UU) \
    do { \
        if (vec_ok) { \
            const size_t tot8 = tot >> 3; \
            k_situ_interleaved_fwd_vec8<UG, UU><<<grid_1d(tot8, threads), threads, 0, stream>>>( \
                static_cast<const __nv_bfloat16*>(gu_bf16), static_cast<__nv_bfloat16*>(out_bf16), \
                tot8, gate_softcap, inv_gc, up_softcap, inv_uc); \
        } else { \
            k_situ_interleaved_fwd_scalar<UG, UU><<<grid_1d(tot, threads), threads, 0, stream>>>( \
                static_cast<const __nv_bfloat16*>(gu_bf16), static_cast<__nv_bfloat16*>(out_bf16), \
                tot, gate_softcap, inv_gc, up_softcap, inv_uc); \
        } \
    } while (0)

    if (use_gc && use_uc)       LAUNCH_SITU_FWD(true, true);
    else if (use_gc && !use_uc) LAUNCH_SITU_FWD(true, false);
    else if (!use_gc && use_uc) LAUNCH_SITU_FWD(false, true);
    else                        LAUNCH_SITU_FWD(false, false);
#undef LAUNCH_SITU_FWD
    return launch_check();
}

extern "C" int osai_inkling_situ_interleaved_bwd(
    void* ctx_stream,
    const void* gu_bf16,
    const void* d_out_bf16,
    void* d_gu_bf16,
    int N,
    int FF,
    float gate_softcap,
    float up_softcap
) {
    if (N < 0 || FF <= 0) return -1;
    if (N == 0) return 0;
    if (!gu_bf16 || !d_out_bf16 || !d_gu_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(FF);
    const bool use_gc = (gate_softcap > 0.0f);
    const bool use_uc = (up_softcap > 0.0f);
    const float inv_gc = use_gc ? (1.0f / gate_softcap) : 0.0f;
    const float inv_uc = use_uc ? (1.0f / up_softcap) : 0.0f;
    const int threads = 256;
    const bool vec_ok = ((tot & 7u) == 0u) &&
                        is_aligned16(gu_bf16) && is_aligned16(d_out_bf16) && is_aligned16(d_gu_bf16);

#define LAUNCH_SITU_BWD(UG, UU) \
    do { \
        if (vec_ok) { \
            const size_t tot8 = tot >> 3; \
            k_situ_interleaved_bwd_vec8<UG, UU><<<grid_1d(tot8, threads), threads, 0, stream>>>( \
                static_cast<const __nv_bfloat16*>(gu_bf16), \
                static_cast<const __nv_bfloat16*>(d_out_bf16), \
                static_cast<__nv_bfloat16*>(d_gu_bf16), \
                tot8, gate_softcap, inv_gc, up_softcap, inv_uc); \
        } else { \
            k_situ_interleaved_bwd_scalar<UG, UU><<<grid_1d(tot, threads), threads, 0, stream>>>( \
                static_cast<const __nv_bfloat16*>(gu_bf16), \
                static_cast<const __nv_bfloat16*>(d_out_bf16), \
                static_cast<__nv_bfloat16*>(d_gu_bf16), \
                tot, gate_softcap, inv_gc, up_softcap, inv_uc); \
        } \
    } while (0)

    if (use_gc && use_uc)       LAUNCH_SITU_BWD(true, true);
    else if (use_gc && !use_uc) LAUNCH_SITU_BWD(true, false);
    else if (!use_gc && use_uc) LAUNCH_SITU_BWD(false, true);
    else                        LAUNCH_SITU_BWD(false, false);
#undef LAUNCH_SITU_BWD
    return launch_check();
}

extern "C" int osai_inkling_silu_mul_fwd(
    void* ctx_stream,
    const void* gu_bf16,
    void* out_bf16,
    int N,
    int FF
) {
    if (N < 0 || FF <= 0) return -1;
    if (N == 0) return 0;
    if (!gu_bf16 || !out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const bool vec_ok = ((FF & 7) == 0) && is_aligned16(gu_bf16) && is_aligned16(out_bf16);
    if (vec_ok) {
        const int ff8 = FF >> 3;
        const size_t tot8 = static_cast<size_t>(N) * static_cast<size_t>(ff8);
        k_silu_mul_fwd_vec8<<<grid_1d(tot8, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gu_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), N, ff8
        );
    } else {
        const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(FF);
        k_silu_mul_fwd_scalar<<<grid_1d(tot, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gu_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), N, FF
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_silu_mul_bwd(
    void* ctx_stream,
    const void* gu_bf16,
    const void* d_out_bf16,
    void* d_gu_bf16,
    int N,
    int FF
) {
    if (N < 0 || FF <= 0) return -1;
    if (N == 0) return 0;
    if (!gu_bf16 || !d_out_bf16 || !d_gu_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const bool vec_ok = ((FF & 7) == 0) &&
                        is_aligned16(gu_bf16) && is_aligned16(d_out_bf16) && is_aligned16(d_gu_bf16);
    if (vec_ok) {
        const int ff8 = FF >> 3;
        const size_t tot8 = static_cast<size_t>(N) * static_cast<size_t>(ff8);
        k_silu_mul_bwd_vec8<<<grid_1d(tot8, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gu_bf16),
            static_cast<const __nv_bfloat16*>(d_out_bf16),
            static_cast<__nv_bfloat16*>(d_gu_bf16), N, ff8
        );
    } else {
        const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(FF);
        k_silu_mul_bwd_scalar<<<grid_1d(tot, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(gu_bf16),
            static_cast<const __nv_bfloat16*>(d_out_bf16),
            static_cast<__nv_bfloat16*>(d_gu_bf16), N, FF
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_engram_gather_fwd(
    void* ctx_stream,
    const uint32_t* tok_ids,
    const void* tab_bi_bf16,
    const void* tab_tri_bf16,
    const void* tab_skip_bf16,
    void* e_out_bf16,
    int B,
    int T,
    int buckets,
    int d_head
) {
    if (B < 0 || T < 0 || d_head <= 0 || !is_pow2_pos(buckets)) return -1;
    if (B == 0 || T == 0) return 0;
    if (!tok_ids || !tab_bi_bf16 || !tab_tri_bf16 || !tab_skip_bf16 || !e_out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int BT = B * T;
    const uint64_t mask = static_cast<uint64_t>(buckets - 1);
    const int threads = 256;
    const bool vec_ok = ((d_head & 7) == 0) &&
                        is_aligned16(tab_bi_bf16) && is_aligned16(tab_tri_bf16) &&
                        is_aligned16(tab_skip_bf16) && is_aligned16(e_out_bf16);
    if (vec_ok) {
        const int dh8 = d_head >> 3;
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(dh8);
        k_engram_gather_fwd_vec8<<<grid_1d(tot, threads), threads, 0, stream>>>(
            tok_ids,
            static_cast<const __nv_bfloat16*>(tab_bi_bf16),
            static_cast<const __nv_bfloat16*>(tab_tri_bf16),
            static_cast<const __nv_bfloat16*>(tab_skip_bf16),
            static_cast<__nv_bfloat16*>(e_out_bf16),
            BT, T, mask, dh8
        );
    } else {
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(d_head);
        k_engram_gather_fwd_scalar<<<grid_1d(tot, threads), threads, 0, stream>>>(
            tok_ids,
            static_cast<const __nv_bfloat16*>(tab_bi_bf16),
            static_cast<const __nv_bfloat16*>(tab_tri_bf16),
            static_cast<const __nv_bfloat16*>(tab_skip_bf16),
            static_cast<__nv_bfloat16*>(e_out_bf16),
            BT, T, mask, d_head
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_engram_gather_bwd(
    void* ctx_stream,
    const uint32_t* tok_ids,
    const void* d_e_bf16,
    void* d_tab_bi,
    void* d_tab_tri,
    void* d_tab_skip,
    int B,
    int T,
    int buckets,
    int d_head,
    int d_tab_is_f32
) {
    if (B < 0 || T < 0 || d_head <= 0 || !is_pow2_pos(buckets)) return -1;
    if (B == 0 || T == 0) return 0;
    if (!tok_ids || !d_e_bf16 || !d_tab_bi || !d_tab_tri || !d_tab_skip) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int BT = B * T;
    const uint64_t mask = static_cast<uint64_t>(buckets - 1);
    const int threads = 256;
    const bool vec2_ok = ((d_head & 1) == 0) &&
                         is_aligned4(d_tab_bi) && is_aligned4(d_tab_tri) && is_aligned4(d_tab_skip);
    if (vec2_ok) {
        const int dh2 = d_head >> 1;
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(dh2);
        if (d_tab_is_f32) {
            k_engram_gather_bwd_vec2<true><<<grid_1d_atomic(tot, threads), threads, 0, stream>>>(
                tok_ids, static_cast<const __nv_bfloat16*>(d_e_bf16),
                d_tab_bi, d_tab_tri, d_tab_skip, BT, T, mask, dh2
            );
        } else {
            k_engram_gather_bwd_vec2<false><<<grid_1d_atomic(tot, threads), threads, 0, stream>>>(
                tok_ids, static_cast<const __nv_bfloat16*>(d_e_bf16),
                d_tab_bi, d_tab_tri, d_tab_skip, BT, T, mask, dh2
            );
        }
    } else {
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(d_head);
        if (d_tab_is_f32) {
            k_engram_gather_bwd_scalar<true><<<grid_1d_atomic(tot, threads), threads, 0, stream>>>(
                tok_ids, static_cast<const __nv_bfloat16*>(d_e_bf16),
                d_tab_bi, d_tab_tri, d_tab_skip, BT, T, mask, d_head
            );
        } else {
            k_engram_gather_bwd_scalar<false><<<grid_1d_atomic(tot, threads), threads, 0, stream>>>(
                tok_ids, static_cast<const __nv_bfloat16*>(d_e_bf16),
                d_tab_bi, d_tab_tri, d_tab_skip, BT, T, mask, d_head
            );
        }
    }
    return launch_check();
}

extern "C" int osai_inkling_engram_inject_fwd(
    void* ctx_stream,
    const void* h_bf16,
    const void* gate_lin_bf16,
    const void* gate_bias,
    const void* proj_e_bf16,
    const float* res_scale_f32,
    void* out_bf16,
    int BT,
    int D,
    int gate_bias_is_f32
) {
    if (BT < 0 || D <= 0) return -1;
    if (BT == 0) return 0;
    if (!h_bf16 || !gate_lin_bf16 || !proj_e_bf16 || !res_scale_f32 || !out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const bool vec_ok = ((D & 7) == 0) &&
                        is_aligned16(h_bf16) && is_aligned16(gate_lin_bf16) &&
                        (!gate_bias || is_aligned16(gate_bias)) &&
                        is_aligned16(proj_e_bf16) && is_aligned16(res_scale_f32) &&
                        is_aligned16(out_bf16);
    if (vec_ok) {
        const int d8 = D >> 3;
        const size_t tot8 = static_cast<size_t>(BT) * static_cast<size_t>(d8);
        if (gate_bias_is_f32) {
            k_engram_inject_fwd_vec8<true><<<grid_1d(tot8, threads), threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(h_bf16),
                static_cast<const __nv_bfloat16*>(gate_lin_bf16),
                gate_bias, static_cast<const __nv_bfloat16*>(proj_e_bf16),
                res_scale_f32, static_cast<__nv_bfloat16*>(out_bf16), BT, d8
            );
        } else {
            k_engram_inject_fwd_vec8<false><<<grid_1d(tot8, threads), threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(h_bf16),
                static_cast<const __nv_bfloat16*>(gate_lin_bf16),
                gate_bias, static_cast<const __nv_bfloat16*>(proj_e_bf16),
                res_scale_f32, static_cast<__nv_bfloat16*>(out_bf16), BT, d8
            );
        }
    } else {
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(D);
        if (gate_bias_is_f32) {
            k_engram_inject_fwd_scalar<true><<<grid_1d(tot, threads), threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(h_bf16),
                static_cast<const __nv_bfloat16*>(gate_lin_bf16),
                gate_bias, static_cast<const __nv_bfloat16*>(proj_e_bf16),
                res_scale_f32, static_cast<__nv_bfloat16*>(out_bf16), BT, D
            );
        } else {
            k_engram_inject_fwd_scalar<false><<<grid_1d(tot, threads), threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(h_bf16),
                static_cast<const __nv_bfloat16*>(gate_lin_bf16),
                gate_bias, static_cast<const __nv_bfloat16*>(proj_e_bf16),
                res_scale_f32, static_cast<__nv_bfloat16*>(out_bf16), BT, D
            );
        }
    }
    return launch_check();
}

extern "C" int osai_inkling_engram_inject_bwd(
    void* ctx_stream,
    const void* gate_lin_bf16,
    const void* gate_bias,
    const void* proj_e_bf16,
    const float* res_scale_f32,
    const void* d_out_bf16,
    void* d_h_bf16,
    void* d_gate_lin_bf16,
    float* d_gate_bias_f32,
    void* d_proj_e_bf16,
    float* d_res_scale_f32,
    int BT,
    int D,
    int gate_bias_is_f32
) {
    if (BT < 0 || D <= 0) return -1;
    if (BT == 0) return 0;
    if (!gate_lin_bf16 || !proj_e_bf16 || !res_scale_f32 || !d_out_bf16 ||
        !d_gate_lin_bf16 || !d_proj_e_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 128;
    const bool vec_ok = ((D & 7) == 0) &&
                        is_aligned16(gate_lin_bf16) &&
                        (!gate_bias || is_aligned16(gate_bias)) &&
                        is_aligned16(proj_e_bf16) && is_aligned16(res_scale_f32) &&
                        is_aligned16(d_out_bf16) && (!d_h_bf16 || is_aligned16(d_h_bf16)) &&
                        is_aligned16(d_gate_lin_bf16) && is_aligned16(d_proj_e_bf16);
    if (vec_ok) {
        const int d8 = D >> 3;
        const int gx = (d8 + threads - 1) / threads;
        const int max_total_blocks = get_cached_sm_count() * 8;
        const int max_gy = (gx > 0) ? (max_total_blocks / gx) : 1;
        const int gy_cap = (max_gy < 1) ? 1 : ((max_gy > 64) ? 64 : max_gy);
        const int gy = (BT < gy_cap) ? BT : gy_cap;
        const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
        if (gate_bias_is_f32) {
            k_engram_inject_bwd_vec8<true><<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(gate_lin_bf16), gate_bias,
                static_cast<const __nv_bfloat16*>(proj_e_bf16), res_scale_f32,
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(d_h_bf16),
                static_cast<__nv_bfloat16*>(d_gate_lin_bf16), d_gate_bias_f32,
                static_cast<__nv_bfloat16*>(d_proj_e_bf16), d_res_scale_f32, BT, d8
            );
        } else {
            k_engram_inject_bwd_vec8<false><<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(gate_lin_bf16), gate_bias,
                static_cast<const __nv_bfloat16*>(proj_e_bf16), res_scale_f32,
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(d_h_bf16),
                static_cast<__nv_bfloat16*>(d_gate_lin_bf16), d_gate_bias_f32,
                static_cast<__nv_bfloat16*>(d_proj_e_bf16), d_res_scale_f32, BT, d8
            );
        }
    } else {
        const int gx = (D + threads - 1) / threads;
        const int max_total_blocks = get_cached_sm_count() * 8;
        const int max_gy = (gx > 0) ? (max_total_blocks / gx) : 1;
        const int gy_cap = (max_gy < 1) ? 1 : ((max_gy > 64) ? 64 : max_gy);
        const int gy = (BT < gy_cap) ? BT : gy_cap;
        const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
        if (gate_bias_is_f32) {
            k_engram_inject_bwd_scalar<true><<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(gate_lin_bf16), gate_bias,
                static_cast<const __nv_bfloat16*>(proj_e_bf16), res_scale_f32,
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(d_h_bf16),
                static_cast<__nv_bfloat16*>(d_gate_lin_bf16), d_gate_bias_f32,
                static_cast<__nv_bfloat16*>(d_proj_e_bf16), d_res_scale_f32, BT, D
            );
        } else {
            k_engram_inject_bwd_scalar<false><<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(gate_lin_bf16), gate_bias,
                static_cast<const __nv_bfloat16*>(proj_e_bf16), res_scale_f32,
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(d_h_bf16),
                static_cast<__nv_bfloat16*>(d_gate_lin_bf16), d_gate_bias_f32,
                static_cast<__nv_bfloat16*>(d_proj_e_bf16), d_res_scale_f32, BT, D
            );
        }
    }
    return launch_check();
}

extern "C" int osai_inkling_ple_gather_fwd(
    void* ctx_stream,
    const uint32_t* tok_ids,
    const void* emb_bf16,
    void* out_bf16,
    int BT,
    int buckets,
    int d_ple
) {
    if (BT < 0 || d_ple <= 0 || !is_pow2_pos(buckets)) return -1;
    if (BT == 0) return 0;
    if (!tok_ids || !emb_bf16 || !out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const uint32_t mask = static_cast<uint32_t>(buckets - 1);
    const int threads = 256;
    const bool vec_ok = ((d_ple & 7) == 0) && is_aligned16(emb_bf16) && is_aligned16(out_bf16);
    if (vec_ok) {
        const int dp8 = d_ple >> 3;
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(dp8);
        k_ple_gather_fwd_vec8<<<grid_1d(tot, threads), threads, 0, stream>>>(
            tok_ids, static_cast<const __nv_bfloat16*>(emb_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), BT, mask, dp8
        );
    } else {
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(d_ple);
        k_ple_gather_fwd_scalar<<<grid_1d(tot, threads), threads, 0, stream>>>(
            tok_ids, static_cast<const __nv_bfloat16*>(emb_bf16),
            static_cast<__nv_bfloat16*>(out_bf16), BT, mask, d_ple
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_ple_gather_bwd(
    void* ctx_stream,
    const uint32_t* tok_ids,
    const void* d_out_bf16,
    void* d_emb,
    int BT,
    int buckets,
    int d_ple,
    int d_emb_is_f32
) {
    if (BT < 0 || d_ple <= 0 || !is_pow2_pos(buckets)) return -1;
    if (BT == 0) return 0;
    if (!tok_ids || !d_out_bf16 || !d_emb) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const uint32_t mask = static_cast<uint32_t>(buckets - 1);
    const int threads = 256;
    const bool vec2_ok = ((d_ple & 1) == 0) && is_aligned4(d_emb);
    if (vec2_ok) {
        const int dp2 = d_ple >> 1;
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(dp2);
        if (d_emb_is_f32) {
            k_ple_gather_bwd_vec2<true><<<grid_1d_atomic(tot, threads), threads, 0, stream>>>(
                tok_ids, static_cast<const __nv_bfloat16*>(d_out_bf16), d_emb, BT, mask, dp2
            );
        } else {
            k_ple_gather_bwd_vec2<false><<<grid_1d_atomic(tot, threads), threads, 0, stream>>>(
                tok_ids, static_cast<const __nv_bfloat16*>(d_out_bf16), d_emb, BT, mask, dp2
            );
        }
    } else {
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(d_ple);
        if (d_emb_is_f32) {
            k_ple_gather_bwd_scalar<true><<<grid_1d_atomic(tot, threads), threads, 0, stream>>>(
                tok_ids, static_cast<const __nv_bfloat16*>(d_out_bf16), d_emb, BT, mask, d_ple
            );
        } else {
            k_ple_gather_bwd_scalar<false><<<grid_1d_atomic(tot, threads), threads, 0, stream>>>(
                tok_ids, static_cast<const __nv_bfloat16*>(d_out_bf16), d_emb, BT, mask, d_ple
            );
        }
    }
    return launch_check();
}

extern "C" int osai_inkling_scaled_add_fwd(
    void* ctx_stream,
    const void* h_bf16,
    const void* src_bf16,
    const float* alpha_f32,
    float sign,
    void* out_bf16,
    size_t n
) {
    if (n == 0u) return 0;
    if (!h_bf16 || !src_bf16 || !alpha_f32 || !out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const bool vec_ok = ((n & 7u) == 0u) &&
                        is_aligned16(h_bf16) && is_aligned16(src_bf16) && is_aligned16(out_bf16);
    if (vec_ok) {
        const size_t n8 = n >> 3;
        k_scaled_add_fwd_vec8<<<grid_1d(n8, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(h_bf16),
            static_cast<const __nv_bfloat16*>(src_bf16),
            alpha_f32, sign, static_cast<__nv_bfloat16*>(out_bf16), n8
        );
    } else {
        k_scaled_add_fwd_scalar<<<grid_1d(n, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(h_bf16),
            static_cast<const __nv_bfloat16*>(src_bf16),
            alpha_f32, sign, static_cast<__nv_bfloat16*>(out_bf16), n
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_scaled_add_bwd(
    void* ctx_stream,
    const void* src_bf16,
    const void* d_out_bf16,
    const float* alpha_f32,
    float sign,
    void* d_h_bf16,
    void* d_src_bf16,
    float* d_alpha_f32,
    size_t n,
    int add_to_existing_src
) {
    if (n == 0u) return 0;
    if (!src_bf16 || !d_out_bf16 || !alpha_f32) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const bool vec_ok = ((n & 7u) == 0u) &&
                        is_aligned16(src_bf16) && is_aligned16(d_out_bf16) &&
                        (!d_h_bf16 || is_aligned16(d_h_bf16)) &&
                        (!d_src_bf16 || is_aligned16(d_src_bf16));
    if (vec_ok) {
        const size_t n8 = n >> 3;
        const int blocks = grid_1d_atomic(n8, threads);
        if (add_to_existing_src) {
            k_scaled_add_bwd_vec8<true><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src_bf16),
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                alpha_f32, sign,
                static_cast<__nv_bfloat16*>(d_h_bf16),
                static_cast<__nv_bfloat16*>(d_src_bf16), d_alpha_f32, n8
            );
        } else {
            k_scaled_add_bwd_vec8<false><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src_bf16),
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                alpha_f32, sign,
                static_cast<__nv_bfloat16*>(d_h_bf16),
                static_cast<__nv_bfloat16*>(d_src_bf16), d_alpha_f32, n8
            );
        }
    } else {
        const int blocks = grid_1d_atomic(n, threads);
        if (add_to_existing_src) {
            k_scaled_add_bwd_scalar<true><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src_bf16),
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                alpha_f32, sign,
                static_cast<__nv_bfloat16*>(d_h_bf16),
                static_cast<__nv_bfloat16*>(d_src_bf16), d_alpha_f32, n
            );
        } else {
            k_scaled_add_bwd_scalar<false><<<blocks, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(src_bf16),
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                alpha_f32, sign,
                static_cast<__nv_bfloat16*>(d_h_bf16),
                static_cast<__nv_bfloat16*>(d_src_bf16), d_alpha_f32, n
            );
        }
    }
    return launch_check();
}

extern "C" int osai_inkling_add_row_bias_fwd(
    void* ctx_stream,
    const void* router_logits_bf16,
    const float* bias_f32,
    void* out_bf16,
    int BT,
    int E
) {
    if (BT < 0 || E <= 0) return -1;
    if (BT == 0) return 0;
    if (!router_logits_bf16 || !bias_f32 || !out_bf16) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const bool vec_ok = ((E & 7) == 0) &&
                        is_aligned16(router_logits_bf16) && is_aligned16(bias_f32) && is_aligned16(out_bf16);
    if (vec_ok) {
        const int e8 = E >> 3;
        const size_t tot8 = static_cast<size_t>(BT) * static_cast<size_t>(e8);
        k_add_row_bias_fwd_vec8<<<grid_1d(tot8, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(router_logits_bf16),
            bias_f32, static_cast<__nv_bfloat16*>(out_bf16), BT, e8
        );
    } else {
        const size_t tot = static_cast<size_t>(BT) * static_cast<size_t>(E);
        k_add_row_bias_fwd_scalar<<<grid_1d(tot, threads), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(router_logits_bf16),
            bias_f32, static_cast<__nv_bfloat16*>(out_bf16), BT, E
        );
    }
    return launch_check();
}

extern "C" int osai_inkling_add_row_bias_bwd(
    void* ctx_stream,
    const void* d_router_logits_bf16,
    float* d_bias_f32,
    int BT,
    int E
) {
    if (BT < 0 || E <= 0) return -1;
    if (BT == 0) return 0;
    if (!d_router_logits_bf16 || !d_bias_f32) return -2;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    if (E == 32) {
        const int threads = 256; /* 8 warps */
        const int nwarps = threads >> 5;
        int grid = (BT + nwarps - 1) / nwarps;
        const int max_grid = get_cached_sm_count() * 8;
        if (grid < 1) grid = 1;
        if (grid > max_grid) grid = max_grid;
        k_add_row_bias_bwd_e32<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_router_logits_bf16), d_bias_f32, BT
        );
    } else {
        const int threads = (E >= 128) ? 128 : 32;
        const int gx = (E + threads - 1) / threads;
        const int max_total = get_cached_sm_count() * 8;
        const int max_gy = (gx > 0) ? (max_total / gx) : 1;
        const int gy_cap = (max_gy < 1) ? 1 : ((max_gy > 64) ? 64 : max_gy);
        const int gy = (BT < gy_cap) ? BT : gy_cap;
        const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
        k_add_row_bias_bwd_general<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(d_router_logits_bf16), d_bias_f32, BT, E
        );
    }
    return launch_check();
}

extern "C" size_t osai_inkling_cce_scratch_bytes_ex(int BT, int V_stride, int chunk_tokens) {
    if (BT <= 0 || V_stride <= 0) return 0u;
    const int c = resolve_chunk_tokens(BT, V_stride, chunk_tokens);
    size_t total_bytes = 0u;
    if (!checked_cce_scratch_layout(c, V_stride, nullptr, &total_bytes)) return 0u;
    return total_bytes;
}

extern "C" size_t osai_inkling_cce_scratch_bytes(int BT, int V, int chunk_tokens) {
    return osai_inkling_cce_scratch_bytes_ex(BT, V, chunk_tokens);
}

extern "C" int osai_inkling_cce_weighted_fwd_bwd_ex(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    const void* H_bf16,
    const void* W_head_bf16,
    const uint32_t* targets,
    float* loss_out_f32,
    void* dH_bf16,
    void* dW_head_bf16,
    void* scratch_buf,
    size_t scratch_bytes,
    int BT,
    int D,
    int V_valid,
    int V_stride,
    float softcap,
    int chunk_tokens,
    int token_weight_mode,
    float goldilocks_floor,
    float goldilocks_low_tau,
    float goldilocks_high_tau
) {
    if (BT < 0 || D <= 0 || V_valid <= 0 || V_stride < V_valid) return -1;
    if (token_weight_mode != 0 && token_weight_mode != 1) return -1;
    if (token_weight_mode == 1 && (goldilocks_floor < 0.0f || goldilocks_floor > 1.0f)) return -1;
    if (BT == 0) return 0;
    if (!lt_handle || !H_bf16 || !W_head_bf16 || !targets || !loss_out_f32 || !scratch_buf) return -2;

    const int C = resolve_chunk_tokens(BT, V_stride, chunk_tokens);
    size_t stats_off = 0u;
    size_t req_bytes = 0u;
    if (!checked_cce_scratch_layout(C, V_stride, &stats_off, &req_bytes) || scratch_bytes < req_bytes) {
        return -3;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    const auto* p_H = static_cast<const __nv_bfloat16*>(H_bf16);
    auto* p_dH = static_cast<__nv_bfloat16*>(dH_bf16);
    auto* p_logits = static_cast<__nv_bfloat16*>(scratch_buf);
    auto* p_lse = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_buf) + stats_off);
    float* p_w = p_lse + static_cast<size_t>(C);

    const bool need_dh = (dH_bf16 != nullptr);
    const bool need_dw = (dW_head_bf16 != nullptr);
    const bool write_dlogit = (need_dh || need_dw);

    const cudaError_t merr = cudaMemsetAsync(loss_out_f32, 0, sizeof(float), stream);
    if (merr != cudaSuccess) return static_cast<int>(merr);

    const float inv_bt = 1.0f / static_cast<float>(BT);
    const bool use_sc = (softcap > 0.0f);
    const float inv_sc_neg2log2e = use_sc ? (kNeg2Log2e / softcap) : 0.0f;
    const float sc_log2e = use_sc ? (softcap * kLog2e) : 0.0f;
    const size_t d_sz = static_cast<size_t>(D);
    const int ce_threads = (V_valid >= 16384) ? 512 : 256;
    const int ce_grid_cap = get_cached_sm_count() * 8;

    for (int c0 = 0; c0 < BT; c0 += C) {
        const int rem = BT - c0;
        const int c_len = (rem < C) ? rem : C;
        const int grid = (c_len < ce_grid_cap) ? c_len : ce_grid_cap;
        const size_t tok_off = static_cast<size_t>(c0) * d_sz;
        const __nv_bfloat16* H_chunk = p_H + tok_off;
        const uint32_t* tgt_chunk = targets + static_cast<size_t>(c0);

        /* 1. logits_chunk[c_len, V_stride] = H_chunk[c_len, D] @ W_head[V_stride, D]^T (col-major TN) */
        int rc = run_cached_bf16_gemm(
            stream, lt, ws, ws_bytes,
            V_stride, c_len, D,
            1, 0,
            W_head_bf16, H_chunk,
            1.0f, 0.0f, p_logits
        );
        if (rc != 0) return rc;

        /* 2. Eval-only vs Unweighted CCE vs Online Goldilocks-Weighted CCE
         *    Strictly sums v in [0, V_valid) and writes exact +0.0 into [V_valid, V_stride). */
        if (!write_dlogit) {
            if (use_sc) {
                k_cce_pass1_stats_peeled<true, false><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, loss_out_f32, nullptr, nullptr,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e, inv_bt, 0.0f, 0.0f, 0.0f
                );
            } else {
                k_cce_pass1_stats_peeled<false, false><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, loss_out_f32, nullptr, nullptr,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e, inv_bt, 0.0f, 0.0f, 0.0f
                );
            }
            rc = launch_check();
            if (rc != 0) return rc;
            continue;
        }

        if (token_weight_mode == 0) {
            if (use_sc) {
                k_cce_unweighted_fwd_bwd_peeled<true><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, loss_out_f32,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e, inv_bt
                );
            } else {
                k_cce_unweighted_fwd_bwd_peeled<false><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, loss_out_f32,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e, inv_bt
                );
            }
            rc = launch_check();
            if (rc != 0) return rc;
        } else {
            if (use_sc) {
                k_cce_pass1_stats_peeled<true, true><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, loss_out_f32, p_lse, p_w,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e, inv_bt,
                    goldilocks_floor, goldilocks_low_tau, goldilocks_high_tau
                );
            } else {
                k_cce_pass1_stats_peeled<false, true><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, loss_out_f32, p_lse, p_w,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e, inv_bt,
                    goldilocks_floor, goldilocks_low_tau, goldilocks_high_tau
                );
            }
            rc = launch_check();
            if (rc != 0) return rc;

            k_cce_normalize_goldilocks_w<<<1, 256, 0, stream>>>(p_w, c_len, inv_bt);
            rc = launch_check();
            if (rc != 0) return rc;

            if (use_sc) {
                k_cce_pass2_goldilocks_peeled<true><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, p_lse, p_w,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e
                );
            } else {
                k_cce_pass2_goldilocks_peeled<false><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, p_lse, p_w,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e
                );
            }
            rc = launch_check();
            if (rc != 0) return rc;
        }

        /* 3. dW_head[V_stride, D] = dLogits_chunk^T @ H_chunk + beta * dW_head (col-major NT)
         *    Runs BEFORE dH so H_chunk stays hot in L2 and dH_bf16 == H_bf16 is safe.
         */
        if (need_dw) {
            const float beta = (c0 == 0) ? 0.0f : 1.0f;
            rc = run_cached_bf16_gemm(
                stream, lt, ws, ws_bytes,
                D, V_stride, c_len,
                0, 1,
                H_chunk, p_logits,
                1.0f, beta, dW_head_bf16
            );
            if (rc != 0) return rc;
        }

        /* 4. dH_chunk[c_len, D] = dLogits_chunk @ W_head (col-major NN) */
        if (need_dh) {
            __nv_bfloat16* dH_chunk = p_dH + tok_off;
            rc = run_cached_bf16_gemm(
                stream, lt, ws, ws_bytes,
                D, c_len, V_stride,
                0, 0,
                W_head_bf16, p_logits,
                1.0f, 0.0f, dH_chunk
            );
            if (rc != 0) return rc;
        }
    }

    return 0;
}

extern "C" int osai_inkling_cce_weighted_fwd_bwd(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    const void* H_bf16,
    const void* W_head_bf16,
    const uint32_t* targets,
    float* loss_out_f32,
    void* dH_bf16,
    void* dW_head_bf16,
    void* scratch_buf,
    size_t scratch_bytes,
    int BT,
    int D,
    int V,
    float softcap,
    int chunk_tokens,
    int token_weight_mode,
    float goldilocks_floor,
    float goldilocks_low_tau,
    float goldilocks_high_tau
) {
    return osai_inkling_cce_weighted_fwd_bwd_ex(
        ctx_stream, lt_handle, ws, ws_bytes,
        H_bf16, W_head_bf16, targets, loss_out_f32, dH_bf16, dW_head_bf16,
        scratch_buf, scratch_bytes,
        BT, D, V, V, softcap, chunk_tokens,
        token_weight_mode, goldilocks_floor, goldilocks_low_tau, goldilocks_high_tau
    );
}

extern "C" void osai_inkling_cce_plan_cache_clear(void) {
    SpinLockGuard lock(g_inkling_plan_cache.mu);
    for (int i = 0; i < kPlanCacheSlots; ++i) {
        if (g_inkling_plan_cache.slots[i].valid) {
            destroy_plan_entry(g_inkling_plan_cache.slots[i]);
        }
    }
    g_inkling_plan_cache.clock_tick = 0u;
}

extern "C" int osai_inkling_cce_rlvr_fwd_bwd_ex(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    const void* H_bf16,
    const void* W_head_bf16,
    const uint32_t* targets,
    const float* token_weights_f32,
    const float* old_logp_f32,
    const float* ref_logp_f32,
    float* logp_out_f32,
    float* stats_out_f32,
    void* dH_bf16,
    void* dW_head_bf16,
    void* scratch_buf,
    size_t scratch_bytes,
    int BT,
    int D,
    int V_valid,
    int V_stride,
    float softcap,
    int chunk_tokens,
    float clip_eps_low,
    float clip_eps_high,
    float kl_token_scale
) {
    if (BT < 0 || D <= 0 || V_valid <= 0 || V_stride < V_valid) return -1;
    if (clip_eps_low < 0.0f || clip_eps_low >= 1.0f || clip_eps_high < 0.0f) return -1;
    if (!std::isfinite(clip_eps_low) || !std::isfinite(clip_eps_high) || !std::isfinite(kl_token_scale)) return -1;
    if (BT == 0) return 0;

    const bool need_dh = (dH_bf16 != nullptr);
    const bool need_dw = (dW_head_bf16 != nullptr);
    const bool write_dlogit = (need_dh || need_dw);

    if (!lt_handle || !H_bf16 || !W_head_bf16 || !targets || !scratch_buf) return -2;
    if (write_dlogit && !token_weights_f32) return -2;

    const int C = resolve_chunk_tokens(BT, V_stride, chunk_tokens);
    size_t stats_off = 0u;
    size_t req_bytes = 0u;
    if (!checked_cce_scratch_layout(C, V_stride, &stats_off, &req_bytes) || scratch_bytes < req_bytes) {
        return -3;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    const auto* p_H = static_cast<const __nv_bfloat16*>(H_bf16);
    auto* p_dH = static_cast<__nv_bfloat16*>(dH_bf16);
    auto* p_logits = static_cast<__nv_bfloat16*>(scratch_buf);
    auto* p_lse = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch_buf) + stats_off);
    float* p_w = p_lse + static_cast<size_t>(C);

    if (stats_out_f32) {
        const cudaError_t merr = cudaMemsetAsync(stats_out_f32, 0, 4u * sizeof(float), stream);
        if (merr != cudaSuccess) return static_cast<int>(merr);
    }

    const bool use_sc = (softcap > 0.0f);
    const float inv_sc_neg2log2e = use_sc ? (kNeg2Log2e / softcap) : 0.0f;
    const float sc_log2e = use_sc ? (softcap * kLog2e) : 0.0f;
    const float clip_lo = 1.0f - clip_eps_low;
    const float clip_hi = 1.0f + clip_eps_high;
    const float eff_kl_scale = (kl_token_scale > 0.0f) ? kl_token_scale : 0.0f;
    const size_t d_sz = static_cast<size_t>(D);
    const int ce_threads = (V_valid >= 16384) ? 512 : 256;
    const int ce_grid_cap = get_cached_sm_count() * 8;

    for (int c0 = 0; c0 < BT; c0 += C) {
        const int rem = BT - c0;
        const int c_len = (rem < C) ? rem : C;
        const int grid = (c_len < ce_grid_cap) ? c_len : ce_grid_cap;
        const size_t tok_off = static_cast<size_t>(c0) * d_sz;
        const __nv_bfloat16* H_chunk = p_H + tok_off;
        const uint32_t* tgt_chunk = targets + static_cast<size_t>(c0);
        const float* w_chunk = token_weights_f32 ? (token_weights_f32 + static_cast<size_t>(c0)) : nullptr;
        const float* old_lp_chunk = old_logp_f32 ? (old_logp_f32 + static_cast<size_t>(c0)) : nullptr;
        const float* ref_lp_chunk = ref_logp_f32 ? (ref_logp_f32 + static_cast<size_t>(c0)) : nullptr;
        float* lp_out_chunk = logp_out_f32 ? (logp_out_f32 + static_cast<size_t>(c0)) : nullptr;

        /* 1. logits_chunk[c_len, V_stride] = H_chunk[c_len, D] @ W_head[V_stride, D]^T (col-major TN) */
        int rc = run_cached_bf16_gemm(
            stream, lt, ws, ws_bytes,
            V_stride, c_len, D,
            1, 0,
            W_head_bf16, H_chunk,
            1.0f, 0.0f, p_logits
        );
        if (rc != 0) return rc;

        /* 2. Pass 1: exact LSE, logp_out, signed PG/DAPO/k3-KL weight & stats */
        if (!write_dlogit) {
            if (use_sc) {
                k_cce_rlvr_pass1_peeled<true, false><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, w_chunk, old_lp_chunk, ref_lp_chunk,
                    lp_out_chunk, stats_out_f32, nullptr, nullptr,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e,
                    clip_lo, clip_hi, eff_kl_scale
                );
            } else {
                k_cce_rlvr_pass1_peeled<false, false><<<grid, ce_threads, 0, stream>>>(
                    p_logits, tgt_chunk, w_chunk, old_lp_chunk, ref_lp_chunk,
                    lp_out_chunk, stats_out_f32, nullptr, nullptr,
                    c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e,
                    clip_lo, clip_hi, eff_kl_scale
                );
            }
            rc = launch_check();
            if (rc != 0) return rc;
            continue;
        }

        if (use_sc) {
            k_cce_rlvr_pass1_peeled<true, true><<<grid, ce_threads, 0, stream>>>(
                p_logits, tgt_chunk, w_chunk, old_lp_chunk, ref_lp_chunk,
                lp_out_chunk, stats_out_f32, p_lse, p_w,
                c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e,
                clip_lo, clip_hi, eff_kl_scale
            );
        } else {
            k_cce_rlvr_pass1_peeled<false, true><<<grid, ce_threads, 0, stream>>>(
                p_logits, tgt_chunk, w_chunk, old_lp_chunk, ref_lp_chunk,
                lp_out_chunk, stats_out_f32, p_lse, p_w,
                c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e,
                clip_lo, clip_hi, eff_kl_scale
            );
        }
        rc = launch_check();
        if (rc != 0) return rc;

        /* 3. Pass 2: reuse streaming signed-weight dLogits writer (exact +0.0f on [V_valid, V_stride)) */
        if (use_sc) {
            k_cce_pass2_goldilocks_peeled<true><<<grid, ce_threads, 0, stream>>>(
                p_logits, tgt_chunk, p_lse, p_w,
                c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e
            );
        } else {
            k_cce_pass2_goldilocks_peeled<false><<<grid, ce_threads, 0, stream>>>(
                p_logits, tgt_chunk, p_lse, p_w,
                c_len, V_valid, V_stride, inv_sc_neg2log2e, sc_log2e
            );
        }
        rc = launch_check();
        if (rc != 0) return rc;

        /* 4. dW_head[V_stride, D] = dLogits_chunk^T @ H_chunk + beta * dW_head (before dH -> dH == H safe!) */
        if (need_dw) {
            const float beta = (c0 == 0) ? 0.0f : 1.0f;
            rc = run_cached_bf16_gemm(
                stream, lt, ws, ws_bytes,
                D, V_stride, c_len,
                0, 1,
                H_chunk, p_logits,
                1.0f, beta, dW_head_bf16
            );
            if (rc != 0) return rc;
        }

        /* 5. dH_chunk[c_len, D] = dLogits_chunk @ W_head (col-major NN) */
        if (need_dh) {
            __nv_bfloat16* dH_chunk = p_dH + tok_off;
            rc = run_cached_bf16_gemm(
                stream, lt, ws, ws_bytes,
                D, c_len, V_stride,
                0, 0,
                W_head_bf16, p_logits,
                1.0f, 0.0f, dH_chunk
            );
            if (rc != 0) return rc;
        }
    }

    return 0;
}

/* ===========================================================================
 * 6. FP32 Small-Parameter Optimizer & Gradient Scaling Helpers
 * =========================================================================== */
__global__ void k_accum_grad_norm_sq_f32(const float* __restrict__ g, float* __restrict__ norm_sq, size_t n) {
    __shared__ float smem[8];
    float acc = 0.0f;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = g[i];
        acc += v * v;
    }
    acc = warp_reduce_sum(acc);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0 && tot != 0.0f) atomicAdd(norm_sq, tot);
    }
}

__global__ void k_adamw_f32_step(
    float* __restrict__ w,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ clip_scale_dev,
    const uint32_t* __restrict__ step_counter_dev,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd
) {
    const float clip = (clip_scale_dev != nullptr) ? clip_scale_dev[0] : 1.0f;
    const uint32_t step = (step_counter_dev != nullptr) ? max(1u, step_counter_dev[0]) : 1u;
    const float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
    const float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
    const float inv_bc1 = (bc1 > 1e-12f) ? (1.0f / bc1) : 1.0f;
    const float inv_bc2 = (bc2 > 1e-12f) ? (1.0f / bc2) : 1.0f;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float gi = g[i] * clip;
        const float mi = beta1 * m[i] + (1.0f - beta1) * gi;
        const float vi = beta2 * v[i] + (1.0f - beta2) * (gi * gi);
        m[i] = mi;
        v[i] = vi;
        const float m_hat = mi * inv_bc1;
        const float v_hat = vi * inv_bc2;
        const float upd = m_hat / (sqrtf(v_hat) + eps);
        float wi = w[i];
        // Cautious weight decay: decay only when update aligns with weight sign
        if (wd > 0.0f && (upd * wi > 0.0f)) {
            wi -= lr * wd * wi;
        }
        w[i] = wi - lr * upd;
    }
}

__global__ void k_add_scaled_bf16_vec8(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    float scale,
    size_t n8,
    int overwrite
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n8; idx += stride) {
        const size_t off = idx << 3;
        const BF16x8 s8 = load_bf16x8(src + off);
        BF16x8 o8;
        if (overwrite) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 sf = __bfloat1622float2(s8.p[k]);
                o8.p[k] = __float22bfloat162_rn(make_float2(sf.x * scale, sf.y * scale));
            }
            store_bf16x8_cs(dst + off, o8);
        } else {
            const BF16x8 d8 = load_bf16x8(dst + off);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 df = __bfloat1622float2(d8.p[k]);
                const float2 sf = __bfloat1622float2(s8.p[k]);
                o8.p[k] = __float22bfloat162_rn(make_float2(fmaf(sf.x, scale, df.x), fmaf(sf.y, scale, df.y)));
            }
            store_bf16x8(dst + off, o8);
        }
    }
}

__global__ void k_add_scaled_bf16_scalar(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    float scale,
    size_t n,
    int overwrite
) {
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float s = __bfloat162float(src[i]) * scale;
        const float out = overwrite ? s : (__bfloat162float(dst[i]) + s);
        dst[i] = __float2bfloat16_rn(out);
    }
}

extern "C" int osai_inkling_accum_grad_norm_sq_f32(
    void* ctx_stream,
    const float* grad_f32,
    float* norm_sq_f32,
    size_t n
) {
    if (n == 0u) return 0;
    if (!grad_f32 || !norm_sq_f32) return -2;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const size_t blocks_need = (n + threads - 1) / threads;
    const int grid = static_cast<int>((blocks_need < static_cast<size_t>(kMaxPersistentBlocks)) ? blocks_need : static_cast<size_t>(kMaxPersistentBlocks));
    k_accum_grad_norm_sq_f32<<<grid, threads, 0, stream>>>(grad_f32, norm_sq_f32, n);
    return launch_check();
}

extern "C" int osai_inkling_adamw_f32_step(
    void* ctx_stream,
    float* weight_f32,
    const float* grad_f32,
    float* m_f32,
    float* v_f32,
    const float* clip_scale_dev,
    const uint32_t* step_counter_dev,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd
) {
    if (n == 0u) return 0;
    if (!weight_f32 || !grad_f32 || !m_f32 || !v_f32) return -2;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    const size_t blocks_need = (n + threads - 1) / threads;
    const int grid = static_cast<int>((blocks_need < static_cast<size_t>(kMaxPersistentBlocks)) ? blocks_need : static_cast<size_t>(kMaxPersistentBlocks));
    k_adamw_f32_step<<<grid, threads, 0, stream>>>(
        weight_f32, grad_f32, m_f32, v_f32, clip_scale_dev, step_counter_dev, n, lr, beta1, beta2, eps, wd
    );
    return launch_check();
}

extern "C" int osai_inkling_add_scaled_bf16(
    void* ctx_stream,
    void* dst_bf16,
    const void* src_bf16,
    float scale,
    size_t n,
    int overwrite
) {
    if (n == 0u) return 0;
    if (!dst_bf16 || !src_bf16) return -2;
    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const int threads = 256;
    if ((n & 7u) == 0u && ((reinterpret_cast<uintptr_t>(dst_bf16) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(src_bf16) & 15u) == 0u)) {
        const size_t n8 = n >> 3;
        const int grid = grid_1d(n8, threads);
        k_add_scaled_bf16_vec8<<<grid, threads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(dst_bf16),
            static_cast<const __nv_bfloat16*>(src_bf16),
            scale, n8, overwrite
        );
    } else {
        const int grid = grid_1d(n, threads);
        k_add_scaled_bf16_scalar<<<grid, threads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(dst_bf16),
            static_cast<const __nv_bfloat16*>(src_bf16),
            scale, n, overwrite
        );
    }
    return launch_check();
}
