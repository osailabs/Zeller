#include "osai_fast_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ---------------------------------------------------------------------------
 * Constants & Low-Level Helpers
 * --------------------------------------------------------------------------- */
constexpr float kLog2e     = 1.4426950408889634f;
constexpr float kNegLog2e  = -1.4426950408889634f;
constexpr float kNeg2Log2e = -2.8853900817779268f;
constexpr float kLn2       = 0.6931471805599453f;
constexpr int   kMaxPersistentBlocks = 264; /* 2 CTAs/SM on H200 (132 SMs) */
constexpr int   kMaxSmemF32Elems     = 12288; /* 48 KB dynamic shared memory */

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u);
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
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w)
        : "memory"
    );
}

__device__ __forceinline__ BF16x8 add_bf16x8(const BF16x8& a, const BF16x8& b) {
    BF16x8 out;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        out.p[k] = __hadd2(a.p[k], b.p[k]);
#else
        float2 fa = __bfloat1622float2(a.p[k]);
        float2 fb = __bfloat1622float2(b.p[k]);
        out.p[k] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
#endif
    }
    return out;
}

/* Fast hardware exp2 identities — zero tanhf() / expf() library calls */
__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_exp2(kNegLog2e * x));
}

__device__ __forceinline__ float fast_tanh_prescaled(float x_times_neg2log2e, float sign_src) {
    float e = fast_exp2(-fabsf(x_times_neg2log2e));
    float t = (1.0f - e) / (1.0f + e);
    return copysignf(t, sign_src);
}

__device__ __forceinline__ float fast_tanh_and_deriv_prescaled(
    float x_times_neg2log2e, float sign_src, float& deriv_out
) {
    float e = fast_exp2(-fabsf(x_times_neg2log2e));
    float inv_1pe = 1.0f / (1.0f + e);
    float t = (1.0f - e) * inv_1pe;
    deriv_out = (4.0f * e) * (inv_1pe * inv_1pe);
    return copysignf(t, sign_src);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_online_exp2(float& m_log2, float& s) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m_log2, offset);
        float os = __shfl_xor_sync(0xffffffffu, s, offset);
        float nm = fmaxf(m_log2, om);
        s = s * fast_exp2(m_log2 - nm) + os * fast_exp2(om - nm);
        m_log2 = nm;
    }
}

__device__ __forceinline__ uint32_t philox_hash(uint32_t x, uint32_t seed) {
    uint32_t h = x ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ uint16_t fp32_to_bf16_sr_u16(float val, uint32_t rand_u32) {
    uint32_t bits = __float_as_uint(val);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        __nv_bfloat16 b = __float2bfloat16_rn(val);
        uint16_t out;
        std::memcpy(&out, &b, sizeof(out));
        return out;
    }
    bits += (rand_u32 & 0x0000ffffu);
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ __nv_bfloat162 pack_bf16x2_u16(uint16_t lo, uint16_t hi) {
    uint32_t word = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    __nv_bfloat162 out;
    std::memcpy(&out, &word, sizeof(out));
    return out;
}

/* Exact unsigned division for n in [0, 2^31 - 1], d in [1, 2^30] */
struct FastDivU32 {
    uint32_t d;
    uint32_t magic; /* 0 => power-of-two shift path */
    uint32_t shift;
};

static inline FastDivU32 make_fast_div_u32(uint32_t d) {
    FastDivU32 fd;
    fd.d = d;
    if (d <= 1u) {
        fd.magic = 0u;
        fd.shift = 0u;
        return fd;
    }
    uint32_t l = 0u;
    uint32_t tmp = d - 1u;
    while (tmp > 0u) {
        ++l;
        tmp >>= 1;
    }
    if ((d & (d - 1u)) == 0u) {
        fd.magic = 0u;
        fd.shift = l;
        return fd;
    }
    uint64_t m = ((1ULL << (31u + l)) + static_cast<uint64_t>(d) - 1ULL) / static_cast<uint64_t>(d);
    fd.magic = static_cast<uint32_t>(m);
    fd.shift = l - 1u;
    return fd;
}

__device__ __forceinline__ void fast_divmod_u32(uint32_t n, FastDivU32 fd, uint32_t& q, uint32_t& r) {
    if (fd.magic != 0u) {
        q = __umulhi(n, fd.magic) >> fd.shift;
        r = n - q * fd.d;
    } else {
        q = n >> fd.shift;
        r = n & (fd.d - 1u);
    }
}

__host__ __forceinline__ int launch_check() {
    cudaError_t err = cudaGetLastError();
    return static_cast<int>(err);
}

/* ---------------------------------------------------------------------------
 * 1. SwiGLU / Model1 SoftSwiGLU Forward & Backward (uint4 vectorized + fast exp2f)
 * --------------------------------------------------------------------------- */
template <bool USE_SOFTCAP>
__device__ __forceinline__ float swiglu_fwd_elem(float g, float u) {
    float sig = fast_sigmoid(g);
    if constexpr (USE_SOFTCAP) {
        constexpr float kGateScale = 0.25f * kNeg2Log2e;
        constexpr float kUpScale   = 0.04f * kNeg2Log2e;
        float gc = 4.0f * fast_tanh_prescaled(g * kGateScale, g);
        float uc = 25.0f * fast_tanh_prescaled(u * kUpScale, u);
        return (gc * sig) * uc;
    } else {
        return (g * sig) * u;
    }
}

template <bool USE_SOFTCAP>
__device__ __forceinline__ void swiglu_bwd_elem(float g, float u, float dy, float& dg, float& du) {
    float sig = fast_sigmoid(g);
    if constexpr (USE_SOFTCAP) {
        constexpr float kGateScale = 0.25f * kNeg2Log2e;
        constexpr float kUpScale   = 0.04f * kNeg2Log2e;
        float dgc, duc;
        float gc = 4.0f * fast_tanh_and_deriv_prescaled(g * kGateScale, g, dgc);
        float uc = 25.0f * fast_tanh_and_deriv_prescaled(u * kUpScale, u, duc);
        float gsig = gc * sig;
        du = dy * gsig * duc;
        dg = dy * uc * (dgc * sig + gsig * (1.0f - sig));
    } else {
        float gsig = g * sig;
        du = dy * gsig;
        dg = dy * u * (sig + gsig * (1.0f - sig));
    }
}

template <bool USE_SOFTCAP>
__global__ void k_swiglu_fwd_vec8(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    uint32_t total_v,
    FastDivU32 ff8_div
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    size_t ff = static_cast<size_t>(ff8_div.d) << 3;
    for (uint32_t i = idx; i < total_v; i += stride) {
        uint32_t row, col8;
        fast_divmod_u32(i, ff8_div, row, col8);
        size_t base = static_cast<size_t>(row) * (2u * ff) + (static_cast<size_t>(col8) << 3);
        BF16x8 g8 = load_bf16x8(gu + base);
        BF16x8 u8 = load_bf16x8(gu + base + ff);
        BF16x8 o8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(g8.p[k]);
            float2 uf = __bfloat1622float2(u8.p[k]);
            float y0 = swiglu_fwd_elem<USE_SOFTCAP>(gf.x, uf.x);
            float y1 = swiglu_fwd_elem<USE_SOFTCAP>(gf.y, uf.y);
            o8.p[k] = __float22bfloat162_rn(make_float2(y0, y1));
        }
        store_bf16x8(out + (static_cast<size_t>(i) << 3), o8);
    }
}

template <bool USE_SOFTCAP>
__global__ void k_swiglu_fwd_vec8_large(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    size_t total_v,
    size_t ff8
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t ff = ff8 << 3;
    for (size_t i = idx; i < total_v; i += stride) {
        size_t row = i / ff8;
        size_t col8 = i - row * ff8;
        size_t base = row * (2u * ff) + (col8 << 3);
        BF16x8 g8 = load_bf16x8(gu + base);
        BF16x8 u8 = load_bf16x8(gu + base + ff);
        BF16x8 o8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(g8.p[k]);
            float2 uf = __bfloat1622float2(u8.p[k]);
            float y0 = swiglu_fwd_elem<USE_SOFTCAP>(gf.x, uf.x);
            float y1 = swiglu_fwd_elem<USE_SOFTCAP>(gf.y, uf.y);
            o8.p[k] = __float22bfloat162_rn(make_float2(y0, y1));
        }
        store_bf16x8(out + (i << 3), o8);
    }
}

template <bool USE_SOFTCAP>
__global__ void k_swiglu_fwd_scalar(
    const __nv_bfloat16* __restrict__ gu,
    __nv_bfloat16* __restrict__ out,
    size_t total,
    size_t ff
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        size_t row = i / ff;
        size_t col = i - row * ff;
        size_t base = row * (2u * ff) + col;
        float g = __bfloat162float(gu[base]);
        float u = __bfloat162float(gu[base + ff]);
        out[i] = __float2bfloat16_rn(swiglu_fwd_elem<USE_SOFTCAP>(g, u));
    }
}

template <bool USE_SOFTCAP>
__global__ void k_swiglu_bwd_vec8(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgu,
    uint32_t total_v,
    FastDivU32 ff8_div
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    size_t ff = static_cast<size_t>(ff8_div.d) << 3;
    for (uint32_t i = idx; i < total_v; i += stride) {
        uint32_t row, col8;
        fast_divmod_u32(i, ff8_div, row, col8);
        size_t base = static_cast<size_t>(row) * (2u * ff) + (static_cast<size_t>(col8) << 3);
        BF16x8 g8  = load_bf16x8(gu + base);
        BF16x8 u8  = load_bf16x8(gu + base + ff);
        BF16x8 dy8 = load_bf16x8(dout + (static_cast<size_t>(i) << 3));
        BF16x8 dg8, du8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf  = __bfloat1622float2(g8.p[k]);
            float2 uf  = __bfloat1622float2(u8.p[k]);
            float2 dyf = __bfloat1622float2(dy8.p[k]);
            float dg0, du0, dg1, du1;
            swiglu_bwd_elem<USE_SOFTCAP>(gf.x, uf.x, dyf.x, dg0, du0);
            swiglu_bwd_elem<USE_SOFTCAP>(gf.y, uf.y, dyf.y, dg1, du1);
            dg8.p[k] = __float22bfloat162_rn(make_float2(dg0, dg1));
            du8.p[k] = __float22bfloat162_rn(make_float2(du0, du1));
        }
        store_bf16x8(dgu + base, dg8);
        store_bf16x8(dgu + base + ff, du8);
    }
}

template <bool USE_SOFTCAP>
__global__ void k_swiglu_bwd_vec8_large(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgu,
    size_t total_v,
    size_t ff8
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t ff = ff8 << 3;
    for (size_t i = idx; i < total_v; i += stride) {
        size_t row = i / ff8;
        size_t col8 = i - row * ff8;
        size_t base = row * (2u * ff) + (col8 << 3);
        BF16x8 g8  = load_bf16x8(gu + base);
        BF16x8 u8  = load_bf16x8(gu + base + ff);
        BF16x8 dy8 = load_bf16x8(dout + (i << 3));
        BF16x8 dg8, du8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf  = __bfloat1622float2(g8.p[k]);
            float2 uf  = __bfloat1622float2(u8.p[k]);
            float2 dyf = __bfloat1622float2(dy8.p[k]);
            float dg0, du0, dg1, du1;
            swiglu_bwd_elem<USE_SOFTCAP>(gf.x, uf.x, dyf.x, dg0, du0);
            swiglu_bwd_elem<USE_SOFTCAP>(gf.y, uf.y, dyf.y, dg1, du1);
            dg8.p[k] = __float22bfloat162_rn(make_float2(dg0, dg1));
            du8.p[k] = __float22bfloat162_rn(make_float2(du0, du1));
        }
        store_bf16x8(dgu + base, dg8);
        store_bf16x8(dgu + base + ff, du8);
    }
}

template <bool USE_SOFTCAP>
__global__ void k_swiglu_bwd_scalar(
    const __nv_bfloat16* __restrict__ gu,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgu,
    size_t total,
    size_t ff
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        size_t row = i / ff;
        size_t col = i - row * ff;
        size_t base = row * (2u * ff) + col;
        float g  = __bfloat162float(gu[base]);
        float u  = __bfloat162float(gu[base + ff]);
        float dy = __bfloat162float(dout[i]);
        float dg, du;
        swiglu_bwd_elem<USE_SOFTCAP>(g, u, dy, dg, du);
        dgu[base] = __float2bfloat16_rn(dg);
        dgu[base + ff] = __float2bfloat16_rn(du);
    }
}

/* ---------------------------------------------------------------------------
 * 2. Fused Add+RMSNorm & Standalone RMSNorm Forward (uint4 + register cached)
 * --------------------------------------------------------------------------- */

/* Zero-smem, zero-barrier warp-per-row persistent kernel for D8 % 32 == 0,
 * e.g. D=512 (VPT=2), D=1024 (VPT=4). Each warp keeps w in registers across rows.
 */
template <int VPT, bool FUSE_ADD>
__global__ void k_rmsnorm_fwd_warp_vec8(
    const __nv_bfloat16* __restrict__ a_or_x,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ rstd_out,
    int BT,
    float eps
) {
    constexpr int D8 = VPT * 32;
    constexpr int D  = D8 * 8;
    constexpr float inv_D = 1.0f / static_cast<float>(D);

    int lane = threadIdx.x & 31;
    int warp_in_blk = threadIdx.x >> 5;
    int warps_per_blk = blockDim.x >> 5;
    int row_start = blockIdx.x * warps_per_blk + warp_in_blk;
    int row_stride = gridDim.x * warps_per_blk;

    BF16x8 w_reg[VPT];
    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        w_reg[v] = load_bf16x8(w + ((lane + v * 32) << 3));
    }

    for (int row = row_start; row < BT; row += row_stride) {
        size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
        BF16x8 x_reg[VPT];
        float sum_sq = 0.0f;

        if constexpr (FUSE_ADD) {
            BF16x8 a_reg[VPT];
            BF16x8 b_reg[VPT];
            #pragma unroll
            for (int v = 0; v < VPT; ++v) {
                int col = (lane + v * 32) << 3;
                a_reg[v] = load_bf16x8(a_or_x + row_off + col);
                b_reg[v] = load_bf16x8(b + row_off + col);
            }
            #pragma unroll
            for (int v = 0; v < VPT; ++v) {
                int col = (lane + v * 32) << 3;
                x_reg[v] = add_bf16x8(a_reg[v], b_reg[v]);
                store_bf16x8(h_out + row_off + col, x_reg[v]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(x_reg[v].p[k]);
                    sum_sq = fmaf(xf.x, xf.x, sum_sq);
                    sum_sq = fmaf(xf.y, xf.y, sum_sq);
                }
            }
        } else {
            #pragma unroll
            for (int v = 0; v < VPT; ++v) {
                int col = (lane + v * 32) << 3;
                x_reg[v] = load_bf16x8(a_or_x + row_off + col);
            }
            #pragma unroll
            for (int v = 0; v < VPT; ++v) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 xf = __bfloat1622float2(x_reg[v].p[k]);
                    sum_sq = fmaf(xf.x, xf.x, sum_sq);
                    sum_sq = fmaf(xf.y, xf.y, sum_sq);
                }
            }
        }

        sum_sq = warp_reduce_sum(sum_sq);
        float rstd = rsqrtf(fmaf(sum_sq, inv_D, eps));
        if (lane == 0) rstd_out[row] = rstd;

        #pragma unroll
        for (int v = 0; v < VPT; ++v) {
            int col = (lane + v * 32) << 3;
            BF16x8 y_reg;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(x_reg[v].p[k]);
                float2 wf = __bfloat1622float2(w_reg[v].p[k]);
                y_reg.p[k] = __float22bfloat162_rn(make_float2(
                    (xf.x * rstd) * wf.x,
                    (xf.y * rstd) * wf.y
                ));
            }
            store_bf16x8(y_out + row_off + col, y_reg);
        }
    }
}

/* Block-per-row register-cached vectorized RMSNorm Forward for arbitrary D8 <= BLOCK_THREADS * VPT */
template <int BLOCK_THREADS, int VPT, bool FUSE_ADD>
__global__ void k_rmsnorm_fwd_blk_vec8(
    const __nv_bfloat16* __restrict__ a_or_x,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ rstd_out,
    int BT,
    int D8,
    float eps
) {
    int row = blockIdx.x;
    if (row >= BT) return;
    int D = D8 << 3;
    float inv_D = 1.0f / static_cast<float>(D);
    size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);

    BF16x8 x_reg[VPT];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        int col8 = threadIdx.x + v * BLOCK_THREADS;
        if (col8 < D8) {
            int col = col8 << 3;
            if constexpr (FUSE_ADD) {
                BF16x8 av = load_bf16x8(a_or_x + row_off + col);
                BF16x8 bv = load_bf16x8(b + row_off + col);
                x_reg[v] = add_bf16x8(av, bv);
                store_bf16x8(h_out + row_off + col, x_reg[v]);
            } else {
                x_reg[v] = load_bf16x8(a_or_x + row_off + col);
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(x_reg[v].p[k]);
                sum_sq = fmaf(xf.x, xf.x, sum_sq);
                sum_sq = fmaf(xf.y, xf.y, sum_sq);
            }
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[BLOCK_THREADS / 32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (BLOCK_THREADS / 32)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(fmaf(v, inv_D, eps));
    }
    __syncthreads();
    float rstd = smem[0];
    if (threadIdx.x == 0) rstd_out[row] = rstd;

    #pragma unroll
    for (int v = 0; v < VPT; ++v) {
        int col8 = threadIdx.x + v * BLOCK_THREADS;
        if (col8 < D8) {
            int col = col8 << 3;
            BF16x8 wv = load_bf16x8(w + col);
            BF16x8 yv;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf = __bfloat1622float2(x_reg[v].p[k]);
                float2 wf = __bfloat1622float2(wv.p[k]);
                yv.p[k] = __float22bfloat162_rn(make_float2(
                    (xf.x * rstd) * wf.x,
                    (xf.y * rstd) * wf.y
                ));
            }
            store_bf16x8(y_out + row_off + col, yv);
        }
    }
}

/* Vectorized 2-pass fallback for very large aligned D > 16384 */
template <bool FUSE_ADD>
__global__ void k_rmsnorm_fwd_large_vec8(
    const __nv_bfloat16* __restrict__ a_or_x,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ rstd_out,
    int BT,
    int D8,
    float eps
) {
    int row = blockIdx.x;
    if (row >= BT) return;
    int D = D8 << 3;
    float inv_D = 1.0f / static_cast<float>(D);
    size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    const __nv_bfloat16* src = FUSE_ADD ? h_out : a_or_x;

    float sum_sq = 0.0f;
    for (int col8 = threadIdx.x; col8 < D8; col8 += blockDim.x) {
        int col = col8 << 3;
        BF16x8 xv;
        if constexpr (FUSE_ADD) {
            xv = add_bf16x8(load_bf16x8(a_or_x + row_off + col), load_bf16x8(b + row_off + col));
            store_bf16x8(h_out + row_off + col, xv);
        } else {
            xv = load_bf16x8(a_or_x + row_off + col);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xv.p[k]);
            sum_sq = fmaf(xf.x, xf.x, sum_sq);
            sum_sq = fmaf(xf.y, xf.y, sum_sq);
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(fmaf(v, inv_D, eps));
    }
    __syncthreads();
    float rstd = smem[0];
    if (threadIdx.x == 0) rstd_out[row] = rstd;

    for (int col8 = threadIdx.x; col8 < D8; col8 += blockDim.x) {
        int col = col8 << 3;
        BF16x8 xv = load_bf16x8(src + row_off + col);
        BF16x8 wv = load_bf16x8(w + col);
        BF16x8 yv;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xv.p[k]);
            float2 wf = __bfloat1622float2(wv.p[k]);
            yv.p[k] = __float22bfloat162_rn(make_float2(
                (xf.x * rstd) * wf.x,
                (xf.y * rstd) * wf.y
            ));
        }
        store_bf16x8(y_out + row_off + col, yv);
    }
}

/* Scalar fallback for unaligned or D % 8 != 0 */
template <bool FUSE_ADD>
__global__ void k_rmsnorm_fwd_scalar(
    const __nv_bfloat16* __restrict__ a_or_x,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ y_out,
    float* __restrict__ rstd_out,
    int BT,
    int D,
    float eps
) {
    int row = blockIdx.x;
    if (row >= BT) return;
    size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
    const __nv_bfloat16* src = FUSE_ADD ? h_out : a_or_x;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v;
        if constexpr (FUSE_ADD) {
            __nv_bfloat16 hb = __float2bfloat16_rn(
                __bfloat162float(a_or_x[row_off + d]) + __bfloat162float(b[row_off + d])
            );
            h_out[row_off + d] = hb;
            v = __bfloat162float(hb);
        } else {
            v = __bfloat162float(a_or_x[row_off + d]);
        }
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float rstd = smem[0];
    if (threadIdx.x == 0) rstd_out[row] = rstd;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[row_off + d]) * rstd * __bfloat162float(w[d]);
        y_out[row_off + d] = __float2bfloat16_rn(v);
    }
}

/* ---------------------------------------------------------------------------
 * 3. Persistent Low-Contention RMSNorm Backward (optional fused dx += g)
 *    grid <= 264 CTAs, 256 threads/CTA, dynamic smem = D * sizeof(float)
 *    EXACTLY ONE atomicAdd per element per CTA at kernel exit!
 * --------------------------------------------------------------------------- */

/* Specialized fast path for D = 1024 (D8 = 128):
 * Two 128-thread half-CTAs per block process 2 rows concurrently per iteration;
 * each thread owns 1 uint4 (8 BF16) and accumulates dw_reg[8] purely in registers!
 * At exit, reduces the 2 halves through dynamic smem (1024 * 4B = 4 KB) and issues
 * 1 coalesced atomicAdd per element per CTA (264 atomics instead of 16,384).
 */
template <bool ADD_DX>
__global__ void k_rmsnorm_bwd_d1024_persistent(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ rstd_buf,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    int BT
) {
    constexpr int D = 1024;
    constexpr float inv_D = 1.0f / static_cast<float>(D);

    extern __shared__ float dw_smem[]; /* D floats = 4 KB */
    __shared__ float dot_smem[2][4];

    int half = threadIdx.x >> 7;      /* 0 or 1 */
    int tid_h = threadIdx.x & 127;    /* 0..127 -> col8 */
    int warp_h = tid_h >> 5;          /* 0..3 */
    int lane = tid_h & 31;            /* 0..31 */
    int col = tid_h << 3;

    /* Cache weight w in registers (loaded once per CTA) */
    BF16x8 w_reg = load_bf16x8(w + col);
    float wf[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 p = __bfloat1622float2(w_reg.p[k]);
        wf[2 * k]     = p.x;
        wf[2 * k + 1] = p.y;
    }

    float dw_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) dw_reg[i] = 0.0f;

    int row_start = blockIdx.x * 2 + half;
    int row_stride = gridDim.x * 2;
    /* Named barriers (1 for half=0, 2 for half=1) let both halves run decoupled across rows */
    int bar_id = half + 1;

    for (int row = row_start; row < BT; row += row_stride) {
        size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D) + static_cast<size_t>(col);
        BF16x8 x_reg  = load_bf16x8(x + row_off);
        BF16x8 dy_reg = load_bf16x8(dy + row_off);
        [[maybe_unused]] BF16x8 prev_reg;
        if constexpr (ADD_DX) {
            prev_reg = load_bf16x8(dx + row_off);
        }
        float rstd = rstd_buf[row];

        float xn[8];
        float dyw[8];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf  = __bfloat1622float2(x_reg.p[k]);
            float2 dyf = __bfloat1622float2(dy_reg.p[k]);
            int i0 = 2 * k;
            int i1 = 2 * k + 1;
            xn[i0]  = xf.x * rstd;
            xn[i1]  = xf.y * rstd;
            dyw[i0] = dyf.x * wf[i0];
            dyw[i1] = dyf.y * wf[i1];
            dw_reg[i0] = fmaf(dyf.x, xn[i0], dw_reg[i0]);
            dw_reg[i1] = fmaf(dyf.y, xn[i1], dw_reg[i1]);
            dot = fmaf(dyw[i0], xn[i0], dot);
            dot = fmaf(dyw[i1], xn[i1], dot);
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0) dot_smem[half][warp_h] = dot;
        asm volatile("bar.sync %0, 128;" : : "r"(bar_id) : "memory");
        float bdot = dot_smem[half][0] + dot_smem[half][1] + dot_smem[half][2] + dot_smem[half][3];
        float mean_dot = bdot * inv_D;
        asm volatile("bar.sync %0, 128;" : : "r"(bar_id) : "memory");

        BF16x8 out_reg;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i0 = 2 * k;
            int i1 = 2 * k + 1;
            float g0 = fmaf(-xn[i0], mean_dot, dyw[i0]) * rstd;
            float g1 = fmaf(-xn[i1], mean_dot, dyw[i1]) * rstd;
            if constexpr (ADD_DX) {
                float2 pf = __bfloat1622float2(prev_reg.p[k]);
                g0 += pf.x;
                g1 += pf.y;
            }
            out_reg.p[k] = __float22bfloat162_rn(make_float2(g0, g1));
        }
        store_bf16x8(dx + row_off, out_reg);
    }

    /* Merge half-CTA register accumulators via dynamic smem, then 1 coalesced atomicAdd/elem/CTA */
    if (half == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dw_smem[col + i] = dw_reg[i];
        }
    }
    __syncthreads();
    if (half == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dw_smem[col + i] += dw_reg[i];
        }
    }
    __syncthreads();
    #pragma unroll
    for (int d = threadIdx.x; d < D; d += 256) {
        atomicAdd(&dw_f32[d], dw_smem[d]);
    }
}

/* Specialized fast path for D = 2048 (D8 = 256): 1 uint4 per thread, pure register dw_reg */
template <bool ADD_DX>
__global__ void k_rmsnorm_bwd_d2048_persistent(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ rstd_buf,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    int BT
) {
    constexpr int D = 2048;
    constexpr float inv_D = 1.0f / static_cast<float>(D);

    extern __shared__ float dw_smem[]; /* D floats = 8 KB */
    __shared__ float dot_smem[8];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = threadIdx.x << 3;

    BF16x8 w_reg = load_bf16x8(w + col);
    float wf[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 p = __bfloat1622float2(w_reg.p[k]);
        wf[2 * k]     = p.x;
        wf[2 * k + 1] = p.y;
    }

    float dw_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) dw_reg[i] = 0.0f;

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D) + static_cast<size_t>(col);
        BF16x8 x_reg  = load_bf16x8(x + row_off);
        BF16x8 dy_reg = load_bf16x8(dy + row_off);
        [[maybe_unused]] BF16x8 prev_reg;
        if constexpr (ADD_DX) {
            prev_reg = load_bf16x8(dx + row_off);
        }
        float rstd = rstd_buf[row];

        float xn[8];
        float dyw[8];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf  = __bfloat1622float2(x_reg.p[k]);
            float2 dyf = __bfloat1622float2(dy_reg.p[k]);
            int i0 = 2 * k;
            int i1 = 2 * k + 1;
            xn[i0]  = xf.x * rstd;
            xn[i1]  = xf.y * rstd;
            dyw[i0] = dyf.x * wf[i0];
            dyw[i1] = dyf.y * wf[i1];
            dw_reg[i0] = fmaf(dyf.x, xn[i0], dw_reg[i0]);
            dw_reg[i1] = fmaf(dyf.y, xn[i1], dw_reg[i1]);
            dot = fmaf(dyw[i0], xn[i0], dot);
            dot = fmaf(dyw[i1], xn[i1], dot);
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0) dot_smem[warp] = dot;
        __syncthreads();
        float bdot = (dot_smem[0] + dot_smem[1]) + (dot_smem[2] + dot_smem[3]) +
                     (dot_smem[4] + dot_smem[5]) + (dot_smem[6] + dot_smem[7]);
        float mean_dot = bdot * inv_D;
        __syncthreads();

        BF16x8 out_reg;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i0 = 2 * k;
            int i1 = 2 * k + 1;
            float g0 = fmaf(-xn[i0], mean_dot, dyw[i0]) * rstd;
            float g1 = fmaf(-xn[i1], mean_dot, dyw[i1]) * rstd;
            if constexpr (ADD_DX) {
                float2 pf = __bfloat1622float2(prev_reg.p[k]);
                g0 += pf.x;
                g1 += pf.y;
            }
            out_reg.p[k] = __float22bfloat162_rn(make_float2(g0, g1));
        }
        store_bf16x8(dx + row_off, out_reg);
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dw_smem[col + i] = dw_reg[i];
    }
    __syncthreads();
    #pragma unroll
    for (int d = threadIdx.x; d < D; d += 256) {
        atomicAdd(&dw_f32[d], dw_smem[d]);
    }
}

/* General persistent uint4 RMSNorm Backward using dynamic shared memory dw_smem[D]
 * Works for any D % 8 == 0 and D <= 12288 (48 KB smem).
 */
template <bool ADD_DX>
__global__ void k_rmsnorm_bwd_smem_vec8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ rstd_buf,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    int BT,
    int D8
) {
    int D = D8 << 3;
    float inv_D = 1.0f / static_cast<float>(D);

    extern __shared__ float dw_smem[]; /* D floats */
    __shared__ float dot_smem[8];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dw_smem[d] = 0.0f;
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
        float rstd = rstd_buf[row];

        float dot = 0.0f;
        for (int col8 = threadIdx.x; col8 < D8; col8 += blockDim.x) {
            int col = col8 << 3;
            BF16x8 xv  = load_bf16x8(x + row_off + col);
            BF16x8 wv  = load_bf16x8(w + col);
            BF16x8 dyv = load_bf16x8(dy + row_off + col);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf  = __bfloat1622float2(xv.p[k]);
                float2 wf  = __bfloat1622float2(wv.p[k]);
                float2 dyf = __bfloat1622float2(dyv.p[k]);
                dot = fmaf(dyf.x * wf.x, xf.x * rstd, dot);
                dot = fmaf(dyf.y * wf.y, xf.y * rstd, dot);
            }
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0) dot_smem[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < (blockDim.x >> 5)) ? dot_smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) dot_smem[0] = v * inv_D;
        }
        __syncthreads();
        float mean_dot = dot_smem[0];
        __syncthreads();

        for (int col8 = threadIdx.x; col8 < D8; col8 += blockDim.x) {
            int col = col8 << 3;
            BF16x8 xv  = load_bf16x8(x + row_off + col);
            BF16x8 wv  = load_bf16x8(w + col);
            BF16x8 dyv = load_bf16x8(dy + row_off + col);
            [[maybe_unused]] BF16x8 prev;
            if constexpr (ADD_DX) {
                prev = load_bf16x8(dx + row_off + col);
            }
            BF16x8 outv;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xf  = __bfloat1622float2(xv.p[k]);
                float2 wf  = __bfloat1622float2(wv.p[k]);
                float2 dyf = __bfloat1622float2(dyv.p[k]);
                float xn0 = xf.x * rstd;
                float xn1 = xf.y * rstd;
                float g0 = fmaf(-xn0, mean_dot, dyf.x * wf.x) * rstd;
                float g1 = fmaf(-xn1, mean_dot, dyf.y * wf.y) * rstd;
                if constexpr (ADD_DX) {
                    float2 pf = __bfloat1622float2(prev.p[k]);
                    g0 += pf.x;
                    g1 += pf.y;
                }
                outv.p[k] = __float22bfloat162_rn(make_float2(g0, g1));
                dw_smem[col + 2 * k]     = fmaf(dyf.x, xn0, dw_smem[col + 2 * k]);
                dw_smem[col + 2 * k + 1] = fmaf(dyf.y, xn1, dw_smem[col + 2 * k + 1]);
            }
            store_bf16x8(dx + row_off + col, outv);
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        atomicAdd(&dw_f32[d], dw_smem[d]);
    }
}

/* Scalar / oversized-D persistent fallback (still uses smem when D <= 12288) */
template <bool ADD_DX, bool USE_SMEM>
__global__ void k_rmsnorm_bwd_scalar_persistent(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ rstd_buf,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    int BT,
    int D
) {
    extern __shared__ float dw_smem[];
    __shared__ float dot_smem[32];

    if constexpr (USE_SMEM) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dw_smem[d] = 0.0f;
        }
        __syncthreads();
    }

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float inv_D = 1.0f / static_cast<float>(D);

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(D);
        float rstd = rstd_buf[row];

        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float xv  = __bfloat162float(x[row_off + d]);
            float wv  = __bfloat162float(w[d]);
            float dyv = __bfloat162float(dy[row_off + d]);
            dot = fmaf(dyv * wv, xv * rstd, dot);
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0) dot_smem[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < (blockDim.x >> 5)) ? dot_smem[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) dot_smem[0] = v * inv_D;
        }
        __syncthreads();
        float mean_dot = dot_smem[0];
        __syncthreads();

        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float xv  = __bfloat162float(x[row_off + d]);
            float wv  = __bfloat162float(w[d]);
            float dyv = __bfloat162float(dy[row_off + d]);
            float xn = xv * rstd;
            float g = fmaf(-xn, mean_dot, dyv * wv) * rstd;
            if constexpr (ADD_DX) {
                g += __bfloat162float(dx[row_off + d]);
            }
            dx[row_off + d] = __float2bfloat16_rn(g);
            if constexpr (USE_SMEM) {
                dw_smem[d] = fmaf(dyv, xn, dw_smem[d]);
            } else {
                atomicAdd(&dw_f32[d], dyv * xn);
            }
        }
    }

    if constexpr (USE_SMEM) {
        __syncthreads();
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            atomicAdd(&dw_f32[d], dw_smem[d]);
        }
    }
}

/* ---------------------------------------------------------------------------
 * 4. Fused Online-Softmax Cross-Entropy + Softcap + In-Place dLogits
 *    uint4 vectorized, fast exp2f softcap/softmax, persistent CTAs so active
 *    rows stay hot in L2 between Pass 1 & Pass 2 + 1 atomicAdd per CTA!
 * --------------------------------------------------------------------------- */
template <bool USE_SOFTCAP>
__global__ void k_fused_ce_fwd_bwd_vec8(
    __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    float* __restrict__ loss_accum,
    int BT,
    int V8,
    float inv_sc_neg2log2e,
    float sc_log2e,
    float inv_bt,
    float log2_inv_bt
) {
    int V = V8 << 3;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    __shared__ float s_m[32];
    __shared__ float s_s[32];

    float cta_thread_loss = 0.0f;

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(V);
        uint32_t tgt = targets[row];
        int tgt_vec  = (tgt < static_cast<uint32_t>(V)) ? static_cast<int>(tgt >> 3) : -1;
        int tgt_lane = static_cast<int>(tgt & 7u);

        /* Pass 1: vectorized online (max_log2, sum_exp2) with 1 rescale per 8 elements */
        float m_local = -1e30f;
        float s_local = 0.0f;
        for (int v8 = threadIdx.x; v8 < V8; v8 += blockDim.x) {
            BF16x8 raw8 = load_bf16x8(row_ptr + (static_cast<size_t>(v8) << 3));
            float x[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 rf = __bfloat1622float2(raw8.p[k]);
                if constexpr (USE_SOFTCAP) {
                    x[2 * k]     = sc_log2e * fast_tanh_prescaled(rf.x * inv_sc_neg2log2e, rf.x);
                    x[2 * k + 1] = sc_log2e * fast_tanh_prescaled(rf.y * inv_sc_neg2log2e, rf.y);
                } else {
                    x[2 * k]     = rf.x * kLog2e;
                    x[2 * k + 1] = rf.y * kLog2e;
                }
            }
            float m_vec = fmaxf(
                fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])),
                fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))
            );
            float m_new = fmaxf(m_local, m_vec);
            s_local *= fast_exp2(m_local - m_new);
            m_local = m_new;
            float sum_vec = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum_vec += fast_exp2(x[i] - m_local);
            }
            s_local += sum_vec;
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
                s_s[0] = bm + log2f(fmaxf(bs, 1e-12f)); /* lse_log2 */
            }
        }
        __syncthreads();

        float lse_log2 = s_s[0];
        float p_shift = log2_inv_bt - lse_log2; /* exp2(x_log2 + p_shift) = p * inv_bt */

        /* Pass 2: streaming overwrite logits with dLogits in-place + accumulate loss */
        for (int v8 = threadIdx.x; v8 < V8; v8 += blockDim.x) {
            size_t off = static_cast<size_t>(v8) << 3;
            BF16x8 raw8 = load_bf16x8(row_ptr + off);
            bool has_tgt = (v8 == tgt_vec);
            BF16x8 out8;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 rf = __bfloat1622float2(raw8.p[k]);
                float x0, x1, dcap0, dcap1;
                if constexpr (USE_SOFTCAP) {
                    x0 = sc_log2e * fast_tanh_and_deriv_prescaled(rf.x * inv_sc_neg2log2e, rf.x, dcap0);
                    x1 = sc_log2e * fast_tanh_and_deriv_prescaled(rf.y * inv_sc_neg2log2e, rf.y, dcap1);
                } else {
                    x0 = rf.x * kLog2e;
                    x1 = rf.y * kLog2e;
                    dcap0 = 1.0f;
                    dcap1 = 1.0f;
                }
                float p0 = fast_exp2(x0 + p_shift);
                float p1 = fast_exp2(x1 + p_shift);
                if (has_tgt) {
                    if (2 * k == tgt_lane) {
                        cta_thread_loss += (lse_log2 - x0) * (kLn2 * inv_bt);
                        p0 -= inv_bt;
                    } else if (2 * k + 1 == tgt_lane) {
                        cta_thread_loss += (lse_log2 - x1) * (kLn2 * inv_bt);
                        p1 -= inv_bt;
                    }
                }
                out8.p[k] = __float22bfloat162_rn(make_float2(p0 * dcap0, p1 * dcap1));
            }
            store_bf16x8_cs(row_ptr + off, out8);
        }
        __syncthreads();
    }

    cta_thread_loss = warp_reduce_sum(cta_thread_loss);
    if (lane == 0) s_s[warp] = cta_thread_loss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_s[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(loss_accum, v);
    }
}

template <bool USE_SOFTCAP>
__global__ void k_fused_ce_fwd_bwd_scalar(
    __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    float* __restrict__ loss_accum,
    int BT,
    int V,
    float inv_sc_neg2log2e,
    float sc_log2e,
    float inv_bt,
    float log2_inv_bt
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    __shared__ float s_m[32];
    __shared__ float s_s[32];

    float cta_thread_loss = 0.0f;

    for (int row = blockIdx.x; row < BT; row += gridDim.x) {
        __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(V);
        uint32_t tgt = targets[row];

        float m_local = -1e30f;
        float s_local = 0.0f;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float raw = __bfloat162float(row_ptr[v]);
            float x;
            if constexpr (USE_SOFTCAP) {
                x = sc_log2e * fast_tanh_prescaled(raw * inv_sc_neg2log2e, raw);
            } else {
                x = raw * kLog2e;
            }
            float m_new = fmaxf(m_local, x);
            s_local = s_local * fast_exp2(m_local - m_new) + fast_exp2(x - m_new);
            m_local = m_new;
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
                s_s[0] = bm + log2f(fmaxf(bs, 1e-12f));
            }
        }
        __syncthreads();

        float lse_log2 = s_s[0];
        float p_shift = log2_inv_bt - lse_log2;

        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float raw = __bfloat162float(row_ptr[v]);
            float x, dcap;
            if constexpr (USE_SOFTCAP) {
                x = sc_log2e * fast_tanh_and_deriv_prescaled(raw * inv_sc_neg2log2e, raw, dcap);
            } else {
                x = raw * kLog2e;
                dcap = 1.0f;
            }
            float p = fast_exp2(x + p_shift);
            if (static_cast<uint32_t>(v) == tgt) {
                cta_thread_loss += (lse_log2 - x) * (kLn2 * inv_bt);
                p -= inv_bt;
            }
            row_ptr[v] = __float2bfloat16_rn(p * dcap);
        }
        __syncthreads();
    }

    cta_thread_loss = warp_reduce_sum(cta_thread_loss);
    if (lane == 0) s_s[warp] = cta_thread_loss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_s[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(loss_accum, v);
    }
}

/* ---------------------------------------------------------------------------
 * 5. Vectorized 128-bit Residual Add (aliasing safe)
 * --------------------------------------------------------------------------- */
__global__ void k_add_bf16_vec8(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* y,
    size_t n
) {
    size_t n8 = n >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n8; i += stride) {
        size_t off = i << 3;
        BF16x8 av = load_bf16x8(a + off);
        BF16x8 bv = load_bf16x8(b + off);
        store_bf16x8(y + off, add_bf16x8(av, bv));
    }
    size_t tail_start = n8 << 3;
    for (size_t t = tail_start + idx; t < n; t += stride) {
        y[t] = __float2bfloat16_rn(__bfloat162float(a[t]) + __bfloat162float(b[t]));
    }
}

__global__ void k_add_bf16_scalar(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* y,
    size_t n
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        y[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

/* ---------------------------------------------------------------------------
 * 6. Vectorized 128-bit Stochastic-BF16 Cautious AdamW
 * --------------------------------------------------------------------------- */
__device__ __forceinline__ void adamw_elem_update(
    float wv, float gv, float mv, float vv,
    float cscale, float lr, float beta1, float beta2,
    float one_m_b1, float one_m_b2, float inv_bc1, float inv_bc2,
    float eps, float wd, uint32_t rand_u32,
    uint16_t& w_out_u16, float& m_out, float& v_out
) {
    float g_scaled = gv * cscale;
    float m_new = fmaf(beta1, mv, one_m_b1 * g_scaled);
    float v_new = fmaf(beta2, vv, one_m_b2 * (g_scaled * g_scaled));
    float m_hat = m_new * inv_bc1;
    float v_hat = v_new * inv_bc2;
    float upd = m_hat / (sqrtf(fmaxf(v_hat, 0.0f)) + eps);
    float wd_mask = (upd * wv > 0.0f) ? 1.0f : 0.0f;
    float w_new = wv - lr * fmaf(wd * wd_mask, wv, upd);
    w_out_u16 = fp32_to_bf16_sr_u16(w_new, rand_u32);
    m_out = m_new;
    v_out = v_new;
}

__global__ void k_stochastic_bf16_adamw_vec8(
    __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ m,
    __nv_bfloat16* __restrict__ v,
    const float* __restrict__ clip_scale_dev,
    const uint32_t* __restrict__ step_counter_dev,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    uint32_t param_salt
) {
    float cscale = clip_scale_dev ? *clip_scale_dev : 1.0f;
    uint32_t step_idx = step_counter_dev ? (*step_counter_dev) : 1u;
    if (step_idx == 0u) step_idx = 1u;
    float inv_bc1 = 1.0f / fmaxf(1.0f - powf(beta1, static_cast<float>(step_idx)), 1e-6f);
    float inv_bc2 = 1.0f / fmaxf(1.0f - powf(beta2, static_cast<float>(step_idx)), 1e-6f);
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    uint32_t seed_base = step_idx * 0x9e3779b1u ^ param_salt;

    size_t n8 = n >> 3;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t i8 = idx; i8 < n8; i8 += stride) {
        size_t base = i8 << 3;
        BF16x8 w8 = load_bf16x8(w + base);
        BF16x8 g8 = load_bf16x8(g + base);
        BF16x8 m8 = load_bf16x8(m + base);
        BF16x8 v8 = load_bf16x8(v + base);
        BF16x8 wo, mo, vo;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(w8.p[k]);
            float2 gf = __bfloat1622float2(g8.p[k]);
            float2 mf = __bfloat1622float2(m8.p[k]);
            float2 vf = __bfloat1622float2(v8.p[k]);
            uint32_t r0 = philox_hash(static_cast<uint32_t>(base + 2u * k), seed_base);
            uint32_t r1 = philox_hash(static_cast<uint32_t>(base + 2u * k + 1u), seed_base);
            uint16_t wu0, wu1;
            float mn0, vn0, mn1, vn1;
            adamw_elem_update(wf.x, gf.x, mf.x, vf.x, cscale, lr, beta1, beta2,
                              one_m_b1, one_m_b2, inv_bc1, inv_bc2, eps, wd, r0, wu0, mn0, vn0);
            adamw_elem_update(wf.y, gf.y, mf.y, vf.y, cscale, lr, beta1, beta2,
                              one_m_b1, one_m_b2, inv_bc1, inv_bc2, eps, wd, r1, wu1, mn1, vn1);
            wo.p[k] = pack_bf16x2_u16(wu0, wu1);
            mo.p[k] = __float22bfloat162_rn(make_float2(mn0, mn1));
            vo.p[k] = __float22bfloat162_rn(make_float2(vn0, vn1));
        }
        store_bf16x8(w + base, wo);
        store_bf16x8(m + base, mo);
        store_bf16x8(v + base, vo);
    }

    size_t tail_start = n8 << 3;
    for (size_t i = tail_start + idx; i < n; i += stride) {
        uint32_t r = philox_hash(static_cast<uint32_t>(i), seed_base);
        uint16_t wu;
        float mn, vn;
        adamw_elem_update(__bfloat162float(w[i]), __bfloat162float(g[i]),
                          __bfloat162float(m[i]), __bfloat162float(v[i]),
                          cscale, lr, beta1, beta2, one_m_b1, one_m_b2,
                          inv_bc1, inv_bc2, eps, wd, r, wu, mn, vn);
        std::memcpy(&w[i], &wu, sizeof(wu));
        m[i] = __float2bfloat16_rn(mn);
        v[i] = __float2bfloat16_rn(vn);
    }
}

__global__ void k_stochastic_bf16_adamw_scalar(
    __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ m,
    __nv_bfloat16* __restrict__ v,
    const float* __restrict__ clip_scale_dev,
    const uint32_t* __restrict__ step_counter_dev,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    uint32_t param_salt
) {
    float cscale = clip_scale_dev ? *clip_scale_dev : 1.0f;
    uint32_t step_idx = step_counter_dev ? (*step_counter_dev) : 1u;
    if (step_idx == 0u) step_idx = 1u;
    float inv_bc1 = 1.0f / fmaxf(1.0f - powf(beta1, static_cast<float>(step_idx)), 1e-6f);
    float inv_bc2 = 1.0f / fmaxf(1.0f - powf(beta2, static_cast<float>(step_idx)), 1e-6f);
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    uint32_t seed_base = step_idx * 0x9e3779b1u ^ param_salt;

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t r = philox_hash(static_cast<uint32_t>(i), seed_base);
        float mn, vn;
        uint16_t wu;
        adamw_elem_update(__bfloat162float(w[i]), __bfloat162float(g[i]),
                          __bfloat162float(m[i]), __bfloat162float(v[i]),
                          cscale, lr, beta1, beta2, one_m_b1, one_m_b2,
                          inv_bc1, inv_bc2, eps, wd, r, wu, mn, vn);
        std::memcpy(&w[i], &wu, sizeof(wu));
        m[i] = __float2bfloat16_rn(mn);
        v[i] = __float2bfloat16_rn(vn);
    }
}

/* Dispatch helper for RMSNorm Forward & Fused Add+RMSNorm Forward */
template <bool FUSE_ADD>
int dispatch_rmsnorm_fwd(
    cudaStream_t s,
    const void* a_or_x,
    const void* b,
    const void* w,
    void* h_out,
    void* y_out,
    float* rstd,
    int BT,
    int D,
    float eps
) {
    if (BT < 0 || D <= 0) return -1;
    if (BT == 0) return 0;
    if (!a_or_x || !w || !y_out || !rstd) return -2;
    if constexpr (FUSE_ADD) {
        if (!b || !h_out) return -2;
    }

    const __nv_bfloat16* p_ax = static_cast<const __nv_bfloat16*>(a_or_x);
    const __nv_bfloat16* p_b  = static_cast<const __nv_bfloat16*>(b);
    const __nv_bfloat16* p_w  = static_cast<const __nv_bfloat16*>(w);
    __nv_bfloat16* p_h        = static_cast<__nv_bfloat16*>(h_out);
    __nv_bfloat16* p_y        = static_cast<__nv_bfloat16*>(y_out);

    bool vec_ok = ((D & 7) == 0) && is_aligned16(a_or_x) && is_aligned16(w) && is_aligned16(y_out);
    if constexpr (FUSE_ADD) {
        vec_ok = vec_ok && is_aligned16(b) && is_aligned16(h_out);
    }

    if (vec_ok) {
        int D8 = D >> 3;
        if (D == 1024) {
            constexpr int WARPS_PER_BLK = 4;
            int blocks = (BT + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
            if (blocks > 4096) blocks = 4096;
            k_rmsnorm_fwd_warp_vec8<4, FUSE_ADD><<<blocks, WARPS_PER_BLK * 32, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, eps
            );
        } else if (D == 512) {
            constexpr int WARPS_PER_BLK = 4;
            int blocks = (BT + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
            if (blocks > 4096) blocks = 4096;
            k_rmsnorm_fwd_warp_vec8<2, FUSE_ADD><<<blocks, WARPS_PER_BLK * 32, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, eps
            );
        } else if (D == 256) {
            constexpr int WARPS_PER_BLK = 4;
            int blocks = (BT + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
            if (blocks > 4096) blocks = 4096;
            k_rmsnorm_fwd_warp_vec8<1, FUSE_ADD><<<blocks, WARPS_PER_BLK * 32, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, eps
            );
        } else if (D8 <= 64) {
            k_rmsnorm_fwd_blk_vec8<64, 1, FUSE_ADD><<<BT, 64, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, D8, eps
            );
        } else if (D8 <= 128) {
            k_rmsnorm_fwd_blk_vec8<128, 1, FUSE_ADD><<<BT, 128, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, D8, eps
            );
        } else if (D8 <= 256) {
            k_rmsnorm_fwd_blk_vec8<256, 1, FUSE_ADD><<<BT, 256, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, D8, eps
            );
        } else if (D8 <= 512) {
            k_rmsnorm_fwd_blk_vec8<256, 2, FUSE_ADD><<<BT, 256, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, D8, eps
            );
        } else if (D8 <= 1024) {
            k_rmsnorm_fwd_blk_vec8<256, 4, FUSE_ADD><<<BT, 256, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, D8, eps
            );
        } else if (D8 <= 2048) {
            k_rmsnorm_fwd_blk_vec8<256, 8, FUSE_ADD><<<BT, 256, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, D8, eps
            );
        } else {
            k_rmsnorm_fwd_large_vec8<FUSE_ADD><<<BT, 256, 0, s>>>(
                p_ax, p_b, p_w, p_h, p_y, rstd, BT, D8, eps
            );
        }
    } else {
        int threads = D >= 1024 ? 256 : 128;
        k_rmsnorm_fwd_scalar<FUSE_ADD><<<BT, threads, 0, s>>>(
            p_ax, p_b, p_w, p_h, p_y, rstd, BT, D, eps
        );
    }
    return launch_check();
}

/* Dispatch helper for persistent low-contention RMSNorm Backward */
template <bool ADD_DX>
int dispatch_rmsnorm_bwd(
    cudaStream_t s,
    const void* x,
    const void* w,
    const float* rstd,
    const void* dy,
    void* dx,
    float* dw_f32,
    int BT,
    int D
) {
    if (BT < 0 || D <= 0) return -1;
    if (BT == 0) return 0;
    if (!x || !w || !rstd || !dy || !dx || !dw_f32) return -2;

    const __nv_bfloat16* p_x  = static_cast<const __nv_bfloat16*>(x);
    const __nv_bfloat16* p_w  = static_cast<const __nv_bfloat16*>(w);
    const __nv_bfloat16* p_dy = static_cast<const __nv_bfloat16*>(dy);
    __nv_bfloat16* p_dx       = static_cast<__nv_bfloat16*>(dx);

    bool vec_ok = ((D & 7) == 0) &&
                  is_aligned16(x) && is_aligned16(w) &&
                  is_aligned16(dy) && is_aligned16(dx);

    int grid = (BT < kMaxPersistentBlocks) ? BT : kMaxPersistentBlocks;

    if (vec_ok && D == 1024) {
        size_t smem = static_cast<size_t>(D) * sizeof(float);
        int g = ((BT + 1) / 2 < kMaxPersistentBlocks) ? (BT + 1) / 2 : kMaxPersistentBlocks;
        k_rmsnorm_bwd_d1024_persistent<ADD_DX><<<g, 256, smem, s>>>(
            p_x, p_w, rstd, p_dy, p_dx, dw_f32, BT
        );
    } else if (vec_ok && D == 2048) {
        size_t smem = static_cast<size_t>(D) * sizeof(float);
        k_rmsnorm_bwd_d2048_persistent<ADD_DX><<<grid, 256, smem, s>>>(
            p_x, p_w, rstd, p_dy, p_dx, dw_f32, BT
        );
    } else if (vec_ok && D <= kMaxSmemF32Elems) {
        size_t smem = static_cast<size_t>(D) * sizeof(float);
        k_rmsnorm_bwd_smem_vec8<ADD_DX><<<grid, 256, smem, s>>>(
            p_x, p_w, rstd, p_dy, p_dx, dw_f32, BT, D >> 3
        );
    } else if (D <= kMaxSmemF32Elems) {
        size_t smem = static_cast<size_t>(D) * sizeof(float);
        k_rmsnorm_bwd_scalar_persistent<ADD_DX, true><<<grid, 256, smem, s>>>(
            p_x, p_w, rstd, p_dy, p_dx, dw_f32, BT, D
        );
    } else {
        k_rmsnorm_bwd_scalar_persistent<ADD_DX, false><<<grid, 256, 0, s>>>(
            p_x, p_w, rstd, p_dy, p_dx, dw_f32, BT, D
        );
    }
    return launch_check();
}

} /* namespace */

/* ===========================================================================
 * Public C-ABI Entry Points
 * =========================================================================== */

extern "C" int osai_swiglu_fwd_fast(
    void* stream, const void* gu, void* out, int BT, int FF, int use_softcap
) {
    if (BT < 0 || FF <= 0) return -1;
    if (BT == 0) return 0;
    if (!gu || !out) return -2;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* p_gu = static_cast<const __nv_bfloat16*>(gu);
    __nv_bfloat16* p_out      = static_cast<__nv_bfloat16*>(out);

    bool vec_ok = ((FF & 7) == 0) && is_aligned16(gu) && is_aligned16(out);
    if (vec_ok) {
        size_t ff8 = static_cast<size_t>(FF >> 3);
        size_t total_v = static_cast<size_t>(BT) * ff8;
        size_t raw_blocks = (total_v + 255u) / 256u;
        int blocks = static_cast<int>(raw_blocks < 65535u ? raw_blocks : 65535u);
        if (total_v <= 0x7fffffffu && ff8 <= (1u << 30)) {
            FastDivU32 fd = make_fast_div_u32(static_cast<uint32_t>(ff8));
            if (use_softcap) {
                k_swiglu_fwd_vec8<true><<<blocks, 256, 0, s>>>(p_gu, p_out, static_cast<uint32_t>(total_v), fd);
            } else {
                k_swiglu_fwd_vec8<false><<<blocks, 256, 0, s>>>(p_gu, p_out, static_cast<uint32_t>(total_v), fd);
            }
        } else {
            if (use_softcap) {
                k_swiglu_fwd_vec8_large<true><<<blocks, 256, 0, s>>>(p_gu, p_out, total_v, ff8);
            } else {
                k_swiglu_fwd_vec8_large<false><<<blocks, 256, 0, s>>>(p_gu, p_out, total_v, ff8);
            }
        }
    } else {
        size_t total = static_cast<size_t>(BT) * static_cast<size_t>(FF);
        size_t raw_blocks = (total + 255u) / 256u;
        int blocks = static_cast<int>(raw_blocks < 65535u ? raw_blocks : 65535u);
        if (use_softcap) {
            k_swiglu_fwd_scalar<true><<<blocks, 256, 0, s>>>(p_gu, p_out, total, static_cast<size_t>(FF));
        } else {
            k_swiglu_fwd_scalar<false><<<blocks, 256, 0, s>>>(p_gu, p_out, total, static_cast<size_t>(FF));
        }
    }
    return launch_check();
}

extern "C" int osai_swiglu_bwd_fast(
    void* stream, const void* gu, const void* dout, void* dgu, int BT, int FF, int use_softcap
) {
    if (BT < 0 || FF <= 0) return -1;
    if (BT == 0) return 0;
    if (!gu || !dout || !dgu) return -2;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* p_gu   = static_cast<const __nv_bfloat16*>(gu);
    const __nv_bfloat16* p_dout = static_cast<const __nv_bfloat16*>(dout);
    __nv_bfloat16* p_dgu        = static_cast<__nv_bfloat16*>(dgu);

    bool vec_ok = ((FF & 7) == 0) && is_aligned16(gu) && is_aligned16(dout) && is_aligned16(dgu);
    if (vec_ok) {
        size_t ff8 = static_cast<size_t>(FF >> 3);
        size_t total_v = static_cast<size_t>(BT) * ff8;
        size_t raw_blocks = (total_v + 255u) / 256u;
        int blocks = static_cast<int>(raw_blocks < 65535u ? raw_blocks : 65535u);
        if (total_v <= 0x7fffffffu && ff8 <= (1u << 30)) {
            FastDivU32 fd = make_fast_div_u32(static_cast<uint32_t>(ff8));
            if (use_softcap) {
                k_swiglu_bwd_vec8<true><<<blocks, 256, 0, s>>>(p_gu, p_dout, p_dgu, static_cast<uint32_t>(total_v), fd);
            } else {
                k_swiglu_bwd_vec8<false><<<blocks, 256, 0, s>>>(p_gu, p_dout, p_dgu, static_cast<uint32_t>(total_v), fd);
            }
        } else {
            if (use_softcap) {
                k_swiglu_bwd_vec8_large<true><<<blocks, 256, 0, s>>>(p_gu, p_dout, p_dgu, total_v, ff8);
            } else {
                k_swiglu_bwd_vec8_large<false><<<blocks, 256, 0, s>>>(p_gu, p_dout, p_dgu, total_v, ff8);
            }
        }
    } else {
        size_t total = static_cast<size_t>(BT) * static_cast<size_t>(FF);
        size_t raw_blocks = (total + 255u) / 256u;
        int blocks = static_cast<int>(raw_blocks < 65535u ? raw_blocks : 65535u);
        if (use_softcap) {
            k_swiglu_bwd_scalar<true><<<blocks, 256, 0, s>>>(p_gu, p_dout, p_dgu, total, static_cast<size_t>(FF));
        } else {
            k_swiglu_bwd_scalar<false><<<blocks, 256, 0, s>>>(p_gu, p_dout, p_dgu, total, static_cast<size_t>(FF));
        }
    }
    return launch_check();
}

extern "C" int osai_add_rmsnorm_fwd_fast(
    void* stream, const void* a, const void* b, const void* w,
    void* h_out, void* y_norm, float* rstd, int BT, int D, float eps
) {
    return dispatch_rmsnorm_fwd<true>(
        static_cast<cudaStream_t>(stream), a, b, w, h_out, y_norm, rstd, BT, D, eps
    );
}

extern "C" int osai_rmsnorm_fwd_fast(
    void* stream, const void* x, const void* w,
    void* y, float* rstd, int BT, int D, float eps
) {
    return dispatch_rmsnorm_fwd<false>(
        static_cast<cudaStream_t>(stream), x, nullptr, w, nullptr, y, rstd, BT, D, eps
    );
}

extern "C" int osai_rmsnorm_bwd_fast(
    void* stream, const void* x, const void* w, const float* rstd,
    const void* dy, void* dx, float* dw_f32, int BT, int D
) {
    return dispatch_rmsnorm_bwd<false>(
        static_cast<cudaStream_t>(stream), x, w, rstd, dy, dx, dw_f32, BT, D
    );
}

extern "C" int osai_rmsnorm_bwd_add_fast(
    void* stream, const void* x, const void* w, const float* rstd,
    const void* dy, void* dx_add_in_out, float* dw_f32, int BT, int D
) {
    return dispatch_rmsnorm_bwd<true>(
        static_cast<cudaStream_t>(stream), x, w, rstd, dy, dx_add_in_out, dw_f32, BT, D
    );
}

extern "C" int osai_fused_ce_fwd_bwd_fast(
    void* stream, void* logits_bf16, const uint32_t* targets,
    float* loss_out_f32, int BT, int V, float softcap
) {
    if (BT < 0 || V <= 0) return -1;
    if (BT == 0) return 0;
    if (!logits_bf16 || !targets || !loss_out_f32) return -2;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaError_t merr = cudaMemsetAsync(loss_out_f32, 0, sizeof(float), s);
    if (merr != cudaSuccess) return static_cast<int>(merr);

    __nv_bfloat16* p_logits = static_cast<__nv_bfloat16*>(logits_bf16);
    float inv_bt = 1.0f / static_cast<float>(BT);
    float log2_inv_bt = std::log2(inv_bt);
    bool use_sc = (softcap > 0.0f);
    float inv_sc_neg2log2e = use_sc ? (kNeg2Log2e / softcap) : 0.0f;
    float sc_log2e = use_sc ? (softcap * kLog2e) : 0.0f;

    /* Persistent CTAs keep active rows (e.g. 264 * 128 KB = 33.8 MB) warm in L2
     * across Pass 1 -> Pass 2 and reduce global loss atomics to 1 per CTA. */
    int grid = (BT < kMaxPersistentBlocks) ? BT : kMaxPersistentBlocks;
    int threads = (V >= 16384) ? 512 : 256;

    if (((V & 7) == 0) && is_aligned16(logits_bf16)) {
        if (use_sc) {
            k_fused_ce_fwd_bwd_vec8<true><<<grid, threads, 0, s>>>(
                p_logits, targets, loss_out_f32, BT, V >> 3,
                inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
            );
        } else {
            k_fused_ce_fwd_bwd_vec8<false><<<grid, threads, 0, s>>>(
                p_logits, targets, loss_out_f32, BT, V >> 3,
                inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
            );
        }
    } else {
        if (use_sc) {
            k_fused_ce_fwd_bwd_scalar<true><<<grid, threads, 0, s>>>(
                p_logits, targets, loss_out_f32, BT, V,
                inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
            );
        } else {
            k_fused_ce_fwd_bwd_scalar<false><<<grid, threads, 0, s>>>(
                p_logits, targets, loss_out_f32, BT, V,
                inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
            );
        }
    }
    return launch_check();
}

extern "C" int osai_add_bf16_fast(
    void* stream, const void* a, const void* b, void* y, size_t n
) {
    if (n == 0) return 0;
    if (!a || !b || !y) return -2;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __nv_bfloat16* p_a = static_cast<const __nv_bfloat16*>(a);
    const __nv_bfloat16* p_b = static_cast<const __nv_bfloat16*>(b);
    __nv_bfloat16* p_y       = static_cast<__nv_bfloat16*>(y);

    if (is_aligned16(a) && is_aligned16(b) && is_aligned16(y) && n >= 8u) {
        size_t n8 = n >> 3;
        size_t raw_blocks = (n8 + 255u) / 256u;
        int blocks = static_cast<int>(raw_blocks < 65535u ? raw_blocks : 65535u);
        k_add_bf16_vec8<<<blocks, 256, 0, s>>>(p_a, p_b, p_y, n);
    } else {
        size_t raw_blocks = (n + 255u) / 256u;
        int blocks = static_cast<int>(raw_blocks < 65535u ? raw_blocks : 65535u);
        k_add_bf16_scalar<<<blocks, 256, 0, s>>>(p_a, p_b, p_y, n);
    }
    return launch_check();
}

extern "C" int osai_stochastic_bf16_adamw_fast(
    void* stream,
    void* weight_bf16,
    const void* grad_bf16,
    void* m_bf16,
    void* v_bf16,
    const float* clip_scale_dev,
    const uint32_t* step_counter_dev,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    uint32_t param_salt
) {
    if (n == 0) return 0;
    if (!weight_bf16 || !grad_bf16 || !m_bf16 || !v_bf16) return -2;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __nv_bfloat16* p_w       = static_cast<__nv_bfloat16*>(weight_bf16);
    const __nv_bfloat16* p_g = static_cast<const __nv_bfloat16*>(grad_bf16);
    __nv_bfloat16* p_m       = static_cast<__nv_bfloat16*>(m_bf16);
    __nv_bfloat16* p_v       = static_cast<__nv_bfloat16*>(v_bf16);

    bool vec_ok = is_aligned16(weight_bf16) && is_aligned16(grad_bf16) &&
                  is_aligned16(m_bf16) && is_aligned16(v_bf16) && n >= 8u;
    if (vec_ok) {
        size_t n8 = n >> 3;
        size_t raw_blocks = (n8 + 255u) / 256u;
        int blocks = static_cast<int>(raw_blocks < 2048u ? raw_blocks : 2048u);
        k_stochastic_bf16_adamw_vec8<<<blocks, 256, 0, s>>>(
            p_w, p_g, p_m, p_v, clip_scale_dev, step_counter_dev,
            n, lr, beta1, beta2, eps, wd, param_salt
        );
    } else {
        size_t raw_blocks = (n + 255u) / 256u;
        int blocks = static_cast<int>(raw_blocks < 2048u ? raw_blocks : 2048u);
        k_stochastic_bf16_adamw_scalar<<<blocks, 256, 0, s>>>(
            p_w, p_g, p_m, p_v, clip_scale_dev, step_counter_dev,
            n, lr, beta1, beta2, eps, wd, param_salt
        );
    }
    return launch_check();
}
