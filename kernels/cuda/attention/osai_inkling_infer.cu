#include "osai_inkling_infer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ===========================================================================
 * Constants & Low-Level Helpers (Hopper sm_90a / Blackwell sm_120a)
 *
 *   - ZERO std::mutex / std::lock_guard / std::string / std::vector / std::chrono
 *   - ZERO runtime cudaMalloc / cudaFree, ZERO host syncs (CUDA-Graph safe)
 *   - Static shared memory strictly <= 48 KB on all kernels
 * =========================================================================== */

constexpr float kLog2e    = 1.44269504088896340736f;
constexpr float kInvSqrt5 = 0.44721359549995793928f;
constexpr float kOneThird = 0.33333333333333333333f;

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __forceinline__ size_t align_up_64(size_t n) {
    return (n + 63u) & ~static_cast<size_t>(63u);
}

__host__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

__host__ __forceinline__ bool is_pow2_pos(int x) {
    return (x > 0) && ((x & (x - 1)) == 0);
}

__host__ __forceinline__ cudaStream_t as_stream(void* ctx_stream) {
    return static_cast<cudaStream_t>(ctx_stream);
}

__host__ __forceinline__ int check_launch() {
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

struct __align__(16) BF16x8 {
    __nv_bfloat162 p[4];
};

static_assert(sizeof(BF16x8) == 16, "BF16x8 must be 16 bytes");

__device__ __forceinline__ uint4 load_u4(const void* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ uint4 load_u4_ldg(const void* ptr) {
    return __ldg(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ void store_u4(void* ptr, const uint4& v) {
    *reinterpret_cast<uint4*>(ptr) = v;
}

__device__ __forceinline__ BF16x8 u4_to_bf16x8(const uint4& raw) {
    BF16x8 out;
    std::memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ void decode_bf16x8(const uint4& raw, float (&f)[8]) {
    const BF16x8 v = u4_to_bf16x8(raw);
    const float2 f0 = __bfloat1622float2(v.p[0]);
    const float2 f1 = __bfloat1622float2(v.p[1]);
    const float2 f2 = __bfloat1622float2(v.p[2]);
    const float2 f3 = __bfloat1622float2(v.p[3]);
    f[0] = f0.x; f[1] = f0.y;
    f[2] = f1.x; f[3] = f1.y;
    f[4] = f2.x; f[5] = f2.y;
    f[6] = f3.x; f[7] = f3.y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
#if defined(__CUDA_ARCH__)
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
#else
    y = exp2f(x);
#endif
    return y;
}

__device__ __forceinline__ float compute_tau_pos(int pos, float log_alpha, float n_floor) {
    if (log_alpha <= 0.0f) return 1.0f;
    const float ratio = (static_cast<float>(pos) + 1.0f) / n_floor;
    if (ratio <= 1.0f) return 1.0f;
    return fmaf(log_alpha, logf(ratio), 1.0f);
}

/* Overflow-safe attention sink scaling factor applied to unnormalized O_acc at base-2 max m_glob:
 *   O_final = O_acc * (w_o / (l_tot * w_o + exp2(sink_log2 - m_glob)))
 *           = (O_acc / l_tot) * sigmoid(lse_nat - sink_nat) */
__device__ __forceinline__ float compute_sink_scale_log2(float m_glob, float l_tot, float sink_nat) {
    if (l_tot <= 0.0f) return 0.0f;
    const float sink_log2 = sink_nat * kLog2e;
    const float m_final = fmaxf(m_glob, sink_log2);
    const float w_o = fast_exp2f(m_glob - m_final);
    const float l_final = fmaf(l_tot, w_o, fast_exp2f(sink_log2 - m_final));
    return (l_final > 0.0f) ? (w_o / l_final) : 0.0f;
}

/* ===========================================================================
 * 1. Stateful Single-Token 4-Tap Static Depthwise ShortConv (S_new = 1)
 *    w_f32[C, 4]: w[c, 3] = lag 0, w[c, 2] = lag 1, w[c, 1] = lag 2, w[c, 0] = lag 3
 *    hist_bf16[B, 3, C]: [x_{t-3}, x_{t-2}, x_{t-1}]
 * =========================================================================== */

__global__ void __launch_bounds__(256) k_sconv_static_step_vec8(
    const __nv_bfloat16* __restrict__ x,
    const float4* __restrict__ w4,
    __nv_bfloat16* __restrict__ hist,
    __nv_bfloat16* __restrict__ y,
    int B,
    int C8
) {
    const int64_t total = static_cast<int64_t>(B) * C8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / C8);
    const int c8 = static_cast<int>(idx - static_cast<int64_t>(b) * C8);
    const int c_base = c8 << 3;
    const size_t x_off = static_cast<size_t>(b) * (static_cast<size_t>(C8) << 3) + c_base;
    const size_t h_stride = static_cast<size_t>(C8) << 3;
    const size_t h0_off = static_cast<size_t>(b) * 3u * h_stride + c_base;
    const size_t h1_off = h0_off + h_stride;
    const size_t h2_off = h1_off + h_stride;

    const uint4 xr = load_u4(x + x_off);
    const uint4 h0r = load_u4(hist + h0_off);
    const uint4 h1r = load_u4(hist + h1_off);
    const uint4 h2r = load_u4(hist + h2_off);

    const BF16x8 xv = u4_to_bf16x8(xr);
    const BF16x8 h0v = u4_to_bf16x8(h0r);
    const BF16x8 h1v = u4_to_bf16x8(h1r);
    const BF16x8 h2v = u4_to_bf16x8(h2r);

    uint4 yr;
    uint32_t* yp = reinterpret_cast<uint32_t*>(&yr);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 xf = __bfloat1622float2(xv.p[p]);
        const float2 p3 = __bfloat1622float2(h0v.p[p]);
        const float2 p2 = __bfloat1622float2(h1v.p[p]);
        const float2 p1 = __bfloat1622float2(h2v.p[p]);

        const float4 wa = __ldg(w4 + c_base + p * 2 + 0);
        const float4 wb = __ldg(w4 + c_base + p * 2 + 1);

        float aa = xf.x * (1.0f + wa.w);
        aa = fmaf(p1.x, wa.z, aa);
        aa = fmaf(p2.x, wa.y, aa);
        aa = fmaf(p3.x, wa.x, aa);

        float ab = xf.y * (1.0f + wb.w);
        ab = fmaf(p1.y, wb.z, ab);
        ab = fmaf(p2.y, wb.y, ab);
        ab = fmaf(p3.y, wb.x, ab);

        yp[p] = pack_bf16x2(aa * kInvSqrt5, ab * kInvSqrt5);
    }

    store_u4(y + x_off, yr);
    store_u4(hist + h0_off, h1r);
    store_u4(hist + h1_off, h2r);
    store_u4(hist + h2_off, xr);
}

__global__ void __launch_bounds__(256) k_sconv_static_step_scalar(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ hist,
    __nv_bfloat16* __restrict__ y,
    int B,
    int C
) {
    const int64_t total = static_cast<int64_t>(B) * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / C);
    const int c = static_cast<int>(idx - static_cast<int64_t>(b) * C);
    const size_t x_off = static_cast<size_t>(b) * C + c;
    const size_t h0_off = static_cast<size_t>(b) * 3u * C + c;
    const size_t h1_off = h0_off + C;
    const size_t h2_off = h1_off + C;
    const float* wc = w + static_cast<size_t>(c) * 4u;

    const __nv_bfloat16 xb = x[x_off];
    const __nv_bfloat16 h0b = hist[h0_off];
    const __nv_bfloat16 h1b = hist[h1_off];
    const __nv_bfloat16 h2b = hist[h2_off];

    const float xc = __bfloat162float(xb);
    const float xp1 = __bfloat162float(h2b);
    const float xp2 = __bfloat162float(h1b);
    const float xp3 = __bfloat162float(h0b);

    float acc = xc * (1.0f + __ldg(wc + 3));
    acc = fmaf(xp1, __ldg(wc + 2), acc);
    acc = fmaf(xp2, __ldg(wc + 1), acc);
    acc = fmaf(xp3, __ldg(wc + 0), acc);

    y[x_off] = __float2bfloat16_rn(acc * kInvSqrt5);
    hist[h0_off] = h1b;
    hist[h1_off] = h2b;
    hist[h2_off] = xb;
}

__global__ void __launch_bounds__(256) k_sconv_static_prefill_hist_vec8(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ hist,
    int B,
    int T,
    int C8
) {
    const int64_t total = static_cast<int64_t>(B) * 3 * C8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t per_b = static_cast<int64_t>(3) * C8;
    const int b = static_cast<int>(idx / per_b);
    const int rem = static_cast<int>(idx - static_cast<int64_t>(b) * per_b);
    const int slot = rem / C8;
    const int c8 = rem - slot * C8;
    const int src_t = T - 3 + slot;

    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const size_t C = static_cast<size_t>(C8) << 3;
    const size_t dst_off = (static_cast<size_t>(b) * 3u + slot) * C + (static_cast<size_t>(c8) << 3);
    if (src_t >= 0) {
        const size_t src_off = (static_cast<size_t>(b) * T + src_t) * C + (static_cast<size_t>(c8) << 3);
        store_u4(hist + dst_off, load_u4_ldg(x + src_off));
    } else {
        store_u4(hist + dst_off, zero);
    }
}

__global__ void __launch_bounds__(256) k_sconv_static_prefill_hist_scalar(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ hist,
    int B,
    int T,
    int C
) {
    const int64_t total = static_cast<int64_t>(B) * 3 * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t per_b = static_cast<int64_t>(3) * C;
    const int b = static_cast<int>(idx / per_b);
    const int rem = static_cast<int>(idx - static_cast<int64_t>(b) * per_b);
    const int slot = rem / C;
    const int c = rem - slot * C;
    const int src_t = T - 3 + slot;

    const size_t dst_off = (static_cast<size_t>(b) * 3u + slot) * C + c;
    if (src_t >= 0) {
        const size_t src_off = (static_cast<size_t>(b) * T + src_t) * C + c;
        hist[dst_off] = __ldg(x + src_off);
    } else {
        hist[dst_off] = __float2bfloat16_rn(0.0f);
    }
}

/* ===========================================================================
 * 2. Stateful Single-Token 4-Tap Dynamic Full-Layer ShortConv (S_new = 1)
 *    static_w_bf16[4, C]: row 0 = lag 0, ..., row 3 = lag 3
 *    dw_dyn_bf16[B, Hkv*4]: lag 0..3
 *    hist_bf16[B, 3, C]: [x_{t-3}, x_{t-2}, x_{t-1}]
 * =========================================================================== */

__global__ void __launch_bounds__(256) k_sconv_dyn_step_vec8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dw_dyn,
    __nv_bfloat16* __restrict__ hist,
    __nv_bfloat16* __restrict__ y,
    int B,
    int Hkv,
    int Dh8
) {
    const int C8 = Hkv * Dh8;
    const int64_t total = static_cast<int64_t>(B) * C8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / C8);
    const int c8 = static_cast<int>(idx - static_cast<int64_t>(b) * C8);
    const int h = c8 / Dh8;
    const size_t C = static_cast<size_t>(C8) << 3;
    const size_t c_base = static_cast<size_t>(c8) << 3;
    const size_t x_off = static_cast<size_t>(b) * C + c_base;
    const size_t h0_off = static_cast<size_t>(b) * 3u * C + c_base;
    const size_t h1_off = h0_off + C;
    const size_t h2_off = h1_off + C;

    const __nv_bfloat16* dw_ptr = dw_dyn + (static_cast<size_t>(b) * Hkv + h) * 4u;
    const float dw0 = __bfloat162float(__ldg(dw_ptr + 0));
    const float dw1 = __bfloat162float(__ldg(dw_ptr + 1));
    const float dw2 = __bfloat162float(__ldg(dw_ptr + 2));
    const float dw3 = __bfloat162float(__ldg(dw_ptr + 3));

    const uint4 xr = load_u4(x + x_off);
    const uint4 h0r = load_u4(hist + h0_off);
    const uint4 h1r = load_u4(hist + h1_off);
    const uint4 h2r = load_u4(hist + h2_off);

    const BF16x8 xv = u4_to_bf16x8(xr);
    const BF16x8 h0v = u4_to_bf16x8(h0r);
    const BF16x8 h1v = u4_to_bf16x8(h1r);
    const BF16x8 h2v = u4_to_bf16x8(h2r);

    const BF16x8 sw0v = u4_to_bf16x8(load_u4_ldg(static_w + 0u * C + c_base));
    const BF16x8 sw1v = u4_to_bf16x8(load_u4_ldg(static_w + 1u * C + c_base));
    const BF16x8 sw2v = u4_to_bf16x8(load_u4_ldg(static_w + 2u * C + c_base));
    const BF16x8 sw3v = u4_to_bf16x8(load_u4_ldg(static_w + 3u * C + c_base));

    uint4 yr;
    uint32_t* yp = reinterpret_cast<uint32_t*>(&yr);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 xf = __bfloat1622float2(xv.p[p]);
        const float2 p3 = __bfloat1622float2(h0v.p[p]);
        const float2 p2 = __bfloat1622float2(h1v.p[p]);
        const float2 p1 = __bfloat1622float2(h2v.p[p]);

        const float2 s0 = __bfloat1622float2(sw0v.p[p]);
        const float2 s1 = __bfloat1622float2(sw1v.p[p]);
        const float2 s2 = __bfloat1622float2(sw2v.p[p]);
        const float2 s3 = __bfloat1622float2(sw3v.p[p]);

        float aa = xf.x * (1.0f + s0.x + dw0);
        aa = fmaf(p1.x, s1.x + dw1, aa);
        aa = fmaf(p2.x, s2.x + dw2, aa);
        aa = fmaf(p3.x, s3.x + dw3, aa);

        float ab = xf.y * (1.0f + s0.y + dw0);
        ab = fmaf(p1.y, s1.y + dw1, ab);
        ab = fmaf(p2.y, s2.y + dw2, ab);
        ab = fmaf(p3.y, s3.y + dw3, ab);

        yp[p] = pack_bf16x2(aa * kOneThird, ab * kOneThird);
    }

    store_u4(y + x_off, yr);
    store_u4(hist + h0_off, h1r);
    store_u4(hist + h1_off, h2r);
    store_u4(hist + h2_off, xr);
}

__global__ void __launch_bounds__(256) k_sconv_dyn_step_scalar(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dw_dyn,
    __nv_bfloat16* __restrict__ hist,
    __nv_bfloat16* __restrict__ y,
    int B,
    int Hkv,
    int Dh
) {
    const int C = Hkv * Dh;
    const int64_t total = static_cast<int64_t>(B) * C;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int b = static_cast<int>(idx / C);
    const int c = static_cast<int>(idx - static_cast<int64_t>(b) * C);
    const int h = c / Dh;
    const size_t x_off = static_cast<size_t>(b) * C + c;
    const size_t h0_off = static_cast<size_t>(b) * 3u * C + c;
    const size_t h1_off = h0_off + C;
    const size_t h2_off = h1_off + C;

    const __nv_bfloat16* dw_ptr = dw_dyn + (static_cast<size_t>(b) * Hkv + h) * 4u;
    const float dw0 = __bfloat162float(__ldg(dw_ptr + 0));
    const float dw1 = __bfloat162float(__ldg(dw_ptr + 1));
    const float dw2 = __bfloat162float(__ldg(dw_ptr + 2));
    const float dw3 = __bfloat162float(__ldg(dw_ptr + 3));

    const float sw0 = __bfloat162float(__ldg(static_w + 0u * C + c));
    const float sw1 = __bfloat162float(__ldg(static_w + 1u * C + c));
    const float sw2 = __bfloat162float(__ldg(static_w + 2u * C + c));
    const float sw3 = __bfloat162float(__ldg(static_w + 3u * C + c));

    const __nv_bfloat16 xb = x[x_off];
    const __nv_bfloat16 h0b = hist[h0_off];
    const __nv_bfloat16 h1b = hist[h1_off];
    const __nv_bfloat16 h2b = hist[h2_off];

    const float xc = __bfloat162float(xb);
    const float xp1 = __bfloat162float(h2b);
    const float xp2 = __bfloat162float(h1b);
    const float xp3 = __bfloat162float(h0b);

    float acc = xc * (1.0f + sw0 + dw0);
    acc = fmaf(xp1, sw1 + dw1, acc);
    acc = fmaf(xp2, sw2 + dw2, acc);
    acc = fmaf(xp3, sw3 + dw3, acc);

    y[x_off] = __float2bfloat16_rn(acc * kOneThird);
    hist[h0_off] = h1b;
    hist[h1_off] = h2b;
    hist[h2_off] = xb;
}

/* ===========================================================================
 * 3a. Single-Token L2Clip (+ Optional Scale + Optional Full-Layer tau(pos))
 * =========================================================================== */

template <int D_FIXED, bool HAS_SCALE>
__global__ void __launch_bounds__(128) k_l2clip_decode_vec8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ y_out,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int64_t total_rows,
    int H,
    float thr,
    float log_alpha,
    float n_floor
) {
    constexpr int TPR = D_FIXED / 8;         /* 16 for D=128, 2 for D=16 */
    constexpr int ROWS_PER_CTA = 128 / TPR;  /* 8 for D=128, 64 for D=16 */
    const int sub_row = static_cast<int>(threadIdx.x) / TPR;
    const int lane_r = static_cast<int>(threadIdx.x) & (TPR - 1);
    const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA + sub_row;
    if (row >= total_rows) return;

    const int b = static_cast<int>(row / H);
    const int pos = (pos_dev != nullptr) ? __ldg(pos_dev + b) : pos_scalar;
    const uint4 xv = load_u4(x + row * D_FIXED + (lane_r << 3));
    const BF16x8 xw = u4_to_bf16x8(xv);

    float y[8];
    float sum_sq = 0.0f;
    if constexpr (HAS_SCALE) {
        const int h = static_cast<int>(row - static_cast<int64_t>(b) * H);
        const uint4 sv = load_u4_ldg(scale + static_cast<int64_t>(h) * D_FIXED + (lane_r << 3));
        const BF16x8 sw = u4_to_bf16x8(sv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xw.p[i]);
            const float2 sf = __bfloat1622float2(sw.p[i]);
            y[i * 2 + 0] = xf.x * sf.x;
            y[i * 2 + 1] = xf.y * sf.y;
            sum_sq = fmaf(y[i * 2 + 0], y[i * 2 + 0], sum_sq);
            sum_sq = fmaf(y[i * 2 + 1], y[i * 2 + 1], sum_sq);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xw.p[i]);
            y[i * 2 + 0] = xf.x;
            y[i * 2 + 1] = xf.y;
            sum_sq = fmaf(xf.x, xf.x, sum_sq);
            sum_sq = fmaf(xf.y, xf.y, sum_sq);
        }
    }

    const uint32_t row_mask = (TPR == 16)
        ? ((sub_row & 1) ? 0xffff0000u : 0x0000ffffu)
        : (0x3u << (threadIdx.x & 30));
    #pragma unroll
    for (int off = TPR / 2; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(row_mask, sum_sq, off);
    }

    const float nrm = sqrtf(sum_sq);
    const float clip = (nrm > thr) ? (thr / nrm) : 1.0f;
    const float mult = clip * compute_tau_pos(pos, log_alpha, n_floor);

    uint4 ov;
    uint32_t* op = reinterpret_cast<uint32_t*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[i] = pack_bf16x2(y[i * 2 + 0] * mult, y[i * 2 + 1] * mult);
    }
    store_u4(y_out + row * D_FIXED + (lane_r << 3), ov);
}

template <bool HAS_SCALE>
__global__ void __launch_bounds__(128) k_l2clip_decode_generic(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ y_out,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int64_t total_rows,
    int H,
    int Dh,
    float thr,
    float log_alpha,
    float n_floor
) {
    constexpr int WARPS_PER_CTA = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp;
    if (row >= total_rows) return;

    const int b = static_cast<int>(row / H);
    const int pos = (pos_dev != nullptr) ? __ldg(pos_dev + b) : pos_scalar;
    const __nv_bfloat16* x_row = x + row * Dh;
    __nv_bfloat16* y_row = y_out + row * Dh;

    float sum_sq = 0.0f;
    for (int d = lane; d < Dh; d += 32) {
        float y = __bfloat162float(x_row[d]);
        if constexpr (HAS_SCALE) {
            const int h = static_cast<int>(row - static_cast<int64_t>(b) * H);
            y *= __bfloat162float(__ldg(scale + static_cast<int64_t>(h) * Dh + d));
        }
        sum_sq = fmaf(y, y, sum_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }

    const float nrm = sqrtf(sum_sq);
    const float clip = (nrm > thr) ? (thr / nrm) : 1.0f;
    const float mult = clip * compute_tau_pos(pos, log_alpha, n_floor);

    for (int d = lane; d < Dh; d += 32) {
        float y = __bfloat162float(x_row[d]);
        if constexpr (HAS_SCALE) {
            const int h = static_cast<int>(row - static_cast<int64_t>(b) * H);
            y *= __bfloat162float(__ldg(scale + static_cast<int64_t>(h) * Dh + d));
        }
        y_row[d] = __float2bfloat16_rn(y * mult);
    }
}

/* ===========================================================================
 * 3b. Contiguous KV-Cache Append ([B, S_new, Hkv, Dh] -> [B, Hkv, max_seq, Dh])
 * =========================================================================== */

template <bool VEC8>
__global__ void __launch_bounds__(128) k_inkling_kv_append(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int S_new,
    int Hkv,
    int Dh,
    int max_seq
) {
    const int bs = static_cast<int>(blockIdx.x);
    const int b = bs / S_new;
    const int s = bs - b * S_new;
    const int pos_start = (pos_dev != nullptr) ? __ldg(pos_dev + b) : pos_scalar;
    const int pos = pos_start + s;
    if (static_cast<unsigned>(pos) >= static_cast<unsigned>(max_seq)) return;

    const size_t src_base = static_cast<size_t>(bs) * Hkv * Dh;
    const size_t dst_b_base = static_cast<size_t>(b) * Hkv * max_seq * Dh;
    const size_t head_stride_dst = static_cast<size_t>(max_seq) * Dh;

    if constexpr (VEC8) {
        const int dh8 = Dh >> 3;
        const int total_vec = Hkv * dh8;
        for (int idx = static_cast<int>(threadIdx.x); idx < total_vec; idx += static_cast<int>(blockDim.x)) {
            const int h = idx / dh8;
            const int d0 = (idx - h * dh8) << 3;
            const size_t src_off = src_base + static_cast<size_t>(h) * Dh + d0;
            const size_t dst_off = dst_b_base + static_cast<size_t>(h) * head_stride_dst + static_cast<size_t>(pos) * Dh + d0;
            store_u4(K_cache + dst_off, load_u4_ldg(K_in + src_off));
            store_u4(V_cache + dst_off, load_u4_ldg(V_in + src_off));
        }
    } else {
        const int total = Hkv * Dh;
        for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += static_cast<int>(blockDim.x)) {
            const int h = idx / Dh;
            const int d = idx - h * Dh;
            const size_t src_off = src_base + static_cast<size_t>(h) * Dh + d;
            const size_t dst_off = dst_b_base + static_cast<size_t>(h) * head_stride_dst + static_cast<size_t>(pos) * Dh + d;
            K_cache[dst_off] = __ldg(K_in + src_off);
            V_cache[dst_off] = __ldg(V_in + src_off);
        }
    }
}

/* ===========================================================================
 * 4. Split-K Zero-HBM Fused-RPB + Attention-Sink GQA FlashDecoding (S_new = 1)
 *
 *   Fast path (d_rel == 16):
 *     - Splits KV range [k_start, kv_len) from kv_len downward so rel_proj
 *       tile bases are 8-element aligned for uint4 LDG.E.128 loads.
 *     - Clamped prefix (dist >= rel_extent - 1) uses register/smem r_clamped[g]
 *       with ZERO rel_proj loads and ZERO mid-loop barriers!
 *     - Unclamped tiles stage sP[16][64] (2 KB) coalesced -> s_rbias[G_TILE][64]
 *       (<= 1 KB) pre-scaled by log2(e).
 *     - Attention sink is folded identically to osai_rpb_attn_fwd_fused_rel
 *       in Stage 1 (num_splits == 1) or Stage 2 (num_splits > 1).
 * =========================================================================== */

template <int DH, int G_TILE, int BLOCK_THREADS, bool ALIGNED, bool DIRECT_OUT>
__global__ void __launch_bounds__(BLOCK_THREADS, (G_TILE == 1) ? 8 : ((G_TILE == 2) ? 5 : ((G_TILE == 3) ? 4 : 3))) k_rpb_decode_stage1_drel16(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ R_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ kv_lens_dev,
    int kv_len_scalar,
    __nv_bfloat16* __restrict__ O_direct,
    float* __restrict__ O_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int H,
    int Hkv,
    int rel_extent,
    int max_seq,
    int window_size,
    int num_splits,
    int groups_per_kv,
    int chunk,
    float scale_log2
) {
    static_assert(DH == 64 || DH == 128, "DH must be 64 or 128");
    static_assert(G_TILE >= 1 && G_TILE <= 4, "G_TILE must be in [1, 4]");
    static_assert(BLOCK_THREADS == 128, "BLOCK_THREADS must be 128");
    constexpr int LANE_GROUP = DH / 8;         /* 8 for Dh=64, 16 for Dh=128 */
    constexpr int NUM_GROUPS = BLOCK_THREADS / LANE_GROUP;
    constexpr int TILE_K = 64;

    struct __align__(16) SmemRpbDecode {
        alignas(16) float o[NUM_GROUPS][DH];
        alignas(16) __nv_bfloat16 sP[16][TILE_K];
        alignas(16) float s_rbias[G_TILE][TILE_K];
        alignas(16) float sR[G_TILE][16];
        alignas(16) float m[NUM_GROUPS];
        alignas(16) float l[NUM_GROUPS];
        alignas(16) float w[NUM_GROUPS];
        alignas(16) float r_clamped[G_TILE];
        float m_tot;
        float l_tot;
    };
    __shared__ SmemRpbDecode smem;
    static_assert(sizeof(SmemRpbDecode) <= 49152, "RPB decode static smem must be <= 48 KB");

    const int split_idx = static_cast<int>(blockIdx.x);
    const int q_grp_idx = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    const int hkv = q_grp_idx / groups_per_kv;
    const int sub_grp = q_grp_idx - hkv * groups_per_kv;
    const int gqa_ratio = H / Hkv;
    const int h_base = hkv * gqa_ratio + sub_grp * G_TILE;

    int kv_len = (kv_lens_dev != nullptr) ? __ldg(kv_lens_dev + b) : kv_len_scalar;
    if (kv_len > max_seq) kv_len = max_seq;
    if (kv_len < 0) kv_len = 0;

    const int k_start = (window_size > 0 && kv_len > window_size) ? (kv_len - window_size) : 0;
    const int64_t end64 = static_cast<int64_t>(kv_len) - static_cast<int64_t>(split_idx) * chunk;
    const int64_t beg64 = end64 - static_cast<int64_t>(chunk);
    const int split_end = (end64 > static_cast<int64_t>(k_start)) ? static_cast<int>(end64) : k_start;
    const int split_beg = (beg64 > static_cast<int64_t>(k_start)) ? static_cast<int>(beg64) : k_start;

    if (split_beg >= split_end) {
        if constexpr (!DIRECT_OUT) {
            if (static_cast<int>(threadIdx.x) < G_TILE) {
                const int h = h_base + static_cast<int>(threadIdx.x);
                const size_t ml_idx = (static_cast<size_t>(b) * H + h) * num_splits + split_idx;
                m_part[ml_idx] = -FLT_MAX;
                l_part[ml_idx] = 0.0f;
            }
        } else {
            for (int d = static_cast<int>(threadIdx.x); d < G_TILE * DH; d += BLOCK_THREADS) {
                const int g = d / DH;
                const int dd = d - g * DH;
                O_direct[(static_cast<size_t>(b) * H + h_base + g) * DH + dd] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const int q_pos = kv_len - 1;
    const int max_rel = rel_extent - 1;
    const bool rel_aligned = ((rel_extent & 7) == 0) && is_aligned16(rel_proj);

    /* Cooperatively stage R[b, h_base..h_base+G_TILE-1, 0..15] * log2(e) into smem.sR. */
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < G_TILE * 16) {
        const int g = tid >> 4;
        const int c = tid & 15;
        smem.sR[g][c] = __bfloat162float(__ldg(R_in + (static_cast<size_t>(b) * H + h_base + g) * 16u + c)) * kLog2e;
    }
    __syncthreads();

    /* Precompute clamped bias r_clamped[g] = dot(sR[g], rel_proj[:, max_rel]) if this split touches dist >= max_rel. */
    if ((q_pos - split_beg) >= max_rel && tid < 16) {
        const float p_max = __bfloat162float(__ldg(rel_proj + static_cast<size_t>(tid) * rel_extent + max_rel));
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float rc = smem.sR[g][tid] * p_max;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                rc += __shfl_xor_sync(0x0000ffffu, rc, off);
            }
            if (tid == 0) smem.r_clamped[g] = rc;
        }
    }
    __syncthreads();

    const int lane = tid & 31;
    const int grp_id = tid / LANE_GROUP;
    const int sub_lane = lane & (LANE_GROUP - 1);
    const int d_base = sub_lane * 8;
    const uint32_t grp_mask = ((LANE_GROUP == 16) ? 0x0000ffffu : 0x000000ffu)
        << ((lane / LANE_GROUP) * LANE_GROUP);

    float q_reg[G_TILE][8];
    float o_acc[G_TILE][8];
    float m_run[G_TILE];
    float l_run[G_TILE];

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(b) * H + h_base + g) * DH + d_base;
        if constexpr (ALIGNED) {
            decode_bf16x8(load_u4_ldg(q_ptr), q_reg[g]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[g][i] = __bfloat162float(__ldg(q_ptr + i));
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_reg[g][i] *= scale_log2;
            o_acc[g][i] = 0.0f;
        }
        m_run[g] = -FLT_MAX;
        l_run[g] = 0.0f;
    }

    const __nv_bfloat16* k_head = K_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_seq * DH + d_base;
    const __nv_bfloat16* v_head = V_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_seq * DH + d_base;

    /* Iterate 64-key tiles from split_end downward so d_base = q_pos - (k_hi - 1) is ascending & aligned. */
    for (int k_hi = split_end; k_hi > split_beg; k_hi -= TILE_K) {
        const int k_tile = (k_hi - TILE_K > split_beg) ? (k_hi - TILE_K) : split_beg;
        const int d_base_rel = q_pos - (k_hi - 1);
        const bool tile_clamped = (d_base_rel >= max_rel);

        if (!tile_clamped) {
            const int pc = tid >> 3;         /* 0..15 */
            const int ps8 = tid & 7;         /* 0..7  */
            const int ps0 = ps8 << 3;        /* 0..56 */
            const __nv_bfloat16* p_row = rel_proj + static_cast<size_t>(pc) * rel_extent;
            if (rel_aligned && ((d_base_rel & 7) == 0) && (d_base_rel + TILE_K - 1 <= max_rel)) {
                store_u4(&smem.sP[pc][ps0], load_u4_ldg(p_row + d_base_rel + ps0));
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int dv = d_base_rel + ps0 + j;
                    const int src_d = (dv < max_rel) ? dv : max_rel;
                    smem.sP[pc][ps0 + j] = __ldg(p_row + src_d);
                }
            }
            __syncthreads();

            if (tid < TILE_K) {
                float rb[G_TILE];
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) rb[g] = 0.0f;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const float pv = __bfloat162float(smem.sP[c][tid]);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        rb[g] = fmaf(smem.sR[g][c], pv, rb[g]);
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) smem.s_rbias[g][tid] = rb[g];
            }
            __syncthreads();
        }

        for (int k = k_tile + grp_id; k < k_hi; k += NUM_GROUPS) {
            const __nv_bfloat16* k_ptr = k_head + static_cast<size_t>(k) * DH;
            const __nv_bfloat16* v_ptr = v_head + static_cast<size_t>(k) * DH;
            const int s_idx = (k_hi - 1) - k;

            /* Issue both K and V loads packed (8 regs total instead of 16 FP32 regs)
             * to preserve MLP while eliminating register spills on sm_90a & sm_120a. */
            float dots[G_TILE];
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) dots[g] = 0.0f;

            if constexpr (ALIGNED) {
                const uint4 k_raw_v = load_u4_ldg(k_ptr);
                const uint4 v_raw_v = load_u4_ldg(v_ptr);
                const BF16x8 kw = u4_to_bf16x8(k_raw_v);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 kf2 = __bfloat1622float2(kw.p[i]);
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        dots[g] = fmaf(q_reg[g][i * 2 + 0], kf2.x, dots[g]);
                        dots[g] = fmaf(q_reg[g][i * 2 + 1], kf2.y, dots[g]);
                    }
                }
                const BF16x8 vw = u4_to_bf16x8(v_raw_v);
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float dot = dots[g];
                    #pragma unroll
                    for (int off = LANE_GROUP / 2; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(grp_mask, dot, off);
                    }
                    const float rbias = tile_clamped ? smem.r_clamped[g] : smem.s_rbias[g][s_idx];
                    dot += rbias;

                    float alpha = 1.0f;
                    float p = 1.0f;
                    if (l_run[g] == 0.0f) {
                        m_run[g] = dot;
                        l_run[g] = 1.0f;
                        alpha = 0.0f;
                    } else if (dot > m_run[g]) {
                        alpha = fast_exp2f(m_run[g] - dot);
                        m_run[g] = dot;
                        l_run[g] = fmaf(l_run[g], alpha, 1.0f);
                    } else {
                        p = fast_exp2f(dot - m_run[g]);
                        l_run[g] += p;
                    }

                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 vf2 = __bfloat1622float2(vw.p[i]);
                        o_acc[g][i * 2 + 0] = fmaf(o_acc[g][i * 2 + 0], alpha, p * vf2.x);
                        o_acc[g][i * 2 + 1] = fmaf(o_acc[g][i * 2 + 1], alpha, p * vf2.y);
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float kvi = __bfloat162float(__ldg(k_ptr + i));
                    #pragma unroll
                    for (int g = 0; g < G_TILE; ++g) {
                        dots[g] = fmaf(q_reg[g][i], kvi, dots[g]);
                    }
                }
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float dot = dots[g];
                    #pragma unroll
                    for (int off = LANE_GROUP / 2; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(grp_mask, dot, off);
                    }
                    const float rbias = tile_clamped ? smem.r_clamped[g] : smem.s_rbias[g][s_idx];
                    dot += rbias;

                    float alpha = 1.0f;
                    float p = 1.0f;
                    if (l_run[g] == 0.0f) {
                        m_run[g] = dot;
                        l_run[g] = 1.0f;
                        alpha = 0.0f;
                    } else if (dot > m_run[g]) {
                        alpha = fast_exp2f(m_run[g] - dot);
                        m_run[g] = dot;
                        l_run[g] = fmaf(l_run[g], alpha, 1.0f);
                    } else {
                        p = fast_exp2f(dot - m_run[g]);
                        l_run[g] += p;
                    }

                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float vvi = __bfloat162float(__ldg(v_ptr + i));
                        o_acc[g][i] = fmaf(o_acc[g][i], alpha, p * vvi);
                    }
                }
            }
        }

        if (!tile_clamped && k_tile > split_beg && (q_pos - (k_tile - 1)) < max_rel) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (sub_lane == 0) {
            smem.m[grp_id] = m_run[g];
            smem.l[grp_id] = l_run[g];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem.o[grp_id][d_base + i] = o_acc[g][i];
        }
        __syncthreads();

        const int h = h_base + g;
        if (tid == 0) {
            float m_tot = -FLT_MAX;
            bool has_any = false;
            #pragma unroll
            for (int r = 0; r < NUM_GROUPS; ++r) {
                if (smem.l[r] > 0.0f) {
                    if (!has_any || smem.m[r] > m_tot) {
                        m_tot = smem.m[r];
                        has_any = true;
                    }
                }
            }
            float l_tot = 0.0f;
            #pragma unroll
            for (int r = 0; r < NUM_GROUPS; ++r) {
                if (smem.l[r] > 0.0f) {
                    const float wr = fast_exp2f(smem.m[r] - m_tot);
                    smem.w[r] = wr;
                    l_tot = fmaf(smem.l[r], wr, l_tot);
                } else {
                    smem.w[r] = 0.0f;
                }
            }
            smem.m_tot = has_any ? m_tot : -FLT_MAX;
            if constexpr (DIRECT_OUT) {
                const float sk = __bfloat162float(__ldg(sink + static_cast<size_t>(b) * H + h));
                smem.l_tot = has_any ? compute_sink_scale_log2(m_tot, l_tot, sk) : 0.0f;
            } else {
                smem.l_tot = l_tot;
            }
        }
        __syncthreads();

        if constexpr (DIRECT_OUT) {
            const float out_scale = smem.l_tot;
            if (tid < DH) {
                float acc = 0.0f;
                #pragma unroll
                for (int r = 0; r < NUM_GROUPS; ++r) {
                    const float wr = smem.w[r];
                    if (wr != 0.0f) acc = fmaf(smem.o[r][tid], wr, acc);
                }
                O_direct[(static_cast<size_t>(b) * H + h) * DH + tid] =
                    __float2bfloat16_rn(acc * out_scale);
            }
        } else {
            const size_t ml_idx = (static_cast<size_t>(b) * H + h) * num_splits + split_idx;
            if (tid == 0) {
                m_part[ml_idx] = smem.m_tot;
                l_part[ml_idx] = smem.l_tot;
            }
            if (tid < DH) {
                float acc = 0.0f;
                #pragma unroll
                for (int r = 0; r < NUM_GROUPS; ++r) {
                    const float wr = smem.w[r];
                    if (wr != 0.0f) acc = fmaf(smem.o[r][tid], wr, acc);
                }
                O_part[ml_idx * DH + tid] = acc;
            }
        }
        if (g + 1 < G_TILE) {
            __syncthreads();
        }
    }
}

/* Generic d_rel >= 1 Stage 1 fallback (shares exact Stage 2 sink combiner). */
template <int DH, int BLOCK_THREADS, bool ALIGNED, bool DIRECT_OUT>
__global__ void __launch_bounds__(BLOCK_THREADS) k_rpb_decode_stage1_generic_rel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const __nv_bfloat16* __restrict__ R_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ kv_lens_dev,
    int kv_len_scalar,
    __nv_bfloat16* __restrict__ O_direct,
    float* __restrict__ O_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int H,
    int Hkv,
    int d_rel,
    int rel_extent,
    int max_seq,
    int window_size,
    int num_splits,
    int chunk,
    float scale_log2
) {
    constexpr int LANE_GROUP = DH / 8;
    constexpr int NUM_GROUPS = BLOCK_THREADS / LANE_GROUP;

    struct __align__(16) SmemGeneric {
        float o[NUM_GROUPS][DH];
        float m[NUM_GROUPS];
        float l[NUM_GROUPS];
        float w[NUM_GROUPS];
        float m_tot;
        float l_tot;
    };
    __shared__ SmemGeneric smem;

    const int split_idx = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int hkv = h / (H / Hkv);

    int kv_len = (kv_lens_dev != nullptr) ? __ldg(kv_lens_dev + b) : kv_len_scalar;
    if (kv_len > max_seq) kv_len = max_seq;
    if (kv_len < 0) kv_len = 0;

    const int k_start = (window_size > 0 && kv_len > window_size) ? (kv_len - window_size) : 0;
    const int64_t end64 = static_cast<int64_t>(kv_len) - static_cast<int64_t>(split_idx) * chunk;
    const int64_t beg64 = end64 - static_cast<int64_t>(chunk);
    const int split_end = (end64 > static_cast<int64_t>(k_start)) ? static_cast<int>(end64) : k_start;
    const int split_beg = (beg64 > static_cast<int64_t>(k_start)) ? static_cast<int>(beg64) : k_start;

    const int tid = static_cast<int>(threadIdx.x);
    if (split_beg >= split_end) {
        if constexpr (!DIRECT_OUT) {
            if (tid == 0) {
                const size_t ml_idx = (static_cast<size_t>(b) * H + h) * num_splits + split_idx;
                m_part[ml_idx] = -FLT_MAX;
                l_part[ml_idx] = 0.0f;
            }
        } else if (tid < DH) {
            O_direct[(static_cast<size_t>(b) * H + h) * DH + tid] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const int lane = tid & 31;
    const int grp_id = tid / LANE_GROUP;
    const int sub_lane = lane & (LANE_GROUP - 1);
    const int d_base = sub_lane * 8;
    const uint32_t grp_mask = ((LANE_GROUP == 16) ? 0x0000ffffu : 0x000000ffu)
        << ((lane / LANE_GROUP) * LANE_GROUP);

    float q_reg[8];
    float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(b) * H + h) * DH + d_base;
    if constexpr (ALIGNED) {
        decode_bf16x8(load_u4_ldg(q_ptr), q_reg);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_reg[i] = __bfloat162float(__ldg(q_ptr + i));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) q_reg[i] *= scale_log2;

    const __nv_bfloat16* r_row = R_in + (static_cast<size_t>(b) * H + h) * d_rel;
    const __nv_bfloat16* k_head = K_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_seq * DH + d_base;
    const __nv_bfloat16* v_head = V_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_seq * DH + d_base;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    const int q_pos = kv_len - 1;
    const int max_rel = rel_extent - 1;

    for (int k = split_beg + grp_id; k < split_end; k += NUM_GROUPS) {
        float kf[8], vf[8];
        const __nv_bfloat16* k_ptr = k_head + static_cast<size_t>(k) * DH;
        const __nv_bfloat16* v_ptr = v_head + static_cast<size_t>(k) * DH;
        if constexpr (ALIGNED) {
            decode_bf16x8(load_u4_ldg(k_ptr), kf);
            decode_bf16x8(load_u4_ldg(v_ptr), vf);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kf[i] = __bfloat162float(__ldg(k_ptr + i));
                vf[i] = __bfloat162float(__ldg(v_ptr + i));
            }
        }

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], kf[i], dot);

        const int dist = q_pos - k;
        const int bucket = (dist < max_rel) ? dist : max_rel;
        float rbias = 0.0f;
        for (int c = sub_lane; c < d_rel; c += LANE_GROUP) {
            const float rv = __bfloat162float(__ldg(r_row + c));
            const float pv = __bfloat162float(__ldg(rel_proj + static_cast<size_t>(c) * rel_extent + bucket));
            rbias = fmaf(rv, pv, rbias);
        }
        dot = fmaf(rbias, kLog2e, dot);

        #pragma unroll
        for (int off = LANE_GROUP / 2; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(grp_mask, dot, off);
        }

        if (l_run == 0.0f) {
            m_run = dot;
            l_run = 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[i] = vf[i];
        } else if (dot > m_run) {
            const float alpha = fast_exp2f(m_run - dot);
            m_run = dot;
            l_run = fmaf(l_run, alpha, 1.0f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[i] = fmaf(o_acc[i], alpha, vf[i]);
        } else {
            const float p = fast_exp2f(dot - m_run);
            l_run += p;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_acc[i] = fmaf(o_acc[i], 1.0f, p * vf[i]);
        }
    }

    if (sub_lane == 0) {
        smem.m[grp_id] = m_run;
        smem.l[grp_id] = l_run;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) smem.o[grp_id][d_base + i] = o_acc[i];
    __syncthreads();

    if (tid == 0) {
        float m_tot = -FLT_MAX;
        bool has_any = false;
        #pragma unroll
        for (int r = 0; r < NUM_GROUPS; ++r) {
            if (smem.l[r] > 0.0f) {
                if (!has_any || smem.m[r] > m_tot) {
                    m_tot = smem.m[r];
                    has_any = true;
                }
            }
        }
        float l_tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < NUM_GROUPS; ++r) {
            if (smem.l[r] > 0.0f) {
                const float wr = fast_exp2f(smem.m[r] - m_tot);
                smem.w[r] = wr;
                l_tot = fmaf(smem.l[r], wr, l_tot);
            } else {
                smem.w[r] = 0.0f;
            }
        }
        smem.m_tot = has_any ? m_tot : -FLT_MAX;
        if constexpr (DIRECT_OUT) {
            const float sk = __bfloat162float(__ldg(sink + static_cast<size_t>(b) * H + h));
            smem.l_tot = has_any ? compute_sink_scale_log2(m_tot, l_tot, sk) : 0.0f;
        } else {
            smem.l_tot = l_tot;
        }
    }
    __syncthreads();

    if constexpr (DIRECT_OUT) {
        const float out_scale = smem.l_tot;
        if (tid < DH) {
            float acc = 0.0f;
            #pragma unroll
            for (int r = 0; r < NUM_GROUPS; ++r) {
                const float wr = smem.w[r];
                if (wr != 0.0f) acc = fmaf(smem.o[r][tid], wr, acc);
            }
            O_direct[(static_cast<size_t>(b) * H + h) * DH + tid] =
                __float2bfloat16_rn(acc * out_scale);
        }
    } else {
        const size_t ml_idx = (static_cast<size_t>(b) * H + h) * num_splits + split_idx;
        if (tid == 0) {
            m_part[ml_idx] = smem.m_tot;
            l_part[ml_idx] = smem.l_tot;
        }
        if (tid < DH) {
            float acc = 0.0f;
            #pragma unroll
            for (int r = 0; r < NUM_GROUPS; ++r) {
                const float wr = smem.w[r];
                if (wr != 0.0f) acc = fmaf(smem.o[r][tid], wr, acc);
            }
            O_part[ml_idx * DH + tid] = acc;
        }
    }
}

/* Stage 2: Exact Online Softmax Reduction + Attention Sink Fold -> BF16 O_out */
template <int DH>
__global__ void __launch_bounds__(DH) k_rpb_decode_stage2_sink(
    const float* __restrict__ O_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    const __nv_bfloat16* __restrict__ sink,
    __nv_bfloat16* __restrict__ O_out,
    int H,
    int num_splits
) {
    constexpr int kCacheSplits = 128;
    __shared__ float s_w[kCacheSplits];
    __shared__ float s_m_glob;
    __shared__ float s_out_scale;

    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int bh = b * H + h;
    const int d = static_cast<int>(threadIdx.x);

    const float* m_row = m_part + static_cast<size_t>(bh) * num_splits;
    const float* l_row = l_part + static_cast<size_t>(bh) * num_splits;
    const float* o_base = O_part + static_cast<size_t>(bh) * num_splits * DH;

    if (d < 32) {
        float m_loc = -FLT_MAX;
        bool any_loc = false;
        for (int s = d; s < num_splits; s += 32) {
            const float ls = __ldg(l_row + s);
            if (ls > 0.0f) {
                const float ms = __ldg(m_row + s);
                if (!any_loc || ms > m_loc) {
                    m_loc = ms;
                    any_loc = true;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m_loc, off);
            const int oany = __shfl_xor_sync(0xffffffffu, any_loc ? 1 : 0, off);
            if (oany && (!any_loc || om > m_loc)) {
                m_loc = om;
                any_loc = true;
            }
        }
        const float m_glob = any_loc ? m_loc : -FLT_MAX;
        if (d == 0) s_m_glob = m_glob;

        float l_loc = 0.0f;
        for (int s = d; s < num_splits; s += 32) {
            const float ls = __ldg(l_row + s);
            float ws = 0.0f;
            if (ls > 0.0f && any_loc) {
                ws = fast_exp2f(__ldg(m_row + s) - m_glob);
                l_loc = fmaf(ls, ws, l_loc);
            }
            if (s < kCacheSplits) s_w[s] = ws;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_loc += __shfl_xor_sync(0xffffffffu, l_loc, off);
        }
        if (d == 0) {
            const float sk = __bfloat162float(__ldg(sink + bh));
            s_out_scale = any_loc ? compute_sink_scale_log2(m_glob, l_loc, sk) : 0.0f;
        }
    }
    __syncthreads();

    if (d < DH) {
        const float m_glob = s_m_glob;
        const float out_scale = s_out_scale;
        float acc = 0.0f;
        const int lim_cached = (num_splits < kCacheSplits) ? num_splits : kCacheSplits;
        for (int s = 0; s < lim_cached; ++s) {
            const float ws = s_w[s];
            if (ws != 0.0f) {
                acc = fmaf(__ldg(o_base + static_cast<size_t>(s) * DH + d), ws, acc);
            }
        }
        for (int s = kCacheSplits; s < num_splits; ++s) {
            const float ls = __ldg(l_row + s);
            if (ls > 0.0f) {
                const float ws = fast_exp2f(__ldg(m_row + s) - m_glob);
                acc = fmaf(__ldg(o_base + static_cast<size_t>(s) * DH + d), ws, acc);
            }
        }
        O_out[static_cast<size_t>(bh) * DH + d] = __float2bfloat16_rn(acc * out_scale);
    }
}

template <int DH, int G_TILE>
static inline void launch_rpb_decode_drel16_typed(
    cudaStream_t s,
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K,
    const __nv_bfloat16* V,
    const __nv_bfloat16* R,
    const __nv_bfloat16* rel_proj,
    const __nv_bfloat16* sink,
    const int32_t* kv_lens_dev,
    int kv_len_scalar,
    __nv_bfloat16* O_bf16,
    float* O_part,
    float* m_part,
    float* l_part,
    int B,
    int H,
    int Hkv,
    int rel_extent,
    int max_seq,
    int window_size,
    int num_splits,
    int chunk,
    bool aligned,
    float scale_log2
) {
    const int groups_per_kv = (H / Hkv) / G_TILE;
    const dim3 grid(static_cast<unsigned>(num_splits),
                    static_cast<unsigned>(Hkv * groups_per_kv),
                    static_cast<unsigned>(B));
    if (num_splits == 1) {
        if (aligned) {
            k_rpb_decode_stage1_drel16<DH, G_TILE, 128, true, true><<<grid, 128, 0, s>>>(
                Q, K, V, R, rel_proj, sink, kv_lens_dev, kv_len_scalar,
                O_bf16, nullptr, nullptr, nullptr,
                H, Hkv, rel_extent, max_seq, window_size, 1, groups_per_kv, chunk, scale_log2
            );
        } else {
            k_rpb_decode_stage1_drel16<DH, G_TILE, 128, false, true><<<grid, 128, 0, s>>>(
                Q, K, V, R, rel_proj, sink, kv_lens_dev, kv_len_scalar,
                O_bf16, nullptr, nullptr, nullptr,
                H, Hkv, rel_extent, max_seq, window_size, 1, groups_per_kv, chunk, scale_log2
            );
        }
    } else {
        if (aligned) {
            k_rpb_decode_stage1_drel16<DH, G_TILE, 128, true, false><<<grid, 128, 0, s>>>(
                Q, K, V, R, rel_proj, sink, kv_lens_dev, kv_len_scalar,
                nullptr, O_part, m_part, l_part,
                H, Hkv, rel_extent, max_seq, window_size, num_splits, groups_per_kv, chunk, scale_log2
            );
        } else {
            k_rpb_decode_stage1_drel16<DH, G_TILE, 128, false, false><<<grid, 128, 0, s>>>(
                Q, K, V, R, rel_proj, sink, kv_lens_dev, kv_len_scalar,
                nullptr, O_part, m_part, l_part,
                H, Hkv, rel_extent, max_seq, window_size, num_splits, groups_per_kv, chunk, scale_log2
            );
        }
        const dim3 grid2(static_cast<unsigned>(H), static_cast<unsigned>(B));
        k_rpb_decode_stage2_sink<DH><<<grid2, DH, 0, s>>>(
            O_part, m_part, l_part, sink, O_bf16, H, num_splits
        );
    }
}

template <int DH>
static inline void launch_rpb_decode_generic_typed(
    cudaStream_t s,
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K,
    const __nv_bfloat16* V,
    const __nv_bfloat16* R,
    const __nv_bfloat16* rel_proj,
    const __nv_bfloat16* sink,
    const int32_t* kv_lens_dev,
    int kv_len_scalar,
    __nv_bfloat16* O_bf16,
    float* O_part,
    float* m_part,
    float* l_part,
    int B,
    int H,
    int Hkv,
    int d_rel,
    int rel_extent,
    int max_seq,
    int window_size,
    int num_splits,
    int chunk,
    bool aligned,
    float scale_log2
) {
    const dim3 grid(static_cast<unsigned>(num_splits),
                    static_cast<unsigned>(H),
                    static_cast<unsigned>(B));
    if (num_splits == 1) {
        if (aligned) {
            k_rpb_decode_stage1_generic_rel<DH, 128, true, true><<<grid, 128, 0, s>>>(
                Q, K, V, R, rel_proj, sink, kv_lens_dev, kv_len_scalar,
                O_bf16, nullptr, nullptr, nullptr,
                H, Hkv, d_rel, rel_extent, max_seq, window_size, 1, chunk, scale_log2
            );
        } else {
            k_rpb_decode_stage1_generic_rel<DH, 128, false, true><<<grid, 128, 0, s>>>(
                Q, K, V, R, rel_proj, sink, kv_lens_dev, kv_len_scalar,
                O_bf16, nullptr, nullptr, nullptr,
                H, Hkv, d_rel, rel_extent, max_seq, window_size, 1, chunk, scale_log2
            );
        }
    } else {
        if (aligned) {
            k_rpb_decode_stage1_generic_rel<DH, 128, true, false><<<grid, 128, 0, s>>>(
                Q, K, V, R, rel_proj, sink, kv_lens_dev, kv_len_scalar,
                nullptr, O_part, m_part, l_part,
                H, Hkv, d_rel, rel_extent, max_seq, window_size, num_splits, chunk, scale_log2
            );
        } else {
            k_rpb_decode_stage1_generic_rel<DH, 128, false, false><<<grid, 128, 0, s>>>(
                Q, K, V, R, rel_proj, sink, kv_lens_dev, kv_len_scalar,
                nullptr, O_part, m_part, l_part,
                H, Hkv, d_rel, rel_extent, max_seq, window_size, num_splits, chunk, scale_log2
            );
        }
        const dim3 grid2(static_cast<unsigned>(H), static_cast<unsigned>(B));
        k_rpb_decode_stage2_sink<DH><<<grid2, DH, 0, s>>>(
            O_part, m_part, l_part, sink, O_bf16, H, num_splits
        );
    }
}

/* ===========================================================================
 * 5. Stateful Single-Token MultiScaleEngramBank Lookup (S_new = 1)
 *    Matches osai_inkling_engram_gather_fwd bit-for-bit (uint64 wrap math).
 * =========================================================================== */

template <bool VEC8>
__global__ void __launch_bounds__(256) k_engram_step(
    const uint32_t* __restrict__ tok_ids,
    uint32_t* __restrict__ prev2_ids,
    const __nv_bfloat16* __restrict__ tab_bi,
    const __nv_bfloat16* __restrict__ tab_tri,
    const __nv_bfloat16* __restrict__ tab_skip,
    __nv_bfloat16* __restrict__ out,
    int B,
    uint64_t mask,
    int d_head
) {
    /* 1 warp per batch sequence item b -> race-free prev2 update after __syncwarp(). */
    constexpr int WARPS_PER_CTA = 8;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int b = static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp;
    if (b >= B) return;

    const uint64_t x0 = static_cast<uint64_t>(__ldg(tok_ids + b));
    const uint64_t x2 = static_cast<uint64_t>(prev2_ids[static_cast<size_t>(b) * 2u + 0u]);
    const uint64_t x1 = static_cast<uint64_t>(prev2_ids[static_cast<size_t>(b) * 2u + 1u]);

    const uint32_t h_bi   = static_cast<uint32_t>(((x0 * 1000003ULL) ^ (x1 * 9176ULL + 17ULL)) & mask);
    const uint32_t h_tri  = static_cast<uint32_t>(((x0 * 1000003ULL) ^ (x1 * 9176ULL) ^ (x2 * 1315423911ULL + 31ULL)) & mask);
    const uint32_t h_skip = static_cast<uint32_t>(((x0 * 2654435761ULL) ^ (x2 * 2246822519ULL + 53ULL)) & mask);

    const size_t dh = static_cast<size_t>(d_head);
    __nv_bfloat16* dst = out + static_cast<size_t>(b) * dh * 3u;
    if constexpr (VEC8) {
        const int dh8 = d_head >> 3;
        for (int j = lane; j < dh8; j += 32) {
            const size_t j8 = static_cast<size_t>(j) << 3;
            store_u4(dst + j8, load_u4_ldg(tab_bi + static_cast<size_t>(h_bi) * dh + j8));
            store_u4(dst + dh + j8, load_u4_ldg(tab_tri + static_cast<size_t>(h_tri) * dh + j8));
            store_u4(dst + 2u * dh + j8, load_u4_ldg(tab_skip + static_cast<size_t>(h_skip) * dh + j8));
        }
    } else {
        for (int j = lane; j < d_head; j += 32) {
            dst[j] = __ldg(tab_bi + static_cast<size_t>(h_bi) * dh + j);
            dst[dh + j] = __ldg(tab_tri + static_cast<size_t>(h_tri) * dh + j);
            dst[2u * dh + j] = __ldg(tab_skip + static_cast<size_t>(h_skip) * dh + j);
        }
    }

    __syncwarp();
    if (lane == 0) {
        prev2_ids[static_cast<size_t>(b) * 2u + 0u] = static_cast<uint32_t>(x1);
        prev2_ids[static_cast<size_t>(b) * 2u + 1u] = static_cast<uint32_t>(x0);
    }
}

__global__ void __launch_bounds__(256) k_engram_prefill_hist(
    const uint32_t* __restrict__ prompt_ids,
    uint32_t* __restrict__ prev2_ids,
    int B,
    int T
) {
    const int b = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (b >= B) return;
    const size_t row = static_cast<size_t>(b) * static_cast<size_t>(T);
    const uint32_t p2 = (T >= 2) ? __ldg(prompt_ids + row + static_cast<size_t>(T - 2)) : 0u;
    const uint32_t p1 = (T >= 1) ? __ldg(prompt_ids + row + static_cast<size_t>(T - 1)) : 0u;
    prev2_ids[static_cast<size_t>(b) * 2u + 0u] = p2;
    prev2_ids[static_cast<size_t>(b) * 2u + 1u] = p1;
}

} // namespace

/* ===========================================================================
 * Public C-ABI Entrypoints
 * =========================================================================== */

extern "C" int osai_inkling_sconv_static_step(
    void* ctx_stream,
    const void* x_bf16,
    const void* w_f32,
    void* hist_bf16,
    void* y_bf16,
    int B,
    int C
) {
    if (!x_bf16 || !w_f32 || !hist_bf16 || !y_bf16) return -1;
    if (B <= 0 || C <= 0) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const bool vec8_ok = ((C & 7) == 0) &&
                         is_aligned16(x_bf16) && is_aligned16(w_f32) &&
                         is_aligned16(hist_bf16) && is_aligned16(y_bf16);
    if (vec8_ok) {
        const int C8 = C >> 3;
        const int64_t total = static_cast<int64_t>(B) * C8;
        const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        k_sconv_static_step_vec8<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const float4*>(w_f32),
            static_cast<__nv_bfloat16*>(hist_bf16),
            static_cast<__nv_bfloat16*>(y_bf16),
            B, C8
        );
    } else {
        const int64_t total = static_cast<int64_t>(B) * C;
        const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        k_sconv_static_step_scalar<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const float*>(w_f32),
            static_cast<__nv_bfloat16*>(hist_bf16),
            static_cast<__nv_bfloat16*>(y_bf16),
            B, C
        );
    }
    return check_launch();
}

extern "C" int osai_inkling_sconv_static_prefill_hist(
    void* ctx_stream,
    const void* x_bf16,
    void* hist_bf16,
    int B,
    int T,
    int C
) {
    if (!hist_bf16 || B <= 0 || T < 0 || C <= 0) return -1;
    if (T > 0 && !x_bf16) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const bool vec8_ok = ((C & 7) == 0) &&
                         (T == 0 || is_aligned16(x_bf16)) &&
                         is_aligned16(hist_bf16);
    if (vec8_ok) {
        const int C8 = C >> 3;
        const int64_t total = static_cast<int64_t>(B) * 3 * C8;
        const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        k_sconv_static_prefill_hist_vec8<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<__nv_bfloat16*>(hist_bf16),
            B, T, C8
        );
    } else {
        const int64_t total = static_cast<int64_t>(B) * 3 * C;
        const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        k_sconv_static_prefill_hist_scalar<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<__nv_bfloat16*>(hist_bf16),
            B, T, C
        );
    }
    return check_launch();
}

extern "C" int osai_inkling_sconv_dyn_step(
    void* ctx_stream,
    const void* x_bf16,
    const void* static_w_bf16,
    const void* dw_dyn_bf16,
    void* hist_bf16,
    void* y_bf16,
    int B,
    int Hkv,
    int Dh
) {
    if (!x_bf16 || !static_w_bf16 || !dw_dyn_bf16 || !hist_bf16 || !y_bf16) return -1;
    if (B <= 0 || Hkv <= 0 || Dh <= 0) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const bool vec8_ok = ((Dh & 7) == 0) &&
                         is_aligned16(x_bf16) && is_aligned16(static_w_bf16) &&
                         is_aligned16(hist_bf16) && is_aligned16(y_bf16);
    if (vec8_ok) {
        const int Dh8 = Dh >> 3;
        const int64_t total = static_cast<int64_t>(B) * Hkv * Dh8;
        const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        k_sconv_dyn_step_vec8<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(static_w_bf16),
            static_cast<const __nv_bfloat16*>(dw_dyn_bf16),
            static_cast<__nv_bfloat16*>(hist_bf16),
            static_cast<__nv_bfloat16*>(y_bf16),
            B, Hkv, Dh8
        );
    } else {
        const int64_t total = static_cast<int64_t>(B) * Hkv * Dh;
        const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        k_sconv_dyn_step_scalar<<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(static_w_bf16),
            static_cast<const __nv_bfloat16*>(dw_dyn_bf16),
            static_cast<__nv_bfloat16*>(hist_bf16),
            static_cast<__nv_bfloat16*>(y_bf16),
            B, Hkv, Dh
        );
    }
    return check_launch();
}

extern "C" int osai_inkling_l2clip_decode_step(
    void* ctx_stream,
    const void* x_bf16,
    const void* scale_bf16,
    void* y_bf16,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int H,
    int Dh,
    float clip_thr,
    int use_log_tau,
    float log_alpha,
    float n_floor
) {
    if (!x_bf16 || !y_bf16) return -1;
    if (B <= 0 || H <= 0 || Dh <= 0) return -1;
    if (!(clip_thr > 0.0f) || !std::isfinite(clip_thr) || !std::isfinite(log_alpha)) return -1;
    const float eff_log_alpha = (use_log_tau != 0) ? log_alpha : 0.0f;
    if (eff_log_alpha > 0.0f && (!(n_floor > 0.0f) || !std::isfinite(n_floor))) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const int64_t total_rows = static_cast<int64_t>(B) * H;
    const bool has_scale = (scale_bf16 != nullptr);
    const bool aligned16 = is_aligned16(x_bf16) && is_aligned16(y_bf16) &&
                           (!has_scale || is_aligned16(scale_bf16));

    if (aligned16 && Dh == 128) {
        const unsigned blocks = static_cast<unsigned>((total_rows + 7) / 8);
        if (has_scale) {
            k_l2clip_decode_vec8<128, true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<__nv_bfloat16*>(y_bf16),
                pos_dev, pos_scalar, total_rows, H, clip_thr, eff_log_alpha, n_floor
            );
        } else {
            k_l2clip_decode_vec8<128, false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<__nv_bfloat16*>(y_bf16),
                pos_dev, pos_scalar, total_rows, H, clip_thr, eff_log_alpha, n_floor
            );
        }
    } else if (aligned16 && Dh == 16) {
        const unsigned blocks = static_cast<unsigned>((total_rows + 63) / 64);
        if (has_scale) {
            k_l2clip_decode_vec8<16, true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<__nv_bfloat16*>(y_bf16),
                pos_dev, pos_scalar, total_rows, H, clip_thr, eff_log_alpha, n_floor
            );
        } else {
            k_l2clip_decode_vec8<16, false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<__nv_bfloat16*>(y_bf16),
                pos_dev, pos_scalar, total_rows, H, clip_thr, eff_log_alpha, n_floor
            );
        }
    } else {
        const unsigned blocks = static_cast<unsigned>((total_rows + 3) / 4);
        if (has_scale) {
            k_l2clip_decode_generic<true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<__nv_bfloat16*>(y_bf16),
                pos_dev, pos_scalar, total_rows, H, Dh, clip_thr, eff_log_alpha, n_floor
            );
        } else {
            k_l2clip_decode_generic<false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<__nv_bfloat16*>(y_bf16),
                pos_dev, pos_scalar, total_rows, H, Dh, clip_thr, eff_log_alpha, n_floor
            );
        }
    }
    return check_launch();
}

extern "C" int osai_inkling_kv_append_step(
    void* ctx_stream,
    const void* K_in_bf16,
    const void* V_in_bf16,
    void* K_cache_bf16,
    void* V_cache_bf16,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int Hkv,
    int Dh,
    int max_seq
) {
    if (!K_in_bf16 || !V_in_bf16 || !K_cache_bf16 || !V_cache_bf16) return -1;
    if (B <= 0 || S_new <= 0 || Hkv <= 0 || Dh <= 0 || max_seq <= 0) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const unsigned blocks = static_cast<unsigned>(B * S_new);
    const bool vec8_ok = ((Dh & 7) == 0) &&
                         is_aligned16(K_in_bf16) && is_aligned16(V_in_bf16) &&
                         is_aligned16(K_cache_bf16) && is_aligned16(V_cache_bf16);
    if (vec8_ok) {
        k_inkling_kv_append<true><<<blocks, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(K_in_bf16),
            static_cast<const __nv_bfloat16*>(V_in_bf16),
            static_cast<__nv_bfloat16*>(K_cache_bf16),
            static_cast<__nv_bfloat16*>(V_cache_bf16),
            pos_dev, pos_scalar, S_new, Hkv, Dh, max_seq
        );
    } else {
        k_inkling_kv_append<false><<<blocks, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(K_in_bf16),
            static_cast<const __nv_bfloat16*>(V_in_bf16),
            static_cast<__nv_bfloat16*>(K_cache_bf16),
            static_cast<__nv_bfloat16*>(V_cache_bf16),
            pos_dev, pos_scalar, S_new, Hkv, Dh, max_seq
        );
    }
    return check_launch();
}

extern "C" size_t osai_inkling_rpb_decode_scratch_bytes(
    int B,
    int H,
    int Dh,
    int num_splits
) {
    if (B <= 0 || H <= 0 || (Dh != 64 && Dh != 128)) return 0u;
    const int splits = (num_splits <= 0) ? 1 : num_splits;
    const size_t max_sz = static_cast<size_t>(-1);
    const size_t sb = static_cast<size_t>(B);
    const size_t sh = static_cast<size_t>(H);
    const size_t ss = static_cast<size_t>(splits);
    if (sb > max_sz / sh) return 0u;
    const size_t bh = sb * sh;
    if (bh > max_sz / ss) return 0u;
    const size_t bhs = bh * ss;
    const size_t sdh = static_cast<size_t>(Dh);
    if (bhs > max_sz / sdh) return 0u;
    const size_t o_raw = bhs * sdh;
    if (o_raw > max_sz - 63u || bhs > max_sz - 63u) return 0u;
    const size_t o_floats = align_up_64(o_raw);
    const size_t ml_floats = align_up_64(bhs);
    if (ml_floats > max_sz / 2u) return 0u;
    const size_t ml2 = 2u * ml_floats;
    if (o_floats > max_sz - ml2) return 0u;
    const size_t total_floats = o_floats + ml2;
    if (total_floats > max_sz / sizeof(float)) return 0u;
    const size_t total_bytes = total_floats * sizeof(float);
    if (total_bytes > max_sz - 255u) return 0u;
    return align_up_256(total_bytes);
}

extern "C" int osai_inkling_rpb_decode_gqa(
    void* ctx_stream,
    const void* Q_bf16,
    const void* K_cache_bf16,
    const void* V_cache_bf16,
    const void* R_bf16,
    const void* rel_proj_bf16,
    const void* sink_bf16,
    const int32_t* kv_lens_dev,
    int kv_len_scalar,
    void* O_bf16,
    float* scratch_f32,
    size_t scratch_bytes,
    int B,
    int H,
    int Hkv,
    int Dh,
    int d_rel,
    int rel_extent,
    int max_seq,
    int window_size,
    int num_splits
) {
    if (!Q_bf16 || !K_cache_bf16 || !V_cache_bf16 || !R_bf16 || !rel_proj_bf16 || !sink_bf16 || !O_bf16) {
        return -1;
    }
    if (B <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if ((Dh != 64 && Dh != 128) || d_rel <= 0 || rel_extent <= 0 || max_seq <= 0) return -1;

    const int splits = (num_splits <= 0) ? 1 : num_splits;
    const size_t needed = osai_inkling_rpb_decode_scratch_bytes(B, H, Dh, splits);
    if (splits > 1 && (needed == 0u || !scratch_f32 || scratch_bytes < needed)) return -2;

    float* o_part = nullptr;
    float* m_part = nullptr;
    float* l_part = nullptr;
    if (splits > 1) {
        const size_t bhs = static_cast<size_t>(B) * static_cast<size_t>(H) * static_cast<size_t>(splits);
        const size_t o_floats = align_up_64(bhs * static_cast<size_t>(Dh));
        const size_t ml_floats = align_up_64(bhs);
        o_part = scratch_f32;
        m_part = scratch_f32 + o_floats;
        l_part = m_part + ml_floats;
    }

    const int max_valid_span = (window_size > 0 && window_size < max_seq) ? window_size : max_seq;
    int chunk = (max_valid_span + splits - 1) / splits;
    if (kv_lens_dev == nullptr) {
        int clamped = (kv_len_scalar > max_seq) ? max_seq : kv_len_scalar;
        if (clamped < 0) clamped = 0;
        const int span = (window_size > 0 && clamped > window_size) ? window_size : clamped;
        chunk = (span > 0) ? ((span + splits - 1) / splits) : 1;
    }
    if (splits > 1 && chunk >= 16) {
        chunk = (chunk + 7) & ~7;
    }
    if (chunk <= 0) chunk = 1;

    const cudaStream_t s = as_stream(ctx_stream);
    const bool aligned = is_aligned16(Q_bf16) && is_aligned16(K_cache_bf16) && is_aligned16(V_cache_bf16);
    const float scale_log2 = rsqrtf(static_cast<float>(Dh)) * kLog2e;
    const auto* qp = static_cast<const __nv_bfloat16*>(Q_bf16);
    const auto* kp = static_cast<const __nv_bfloat16*>(K_cache_bf16);
    const auto* vp = static_cast<const __nv_bfloat16*>(V_cache_bf16);
    const auto* rp = static_cast<const __nv_bfloat16*>(R_bf16);
    const auto* pp = static_cast<const __nv_bfloat16*>(rel_proj_bf16);
    const auto* sp = static_cast<const __nv_bfloat16*>(sink_bf16);
    auto* op = static_cast<__nv_bfloat16*>(O_bf16);

    if (d_rel == 16) {
        const int gqa_ratio = H / Hkv;
        int g_tile = 1;
        if (splits == 1 && B * Hkv < 24) {
            g_tile = 1;
        } else if ((gqa_ratio % 4) == 0) {
            g_tile = 4;
        } else if ((gqa_ratio % 3) == 0) {
            g_tile = 3;
        } else if ((gqa_ratio % 2) == 0) {
            g_tile = 2;
        } else {
            g_tile = 1;
        }

        if (Dh == 64) {
            if (g_tile == 4) {
                launch_rpb_decode_drel16_typed<64, 4>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
            } else if (g_tile == 3) {
                launch_rpb_decode_drel16_typed<64, 3>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
            } else if (g_tile == 2) {
                launch_rpb_decode_drel16_typed<64, 2>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
            } else {
                launch_rpb_decode_drel16_typed<64, 1>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
            }
        } else {
            if (g_tile == 4) {
                launch_rpb_decode_drel16_typed<128, 4>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
            } else if (g_tile == 3) {
                launch_rpb_decode_drel16_typed<128, 3>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
            } else if (g_tile == 2) {
                launch_rpb_decode_drel16_typed<128, 2>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
            } else {
                launch_rpb_decode_drel16_typed<128, 1>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
            }
        }
    } else {
        if (Dh == 64) {
            launch_rpb_decode_generic_typed<64>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, d_rel, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
        } else {
            launch_rpb_decode_generic_typed<128>(s, qp, kp, vp, rp, pp, sp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, d_rel, rel_extent, max_seq, window_size, splits, chunk, aligned, scale_log2);
        }
    }
    return check_launch();
}

extern "C" int osai_inkling_engram_step(
    void* ctx_stream,
    const uint32_t* tok_ids_u32,
    uint32_t* prev2_ids_u32,
    const void* tab_bi_bf16,
    const void* tab_tri_bf16,
    const void* tab_skip_bf16,
    void* out_bf16,
    int B,
    int n_buckets,
    int d_head,
    int site_idx
) {
    (void)site_idx;
    if (!tok_ids_u32 || !prev2_ids_u32 || !tab_bi_bf16 || !tab_tri_bf16 || !tab_skip_bf16 || !out_bf16) {
        return -1;
    }
    if (B <= 0 || d_head <= 0 || !is_pow2_pos(n_buckets)) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const uint64_t mask = static_cast<uint64_t>(n_buckets - 1);
    const unsigned blocks = static_cast<unsigned>((B + 7) / 8);
    const bool vec8_ok = ((d_head & 7) == 0) &&
                         is_aligned16(tab_bi_bf16) && is_aligned16(tab_tri_bf16) &&
                         is_aligned16(tab_skip_bf16) && is_aligned16(out_bf16);
    if (vec8_ok) {
        k_engram_step<true><<<blocks, 256, 0, s>>>(
            tok_ids_u32, prev2_ids_u32,
            static_cast<const __nv_bfloat16*>(tab_bi_bf16),
            static_cast<const __nv_bfloat16*>(tab_tri_bf16),
            static_cast<const __nv_bfloat16*>(tab_skip_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            B, mask, d_head
        );
    } else {
        k_engram_step<false><<<blocks, 256, 0, s>>>(
            tok_ids_u32, prev2_ids_u32,
            static_cast<const __nv_bfloat16*>(tab_bi_bf16),
            static_cast<const __nv_bfloat16*>(tab_tri_bf16),
            static_cast<const __nv_bfloat16*>(tab_skip_bf16),
            static_cast<__nv_bfloat16*>(out_bf16),
            B, mask, d_head
        );
    }
    return check_launch();
}

extern "C" int osai_inkling_engram_prefill_hist(
    void* ctx_stream,
    const uint32_t* prompt_ids_u32,
    uint32_t* prev2_ids_u32,
    int B,
    int T
) {
    if (!prev2_ids_u32 || B <= 0 || T < 0) return -1;
    if (T > 0 && !prompt_ids_u32) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const unsigned blocks = static_cast<unsigned>((B + 255) / 256);
    k_engram_prefill_hist<<<blocks, 256, 0, s>>>(prompt_ids_u32, prev2_ids_u32, B, T);
    return check_launch();
}
