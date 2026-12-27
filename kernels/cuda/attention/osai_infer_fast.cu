#include "osai_infer_fast.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ===========================================================================
 * Track 2 Fast Inference Kernels (Zero stdlib containers/locks, Zero malloc,
 * Zero host sync, 100% CUDA-Graph safe, 0 spills on sm_90a & sm_120a)
 * =========================================================================== */

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kMinScale   = 1e-12f;
constexpr float kLog2e      = 1.44269504088896340736f;
constexpr float kInv2Pi     = 0.15915494309189533577f;
constexpr float k2PiHi      = 6.28318548202514648438f;
constexpr float k2PiLo      = -1.74845553146951718e-7f;
constexpr float kInv2Pow24  = 1.0f / 16777216.0f;

__host__ __device__ __forceinline__ bool is_aligned8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __forceinline__ bool host_is_nan(float x) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

__host__ __forceinline__ size_t align_up_64(size_t n) {
    return (n + 63u) & ~static_cast<size_t>(63u);
}

__host__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

__host__ __forceinline__ cudaStream_t as_stream(void* stream) {
    return static_cast<cudaStream_t>(stream);
}

__host__ __forceinline__ int check_launch() {
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

struct __align__(16) BF16x8 {
    __nv_bfloat162 p[4];
};

static_assert(sizeof(BF16x8) == 16, "BF16x8 must be 16 bytes");

__device__ __forceinline__ BF16x8 load_bf16x8_ldg(const __nv_bfloat16* ptr) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    BF16x8 out;
    std::memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const BF16x8& val) {
    uint4 raw;
    std::memcpy(&raw, &val, sizeof(raw));
    *reinterpret_cast<uint4*>(ptr) = raw;
}

__device__ __forceinline__ void decode_bf16x8(const BF16x8& v, float (&f)[8]) {
    const float2 f0 = __bfloat1622float2(v.p[0]);
    const float2 f1 = __bfloat1622float2(v.p[1]);
    const float2 f2 = __bfloat1622float2(v.p[2]);
    const float2 f3 = __bfloat1622float2(v.p[3]);
    f[0] = f0.x; f[1] = f0.y;
    f[2] = f1.x; f[3] = f1.y;
    f[4] = f2.x; f[5] = f2.y;
    f[6] = f3.x; f[7] = f3.y;
}

__device__ __forceinline__ void decode_uint4_bf16x8(uint4 raw, float (&f)[8]) {
    BF16x8 v;
    std::memcpy(&v, &raw, sizeof(raw));
    decode_bf16x8(v, f);
}

__device__ __forceinline__ BF16x8 encode_bf16x8(const float (&f)[8]) {
    BF16x8 out;
    out.p[0] = __floats2bfloat162_rn(f[0], f[1]);
    out.p[1] = __floats2bfloat162_rn(f[2], f[3]);
    out.p[2] = __floats2bfloat162_rn(f[4], f[5]);
    out.p[3] = __floats2bfloat162_rn(f[6], f[7]);
    return out;
}

__device__ __forceinline__ float2 decode_fp8x2_to_float2(uint16_t raw_x2) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw_x2), __NV_E4M3
    );
    __half2 h2;
    std::memcpy(&h2, &hr, sizeof(h2));
    return __half22float2(h2);
}

__device__ __forceinline__ float decode_fp8_to_float(uint8_t raw) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3
    );
    __half h;
    std::memcpy(&h, &hr, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ void decode_fp8x8_to_f32(uint2 raw, float (&f)[8]) {
    const float2 f0 = decode_fp8x2_to_float2(static_cast<uint16_t>(raw.x & 0xffffu));
    const float2 f1 = decode_fp8x2_to_float2(static_cast<uint16_t>(raw.x >> 16));
    const float2 f2 = decode_fp8x2_to_float2(static_cast<uint16_t>(raw.y & 0xffffu));
    const float2 f3 = decode_fp8x2_to_float2(static_cast<uint16_t>(raw.y >> 16));
    f[0] = f0.x; f[1] = f0.y;
    f[2] = f1.x; f[3] = f1.y;
    f[4] = f2.x; f[5] = f2.y;
    f[6] = f3.x; f[7] = f3.y;
}

__device__ __forceinline__ uint32_t encode_f32x4_to_fp8x4(
    float a, float b, float c, float d, float inv_scale
) {
    const uint32_t p0 = static_cast<uint32_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(a * inv_scale, b * inv_scale), __NV_SATFINITE, __NV_E4M3)
    );
    const uint32_t p1 = static_cast<uint32_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(c * inv_scale, d * inv_scale), __NV_SATFINITE, __NV_E4M3)
    );
    return p0 | (p1 << 16);
}

__device__ __forceinline__ uint2 encode_f32x8_to_fp8x8(const float (&f)[8], float inv_scale) {
    uint2 out;
    out.x = encode_f32x4_to_fp8x4(f[0], f[1], f[2], f[3], inv_scale);
    out.y = encode_f32x4_to_fp8x4(f[4], f[5], f[6], f[7], inv_scale);
    return out;
}

__device__ __forceinline__ uint32_t cvt_bf16x4_to_fp8x4(
    uint32_t lo_bf162, uint32_t hi_bf162, float inv_scale
) {
    __nv_bfloat162 b0, b1;
    std::memcpy(&b0, &lo_bf162, sizeof(b0));
    std::memcpy(&b1, &hi_bf162, sizeof(b1));
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    return encode_f32x4_to_fp8x4(f0.x, f0.y, f1.x, f1.y, inv_scale);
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

__device__ __forceinline__ float dot_f32x8_bf16x8_add(const float (&wf)[8], uint4 x_raw, float acc) {
    BF16x8 xv;
    std::memcpy(&xv, &x_raw, sizeof(xv));
    const float2 x0 = __bfloat1622float2(xv.p[0]);
    const float2 x1 = __bfloat1622float2(xv.p[1]);
    const float2 x2 = __bfloat1622float2(xv.p[2]);
    const float2 x3 = __bfloat1622float2(xv.p[3]);
    acc = fmaf(wf[0], x0.x, acc);
    acc = fmaf(wf[1], x0.y, acc);
    acc = fmaf(wf[2], x1.x, acc);
    acc = fmaf(wf[3], x1.y, acc);
    acc = fmaf(wf[4], x2.x, acc);
    acc = fmaf(wf[5], x2.y, acc);
    acc = fmaf(wf[6], x3.x, acc);
    acc = fmaf(wf[7], x3.y, acc);
    return acc;
}

__device__ __forceinline__ float dot_fp8x8_f32x8(uint2 w_raw, const float (&xf)[8]) {
    const float2 w0 = decode_fp8x2_to_float2(static_cast<uint16_t>(w_raw.x & 0xffffu));
    const float2 w1 = decode_fp8x2_to_float2(static_cast<uint16_t>(w_raw.x >> 16));
    const float2 w2 = decode_fp8x2_to_float2(static_cast<uint16_t>(w_raw.y & 0xffffu));
    const float2 w3 = decode_fp8x2_to_float2(static_cast<uint16_t>(w_raw.y >> 16));
    float dot = w0.x * xf[0];
    dot = fmaf(w0.y, xf[1], dot);
    dot = fmaf(w1.x, xf[2], dot);
    dot = fmaf(w1.y, xf[3], dot);
    dot = fmaf(w2.x, xf[4], dot);
    dot = fmaf(w2.y, xf[5], dot);
    dot = fmaf(w3.x, xf[6], dot);
    dot = fmaf(w3.y, xf[7], dot);
    return dot;
}

__device__ __forceinline__ uint2 load_uint2_cs(const uint2* ptr) {
#if defined(__CUDA_ARCH__)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float load_f32_cs(const float* ptr) {
#if defined(__CUDA_ARCH__)
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];"
                 : "=f"(v)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint4 load_uint4_cs(const uint4* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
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

__device__ __forceinline__ float fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float apply_softcap(float x, float softcap, float inv_sc) {
    return (softcap > 0.0f) ? (softcap * fast_tanhf(x * inv_sc)) : x;
}

/* Exact FP32 half-split RoPE matching osai_decode_attn.cu (Cody-Waite range reduction). */
__device__ __forceinline__ void rope_sincos_fp32(
    int pos, int d, int dh, float log2_theta, float& s_out, float& c_out
) {
    const float inv_dh = -2.0f / static_cast<float>(dh);
    const float inv_freq = exp2f(log2_theta * (static_cast<float>(d) * inv_dh));
    const float ang = static_cast<float>(pos) * inv_freq;
    const float q = rintf(ang * kInv2Pi);
    const float ang_r = fmaf(-q, k2PiLo, fmaf(-q, k2PiHi, ang));
    __sincosf(ang_r, &s_out, &c_out);
}

__device__ __forceinline__ void online_merge_exp2(float& m, float& s, float om, float os) {
    if (os <= 0.0f) return;
    if (s <= 0.0f) {
        m = om;
        s = os;
        return;
    }
    if (om > m) {
        s = fmaf(s, fast_exp2f(m - om), os);
        m = om;
    } else {
        s = fmaf(os, fast_exp2f(om - m), s);
    }
}

__device__ __forceinline__ void online_add_exp2(float& m, float& s, float x_log2) {
    if (s <= 0.0f) {
        m = x_log2;
        s = 1.0f;
    } else if (x_log2 > m) {
        s = fmaf(s, fast_exp2f(m - x_log2), 1.0f);
        m = x_log2;
    } else {
        s += fast_exp2f(x_log2 - m);
    }
}

__device__ __forceinline__ void warp_reduce_online_exp2(float& m, float& s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        online_merge_exp2(m, s, om, os);
    }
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

__device__ __forceinline__ void argmax_merge(float& bv, uint32_t& bi, float ov, uint32_t oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ __forceinline__ void warp_reduce_argmax(float& bv, uint32_t& bi) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        argmax_merge(bv, bi, ov, oi);
    }
}

__device__ __forceinline__ float compute_fp8_scale(float absmax) {
    return fmaxf(__fdiv_rn(absmax, kFp8E4M3Max), kMinScale);
}

/* Standard deterministic Philox-4x32-10 RNG matching osai_decode_attn.cu. */
__device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t lo0 = kM0 * c.x;
        const uint32_t hi0 = __umulhi(kM0, c.x);
        const uint32_t lo1 = kM1 * c.z;
        const uint32_t hi1 = __umulhi(kM1, c.z);
        c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += kW0;
        k.y += kW1;
    }
    return c;
}

__device__ __forceinline__ float u32_to_open_01(uint32_t r) {
    /* Strictly in (0, 1): [2^-25, 1 - 2^-25]. */
    return (static_cast<float>(r >> 8) + 0.5f) * kInv2Pow24;
}

/* ===========================================================================
 * 1a. Fused QKV Split + Half-Split FP32 RoPE + Dynamic FP8 E4M3FN KV Append
 * =========================================================================== */

template <int DH, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) k_kv_cache_append_rope_fp8_dh(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ Q_out,
    uint8_t* __restrict__ K_cache,
    float* __restrict__ K_scales,
    uint8_t* __restrict__ V_cache,
    float* __restrict__ V_scales,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int H,
    int Hkv,
    int max_seq,
    float log2_theta,
    int q_layout_bthd
) {
    static_assert(DH == 64 || DH == 128, "DH must be 64 or 128");
    constexpr int HALF = DH / 2;
    constexpr int LANE_GRP = HALF / 8; /* 4 for Dh=64, 8 for Dh=128 */
    constexpr int NUM_GRPS = BLOCK_THREADS / LANE_GRP;

    __shared__ float s_cos[HALF];
    __shared__ float s_sin[HALF];

    const int bs = blockIdx.x;
    if (bs >= B * S_new) return;
    const int b = bs / S_new;
    const int s = bs - b * S_new;
    const int pos_start = (pos_dev != nullptr) ? __ldg(pos_dev + b) : pos_scalar;
    const int pos = pos_start + s;

    if (threadIdx.x < HALF) {
        float sv, cv;
        rope_sincos_fp32(pos, threadIdx.x, DH, log2_theta, sv, cv);
        s_cos[threadIdx.x] = cv;
        s_sin[threadIdx.x] = sv;
    }
    __syncthreads();

    const int q_dim = H * DH;
    const int kv_dim = Hkv * DH;
    const int total_dim = q_dim + 2 * kv_dim;
    const __nv_bfloat16* row = qkv + static_cast<size_t>(bs) * total_dim;

    const int lane = threadIdx.x & 31;
    const int grp_id = threadIdx.x / LANE_GRP;
    const int sub_lane = lane & (LANE_GRP - 1);
    const int d0 = sub_lane << 3;
    const uint32_t grp_mask = ((1u << LANE_GRP) - 1u) << ((lane / LANE_GRP) * LANE_GRP);

    /* Q heads: exact FP32 RoPE -> BF16 uint4 stores */
    for (int h = grp_id; h < H; h += NUM_GRPS) {
        const __nv_bfloat16* src0 = row + h * DH + d0;
        const BF16x8 v0 = load_bf16x8_ldg(src0);
        const BF16x8 v1 = load_bf16x8_ldg(src0 + HALF);
        float f0[8], f1[8], o0[8], o1[8];
        decode_bf16x8(v0, f0);
        decode_bf16x8(v1, f1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float c = s_cos[d0 + i];
            const float sn = s_sin[d0 + i];
            o0[i] = fmaf(f0[i], c, -f1[i] * sn);
            o1[i] = fmaf(f0[i], sn, f1[i] * c);
        }
        const size_t q_off = q_layout_bthd
            ? (((static_cast<size_t>(b) * S_new + s) * H + h) * DH + d0)
            : (((static_cast<size_t>(b) * H + h) * S_new + s) * DH + d0);
        store_bf16x8(Q_out + q_off, encode_bf16x8(o0));
        store_bf16x8(Q_out + q_off + HALF, encode_bf16x8(o1));
    }

    if (static_cast<unsigned>(pos) >= static_cast<unsigned>(max_seq)) return;

    /* K & V heads: RoPE(K) + per-head-token dynamic FP8 E4M3FN quant with uint2 stores */
    for (int h = grp_id; h < Hkv; h += NUM_GRPS) {
        const __nv_bfloat16* ksrc = row + q_dim + h * DH + d0;
        const __nv_bfloat16* vsrc = row + q_dim + kv_dim + h * DH + d0;
        const size_t scale_idx = (static_cast<size_t>(b) * Hkv + h) * max_seq + pos;
        const size_t kv_off = scale_idx * DH + d0;

        float kf0[8], kf1[8], ko0[8], ko1[8];
        decode_bf16x8(load_bf16x8_ldg(ksrc), kf0);
        decode_bf16x8(load_bf16x8_ldg(ksrc + HALF), kf1);
        float k_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float c = s_cos[d0 + i];
            const float sn = s_sin[d0 + i];
            const float r0 = fmaf(kf0[i], c, -kf1[i] * sn);
            const float r1 = fmaf(kf0[i], sn, kf1[i] * c);
            ko0[i] = r0;
            ko1[i] = r1;
            k_amax = fmaxf(k_amax, fmaxf(fabsf(r0), fabsf(r1)));
        }
        #pragma unroll
        for (int off = LANE_GRP / 2; off > 0; off >>= 1) {
            k_amax = fmaxf(k_amax, __shfl_xor_sync(grp_mask, k_amax, off));
        }
        const float k_scale = compute_fp8_scale(k_amax);
        const float k_inv = __fdiv_rn(1.0f, k_scale);
        *reinterpret_cast<uint2*>(K_cache + kv_off) = encode_f32x8_to_fp8x8(ko0, k_inv);
        *reinterpret_cast<uint2*>(K_cache + kv_off + HALF) = encode_f32x8_to_fp8x8(ko1, k_inv);
        if (sub_lane == 0) {
            K_scales[scale_idx] = k_scale;
        }

        float vf0[8], vf1[8];
        decode_bf16x8(load_bf16x8_ldg(vsrc), vf0);
        decode_bf16x8(load_bf16x8_ldg(vsrc + HALF), vf1);
        float v_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v_amax = fmaxf(v_amax, fmaxf(fabsf(vf0[i]), fabsf(vf1[i])));
        }
        #pragma unroll
        for (int off = LANE_GRP / 2; off > 0; off >>= 1) {
            v_amax = fmaxf(v_amax, __shfl_xor_sync(grp_mask, v_amax, off));
        }
        const float v_scale = compute_fp8_scale(v_amax);
        const float v_inv = __fdiv_rn(1.0f, v_scale);
        *reinterpret_cast<uint2*>(V_cache + kv_off) = encode_f32x8_to_fp8x8(vf0, v_inv);
        *reinterpret_cast<uint2*>(V_cache + kv_off + HALF) = encode_f32x8_to_fp8x8(vf1, v_inv);
        if (sub_lane == 0) {
            V_scales[scale_idx] = v_scale;
        }
    }
}

/* Generic fallback for arbitrary even Dh <= 256 or unaligned pointers. */
__global__ void __launch_bounds__(256) k_kv_cache_append_rope_fp8_generic(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ Q_out,
    uint8_t* __restrict__ K_cache,
    float* __restrict__ K_scales,
    uint8_t* __restrict__ V_cache,
    float* __restrict__ V_scales,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int H,
    int Hkv,
    int Dh,
    int max_seq,
    float log2_theta,
    int q_layout_bthd
) {
    __shared__ float s_cos[128];
    __shared__ float s_sin[128];

    const int bs = blockIdx.x;
    if (bs >= B * S_new) return;
    const int b = bs / S_new;
    const int s = bs - b * S_new;
    const int pos_start = (pos_dev != nullptr) ? __ldg(pos_dev + b) : pos_scalar;
    const int pos = pos_start + s;
    const int half = Dh >> 1;

    if (threadIdx.x < half) {
        float sv, cv;
        rope_sincos_fp32(pos, threadIdx.x, Dh, log2_theta, sv, cv);
        s_cos[threadIdx.x] = cv;
        s_sin[threadIdx.x] = sv;
    }
    __syncthreads();

    const int q_dim = H * Dh;
    const int kv_dim = Hkv * Dh;
    const int total_dim = q_dim + 2 * kv_dim;
    const __nv_bfloat16* row = qkv + static_cast<size_t>(bs) * total_dim;

    for (int idx = threadIdx.x; idx < H * half; idx += blockDim.x) {
        const int h = idx / half;
        const int d = idx - h * half;
        const float c = s_cos[d];
        const float sn = s_sin[d];
        const float x0 = __bfloat162float(__ldg(row + h * Dh + d));
        const float x1 = __bfloat162float(__ldg(row + h * Dh + d + half));
        const size_t q_off = q_layout_bthd
            ? (((static_cast<size_t>(b) * S_new + s) * H + h) * Dh)
            : (((static_cast<size_t>(b) * H + h) * S_new + s) * Dh);
        Q_out[q_off + d] = __float2bfloat16_rn(fmaf(x0, c, -x1 * sn));
        Q_out[q_off + d + half] = __float2bfloat16_rn(fmaf(x0, sn, x1 * c));
    }

    if (static_cast<unsigned>(pos) >= static_cast<unsigned>(max_seq)) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = blockDim.x >> 5;

    for (int h = warp; h < Hkv; h += num_warps) {
        const __nv_bfloat16* ksrc = row + q_dim + h * Dh;
        const __nv_bfloat16* vsrc = row + q_dim + kv_dim + h * Dh;
        const size_t scale_idx = (static_cast<size_t>(b) * Hkv + h) * max_seq + pos;
        const size_t kv_off = scale_idx * Dh;

        float k_amax = 0.0f;
        float v_amax = 0.0f;
        for (int d = lane; d < half; d += 32) {
            const float c = s_cos[d];
            const float sn = s_sin[d];
            const float k0 = __bfloat162float(__ldg(ksrc + d));
            const float k1 = __bfloat162float(__ldg(ksrc + d + half));
            const float r0 = fmaf(k0, c, -k1 * sn);
            const float r1 = fmaf(k0, sn, k1 * c);
            k_amax = fmaxf(k_amax, fmaxf(fabsf(r0), fabsf(r1)));

            const float v0 = __bfloat162float(__ldg(vsrc + d));
            const float v1 = __bfloat162float(__ldg(vsrc + d + half));
            v_amax = fmaxf(v_amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        k_amax = warp_reduce_max(k_amax);
        v_amax = warp_reduce_max(v_amax);

        const float k_scale = compute_fp8_scale(k_amax);
        const float v_scale = compute_fp8_scale(v_amax);
        const float k_inv = __fdiv_rn(1.0f, k_scale);
        const float v_inv = __fdiv_rn(1.0f, v_scale);
        if (lane == 0) {
            K_scales[scale_idx] = k_scale;
            V_scales[scale_idx] = v_scale;
        }
        for (int d = lane; d < half; d += 32) {
            const float c = s_cos[d];
            const float sn = s_sin[d];
            const float k0 = __bfloat162float(__ldg(ksrc + d));
            const float k1 = __bfloat162float(__ldg(ksrc + d + half));
            const float r0 = fmaf(k0, c, -k1 * sn);
            const float r1 = fmaf(k0, sn, k1 * c);
            K_cache[kv_off + d] = __nv_cvt_float_to_fp8(r0 * k_inv, __NV_SATFINITE, __NV_E4M3);
            K_cache[kv_off + d + half] = __nv_cvt_float_to_fp8(r1 * k_inv, __NV_SATFINITE, __NV_E4M3);

            const float v0 = __bfloat162float(__ldg(vsrc + d));
            const float v1 = __bfloat162float(__ldg(vsrc + d + half));
            V_cache[kv_off + d] = __nv_cvt_float_to_fp8(v0 * v_inv, __NV_SATFINITE, __NV_E4M3);
            V_cache[kv_off + d + half] = __nv_cvt_float_to_fp8(v1 * v_inv, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

/* ===========================================================================
 * 1b. Pre-rotated K/V -> Dynamic FP8 E4M3FN KV-Cache Append
 * =========================================================================== */

template <int DH, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) k_kv_cache_quant_append_fp8_dh(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    uint8_t* __restrict__ K_cache,
    float* __restrict__ K_scales,
    uint8_t* __restrict__ V_cache,
    float* __restrict__ V_scales,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int Hkv,
    int max_seq
) {
    static_assert(DH == 64 || DH == 128, "DH must be 64 or 128");
    constexpr int LANE_GRP = 8;
    constexpr int HEADS_PER_CTA = BLOCK_THREADS / LANE_GRP;
    constexpr int ELEMS_PER_THR = DH / LANE_GRP; /* 8 for Dh=64, 16 for Dh=128 */

    const int head_idx = blockIdx.x * HEADS_PER_CTA + (threadIdx.x / LANE_GRP);
    const int total_heads = B * S_new * Hkv;
    if (head_idx >= total_heads) return;

    const int h = head_idx % Hkv;
    const int bs = head_idx / Hkv;
    const int b = bs / S_new;
    const int s = bs - b * S_new;
    const int pos_start = (pos_dev != nullptr) ? __ldg(pos_dev + b) : pos_scalar;
    const int pos = pos_start + s;
    if (static_cast<unsigned>(pos) >= static_cast<unsigned>(max_seq)) return;

    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & (LANE_GRP - 1);
    const uint32_t grp_mask = 0xffu << ((lane / LANE_GRP) * LANE_GRP);

    const bool is_v = (blockIdx.y != 0);
    const __nv_bfloat16* src_base = is_v ? V_in : K_in;
    uint8_t* dst_base = is_v ? V_cache : K_cache;
    float* scl_base = is_v ? V_scales : K_scales;

    const size_t src_off = static_cast<size_t>(head_idx) * DH + sub_lane * ELEMS_PER_THR;
    const size_t scl_idx = (static_cast<size_t>(b) * Hkv + h) * max_seq + pos;
    const size_t dst_off = scl_idx * DH + sub_lane * ELEMS_PER_THR;

    if constexpr (ELEMS_PER_THR == 8) {
        float f[8];
        decode_bf16x8(load_bf16x8_ldg(src_base + src_off), f);
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
        #pragma unroll
        for (int off = LANE_GRP / 2; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(grp_mask, amax, off));
        }
        const float scale = compute_fp8_scale(amax);
        const float inv = __fdiv_rn(1.0f, scale);
        *reinterpret_cast<uint2*>(dst_base + dst_off) = encode_f32x8_to_fp8x8(f, inv);
        if (sub_lane == 0) scl_base[scl_idx] = scale;
    } else {
        float f0[8], f1[8];
        decode_bf16x8(load_bf16x8_ldg(src_base + src_off), f0);
        decode_bf16x8(load_bf16x8_ldg(src_base + src_off + 8), f1);
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax = fmaxf(amax, fmaxf(fabsf(f0[i]), fabsf(f1[i])));
        }
        #pragma unroll
        for (int off = LANE_GRP / 2; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(grp_mask, amax, off));
        }
        const float scale = compute_fp8_scale(amax);
        const float inv = __fdiv_rn(1.0f, scale);
        const uint2 lo = encode_f32x8_to_fp8x8(f0, inv);
        const uint2 hi = encode_f32x8_to_fp8x8(f1, inv);
        *reinterpret_cast<uint4*>(dst_base + dst_off) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        if (sub_lane == 0) scl_base[scl_idx] = scale;
    }
}

__global__ void __launch_bounds__(128) k_kv_cache_quant_append_fp8_generic(
    const __nv_bfloat16* __restrict__ K_in,
    const __nv_bfloat16* __restrict__ V_in,
    uint8_t* __restrict__ K_cache,
    float* __restrict__ K_scales,
    uint8_t* __restrict__ V_cache,
    float* __restrict__ V_scales,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int Hkv,
    int Dh,
    int max_seq
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int head_idx = blockIdx.x * 4 + warp;
    const int total_heads = B * S_new * Hkv;
    if (head_idx >= total_heads) return;

    const int h = head_idx % Hkv;
    const int bs = head_idx / Hkv;
    const int b = bs / S_new;
    const int s = bs - b * S_new;
    const int pos_start = (pos_dev != nullptr) ? __ldg(pos_dev + b) : pos_scalar;
    const int pos = pos_start + s;
    if (static_cast<unsigned>(pos) >= static_cast<unsigned>(max_seq)) return;

    const bool is_v = (blockIdx.y != 0);
    const __nv_bfloat16* src = (is_v ? V_in : K_in) + static_cast<size_t>(head_idx) * Dh;
    const size_t scl_idx = (static_cast<size_t>(b) * Hkv + h) * max_seq + pos;
    uint8_t* dst = (is_v ? V_cache : K_cache) + scl_idx * Dh;
    float* scl = is_v ? V_scales : K_scales;

    float amax = 0.0f;
    for (int d = lane; d < Dh; d += 32) {
        amax = fmaxf(amax, fabsf(__bfloat162float(__ldg(src + d))));
    }
    amax = warp_reduce_max(amax);
    const float scale = compute_fp8_scale(amax);
    const float inv = __fdiv_rn(1.0f, scale);
    if (lane == 0) scl[scl_idx] = scale;
    for (int d = lane; d < Dh; d += 32) {
        const float v = __bfloat162float(__ldg(src + d));
        dst[d] = __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

/* ===========================================================================
 * 2. Split-K GQA FlashDecoding Reading FP8 E4M3FN KV-Cache
 * =========================================================================== */

template <int DH, int G_TILE, int BLOCK_THREADS, bool ALIGNED, bool DIRECT_OUT>
__global__ void __launch_bounds__(BLOCK_THREADS, (BLOCK_THREADS >= 256) ? 2 : 4) k_flash_decode_fp8_stage1(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const float* __restrict__ K_scales,
    const uint8_t* __restrict__ V_cache,
    const float* __restrict__ V_scales,
    const int32_t* __restrict__ kv_lens_dev,
    int kv_len_scalar,
    __nv_bfloat16* __restrict__ O_direct,
    float* __restrict__ O_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int H,
    int Hkv,
    int max_seq,
    int window_size,
    int num_splits,
    int groups_per_kv,
    float scale_log2
) {
    static_assert(DH == 64 || DH == 128, "DH must be 64 or 128");
    static_assert(G_TILE >= 1 && G_TILE <= 4, "G_TILE must be in [1, 4]");
    constexpr int LANE_GROUP = DH / 8; /* 8 for Dh=64, 16 for Dh=128 */
    constexpr int NUM_GROUPS = BLOCK_THREADS / LANE_GROUP;

    struct __align__(16) SmemDecode {
        float o[NUM_GROUPS][DH];
        float m[NUM_GROUPS];
        float l[NUM_GROUPS];
        float w[NUM_GROUPS];
        float m_tot;
        float l_tot;
    };
    __shared__ SmemDecode smem;

    const int split_idx = blockIdx.x;
    const int q_grp_idx = blockIdx.y;
    const int b = blockIdx.z;

    const int hkv = q_grp_idx / groups_per_kv;
    const int sub_grp = q_grp_idx - hkv * groups_per_kv;
    const int gqa_ratio = H / Hkv;
    const int h_base = hkv * gqa_ratio + sub_grp * G_TILE;

    int kv_len = (kv_lens_dev != nullptr) ? __ldg(kv_lens_dev + b) : kv_len_scalar;
    if (kv_len > max_seq) kv_len = max_seq;
    if (kv_len < 0) kv_len = 0;

    const int k_start = (window_size > 0 && kv_len > window_size) ? (kv_len - window_size) : 0;
    const int valid_len = kv_len - k_start;
    const int chunk = (valid_len + num_splits - 1) / num_splits;
    const int split_beg = k_start + split_idx * chunk;
    const int split_end = (split_beg + chunk < kv_len) ? (split_beg + chunk) : kv_len;

    const int lane = threadIdx.x & 31;
    const int grp_id = threadIdx.x / LANE_GROUP;
    const int sub_lane = lane & (LANE_GROUP - 1);
    const int d_base = sub_lane * 8;
    const int grp_src_lane = (lane / LANE_GROUP) * LANE_GROUP;
    const uint32_t grp_mask = ((LANE_GROUP == 16) ? 0x0000ffffu : 0x000000ffu) << grp_src_lane;

    if (split_beg >= split_end) {
        if constexpr (!DIRECT_OUT) {
            if (threadIdx.x < G_TILE) {
                const int h = h_base + threadIdx.x;
                const size_t ml_idx = (static_cast<size_t>(b) * H + h) * num_splits + split_idx;
                m_part[ml_idx] = -FLT_MAX;
                l_part[ml_idx] = 0.0f;
            }
        } else {
            for (int d = threadIdx.x; d < G_TILE * DH; d += BLOCK_THREADS) {
                const int g = d / DH;
                const int dd = d - g * DH;
                O_direct[(static_cast<size_t>(b) * H + h_base + g) * DH + dd] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    float q_reg[G_TILE][8];
    float o_acc[G_TILE][8];
    float m_run[G_TILE];
    float l_run[G_TILE];

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(b) * H + h_base + g) * DH + d_base;
        if constexpr (ALIGNED) {
            decode_bf16x8(load_bf16x8_ldg(q_ptr), q_reg[g]);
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

    const size_t head_tok_base = (static_cast<size_t>(b) * Hkv + hkv) * max_seq;
    const uint8_t* k_head = K_cache + head_tok_base * DH + d_base;
    const uint8_t* v_head = V_cache + head_tok_base * DH + d_base;
    const float* k_scl_head = K_scales + head_tok_base;
    const float* v_scl_head = V_scales + head_tok_base;

    /* 1-step software-pipelined streaming prefetch (evict-first ld.global.cs) */
    auto fetch_kv_raw = [&](int tok, uint2& k_out, uint2& v_out, float& ks_out, float& vs_out) {
        const size_t k_off = static_cast<size_t>(tok) * DH;
        if constexpr (ALIGNED) {
            k_out = load_uint2_cs(reinterpret_cast<const uint2*>(k_head + k_off));
            v_out = load_uint2_cs(reinterpret_cast<const uint2*>(v_head + k_off));
            ks_out = load_f32_cs(k_scl_head + tok);
            vs_out = load_f32_cs(v_scl_head + tok);
        } else {
            uint8_t kb[8], vb[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kb[i] = __ldg(k_head + k_off + i);
                vb[i] = __ldg(v_head + k_off + i);
            }
            std::memcpy(&k_out, kb, sizeof(k_out));
            std::memcpy(&v_out, vb, sizeof(v_out));
            ks_out = __ldg(k_scl_head + tok);
            vs_out = __ldg(v_scl_head + tok);
        }
    };

    int k = split_beg + grp_id;
    if (k < split_end) {
        uint2 k_raw, v_raw;
        float k_scl, v_scl;
        fetch_kv_raw(k, k_raw, v_raw, k_scl, v_scl);

        for (; k < split_end; k += NUM_GROUPS) {
            uint2 k_next = make_uint2(0u, 0u);
            uint2 v_next = make_uint2(0u, 0u);
            float ks_next = 0.0f;
            float vs_next = 0.0f;
            const int kn = k + NUM_GROUPS;
            if (kn < split_end) {
                fetch_kv_raw(kn, k_next, v_next, ks_next, vs_next);
            }

            /* Decode K once and compute all G_TILE dots first so kf[8] dies before V decode. */
            float dots[G_TILE];
            {
                float kf[8];
                decode_fp8x8_to_f32(k_raw, kf);
                #pragma unroll
                for (int g = 0; g < G_TILE; ++g) {
                    float dot = q_reg[g][0] * kf[0];
                    dot = fmaf(q_reg[g][1], kf[1], dot);
                    dot = fmaf(q_reg[g][2], kf[2], dot);
                    dot = fmaf(q_reg[g][3], kf[3], dot);
                    dot = fmaf(q_reg[g][4], kf[4], dot);
                    dot = fmaf(q_reg[g][5], kf[5], dot);
                    dot = fmaf(q_reg[g][6], kf[6], dot);
                    dot = fmaf(q_reg[g][7], kf[7], dot);
                    #pragma unroll
                    for (int off = LANE_GROUP / 2; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(grp_mask, dot, off);
                    }
                    dots[g] = dot * k_scl;
                }
            }

            /* Decode V once, hoist v_scl multiply, and update exact FP32 online softmax. */
            float vf[8];
            decode_fp8x8_to_f32(v_raw, vf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                vf[i] *= v_scl;
            }
            #pragma unroll
            for (int g = 0; g < G_TILE; ++g) {
                const float dot = dots[g];
                if (l_run[g] == 0.0f) {
                    m_run[g] = dot;
                    l_run[g] = 1.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[g][i] = vf[i];
                } else if (dot > m_run[g]) {
                    const float alpha = fast_exp2f(m_run[g] - dot);
                    m_run[g] = dot;
                    l_run[g] = fmaf(l_run[g], alpha, 1.0f);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_acc[g][i] = fmaf(o_acc[g][i], alpha, vf[i]);
                    }
                } else {
                    const float p = fast_exp2f(dot - m_run[g]);
                    l_run[g] += p;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        o_acc[g][i] = fmaf(p, vf[i], o_acc[g][i]);
                    }
                }
            }

            k_raw = k_next;
            v_raw = v_next;
            k_scl = ks_next;
            v_scl = vs_next;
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

        if (threadIdx.x == 0) {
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
            smem.l_tot = l_tot;
        }
        __syncthreads();

        const int h = h_base + g;
        if constexpr (DIRECT_OUT) {
            const float inv_l = (smem.l_tot > 0.0f) ? (1.0f / smem.l_tot) : 0.0f;
            if (threadIdx.x < DH) {
                float acc = 0.0f;
                #pragma unroll
                for (int r = 0; r < NUM_GROUPS; ++r) {
                    const float wr = smem.w[r];
                    if (wr != 0.0f) acc = fmaf(smem.o[r][threadIdx.x], wr, acc);
                }
                O_direct[(static_cast<size_t>(b) * H + h) * DH + threadIdx.x] =
                    __float2bfloat16_rn(acc * inv_l);
            }
        } else {
            const size_t ml_idx = (static_cast<size_t>(b) * H + h) * num_splits + split_idx;
            if (threadIdx.x == 0) {
                m_part[ml_idx] = smem.m_tot;
                l_part[ml_idx] = smem.l_tot;
            }
            if (threadIdx.x < DH) {
                float acc = 0.0f;
                #pragma unroll
                for (int r = 0; r < NUM_GROUPS; ++r) {
                    const float wr = smem.w[r];
                    if (wr != 0.0f) acc = fmaf(smem.o[r][threadIdx.x], wr, acc);
                }
                O_part[ml_idx * DH + threadIdx.x] = acc;
            }
        }
        if (g + 1 < G_TILE) {
            __syncthreads();
        }
    }
}

template <int DH>
__global__ void __launch_bounds__(DH) k_flash_decode_fp8_stage2(
    const float* __restrict__ O_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    __nv_bfloat16* __restrict__ O_out,
    int H,
    int num_splits
) {
    constexpr int kCacheSplits = 128;
    __shared__ float s_w[kCacheSplits];
    __shared__ float s_m_glob;
    __shared__ float s_inv_l;

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int bh = b * H + h;
    const int d = threadIdx.x;

    const float* m_row = m_part + static_cast<size_t>(bh) * num_splits;
    const float* l_row = l_part + static_cast<size_t>(bh) * num_splits;
    const float* o_base = O_part + static_cast<size_t>(bh) * num_splits * DH;

    if (threadIdx.x < 32) {
        float m_loc = -FLT_MAX;
        bool any_loc = false;
        for (int s = threadIdx.x; s < num_splits; s += 32) {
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
        if (threadIdx.x == 0) s_m_glob = m_glob;

        float l_loc = 0.0f;
        for (int s = threadIdx.x; s < num_splits; s += 32) {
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
        if (threadIdx.x == 0) {
            s_inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
        }
    }
    __syncthreads();

    if (d < DH) {
        const float m_glob = s_m_glob;
        const float inv_l = s_inv_l;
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
        O_out[static_cast<size_t>(bh) * DH + d] = __float2bfloat16_rn(acc * inv_l);
    }
}

template <int DH, int G_TILE>
static inline void launch_flash_decode_fp8_typed(
    cudaStream_t s,
    const __nv_bfloat16* Q,
    const uint8_t* K,
    const float* K_scl,
    const uint8_t* V,
    const float* V_scl,
    const int32_t* kv_lens_dev,
    int kv_len_scalar,
    __nv_bfloat16* O_bf16,
    float* O_part,
    float* m_part,
    float* l_part,
    int B,
    int H,
    int Hkv,
    int max_seq,
    int window_size,
    int num_splits,
    bool aligned,
    float scale_log2
) {
    const int groups_per_kv = (H / Hkv) / G_TILE;
    const dim3 grid(num_splits, Hkv * groups_per_kv, B);
    if (num_splits == 1) {
        if (aligned) {
            k_flash_decode_fp8_stage1<DH, G_TILE, 256, true, true><<<grid, 256, 0, s>>>(
                Q, K, K_scl, V, V_scl, kv_lens_dev, kv_len_scalar, O_bf16,
                nullptr, nullptr, nullptr, H, Hkv, max_seq, window_size, 1, groups_per_kv, scale_log2
            );
        } else {
            k_flash_decode_fp8_stage1<DH, G_TILE, 256, false, true><<<grid, 256, 0, s>>>(
                Q, K, K_scl, V, V_scl, kv_lens_dev, kv_len_scalar, O_bf16,
                nullptr, nullptr, nullptr, H, Hkv, max_seq, window_size, 1, groups_per_kv, scale_log2
            );
        }
    } else {
        if (aligned) {
            k_flash_decode_fp8_stage1<DH, G_TILE, 256, true, false><<<grid, 256, 0, s>>>(
                Q, K, K_scl, V, V_scl, kv_lens_dev, kv_len_scalar, nullptr,
                O_part, m_part, l_part, H, Hkv, max_seq, window_size, num_splits, groups_per_kv, scale_log2
            );
        } else {
            k_flash_decode_fp8_stage1<DH, G_TILE, 256, false, false><<<grid, 256, 0, s>>>(
                Q, K, K_scl, V, V_scl, kv_lens_dev, kv_len_scalar, nullptr,
                O_part, m_part, l_part, H, Hkv, max_seq, window_size, num_splits, groups_per_kv, scale_log2
            );
        }
        const dim3 grid2(H, B);
        k_flash_decode_fp8_stage2<DH><<<grid2, DH, 0, s>>>(O_part, m_part, l_part, O_bf16, H, num_splits);
    }
}

/* ===========================================================================
 * 3a. Row-Wise FP8 E4M3FN Weight Quantization
 * =========================================================================== */

template <bool VEC16>
__global__ void __launch_bounds__(128) k_quant_weight_fp8_rowwise(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp8,
    float* __restrict__ W_scales,
    int N,
    int K
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;

    const __nv_bfloat16* src = W_bf16 + static_cast<size_t>(n) * K;
    uint8_t* dst = W_fp8 + static_cast<size_t>(n) * K;

    if constexpr (VEC16) {
        const int n16 = K >> 4;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint4* dst_v = reinterpret_cast<uint4*>(dst);

        float amax = 0.0f;
        for (int i = lane; i < n16; i += 32) {
            const uint4 s0 = __ldg(src_v + static_cast<size_t>(i) * 2u + 0u);
            const uint4 s1 = __ldg(src_v + static_cast<size_t>(i) * 2u + 1u);
            amax = max_abs_bf16x4(s0.x, s0.y, amax);
            amax = max_abs_bf16x4(s0.z, s0.w, amax);
            amax = max_abs_bf16x4(s1.x, s1.y, amax);
            amax = max_abs_bf16x4(s1.z, s1.w, amax);
        }
        amax = warp_reduce_max(amax);
        const float scale = compute_fp8_scale(amax);
        const float inv = __fdiv_rn(1.0f, scale);
        if (lane == 0) W_scales[n] = scale;

        for (int i = lane; i < n16; i += 32) {
            const uint4 s0 = __ldg(src_v + static_cast<size_t>(i) * 2u + 0u);
            const uint4 s1 = __ldg(src_v + static_cast<size_t>(i) * 2u + 1u);
            uint4 o;
            o.x = cvt_bf16x4_to_fp8x4(s0.x, s0.y, inv);
            o.y = cvt_bf16x4_to_fp8x4(s0.z, s0.w, inv);
            o.z = cvt_bf16x4_to_fp8x4(s1.x, s1.y, inv);
            o.w = cvt_bf16x4_to_fp8x4(s1.z, s1.w, inv);
            dst_v[i] = o;
        }
    } else {
        float amax = 0.0f;
        for (int k = lane; k < K; k += 32) {
            amax = fmaxf(amax, fabsf(__bfloat162float(__ldg(src + k))));
        }
        amax = warp_reduce_max(amax);
        const float scale = compute_fp8_scale(amax);
        const float inv = __fdiv_rn(1.0f, scale);
        if (lane == 0) W_scales[n] = scale;

        for (int k = lane; k < K; k += 32) {
            const float v = __bfloat162float(__ldg(src + k));
            dst[k] = __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
        }
    }
}

/* ===========================================================================
 * 3b. High-Bandwidth W8A16 FP8 Decode GEMV / Small-M GEMM
 *     Coalesced uint4 (16 x FP8) loads on W_fp8 + register-cached X across rows
 *     Specialized fast paths for M in {1, 2, 4, 8} and tiled M > 8 (K % 16 == 0)
 * =========================================================================== */

template <int M_TILE, int WARPS_PER_CTA, int ROWS_PER_WARP, bool EVEN_N>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, 4) k_gemv_w8a16_fp8_exact_m(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    __nv_bfloat16* __restrict__ Y_bf16,
    int N,
    int K
) {
    static_assert(M_TILE == 1 || M_TILE == 2 || M_TILE == 4 || M_TILE == 8, "M_TILE must be 1,2,4,8");
    static_assert(ROWS_PER_WARP >= 1 && ROWS_PER_WARP <= 4, "ROWS_PER_WARP must be in [1,4]");

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_base = (blockIdx.x * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    if constexpr (!EVEN_N) {
        if (n_base >= N) return;
    }

    const int n_vec16 = K >> 4;
    const int x_row_vec8 = K >> 3;
    const uint4* X_v = reinterpret_cast<const uint4*>(X_bf16);
    const uint4* W_v_base = reinterpret_cast<const uint4*>(W_fp8) + static_cast<size_t>(n_base) * n_vec16;

    float acc[ROWS_PER_WARP][M_TILE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    for (int kv = lane; kv < n_vec16; kv += 32) {
        uint4 w_raw[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if constexpr (EVEN_N) {
                w_raw[r] = load_uint4_cs(W_v_base + static_cast<size_t>(r) * n_vec16 + kv);
            } else {
                if (n_base + r < N) {
                    w_raw[r] = load_uint4_cs(W_v_base + static_cast<size_t>(r) * n_vec16 + kv);
                } else {
                    w_raw[r] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }

        const size_t x_col_lo = static_cast<size_t>(kv) * 2u;
        const size_t x_col_hi = x_col_lo + 1u;

        if constexpr (M_TILE <= 2) {
            float xf_lo[M_TILE][8];
            float xf_hi[M_TILE][8];
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                const uint4 xlo = __ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_lo);
                const uint4 xhi = __ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_hi);
                decode_uint4_bf16x8(xlo, xf_lo[m]);
                decode_uint4_bf16x8(xhi, xf_hi[m]);
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const uint2 w_lo = make_uint2(w_raw[r].x, w_raw[r].y);
                const uint2 w_hi = make_uint2(w_raw[r].z, w_raw[r].w);
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    acc[r][m] += dot_fp8x8_f32x8(w_lo, xf_lo[m]) + dot_fp8x8_f32x8(w_hi, xf_hi[m]);
                }
            }
        } else if constexpr (ROWS_PER_WARP >= 2) {
            /* For M_TILE == 4 or 8 with ROWS_PER_WARP >= 2: decode BOTH W and X halves
             * ONCE, reusing each decoded W chunk across all M and each decoded X chunk across R! */
            float wf[ROWS_PER_WARP][8];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                decode_fp8x8_to_f32(make_uint2(w_raw[r].x, w_raw[r].y), wf[r]);
            }
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                float xf[8];
                decode_uint4_bf16x8(__ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_lo), xf);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[r][m] = fmaf(wf[r][e], xf[e], acc[r][m]);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                decode_fp8x8_to_f32(make_uint2(w_raw[r].z, w_raw[r].w), wf[r]);
            }
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                float xf[8];
                decode_uint4_bf16x8(__ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_hi), xf);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[r][m] = fmaf(wf[r][e], xf[e], acc[r][m]);
                    }
                }
            }
        } else {
            /* ROWS_PER_WARP == 1: decode W half once, reuse across all M with low register usage. */
            float wf[8];
            decode_fp8x8_to_f32(make_uint2(w_raw[0].x, w_raw[0].y), wf);
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                acc[0][m] = dot_f32x8_bf16x8_add(wf, __ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_lo), acc[0][m]);
            }
            decode_fp8x8_to_f32(make_uint2(w_raw[0].z, w_raw[0].w), wf);
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                acc[0][m] = dot_f32x8_bf16x8_add(wf, __ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_hi), acc[0][m]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int n = n_base + r;
        const bool valid_n = EVEN_N || (n < N);
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            const float sum = warp_reduce_sum(acc[r][m]);
            if (lane == 0 && valid_n) {
                const float scl = __ldg(W_scales + n);
                Y_bf16[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(sum * scl);
            }
        }
    }
}

/* Masked variable-M fast path (handles M in {3,5,6,7} and M > 8 tiled by MAX_M <= 16).
 * Reads W_fp8 ONCE per M-tile, keeping register footprint tiny and 0 spills! */
template <int MAX_M, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32) k_gemv_w8a16_fp8_var_m(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M,
    int N,
    int K
) {
    static_assert(MAX_M == 8 || MAX_M == 16, "MAX_M must be 8 or 16");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * WARPS_PER_CTA + warp;
    if (n >= N) return;

    const int m_base = blockIdx.y * MAX_M;
    const int m_cnt = (M - m_base < MAX_M) ? (M - m_base) : MAX_M;

    const int n_vec16 = K >> 4;
    const int x_row_vec8 = K >> 3;
    const uint4* X_v = reinterpret_cast<const uint4*>(X_bf16) + static_cast<size_t>(m_base) * x_row_vec8;
    const uint4* W_v = reinterpret_cast<const uint4*>(W_fp8) + static_cast<size_t>(n) * n_vec16;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < n_vec16; kv += 32) {
        const uint4 w_raw = load_uint4_cs(W_v + kv);
        float wf_lo[8], wf_hi[8];
        decode_fp8x8_to_f32(make_uint2(w_raw.x, w_raw.y), wf_lo);
        decode_fp8x8_to_f32(make_uint2(w_raw.z, w_raw.w), wf_hi);
        const size_t x_col_lo = static_cast<size_t>(kv) * 2u;
        const size_t x_col_hi = x_col_lo + 1u;

        if (m_cnt == MAX_M) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                const uint4 xlo = __ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_lo);
                const uint4 xhi = __ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_hi);
                acc[m] = dot_f32x8_bf16x8_add(wf_lo, xlo, acc[m]);
                acc[m] = dot_f32x8_bf16x8_add(wf_hi, xhi, acc[m]);
            }
        } else {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    const uint4 xlo = __ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_lo);
                    const uint4 xhi = __ldg(X_v + static_cast<size_t>(m) * x_row_vec8 + x_col_hi);
                    acc[m] = dot_f32x8_bf16x8_add(wf_lo, xlo, acc[m]);
                    acc[m] = dot_f32x8_bf16x8_add(wf_hi, xhi, acc[m]);
                }
            }
        }
    }

    const float scl = (lane == 0) ? __ldg(W_scales + n) : 0.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < m_cnt) {
            const float sum = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y_bf16[static_cast<size_t>(m_base + m) * N + n] = __float2bfloat16_rn(sum * scl);
            }
        }
    }
}

/* Scalar fallback for odd K or unaligned pointers (arbitrary M, N, K >= 1). */
__global__ void __launch_bounds__(128) k_gemv_w8a16_fp8_scalar(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ W_scales,
    __nv_bfloat16* __restrict__ Y_bf16,
    int M,
    int N,
    int K
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * 4 + warp;
    const int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const __nv_bfloat16* x_row = X_bf16 + static_cast<size_t>(m) * K;
    const uint8_t* w_row = W_fp8 + static_cast<size_t>(n) * K;

    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float xv = __bfloat162float(__ldg(x_row + k));
        const float wv = decode_fp8_to_float(__ldg(w_row + k));
        acc = fmaf(xv, wv, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y_bf16[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc * __ldg(W_scales + n));
    }
}

template <int M_TILE, int WARPS, int ROWS>
static inline void launch_gemv_exact_m(
    cudaStream_t s,
    const __nv_bfloat16* X,
    const uint8_t* W,
    const float* S,
    __nv_bfloat16* Y,
    int N,
    int K
) {
    constexpr int ROWS_PER_CTA = WARPS * ROWS;
    const int grid = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    if ((N % ROWS_PER_CTA) == 0) {
        k_gemv_w8a16_fp8_exact_m<M_TILE, WARPS, ROWS, true><<<grid, WARPS * 32, 0, s>>>(
            X, W, S, Y, N, K
        );
    } else {
        k_gemv_w8a16_fp8_exact_m<M_TILE, WARPS, ROWS, false><<<grid, WARPS * 32, 0, s>>>(
            X, W, S, Y, N, K
        );
    }
}

/* ===========================================================================
 * 4. Zero-Host-Sync GPU Exact Speculative Decoding Verification & Rejection
 *    Supports greedy exact match AND exact Leviathan/Chen rejection sampling.
 *    Zero global scratchpad, deterministic Philox-4x32-10, 0 spills.
 * =========================================================================== */

template <int BLOCK_THREADS>
__device__ __forceinline__ void block_argmax_row(
    const __nv_bfloat16* __restrict__ row,
    int V,
    float softcap,
    float inv_sc,
    int aligned16,
    float* s_val,
    uint32_t* s_idx,
    float& out_val,
    uint32_t& out_idx
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float best_val = -FLT_MAX;
    uint32_t best_idx = 0u;

    if (aligned16) {
        const int n8 = V >> 3;
        for (int vi = tid; vi < n8; vi += BLOCK_THREADS) {
            float f[8];
            decode_bf16x8(load_bf16x8_ldg(row + (vi << 3)), f);
            const uint32_t base_idx = static_cast<uint32_t>(vi << 3);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float cv = apply_softcap(f[e], softcap, inv_sc);
                argmax_merge(best_val, best_idx, cv, base_idx + e);
            }
        }
        for (int i = (n8 << 3) + tid; i < V; i += BLOCK_THREADS) {
            const float cv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc);
            argmax_merge(best_val, best_idx, cv, static_cast<uint32_t>(i));
        }
    } else {
        for (int i = tid; i < V; i += BLOCK_THREADS) {
            const float cv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc);
            argmax_merge(best_val, best_idx, cv, static_cast<uint32_t>(i));
        }
    }

    warp_reduce_argmax(best_val, best_idx);
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < NUM_WARPS) ? s_val[lane] : -FLT_MAX;
        uint32_t bi = (lane < NUM_WARPS) ? s_idx[lane] : UINT32_MAX;
        warp_reduce_argmax(bv, bi);
        if (lane == 0) {
            s_val[0] = bv;
            s_idx[0] = bi;
        }
    }
    __syncthreads();

    out_val = s_val[0];
    out_idx = s_idx[0];
}

template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) k_spec_verify_greedy(
    const uint32_t* __restrict__ draft_toks,
    const __nv_bfloat16* __restrict__ target_logits,
    uint32_t* __restrict__ out_accepted,
    int32_t* __restrict__ out_n_accepted,
    int K_draft,
    int V,
    float softcap,
    float inv_sc,
    int aligned16
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float s_val[NUM_WARPS];
    __shared__ uint32_t s_idx[NUM_WARPS];

    const int b = blockIdx.x;
    const size_t stride_k = static_cast<size_t>(V);
    const __nv_bfloat16* seq_logits = target_logits + static_cast<size_t>(b) * (K_draft + 1) * stride_k;
    uint32_t* out_row = out_accepted + static_cast<size_t>(b) * (K_draft + 1);

    for (int k = 0; k < K_draft; ++k) {
        float best_val = 0.0f;
        uint32_t best_idx = 0u;
        block_argmax_row<BLOCK_THREADS>(
            seq_logits + static_cast<size_t>(k) * stride_k,
            V, softcap, inv_sc, aligned16, s_val, s_idx, best_val, best_idx
        );
        const uint32_t d_k = __ldg(draft_toks + static_cast<size_t>(b) * K_draft + k);
        if (threadIdx.x == 0) {
            out_row[k] = best_idx;
            if (best_idx != d_k) {
                out_n_accepted[b] = k + 1;
            }
        }
        if (best_idx != d_k) {
            return;
        }
    }

    float bonus_val = 0.0f;
    uint32_t bonus_idx = 0u;
    block_argmax_row<BLOCK_THREADS>(
        seq_logits + static_cast<size_t>(K_draft) * stride_k,
        V, softcap, inv_sc, aligned16, s_val, s_idx, bonus_val, bonus_idx
    );
    if (threadIdx.x == 0) {
        out_row[K_draft] = bonus_idx;
        out_n_accepted[b] = K_draft + 1;
    }
}

/* Exact zero-scratchpad inverse-CDF sampler over normalized max(0, p(v) - q_tok(v)).
 * Pass 2 sums per-thread strided residuals into smem.thr[tid] and prefix-sums across
 * threads. Pass 3 runs ONLY on the single winning thread using the exact same stride! */
template <int BLOCK_THREADS>
__device__ __forceinline__ uint32_t sample_residual_exact(
    const __nv_bfloat16* __restrict__ row,
    int V,
    float softcap,
    float inv_sc,
    float inv_temp,
    int aligned16,
    float m_glob,
    float inv_s,
    uint32_t d_sub,
    float q_sub,
    float u_draw,
    uint32_t fallback_tok,
    float* s_thr,
    float* s_warp,
    uint32_t* s_out_tok
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n8 = V >> 3;
    const int tail_start = n8 << 3;

    /* Pass 2: thread-local residual sum (coalesced strided reads) */
    float thr_sum = 0.0f;
    if (aligned16) {
        for (int vi = tid; vi < n8; vi += BLOCK_THREADS) {
            float f[8];
            decode_bf16x8(load_bf16x8_ldg(row + (vi << 3)), f);
            const uint32_t base_idx = static_cast<uint32_t>(vi << 3);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t idx = base_idx + e;
                const float sv = apply_softcap(f[e], softcap, inv_sc) * inv_temp;
                const float pv = fast_exp2f(sv * kLog2e - m_glob) * inv_s;
                const float rv = (idx == d_sub) ? fmaxf(0.0f, pv - q_sub) : pv;
                thr_sum += rv;
            }
        }
        for (int i = tail_start + tid; i < V; i += BLOCK_THREADS) {
            const float sv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc) * inv_temp;
            const float pv = fast_exp2f(sv * kLog2e - m_glob) * inv_s;
            const float rv = (static_cast<uint32_t>(i) == d_sub) ? fmaxf(0.0f, pv - q_sub) : pv;
            thr_sum += rv;
        }
    } else {
        for (int i = tid; i < V; i += BLOCK_THREADS) {
            const float sv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc) * inv_temp;
            const float pv = fast_exp2f(sv * kLog2e - m_glob) * inv_s;
            const float rv = (static_cast<uint32_t>(i) == d_sub) ? fmaxf(0.0f, pv - q_sub) : pv;
            thr_sum += rv;
        }
    }

    /* Inclusive prefix sum across threads in the block */
    float w_ps = thr_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffu, w_ps, off);
        if (lane >= off) w_ps += prev;
    }
    if (lane == 31) s_warp[warp] = w_ps;
    __syncthreads();

    if (warp == 0) {
        float wsum = (lane < NUM_WARPS) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, wsum, off);
            if (lane >= off) wsum += prev;
        }
        if (lane < NUM_WARPS) s_warp[lane] = wsum;
    }
    __syncthreads();

    const float warp_off = (warp > 0) ? s_warp[warp - 1] : 0.0f;
    s_thr[tid] = warp_off + w_ps;
    __syncthreads();

    if (tid == 0) {
        const float total_res = s_thr[BLOCK_THREADS - 1];
        if (!(total_res > 0.0f)) {
            *s_out_tok = fallback_tok;
            s_warp[0] = -1.0f; /* signal skip */
            s_warp[1] = -1.0f;
        } else {
            const float target = u_draw * total_res;
            int win_tid = -1;
            int last_nz_tid = 0;
            for (int t = 0; t < BLOCK_THREADS; ++t) {
                const float cur = s_thr[t];
                const float prev = (t > 0) ? s_thr[t - 1] : 0.0f;
                if (cur > prev) {
                    last_nz_tid = t;
                    if (win_tid < 0 && cur > target) {
                        win_tid = t;
                    }
                }
            }
            if (win_tid < 0) win_tid = last_nz_tid;
            const float base_cdf = (win_tid > 0) ? s_thr[win_tid - 1] : 0.0f;
            s_warp[0] = __int_as_float(win_tid);
            s_warp[1] = fmaxf(0.0f, target - base_cdf);
        }
    }
    __syncthreads();

    const int win_tid = __float_as_int(s_warp[0]);
    if (tid == win_tid) {
        const float local_target = s_warp[1];
        float cdf = 0.0f;
        uint32_t chosen = fallback_tok;
        bool found = false;
        if (aligned16) {
            for (int vi = tid; vi < n8 && !found; vi += BLOCK_THREADS) {
                float f[8];
                decode_bf16x8(load_bf16x8_ldg(row + (vi << 3)), f);
                const uint32_t base_idx = static_cast<uint32_t>(vi << 3);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t idx = base_idx + e;
                    const float sv = apply_softcap(f[e], softcap, inv_sc) * inv_temp;
                    const float pv = fast_exp2f(sv * kLog2e - m_glob) * inv_s;
                    const float rv = (idx == d_sub) ? fmaxf(0.0f, pv - q_sub) : pv;
                    if (!found && rv > 0.0f) {
                        chosen = idx;
                        cdf += rv;
                        if (cdf > local_target) {
                            found = true;
                        }
                    }
                }
            }
            for (int i = tail_start + tid; i < V && !found; i += BLOCK_THREADS) {
                const uint32_t idx = static_cast<uint32_t>(i);
                const float sv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc) * inv_temp;
                const float pv = fast_exp2f(sv * kLog2e - m_glob) * inv_s;
                const float rv = (idx == d_sub) ? fmaxf(0.0f, pv - q_sub) : pv;
                if (rv > 0.0f) {
                    chosen = idx;
                    cdf += rv;
                    if (cdf > local_target) {
                        found = true;
                    }
                }
            }
        } else {
            for (int i = tid; i < V && !found; i += BLOCK_THREADS) {
                const uint32_t idx = static_cast<uint32_t>(i);
                const float sv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc) * inv_temp;
                const float pv = fast_exp2f(sv * kLog2e - m_glob) * inv_s;
                const float rv = (idx == d_sub) ? fmaxf(0.0f, pv - q_sub) : pv;
                if (rv > 0.0f) {
                    chosen = idx;
                    cdf += rv;
                    if (cdf > local_target) {
                        found = true;
                    }
                }
            }
        }
        *s_out_tok = chosen;
    }
    __syncthreads();
    return *s_out_tok;
}

template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS, (BLOCK_THREADS >= 512) ? 2 : 4) k_spec_verify_stochastic(
    const uint32_t* __restrict__ draft_toks,
    const float* __restrict__ draft_probs,
    const __nv_bfloat16* __restrict__ target_logits,
    uint32_t* __restrict__ out_accepted,
    int32_t* __restrict__ out_n_accepted,
    int K_draft,
    int V,
    float softcap,
    float inv_sc,
    float inv_temp,
    uint64_t rng_seed,
    uint32_t step_idx,
    int aligned16
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    struct __align__(16) SmemSpec {
        float m_warp[NUM_WARPS];
        float s_warp[NUM_WARPS];
        float v_warp[NUM_WARPS];
        uint32_t i_warp[NUM_WARPS];
        float thr[BLOCK_THREADS];
        float m_glob;
        float inv_s;
        uint32_t fallback_tok;
        int accept;
        uint32_t out_tok;
    };
    __shared__ SmemSpec smem;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n8 = V >> 3;
    const int tail_start = n8 << 3;
    const size_t stride_k = static_cast<size_t>(V);
    const __nv_bfloat16* seq_logits = target_logits + static_cast<size_t>(b) * (K_draft + 1) * stride_k;
    uint32_t* out_row = out_accepted + static_cast<size_t>(b) * (K_draft + 1);
    const uint2 key = make_uint2(
        static_cast<uint32_t>(rng_seed & 0xffffffffu),
        static_cast<uint32_t>(rng_seed >> 32)
    );

    for (int k = 0; k <= K_draft; ++k) {
        const __nv_bfloat16* row = seq_logits + static_cast<size_t>(k) * stride_k;

        /* Pass 1: exact online softmax (log2 domain) + argmax fallback */
        float m_loc = -FLT_MAX;
        float s_loc = 0.0f;
        float best_val = -FLT_MAX;
        uint32_t best_idx = 0u;

        if (aligned16) {
            for (int vi = tid; vi < n8; vi += BLOCK_THREADS) {
                float f[8];
                decode_bf16x8(load_bf16x8_ldg(row + (vi << 3)), f);
                const uint32_t base_idx = static_cast<uint32_t>(vi << 3);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float sv = apply_softcap(f[e], softcap, inv_sc) * inv_temp;
                    online_add_exp2(m_loc, s_loc, sv * kLog2e);
                    argmax_merge(best_val, best_idx, sv, base_idx + e);
                }
            }
            for (int i = tail_start + tid; i < V; i += BLOCK_THREADS) {
                const float sv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc) * inv_temp;
                online_add_exp2(m_loc, s_loc, sv * kLog2e);
                argmax_merge(best_val, best_idx, sv, static_cast<uint32_t>(i));
            }
        } else {
            for (int i = tid; i < V; i += BLOCK_THREADS) {
                const float sv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc) * inv_temp;
                online_add_exp2(m_loc, s_loc, sv * kLog2e);
                argmax_merge(best_val, best_idx, sv, static_cast<uint32_t>(i));
            }
        }

        warp_reduce_online_exp2(m_loc, s_loc);
        warp_reduce_argmax(best_val, best_idx);
        if (lane == 0) {
            smem.m_warp[warp] = m_loc;
            smem.s_warp[warp] = s_loc;
            smem.v_warp[warp] = best_val;
            smem.i_warp[warp] = best_idx;
        }
        __syncthreads();

        if (warp == 0) {
            float bm = (lane < NUM_WARPS) ? smem.m_warp[lane] : -FLT_MAX;
            float bs = (lane < NUM_WARPS) ? smem.s_warp[lane] : 0.0f;
            float bv = (lane < NUM_WARPS) ? smem.v_warp[lane] : -FLT_MAX;
            uint32_t bi = (lane < NUM_WARPS) ? smem.i_warp[lane] : UINT32_MAX;
            warp_reduce_online_exp2(bm, bs);
            warp_reduce_argmax(bv, bi);
            if (lane == 0) {
                smem.m_glob = bm;
                smem.inv_s = __fdiv_rn(1.0f, fmaxf(bs, 1e-38f));
                smem.fallback_tok = bi;
            }
        }
        __syncthreads();

        const uint4 ctr = make_uint4(
            static_cast<uint32_t>(b), step_idx, static_cast<uint32_t>(k), 0xA5A5F00Du
        );
        const uint4 rnd = philox4x32_10(ctr, key);
        const float u_acc = u32_to_open_01(rnd.x);
        const float u_res = u32_to_open_01(rnd.y);

        if (k < K_draft) {
            const uint32_t d_k = __ldg(draft_toks + static_cast<size_t>(b) * K_draft + k);
            const float q_raw = __ldg(draft_probs + static_cast<size_t>(b) * K_draft + k);
            const bool d_valid = (d_k < static_cast<uint32_t>(V));
            const float q_k = (q_raw > 0.0f && isfinite(q_raw)) ? q_raw : 0.0f;

            if (tid == 0) {
                float p_d = 0.0f;
                if (d_valid) {
                    const float sv_d = apply_softcap(
                        __bfloat162float(__ldg(row + d_k)), softcap, inv_sc
                    ) * inv_temp;
                    p_d = fast_exp2f(sv_d * kLog2e - smem.m_glob) * smem.inv_s;
                }
                int accept = 0;
                if (d_valid) {
                    if (q_k <= 0.0f) {
                        accept = (p_d > 0.0f) ? 1 : 0;
                    } else {
                        const float ratio = fminf(1.0f, __fdiv_rn(p_d, q_k));
                        accept = (u_acc < ratio) ? 1 : 0;
                    }
                }
                smem.accept = accept;
                if (accept) {
                    out_row[k] = d_k;
                }
            }
            __syncthreads();

            if (smem.accept != 0) {
                continue;
            }

            const uint32_t d_sub = d_valid ? d_k : UINT32_MAX;
            const float q_sub = d_valid ? q_k : 0.0f;
            const uint32_t repl = sample_residual_exact<BLOCK_THREADS>(
                row, V, softcap, inv_sc, inv_temp, aligned16,
                smem.m_glob, smem.inv_s, d_sub, q_sub, u_res,
                smem.fallback_tok, smem.thr, smem.s_warp, &smem.out_tok
            );
            if (tid == 0) {
                out_row[k] = repl;
                out_n_accepted[b] = k + 1;
            }
            return;
        } else {
            /* Bonus token sampled from full target distribution p_{K_draft}. */
            const uint32_t bonus = sample_residual_exact<BLOCK_THREADS>(
                row, V, softcap, inv_sc, inv_temp, aligned16,
                smem.m_glob, smem.inv_s, UINT32_MAX, 0.0f, u_res,
                smem.fallback_tok, smem.thr, smem.s_warp, &smem.out_tok
            );
            if (tid == 0) {
                out_row[K_draft] = bonus;
                out_n_accepted[b] = K_draft + 1;
            }
        }
    }
}

} // namespace

/* ===========================================================================
 * Public C-ABI Entrypoints
 * =========================================================================== */

extern "C" int osai_kv_cache_append_rope_fp8(
    void* stream,
    const void* qkv_bf16,
    void* Q_out_bf16,
    void* K_cache_fp8,
    float* K_scales_f32,
    void* V_cache_fp8,
    float* V_scales_f32,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int H,
    int Hkv,
    int Dh,
    int max_seq,
    float rope_theta,
    int q_layout_bthd
) {
    if (!qkv_bf16 || !Q_out_bf16 || !K_cache_fp8 || !K_scales_f32 || !V_cache_fp8 || !V_scales_f32) {
        return -1;
    }
    if (B <= 0 || S_new <= 0 || H <= 0 || Hkv <= 0 || max_seq <= 0) return -1;
    if (Dh <= 0 || (Dh & 1) != 0 || Dh > 256 || rope_theta <= 0.0f || host_is_nan(rope_theta)) {
        return -1;
    }

    const int blocks = B * S_new;
    const float log2_theta = log2f(rope_theta);
    const cudaStream_t s = as_stream(stream);
    const bool aligned = is_aligned16(qkv_bf16) && is_aligned16(Q_out_bf16) &&
                         is_aligned8(K_cache_fp8) && is_aligned8(V_cache_fp8);

    const auto* qp = static_cast<const __nv_bfloat16*>(qkv_bf16);
    auto* qout = static_cast<__nv_bfloat16*>(Q_out_bf16);
    auto* kc = static_cast<uint8_t*>(K_cache_fp8);
    auto* vc = static_cast<uint8_t*>(V_cache_fp8);

    if (aligned && Dh == 128) {
        k_kv_cache_append_rope_fp8_dh<128, 256><<<blocks, 256, 0, s>>>(
            qp, qout, kc, K_scales_f32, vc, V_scales_f32,
            pos_dev, pos_scalar, B, S_new, H, Hkv, max_seq, log2_theta, q_layout_bthd
        );
    } else if (aligned && Dh == 64) {
        k_kv_cache_append_rope_fp8_dh<64, 256><<<blocks, 256, 0, s>>>(
            qp, qout, kc, K_scales_f32, vc, V_scales_f32,
            pos_dev, pos_scalar, B, S_new, H, Hkv, max_seq, log2_theta, q_layout_bthd
        );
    } else {
        k_kv_cache_append_rope_fp8_generic<<<blocks, 256, 0, s>>>(
            qp, qout, kc, K_scales_f32, vc, V_scales_f32,
            pos_dev, pos_scalar, B, S_new, H, Hkv, Dh, max_seq, log2_theta, q_layout_bthd
        );
    }
    return check_launch();
}

extern "C" int osai_kv_cache_quant_append_fp8(
    void* stream,
    const void* K_in_bf16,
    const void* V_in_bf16,
    void* K_cache_fp8,
    float* K_scales_f32,
    void* V_cache_fp8,
    float* V_scales_f32,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int Hkv,
    int Dh,
    int max_seq
) {
    if (!K_in_bf16 || !V_in_bf16 || !K_cache_fp8 || !K_scales_f32 || !V_cache_fp8 || !V_scales_f32) {
        return -1;
    }
    if (B <= 0 || S_new <= 0 || Hkv <= 0 || Dh <= 0 || max_seq <= 0) return -1;

    const cudaStream_t s = as_stream(stream);
    const auto* kin = static_cast<const __nv_bfloat16*>(K_in_bf16);
    const auto* vin = static_cast<const __nv_bfloat16*>(V_in_bf16);
    auto* kc = static_cast<uint8_t*>(K_cache_fp8);
    auto* vc = static_cast<uint8_t*>(V_cache_fp8);

    const int total_heads = B * S_new * Hkv;
    const bool aligned_dh = is_aligned16(K_in_bf16) && is_aligned16(V_in_bf16) &&
                            is_aligned16(K_cache_fp8) && is_aligned16(V_cache_fp8);

    if (aligned_dh && Dh == 128) {
        const dim3 grid((total_heads + 31) / 32, 2);
        k_kv_cache_quant_append_fp8_dh<128, 256><<<grid, 256, 0, s>>>(
            kin, vin, kc, K_scales_f32, vc, V_scales_f32,
            pos_dev, pos_scalar, B, S_new, Hkv, max_seq
        );
    } else if (is_aligned16(K_in_bf16) && is_aligned16(V_in_bf16) &&
               is_aligned8(K_cache_fp8) && is_aligned8(V_cache_fp8) && Dh == 64) {
        const dim3 grid((total_heads + 31) / 32, 2);
        k_kv_cache_quant_append_fp8_dh<64, 256><<<grid, 256, 0, s>>>(
            kin, vin, kc, K_scales_f32, vc, V_scales_f32,
            pos_dev, pos_scalar, B, S_new, Hkv, max_seq
        );
    } else {
        const dim3 grid((total_heads + 3) / 4, 2);
        k_kv_cache_quant_append_fp8_generic<<<grid, 128, 0, s>>>(
            kin, vin, kc, K_scales_f32, vc, V_scales_f32,
            pos_dev, pos_scalar, B, S_new, Hkv, Dh, max_seq
        );
    }
    return check_launch();
}

extern "C" size_t osai_flash_decode_fp8_scratch_bytes(int B, int H, int Dh, int num_splits) {
    if (B <= 0 || H <= 0 || (Dh != 64 && Dh != 128)) return 0u;
    const int splits = (num_splits <= 0) ? 1 : num_splits;
    const size_t bhs = static_cast<size_t>(B) * static_cast<size_t>(H) * static_cast<size_t>(splits);
    const size_t o_floats = align_up_64(bhs * static_cast<size_t>(Dh));
    const size_t ml_floats = align_up_64(bhs);
    return align_up_256((o_floats + 2u * ml_floats) * sizeof(float));
}

extern "C" int osai_flash_decode_gqa_fp8(
    void* stream,
    const void* Q_bf16,
    const void* K_cache_fp8,
    const float* K_scales_f32,
    const void* V_cache_fp8,
    const float* V_scales_f32,
    const int32_t* kv_lens_dev,
    int kv_len_scalar,
    void* O_bf16,
    float* scratch_f32,
    size_t scratch_bytes,
    int B,
    int H,
    int Hkv,
    int Dh,
    int max_seq,
    int window_size,
    int num_splits
) {
    if (!Q_bf16 || !K_cache_fp8 || !K_scales_f32 || !V_cache_fp8 || !V_scales_f32 || !O_bf16) {
        return -1;
    }
    if (B <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0 || max_seq <= 0) return -1;
    if (Dh != 64 && Dh != 128) return -1;

    const int splits = (num_splits <= 0) ? 1 : num_splits;
    const size_t needed = osai_flash_decode_fp8_scratch_bytes(B, H, Dh, splits);
    if (splits > 1 && (!scratch_f32 || scratch_bytes < needed)) return -2;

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

    const cudaStream_t s = as_stream(stream);
    const bool aligned = is_aligned16(Q_bf16) && is_aligned8(K_cache_fp8) && is_aligned8(V_cache_fp8);
    const float scale_log2 = rsqrtf(static_cast<float>(Dh)) * kLog2e;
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

    const auto* qp = static_cast<const __nv_bfloat16*>(Q_bf16);
    const auto* kp = static_cast<const uint8_t*>(K_cache_fp8);
    const auto* vp = static_cast<const uint8_t*>(V_cache_fp8);
    auto* op = static_cast<__nv_bfloat16*>(O_bf16);

    if (Dh == 64) {
        if (g_tile == 4) {
            launch_flash_decode_fp8_typed<64, 4>(s, qp, kp, K_scales_f32, vp, V_scales_f32, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else if (g_tile == 3) {
            launch_flash_decode_fp8_typed<64, 3>(s, qp, kp, K_scales_f32, vp, V_scales_f32, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else if (g_tile == 2) {
            launch_flash_decode_fp8_typed<64, 2>(s, qp, kp, K_scales_f32, vp, V_scales_f32, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else {
            launch_flash_decode_fp8_typed<64, 1>(s, qp, kp, K_scales_f32, vp, V_scales_f32, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        }
    } else {
        if (g_tile == 4) {
            launch_flash_decode_fp8_typed<128, 4>(s, qp, kp, K_scales_f32, vp, V_scales_f32, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else if (g_tile == 3) {
            launch_flash_decode_fp8_typed<128, 3>(s, qp, kp, K_scales_f32, vp, V_scales_f32, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else if (g_tile == 2) {
            launch_flash_decode_fp8_typed<128, 2>(s, qp, kp, K_scales_f32, vp, V_scales_f32, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else {
            launch_flash_decode_fp8_typed<128, 1>(s, qp, kp, K_scales_f32, vp, V_scales_f32, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        }
    }
    return check_launch();
}

extern "C" int osai_quant_weight_fp8_rowwise(
    void* stream,
    const void* W_bf16,
    void* W_fp8,
    float* W_scales_f32,
    int N,
    int K
) {
    if (!W_bf16 || !W_fp8 || !W_scales_f32) return -1;
    if (N <= 0 || K <= 0) return -1;

    const cudaStream_t s = as_stream(stream);
    const auto* src = static_cast<const __nv_bfloat16*>(W_bf16);
    auto* dst = static_cast<uint8_t*>(W_fp8);
    const int grid = (N + 3) / 4;
    const bool vec16 = ((K & 15) == 0) && is_aligned16(W_bf16) && is_aligned16(W_fp8);

    if (vec16) {
        k_quant_weight_fp8_rowwise<true><<<grid, 128, 0, s>>>(src, dst, W_scales_f32, N, K);
    } else {
        k_quant_weight_fp8_rowwise<false><<<grid, 128, 0, s>>>(src, dst, W_scales_f32, N, K);
    }
    return check_launch();
}

extern "C" int osai_gemv_w8a16_fp8(
    void* stream,
    const void* X_bf16,
    const void* W_fp8,
    const float* W_scales_f32,
    void* Y_bf16,
    int M,
    int N,
    int K
) {
    if (!X_bf16 || !W_fp8 || !W_scales_f32 || !Y_bf16) return -1;
    if (M <= 0 || N <= 0 || K <= 0) return -1;

    const cudaStream_t s = as_stream(stream);
    const auto* xp = static_cast<const __nv_bfloat16*>(X_bf16);
    const auto* wp = static_cast<const uint8_t*>(W_fp8);
    auto* yp = static_cast<__nv_bfloat16*>(Y_bf16);

    const bool fast_k16 = ((K & 15) == 0) && is_aligned16(X_bf16) && is_aligned16(W_fp8);

    if (fast_k16) {
        if (M == 1) {
            if (N >= 1024) {
                launch_gemv_exact_m<1, 4, 4>(s, xp, wp, W_scales_f32, yp, N, K);
            } else {
                launch_gemv_exact_m<1, 4, 1>(s, xp, wp, W_scales_f32, yp, N, K);
            }
        } else if (M == 2) {
            if (N >= 1024) {
                launch_gemv_exact_m<2, 4, 2>(s, xp, wp, W_scales_f32, yp, N, K);
            } else {
                launch_gemv_exact_m<2, 4, 1>(s, xp, wp, W_scales_f32, yp, N, K);
            }
        } else if (M == 4) {
            if (N >= 1024) {
                launch_gemv_exact_m<4, 4, 2>(s, xp, wp, W_scales_f32, yp, N, K);
            } else {
                launch_gemv_exact_m<4, 4, 1>(s, xp, wp, W_scales_f32, yp, N, K);
            }
        } else if (M == 8) {
            if (N >= 1024) {
                launch_gemv_exact_m<8, 4, 2>(s, xp, wp, W_scales_f32, yp, N, K);
            } else {
                launch_gemv_exact_m<8, 4, 1>(s, xp, wp, W_scales_f32, yp, N, K);
            }
        } else if (M < 8) {
            const dim3 grid((N + 3) / 4, 1);
            k_gemv_w8a16_fp8_var_m<8, 4><<<grid, 128, 0, s>>>(xp, wp, W_scales_f32, yp, M, N, K);
        } else {
            const dim3 grid((N + 3) / 4, (M + 15) / 16);
            k_gemv_w8a16_fp8_var_m<16, 4><<<grid, 128, 0, s>>>(xp, wp, W_scales_f32, yp, M, N, K);
        }
    } else {
        const dim3 grid((N + 3) / 4, M);
        k_gemv_w8a16_fp8_scalar<<<grid, 128, 0, s>>>(xp, wp, W_scales_f32, yp, M, N, K);
    }
    return check_launch();
}

extern "C" int osai_spec_verify_reject(
    void* stream,
    const uint32_t* draft_toks_u32,
    const float* draft_probs_f32,
    const void* target_logits_bf16,
    uint32_t* out_accepted_u32,
    int32_t* out_n_accepted_i32,
    int B,
    int K_draft,
    int V,
    float softcap,
    float temperature,
    uint64_t rng_seed,
    uint32_t step_idx
) {
    if (!target_logits_bf16 || !out_accepted_u32 || !out_n_accepted_i32) return -1;
    if (B <= 0 || K_draft < 0 || V <= 0) return -1;
    if (K_draft > 0 && !draft_toks_u32) return -1;
    if (host_is_nan(softcap) || host_is_nan(temperature)) return -1;

    const cudaStream_t s = as_stream(stream);
    const auto* lp = static_cast<const __nv_bfloat16*>(target_logits_bf16);
    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const int aligned16 = (is_aligned16(target_logits_bf16) && ((V & 7) == 0)) ? 1 : 0;

    if (temperature <= 0.0f || draft_probs_f32 == nullptr) {
        if (V >= 16384) {
            k_spec_verify_greedy<512><<<B, 512, 0, s>>>(
                draft_toks_u32, lp, out_accepted_u32, out_n_accepted_i32,
                K_draft, V, softcap, inv_sc, aligned16
            );
        } else {
            k_spec_verify_greedy<256><<<B, 256, 0, s>>>(
                draft_toks_u32, lp, out_accepted_u32, out_n_accepted_i32,
                K_draft, V, softcap, inv_sc, aligned16
            );
        }
        return check_launch();
    }

    const float inv_temp = 1.0f / temperature;
    if (V >= 16384) {
        k_spec_verify_stochastic<512><<<B, 512, 0, s>>>(
            draft_toks_u32, draft_probs_f32, lp, out_accepted_u32, out_n_accepted_i32,
            K_draft, V, softcap, inv_sc, inv_temp, rng_seed, step_idx, aligned16
        );
    } else {
        k_spec_verify_stochastic<256><<<B, 256, 0, s>>>(
            draft_toks_u32, draft_probs_f32, lp, out_accepted_u32, out_n_accepted_i32,
            K_draft, V, softcap, inv_sc, inv_temp, rng_seed, step_idx, aligned16
        );
    }
    return check_launch();
}
