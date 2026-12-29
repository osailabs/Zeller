#ifndef QUARTZ_V7_MOE_FP8_CUH
#define QUARTZ_V7_MOE_FP8_CUH

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstring>

namespace qv7_moe {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8MinAmax = 1e-12f;
constexpr int kMaxExperts = 64;

/* Tile geometry for Blackwell sm_120a (and sm_89+/sm_90a) FP8 grouped GEMMs:
 * - fwd_dx: BM=128, BN=64, BK=64, STAGES=4 -> 49,152 B static smem (2 CTAs/SM),
 *   exact 0% N-waste for N in {256, 320, 640} and low waste for {160, 272}.
 * - bwd_dw: BM=64, BN=64, BK=64, STAGES=4 -> 32,768 B static smem (3 CTAs/SM),
 *   symmetric tile counts and direct FP32 float2 += epilogue (no BF16 staging).
 */
constexpr int kFwdBM = 128;
constexpr int kFwdBN = 64;
constexpr int kFwdBK = 64;
constexpr int kFwdStages = 4;
constexpr int kFwdThreads = 256; /* 8 warps: 4(M) x 2(N), each warp owns 32x32 */
constexpr int kFwdSmemBytes = kFwdStages * (kFwdBM * kFwdBK + kFwdBN * kFwdBK);
static_assert(kFwdSmemBytes == 49152, "fwd_dx static smem must be 48 KB");
static_assert(kFwdSmemBytes >= kFwdBM * kFwdBN * 2, "fwd_dx smem must hold 128x64 BF16 epilogue");

constexpr int kDwBM = 64;
constexpr int kDwBN = 64;
constexpr int kDwBK = 64;
constexpr int kDwStages = 4;
constexpr int kDwThreads = 128; /* 4 warps: 2(M) x 2(N), each warp owns 32x32 */
constexpr int kDwSmemBytes = kDwStages * (kDwBM * kDwBK + kDwBN * kDwBK);
static_assert(kDwSmemBytes == 32768, "bwd_dw static smem must be 32 KB");

struct __align__(16) BF16x8 {
    __nv_bfloat162 p[4];
};
static_assert(sizeof(BF16x8) == 16, "BF16x8 must be 16 bytes");

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr float kNegLog2e = -1.44269504088896340736f;
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(e) : "f"(fminf(x * kNegLog2e, 80.0f)));
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(1.0f + e));
    return y;
#else
    if (x >= 0.0f) {
        const float e = __expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = __expf(x);
    return e / (1.0f + e);
#endif
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ BF16x8 load_bf16x8(const __nv_bfloat16* ptr) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    BF16x8 out;
    std::memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#else
    (void)smem_ptr;
    return 0u;
#endif
}

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = smem_u32addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
#else
    (void)smem_ptr; (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cp_async_16b_zero(void* smem_ptr, const void* gmem_ptr, int valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = smem_u32addr(smem_ptr);
    const int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_ptr), "r"(src_size));
#else
    (void)smem_ptr; (void)gmem_ptr; (void)valid;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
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

__device__ __forceinline__ uint32_t pack_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(v0), "f"(v1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(v2), "f"(v3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    __nv_fp8_e4m3 q0(v0), q1(v1), q2(v2), q3(v3);
    uint8_t bytes[4];
    std::memcpy(&bytes[0], &q0, 1);
    std::memcpy(&bytes[1], &q1, 1);
    std::memcpy(&bytes[2], &q2, 1);
    std::memcpy(&bytes[3], &q3, 1);
    uint32_t out;
    std::memcpy(&out, bytes, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ void red_global_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void fp8x8_to_f32(uint2 raw, float (&out)[8]) {
    __nv_fp8x2_e4m3 p0, p1, p2, p3;
    const uint32_t w0 = raw.x, w1 = raw.y;
    const uint16_t h0 = static_cast<uint16_t>(w0 & 0xffffu);
    const uint16_t h1 = static_cast<uint16_t>(w0 >> 16);
    const uint16_t h2 = static_cast<uint16_t>(w1 & 0xffffu);
    const uint16_t h3 = static_cast<uint16_t>(w1 >> 16);
    std::memcpy(&p0, &h0, 2);
    std::memcpy(&p1, &h1, 2);
    std::memcpy(&p2, &h2, 2);
    std::memcpy(&p3, &h3, 2);
    const float2 f0 = static_cast<float2>(p0);
    const float2 f1 = static_cast<float2>(p1);
    const float2 f2 = static_cast<float2>(p2);
    const float2 f3 = static_cast<float2>(p3);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ bool better_pair(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void warp_argmax_pair(float& val, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float oval = __shfl_xor_sync(0xffffffffu, val, off);
        const int oidx = __shfl_xor_sync(0xffffffffu, idx, off);
        if (better_pair(oval, oidx, val, idx)) {
            val = oval;
            idx = oidx;
        }
    }
}

__device__ __forceinline__ uint2 bf16x8_to_fp8x8(const BF16x8& v, float inv_scale) {
    float2 f0 = __bfloat1622float2(v.p[0]);
    float2 f1 = __bfloat1622float2(v.p[1]);
    float2 f2 = __bfloat1622float2(v.p[2]);
    float2 f3 = __bfloat1622float2(v.p[3]);
    uint2 out;
    out.x = pack_e4m3x4(f0.x * inv_scale, f0.y * inv_scale, f1.x * inv_scale, f1.y * inv_scale);
    out.y = pack_e4m3x4(f2.x * inv_scale, f2.y * inv_scale, f3.x * inv_scale, f3.y * inv_scale);
    return out;
}

__device__ __forceinline__ float bf16x8_amax(const uint4& raw) {
    BF16x8 v;
    std::memcpy(&v, &raw, sizeof(v));
    __nv_bfloat162 mx = __habs2(v.p[0]);
    mx = __hmax2(mx, __habs2(v.p[1]));
    mx = __hmax2(mx, __habs2(v.p[2]));
    mx = __hmax2(mx, __habs2(v.p[3]));
    float2 f = __bfloat1622float2(mx);
    return fmaxf(f.x, f.y);
}

__device__ __forceinline__ uint8_t amax_to_ue8m0(float amax, float& inv_out) {
    if (!(amax > kFp8MinAmax)) {
        inv_out = 0.0f;
        return 127u;
    }
    const float ratio = amax * (1.0f / kFp8E4M3Max);
    const uint32_t bits = __float_as_uint(ratio);
    uint32_t e_u = (bits + 0x007fffffu) >> 23;
    if (e_u < 1u) e_u = 1u;
    if (e_u > 253u) e_u = 253u;
    inv_out = __uint_as_float((254u - e_u) << 23);
    return static_cast<uint8_t>(e_u);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return (e == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ void mma_m16n8k32_mxfp8(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sa,
    uint32_t sb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb)
    );
#else
    (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ float quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
#else
    (void)d; (void)a; (void)b;
#endif
}

/* XOR swizzle for 64-byte row stride: c16_swz = c16 ^ ((r >> 1) & 3) */
__device__ __forceinline__ void ldmatrix_a_16x32_swz64b(
    uint32_t (&a)[4],
    const uint8_t* smem_base,
    int row0,
    int k_col0_16
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int lane = threadIdx.x & 31;
    const int r = row0 + (lane & 15);
    const int c16 = (k_col0_16 + (lane >> 4)) ^ ((r >> 1) & 3);
    const uint32_t addr = smem_u32addr(smem_base + r * 64 + (c16 << 4));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr)
    );
#else
    (void)a; (void)smem_base; (void)row0; (void)k_col0_16;
#endif
}

__device__ __forceinline__ void ldmatrix_b_nt_16x32_swz64b(
    uint32_t (&b0)[2],
    uint32_t (&b1)[2],
    const uint8_t* smem_base,
    int n_row0,
    int k_col0_16
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int lane = threadIdx.x & 31;
    const int n = n_row0 + (lane & 7) + ((lane >> 4) << 3);
    const int k16 = (k_col0_16 + ((lane >> 3) & 1)) ^ ((n >> 1) & 3);
    const uint32_t addr = smem_u32addr(smem_base + n * 64 + (k16 << 4));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
#else
    (void)b0; (void)b1; (void)smem_base; (void)n_row0; (void)k_col0_16;
#endif
}

template <int ROWS, int THREADS, bool FULL_ROW, bool FULL_COL>
__device__ __forceinline__ void load_rx64_swz64b(
    uint8_t* __restrict__ smem_dst,
    const uint8_t* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    constexpr int TOTAL_VEC = ROWS * 4; /* 64 / 16 = 4 uint4 chunks per row */
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += THREADS) {
        const int r = idx >> 2;
        const int c16 = idx & 3;
        const int c16_swz = c16 ^ ((r >> 1) & 3);
        uint8_t* dst = smem_dst + r * 64 + (c16_swz << 4);
        const int g_r = row0 + r;
        const int g_c = col0 + (c16 << 4);
        if constexpr (FULL_ROW && FULL_COL) {
            cp_async_16b(dst, src_base + static_cast<size_t>(g_r) * row_stride + g_c);
        } else {
            const int r_ok = FULL_ROW ? 1 : (g_r < row_lim);
            const int c_ok = FULL_COL ? 1 : (g_c + 16 <= col_lim);
            const int valid = r_ok & c_ok;
            const void* gptr = valid
                ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + g_c)
                : static_cast<const void*>(src_base);
            cp_async_16b_zero(dst, gptr, valid);
        }
    }
}

/* Epilogue for [128, 64] BF16 output with per-row sA, per-col sB, optional bias_f32.
 * Warp layout: 4(M) x 2(N), each warp owns [32, 32] = 2 m16 x 4 n8.
 * Shared memory row stride: 64 BF16 = 128 B = 8 uint4 chunks; swizzle c8_swz = c8 ^ (r & 7).
 */
template <bool FULL_MN, bool HAS_BIAS>
__device__ __forceinline__ void epilogue_store_128x64_fp8_scaled(
    __nv_bfloat16* __restrict__ sC,
    const float (&acc)[2][4][4],
    const float* __restrict__ sA_scale,
    const float* __restrict__ sB_scale,
    const float* __restrict__ bias_e,
    __nv_bfloat16* __restrict__ dst_base,
    size_t dst_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int warp_m = warp >> 1; /* 0..3 -> 32 rows */
    const int warp_n = warp & 1;  /* 0..1 -> 32 cols = 4 chunks of 8 BF16 */

    const int r_base = warp_m * 32 + gid;
    const int r_swz = r_base & 7; /* Identical for r_base, +8, +16, +24 */
    const float sa00 = (FULL_MN || (row0 + r_base < row_lim)) ? __ldg(sA_scale + row0 + r_base) : 0.0f;
    const float sa01 = (FULL_MN || (row0 + r_base + 8 < row_lim)) ? __ldg(sA_scale + row0 + r_base + 8) : 0.0f;
    const float sa10 = (FULL_MN || (row0 + r_base + 16 < row_lim)) ? __ldg(sA_scale + row0 + r_base + 16) : 0.0f;
    const float sa11 = (FULL_MN || (row0 + r_base + 24 < row_lim)) ? __ldg(sA_scale + row0 + r_base + 24) : 0.0f;

    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
        const int c8 = warp_n * 4 + n8;
        const int g_c = col0 + (c8 << 3) + tid * 2;
        const float2 sb = (FULL_MN || (g_c + 1 < col_lim))
            ? __ldg(reinterpret_cast<const float2*>(sB_scale + g_c))
            : make_float2(0.0f, 0.0f);
        const float2 b_vec = (HAS_BIAS && (FULL_MN || (g_c + 1 < col_lim)))
            ? __ldg(reinterpret_cast<const float2*>(bias_e + g_c))
            : make_float2(0.0f, 0.0f);
        const int c8_swz = c8 ^ r_swz;
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            const int rr0 = r_base + m16 * 16;
            const int rr1 = rr0 + 8;
            const float sa0 = (m16 == 0) ? sa00 : sa10;
            const float sa1 = (m16 == 0) ? sa01 : sa11;
            const float sc0x = sa0 * sb.x;
            const float sc0y = sa0 * sb.y;
            const float sc1x = sa1 * sb.x;
            const float sc1y = sa1 * sb.y;
            if constexpr (HAS_BIAS) {
                *reinterpret_cast<uint32_t*>(sC + rr0 * 64 + (c8_swz << 3) + tid * 2) =
                    pack_bf16x2(fmaf(acc[m16][n8][0], sc0x, b_vec.x), fmaf(acc[m16][n8][1], sc0y, b_vec.y));
                *reinterpret_cast<uint32_t*>(sC + rr1 * 64 + (c8_swz << 3) + tid * 2) =
                    pack_bf16x2(fmaf(acc[m16][n8][2], sc1x, b_vec.x), fmaf(acc[m16][n8][3], sc1y, b_vec.y));
            } else {
                *reinterpret_cast<uint32_t*>(sC + rr0 * 64 + (c8_swz << 3) + tid * 2) =
                    pack_bf16x2(acc[m16][n8][0] * sc0x, acc[m16][n8][1] * sc0y);
                *reinterpret_cast<uint32_t*>(sC + rr1 * 64 + (c8_swz << 3) + tid * 2) =
                    pack_bf16x2(acc[m16][n8][2] * sc1x, acc[m16][n8][3] * sc1y);
            }
        }
    }
    __syncthreads();

    constexpr int TOTAL_VEC = 128 * 8; /* 1024 uint4 chunks -> 4/thread */
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kFwdThreads) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if (!FULL_MN && (g_r >= row_lim || g_c + 8 > col_lim)) continue;
        const int c8_swz = c8 ^ (r & 7);
        uint4 v = *reinterpret_cast<const uint4*>(sC + r * 64 + (c8_swz << 3));
        *reinterpret_cast<uint4*>(dst_base + static_cast<size_t>(g_r) * dst_stride + g_c) = v;
    }
}

template <bool FULL_MN, bool HAS_BIAS>
__device__ __forceinline__ void epilogue_store_128x64_mxfp8(
    __nv_bfloat16* __restrict__ sC,
    const float (&acc)[2][4][4],
    const float* __restrict__ bias_e,
    __nv_bfloat16* __restrict__ dst_base,
    size_t dst_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    const int r_base = warp_m * 32 + gid;
    const int r_swz = r_base & 7;

    #pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
        const int c8 = warp_n * 4 + n8;
        const int g_c = col0 + (c8 << 3) + tid * 2;
        const float2 b_vec = (HAS_BIAS && (FULL_MN || (g_c + 1 < col_lim)))
            ? __ldg(reinterpret_cast<const float2*>(bias_e + g_c))
            : make_float2(0.0f, 0.0f);
        const int c8_swz = c8 ^ r_swz;
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            const int rr0 = r_base + m16 * 16;
            const int rr1 = rr0 + 8;
            if constexpr (HAS_BIAS) {
                *reinterpret_cast<uint32_t*>(sC + rr0 * 64 + (c8_swz << 3) + tid * 2) =
                    pack_bf16x2(acc[m16][n8][0] + b_vec.x, acc[m16][n8][1] + b_vec.y);
                *reinterpret_cast<uint32_t*>(sC + rr1 * 64 + (c8_swz << 3) + tid * 2) =
                    pack_bf16x2(acc[m16][n8][2] + b_vec.x, acc[m16][n8][3] + b_vec.y);
            } else {
                *reinterpret_cast<uint32_t*>(sC + rr0 * 64 + (c8_swz << 3) + tid * 2) =
                    pack_bf16x2(acc[m16][n8][0], acc[m16][n8][1]);
                *reinterpret_cast<uint32_t*>(sC + rr1 * 64 + (c8_swz << 3) + tid * 2) =
                    pack_bf16x2(acc[m16][n8][2], acc[m16][n8][3]);
            }
        }
    }
    __syncthreads();

    constexpr int TOTAL_VEC = 128 * 8;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kFwdThreads) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if (!FULL_MN && (g_r >= row_lim || g_c + 8 > col_lim)) continue;
        const int c8_swz = c8 ^ (r & 7);
        uint4 v = *reinterpret_cast<const uint4*>(sC + r * 64 + (c8_swz << 3));
        *reinterpret_cast<uint4*>(dst_base + static_cast<size_t>(g_r) * dst_stride + g_c) = v;
    }
}

/* ============================================================================
 * 1. Pre-Quantize MoE Expert Weights (W_c1 / W_c2) Once Per Step
 *    Emits BOTH row-major W_fp8[e, N, K] + s_row[e, N]
 *           AND transposed   Wt_fp8[e, K, N] + s_col[e, K].
 *    Precondition: (N & 15) == 0 && (K & 15) == 0. (Handles K=272, N=320, etc.!)
 * ============================================================================ */
__global__ void __launch_bounds__(256) k_qv7_quant_experts_row_and_t(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp8,
    float* __restrict__ s_row,
    uint8_t* __restrict__ Wt_fp8,
    float* __restrict__ s_col,
    int E,
    int N,
    int K,
    int row_blocks
) {
    constexpr int TK = 32;
    constexpr int ROWS_PER_ITER = 64;
    constexpr int T_STRIDE = 132;

    union __align__(16) SmemW {
        float col[ROWS_PER_ITER][TK + 1]; /* 8,448 B */
        uint8_t tile[TK][T_STRIDE];       /* 4,224 B */
    };
    __shared__ SmemW smem;
    __shared__ __align__(16) float smem_inv[TK];

    if (blockIdx.x < row_blocks) {
        const int warp_in_block = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int global_warp = blockIdx.x * 8 + warp_in_block;
        const int total_warps = row_blocks * 8;
        const int total_rows = E * N;
        const int k8 = K >> 3;
        for (int row = global_warp; row < total_rows; row += total_warps) {
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(K);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(W_bf16 + off);
            uint2* dst_u2 = reinterpret_cast<uint2*>(W_fp8 + off);
            float amax = 0.0f;
            for (int c8 = lane; c8 < k8; c8 += 32) {
                amax = fmaxf(amax, bf16x8_amax(ld_cs_u4(src_u4 + c8)));
            }
            amax = warp_reduce_max(amax);
            const bool nz = (amax > kFp8MinAmax);
            const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
            if (lane == 0) {
                s_row[row] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
            }
            for (int c8 = lane; c8 < k8; c8 += 32) {
                uint4 raw = ld_cs_u4(src_u4 + c8);
                BF16x8 v;
                std::memcpy(&v, &raw, sizeof(v));
                dst_u2[c8] = bf16x8_to_fp8x8(v, inv);
            }
        }
    } else {
        const int tid = threadIdx.x;
        const int r_local = tid >> 2; /* 0..63 */
        const int c8 = tid & 3;       /* 0..3 */
        const int kb = c8 << 3;       /* 0, 8, 16, 24 */
        const int k_tiles = (K + 31) >> 5;
        const int bid = blockIdx.x - row_blocks;
        const int total_wt = E * k_tiles;
        for (int wt = bid; wt < total_wt; wt += (gridDim.x - row_blocks)) {
            const int e = wt / k_tiles;
            const int k_tile = wt - e * k_tiles;
            const int k0 = k_tile << 5;
            const bool k_ok = (k0 + kb + 8 <= K);

            const __nv_bfloat16* W_e = W_bf16 + static_cast<size_t>(e) * static_cast<size_t>(N) * K;
            uint8_t* Wt_e = Wt_fp8 + static_cast<size_t>(e) * static_cast<size_t>(K) * N;
            float* sw_e = s_col + static_cast<size_t>(e) * K;

            __nv_bfloat162 amax2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) amax2[j] = __float2bfloat162_rn(0.0f);
            if (k_ok) {
                for (int n0 = 0; n0 < N; n0 += ROWS_PER_ITER) {
                    const int n = n0 + r_local;
                    if (n < N) {
                        BF16x8 v = load_bf16x8(W_e + static_cast<size_t>(n) * K + k0 + kb);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            amax2[j] = __hmax2(amax2[j], __habs2(v.p[j]));
                        }
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(amax2[j]);
                smem.col[r_local][kb + j * 2 + 0] = f.x;
                smem.col[r_local][kb + j * 2 + 1] = f.y;
            }
            __syncthreads();

            if (tid < TK) {
                float m = 0.0f;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_ITER; ++r) {
                    m = fmaxf(m, smem.col[r][tid]);
                }
                const bool nz = (m > kFp8MinAmax);
                const float scale = nz ? __fdiv_rn(m, kFp8E4M3Max) : 1.0f;
                const float inv = nz ? __fdiv_rn(kFp8E4M3Max, m) : 0.0f;
                if (k0 + tid < K) sw_e[k0 + tid] = scale;
                smem_inv[tid] = inv;
            }
            __syncthreads();

            float inv[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) inv[j] = smem_inv[kb + j];

            const int kl = tid >> 3;  /* 0..31 */
            const int n16 = tid & 7;  /* 0..7 */
            for (int n0 = 0; n0 < N; n0 += 128) {
                if (k_ok) {
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int nl = half * ROWS_PER_ITER + r_local;
                        const int gn = n0 + nl;
                        if (gn < N) {
                            BF16x8 v = load_bf16x8(W_e + static_cast<size_t>(gn) * K + k0 + kb);
                            float2 f0 = __bfloat1622float2(v.p[0]);
                            float2 f1 = __bfloat1622float2(v.p[1]);
                            float2 f2 = __bfloat1622float2(v.p[2]);
                            float2 f3 = __bfloat1622float2(v.p[3]);
                            uint32_t p0 = pack_e4m3x4(f0.x * inv[0], f0.y * inv[1], f1.x * inv[2], f1.y * inv[3]);
                            uint32_t p1 = pack_e4m3x4(f2.x * inv[4], f2.y * inv[5], f3.x * inv[6], f3.y * inv[7]);
                            smem.tile[kb + 0][nl] = static_cast<uint8_t>(p0 & 0xffu);
                            smem.tile[kb + 1][nl] = static_cast<uint8_t>((p0 >> 8) & 0xffu);
                            smem.tile[kb + 2][nl] = static_cast<uint8_t>((p0 >> 16) & 0xffu);
                            smem.tile[kb + 3][nl] = static_cast<uint8_t>((p0 >> 24) & 0xffu);
                            smem.tile[kb + 4][nl] = static_cast<uint8_t>(p1 & 0xffu);
                            smem.tile[kb + 5][nl] = static_cast<uint8_t>((p1 >> 8) & 0xffu);
                            smem.tile[kb + 6][nl] = static_cast<uint8_t>((p1 >> 16) & 0xffu);
                            smem.tile[kb + 7][nl] = static_cast<uint8_t>((p1 >> 24) & 0xffu);
                        }
                    }
                }
                __syncthreads();
                const int gn = n0 + (n16 << 4);
                if (k0 + kl < K && gn + 16 <= N) {
                    uint4 out4;
                    std::memcpy(&out4, &smem.tile[kl][n16 << 4], sizeof(out4));
                    *reinterpret_cast<uint4*>(Wt_e + static_cast<size_t>(k0 + kl) * N + gn) = out4;
                }
                __syncthreads();
            }
        }
    }
}

/* 1-Pass Block-32 UE8M0 MXFP8 Expert Weight Quantizer (emits W_fp8 + s_row_mx AND Wt_fp8 + s_col_mx). */
__global__ void __launch_bounds__(256) k_qv7_quant_experts_row_and_t_mxfp8(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp8,
    uint8_t* __restrict__ s_row_mx,
    uint8_t* __restrict__ Wt_fp8,
    uint8_t* __restrict__ s_col_mx,
    int E,
    int N,
    int K,
    int row_blocks
) {
    constexpr int T_STRIDE = 132;
    __shared__ __align__(16) uint16_t s_bf[32][T_STRIDE];

    const int k_blks = (K + 31) >> 5;
    const int n_blks = (N + 31) >> 5;

    if (blockIdx.x < row_blocks) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int ql = lane & 3;
        const int qg = lane >> 2;
        const int global_warp = blockIdx.x * 8 + warp;
        const int total_warps = row_blocks * 8;
        const int total_rows = E * N;
        const int k8 = K >> 3;
        for (int row = global_warp; row < total_rows; row += total_warps) {
            const size_t off = static_cast<size_t>(row) * static_cast<size_t>(K);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(W_bf16 + off);
            uint2* dst_u2 = reinterpret_cast<uint2*>(W_fp8 + off);
            uint8_t* s_dst = s_row_mx + static_cast<size_t>(row) * static_cast<size_t>(k_blks);
            for (int kb = qg; kb < k_blks; kb += 8) {
                const int c8 = (kb << 2) + ql;
                const bool ok = (c8 < k8);
                uint4 raw = ok ? ld_cs_u4(src_u4 + c8) : make_uint4(0u, 0u, 0u, 0u);
                float amax = ok ? bf16x8_amax(raw) : 0.0f;
                amax = quad_reduce_max(amax);
                float inv = 0.0f;
                const uint8_t e8 = amax_to_ue8m0(amax, inv);
                if (ql == 0) s_dst[kb] = e8;
                if (ok) {
                    BF16x8 v; std::memcpy(&v, &raw, sizeof(v));
                    dst_u2[c8] = bf16x8_to_fp8x8(v, inv);
                }
            }
        }
    } else {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int r_local = tid >> 2;
        const int c8 = tid & 3;
        const int kb_in = c8 << 3;
        const int k_tiles = (K + 31) >> 5;
        const int bid = blockIdx.x - row_blocks;
        const int total_wt = E * k_tiles;
        const int ql = lane & 7;   /* 8 lanes x 4 BF16 = 32 elements = 1 MXFP8 block */
        const int qg = lane >> 3;  /* 0..3 blocks per 128 N-cols */

        for (int wt = bid; wt < total_wt; wt += (gridDim.x - row_blocks)) {
            const int e = wt / k_tiles;
            const int k_tile = wt - e * k_tiles;
            const int k0 = k_tile << 5;
            const bool k_ok = (k0 + kb_in + 8 <= K);
            const __nv_bfloat16* W_e = W_bf16 + static_cast<size_t>(e) * static_cast<size_t>(N) * K;
            uint8_t* Wt_e = Wt_fp8 + static_cast<size_t>(e) * static_cast<size_t>(K) * N;
            uint8_t* sc_e = s_col_mx + static_cast<size_t>(e) * static_cast<size_t>(K) * n_blks;

            for (int n0 = 0; n0 < N; n0 += 128) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int nl = half * 64 + r_local;
                    const int gn = n0 + nl;
                    if (k_ok && gn < N) {
                        uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_e + static_cast<size_t>(gn) * K + k0 + kb_in));
                        const uint16_t* hp = reinterpret_cast<const uint16_t*>(&raw);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) s_bf[kb_in + j][nl] = hp[j];
                    } else if (k_ok) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) s_bf[kb_in + j][nl] = 0u;
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int kl = warp + it * 8;
                    const int gk = k0 + kl;
                    const int nl = lane * 4;
                    const int gn = n0 + nl;
                    uint2 raw2 = *reinterpret_cast<const uint2*>(&s_bf[kl][nl]);
                    __nv_bfloat162 p0, p1;
                    std::memcpy(&p0, &raw2.x, 4);
                    std::memcpy(&p1, &raw2.y, 4);
                    const float2 f0 = __bfloat1622float2(p0);
                    const float2 f1 = __bfloat1622float2(p1);
                    float amax = (gn < N) ? fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))) : 0.0f;
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    float inv = 0.0f;
                    const uint8_t e8 = amax_to_ue8m0(amax, inv);
                    const int gn_blk = (n0 >> 5) + qg;
                    if (ql == 0 && gk < K && gn_blk < n_blks) {
                        sc_e[static_cast<size_t>(gk) * n_blks + gn_blk] = e8;
                    }
                    if (gk < K && gn + 4 <= N) {
                        *reinterpret_cast<uint32_t*>(Wt_e + static_cast<size_t>(gk) * N + gn) =
                            pack_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
                    }
                }
                __syncthreads();
            }
        }
    }
}

/* ============================================================================
 * 2. Fused Gather + Per-Row FP8 Quantize for MoE Fwd Input (eliminates BF16 scatter!)
 * ============================================================================ */
__global__ void __launch_bounds__(256) k_qv7_moe_scatter_quant_inp_fp8(
    int total_pairs, int K_exp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_pad,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ off,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ perm_slot,
    int32_t* __restrict__ perm_tok,
    uint8_t* __restrict__ inp_fp8,
    float* __restrict__ s_inp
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
        perm_tok[slot] = bt;
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);

    const int n8 = d_inp_pad >> 3;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(inp_pad + static_cast<size_t>(bt) * d_inp_pad);
    uint2* dst_u2 = reinterpret_cast<uint2*>(inp_fp8 + static_cast<size_t>(slot) * d_inp_pad);

    float amax = 0.0f;
    if (n8 <= 64) {
        uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
        if (lane < n8) {
            r0 = __ldg(src_u4 + lane);
            amax = bf16x8_amax(r0);
        }
        if (lane + 32 < n8) {
            r1 = __ldg(src_u4 + lane + 32);
            amax = fmaxf(amax, bf16x8_amax(r1));
        }
        amax = warp_reduce_max(amax);
        const bool nz = (amax > kFp8MinAmax);
        const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
        if (lane == 0) s_inp[slot] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
        if (lane < n8) {
            BF16x8 v; std::memcpy(&v, &r0, sizeof(v));
            dst_u2[lane] = bf16x8_to_fp8x8(v, inv);
        }
        if (lane + 32 < n8) {
            BF16x8 v; std::memcpy(&v, &r1, sizeof(v));
            dst_u2[lane + 32] = bf16x8_to_fp8x8(v, inv);
        }
    } else {
        for (int c8 = lane; c8 < n8; c8 += 32) {
            amax = fmaxf(amax, bf16x8_amax(__ldg(src_u4 + c8)));
        }
        amax = warp_reduce_max(amax);
        const bool nz = (amax > kFp8MinAmax);
        const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
        if (lane == 0) s_inp[slot] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
        for (int c8 = lane; c8 < n8; c8 += 32) {
            uint4 r = __ldg(src_u4 + c8);
            BF16x8 v; std::memcpy(&v, &r, sizeof(v));
            dst_u2[c8] = bf16x8_to_fp8x8(v, inv);
        }
    }
}

__global__ void __launch_bounds__(256) k_qv7_moe_scatter_quant_inp_mxfp8(
    int total_pairs, int K_exp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_pad,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ off,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ perm_slot,
    int32_t* __restrict__ perm_tok,
    uint8_t* __restrict__ inp_fp8,
    uint8_t* __restrict__ s_inp_mx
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
        perm_tok[slot] = bt;
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);

    const int n8 = d_inp_pad >> 3;
    const int k_blks = (d_inp_pad + 31) >> 5;
    const int ql = lane & 3;
    const int qg = lane >> 2;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(inp_pad + static_cast<size_t>(bt) * d_inp_pad);
    uint2* dst_u2 = reinterpret_cast<uint2*>(inp_fp8 + static_cast<size_t>(slot) * d_inp_pad);
    uint8_t* s_dst = s_inp_mx + static_cast<size_t>(slot) * static_cast<size_t>(k_blks);

    for (int kb = qg; kb < k_blks; kb += 8) {
        const int c8 = (kb << 2) + ql;
        const bool ok = (c8 < n8);
        uint4 raw = ok ? __ldg(src_u4 + c8) : make_uint4(0u, 0u, 0u, 0u);
        float amax = ok ? bf16x8_amax(raw) : 0.0f;
        amax = quad_reduce_max(amax);
        float inv = 0.0f;
        const uint8_t e8 = amax_to_ue8m0(amax, inv);
        if (ql == 0) s_dst[kb] = e8;
        if (ok) {
            BF16x8 v; std::memcpy(&v, &raw, sizeof(v));
            dst_u2[c8] = bf16x8_to_fp8x8(v, inv);
        }
    }
}

/* Record perm_tok[slot] = bt alongside BF16 scatter (for zero-sync BF16 fallback). */
__global__ void __launch_bounds__(256) k_qv7_moe_scatter_inp_bf16(
    int total_pairs, int K_exp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ inp_pad,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ off,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ perm_slot,
    int32_t* __restrict__ perm_tok,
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
        perm_tok[slot] = bt;
    }
    slot = __shfl_sync(0xffffffffu, slot, 0);
    const __nv_bfloat16* src = inp_pad + static_cast<size_t>(bt) * d_inp_pad;
    __nv_bfloat16* dst = inp_perm + static_cast<size_t>(slot) * d_inp_pad;
    if (((d_inp_pad & 7) == 0) && is_aligned16(src) && is_aligned16(dst)) {
        const int n8 = d_inp_pad >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src);
        uint4* d8 = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < n8; i += 32) d8[i] = s8[i];
    } else {
        for (int d = lane; d < d_inp_pad; d += 32) dst[d] = src[d];
    }
}

/* ============================================================================
 * 3. Single-Launch GPU-Dynamic Grouped SwiGLU (fwd / fwd->fp8 / bwd / bwd->fp8)
 *    Reads cnt[0..E-1], off[0..E] purely on GPU -> skips padded rows cleanly!
 * ============================================================================ */
__device__ __forceinline__ int find_expert_for_row(int r, int E, const int32_t* s_off) {
    int lo = 0;
    int hi = E;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_off[mid] <= r) lo = mid;
        else hi = mid;
    }
    return lo;
}

__global__ void __launch_bounds__(256) k_qv7_swiglu_fwd_to_fp8_grouped(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ gu_pre_perm,
    uint8_t* __restrict__ h_fp8,
    float* __restrict__ s_h
) {
    __shared__ int32_t s_cnt[kMaxExperts];
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        s_cnt[i] = cnt[i];
        s_off[i] = off[i];
    }
    if (threadIdx.x == 0) s_off[E] = off[E];
    __syncthreads();

    const int total_rows = s_off[E];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;
    const int n8 = d_exp >> 3;
    const size_t gu_stride = static_cast<size_t>(2 * d_exp);

    for (int r = global_warp; r < total_rows; r += total_warps) {
        const int e = find_expert_for_row(r, E, s_off);
        if (r >= s_off[e] + s_cnt[e]) continue;
        const __nv_bfloat16* gu_row = gu_pre_perm + static_cast<size_t>(r) * gu_stride;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(gu_row);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(gu_row + d_exp);
        uint2* h_u2 = reinterpret_cast<uint2*>(h_fp8 + static_cast<size_t>(r) * d_exp);

        if (n8 <= 32) {
            float hv[8]{};
            float amax = 0.0f;
            if (lane < n8) {
                uint4 gr = g_u4[lane];
                uint4 ur = u_u4[lane];
                BF16x8 gv, uv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float y0 = (gf.x * sigmoid_f32(gf.x)) * uf.x;
                    float y1 = (gf.y * sigmoid_f32(gf.y)) * uf.y;
                    hv[i * 2 + 0] = y0;
                    hv[i * 2 + 1] = y1;
                    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                }
            }
            amax = warp_reduce_max(amax);
            const bool nz = (amax > kFp8MinAmax);
            const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
            if (lane == 0) s_h[r] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
            if (lane < n8) {
                uint2 out;
                out.x = pack_e4m3x4(hv[0] * inv, hv[1] * inv, hv[2] * inv, hv[3] * inv);
                out.y = pack_e4m3x4(hv[4] * inv, hv[5] * inv, hv[6] * inv, hv[7] * inv);
                h_u2[lane] = out;
            }
        } else if (n8 <= 64) {
            float hv0[8]{}, hv1[8]{};
            float amax = 0.0f;
            {
                uint4 gr = g_u4[lane];
                uint4 ur = u_u4[lane];
                BF16x8 gv, uv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float y0 = (gf.x * sigmoid_f32(gf.x)) * uf.x;
                    float y1 = (gf.y * sigmoid_f32(gf.y)) * uf.y;
                    hv0[i * 2 + 0] = y0; hv0[i * 2 + 1] = y1;
                    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                }
            }
            if (lane + 32 < n8) {
                uint4 gr = g_u4[lane + 32];
                uint4 ur = u_u4[lane + 32];
                BF16x8 gv, uv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float y0 = (gf.x * sigmoid_f32(gf.x)) * uf.x;
                    float y1 = (gf.y * sigmoid_f32(gf.y)) * uf.y;
                    hv1[i * 2 + 0] = y0; hv1[i * 2 + 1] = y1;
                    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                }
            }
            amax = warp_reduce_max(amax);
            const bool nz = (amax > kFp8MinAmax);
            const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
            if (lane == 0) s_h[r] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
            {
                uint2 out;
                out.x = pack_e4m3x4(hv0[0] * inv, hv0[1] * inv, hv0[2] * inv, hv0[3] * inv);
                out.y = pack_e4m3x4(hv0[4] * inv, hv0[5] * inv, hv0[6] * inv, hv0[7] * inv);
                h_u2[lane] = out;
            }
            if (lane + 32 < n8) {
                uint2 out;
                out.x = pack_e4m3x4(hv1[0] * inv, hv1[1] * inv, hv1[2] * inv, hv1[3] * inv);
                out.y = pack_e4m3x4(hv1[4] * inv, hv1[5] * inv, hv1[6] * inv, hv1[7] * inv);
                h_u2[lane + 32] = out;
            }
        } else {
            float amax = 0.0f;
            for (int c8 = lane; c8 < n8; c8 += 32) {
                uint4 gr = g_u4[c8];
                uint4 ur = u_u4[c8];
                BF16x8 gv, uv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float y0 = (gf.x * sigmoid_f32(gf.x)) * uf.x;
                    float y1 = (gf.y * sigmoid_f32(gf.y)) * uf.y;
                    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                }
            }
            amax = warp_reduce_max(amax);
            const bool nz = (amax > kFp8MinAmax);
            const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
            if (lane == 0) s_h[r] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
            for (int c8 = lane; c8 < n8; c8 += 32) {
                uint4 gr = g_u4[c8];
                uint4 ur = u_u4[c8];
                BF16x8 gv, uv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                float hv[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    hv[i * 2 + 0] = (gf.x * sigmoid_f32(gf.x)) * uf.x * inv;
                    hv[i * 2 + 1] = (gf.y * sigmoid_f32(gf.y)) * uf.y * inv;
                }
                uint2 out;
                out.x = pack_e4m3x4(hv[0], hv[1], hv[2], hv[3]);
                out.y = pack_e4m3x4(hv[4], hv[5], hv[6], hv[7]);
                h_u2[c8] = out;
            }
        }
    }
}

/* Single-pass block-32 UE8M0 MXFP8 grouped SwiGLU forward (no full-warp reduce, 0 spills!). */
__global__ void __launch_bounds__(256) k_qv7_swiglu_fwd_to_mxfp8_grouped(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ gu_pre_perm,
    uint8_t* __restrict__ h_fp8,
    uint8_t* __restrict__ s_h_mx
) {
    __shared__ int32_t s_cnt[kMaxExperts];
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        s_cnt[i] = cnt[i];
        s_off[i] = off[i];
    }
    if (threadIdx.x == 0) s_off[E] = off[E];
    __syncthreads();

    const int total_rows = s_off[E];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int ql = lane & 3;
    const int qg = lane >> 2;
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;
    const int n8 = d_exp >> 3;
    const int k_blks = (d_exp + 31) >> 5;
    const size_t gu_stride = static_cast<size_t>(2 * d_exp);

    for (int r = global_warp; r < total_rows; r += total_warps) {
        const int e = find_expert_for_row(r, E, s_off);
        if (r >= s_off[e] + s_cnt[e]) continue;
        const __nv_bfloat16* gu_row = gu_pre_perm + static_cast<size_t>(r) * gu_stride;
        const uint4* g_u4 = reinterpret_cast<const uint4*>(gu_row);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(gu_row + d_exp);
        uint2* h_u2 = reinterpret_cast<uint2*>(h_fp8 + static_cast<size_t>(r) * d_exp);
        uint8_t* s_dst = s_h_mx + static_cast<size_t>(r) * static_cast<size_t>(k_blks);

        for (int kb = qg; kb < k_blks; kb += 8) {
            const int c8 = (kb << 2) + ql;
            const bool ok = (c8 < n8);
            float hv[8]{};
            float amax = 0.0f;
            if (ok) {
                uint4 gr = ld_cs_u4(g_u4 + c8);
                uint4 ur = ld_cs_u4(u_u4 + c8);
                BF16x8 gv, uv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float y0 = (gf.x * sigmoid_f32(gf.x)) * uf.x;
                    float y1 = (gf.y * sigmoid_f32(gf.y)) * uf.y;
                    hv[i * 2 + 0] = y0;
                    hv[i * 2 + 1] = y1;
                    amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                }
            }
            amax = quad_reduce_max(amax);
            float inv = 0.0f;
            const uint8_t e8 = amax_to_ue8m0(amax, inv);
            if (ql == 0) s_dst[kb] = e8;
            if (ok) {
                uint2 out;
                out.x = pack_e4m3x4(hv[0] * inv, hv[1] * inv, hv[2] * inv, hv[3] * inv);
                out.y = pack_e4m3x4(hv[4] * inv, hv[5] * inv, hv[6] * inv, hv[7] * inv);
                h_u2[c8] = out;
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_qv7_swiglu_fwd_grouped(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ gu_pre_perm,
    __nv_bfloat16* __restrict__ h_perm
) {
    __shared__ int32_t s_cnt[kMaxExperts];
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        s_cnt[i] = cnt[i];
        s_off[i] = off[i];
    }
    if (threadIdx.x == 0) s_off[E] = off[E];
    __syncthreads();

    const int total_rows = s_off[E];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;
    const size_t gu_stride = static_cast<size_t>(2 * d_exp);
    const bool vec8 = ((d_exp & 7) == 0) && is_aligned16(gu_pre_perm) && is_aligned16(h_perm);

    for (int r = global_warp; r < total_rows; r += total_warps) {
        const int e = find_expert_for_row(r, E, s_off);
        if (r >= s_off[e] + s_cnt[e]) continue;
        const __nv_bfloat16* gu_row = gu_pre_perm + static_cast<size_t>(r) * gu_stride;
        __nv_bfloat16* h_row = h_perm + static_cast<size_t>(r) * d_exp;
        if (vec8) {
            const int n8 = d_exp >> 3;
            const uint4* g_u4 = reinterpret_cast<const uint4*>(gu_row);
            const uint4* u_u4 = reinterpret_cast<const uint4*>(gu_row + d_exp);
            uint4* h_u4 = reinterpret_cast<uint4*>(h_row);
            for (int c8 = lane; c8 < n8; c8 += 32) {
                uint4 gr = g_u4[c8];
                uint4 ur = u_u4[c8];
                BF16x8 gv, uv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                uint4 out;
                uint32_t* op = reinterpret_cast<uint32_t*>(&out);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float y0 = (gf.x * sigmoid_f32(gf.x)) * uf.x;
                    float y1 = (gf.y * sigmoid_f32(gf.y)) * uf.y;
                    op[i] = pack_bf16x2(y0, y1);
                }
                h_u4[c8] = out;
            }
        } else {
            for (int d = lane; d < d_exp; d += 32) {
                const float g = __bfloat162float(gu_row[d]);
                const float u = __bfloat162float(gu_row[d_exp + d]);
                h_row[d] = __float2bfloat16_rn((g * sigmoid_f32(g)) * u);
            }
        }
    }
}

template <bool WRITE_BF16_DGU = true>
__global__ void __launch_bounds__(256) k_qv7_swiglu_bwd_to_fp8_grouped(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ gu_pre_perm,
    const __nv_bfloat16* __restrict__ d_h_perm,
    __nv_bfloat16* __restrict__ d_gu_perm,
    uint8_t* __restrict__ d_gu_fp8,
    float* __restrict__ s_dgu
) {
    __shared__ int32_t s_cnt[kMaxExperts];
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        s_cnt[i] = cnt[i];
        s_off[i] = off[i];
    }
    if (threadIdx.x == 0) s_off[E] = off[E];
    __syncthreads();

    const int total_rows = s_off[E];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;
    const int n8 = d_exp >> 3;
    const size_t gu_stride = static_cast<size_t>(2 * d_exp);

    for (int r = global_warp; r < total_rows; r += total_warps) {
        const int e = find_expert_for_row(r, E, s_off);
        if (r >= s_off[e] + s_cnt[e]) continue;
        const __nv_bfloat16* gu_row = gu_pre_perm + static_cast<size_t>(r) * gu_stride;
        const __nv_bfloat16* dh_row = d_h_perm + static_cast<size_t>(r) * d_exp;
        uint2* fp8_g = reinterpret_cast<uint2*>(d_gu_fp8 + static_cast<size_t>(r) * gu_stride);
        uint2* fp8_u = reinterpret_cast<uint2*>(d_gu_fp8 + static_cast<size_t>(r) * gu_stride + d_exp);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(gu_row);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(gu_row + d_exp);
        const uint4* dh_u4 = reinterpret_cast<const uint4*>(dh_row);
        __nv_bfloat16* dgu_row = WRITE_BF16_DGU ? (d_gu_perm + static_cast<size_t>(r) * gu_stride) : nullptr;
        uint4* dg_u4 = WRITE_BF16_DGU ? reinterpret_cast<uint4*>(dgu_row) : nullptr;
        uint4* du_u4 = WRITE_BF16_DGU ? reinterpret_cast<uint4*>(dgu_row + d_exp) : nullptr;

        if (n8 <= 32) {
            float dg_r[8]{}, du_r[8]{};
            float amax = 0.0f;
            if (lane < n8) {
                uint4 gr = (!WRITE_BF16_DGU) ? ld_cs_u4(g_u4 + lane) : g_u4[lane];
                uint4 ur = (!WRITE_BF16_DGU) ? ld_cs_u4(u_u4 + lane) : u_u4[lane];
                uint4 dhr = (!WRITE_BF16_DGU) ? ld_cs_u4(dh_u4 + lane) : dh_u4[lane];
                BF16x8 gv, uv, dhv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                std::memcpy(&dhv, &dhr, sizeof(dhv));
                uint4 out_g, out_u;
                uint32_t* opg = reinterpret_cast<uint32_t*>(&out_g);
                uint32_t* opu = reinterpret_cast<uint32_t*>(&out_u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float2 dhf = __bfloat1622float2(dhv.p[i]);
                    float s0 = sigmoid_f32(gf.x);
                    float s1 = sigmoid_f32(gf.y);
                    float sg0 = gf.x * s0;
                    float sg1 = gf.y * s1;
                    float ds0 = s0 * (1.0f + gf.x * (1.0f - s0));
                    float ds1 = s1 * (1.0f + gf.y * (1.0f - s1));
                    float g0 = dhf.x * uf.x * ds0;
                    float g1 = dhf.y * uf.y * ds1;
                    float u0 = dhf.x * sg0;
                    float u1 = dhf.y * sg1;
                    dg_r[i * 2 + 0] = g0;
                    dg_r[i * 2 + 1] = g1;
                    du_r[i * 2 + 0] = u0;
                    du_r[i * 2 + 1] = u1;
                    if constexpr (WRITE_BF16_DGU) {
                        opg[i] = pack_bf16x2(g0, g1);
                        opu[i] = pack_bf16x2(u0, u1);
                    }
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(u0), fabsf(u1))));
                }
                if constexpr (WRITE_BF16_DGU) {
                    dg_u4[lane] = out_g;
                    du_u4[lane] = out_u;
                }
            }
            amax = warp_reduce_max(amax);
            const bool nz = (amax > kFp8MinAmax);
            const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
            if (lane == 0) s_dgu[r] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
            if (lane < n8) {
                uint2 og, ou;
                og.x = pack_e4m3x4(dg_r[0] * inv, dg_r[1] * inv, dg_r[2] * inv, dg_r[3] * inv);
                og.y = pack_e4m3x4(dg_r[4] * inv, dg_r[5] * inv, dg_r[6] * inv, dg_r[7] * inv);
                ou.x = pack_e4m3x4(du_r[0] * inv, du_r[1] * inv, du_r[2] * inv, du_r[3] * inv);
                ou.y = pack_e4m3x4(du_r[4] * inv, du_r[5] * inv, du_r[6] * inv, du_r[7] * inv);
                fp8_g[lane] = og;
                fp8_u[lane] = ou;
            }
        } else if (!WRITE_BF16_DGU && n8 <= 64) {
            float dg0[8]{}, du0[8]{}, dg1[8]{}, du1[8]{};
            float amax = 0.0f;
            {
                uint4 gr = ld_cs_u4(g_u4 + lane);
                uint4 ur = ld_cs_u4(u_u4 + lane);
                uint4 dhr = ld_cs_u4(dh_u4 + lane);
                BF16x8 gv, uv, dhv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                std::memcpy(&dhv, &dhr, sizeof(dhv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float2 dhf = __bfloat1622float2(dhv.p[i]);
                    float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
                    float g0 = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0));
                    float g1 = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1));
                    float u0 = dhf.x * gf.x * s0;
                    float u1 = dhf.y * gf.y * s1;
                    dg0[i * 2 + 0] = g0; dg0[i * 2 + 1] = g1;
                    du0[i * 2 + 0] = u0; du0[i * 2 + 1] = u1;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(u0), fabsf(u1))));
                }
            }
            if (lane + 32 < n8) {
                uint4 gr = ld_cs_u4(g_u4 + lane + 32);
                uint4 ur = ld_cs_u4(u_u4 + lane + 32);
                uint4 dhr = ld_cs_u4(dh_u4 + lane + 32);
                BF16x8 gv, uv, dhv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                std::memcpy(&dhv, &dhr, sizeof(dhv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float2 dhf = __bfloat1622float2(dhv.p[i]);
                    float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
                    float g0 = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0));
                    float g1 = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1));
                    float u0 = dhf.x * gf.x * s0;
                    float u1 = dhf.y * gf.y * s1;
                    dg1[i * 2 + 0] = g0; dg1[i * 2 + 1] = g1;
                    du1[i * 2 + 0] = u0; du1[i * 2 + 1] = u1;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(u0), fabsf(u1))));
                }
            }
            amax = warp_reduce_max(amax);
            const bool nz = (amax > kFp8MinAmax);
            const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
            if (lane == 0) s_dgu[r] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
            {
                uint2 og, ou;
                og.x = pack_e4m3x4(dg0[0] * inv, dg0[1] * inv, dg0[2] * inv, dg0[3] * inv);
                og.y = pack_e4m3x4(dg0[4] * inv, dg0[5] * inv, dg0[6] * inv, dg0[7] * inv);
                ou.x = pack_e4m3x4(du0[0] * inv, du0[1] * inv, du0[2] * inv, du0[3] * inv);
                ou.y = pack_e4m3x4(du0[4] * inv, du0[5] * inv, du0[6] * inv, du0[7] * inv);
                fp8_g[lane] = og;
                fp8_u[lane] = ou;
            }
            if (lane + 32 < n8) {
                uint2 og, ou;
                og.x = pack_e4m3x4(dg1[0] * inv, dg1[1] * inv, dg1[2] * inv, dg1[3] * inv);
                og.y = pack_e4m3x4(dg1[4] * inv, dg1[5] * inv, dg1[6] * inv, dg1[7] * inv);
                ou.x = pack_e4m3x4(du1[0] * inv, du1[1] * inv, du1[2] * inv, du1[3] * inv);
                ou.y = pack_e4m3x4(du1[4] * inv, du1[5] * inv, du1[6] * inv, du1[7] * inv);
                fp8_g[lane + 32] = og;
                fp8_u[lane + 32] = ou;
            }
        } else {
            float amax = 0.0f;
            for (int c8 = lane; c8 < n8; c8 += 32) {
                uint4 gr = g_u4[c8];
                uint4 ur = u_u4[c8];
                uint4 dhr = dh_u4[c8];
                BF16x8 gv, uv, dhv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                std::memcpy(&dhv, &dhr, sizeof(dhv));
                uint4 out_g, out_u;
                uint32_t* opg = reinterpret_cast<uint32_t*>(&out_g);
                uint32_t* opu = reinterpret_cast<uint32_t*>(&out_u);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float2 dhf = __bfloat1622float2(dhv.p[i]);
                    float s0 = sigmoid_f32(gf.x);
                    float s1 = sigmoid_f32(gf.y);
                    float g0 = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0));
                    float g1 = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1));
                    float u0 = dhf.x * gf.x * s0;
                    float u1 = dhf.y * gf.y * s1;
                    if constexpr (WRITE_BF16_DGU) {
                        opg[i] = pack_bf16x2(g0, g1);
                        opu[i] = pack_bf16x2(u0, u1);
                    }
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(u0), fabsf(u1))));
                }
                if constexpr (WRITE_BF16_DGU) {
                    dg_u4[c8] = out_g;
                    du_u4[c8] = out_u;
                }
            }
            amax = warp_reduce_max(amax);
            const bool nz = (amax > kFp8MinAmax);
            const float inv = nz ? __fdiv_rn(kFp8E4M3Max, amax) : 0.0f;
            if (lane == 0) s_dgu[r] = nz ? __fdiv_rn(amax, kFp8E4M3Max) : 1.0f;
            for (int c8 = lane; c8 < n8; c8 += 32) {
                if constexpr (WRITE_BF16_DGU) {
                    BF16x8 gv = load_bf16x8(dgu_row + c8 * 8);
                    BF16x8 uv = load_bf16x8(dgu_row + d_exp + c8 * 8);
                    fp8_g[c8] = bf16x8_to_fp8x8(gv, inv);
                    fp8_u[c8] = bf16x8_to_fp8x8(uv, inv);
                } else {
                    uint4 gr = g_u4[c8];
                    uint4 ur = u_u4[c8];
                    uint4 dhr = dh_u4[c8];
                    BF16x8 gv, uv, dhv;
                    std::memcpy(&gv, &gr, sizeof(gv));
                    std::memcpy(&uv, &ur, sizeof(uv));
                    std::memcpy(&dhv, &dhr, sizeof(dhv));
                    float dg_r[8], du_r[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 gf = __bfloat1622float2(gv.p[i]);
                        float2 uf = __bfloat1622float2(uv.p[i]);
                        float2 dhf = __bfloat1622float2(dhv.p[i]);
                        float s0 = sigmoid_f32(gf.x);
                        float s1 = sigmoid_f32(gf.y);
                        dg_r[i * 2 + 0] = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0)) * inv;
                        dg_r[i * 2 + 1] = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1)) * inv;
                        du_r[i * 2 + 0] = dhf.x * gf.x * s0 * inv;
                        du_r[i * 2 + 1] = dhf.y * gf.y * s1 * inv;
                    }
                    uint2 og, ou;
                    og.x = pack_e4m3x4(dg_r[0], dg_r[1], dg_r[2], dg_r[3]);
                    og.y = pack_e4m3x4(dg_r[4], dg_r[5], dg_r[6], dg_r[7]);
                    ou.x = pack_e4m3x4(du_r[0], du_r[1], du_r[2], du_r[3]);
                    ou.y = pack_e4m3x4(du_r[4], du_r[5], du_r[6], du_r[7]);
                    fp8_g[c8] = og;
                    fp8_u[c8] = ou;
                }
            }
        }
    }
}

/* Single-pass block-32 UE8M0 MXFP8 grouped SwiGLU backward (requires (d_exp & 31) == 0). */
__global__ void __launch_bounds__(256) k_qv7_swiglu_bwd_to_mxfp8_grouped(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ gu_pre_perm,
    const __nv_bfloat16* __restrict__ d_h_perm,
    uint8_t* __restrict__ d_gu_fp8,
    uint8_t* __restrict__ s_dgu_mx
) {
    __shared__ int32_t s_cnt[kMaxExperts];
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        s_cnt[i] = cnt[i];
        s_off[i] = off[i];
    }
    if (threadIdx.x == 0) s_off[E] = off[E];
    __syncthreads();

    const int total_rows = s_off[E];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int ql = lane & 3;
    const int qg = lane >> 2;
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;
    const int n8 = d_exp >> 3;
    const int kb_half = d_exp >> 5;
    const int kb_tot = kb_half * 2;
    const size_t gu_stride = static_cast<size_t>(2 * d_exp);

    for (int r = global_warp; r < total_rows; r += total_warps) {
        const int e = find_expert_for_row(r, E, s_off);
        if (r >= s_off[e] + s_cnt[e]) continue;
        const __nv_bfloat16* gu_row = gu_pre_perm + static_cast<size_t>(r) * gu_stride;
        const __nv_bfloat16* dh_row = d_h_perm + static_cast<size_t>(r) * d_exp;
        uint2* fp8_g = reinterpret_cast<uint2*>(d_gu_fp8 + static_cast<size_t>(r) * gu_stride);
        uint2* fp8_u = reinterpret_cast<uint2*>(d_gu_fp8 + static_cast<size_t>(r) * gu_stride + d_exp);
        const uint4* g_u4 = reinterpret_cast<const uint4*>(gu_row);
        const uint4* u_u4 = reinterpret_cast<const uint4*>(gu_row + d_exp);
        const uint4* dh_u4 = reinterpret_cast<const uint4*>(dh_row);
        uint8_t* s_dst = s_dgu_mx + static_cast<size_t>(r) * static_cast<size_t>(kb_tot);

        if (n8 <= 32) {
            float dg_r[8]{}, du_r[8]{};
            float amax_g = 0.0f, amax_u = 0.0f;
            if (lane < n8) {
                uint4 gr = ld_cs_u4(g_u4 + lane);
                uint4 ur = ld_cs_u4(u_u4 + lane);
                uint4 dhr = ld_cs_u4(dh_u4 + lane);
                BF16x8 gv, uv, dhv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                std::memcpy(&dhv, &dhr, sizeof(dhv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float2 dhf = __bfloat1622float2(dhv.p[i]);
                    float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
                    float g0 = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0));
                    float g1 = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1));
                    float u0 = dhf.x * gf.x * s0;
                    float u1 = dhf.y * gf.y * s1;
                    dg_r[i * 2 + 0] = g0; dg_r[i * 2 + 1] = g1;
                    du_r[i * 2 + 0] = u0; du_r[i * 2 + 1] = u1;
                    amax_g = fmaxf(amax_g, fmaxf(fabsf(g0), fabsf(g1)));
                    amax_u = fmaxf(amax_u, fmaxf(fabsf(u0), fabsf(u1)));
                }
            }
            amax_g = quad_reduce_max(amax_g);
            amax_u = quad_reduce_max(amax_u);
            float inv_g = 0.0f, inv_u = 0.0f;
            const uint8_t eg = amax_to_ue8m0(amax_g, inv_g);
            const uint8_t eu = amax_to_ue8m0(amax_u, inv_u);
            if (ql == 0 && qg < kb_half) {
                s_dst[qg] = eg;
                s_dst[kb_half + qg] = eu;
            }
            if (lane < n8) {
                uint2 og, ou;
                og.x = pack_e4m3x4(dg_r[0] * inv_g, dg_r[1] * inv_g, dg_r[2] * inv_g, dg_r[3] * inv_g);
                og.y = pack_e4m3x4(dg_r[4] * inv_g, dg_r[5] * inv_g, dg_r[6] * inv_g, dg_r[7] * inv_g);
                ou.x = pack_e4m3x4(du_r[0] * inv_u, du_r[1] * inv_u, du_r[2] * inv_u, du_r[3] * inv_u);
                ou.y = pack_e4m3x4(du_r[4] * inv_u, du_r[5] * inv_u, du_r[6] * inv_u, du_r[7] * inv_u);
                fp8_g[lane] = og;
                fp8_u[lane] = ou;
            }
        } else if (n8 <= 64) {
            float dg0[8]{}, du0[8]{}, dg1[8]{}, du1[8]{};
            float amax_g0 = 0.0f, amax_u0 = 0.0f, amax_g1 = 0.0f, amax_u1 = 0.0f;
            {
                uint4 gr = ld_cs_u4(g_u4 + lane);
                uint4 ur = ld_cs_u4(u_u4 + lane);
                uint4 dhr = ld_cs_u4(dh_u4 + lane);
                BF16x8 gv, uv, dhv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                std::memcpy(&dhv, &dhr, sizeof(dhv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float2 dhf = __bfloat1622float2(dhv.p[i]);
                    float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
                    float g0 = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0));
                    float g1 = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1));
                    float u0 = dhf.x * gf.x * s0;
                    float u1 = dhf.y * gf.y * s1;
                    dg0[i * 2 + 0] = g0; dg0[i * 2 + 1] = g1;
                    du0[i * 2 + 0] = u0; du0[i * 2 + 1] = u1;
                    amax_g0 = fmaxf(amax_g0, fmaxf(fabsf(g0), fabsf(g1)));
                    amax_u0 = fmaxf(amax_u0, fmaxf(fabsf(u0), fabsf(u1)));
                }
            }
            if (lane + 32 < n8) {
                uint4 gr = ld_cs_u4(g_u4 + lane + 32);
                uint4 ur = ld_cs_u4(u_u4 + lane + 32);
                uint4 dhr = ld_cs_u4(dh_u4 + lane + 32);
                BF16x8 gv, uv, dhv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                std::memcpy(&dhv, &dhr, sizeof(dhv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float2 dhf = __bfloat1622float2(dhv.p[i]);
                    float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
                    float g0 = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0));
                    float g1 = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1));
                    float u0 = dhf.x * gf.x * s0;
                    float u1 = dhf.y * gf.y * s1;
                    dg1[i * 2 + 0] = g0; dg1[i * 2 + 1] = g1;
                    du1[i * 2 + 0] = u0; du1[i * 2 + 1] = u1;
                    amax_g1 = fmaxf(amax_g1, fmaxf(fabsf(g0), fabsf(g1)));
                    amax_u1 = fmaxf(amax_u1, fmaxf(fabsf(u0), fabsf(u1)));
                }
            }
            amax_g0 = quad_reduce_max(amax_g0);
            amax_u0 = quad_reduce_max(amax_u0);
            amax_g1 = quad_reduce_max(amax_g1);
            amax_u1 = quad_reduce_max(amax_u1);
            float inv_g0 = 0.0f, inv_u0 = 0.0f, inv_g1 = 0.0f, inv_u1 = 0.0f;
            const uint8_t eg0 = amax_to_ue8m0(amax_g0, inv_g0);
            const uint8_t eu0 = amax_to_ue8m0(amax_u0, inv_u0);
            const uint8_t eg1 = amax_to_ue8m0(amax_g1, inv_g1);
            const uint8_t eu1 = amax_to_ue8m0(amax_u1, inv_u1);
            if (ql == 0) {
                s_dst[qg] = eg0;
                s_dst[kb_half + qg] = eu0;
                if (qg + 8 < kb_half) {
                    s_dst[qg + 8] = eg1;
                    s_dst[kb_half + qg + 8] = eu1;
                }
            }
            {
                uint2 og, ou;
                og.x = pack_e4m3x4(dg0[0] * inv_g0, dg0[1] * inv_g0, dg0[2] * inv_g0, dg0[3] * inv_g0);
                og.y = pack_e4m3x4(dg0[4] * inv_g0, dg0[5] * inv_g0, dg0[6] * inv_g0, dg0[7] * inv_g0);
                ou.x = pack_e4m3x4(du0[0] * inv_u0, du0[1] * inv_u0, du0[2] * inv_u0, du0[3] * inv_u0);
                ou.y = pack_e4m3x4(du0[4] * inv_u0, du0[5] * inv_u0, du0[6] * inv_u0, du0[7] * inv_u0);
                fp8_g[lane] = og;
                fp8_u[lane] = ou;
            }
            if (lane + 32 < n8) {
                uint2 og, ou;
                og.x = pack_e4m3x4(dg1[0] * inv_g1, dg1[1] * inv_g1, dg1[2] * inv_g1, dg1[3] * inv_g1);
                og.y = pack_e4m3x4(dg1[4] * inv_g1, dg1[5] * inv_g1, dg1[6] * inv_g1, dg1[7] * inv_g1);
                ou.x = pack_e4m3x4(du1[0] * inv_u1, du1[1] * inv_u1, du1[2] * inv_u1, du1[3] * inv_u1);
                ou.y = pack_e4m3x4(du1[4] * inv_u1, du1[5] * inv_u1, du1[6] * inv_u1, du1[7] * inv_u1);
                fp8_g[lane + 32] = og;
                fp8_u[lane + 32] = ou;
            }
        } else {
            for (int kb = qg; kb < kb_half; kb += 8) {
                const int c8 = (kb << 2) + ql;
                float dg_r[8]{}, du_r[8]{};
                float amax_g = 0.0f, amax_u = 0.0f;
                if (c8 < n8) {
                    uint4 gr = ld_cs_u4(g_u4 + c8);
                    uint4 ur = ld_cs_u4(u_u4 + c8);
                    uint4 dhr = ld_cs_u4(dh_u4 + c8);
                    BF16x8 gv, uv, dhv;
                    std::memcpy(&gv, &gr, sizeof(gv));
                    std::memcpy(&uv, &ur, sizeof(uv));
                    std::memcpy(&dhv, &dhr, sizeof(dhv));
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 gf = __bfloat1622float2(gv.p[i]);
                        float2 uf = __bfloat1622float2(uv.p[i]);
                        float2 dhf = __bfloat1622float2(dhv.p[i]);
                        float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
                        float g0 = dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0));
                        float g1 = dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1));
                        float u0 = dhf.x * gf.x * s0;
                        float u1 = dhf.y * gf.y * s1;
                        dg_r[i * 2 + 0] = g0; dg_r[i * 2 + 1] = g1;
                        du_r[i * 2 + 0] = u0; du_r[i * 2 + 1] = u1;
                        amax_g = fmaxf(amax_g, fmaxf(fabsf(g0), fabsf(g1)));
                        amax_u = fmaxf(amax_u, fmaxf(fabsf(u0), fabsf(u1)));
                    }
                }
                amax_g = quad_reduce_max(amax_g);
                amax_u = quad_reduce_max(amax_u);
                float inv_g = 0.0f, inv_u = 0.0f;
                const uint8_t eg = amax_to_ue8m0(amax_g, inv_g);
                const uint8_t eu = amax_to_ue8m0(amax_u, inv_u);
                if (ql == 0) {
                    s_dst[kb] = eg;
                    s_dst[kb_half + kb] = eu;
                }
                if (c8 < n8) {
                    uint2 og, ou;
                    og.x = pack_e4m3x4(dg_r[0] * inv_g, dg_r[1] * inv_g, dg_r[2] * inv_g, dg_r[3] * inv_g);
                    og.y = pack_e4m3x4(dg_r[4] * inv_g, dg_r[5] * inv_g, dg_r[6] * inv_g, dg_r[7] * inv_g);
                    ou.x = pack_e4m3x4(du_r[0] * inv_u, du_r[1] * inv_u, du_r[2] * inv_u, du_r[3] * inv_u);
                    ou.y = pack_e4m3x4(du_r[4] * inv_u, du_r[5] * inv_u, du_r[6] * inv_u, du_r[7] * inv_u);
                    fp8_g[c8] = og;
                    fp8_u[c8] = ou;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_qv7_swiglu_bwd_grouped(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ gu_pre_perm,
    const __nv_bfloat16* __restrict__ d_h_perm,
    __nv_bfloat16* __restrict__ d_gu_perm
) {
    __shared__ int32_t s_cnt[kMaxExperts];
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        s_cnt[i] = cnt[i];
        s_off[i] = off[i];
    }
    if (threadIdx.x == 0) s_off[E] = off[E];
    __syncthreads();

    const int total_rows = s_off[E];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int global_warp = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;
    const size_t gu_stride = static_cast<size_t>(2 * d_exp);
    const bool vec8 = ((d_exp & 7) == 0) && is_aligned16(gu_pre_perm) && is_aligned16(d_h_perm) && is_aligned16(d_gu_perm);

    for (int r = global_warp; r < total_rows; r += total_warps) {
        const int e = find_expert_for_row(r, E, s_off);
        if (r >= s_off[e] + s_cnt[e]) continue;
        const __nv_bfloat16* gu_row = gu_pre_perm + static_cast<size_t>(r) * gu_stride;
        const __nv_bfloat16* dh_row = d_h_perm + static_cast<size_t>(r) * d_exp;
        __nv_bfloat16* dgu_row = d_gu_perm + static_cast<size_t>(r) * gu_stride;
        if (vec8) {
            const int n8 = d_exp >> 3;
            const uint4* g_u4 = reinterpret_cast<const uint4*>(gu_row);
            const uint4* u_u4 = reinterpret_cast<const uint4*>(gu_row + d_exp);
            const uint4* dh_u4 = reinterpret_cast<const uint4*>(dh_row);
            uint4* dg_u4 = reinterpret_cast<uint4*>(dgu_row);
            uint4* du_u4 = reinterpret_cast<uint4*>(dgu_row + d_exp);
            for (int c8 = lane; c8 < n8; c8 += 32) {
                uint4 gr = g_u4[c8], ur = u_u4[c8], dhr = dh_u4[c8];
                BF16x8 gv, uv, dhv;
                std::memcpy(&gv, &gr, sizeof(gv));
                std::memcpy(&uv, &ur, sizeof(uv));
                std::memcpy(&dhv, &dhr, sizeof(dhv));
                uint4 og, ou;
                uint32_t* opg = reinterpret_cast<uint32_t*>(&og);
                uint32_t* opu = reinterpret_cast<uint32_t*>(&ou);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 gf = __bfloat1622float2(gv.p[i]);
                    float2 uf = __bfloat1622float2(uv.p[i]);
                    float2 dhf = __bfloat1622float2(dhv.p[i]);
                    float s0 = sigmoid_f32(gf.x), s1 = sigmoid_f32(gf.y);
                    opg[i] = pack_bf16x2(dhf.x * uf.x * s0 * (1.0f + gf.x * (1.0f - s0)),
                                         dhf.y * uf.y * s1 * (1.0f + gf.y * (1.0f - s1)));
                    opu[i] = pack_bf16x2(dhf.x * gf.x * s0, dhf.y * gf.y * s1);
                }
                dg_u4[c8] = og;
                du_u4[c8] = ou;
            }
        } else {
            for (int d = lane; d < d_exp; d += 32) {
                const float g = __bfloat162float(gu_row[d]);
                const float u = __bfloat162float(gu_row[d_exp + d]);
                const float dh = __bfloat162float(dh_row[d]);
                const float s = sigmoid_f32(g);
                const float sg = g * s;
                const float ds = s * (1.0f + g * (1.0f - s));
                dgu_row[d] = __float2bfloat16_rn(dh * u * ds);
                dgu_row[d_exp + d] = __float2bfloat16_rn(dh * sg);
            }
        }
    }
}

/* ============================================================================
 * 4. GPU-Dynamic Persistent PTX mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32
 *    Grouped GEMM for fwd & bwd_dx (BM=128, BN=64, BK=64, STAGES=4, 48 KB smem):
 *      C_bf16[off[e]:off[e]+cnt[e], N_out] =
 *          (A_fp8[off[e]:off[e]+cnt[e], K_red] @ B_fp8[e, N_out, K_red]^T)
 *          * (sA[off[e]:off[e]+cnt[e]] outer sB[e, N_out]) + bias_f32[e, N_out]
 *    Strictly reads cnt[e] & off[e] on GPU -> ZERO host sync, ZERO tail leakage!
 * ============================================================================ */
template <bool HAS_BIAS, bool FULL_NK>
__global__ void __launch_bounds__(kFwdThreads, 2) k_qv7_moe_grouped_fp8_fwd_dx_mma(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ sA_scale,
    const float* __restrict__ sB_scale,
    const float* __restrict__ bias_f32,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    __nv_bfloat16* __restrict__ C_bf16,
    int E,
    int N_out,
    int K_red
) {
    struct __align__(16) SmemFwd {
        uint8_t sA[kFwdStages][kFwdBM * kFwdBK]; /* 32 KB */
        uint8_t sB[kFwdStages][kFwdBN * kFwdBK]; /* 16 KB */
    };
    __shared__ SmemFwd smem;
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(&smem.sA[0][0]);

    const int warp = threadIdx.x >> 5;
    const int warp_m = warp >> 1; /* 0..3 -> 32 rows */
    const int warp_n = warp & 1;  /* 0..1 -> 32 cols */

    const int n_tiles = FULL_NK ? (N_out >> 6) : ((N_out + kFwdBN - 1) / kFwdBN);
    const int num_k_tiles = FULL_NK ? (K_red >> 6) : ((K_red + kFwdBK - 1) / kFwdBK);
    const size_t stride_b_exp = static_cast<size_t>(N_out) * static_cast<size_t>(K_red);

    int cur_e = -1;
    int cur_tile_base = 0;
    int cur_tile_end = 0;
    int cur_off0 = 0;
    int cur_me = 0;

    for (int tile_idx = blockIdx.x; ; tile_idx += gridDim.x) {
        while (tile_idx >= cur_tile_end) {
            ++cur_e;
            if (cur_e >= E) break;
            cur_tile_base = cur_tile_end;
            cur_me = __ldg(expert_cnt + cur_e);
            cur_off0 = __ldg(expert_off + cur_e);
            int mt = (cur_me > 0) ? ((cur_me + kFwdBM - 1) / kFwdBM) : 0;
            cur_tile_end = cur_tile_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / n_tiles;
        const int n_tile = local - m_tile * n_tiles;
        const int m0 = m_tile * kFwdBM;
        const int n0 = n_tile * kFwdBN;

        const uint8_t* A_e = A_fp8 + static_cast<size_t>(cur_off0) * K_red;
        const uint8_t* B_e = B_fp8 + static_cast<size_t>(cur_e) * stride_b_exp;

        auto issue_k_tile = [&](int kt, int stage) {
            const int k0 = kt * kFwdBK;
            if constexpr (FULL_NK) {
                if (m0 + kFwdBM <= cur_me) {
                    load_rx64_swz64b<kFwdBM, kFwdThreads, true, true>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                } else {
                    load_rx64_swz64b<kFwdBM, kFwdThreads, false, true>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                }
                load_rx64_swz64b<kFwdBN, kFwdThreads, true, true>(smem.sB[stage], B_e, static_cast<size_t>(K_red), n0, N_out, k0, K_red);
            } else {
                load_rx64_swz64b<kFwdBM, kFwdThreads, false, false>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                load_rx64_swz64b<kFwdBN, kFwdThreads, false, false>(smem.sB[stage], B_e, static_cast<size_t>(K_red), n0, N_out, k0, K_red);
            }
        };

        if (0 < num_k_tiles) issue_k_tile(0, 0);
        cp_async_commit();
        if (1 < num_k_tiles) issue_k_tile(1, 1);
        cp_async_commit();
        if (2 < num_k_tiles) issue_k_tile(2, 2);
        cp_async_commit();
        cp_async_wait<2>();
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                acc[m16][n8][0] = 0.0f; acc[m16][n8][1] = 0.0f;
                acc[m16][n8][2] = 0.0f; acc[m16][n8][3] = 0.0f;
            }
        }

        int cur_stage = 0;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int nxt_stage = (cur_stage + 3) & 3;
            if (kt + 3 < num_k_tiles) {
                issue_k_tile(kt + 3, nxt_stage);
            }
            cp_async_commit();

            const uint8_t* sA_cur = smem.sA[cur_stage];
            const uint8_t* sB_cur = smem.sB[cur_stage];

            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int m16 = 0; m16 < 2; ++m16) {
                    ldmatrix_a_16x32_swz64b(a_reg[m16], sA_cur, warp_m * 32 + m16 * 16, ks * 2);
                }
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x32_swz64b(b0, b1, sB_cur, warp_n * 32 + n16 * 16, ks * 2);
                    #pragma unroll
                    for (int m16 = 0; m16 < 2; ++m16) {
                        mma_m16n8k32_e4m3(acc[m16][n16 * 2 + 0], a_reg[m16], b0);
                        mma_m16n8k32_e4m3(acc[m16][n16 * 2 + 1], a_reg[m16], b1);
                    }
                }
            }

            cp_async_wait<2>();
            __syncthreads();
            cur_stage = (cur_stage + 1) & 3;
        }

        cp_async_wait<0>();
        __syncthreads();

        const float* sA_e = sA_scale + cur_off0;
        const float* sB_e = sB_scale + static_cast<size_t>(cur_e) * N_out;
        const float* bias_e = HAS_BIAS ? (bias_f32 + static_cast<size_t>(cur_e) * N_out) : nullptr;
        __nv_bfloat16* C_e = C_bf16 + static_cast<size_t>(cur_off0) * N_out;
        const bool full_m = (m0 + kFwdBM <= cur_me);
        const bool full_n = FULL_NK || (n0 + kFwdBN <= N_out);
        if (full_m && full_n) {
            epilogue_store_128x64_fp8_scaled<true, HAS_BIAS>(
                sC_alias, acc, sA_e, sB_e, bias_e, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out);
        } else {
            epilogue_store_128x64_fp8_scaled<false, HAS_BIAS>(
                sC_alias, acc, sA_e, sB_e, bias_e, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out);
        }
        __syncthreads();
    }
}

/* Native sm_120a Hardware MXFP8 (block-32 UE8M0) GPU-Dynamic Grouped GEMM for fwd & bwd_dx.
 * Same 49,152 B SMEM (2 CTAs/SM), ZERO epilogue scale multiplies, 8x finer dynamic-range tracking!
 */
template <bool HAS_BIAS, bool FULL_NK>
__global__ void __launch_bounds__(kFwdThreads, 2) k_qv7_moe_grouped_fp8_fwd_dx_mxfp8(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ B_fp8,
    const uint8_t* __restrict__ sA_mx,
    const uint8_t* __restrict__ sB_mx,
    const float* __restrict__ bias_f32,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    __nv_bfloat16* __restrict__ C_bf16,
    int E,
    int N_out,
    int K_red
) {
    struct __align__(16) SmemFwd {
        uint8_t sA[kFwdStages][kFwdBM * kFwdBK];
        uint8_t sB[kFwdStages][kFwdBN * kFwdBK];
    };
    __shared__ SmemFwd smem;
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(&smem.sA[0][0]);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    const int n_tiles = FULL_NK ? (N_out >> 6) : ((N_out + kFwdBN - 1) / kFwdBN);
    const int num_k_tiles = FULL_NK ? (K_red >> 6) : ((K_red + kFwdBK - 1) / kFwdBK);
    const int k_blks = (K_red + 31) >> 5;
    const size_t stride_b_exp = static_cast<size_t>(N_out) * static_cast<size_t>(K_red);
    const size_t stride_sb_exp = static_cast<size_t>(N_out) * static_cast<size_t>(k_blks);

    int cur_e = -1;
    int cur_tile_base = 0;
    int cur_tile_end = 0;
    int cur_off0 = 0;
    int cur_me = 0;

    for (int tile_idx = blockIdx.x; ; tile_idx += gridDim.x) {
        while (tile_idx >= cur_tile_end) {
            ++cur_e;
            if (cur_e >= E) break;
            cur_tile_base = cur_tile_end;
            cur_me = __ldg(expert_cnt + cur_e);
            cur_off0 = __ldg(expert_off + cur_e);
            int mt = (cur_me > 0) ? ((cur_me + kFwdBM - 1) / kFwdBM) : 0;
            cur_tile_end = cur_tile_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / n_tiles;
        const int n_tile = local - m_tile * n_tiles;
        const int m0 = m_tile * kFwdBM;
        const int n0 = n_tile * kFwdBN;

        const uint8_t* A_e = A_fp8 + static_cast<size_t>(cur_off0) * K_red;
        const uint8_t* B_e = B_fp8 + static_cast<size_t>(cur_e) * stride_b_exp;
        const uint8_t* sA_mx_e = sA_mx + static_cast<size_t>(cur_off0) * k_blks;
        const uint8_t* sB_mx_e = sB_mx + static_cast<size_t>(cur_e) * stride_sb_exp;

        auto issue_k_tile = [&](int kt, int stage) {
            const int k0 = kt * kFwdBK;
            if constexpr (FULL_NK) {
                if (m0 + kFwdBM <= cur_me) {
                    load_rx64_swz64b<kFwdBM, kFwdThreads, true, true>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                } else {
                    load_rx64_swz64b<kFwdBM, kFwdThreads, false, true>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                }
                load_rx64_swz64b<kFwdBN, kFwdThreads, true, true>(smem.sB[stage], B_e, static_cast<size_t>(K_red), n0, N_out, k0, K_red);
            } else {
                load_rx64_swz64b<kFwdBM, kFwdThreads, false, false>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                load_rx64_swz64b<kFwdBN, kFwdThreads, false, false>(smem.sB[stage], B_e, static_cast<size_t>(K_red), n0, N_out, k0, K_red);
            }
        };

        if (0 < num_k_tiles) issue_k_tile(0, 0);
        cp_async_commit();
        if (1 < num_k_tiles) issue_k_tile(1, 1);
        cp_async_commit();
        if (2 < num_k_tiles) issue_k_tile(2, 2);
        cp_async_commit();
        cp_async_wait<2>();
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                acc[m16][n8][0] = 0.0f; acc[m16][n8][1] = 0.0f;
                acc[m16][n8][2] = 0.0f; acc[m16][n8][3] = 0.0f;
            }
        }

        const int ro_a = (tid == 1) ? 8 : 0;
        const int mr0 = m0 + warp_m * 32 + gid + ro_a;
        const int mr1 = mr0 + 16;
        const bool a0_ok = (tid < 2) && (mr0 < cur_me);
        const bool a1_ok = (tid < 2) && (mr1 < cur_me);
        const int nr_base = n0 + warp_n * 32 + gid;

        int cur_stage = 0;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int nxt_stage = (cur_stage + 3) & 3;
            if (kt + 3 < num_k_tiles) {
                issue_k_tile(kt + 3, nxt_stage);
            }
            cp_async_commit();

            const uint8_t* sA_cur = smem.sA[cur_stage];
            const uint8_t* sB_cur = smem.sB[cur_stage];

            #pragma unroll 1
            for (int ks = 0; ks < 2; ++ks) {
                const int kb = kt * 2 + ks;
                const bool kb_ok = FULL_NK || (kb < k_blks);
                const uint32_t sa0 = (kb_ok && a0_ok) ? static_cast<uint32_t>(__ldg(sA_mx_e + static_cast<size_t>(mr0) * k_blks + kb)) : 127u;
                const uint32_t sa1 = (kb_ok && a1_ok) ? static_cast<uint32_t>(__ldg(sA_mx_e + static_cast<size_t>(mr1) * k_blks + kb)) : 127u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int m16 = 0; m16 < 2; ++m16) {
                    ldmatrix_a_16x32_swz64b(a_reg[m16], sA_cur, warp_m * 32 + m16 * 16, ks * 2);
                }
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x32_swz64b(b0, b1, sB_cur, warp_n * 32 + n16 * 16, ks * 2);
                    const int nr0 = nr_base + n16 * 16;
                    const int nr1 = nr0 + 8;
                    const uint32_t sb0 = (tid == 0 && kb_ok && (FULL_NK || nr0 < N_out))
                        ? static_cast<uint32_t>(__ldg(sB_mx_e + static_cast<size_t>(nr0) * k_blks + kb)) : 127u;
                    const uint32_t sb1 = (tid == 0 && kb_ok && (FULL_NK || nr1 < N_out))
                        ? static_cast<uint32_t>(__ldg(sB_mx_e + static_cast<size_t>(nr1) * k_blks + kb)) : 127u;
                    mma_m16n8k32_mxfp8(acc[0][n16 * 2 + 0], a_reg[0], b0, sa0, sb0);
                    mma_m16n8k32_mxfp8(acc[0][n16 * 2 + 1], a_reg[0], b1, sa0, sb1);
                    mma_m16n8k32_mxfp8(acc[1][n16 * 2 + 0], a_reg[1], b0, sa1, sb0);
                    mma_m16n8k32_mxfp8(acc[1][n16 * 2 + 1], a_reg[1], b1, sa1, sb1);
                }
            }

            cp_async_wait<2>();
            __syncthreads();
            cur_stage = (cur_stage + 1) & 3;
        }

        cp_async_wait<0>();
        __syncthreads();

        const float* bias_e = HAS_BIAS ? (bias_f32 + static_cast<size_t>(cur_e) * N_out) : nullptr;
        __nv_bfloat16* C_e = C_bf16 + static_cast<size_t>(cur_off0) * N_out;
        const bool full_m = (m0 + kFwdBM <= cur_me);
        const bool full_n = FULL_NK || (n0 + kFwdBN <= N_out);
        if (full_m && full_n) {
            epilogue_store_128x64_mxfp8<true, HAS_BIAS>(
                sC_alias, acc, bias_e, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out);
        } else {
            epilogue_store_128x64_mxfp8<false, HAS_BIAS>(
                sC_alias, acc, bias_e, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out);
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 5. Fused Per-Expert Transpose-Quantizer + dBias Accumulation for bwd_dw
 *    - Pads active experts to ceil_64(cnt[e]) (matches kDwBK=64!), strictly
 *      zero-filling [cnt[e], m_e_pad) so zero tail leakage into dW!
 *    - For dY CTAs (!is_x), fuses dBias_f32[e, n] += sum_{m < cnt[e]} dY[m, n]
 *      in the exact same Pass 1 read (ZERO extra HBM pass!).
 *    - When GATHER_X == true, gathers X from inp_k[perm_tok[off0 + m], :]
 *      (eliminating k_moe_rescatter_inp & k_moe_zero_pad_rows!).
 *    - Precondition: (N & 15) == 0 && (K & 15) == 0.
 * ============================================================================ */
__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
    if (val > 0.0f) {
        int cur = __ldcg(reinterpret_cast<const int*>(addr));
        if (val > __int_as_float(cur)) {
            atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
        }
    }
}

/* Split-M Pass 1: Parallel col-amax + fused dBias across (e, f_tile, blockIdx.y).
 * Caller MUST zero s_dy (E*N) and s_x (E*K) before launching.
 * Stores scale = amax / 448.0f directly in s_dy/s_x (exact match to dw_mma!).
 * When SWIGLU_X == true and is_x == true, computes silu(g)*u on the fly from
 * gu_pre_perm (stride 2*K), completely eliminating k_qv7_swiglu_fwd_grouped!
 */
template <bool GATHER_X, bool SWIGLU_X, bool DY_FP8 = false, bool X_FP8 = false>
__global__ void __launch_bounds__(256) k_qv7_moe_dw_amax_dbias(
    const __nv_bfloat16* __restrict__ dY_perm_bf16,
    const __nv_bfloat16* __restrict__ X_bf16,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    const int32_t* __restrict__ pad_off,
    float* __restrict__ s_dy,
    float* __restrict__ s_x,
    float* __restrict__ dbias_f32,
    int E,
    int N,
    int K,
    int dy_f_tiles,
    int x_f_tiles,
    int dy_blocks,
    const uint8_t* __restrict__ dY_perm_fp8 = nullptr,
    const float* __restrict__ s_dy_row = nullptr,
    const uint8_t* __restrict__ X_perm_fp8 = nullptr,
    const float* __restrict__ s_x_row = nullptr,
    const uint8_t* __restrict__ s_dy_row_mx = nullptr,
    const uint8_t* __restrict__ s_x_row_mx = nullptr
) {
    constexpr int TK = 32;
    struct __align__(16) SmemAmax {
        float col[8][TK];
        float db[8][TK];
    };
    __shared__ SmemAmax smem;

    const bool is_x = (blockIdx.x >= dy_blocks);
    const int bid = is_x ? (blockIdx.x - dy_blocks) : blockIdx.x;
    int e, f_tile;
    if (GATHER_X && is_x) {
        f_tile = bid / E;
        e = bid - f_tile * E;
    } else {
        const int f_tiles = is_x ? x_f_tiles : dy_f_tiles;
        e = bid / f_tiles;
        f_tile = bid - e * f_tiles;
    }

    const int m_e = __ldg(expert_cnt + e);
    const int m_start = static_cast<int>(blockIdx.y) * 64;
    if (m_e <= m_start) return;
    const int off0 = __ldg(expert_off + e);

    const int F = is_x ? K : N;
    const int f0 = f_tile << 5;
    const bool do_gather = GATHER_X && is_x;
    const bool do_swiglu = SWIGLU_X && is_x;
    const bool do_dy_fp8 = DY_FP8 && !is_x;
    const bool do_x_fp8 = X_FP8 && is_x;
    const size_t src_stride = do_swiglu ? static_cast<size_t>(2 * K) : static_cast<size_t>(F);

    const __nv_bfloat16* src_base = is_x
        ? (do_gather ? X_bf16 : (X_bf16 ? (X_bf16 + static_cast<size_t>(off0) * src_stride) : nullptr))
        : (dY_perm_bf16 ? (dY_perm_bf16 + static_cast<size_t>(off0) * N) : nullptr);
    const uint8_t* src_fp8_base = do_dy_fp8
        ? (dY_perm_fp8 + static_cast<size_t>(off0) * N)
        : (do_x_fp8 ? (X_perm_fp8 + static_cast<size_t>(off0) * K) : nullptr);
    const int f_k_blks = (F + 31) >> 5;
    const float* s_row_e = do_dy_fp8
        ? (s_dy_row ? (s_dy_row + off0) : nullptr)
        : (do_x_fp8 ? (s_x_row ? (s_x_row + off0) : nullptr) : nullptr);
    const uint8_t* s_row_mx_e = do_dy_fp8
        ? (s_dy_row_mx ? (s_dy_row_mx + static_cast<size_t>(off0) * f_k_blks) : nullptr)
        : (do_x_fp8 ? (s_x_row_mx ? (s_x_row_mx + static_cast<size_t>(off0) * f_k_blks) : nullptr) : nullptr);
    float* scale_e = is_x
        ? (s_x + static_cast<size_t>(e) * K)
        : (s_dy + static_cast<size_t>(e) * N);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int r_local = tid >> 2; /* 0..63 */
    const int c8 = tid & 3;
    const int kb = c8 << 3;
    const bool col_ok = (f0 + kb + 8 <= F);
    const bool need_db = (!is_x && dbias_f32 != nullptr);

    const int m_stride = static_cast<int>(gridDim.y) * 64;
    float amax_r[8];
    float db_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { amax_r[j] = 0.0f; db_acc[j] = 0.0f; }

    for (int m0 = m_start; m0 < m_e; m0 += m_stride) {
        const int m = m0 + r_local;
        const bool m_ok = (m < m_e);
        float sr_sh = 0.0f;
        if ((do_dy_fp8 || do_x_fp8) && c8 == 0 && m_ok) {
            sr_sh = s_row_mx_e
                ? ue8m0_to_f32(__ldg(s_row_mx_e + static_cast<size_t>(m) * f_k_blks + f_tile))
                : __ldg(s_row_e + m);
        }
        if (do_dy_fp8 || do_x_fp8) {
            sr_sh = __shfl_sync(0xffffffffu, sr_sh, tid & ~3);
        }
        if (col_ok && m_ok) {
                if (do_dy_fp8 || do_x_fp8) {
                    const float sr = sr_sh;
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src_fp8_base + static_cast<size_t>(m) * F + f0 + kb));
                    float fv[8];
                    fp8x8_to_f32(raw, fv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float v = fv[j] * sr;
                        amax_r[j] = fmaxf(amax_r[j], fabsf(v));
                        if (need_db) db_acc[j] += v;
                    }
                } else {
                    const int row_idx = do_gather ? __ldg(perm_tok + off0 + m) : m;
                    const __nv_bfloat16* gptr = src_base + static_cast<size_t>(row_idx) * src_stride + f0 + kb;
                    if (do_swiglu) {
                        BF16x8 gv = load_bf16x8(gptr);
                        BF16x8 uv = load_bf16x8(gptr + K);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 gf = __bfloat1622float2(gv.p[j]);
                            float2 uf = __bfloat1622float2(uv.p[j]);
                            float y0 = (gf.x * sigmoid_f32(gf.x)) * uf.x;
                            float y1 = (gf.y * sigmoid_f32(gf.y)) * uf.y;
                            amax_r[j * 2 + 0] = fmaxf(amax_r[j * 2 + 0], fabsf(y0));
                            amax_r[j * 2 + 1] = fmaxf(amax_r[j * 2 + 1], fabsf(y1));
                        }
                    } else {
                        BF16x8 v0 = load_bf16x8(gptr);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 a0 = __bfloat1622float2(v0.p[j]);
                            amax_r[j * 2 + 0] = fmaxf(amax_r[j * 2 + 0], fabsf(a0.x));
                            amax_r[j * 2 + 1] = fmaxf(amax_r[j * 2 + 1], fabsf(a0.y));
                            if (need_db) {
                                db_acc[j * 2 + 0] += a0.x;
                                db_acc[j * 2 + 1] += a0.y;
                            }
                        }
                    }
                }
            }
        }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = amax_r[j];
        float bx = db_acc[j];
        #pragma unroll
        for (int s = 16; s >= 4; s >>= 1) {
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, s));
            if (need_db) bx += __shfl_xor_sync(0xffffffffu, bx, s);
        }
        if ((r_local & 7) == 0) {
            smem.col[warp][kb + j] = x;
            if (need_db) smem.db[warp][kb + j] = bx;
        }
    }
    __syncthreads();

    if (tid < TK && (f0 + tid < F)) {
        float m = 0.0f;
        float dbs = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, smem.col[w][tid]);
            if (need_db) dbs += smem.db[w][tid];
        }
        if (m > kFp8MinAmax) {
            atomic_max_nonneg_f32(&scale_e[f0 + tid], __fdiv_rn(m, kFp8E4M3Max));
        }
        if (need_db && dbs != 0.0f) {
            red_global_add_f32(&dbias_f32[static_cast<size_t>(e) * N + f0 + tid], dbs);
        }
    }
    (void)pad_off;
}

/* Split-M Pass 2: Parallel FP8 transpose-quantize with exact zero-fill on [m_e, m_e_pad). */
template <bool GATHER_X, bool SWIGLU_X, bool DY_FP8 = false, bool X_FP8 = false>
__global__ void __launch_bounds__(256) k_qv7_moe_dw_quant_tr(
    const __nv_bfloat16* __restrict__ dY_perm_bf16,
    const __nv_bfloat16* __restrict__ X_bf16,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    const int32_t* __restrict__ pad_off,
    uint8_t* __restrict__ dY_t_fp8,
    uint8_t* __restrict__ X_t_fp8,
    const float* __restrict__ s_dy,
    const float* __restrict__ s_x,
    int E,
    int N,
    int K,
    int dy_f_tiles,
    int x_f_tiles,
    int dy_blocks,
    const uint8_t* __restrict__ dY_perm_fp8 = nullptr,
    const float* __restrict__ s_dy_row = nullptr,
    const uint8_t* __restrict__ X_perm_fp8 = nullptr,
    const float* __restrict__ s_x_row = nullptr,
    const uint8_t* __restrict__ s_dy_row_mx = nullptr,
    const uint8_t* __restrict__ s_x_row_mx = nullptr
) {
    constexpr int TK = 32;
    constexpr int T_STRIDE = 68;
    __shared__ __align__(16) uint8_t s_tile[TK][T_STRIDE];
    __shared__ __align__(16) float smem_inv[TK];

    const bool is_x = (blockIdx.x >= dy_blocks);
    const int bid = is_x ? (blockIdx.x - dy_blocks) : blockIdx.x;
    int e, f_tile;
    if (GATHER_X && is_x) {
        f_tile = bid / E;
        e = bid - f_tile * E;
    } else {
        const int f_tiles = is_x ? x_f_tiles : dy_f_tiles;
        e = bid / f_tiles;
        f_tile = bid - e * f_tiles;
    }

    const int m_e = __ldg(expert_cnt + e);
    if (m_e <= 0) return;
    const int pad_off0 = __ldg(pad_off + e);
    const int pad_off1 = __ldg(pad_off + e + 1);
    const int m_e_pad = pad_off1 - pad_off0;
    const int m_start = static_cast<int>(blockIdx.y) * 64;
    if (m_start >= m_e_pad) return;
    const int off0 = __ldg(expert_off + e);

    const int F = is_x ? K : N;
    const int f0 = f_tile << 5;
    const bool do_gather = GATHER_X && is_x;
    const bool do_swiglu = SWIGLU_X && is_x;
    const bool do_dy_fp8 = DY_FP8 && !is_x;
    const bool do_x_fp8 = X_FP8 && is_x;
    const size_t src_stride = do_swiglu ? static_cast<size_t>(2 * K) : static_cast<size_t>(F);

    const __nv_bfloat16* src_base = is_x
        ? (do_gather ? X_bf16 : (X_bf16 ? (X_bf16 + static_cast<size_t>(off0) * src_stride) : nullptr))
        : (dY_perm_bf16 ? (dY_perm_bf16 + static_cast<size_t>(off0) * N) : nullptr);
    const uint8_t* src_fp8_base = do_dy_fp8
        ? (dY_perm_fp8 + static_cast<size_t>(off0) * N)
        : (do_x_fp8 ? (X_perm_fp8 + static_cast<size_t>(off0) * K) : nullptr);
    const int f_k_blks = (F + 31) >> 5;
    const float* s_row_e = do_dy_fp8
        ? (s_dy_row ? (s_dy_row + off0) : nullptr)
        : (do_x_fp8 ? (s_x_row ? (s_x_row + off0) : nullptr) : nullptr);
    const uint8_t* s_row_mx_e = do_dy_fp8
        ? (s_dy_row_mx ? (s_dy_row_mx + static_cast<size_t>(off0) * f_k_blks) : nullptr)
        : (do_x_fp8 ? (s_x_row_mx ? (s_x_row_mx + static_cast<size_t>(off0) * f_k_blks) : nullptr) : nullptr);
    uint8_t* dst_e = is_x
        ? (X_t_fp8 + static_cast<size_t>(pad_off0) * K)
        : (dY_t_fp8 + static_cast<size_t>(pad_off0) * N);
    const float* scale_e = is_x
        ? (s_x + static_cast<size_t>(e) * K)
        : (s_dy + static_cast<size_t>(e) * N);

    const int tid = threadIdx.x;
    if (tid < TK) {
        const float sc = (f0 + tid < F) ? __ldg(scale_e + f0 + tid) : 0.0f;
        smem_inv[tid] = (sc > 0.0f) ? __fdiv_rn(1.0f, sc) : 0.0f;
    }
    __syncthreads();

    const int r_local = tid >> 2;
    const int c8 = tid & 3;
    const int kb = c8 << 3;
    const bool col_ok = (f0 + kb + 8 <= F);
    float inv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) inv[j] = smem_inv[kb + j];

    const int fl = tid >> 2;
    const int m16 = tid & 3;
    const int m_stride = static_cast<int>(gridDim.y) * 64;
    for (int m0 = m_start; m0 < m_e_pad; m0 += m_stride) {
        const int gm = m0 + r_local;
        const bool gm_ok = (gm < m_e);
        float sr_sh = 0.0f;
        if ((do_dy_fp8 || do_x_fp8) && c8 == 0 && gm_ok) {
            sr_sh = s_row_mx_e
                ? ue8m0_to_f32(__ldg(s_row_mx_e + static_cast<size_t>(gm) * f_k_blks + f_tile))
                : __ldg(s_row_e + gm);
        }
        if (do_dy_fp8 || do_x_fp8) {
            sr_sh = __shfl_sync(0xffffffffu, sr_sh, tid & ~3);
        }
        if (col_ok) {
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            if (gm_ok) {
                if (do_dy_fp8 || do_x_fp8) {
                    const float sr = sr_sh;
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src_fp8_base + static_cast<size_t>(gm) * F + f0 + kb));
                    float fv[8];
                    fp8x8_to_f32(raw, fv);
                    p0 = pack_e4m3x4(fv[0] * sr * inv[0], fv[1] * sr * inv[1], fv[2] * sr * inv[2], fv[3] * sr * inv[3]);
                    p1 = pack_e4m3x4(fv[4] * sr * inv[4], fv[5] * sr * inv[5], fv[6] * sr * inv[6], fv[7] * sr * inv[7]);
                } else {
                    const int row_idx = do_gather ? __ldg(perm_tok + off0 + gm) : gm;
                    const __nv_bfloat16* gptr = src_base + static_cast<size_t>(row_idx) * src_stride + f0 + kb;
                    if (do_swiglu) {
                        BF16x8 gv = load_bf16x8(gptr);
                        BF16x8 uv = load_bf16x8(gptr + K);
                        float y[8];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 gf = __bfloat1622float2(gv.p[j]);
                            float2 uf = __bfloat1622float2(uv.p[j]);
                            y[j * 2 + 0] = (gf.x * sigmoid_f32(gf.x)) * uf.x * inv[j * 2 + 0];
                            y[j * 2 + 1] = (gf.y * sigmoid_f32(gf.y)) * uf.y * inv[j * 2 + 1];
                        }
                        p0 = pack_e4m3x4(y[0], y[1], y[2], y[3]);
                        p1 = pack_e4m3x4(y[4], y[5], y[6], y[7]);
                    } else {
                        uint4 raw = do_gather ? __ldg(reinterpret_cast<const uint4*>(gptr))
                                              : ld_cs_u4(reinterpret_cast<const uint4*>(gptr));
                        BF16x8 v;
                        std::memcpy(&v, &raw, sizeof(v));
                        float2 a0 = __bfloat1622float2(v.p[0]);
                        float2 a1 = __bfloat1622float2(v.p[1]);
                        float2 a2 = __bfloat1622float2(v.p[2]);
                        float2 a3 = __bfloat1622float2(v.p[3]);
                        p0 = pack_e4m3x4(a0.x * inv[0], a0.y * inv[1], a1.x * inv[2], a1.y * inv[3]);
                        p1 = pack_e4m3x4(a2.x * inv[4], a2.y * inv[5], a3.x * inv[6], a3.y * inv[7]);
                    }
                }
            }
            s_tile[kb + 0][r_local] = static_cast<uint8_t>(p0 & 0xffu);
            s_tile[kb + 1][r_local] = static_cast<uint8_t>((p0 >> 8) & 0xffu);
            s_tile[kb + 2][r_local] = static_cast<uint8_t>((p0 >> 16) & 0xffu);
            s_tile[kb + 3][r_local] = static_cast<uint8_t>((p0 >> 24) & 0xffu);
            s_tile[kb + 4][r_local] = static_cast<uint8_t>(p1 & 0xffu);
            s_tile[kb + 5][r_local] = static_cast<uint8_t>((p1 >> 8) & 0xffu);
            s_tile[kb + 6][r_local] = static_cast<uint8_t>((p1 >> 16) & 0xffu);
            s_tile[kb + 7][r_local] = static_cast<uint8_t>((p1 >> 24) & 0xffu);
        }
        __syncthreads();
        if (tid < 128 && (f0 + fl < F)) {
            uint4 out4;
            std::memcpy(&out4, &s_tile[fl][m16 << 4], sizeof(out4));
            *reinterpret_cast<uint4*>(
                dst_e + static_cast<size_t>(f0 + fl) * m_e_pad + m0 + (m16 << 4)) = out4;
        }
        __syncthreads();
    }
}

template <bool GATHER_X>
__global__ void __launch_bounds__(256) k_qv7_moe_quant_dw_pair(
    const __nv_bfloat16* __restrict__ dY_perm_bf16,
    const __nv_bfloat16* __restrict__ X_bf16,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    const int32_t* __restrict__ pad_off,
    uint8_t* __restrict__ dY_t_fp8,
    uint8_t* __restrict__ X_t_fp8,
    float* __restrict__ s_dy,
    float* __restrict__ s_x,
    float* __restrict__ dbias_f32,
    int E,
    int N,
    int K,
    int dy_f_tiles,
    int x_f_tiles,
    int dy_blocks
) {
    constexpr int TK = 32;
    constexpr int T_STRIDE = 68; /* 64 B payload + 4 B pad -> bank shift 17 % 32 = 17 */

    struct __align__(16) SmemDwQuant {
        float col[8][TK];           /* 1,024 B */
        float db[8][TK];            /* 1,024 B */
        uint8_t tile[TK][T_STRIDE]; /* 2,176 B */
    };
    __shared__ SmemDwQuant smem;
    __shared__ __align__(16) float smem_inv[TK];

    const bool is_x = (blockIdx.x >= dy_blocks);
    const int bid = is_x ? (blockIdx.x - dy_blocks) : blockIdx.x;
    int e, f_tile;
    if (GATHER_X && is_x) {
        f_tile = bid / E;
        e = bid - f_tile * E;
    } else {
        const int f_tiles = is_x ? x_f_tiles : dy_f_tiles;
        e = bid / f_tiles;
        f_tile = bid - e * f_tiles;
    }

    const int m_e = __ldg(expert_cnt + e);
    if (m_e <= 0) return;
    const int off0 = __ldg(expert_off + e);
    const int pad_off0 = __ldg(pad_off + e);
    const int pad_off1 = __ldg(pad_off + e + 1);
    const int m_e_pad = pad_off1 - pad_off0;

    const int F = is_x ? K : N;
    const int f0 = f_tile << 5;
    const bool do_gather = GATHER_X && is_x;

    const __nv_bfloat16* src_base = is_x
        ? (do_gather ? X_bf16 : (X_bf16 + static_cast<size_t>(off0) * K))
        : (dY_perm_bf16 + static_cast<size_t>(off0) * N);
    uint8_t* dst_e = is_x
        ? (X_t_fp8 + static_cast<size_t>(pad_off0) * K)
        : (dY_t_fp8 + static_cast<size_t>(pad_off0) * N);
    float* scale_e = is_x
        ? (s_x + static_cast<size_t>(e) * K)
        : (s_dy + static_cast<size_t>(e) * N);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int r_local = tid >> 2; /* 0..63 */
    const int c8 = tid & 3;       /* 0..3 */
    const int kb = c8 << 3;       /* 0, 8, 16, 24 */
    const bool col_ok = (f0 + kb + 8 <= F);
    const bool need_db = (!is_x && dbias_f32 != nullptr);

    __nv_bfloat162 amax2[4];
    float db_acc[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) amax2[j] = __float2bfloat162_rn(0.0f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) db_acc[j] = 0.0f;

    if (col_ok) {
        int m = r_local;
        for (; m + 64 < m_e; m += 128) {
            const int r0 = do_gather ? __ldg(perm_tok + off0 + m) : m;
            const int r1 = do_gather ? __ldg(perm_tok + off0 + m + 64) : (m + 64);
            BF16x8 v0 = load_bf16x8(src_base + static_cast<size_t>(r0) * F + f0 + kb);
            BF16x8 v1 = load_bf16x8(src_base + static_cast<size_t>(r1) * F + f0 + kb);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax2[j] = __hmax2(amax2[j], __habs2(v0.p[j]));
                amax2[j] = __hmax2(amax2[j], __habs2(v1.p[j]));
                if (need_db) {
                    float2 a0 = __bfloat1622float2(v0.p[j]);
                    float2 a1 = __bfloat1622float2(v1.p[j]);
                    db_acc[j * 2 + 0] += a0.x + a1.x;
                    db_acc[j * 2 + 1] += a0.y + a1.y;
                }
            }
        }
        if (m < m_e) {
            const int r0 = do_gather ? __ldg(perm_tok + off0 + m) : m;
            BF16x8 v0 = load_bf16x8(src_base + static_cast<size_t>(r0) * F + f0 + kb);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax2[j] = __hmax2(amax2[j], __habs2(v0.p[j]));
                if (need_db) {
                    float2 a0 = __bfloat1622float2(v0.p[j]);
                    db_acc[j * 2 + 0] += a0.x;
                    db_acc[j * 2 + 1] += a0.y;
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(amax2[j]);
        float x = f.x;
        float y = f.y;
        float bx = db_acc[j * 2 + 0];
        float by = db_acc[j * 2 + 1];
        #pragma unroll
        for (int s = 16; s >= 4; s >>= 1) {
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, s));
            y = fmaxf(y, __shfl_xor_sync(0xffffffffu, y, s));
            if (need_db) {
                bx += __shfl_xor_sync(0xffffffffu, bx, s);
                by += __shfl_xor_sync(0xffffffffu, by, s);
            }
        }
        if ((r_local & 7) == 0) {
            smem.col[warp][kb + j * 2 + 0] = x;
            smem.col[warp][kb + j * 2 + 1] = y;
            if (need_db) {
                smem.db[warp][kb + j * 2 + 0] = bx;
                smem.db[warp][kb + j * 2 + 1] = by;
            }
        }
    }
    __syncthreads();

    if (tid < TK) {
        float m = 0.0f;
        float dbs = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, smem.col[w][tid]);
            if (need_db) dbs += smem.db[w][tid];
        }
        const bool nz = (m > kFp8MinAmax);
        const float scale = nz ? __fdiv_rn(m, kFp8E4M3Max) : 1.0f;
        const float inv = nz ? __fdiv_rn(kFp8E4M3Max, m) : 0.0f;
        if (f0 + tid < F) {
            scale_e[f0 + tid] = scale;
            if (need_db) dbias_f32[static_cast<size_t>(e) * N + f0 + tid] += dbs;
        }
        smem_inv[tid] = inv;
    }
    __syncthreads();

    float inv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) inv[j] = smem_inv[kb + j];

    /* Pass 2: transpose [64 m, 32 f] tiles with exact zero-padding on [m_e, m_e_pad),
     * then emit coalesced 64-byte stores (4 x uint4 per feature row, 128 threads).
     */
    const int fl = tid >> 2;  /* 0..31 for tid < 128 */
    const int m16 = tid & 3;  /* 0..3 -> 16 B each = 64 B */
    for (int m0 = 0; m0 < m_e_pad; m0 += 64) {
        if (col_ok) {
            const int gm = m0 + r_local;
            uint32_t p0 = 0u;
            uint32_t p1 = 0u;
            if (gm < m_e) {
                const int row_idx = do_gather ? __ldg(perm_tok + off0 + gm) : gm;
                const __nv_bfloat16* gptr = src_base + static_cast<size_t>(row_idx) * F + f0 + kb;
                uint4 raw = do_gather ? __ldg(reinterpret_cast<const uint4*>(gptr))
                                      : ld_cs_u4(reinterpret_cast<const uint4*>(gptr));
                BF16x8 v;
                std::memcpy(&v, &raw, sizeof(v));
                float2 a0 = __bfloat1622float2(v.p[0]);
                float2 a1 = __bfloat1622float2(v.p[1]);
                float2 a2 = __bfloat1622float2(v.p[2]);
                float2 a3 = __bfloat1622float2(v.p[3]);
                p0 = pack_e4m3x4(a0.x * inv[0], a0.y * inv[1], a1.x * inv[2], a1.y * inv[3]);
                p1 = pack_e4m3x4(a2.x * inv[4], a2.y * inv[5], a3.x * inv[6], a3.y * inv[7]);
            }
            smem.tile[kb + 0][r_local] = static_cast<uint8_t>(p0 & 0xffu);
            smem.tile[kb + 1][r_local] = static_cast<uint8_t>((p0 >> 8) & 0xffu);
            smem.tile[kb + 2][r_local] = static_cast<uint8_t>((p0 >> 16) & 0xffu);
            smem.tile[kb + 3][r_local] = static_cast<uint8_t>((p0 >> 24) & 0xffu);
            smem.tile[kb + 4][r_local] = static_cast<uint8_t>(p1 & 0xffu);
            smem.tile[kb + 5][r_local] = static_cast<uint8_t>((p1 >> 8) & 0xffu);
            smem.tile[kb + 6][r_local] = static_cast<uint8_t>((p1 >> 16) & 0xffu);
            smem.tile[kb + 7][r_local] = static_cast<uint8_t>((p1 >> 24) & 0xffu);
        }
        __syncthreads();
        if (tid < 128 && (f0 + fl < F)) {
            uint4 out4;
            std::memcpy(&out4, &smem.tile[fl][m16 << 4], sizeof(out4));
            *reinterpret_cast<uint4*>(
                dst_e + static_cast<size_t>(f0 + fl) * m_e_pad + m0 + (m16 << 4)) = out4;
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 5B. Ultra-Fast 1-Pass Per-Expert-Scale Transpose Quant for MoE bwd_dw
 *     - k_qv7_moe_row_scales_to_exp reduces tiny [moe_cap] row scales into [E]
 *       per-expert scalars and fills s_dy[e, 0..N-1] / s_x[e, 0..K-1].
 *     - k_qv7_moe_dw_1pass_quant_tr reads FP8/BF16 ONCE (ZERO amax pass,
 *       ZERO silu recompute when X_FP8=true!), fuses dBias reduction!
 * ============================================================================ */
__global__ void __launch_bounds__(256) k_qv7_moe_row_scales_to_exp(
    int E, int F_dy, int F_x,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const float* __restrict__ s_dy_row,
    const float* __restrict__ s_x_row,
    float* __restrict__ s_dy_exp,
    float* __restrict__ s_x_exp,
    float* __restrict__ s_dy_fill,
    float* __restrict__ s_x_fill,
    const float* __restrict__ s_x_tensor_scale = nullptr
) {
    const int e = blockIdx.x;
    if (e >= E) return;
    const int m_e = __ldg(cnt + e);
    const int off0 = __ldg(off + e);
    float mx_dy = 0.0f;
    float mx_x = 0.0f;
    if (m_e > 0) {
        for (int m = threadIdx.x; m < m_e; m += blockDim.x) {
            if (s_dy_row) mx_dy = fmaxf(mx_dy, __ldg(s_dy_row + off0 + m));
            if (s_x_row && !s_x_tensor_scale) mx_x = fmaxf(mx_x, __ldg(s_x_row + off0 + m));
        }
    }
    mx_dy = warp_reduce_max(mx_dy);
    if (!s_x_tensor_scale) mx_x = warp_reduce_max(mx_x);
    __shared__ float s_md[8], s_mx[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { s_md[warp] = mx_dy; if (!s_x_tensor_scale) s_mx[warp] = mx_x; }
    __syncthreads();
    if (warp == 0) {
        float d = (lane < 8) ? s_md[lane] : 0.0f;
        d = warp_reduce_max(d);
        float x = 0.0f;
        if (s_x_tensor_scale) {
            if (lane == 0) x = __ldg(s_x_tensor_scale);
        } else {
            x = (lane < 8) ? s_mx[lane] : 0.0f;
            x = warp_reduce_max(x);
        }
        if (lane == 0) {
            s_md[0] = (d > kFp8MinAmax) ? d : 1.0f;
            s_mx[0] = (x > kFp8MinAmax) ? x : 1.0f;
            if (s_dy_exp) s_dy_exp[e] = s_md[0];
            if (s_x_exp)  s_x_exp[e]  = s_mx[0];
        }
    }
    __syncthreads();
    const float vdy = s_md[0];
    const float vx  = s_mx[0];
    if (s_dy_fill) {
        float* df = s_dy_fill + static_cast<size_t>(e) * F_dy;
        for (int i = threadIdx.x; i < F_dy; i += blockDim.x) df[i] = vdy;
    }
    if (s_x_fill) {
        float* xf = s_x_fill + static_cast<size_t>(e) * F_x;
        for (int i = threadIdx.x; i < F_x; i += blockDim.x) xf[i] = vx;
    }
}

template <bool GATHER_X, bool DY_FP8, bool X_FP8>
__global__ void __launch_bounds__(256) k_qv7_moe_dw_1pass_quant_tr(
    const uint8_t* __restrict__ dY_perm_fp8,
    const float* __restrict__ s_dy_row,
    const float* __restrict__ s_dy_exp,
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t* __restrict__ X_perm_fp8,
    const float* __restrict__ s_x_row,
    const float* __restrict__ s_x_exp,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    const int32_t* __restrict__ pad_off,
    uint8_t* __restrict__ dY_t_fp8,
    uint8_t* __restrict__ X_t_fp8,
    float* __restrict__ dbias_f32,
    int E, int N, int K,
    int dy_f_tiles, int x_f_tiles, int dy_blocks
) {
    constexpr int TK = 32;
    constexpr int T_STRIDE = 68;
    __shared__ __align__(16) uint8_t s_tile[TK][T_STRIDE];
    __shared__ float s_db[8][TK];

    const bool is_x = (blockIdx.x >= dy_blocks);
    const int bid = is_x ? (blockIdx.x - dy_blocks) : blockIdx.x;
    const int f_tiles = is_x ? x_f_tiles : dy_f_tiles;
    const int e = bid / f_tiles;
    const int f_tile = bid - e * f_tiles;
    const int m_e = __ldg(expert_cnt + e);
    if (m_e <= 0) return;
    const int pad_off0 = __ldg(pad_off + e);
    const int pad_off1 = __ldg(pad_off + e + 1);
    const int m_e_pad = pad_off1 - pad_off0;
    const int m_start = static_cast<int>(blockIdx.y) * 64;
    if (m_start >= m_e_pad) return;
    const int off0 = __ldg(expert_off + e);

    const int F = is_x ? K : N;
    const int f0 = f_tile << 5;
    const bool do_gather = GATHER_X && is_x;
    const bool do_x_fp8 = X_FP8 && is_x;
    const bool do_dy_fp8 = DY_FP8 && !is_x;
    const bool need_db = (!is_x && dbias_f32 != nullptr);

    const float sc_exp = is_x ? __ldg(s_x_exp + e) : __ldg(s_dy_exp + e);
    const float inv_exp = (sc_exp > kFp8MinAmax) ? __fdiv_rn(1.0f, sc_exp) : 0.0f;

    const uint8_t* src_fp8_base = is_x
        ? (do_x_fp8 ? (X_perm_fp8 + static_cast<size_t>(off0) * K) : nullptr)
        : (do_dy_fp8 ? (dY_perm_fp8 + static_cast<size_t>(off0) * N) : nullptr);
    const float* s_row_e = is_x
        ? (do_x_fp8 ? (s_x_row + off0) : nullptr)
        : (do_dy_fp8 ? (s_dy_row + off0) : nullptr);
    const __nv_bfloat16* src_bf16_base = (!do_x_fp8 && !do_dy_fp8)
        ? (do_gather ? X_bf16 : (X_bf16 + static_cast<size_t>(off0) * F))
        : nullptr;
    uint8_t* dst_e = is_x
        ? (X_t_fp8 + static_cast<size_t>(pad_off0) * K)
        : (dY_t_fp8 + static_cast<size_t>(pad_off0) * N);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int r_local = tid >> 2;
    const int c8 = tid & 3;
    const int kb = c8 << 3;
    const bool col_ok = (f0 + kb + 8 <= F);
    const int fl = tid >> 2;
    const int m16 = tid & 3;
    const int m_stride = static_cast<int>(gridDim.y) * 64;

    float db_acc[8] = {0,0,0,0,0,0,0,0};

    for (int m0 = m_start; m0 < m_e_pad; m0 += m_stride) {
        if (col_ok) {
            const int gm = m0 + r_local;
            uint32_t p0 = 0u, p1 = 0u;
            if (gm < m_e) {
                if (do_dy_fp8 || do_x_fp8) {
                    const float sr = __ldg(s_row_e + gm);
                    const float ratio = sr * inv_exp;
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src_fp8_base + static_cast<size_t>(gm) * F + f0 + kb));
                    float fv[8];
                    fp8x8_to_f32(raw, fv);
                    if (need_db) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) db_acc[j] = fmaf(fv[j], sr, db_acc[j]);
                    }
                    p0 = pack_e4m3x4(fv[0] * ratio, fv[1] * ratio, fv[2] * ratio, fv[3] * ratio);
                    p1 = pack_e4m3x4(fv[4] * ratio, fv[5] * ratio, fv[6] * ratio, fv[7] * ratio);
                } else {
                    const int row_idx = do_gather ? __ldg(perm_tok + off0 + gm) : gm;
                    const __nv_bfloat16* gptr = src_bf16_base + static_cast<size_t>(row_idx) * F + f0 + kb;
                    uint4 raw = do_gather ? __ldg(reinterpret_cast<const uint4*>(gptr))
                                          : ld_cs_u4(reinterpret_cast<const uint4*>(gptr));
                    BF16x8 v; std::memcpy(&v, &raw, sizeof(v));
                    float2 a0 = __bfloat1622float2(v.p[0]);
                    float2 a1 = __bfloat1622float2(v.p[1]);
                    float2 a2 = __bfloat1622float2(v.p[2]);
                    float2 a3 = __bfloat1622float2(v.p[3]);
                    p0 = pack_e4m3x4(a0.x * inv_exp, a0.y * inv_exp, a1.x * inv_exp, a1.y * inv_exp);
                    p1 = pack_e4m3x4(a2.x * inv_exp, a2.y * inv_exp, a3.x * inv_exp, a3.y * inv_exp);
                }
            }
            s_tile[kb + 0][r_local] = static_cast<uint8_t>(p0 & 0xffu);
            s_tile[kb + 1][r_local] = static_cast<uint8_t>((p0 >> 8) & 0xffu);
            s_tile[kb + 2][r_local] = static_cast<uint8_t>((p0 >> 16) & 0xffu);
            s_tile[kb + 3][r_local] = static_cast<uint8_t>((p0 >> 24) & 0xffu);
            s_tile[kb + 4][r_local] = static_cast<uint8_t>(p1 & 0xffu);
            s_tile[kb + 5][r_local] = static_cast<uint8_t>((p1 >> 8) & 0xffu);
            s_tile[kb + 6][r_local] = static_cast<uint8_t>((p1 >> 16) & 0xffu);
            s_tile[kb + 7][r_local] = static_cast<uint8_t>((p1 >> 24) & 0xffu);
        }
        __syncthreads();
        if (tid < 128 && (f0 + fl < F)) {
            uint4 out4;
            std::memcpy(&out4, &s_tile[fl][m16 << 4], sizeof(out4));
            *reinterpret_cast<uint4*>(
                dst_e + static_cast<size_t>(f0 + fl) * m_e_pad + m0 + (m16 << 4)) = out4;
        }
        __syncthreads();
    }

    if (need_db) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float bx = db_acc[j];
            #pragma unroll
            for (int s = 16; s >= 4; s >>= 1) bx += __shfl_xor_sync(0xffffffffu, bx, s);
            if ((r_local & 7) == 0) s_db[warp][kb + j] = bx;
        }
        __syncthreads();
        if (tid < TK && (f0 + tid < N)) {
            float dbs = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dbs += s_db[w][tid];
            if (dbs != 0.0f) red_global_add_f32(&dbias_f32[static_cast<size_t>(e) * N + f0 + tid], dbs);
        }
    }
}

/* Split-M GPU-Dynamic FP8 Grouped bwd_dw GEMM:
 * Splits hot/skewed experts across CTAs in CHUNK_M_TILES (e.g. 8 = 512 tokens/CTA)
 * using red.relaxed.gpu.global.add.v2.f32 -> keeps ALL 48 SMs busy under Zipfian skew!
 */
__device__ __forceinline__ void red_global_add_f32x2_moe(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(addr), "f"(v0), "f"(v1) : "memory");
#else
    atomicAdd(addr, v0);
    atomicAdd(addr + 1, v1);
#endif
}

template <bool FULL_NK, int CHUNK_M_TILES>
__global__ void __launch_bounds__(kDwThreads, 3) k_qv7_moe_grouped_fp8_dw_mma_splitm(
    const uint8_t* __restrict__ dY_t_fp8,
    const uint8_t* __restrict__ X_t_fp8,
    const float* __restrict__ s_dy,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ pad_off,
    float* __restrict__ dW_f32,
    int E,
    int N,
    int K
) {
    struct __align__(16) SmemDw {
        uint8_t sA[kDwStages][kDwBM * kDwBK];
        uint8_t sB[kDwStages][kDwBN * kDwBK];
    };
    __shared__ SmemDw smem;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_n = warp >> 1;
    const int warp_k = warp & 1;
    const int n_tiles = FULL_NK ? (N >> 6) : ((N + kDwBM - 1) / kDwBM);
    const int k_tiles = FULL_NK ? (K >> 6) : ((K + kDwBN - 1) / kDwBN);
    const int tiles_per_exp = n_tiles * k_tiles;

    int cur_e = -1;
    int cur_base = 0;
    int cur_end = 0;
    int cur_off0 = 0;
    int cur_mep = 0;
    int cur_nm = 0;
    int cur_msplits = 0;

    for (int work_idx = blockIdx.x; ; work_idx += gridDim.x) {
        while (work_idx >= cur_end) {
            ++cur_e;
            if (cur_e >= E) break;
            cur_base = cur_end;
            const int me = __ldg(expert_cnt + cur_e);
            if (me > 0) {
                cur_off0 = __ldg(pad_off + cur_e);
                cur_mep = __ldg(pad_off + cur_e + 1) - cur_off0;
                cur_nm = cur_mep >> 6;
                cur_msplits = (cur_nm + CHUNK_M_TILES - 1) / CHUNK_M_TILES;
                cur_end = cur_base + cur_msplits * tiles_per_exp;
            } else {
                cur_end = cur_base;
            }
        }
        if (cur_e >= E) break;

        const int local = work_idx - cur_base;
        const int ms = local / tiles_per_exp;
        const int rem = local - ms * tiles_per_exp;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * kDwBM;
        const int k0 = k_tile * kDwBN;

        const int mt_start = ms * CHUNK_M_TILES;
        const int mt_end = min(cur_nm, mt_start + CHUNK_M_TILES);
        const int chunk_mt = mt_end - mt_start;
        if (chunk_mt <= 0) continue;

        const size_t row_stride = static_cast<size_t>(cur_mep);
        const uint8_t* dYt_e = dY_t_fp8 + static_cast<size_t>(cur_off0) * N + static_cast<size_t>(n0) * cur_mep;
        const uint8_t* Xt_e  = X_t_fp8  + static_cast<size_t>(cur_off0) * K + static_cast<size_t>(k0) * cur_mep;
        const bool full_tile = FULL_NK || (n0 + kDwBM <= N && k0 + kDwBN <= K);
        const int n_lim = N - n0;
        const int k_lim = K - k0;

        auto issue_m_tile = [&](int mt_rel, int stage) {
            const int m0 = (mt_start + mt_rel) * kDwBK;
            if (full_tile) {
                load_rx64_swz64b<kDwBM, kDwThreads, true, true>(smem.sA[stage], dYt_e, row_stride, 0, kDwBM, m0, cur_mep);
                load_rx64_swz64b<kDwBN, kDwThreads, true, true>(smem.sB[stage], Xt_e,  row_stride, 0, kDwBN, m0, cur_mep);
            } else {
                load_rx64_swz64b<kDwBM, kDwThreads, false, true>(smem.sA[stage], dYt_e, row_stride, 0, n_lim, m0, cur_mep);
                load_rx64_swz64b<kDwBN, kDwThreads, false, true>(smem.sB[stage], Xt_e,  row_stride, 0, k_lim, m0, cur_mep);
            }
        };

        if (0 < chunk_mt) issue_m_tile(0, 0);
        cp_async_commit();
        if (1 < chunk_mt) issue_m_tile(1, 1);
        cp_async_commit();
        if (2 < chunk_mt) issue_m_tile(2, 2);
        cp_async_commit();
        cp_async_wait<2>();
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int n16 = 0; n16 < 2; ++n16) {
            #pragma unroll
            for (int k8 = 0; k8 < 4; ++k8) {
                acc[n16][k8][0] = 0.0f; acc[n16][k8][1] = 0.0f;
                acc[n16][k8][2] = 0.0f; acc[n16][k8][3] = 0.0f;
            }
        }

        int cur_stage = 0;
        for (int mt_rel = 0; mt_rel < chunk_mt; ++mt_rel) {
            const int nxt_stage = (cur_stage + 3) & 3;
            if (mt_rel + 3 < chunk_mt) issue_m_tile(mt_rel + 3, nxt_stage);
            cp_async_commit();

            const uint8_t* sA_cur = smem.sA[cur_stage];
            const uint8_t* sB_cur = smem.sB[cur_stage];

            #pragma unroll 1
            for (int ms2 = 0; ms2 < 2; ++ms2) {
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    ldmatrix_a_16x32_swz64b(a_reg[n16], sA_cur, warp_n * 32 + n16 * 16, ms2 * 2);
                }
                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x32_swz64b(b0, b1, sB_cur, warp_k * 32 + k16 * 16, ms2 * 2);
                    #pragma unroll
                    for (int n16 = 0; n16 < 2; ++n16) {
                        mma_m16n8k32_e4m3(acc[n16][k16 * 2 + 0], a_reg[n16], b0);
                        mma_m16n8k32_e4m3(acc[n16][k16 * 2 + 1], a_reg[n16], b1);
                    }
                }
            }
            cp_async_wait<2>();
            __syncthreads();
            cur_stage = (cur_stage + 1) & 3;
        }
        cp_async_wait<0>();
        __syncthreads();

        const int gid = lane >> 2;
        const int tid = lane & 3;
        const int r_base = warp_n * 32 + gid;
        const float* sdy_e = s_dy + static_cast<size_t>(cur_e) * N;
        const float* sx_e = s_x + static_cast<size_t>(cur_e) * K;
        float* dW_e = dW_f32 + static_cast<size_t>(cur_e) * static_cast<size_t>(N) * K;

        const float sd00 = (full_tile || n0 + r_base < N) ? __ldg(sdy_e + n0 + r_base) : 0.0f;
        const float sd01 = (full_tile || n0 + r_base + 8 < N) ? __ldg(sdy_e + n0 + r_base + 8) : 0.0f;
        const float sd10 = (full_tile || n0 + r_base + 16 < N) ? __ldg(sdy_e + n0 + r_base + 16) : 0.0f;
        const float sd11 = (full_tile || n0 + r_base + 24 < N) ? __ldg(sdy_e + n0 + r_base + 24) : 0.0f;
        const bool is_single = (cur_msplits == 1);

        #pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
            const int g_k = k0 + warp_k * 32 + (k8 << 3) + tid * 2;
            if (!full_tile && g_k + 1 >= K) continue;
            const float2 sx = __ldg(reinterpret_cast<const float2*>(sx_e + g_k));
            #pragma unroll
            for (int n16 = 0; n16 < 2; ++n16) {
                const int g_n0 = n0 + r_base + n16 * 16;
                const int g_n1 = g_n0 + 8;
                const float sd0 = (n16 == 0) ? sd00 : sd10;
                const float sd1 = (n16 == 0) ? sd01 : sd11;
                if (full_tile || g_n0 < N) {
                    float* p0 = dW_e + static_cast<size_t>(g_n0) * K + g_k;
                    const float v0x = acc[n16][k8][0] * (sd0 * sx.x);
                    const float v0y = acc[n16][k8][1] * (sd0 * sx.y);
                    if (is_single) {
                        float2 old0 = *reinterpret_cast<float2*>(p0);
                        old0.x += v0x; old0.y += v0y;
                        *reinterpret_cast<float2*>(p0) = old0;
                    } else if (v0x != 0.0f || v0y != 0.0f) {
                        red_global_add_f32x2_moe(p0, v0x, v0y);
                    }
                }
                if (full_tile || g_n1 < N) {
                    float* p1 = dW_e + static_cast<size_t>(g_n1) * K + g_k;
                    const float v1x = acc[n16][k8][2] * (sd1 * sx.x);
                    const float v1y = acc[n16][k8][3] * (sd1 * sx.y);
                    if (is_single) {
                        float2 old1 = *reinterpret_cast<float2*>(p1);
                        old1.x += v1x; old1.y += v1y;
                        *reinterpret_cast<float2*>(p1) = old1;
                    } else if (v1x != 0.0f || v1y != 0.0f) {
                        red_global_add_f32x2_moe(p1, v1x, v1y);
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 6. GPU-Dynamic Persistent PTX mma.sync.m16n8k32.e4m3 Grouped bwd_dw GEMM
 *    (BM=64, BN=64, BK=64, STAGES=4, 128 threads, 32 KB static smem, 3 CTAs/SM)
 *    Direct FP32 float2 += accumulation (zero BF16 staging, zero extra launch!).
 *    m_e_pad is always a positive multiple of 64 when cnt[e] > 0.
 * ============================================================================ */
template <bool FULL_NK>
__global__ void __launch_bounds__(kDwThreads, 3) k_qv7_moe_grouped_fp8_dw_mma(
    const uint8_t* __restrict__ dY_t_fp8,
    const uint8_t* __restrict__ X_t_fp8,
    const float* __restrict__ s_dy,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ pad_off,
    float* __restrict__ dW_f32,
    int E,
    int N,
    int K
) {
    struct __align__(16) SmemDw {
        uint8_t sA[kDwStages][kDwBM * kDwBK]; /* 16 KB */
        uint8_t sB[kDwStages][kDwBN * kDwBK]; /* 16 KB */
    };
    __shared__ SmemDw smem;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_n = warp >> 1; /* 0..1 -> 32 N-rows */
    const int warp_k = warp & 1;  /* 0..1 -> 32 K-cols */
    const int n_tiles = FULL_NK ? (N >> 6) : ((N + kDwBM - 1) / kDwBM);
    const int k_tiles = FULL_NK ? (K >> 6) : ((K + kDwBN - 1) / kDwBN);
    const int tiles_per_exp = n_tiles * k_tiles;
    const int total_tiles = E * tiles_per_exp;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const int e = tile_idx / tiles_per_exp;
        const int rem = tile_idx - e * tiles_per_exp;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * kDwBM;
        const int k0 = k_tile * kDwBN;

        const int m_e = __ldg(expert_cnt + e);
        if (m_e <= 0) continue;

        const int pad_off0 = __ldg(pad_off + e);
        const int pad_off1 = __ldg(pad_off + e + 1);
        const int m_e_pad = pad_off1 - pad_off0;
        const int num_m_tiles = m_e_pad >> 6;
        const size_t row_stride = static_cast<size_t>(m_e_pad);
        const uint8_t* dYt_e = dY_t_fp8 + static_cast<size_t>(pad_off0) * N + static_cast<size_t>(n0) * m_e_pad;
        const uint8_t* Xt_e  = X_t_fp8  + static_cast<size_t>(pad_off0) * K + static_cast<size_t>(k0) * m_e_pad;
        const bool full_tile = FULL_NK || (n0 + kDwBM <= N && k0 + kDwBN <= K);
        const int n_lim = N - n0;
        const int k_lim = K - k0;

        auto issue_m_tile = [&](int mt, int stage) {
            const int m0 = mt * kDwBK;
            if (full_tile) {
                load_rx64_swz64b<kDwBM, kDwThreads, true, true>(smem.sA[stage], dYt_e, row_stride, 0, kDwBM, m0, m_e_pad);
                load_rx64_swz64b<kDwBN, kDwThreads, true, true>(smem.sB[stage], Xt_e,  row_stride, 0, kDwBN, m0, m_e_pad);
            } else {
                load_rx64_swz64b<kDwBM, kDwThreads, false, true>(smem.sA[stage], dYt_e, row_stride, 0, n_lim, m0, m_e_pad);
                load_rx64_swz64b<kDwBN, kDwThreads, false, true>(smem.sB[stage], Xt_e,  row_stride, 0, k_lim, m0, m_e_pad);
            }
        };

        if (0 < num_m_tiles) issue_m_tile(0, 0);
        cp_async_commit();
        if (1 < num_m_tiles) issue_m_tile(1, 1);
        cp_async_commit();
        if (2 < num_m_tiles) issue_m_tile(2, 2);
        cp_async_commit();
        cp_async_wait<2>();
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int n16 = 0; n16 < 2; ++n16) {
            #pragma unroll
            for (int k8 = 0; k8 < 4; ++k8) {
                acc[n16][k8][0] = 0.0f; acc[n16][k8][1] = 0.0f;
                acc[n16][k8][2] = 0.0f; acc[n16][k8][3] = 0.0f;
            }
        }

        int cur_stage = 0;
        for (int mt = 0; mt < num_m_tiles; ++mt) {
            const int nxt_stage = (cur_stage + 3) & 3;
            if (mt + 3 < num_m_tiles) issue_m_tile(mt + 3, nxt_stage);
            cp_async_commit();

            const uint8_t* sA_cur = smem.sA[cur_stage];
            const uint8_t* sB_cur = smem.sB[cur_stage];

            #pragma unroll 1
            for (int ms = 0; ms < 2; ++ms) {
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    ldmatrix_a_16x32_swz64b(a_reg[n16], sA_cur, warp_n * 32 + n16 * 16, ms * 2);
                }
                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x32_swz64b(b0, b1, sB_cur, warp_k * 32 + k16 * 16, ms * 2);
                    #pragma unroll
                    for (int n16 = 0; n16 < 2; ++n16) {
                        mma_m16n8k32_e4m3(acc[n16][k16 * 2 + 0], a_reg[n16], b0);
                        mma_m16n8k32_e4m3(acc[n16][k16 * 2 + 1], a_reg[n16], b1);
                    }
                }
            }

            cp_async_wait<2>();
            __syncthreads();
            cur_stage = (cur_stage + 1) & 3;
        }

        cp_async_wait<0>();
        __syncthreads();

        /* Direct register FP32 float2 += epilogue (zero SMEM staging, exact FP32 accum!). */
        const int gid = lane >> 2;
        const int tid = lane & 3;
        const int r_base = warp_n * 32 + gid;
        const float* sdy_e = s_dy + static_cast<size_t>(e) * N;
        const float* sx_e = s_x + static_cast<size_t>(e) * K;
        float* dW_e = dW_f32 + static_cast<size_t>(e) * static_cast<size_t>(N) * K;

        const float sd00 = (full_tile || n0 + r_base < N) ? __ldg(sdy_e + n0 + r_base) : 0.0f;
        const float sd01 = (full_tile || n0 + r_base + 8 < N) ? __ldg(sdy_e + n0 + r_base + 8) : 0.0f;
        const float sd10 = (full_tile || n0 + r_base + 16 < N) ? __ldg(sdy_e + n0 + r_base + 16) : 0.0f;
        const float sd11 = (full_tile || n0 + r_base + 24 < N) ? __ldg(sdy_e + n0 + r_base + 24) : 0.0f;

        #pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
            const int g_k = k0 + warp_k * 32 + (k8 << 3) + tid * 2;
            if (!full_tile && g_k + 1 >= K) continue;
            const float2 sx = __ldg(reinterpret_cast<const float2*>(sx_e + g_k));
            #pragma unroll
            for (int n16 = 0; n16 < 2; ++n16) {
                const int g_n0 = n0 + r_base + n16 * 16;
                const int g_n1 = g_n0 + 8;
                const float sd0 = (n16 == 0) ? sd00 : sd10;
                const float sd1 = (n16 == 0) ? sd01 : sd11;
                if (full_tile || g_n0 < N) {
                    float2* p0 = reinterpret_cast<float2*>(dW_e + static_cast<size_t>(g_n0) * K + g_k);
                    float2 old0 = *p0;
                    old0.x = fmaf(acc[n16][k8][0], sd0 * sx.x, old0.x);
                    old0.y = fmaf(acc[n16][k8][1], sd0 * sx.y, old0.y);
                    *p0 = old0;
                }
                if (full_tile || g_n1 < N) {
                    float2* p1 = reinterpret_cast<float2*>(dW_e + static_cast<size_t>(g_n1) * K + g_k);
                    float2 old1 = *p1;
                    old1.x = fmaf(acc[n16][k8][2], sd1 * sx.x, old1.x);
                    old1.y = fmaf(acc[n16][k8][3], sd1 * sx.y, old1.y);
                    *p1 = old1;
                }
            }
        }
    }
}

/* ============================================================================
 * 7. Zero-Sync GPU-Dynamic BF16 Fallback Grouped GEMMs (for PREC_BF16 / small parity shapes)
 *    Reads cnt[e] & off[e] purely on GPU -> ZERO host sync, CUDA-Graph safe, exact FP32 accum!
 * ============================================================================ */
template <bool HAS_BIAS>
__global__ void __launch_bounds__(128) k_qv7_moe_grouped_bf16_fwd_dx(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B, /* [E, N_out, K_red] row-major if !TRANS_B, else [E, K_red, N_out] */
    const float* __restrict__ bias_f32,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    __nv_bfloat16* __restrict__ C,
    int E, int N_out, int K_red, int trans_b
) {
    /* 1 warp per output row (e, m) — tile N in groups of 32 lanes (fast for small/parity shapes!). */
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_tiles = (N_out + 31) >> 5;
    const int global_warp = blockIdx.x * 4 + warp;
    const int total_warps = gridDim.x * 4;
    const size_t b_stride_e = static_cast<size_t>(N_out) * static_cast<size_t>(K_red);

    int cur_e = -1;
    int cur_base = 0;
    int cur_end = 0;
    int cur_off = 0;
    int cur_me = 0;

    for (int idx = global_warp; ; idx += total_warps) {
        while (idx >= cur_end) {
            ++cur_e;
            if (cur_e >= E) break;
            cur_base = cur_end;
            cur_me = __ldg(expert_cnt + cur_e);
            cur_off = __ldg(expert_off + cur_e);
            cur_end = cur_base + (cur_me > 0 ? cur_me * n_tiles : 0);
        }
        if (cur_e >= E) break;
        const int local = idx - cur_base;
        const int m = local / n_tiles;
        const int nt = local - m * n_tiles;
        const int n = nt * 32 + lane;
        if (n < N_out) {
            const __nv_bfloat16* a_row = A + static_cast<size_t>(cur_off + m) * K_red;
            const __nv_bfloat16* b_e = B + static_cast<size_t>(cur_e) * b_stride_e;
            double acc = HAS_BIAS ? static_cast<double>(bias_f32[static_cast<size_t>(cur_e) * N_out + n]) : 0.0;
            if (!trans_b) {
                const __nv_bfloat16* b_row = b_e + static_cast<size_t>(n) * K_red;
                for (int k = 0; k < K_red; ++k) {
                    acc += static_cast<double>(__bfloat162float(a_row[k])) * static_cast<double>(__bfloat162float(b_row[k]));
                }
            } else {
                for (int k = 0; k < K_red; ++k) {
                    acc += static_cast<double>(__bfloat162float(a_row[k])) * static_cast<double>(__bfloat162float(b_e[static_cast<size_t>(k) * N_out + n]));
                }
            }
            C[static_cast<size_t>(cur_off + m) * N_out + n] = __float2bfloat16_rn(static_cast<float>(acc));
        }
    }
}

__global__ void __launch_bounds__(128) k_qv7_moe_grouped_bf16_dw(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ X_bf16,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    float* __restrict__ dW_f32,
    float* __restrict__ dBias_f32,
    int E, int N, int K, int gather_x
) {
    /* 1 block per (e, n_row) or strided over E * N rows; 4 warps reduce across M. */
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_en = E * N;

    for (int en = blockIdx.x; en < total_en; en += gridDim.x) {
        const int e = en / N;
        const int n = en - e * N;
        const int m_e = __ldg(expert_cnt + e);
        if (m_e <= 0) continue;
        const int off0 = __ldg(expert_off + e);

        if (dBias_f32) {
            float b_acc = 0.0f;
            for (int m = tid; m < m_e; m += blockDim.x) {
                b_acc += __bfloat162float(dY_perm[static_cast<size_t>(off0 + m) * N + n]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) b_acc += __shfl_xor_sync(0xffffffffu, b_acc, off);
            __shared__ float s_b[4];
            if (lane == 0) s_b[warp] = b_acc;
            __syncthreads();
            if (tid == 0) dBias_f32[en] += s_b[0] + s_b[1] + s_b[2] + s_b[3];
            __syncthreads();
        }

        float* dw_row = dW_f32 + static_cast<size_t>(en) * K;
        for (int k = tid; k < K; k += blockDim.x) {
            float acc = 0.0f;
            for (int m = 0; m < m_e; ++m) {
                const float dy = __bfloat162float(dY_perm[static_cast<size_t>(off0 + m) * N + n]);
                const int xr = gather_x ? __ldg(perm_tok + off0 + m) : (off0 + m);
                const float x = __bfloat162float(X_bf16[static_cast<size_t>(xr) * K + k]);
                acc += dy * x;
            }
            dw_row[k] += acc;
        }
    }
}

/* Fused Combine Backward with per-row FP8 E4M3 quantize of d_out_perm (saves 1 full HBM read!). */
template <int K_EXP, bool EMIT_FP8>
__global__ void __launch_bounds__(256) k_qv7_moe_combine_bwd(
    int BT, int d_z, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ d_cand_raw,
    const __nv_bfloat16* __restrict__ out_perm,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ perm_slot,
    const float* __restrict__ top_sig,
    const float* __restrict__ top_w,
    const float* __restrict__ w_router,
    __nv_bfloat16* __restrict__ d_out_perm,
    uint8_t* __restrict__ d_out_fp8,
    float* __restrict__ s_dout,
    float* __restrict__ d_r_logit_sel,
    float* __restrict__ d_b_router,
    __nv_bfloat16* __restrict__ d_inp_pad_buf
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t pbase = static_cast<size_t>(bt) * K_EXP;
    const size_t zbase = static_cast<size_t>(bt) * d_z;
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

    __shared__ float s_reduce[8];
    __shared__ float s_inv_dc;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    float dc_amax = 0.0f;
    if constexpr (EMIT_FP8) {
        if (((d_z & 7) == 0) && is_aligned16(d_cand_raw)) {
            const int n8 = d_z >> 3;
            const uint4* dc_u4 = reinterpret_cast<const uint4*>(d_cand_raw + zbase);
            __nv_bfloat162 m2 = __float2bfloat162_rn(0.0f);
            for (int c8 = threadIdx.x; c8 < n8; c8 += blockDim.x) {
                uint4 raw = dc_u4[c8];
                BF16x8 v; std::memcpy(&v, &raw, sizeof(v));
                #pragma unroll
                for (int i = 0; i < 4; ++i) m2 = __hmax2(m2, __habs2(v.p[i]));
            }
            float2 mf = __bfloat1622float2(m2);
            dc_amax = fmaxf(mf.x, mf.y);
        } else {
            for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
                dc_amax = fmaxf(dc_amax, fabsf(__bfloat162float(d_cand_raw[zbase + d])));
            }
        }
        dc_amax = warp_reduce_max(dc_amax);
        if (lane == 0) s_reduce[warp] = dc_amax;
        __syncthreads();
        if (warp == 0) {
            float m = (lane < 8) ? s_reduce[lane] : 0.0f;
            m = warp_reduce_max(m);
            if (lane == 0) s_inv_dc = m;
        }
        __syncthreads();
        dc_amax = s_inv_dc;
    }

    float p_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        const float w_val = wj[j];
        const size_t obase = static_cast<size_t>(slot[j]) * d_z;
        const float row_amax = EMIT_FP8 ? (fabsf(w_val) * dc_amax) : 0.0f;
        const bool nz = (row_amax > kFp8MinAmax);
        const float row_inv = (EMIT_FP8 && nz) ? __fdiv_rn(kFp8E4M3Max, row_amax) : 0.0f;
        if (EMIT_FP8 && threadIdx.x == 0) {
            s_dout[slot[j]] = nz ? __fdiv_rn(row_amax, kFp8E4M3Max) : 1.0f;
        }
        float dot_v = 0.0f;
        if (EMIT_FP8 && ((d_z & 7) == 0) && is_aligned16(d_cand_raw) && is_aligned16(d_out_perm)) {
            const int n8 = d_z >> 3;
            const uint4* dc_u4 = reinterpret_cast<const uint4*>(d_cand_raw + zbase);
            const uint4* op_u4 = reinterpret_cast<const uint4*>(out_perm + obase);
            uint4* dop_u4 = reinterpret_cast<uint4*>(d_out_perm + obase);
            uint2* fp8_u2 = reinterpret_cast<uint2*>(d_out_fp8 + obase);
            for (int c8 = threadIdx.x; c8 < n8; c8 += blockDim.x) {
                uint4 dcr = dc_u4[c8];
                uint4 opr = op_u4[c8];
                BF16x8 dcv, opv;
                std::memcpy(&dcv, &dcr, sizeof(dcv));
                std::memcpy(&opv, &opr, sizeof(opv));
                uint4 dop_out;
                uint32_t* opp = reinterpret_cast<uint32_t*>(&dop_out);
                float qv[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 df = __bfloat1622float2(dcv.p[i]);
                    float2 of = __bfloat1622float2(opv.p[i]);
                    float y0 = w_val * df.x;
                    float y1 = w_val * df.y;
                    opp[i] = pack_bf16x2(y0, y1);
                    qv[i * 2 + 0] = y0 * row_inv;
                    qv[i * 2 + 1] = y1 * row_inv;
                    dot_v += df.x * of.x + df.y * of.y;
                }
                dop_u4[c8] = dop_out;
                uint2 qout;
                qout.x = pack_e4m3x4(qv[0], qv[1], qv[2], qv[3]);
                qout.y = pack_e4m3x4(qv[4], qv[5], qv[6], qv[7]);
                fp8_u2[c8] = qout;
            }
        } else {
            for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
                const float dcr = __bfloat162float(d_cand_raw[zbase + d]);
                const float y = w_val * dcr;
                d_out_perm[obase + d] = __float2bfloat16_rn(y);
                if constexpr (EMIT_FP8) {
                    d_out_fp8[obase + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y * row_inv, __NV_SATFINITE, __NV_E4M3));
                }
                dot_v += dcr * __bfloat162float(out_perm[obase + d]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot_v += __shfl_xor_sync(0xffffffffu, dot_v, off);
        if (lane == 0) s_reduce[warp] = dot_v;
        __syncthreads();
        if (warp == 0) {
            float wsum = (lane < 8) ? s_reduce[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
            if (lane == 0) s_reduce[0] = wsum;
        }
        __syncthreads();
        dw[j] = s_reduce[0];
        p_dot += w_val * dw[j];
        __syncthreads();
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
    const size_t ibase = static_cast<size_t>(bt) * d_inp_pad;
    if (((d_inp & 7) == 0) && ((d_inp_pad & 7) == 0) && is_aligned16(d_inp_pad_buf) && is_aligned16(w_router)) {
        const int n8 = d_inp >> 3;
        uint4* db_u4 = reinterpret_cast<uint4*>(d_inp_pad_buf + ibase);
        for (int c8 = threadIdx.x; c8 < n8; c8 += blockDim.x) {
            uint4 raw = db_u4[c8];
            BF16x8 dv; std::memcpy(&dv, &raw, sizeof(dv));
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(dv.p[i]);
                acc[i * 2 + 0] = f.x;
                acc[i * 2 + 1] = f.y;
            }
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                const float dl = d_logit[j];
                const float4* wr4 = reinterpret_cast<const float4*>(w_router + static_cast<size_t>(eidx[j]) * d_inp_pad + (c8 << 3));
                float4 w0 = __ldg(wr4);
                float4 w1 = __ldg(wr4 + 1);
                acc[0] = fmaf(dl, w0.x, acc[0]);
                acc[1] = fmaf(dl, w0.y, acc[1]);
                acc[2] = fmaf(dl, w0.z, acc[2]);
                acc[3] = fmaf(dl, w0.w, acc[3]);
                acc[4] = fmaf(dl, w1.x, acc[4]);
                acc[5] = fmaf(dl, w1.y, acc[5]);
                acc[6] = fmaf(dl, w1.z, acc[6]);
                acc[7] = fmaf(dl, w1.w, acc[7]);
            }
            uint4 out;
            uint32_t* op = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) op[i] = pack_bf16x2(acc[i * 2 + 0], acc[i * 2 + 1]);
            db_u4[c8] = out;
        }
    } else {
        for (int d = threadIdx.x; d < d_inp; d += blockDim.x) {
            float acc = __bfloat162float(d_inp_pad_buf[ibase + d]);
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                acc += d_logit[j] * w_router[static_cast<size_t>(eidx[j]) * d_inp_pad + d];
            }
            d_inp_pad_buf[ibase + d] = __float2bfloat16_rn(acc);
        }
    }
}

/* Ultra-fast 1-warp-per-token combine_bwd for d_z == 256 (0 redundant writes!).
 * Keeps d_cand_raw[0..255] (8 floats/lane) in registers across dc_amax & all K_EXP experts.
 * Optional: WRITE_BF16_DOUT=false skips 33.5 MB/tick BF16 d_out_perm write in FP8 mode!
 * Optional: WRITE_DENSE_RL=true writes dense d_r_logits_bf16[BT, E] for TC cuBLASLt dW_router!
 * Reduces d_b_router across all 8 warps in SMEM (8x fewer global atomics!).
 */
template <int K_EXP, bool EMIT_FP8, bool WRITE_BF16_DOUT = true, bool WRITE_DENSE_RL = false>
__global__ void __launch_bounds__(256, 3) k_qv7_moe_combine_bwd_dz256(
    int BT, int E, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ d_cand_raw,
    const __nv_bfloat16* __restrict__ out_perm,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ perm_slot,
    const float* __restrict__ top_sig,
    const float* __restrict__ top_w,
    const float* __restrict__ w_router,
    __nv_bfloat16* __restrict__ d_out_perm,
    uint8_t* __restrict__ d_out_fp8,
    float* __restrict__ s_dout,
    float* __restrict__ d_r_logit_sel,
    __nv_bfloat16* __restrict__ d_r_logits_bf16,
    float* __restrict__ d_b_router,
    __nv_bfloat16* __restrict__ d_inp_pad_buf,
    const __nv_bfloat16* __restrict__ w_router_bf16 = nullptr
) {
    __shared__ float s_dbr[kMaxExperts];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < E) s_dbr[tid] = 0.0f;
    __syncthreads();

    const int bt_stride = static_cast<int>(gridDim.x) * 8;
    for (int bt = static_cast<int>(blockIdx.x) * 8 + warp; bt < BT; bt += bt_stride) {
        const size_t pbase = static_cast<size_t>(bt) * K_EXP;
        const size_t zbase = static_cast<size_t>(bt) * 256u;
        const uint4 dcr = *reinterpret_cast<const uint4*>(d_cand_raw + zbase + lane * 8);
        BF16x8 dcv; std::memcpy(&dcv, &dcr, sizeof(dcv));
        float df[8];
        float dc_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(dcv.p[i]);
            df[i * 2 + 0] = f.x;
            df[i * 2 + 1] = f.y;
            if constexpr (EMIT_FP8) {
                dc_amax = fmaxf(dc_amax, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        if constexpr (EMIT_FP8) {
            dc_amax = warp_reduce_max(dc_amax);
        }

        float dw[K_EXP];
        float p_dot = 0.0f;
        float sum_sig = 0.0f;
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            const int sl = __ldg(perm_slot + pbase + j);
            const float w_val = __ldg(top_w + pbase + j);
            sum_sig += __ldg(top_sig + pbase + j);
            const size_t obase = static_cast<size_t>(sl) * 256u;
            const float row_amax = EMIT_FP8 ? (fabsf(w_val) * dc_amax) : 0.0f;
            const bool nz = (row_amax > kFp8MinAmax);
            const float row_inv = (EMIT_FP8 && nz) ? __fdiv_rn(kFp8E4M3Max, row_amax) : 0.0f;
            if (EMIT_FP8 && lane == 0) {
                s_dout[sl] = nz ? __fdiv_rn(row_amax, kFp8E4M3Max) : 1.0f;
            }
            const uint4 opr = ld_cs_u4(reinterpret_cast<const uint4*>(out_perm + obase + lane * 8));
            BF16x8 opv; std::memcpy(&opv, &opr, sizeof(opv));
            uint4 dop_out;
            uint32_t* opp = reinterpret_cast<uint32_t*>(&dop_out);
            float qv[8];
            float dot_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 of = __bfloat1622float2(opv.p[i]);
                float y0 = w_val * df[i * 2 + 0];
                float y1 = w_val * df[i * 2 + 1];
                if constexpr (WRITE_BF16_DOUT) opp[i] = pack_bf16x2(y0, y1);
                if constexpr (EMIT_FP8) {
                    qv[i * 2 + 0] = y0 * row_inv;
                    qv[i * 2 + 1] = y1 * row_inv;
                }
                dot_v = fmaf(df[i * 2 + 0], of.x, fmaf(df[i * 2 + 1], of.y, dot_v));
            }
            if constexpr (WRITE_BF16_DOUT) {
                *reinterpret_cast<uint4*>(d_out_perm + obase + lane * 8) = dop_out;
            }
            if constexpr (EMIT_FP8) {
                uint2 qout;
                qout.x = pack_e4m3x4(qv[0], qv[1], qv[2], qv[3]);
                qout.y = pack_e4m3x4(qv[4], qv[5], qv[6], qv[7]);
                *reinterpret_cast<uint2*>(d_out_fp8 + obase + lane * 8) = qout;
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot_v += __shfl_xor_sync(0xffffffffu, dot_v, off);
            dw[j] = dot_v;
            p_dot = fmaf(w_val, dot_v, p_dot);
        }

        const float inv_s = 1.0f / (sum_sig + 1e-6f);
        float d_logit[K_EXP];
        int eidx[K_EXP];
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            eidx[j] = __ldg(top_idx + pbase + j);
            const float sj = __ldg(top_sig + pbase + j);
            d_logit[j] = (dw[j] - p_dot) * inv_s * sj * (1.0f - sj);
        }
        if constexpr (WRITE_DENSE_RL) {
            __nv_bfloat16* rl_row = d_r_logits_bf16 + static_cast<size_t>(bt) * E;
            const __nv_bfloat162 z2 = __float2bfloat162_rn(0.0f);
            const int e2 = E >> 1;
            if (lane < e2) {
                float v0 = 0.0f, v1 = 0.0f;
                const int ee0 = lane * 2;
                const int ee1 = ee0 + 1;
                #pragma unroll
                for (int j = 0; j < K_EXP; ++j) {
                    if (eidx[j] == ee0) v0 = d_logit[j];
                    if (eidx[j] == ee1) v1 = d_logit[j];
                }
                *reinterpret_cast<uint32_t*>(rl_row + ee0) = (v0 == 0.0f && v1 == 0.0f)
                    ? *reinterpret_cast<const uint32_t*>(&z2)
                    : pack_bf16x2(v0, v1);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                if (!WRITE_DENSE_RL && d_r_logit_sel) d_r_logit_sel[pbase + j] = d_logit[j];
                if (d_logit[j] != 0.0f) atomicAdd(&s_dbr[eidx[j]], d_logit[j]);
            }
        }
        const size_t ibase = static_cast<size_t>(bt) * d_inp_pad;
        if (((d_inp & 7) == 0) && ((d_inp_pad & 7) == 0) && is_aligned16(d_inp_pad_buf) && is_aligned16(w_router)) {
            const int n8 = d_inp >> 3;
            uint4* db_u4 = reinterpret_cast<uint4*>(d_inp_pad_buf + ibase);
            for (int c8 = lane; c8 < n8; c8 += 32) {
                uint4 raw = db_u4[c8];
                BF16x8 dv; std::memcpy(&dv, &raw, sizeof(dv));
                float acc[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(dv.p[i]);
                    acc[i * 2 + 0] = f.x;
                    acc[i * 2 + 1] = f.y;
                }
                #pragma unroll
                for (int j = 0; j < K_EXP; ++j) {
                    const float dl = d_logit[j];
                    if (w_router_bf16) {
                        const uint4 wr = __ldg(reinterpret_cast<const uint4*>(w_router_bf16 + static_cast<size_t>(eidx[j]) * d_inp_pad + (c8 << 3)));
                        BF16x8 wv; std::memcpy(&wv, &wr, sizeof(wv));
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float2 wf = __bfloat1622float2(wv.p[i]);
                            acc[i * 2 + 0] = fmaf(dl, wf.x, acc[i * 2 + 0]);
                            acc[i * 2 + 1] = fmaf(dl, wf.y, acc[i * 2 + 1]);
                        }
                    } else {
                        const float4* wr4 = reinterpret_cast<const float4*>(w_router + static_cast<size_t>(eidx[j]) * d_inp_pad + (c8 << 3));
                        float4 w0 = __ldg(wr4);
                        float4 w1 = __ldg(wr4 + 1);
                        acc[0] = fmaf(dl, w0.x, acc[0]); acc[1] = fmaf(dl, w0.y, acc[1]);
                        acc[2] = fmaf(dl, w0.z, acc[2]); acc[3] = fmaf(dl, w0.w, acc[3]);
                        acc[4] = fmaf(dl, w1.x, acc[4]); acc[5] = fmaf(dl, w1.y, acc[5]);
                        acc[6] = fmaf(dl, w1.z, acc[6]); acc[7] = fmaf(dl, w1.w, acc[7]);
                    }
                }
                uint4 out;
                uint32_t* op = reinterpret_cast<uint32_t*>(&out);
                #pragma unroll
                for (int i = 0; i < 4; ++i) op[i] = pack_bf16x2(acc[i * 2 + 0], acc[i * 2 + 1]);
                db_u4[c8] = out;
            }
        } else {
            for (int d = lane; d < d_inp; d += 32) {
                float acc = __bfloat162float(d_inp_pad_buf[ibase + d]);
                #pragma unroll
                for (int j = 0; j < K_EXP; ++j) {
                    acc += d_logit[j] * w_router[static_cast<size_t>(eidx[j]) * d_inp_pad + d];
                }
                d_inp_pad_buf[ibase + d] = __float2bfloat16_rn(acc);
            }
        }
    }
    __syncthreads();
    if (tid < E && s_dbr[tid] != 0.0f) {
        red_global_add_f32(&d_b_router[tid], s_dbr[tid]);
    }
}

/* Block-32 UE8M0 MXFP8 combine_bwd for generic d_z (handles e2e_base d_z=64, 128, etc.). */
template <int K_EXP>
__global__ void __launch_bounds__(256) k_qv7_moe_combine_bwd_mxfp8(
    int BT, int d_z, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ d_cand_raw,
    const __nv_bfloat16* __restrict__ out_perm,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ perm_slot,
    const float* __restrict__ top_sig,
    const float* __restrict__ top_w,
    const float* __restrict__ w_router,
    uint8_t* __restrict__ d_out_fp8,
    uint8_t* __restrict__ s_dout_mx,
    float* __restrict__ d_r_logit_sel,
    float* __restrict__ d_b_router,
    __nv_bfloat16* __restrict__ d_inp_pad_buf
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t pbase = static_cast<size_t>(bt) * K_EXP;
    const size_t zbase = static_cast<size_t>(bt) * d_z;
    const int k_blks = (d_z + 31) >> 5;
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

    __shared__ float s_dc_blk[64];
    __shared__ float s_reduce[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int kb = 0; kb < k_blks; ++kb) {
        float m = 0.0f;
        const int d = kb * 32 + threadIdx.x;
        if (threadIdx.x < 32 && d < d_z) {
            m = fabsf(__bfloat162float(d_cand_raw[zbase + d]));
        }
        m = warp_reduce_max(m);
        if (threadIdx.x == 0) s_dc_blk[kb] = m;
    }
    __syncthreads();

    float p_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        const float w_val = wj[j];
        const size_t obase = static_cast<size_t>(slot[j]) * d_z;
        uint8_t* smx_row = s_dout_mx + static_cast<size_t>(slot[j]) * static_cast<size_t>(k_blks);
        float dot_v = 0.0f;
        for (int kb = 0; kb < k_blks; ++kb) {
            float row_inv = 0.0f;
            const uint8_t e8 = amax_to_ue8m0(fabsf(w_val) * s_dc_blk[kb], row_inv);
            if (threadIdx.x == 0) smx_row[kb] = e8;
            const int d = kb * 32 + threadIdx.x;
            if (threadIdx.x < 32 && d < d_z) {
                const float dcr = __bfloat162float(d_cand_raw[zbase + d]);
                const float y = w_val * dcr;
                d_out_fp8[obase + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(y * row_inv, __NV_SATFINITE, __NV_E4M3));
                dot_v += dcr * __bfloat162float(out_perm[obase + d]);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot_v += __shfl_xor_sync(0xffffffffu, dot_v, off);
        if (lane == 0) s_reduce[warp] = dot_v;
        __syncthreads();
        if (warp == 0) {
            float wsum = (lane < 8) ? s_reduce[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, off);
            if (lane == 0) s_reduce[0] = wsum;
        }
        __syncthreads();
        dw[j] = s_reduce[0];
        p_dot += w_val * dw[j];
        __syncthreads();
    }

    const float inv_s = 1.0f / (sum_sig + 1e-6f);
    float d_logit[K_EXP];
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        d_logit[j] = (dw[j] - p_dot) * inv_s * sj[j] * (1.0f - sj[j]);
    }
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            if (d_r_logit_sel) d_r_logit_sel[pbase + j] = d_logit[j];
            if (d_logit[j] != 0.0f) atomicAdd(&d_b_router[eidx[j]], d_logit[j]);
        }
    }
    const size_t ibase = static_cast<size_t>(bt) * d_inp_pad;
    for (int d = threadIdx.x; d < d_inp; d += blockDim.x) {
        float acc = __bfloat162float(d_inp_pad_buf[ibase + d]);
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            acc += d_logit[j] * w_router[static_cast<size_t>(eidx[j]) * d_inp_pad + d];
        }
        d_inp_pad_buf[ibase + d] = __float2bfloat16_rn(acc);
    }
}

/* 1-warp-per-token block-32 UE8M0 MXFP8 combine_bwd for d_z == 256 (0 extra HBM, 4-lane amax!). */
template <int K_EXP, bool WRITE_DENSE_RL>
__global__ void __launch_bounds__(256, 3) k_qv7_moe_combine_bwd_dz256_mxfp8(
    int BT, int E, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ d_cand_raw,
    const __nv_bfloat16* __restrict__ out_perm,
    const int32_t* __restrict__ top_idx,
    const int32_t* __restrict__ perm_slot,
    const float* __restrict__ top_sig,
    const float* __restrict__ top_w,
    const float* __restrict__ w_router,
    uint8_t* __restrict__ d_out_fp8,
    uint8_t* __restrict__ s_dout_mx,
    float* __restrict__ d_r_logit_sel,
    __nv_bfloat16* __restrict__ d_r_logits_bf16,
    float* __restrict__ d_b_router,
    __nv_bfloat16* __restrict__ d_inp_pad_buf,
    const __nv_bfloat16* __restrict__ w_router_bf16 = nullptr
) {
    __shared__ float s_dbr[kMaxExperts];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < E) s_dbr[tid] = 0.0f;
    __syncthreads();

    const int bt_stride = static_cast<int>(gridDim.x) * 8;
    for (int bt = static_cast<int>(blockIdx.x) * 8 + warp; bt < BT; bt += bt_stride) {
        const size_t pbase = static_cast<size_t>(bt) * K_EXP;
        const size_t zbase = static_cast<size_t>(bt) * 256u;
        const uint4 dcr = *reinterpret_cast<const uint4*>(d_cand_raw + zbase + lane * 8);
        BF16x8 dcv; std::memcpy(&dcv, &dcr, sizeof(dcv));
        float df[8];
        float dc_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(dcv.p[i]);
            df[i * 2 + 0] = f.x;
            df[i * 2 + 1] = f.y;
            dc_amax = fmaxf(dc_amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        dc_amax = quad_reduce_max(dc_amax);

        float dw[K_EXP];
        float p_dot = 0.0f;
        float sum_sig = 0.0f;
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            const int sl = __ldg(perm_slot + pbase + j);
            const float w_val = __ldg(top_w + pbase + j);
            sum_sig += __ldg(top_sig + pbase + j);
            const size_t obase = static_cast<size_t>(sl) * 256u;
            float row_inv = 0.0f;
            const uint8_t e8 = amax_to_ue8m0(fabsf(w_val) * dc_amax, row_inv);
            uint32_t eb = static_cast<uint32_t>(e8);
            const uint32_t e_lo = __shfl_sync(0xffffffffu, eb, 0) |
                                  (__shfl_sync(0xffffffffu, eb, 4) << 8) |
                                  (__shfl_sync(0xffffffffu, eb, 8) << 16) |
                                  (__shfl_sync(0xffffffffu, eb, 12) << 24);
            const uint32_t e_hi = __shfl_sync(0xffffffffu, eb, 16) |
                                  (__shfl_sync(0xffffffffu, eb, 20) << 8) |
                                  (__shfl_sync(0xffffffffu, eb, 24) << 16) |
                                  (__shfl_sync(0xffffffffu, eb, 28) << 24);
            if (lane == 0) {
                *reinterpret_cast<uint2*>(s_dout_mx + static_cast<size_t>(sl) * 8u) = make_uint2(e_lo, e_hi);
            }
            const uint4 opr = ld_cs_u4(reinterpret_cast<const uint4*>(out_perm + obase + lane * 8));
            BF16x8 opv; std::memcpy(&opv, &opr, sizeof(opv));
            float qv[8];
            float dot_v = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 of = __bfloat1622float2(opv.p[i]);
                float y0 = w_val * df[i * 2 + 0];
                float y1 = w_val * df[i * 2 + 1];
                qv[i * 2 + 0] = y0 * row_inv;
                qv[i * 2 + 1] = y1 * row_inv;
                dot_v = fmaf(df[i * 2 + 0], of.x, fmaf(df[i * 2 + 1], of.y, dot_v));
            }
            uint2 qout;
            qout.x = pack_e4m3x4(qv[0], qv[1], qv[2], qv[3]);
            qout.y = pack_e4m3x4(qv[4], qv[5], qv[6], qv[7]);
            *reinterpret_cast<uint2*>(d_out_fp8 + obase + lane * 8) = qout;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot_v += __shfl_xor_sync(0xffffffffu, dot_v, off);
            dw[j] = dot_v;
            p_dot = fmaf(w_val, dot_v, p_dot);
        }

        const float inv_s = 1.0f / (sum_sig + 1e-6f);
        float d_logit[K_EXP];
        int eidx[K_EXP];
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            eidx[j] = __ldg(top_idx + pbase + j);
            const float sj = __ldg(top_sig + pbase + j);
            d_logit[j] = (dw[j] - p_dot) * inv_s * sj * (1.0f - sj);
        }
        if constexpr (WRITE_DENSE_RL) {
            __nv_bfloat16* rl_row = d_r_logits_bf16 + static_cast<size_t>(bt) * E;
            const __nv_bfloat162 z2 = __float2bfloat162_rn(0.0f);
            const int e2 = E >> 1;
            if (lane < e2) {
                float v0 = 0.0f, v1 = 0.0f;
                const int ee0 = lane * 2;
                const int ee1 = ee0 + 1;
                #pragma unroll
                for (int j = 0; j < K_EXP; ++j) {
                    if (eidx[j] == ee0) v0 = d_logit[j];
                    if (eidx[j] == ee1) v1 = d_logit[j];
                }
                *reinterpret_cast<uint32_t*>(rl_row + ee0) = (v0 == 0.0f && v1 == 0.0f)
                    ? *reinterpret_cast<const uint32_t*>(&z2)
                    : pack_bf16x2(v0, v1);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                if (!WRITE_DENSE_RL && d_r_logit_sel) d_r_logit_sel[pbase + j] = d_logit[j];
                if (d_logit[j] != 0.0f) atomicAdd(&s_dbr[eidx[j]], d_logit[j]);
            }
        }
        const size_t ibase = static_cast<size_t>(bt) * d_inp_pad;
        const int n8 = d_inp >> 3;
        uint4* db_u4 = reinterpret_cast<uint4*>(d_inp_pad_buf + ibase);
        for (int c8 = lane; c8 < n8; c8 += 32) {
            uint4 raw = db_u4[c8];
            BF16x8 dv; std::memcpy(&dv, &raw, sizeof(dv));
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(dv.p[i]);
                acc[i * 2 + 0] = f.x;
                acc[i * 2 + 1] = f.y;
            }
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                const float dl = d_logit[j];
                if (w_router_bf16) {
                    const uint4 wr = __ldg(reinterpret_cast<const uint4*>(w_router_bf16 + static_cast<size_t>(eidx[j]) * d_inp_pad + (c8 << 3)));
                    BF16x8 wv; std::memcpy(&wv, &wr, sizeof(wv));
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 wf = __bfloat1622float2(wv.p[i]);
                        acc[i * 2 + 0] = fmaf(dl, wf.x, acc[i * 2 + 0]);
                        acc[i * 2 + 1] = fmaf(dl, wf.y, acc[i * 2 + 1]);
                    }
                } else {
                    const float4* wr4 = reinterpret_cast<const float4*>(w_router + static_cast<size_t>(eidx[j]) * d_inp_pad + (c8 << 3));
                    float4 w0 = __ldg(wr4);
                    float4 w1 = __ldg(wr4 + 1);
                    acc[0] = fmaf(dl, w0.x, acc[0]); acc[1] = fmaf(dl, w0.y, acc[1]);
                    acc[2] = fmaf(dl, w0.z, acc[2]); acc[3] = fmaf(dl, w0.w, acc[3]);
                    acc[4] = fmaf(dl, w1.x, acc[4]); acc[5] = fmaf(dl, w1.y, acc[5]);
                    acc[6] = fmaf(dl, w1.z, acc[6]); acc[7] = fmaf(dl, w1.w, acc[7]);
                }
            }
            uint4 out;
            uint32_t* op = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) op[i] = pack_bf16x2(acc[i * 2 + 0], acc[i * 2 + 1]);
            db_u4[c8] = out;
        }
    }
    __syncthreads();
    if (tid < E && s_dbr[tid] != 0.0f) {
        red_global_add_f32(&d_b_router[tid], s_dbr[tid]);
    }
}

/* 1-warp-per-token (8 tokens/CTA, 100% lane util!) combine_fwd for d_z == 256. */
template <int K_EXP>
__global__ void __launch_bounds__(256) k_qv7_moe_combine_fwd_dz256(
    int BT, int has_shared,
    const __nv_bfloat16* __restrict__ cand_shared,
    const __nv_bfloat16* __restrict__ out_perm,
    const int32_t* __restrict__ perm_slot,
    const float* __restrict__ top_w,
    __nv_bfloat16* __restrict__ cand_pre
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int bt = blockIdx.x * 8 + warp;
    if (bt >= BT) return;
    const size_t pbase = static_cast<size_t>(bt) * K_EXP;
    const size_t zbase = static_cast<size_t>(bt) * 256u;
    float acc[8]{};
    if (has_shared) {
        uint4 sr = __ldg(reinterpret_cast<const uint4*>(cand_shared + zbase) + lane);
        BF16x8 sv; std::memcpy(&sv, &sr, sizeof(sv));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(sv.p[i]);
            acc[i * 2 + 0] = f.x;
            acc[i * 2 + 1] = f.y;
        }
    }
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        const int sl = __ldg(perm_slot + pbase + j);
        const float wj = __ldg(top_w + pbase + j);
        uint4 opr = __ldg(reinterpret_cast<const uint4*>(out_perm + static_cast<size_t>(sl) * 256u) + lane);
        BF16x8 ov; std::memcpy(&ov, &opr, sizeof(ov));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(ov.p[i]);
            acc[i * 2 + 0] = fmaf(wj, f.x, acc[i * 2 + 0]);
            acc[i * 2 + 1] = fmaf(wj, f.y, acc[i * 2 + 1]);
        }
    }
    uint4 out;
    uint32_t* op = reinterpret_cast<uint32_t*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) op[i] = pack_bf16x2(acc[i * 2 + 0], acc[i * 2 + 1]);
    reinterpret_cast<uint4*>(cand_pre + zbase)[lane] = out;
}

/* 1-warp-per-token (8 tokens/CTA, 100% lane util!) scatter_add_dinp for d_inp <= 272 (n8 <= 34). */
template <int K_EXP>
__global__ void __launch_bounds__(256) k_qv7_moe_scatter_add_dinp_d256(
    int BT, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ d_inp_perm,
    const int32_t* __restrict__ perm_slot,
    __nv_bfloat16* __restrict__ d_inp_pad_buf
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int bt = blockIdx.x * 8 + warp;
    if (bt >= BT) return;
    const size_t pbase = static_cast<size_t>(bt) * K_EXP;
    int slot[K_EXP];
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) slot[j] = __ldg(perm_slot + pbase + j);
    const size_t ibase = static_cast<size_t>(bt) * d_inp_pad;
    const int n8 = d_inp >> 3;
    uint4* dst_u4 = reinterpret_cast<uint4*>(d_inp_pad_buf + ibase);
    for (int c8 = lane; c8 < n8; c8 += 32) {
        uint4 dr = dst_u4[c8];
        BF16x8 dv; std::memcpy(&dv, &dr, sizeof(dv));
        float acc[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(dv.p[i]);
            acc[i * 2 + 0] = f.x;
            acc[i * 2 + 1] = f.y;
        }
        #pragma unroll
        for (int j = 0; j < K_EXP; ++j) {
            uint4 sr = __ldg(reinterpret_cast<const uint4*>(d_inp_perm + static_cast<size_t>(slot[j]) * d_inp_pad) + c8);
            BF16x8 sv; std::memcpy(&sv, &sr, sizeof(sv));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(sv.p[i]);
                acc[i * 2 + 0] += f.x;
                acc[i * 2 + 1] += f.y;
            }
        }
        uint4 out;
        uint32_t* op = reinterpret_cast<uint32_t*>(&out);
        #pragma unroll
        for (int i = 0; i < 4; ++i) op[i] = pack_bf16x2(acc[i * 2 + 0], acc[i * 2 + 1]);
        dst_u4[c8] = out;
    }
}

/* Tensor-Core Router Top-K Selection (reads [BT, E] logits produced by cuBLASLt!).
 * 1 warp per token, 8 tokens per 256-thread CTA, SMEM histogram -> zero dot products!
 */
template <int K_EXP>
__global__ void __launch_bounds__(256) k_qv7_router_topk_from_f32_logits(
    int BT, int E,
    const float* __restrict__ router_logits,
    const float* __restrict__ b_router,
    const float* __restrict__ expert_bias,
    int32_t* __restrict__ top_idx,
    float* __restrict__ top_sig,
    float* __restrict__ top_w,
    int32_t* __restrict__ expert_cnt,
    unsigned long long* __restrict__ expert_load,
    unsigned long long* __restrict__ expert_load_tick
) {
    __shared__ int s_cnt[kMaxExperts];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid < E) s_cnt[tid] = 0;
    __syncthreads();

    const int bt = blockIdx.x * 8 + warp;
    if (bt < BT) {
        const float* lrow = router_logits + static_cast<size_t>(bt) * E;
        const int e0 = lane;
        const int e1 = lane + 32;
        const float sig0 = (e0 < E) ? (1.0f / (1.0f + __expf(-(__ldg(lrow + e0) + __ldg(b_router + e0))))) : 0.0f;
        const float sig1 = (e1 < E) ? (1.0f / (1.0f + __expf(-(__ldg(lrow + e1) + __ldg(b_router + e1))))) : 0.0f;
        float sel0 = (e0 < E) ? (sig0 + __ldg(expert_bias + e0)) : -INFINITY;
        float sel1 = (e1 < E) ? (sig1 + __ldg(expert_bias + e1)) : -INFINITY;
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
            const size_t base = static_cast<size_t>(bt) * K_EXP;
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                top_idx[base + j] = static_cast<int32_t>(sel_e[j]);
                top_sig[base + j] = sel_s[j];
                top_w[base + j] = sel_s[j] * inv_s;
            }
        }
    }
    __syncthreads();
    if (tid < E) {
        const int c = s_cnt[tid];
        if (c > 0) {
            if (expert_cnt) atomicAdd(&expert_cnt[tid], c);
            if (expert_load) atomicAdd(&expert_load[tid], static_cast<unsigned long long>(c));
            if (expert_load_tick) atomicAdd(&expert_load_tick[tid], static_cast<unsigned long long>(c));
        }
    }
}

/* Vectorized combine forward & scatter_add_dinp (uint4 8-BF16 when aligned). */
template <int K_EXP>
__global__ void __launch_bounds__(256) k_qv7_moe_combine_fwd(
    int BT, int d_z, int has_shared,
    const __nv_bfloat16* __restrict__ cand_shared,
    const __nv_bfloat16* __restrict__ out_perm,
    const int32_t* __restrict__ perm_slot,
    const float* __restrict__ top_w,
    __nv_bfloat16* __restrict__ cand_pre
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t pbase = static_cast<size_t>(bt) * K_EXP;
    int slot[K_EXP];
    float wt[K_EXP];
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) {
        slot[j] = perm_slot[pbase + j];
        wt[j] = top_w[pbase + j];
    }
    const size_t zbase = static_cast<size_t>(bt) * d_z;
    if (((d_z & 7) == 0) && is_aligned16(out_perm) && is_aligned16(cand_pre) && (!has_shared || is_aligned16(cand_shared))) {
        const int n8 = d_z >> 3;
        const uint4* sh_u4 = has_shared ? reinterpret_cast<const uint4*>(cand_shared + zbase) : nullptr;
        uint4* dst_u4 = reinterpret_cast<uint4*>(cand_pre + zbase);
        for (int c8 = threadIdx.x; c8 < n8; c8 += blockDim.x) {
            float acc[8]{};
            if (has_shared) {
                uint4 sr = sh_u4[c8];
                BF16x8 sv; std::memcpy(&sv, &sr, sizeof(sv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(sv.p[i]);
                    acc[i * 2 + 0] = f.x;
                    acc[i * 2 + 1] = f.y;
                }
            }
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                const uint4* op_u4 = reinterpret_cast<const uint4*>(out_perm + static_cast<size_t>(slot[j]) * d_z);
                uint4 opr = op_u4[c8];
                BF16x8 ov; std::memcpy(&ov, &opr, sizeof(ov));
                const float wj = wt[j];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(ov.p[i]);
                    acc[i * 2 + 0] = fmaf(wj, f.x, acc[i * 2 + 0]);
                    acc[i * 2 + 1] = fmaf(wj, f.y, acc[i * 2 + 1]);
                }
            }
            uint4 out;
            uint32_t* op = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) op[i] = pack_bf16x2(acc[i * 2 + 0], acc[i * 2 + 1]);
            dst_u4[c8] = out;
        }
    } else {
        for (int d = threadIdx.x; d < d_z; d += blockDim.x) {
            float acc = has_shared ? __bfloat162float(cand_shared[zbase + d]) : 0.0f;
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                acc += wt[j] * __bfloat162float(out_perm[static_cast<size_t>(slot[j]) * d_z + d]);
            }
            cand_pre[zbase + d] = __float2bfloat16_rn(acc);
        }
    }
}

template <int K_EXP>
__global__ void __launch_bounds__(256) k_qv7_moe_scatter_add_dinp(
    int BT, int d_inp, int d_inp_pad,
    const __nv_bfloat16* __restrict__ d_inp_perm,
    const int32_t* __restrict__ perm_slot,
    __nv_bfloat16* __restrict__ d_inp_pad_buf
) {
    const int bt = blockIdx.x;
    if (bt >= BT) return;
    const size_t pbase = static_cast<size_t>(bt) * K_EXP;
    int slot[K_EXP];
    #pragma unroll
    for (int j = 0; j < K_EXP; ++j) slot[j] = perm_slot[pbase + j];
    const size_t ibase = static_cast<size_t>(bt) * d_inp_pad;
    if (((d_inp & 7) == 0) && ((d_inp_pad & 7) == 0) && is_aligned16(d_inp_perm) && is_aligned16(d_inp_pad_buf)) {
        const int n8 = d_inp >> 3;
        uint4* dst_u4 = reinterpret_cast<uint4*>(d_inp_pad_buf + ibase);
        for (int c8 = threadIdx.x; c8 < n8; c8 += blockDim.x) {
            uint4 dr = dst_u4[c8];
            BF16x8 dv; std::memcpy(&dv, &dr, sizeof(dv));
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(dv.p[i]);
                acc[i * 2 + 0] = f.x;
                acc[i * 2 + 1] = f.y;
            }
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                const uint4* src_u4 = reinterpret_cast<const uint4*>(d_inp_perm + static_cast<size_t>(slot[j]) * d_inp_pad);
                uint4 sr = src_u4[c8];
                BF16x8 sv; std::memcpy(&sv, &sr, sizeof(sv));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(sv.p[i]);
                    acc[i * 2 + 0] += f.x;
                    acc[i * 2 + 1] += f.y;
                }
            }
            uint4 out;
            uint32_t* op = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) op[i] = pack_bf16x2(acc[i * 2 + 0], acc[i * 2 + 1]);
            dst_u4[c8] = out;
        }
    } else {
        for (int d = threadIdx.x; d < d_inp; d += blockDim.x) {
            float acc = __bfloat162float(d_inp_pad_buf[ibase + d]);
            #pragma unroll
            for (int j = 0; j < K_EXP; ++j) {
                acc += __bfloat162float(d_inp_perm[static_cast<size_t>(slot[j]) * d_inp_pad + d]);
            }
            d_inp_pad_buf[ibase + d] = __float2bfloat16_rn(acc);
        }
    }
}


/* ============================================================================
 * Wave 2c (Batch E4): Native sm_120a 1-Pass MXFP8 bwd_dw Transpose-Quantizer
 * + Block-32 UE8M0 Grouped bwd_dw MMA
 *   - Reads dY / X ONCE (cuts q1/q2 HBM traffic ~2x so working set fits L2!)
 *   - Zero cudaMemsetAsync on s_dy / s_x, zero amax pass!
 *   - Exact block-32 UE8M0 scale per 32 tokens along M reduction (higher
 *     accuracy than per-column FP8 and eliminates epilogue scale multiply!).
 * ============================================================================ */
template <bool GATHER_X, bool DY_FP8, bool X_FP8>
__global__ void __launch_bounds__(256) k_qv7_moe_dw_1pass_quant_tr_mxfp8(
    const __nv_bfloat16* __restrict__ X_bf16,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ expert_off,
    const int32_t* __restrict__ pad_off,
    uint8_t* __restrict__ dY_t_fp8,
    uint8_t* __restrict__ s_dy_t_mx,
    uint8_t* __restrict__ X_t_fp8,
    uint8_t* __restrict__ s_x_t_mx,
    float* __restrict__ dbias_f32,
    int E,
    int N,
    int K,
    int dy_f_tiles,
    int x_f_tiles,
    int dy_blocks,
    const uint8_t* __restrict__ dY_perm_fp8,
    const uint8_t* __restrict__ s_dy_row_mx,
    const uint8_t* __restrict__ X_perm_fp8,
    const uint8_t* __restrict__ s_x_row_mx
) {
    /* 0 bank conflicts on BOTH write [h][kb+j][ml] and read [h][fl][ml_grp+j]! (8.25 KB) */
    __shared__ __align__(16) float s_tile[2][32][33];

    const bool is_x = (blockIdx.x >= dy_blocks);
    const int bid = is_x ? (blockIdx.x - dy_blocks) : blockIdx.x;
    int e, f_tile;
    if (GATHER_X && is_x) {
        f_tile = bid / E;
        e = bid - f_tile * E;
    } else {
        const int f_tiles = is_x ? x_f_tiles : dy_f_tiles;
        e = bid / f_tiles;
        f_tile = bid - e * f_tiles;
    }

    const int m_e = __ldg(expert_cnt + e);
    if (m_e <= 0) return;
    const int pad_off0 = __ldg(pad_off + e);
    const int pad_off1 = __ldg(pad_off + e + 1);
    const int m_e_pad = pad_off1 - pad_off0;
    const int m_start = static_cast<int>(blockIdx.y) * 64;
    if (m_start >= m_e_pad) return;
    const int off0 = __ldg(expert_off + e);
    const int m_blks_e = m_e_pad >> 5;

    const int F = is_x ? K : N;
    const int f0 = f_tile << 5;
    const bool do_gather = GATHER_X && is_x;
    const bool do_dy_fp8 = DY_FP8 && !is_x;
    const bool do_x_fp8 = X_FP8 && is_x;
    const int f_k_blks = (F + 31) >> 5;

    const uint8_t* src_fp8_base = do_dy_fp8
        ? (dY_perm_fp8 + static_cast<size_t>(off0) * F)
        : (do_x_fp8 ? (X_perm_fp8 + static_cast<size_t>(off0) * F) : nullptr);
    const uint8_t* s_row_mx_e = do_dy_fp8
        ? (s_dy_row_mx + static_cast<size_t>(off0) * f_k_blks)
        : (do_x_fp8 ? (s_x_row_mx + static_cast<size_t>(off0) * f_k_blks) : nullptr);
    uint8_t* dst_e = is_x
        ? (X_t_fp8 + static_cast<size_t>(pad_off0) * K)
        : (dY_t_fp8 + static_cast<size_t>(pad_off0) * N);
    uint8_t* st_mx_e = is_x
        ? (s_x_t_mx + static_cast<size_t>(pad_off0 >> 5) * K)
        : (s_dy_t_mx + static_cast<size_t>(pad_off0 >> 5) * N);

    const int tid = threadIdx.x;
    const int r_local = tid >> 2;          /* 0..63 */
    const int h_wr = r_local >> 5;         /* 0..1 */
    const int ml_wr = r_local & 31;        /* 0..31 */
    const int c8 = tid & 3;                /* 0..3 */
    const int kb = c8 << 3;                /* 0, 8, 16, 24 */
    const bool col_ok = (f0 + kb + 8 <= F);

    const int fl = (tid >> 3) & 31;        /* 0..31 */
    const int mg = tid & 7;                /* 0..7 */
    const int ml_grp = mg << 2;            /* 0, 4, ..., 28 */
    const int gf = f0 + fl;
    const bool gf_ok = (gf < F);

    float db_acc = 0.0f;
    const int m_stride = static_cast<int>(gridDim.y) * 64;
    for (int m0 = m_start; m0 < m_e_pad; m0 += m_stride) {
        const int gm = m0 + r_local;
        const bool gm_ok = (gm < m_e);
        float sr_sh = 0.0f;
        if ((do_dy_fp8 || do_x_fp8) && c8 == 0 && gm_ok) {
            sr_sh = ue8m0_to_f32(__ldg(s_row_mx_e + static_cast<size_t>(gm) * f_k_blks + f_tile));
        }
        if (do_dy_fp8 || do_x_fp8) {
            sr_sh = __shfl_sync(0xffffffffu, sr_sh, tid & ~3);
        }

        if (col_ok) {
            float fv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if (gm_ok) {
                if (do_dy_fp8 || do_x_fp8) {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src_fp8_base + static_cast<size_t>(gm) * F + f0 + kb));
                    fp8x8_to_f32(raw, fv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) fv[j] *= sr_sh;
                } else {
                    const int row_idx = do_gather ? __ldg(perm_tok + off0 + gm) : (off0 + gm);
                    const uint4 raw = do_gather
                        ? __ldg(reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(row_idx) * F + f0 + kb))
                        : ld_cs_u4(reinterpret_cast<const uint4*>(X_bf16 + static_cast<size_t>(row_idx) * F + f0 + kb));
                    BF16x8 v;
                    std::memcpy(&v, &raw, sizeof(v));
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f2 = __bfloat1622float2(v.p[i]);
                        fv[i * 2 + 0] = f2.x;
                        fv[i * 2 + 1] = f2.y;
                    }
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_tile[h_wr][kb + j][ml_wr] = fv[j];
        } else {
            const int row_idx = (!do_dy_fp8 && !do_x_fp8 && gm_ok)
                ? (do_gather ? __ldg(perm_tok + off0 + gm) : (off0 + gm)) : 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = 0.0f;
                if (gm_ok && f0 + kb + j < F) {
                    if (do_dy_fp8 || do_x_fp8) {
                        __nv_fp8_e4m3 q;
                        const uint8_t qb = __ldg(src_fp8_base + static_cast<size_t>(gm) * F + f0 + kb + j);
                        std::memcpy(&q, &qb, 1);
                        val = static_cast<float>(q) * sr_sh;
                    } else {
                        val = __bfloat162float(__ldg(X_bf16 + static_cast<size_t>(row_idx) * F + f0 + kb + j));
                    }
                }
                s_tile[h_wr][kb + j][ml_wr] = val;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float v0 = s_tile[h][fl][ml_grp + 0];
            const float v1 = s_tile[h][fl][ml_grp + 1];
            const float v2 = s_tile[h][fl][ml_grp + 2];
            const float v3 = s_tile[h][fl][ml_grp + 3];
            if (!is_x) db_acc += (v0 + v1) + (v2 + v3);
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            float inv = 0.0f;
            const uint8_t e8 = amax_to_ue8m0(amax, inv);
            if (gf_ok) {
                const int mb = (m0 >> 5) + h;
                if (mg == 0) st_mx_e[static_cast<size_t>(gf) * m_blks_e + mb] = e8;
                *reinterpret_cast<uint32_t*>(dst_e + static_cast<size_t>(gf) * m_e_pad + m0 + h * 32 + ml_grp) =
                    pack_e4m3x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
            }
        }
        __syncthreads();
    }

    if (!is_x && dbias_f32 && gf_ok) {
        db_acc += __shfl_xor_sync(0xffffffffu, db_acc, 1);
        db_acc += __shfl_xor_sync(0xffffffffu, db_acc, 2);
        db_acc += __shfl_xor_sync(0xffffffffu, db_acc, 4);
        if (mg == 0 && db_acc != 0.0f) {
            red_global_add_f32(&dbias_f32[static_cast<size_t>(e) * N + gf], db_acc);
        }
    }
}

template <bool FULL_NK, int CHUNK_M_TILES>
__global__ void __launch_bounds__(kDwThreads, 3) k_qv7_moe_grouped_fp8_dw_mma_splitm_mxfp8(
    const uint8_t* __restrict__ dY_t_fp8,
    const uint8_t* __restrict__ X_t_fp8,
    const uint8_t* __restrict__ s_dy_t_mx,
    const uint8_t* __restrict__ s_x_t_mx,
    const int32_t* __restrict__ expert_cnt,
    const int32_t* __restrict__ pad_off,
    float* __restrict__ dW_f32,
    int E,
    int N,
    int K
) {
    struct __align__(16) SmemDw {
        uint8_t sA[kDwStages][kDwBM * kDwBK];
        uint8_t sB[kDwStages][kDwBN * kDwBK];
    };
    __shared__ SmemDw smem;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ro_a = (tid == 1) ? 8 : 0;
    const int warp_n = warp >> 1;
    const int warp_k = warp & 1;
    const int n_tiles = FULL_NK ? (N >> 6) : ((N + kDwBM - 1) / kDwBM);
    const int k_tiles = FULL_NK ? (K >> 6) : ((K + kDwBN - 1) / kDwBN);
    const int tiles_per_exp = n_tiles * k_tiles;

    int cur_e = -1;
    int cur_base = 0;
    int cur_end = 0;
    int cur_off0 = 0;
    int cur_mep = 0;
    int cur_nm = 0;
    int cur_msplits = 0;

    for (int work_idx = blockIdx.x; ; work_idx += gridDim.x) {
        while (work_idx >= cur_end) {
            ++cur_e;
            if (cur_e >= E) break;
            cur_base = cur_end;
            const int me = __ldg(expert_cnt + cur_e);
            if (me > 0) {
                cur_off0 = __ldg(pad_off + cur_e);
                cur_mep = __ldg(pad_off + cur_e + 1) - cur_off0;
                cur_nm = cur_mep >> 6;
                cur_msplits = (CHUNK_M_TILES > 0) ? ((cur_nm + CHUNK_M_TILES - 1) / CHUNK_M_TILES) : 1;
                cur_end = cur_base + cur_msplits * tiles_per_exp;
            } else {
                cur_end = cur_base;
            }
        }
        if (cur_e >= E) break;

        const int local = work_idx - cur_base;
        const int ms = (CHUNK_M_TILES > 0) ? (local / tiles_per_exp) : 0;
        const int rem = (CHUNK_M_TILES > 0) ? (local - ms * tiles_per_exp) : local;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * kDwBM;
        const int k0 = k_tile * kDwBN;

        const int mt_start = (CHUNK_M_TILES > 0) ? (ms * CHUNK_M_TILES) : 0;
        const int mt_end = (CHUNK_M_TILES > 0) ? min(cur_nm, mt_start + CHUNK_M_TILES) : cur_nm;
        const int chunk_mt = mt_end - mt_start;
        if (chunk_mt <= 0) continue;

        const size_t row_stride = static_cast<size_t>(cur_mep);
        const int m_blks_e = cur_mep >> 5;
        const uint8_t* dYt_e = dY_t_fp8 + static_cast<size_t>(cur_off0) * N + static_cast<size_t>(n0) * cur_mep;
        const uint8_t* Xt_e  = X_t_fp8  + static_cast<size_t>(cur_off0) * K + static_cast<size_t>(k0) * cur_mep;
        const uint8_t* sA_mx_e = s_dy_t_mx + static_cast<size_t>(cur_off0 >> 5) * N;
        const uint8_t* sB_mx_e = s_x_t_mx  + static_cast<size_t>(cur_off0 >> 5) * K;
        const bool full_tile = FULL_NK || (n0 + kDwBM <= N && k0 + kDwBN <= K);
        const int n_lim = N - n0;
        const int k_lim = K - k0;

        auto issue_m_tile = [&](int mt_rel, int stage) {
            const int m0 = (mt_start + mt_rel) * kDwBK;
            if (full_tile) {
                load_rx64_swz64b<kDwBM, kDwThreads, true, true>(smem.sA[stage], dYt_e, row_stride, 0, kDwBM, m0, cur_mep);
                load_rx64_swz64b<kDwBN, kDwThreads, true, true>(smem.sB[stage], Xt_e,  row_stride, 0, kDwBN, m0, cur_mep);
            } else {
                load_rx64_swz64b<kDwBM, kDwThreads, false, true>(smem.sA[stage], dYt_e, row_stride, 0, n_lim, m0, cur_mep);
                load_rx64_swz64b<kDwBN, kDwThreads, false, true>(smem.sB[stage], Xt_e,  row_stride, 0, k_lim, m0, cur_mep);
            }
        };

        if (0 < chunk_mt) issue_m_tile(0, 0);
        cp_async_commit();
        if (1 < chunk_mt) issue_m_tile(1, 1);
        cp_async_commit();
        if (2 < chunk_mt) issue_m_tile(2, 2);
        cp_async_commit();
        cp_async_wait<2>();
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int n16 = 0; n16 < 2; ++n16) {
            #pragma unroll
            for (int k8 = 0; k8 < 4; ++k8) {
                acc[n16][k8][0] = 0.0f; acc[n16][k8][1] = 0.0f;
                acc[n16][k8][2] = 0.0f; acc[n16][k8][3] = 0.0f;
            }
        }

        const int nr0_s = n0 + warp_n * 32 + gid + ro_a;
        const int nr1_s = nr0_s + 16;
        const bool sa0_ok = (tid < 2) && (FULL_NK || nr0_s < N);
        const bool sa1_ok = (tid < 2) && (FULL_NK || nr1_s < N);
        const int kr_base = k0 + warp_k * 32 + gid;

        int cur_stage = 0;
        for (int mt_rel = 0; mt_rel < chunk_mt; ++mt_rel) {
            const int nxt_stage = (cur_stage + 3) & 3;
            if (mt_rel + 3 < chunk_mt) issue_m_tile(mt_rel + 3, nxt_stage);
            cp_async_commit();

            const uint8_t* sA_cur = smem.sA[cur_stage];
            const uint8_t* sB_cur = smem.sB[cur_stage];

            #pragma unroll 1
            for (int ms2 = 0; ms2 < 2; ++ms2) {
                const int mb = (mt_start + mt_rel) * 2 + ms2;
                const uint32_t sa0 = sa0_ok ? static_cast<uint32_t>(__ldg(sA_mx_e + static_cast<size_t>(nr0_s) * m_blks_e + mb)) : 127u;
                const uint32_t sa1 = sa1_ok ? static_cast<uint32_t>(__ldg(sA_mx_e + static_cast<size_t>(nr1_s) * m_blks_e + mb)) : 127u;
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    ldmatrix_a_16x32_swz64b(a_reg[n16], sA_cur, warp_n * 32 + n16 * 16, ms2 * 2);
                }
                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x32_swz64b(b0, b1, sB_cur, warp_k * 32 + k16 * 16, ms2 * 2);
                    const int kr0 = kr_base + k16 * 16;
                    const int kr1 = kr0 + 8;
                    const uint32_t sb0 = (tid == 0 && (FULL_NK || kr0 < K))
                        ? static_cast<uint32_t>(__ldg(sB_mx_e + static_cast<size_t>(kr0) * m_blks_e + mb)) : 127u;
                    const uint32_t sb1 = (tid == 0 && (FULL_NK || kr1 < K))
                        ? static_cast<uint32_t>(__ldg(sB_mx_e + static_cast<size_t>(kr1) * m_blks_e + mb)) : 127u;
                    mma_m16n8k32_mxfp8(acc[0][k16 * 2 + 0], a_reg[0], b0, sa0, sb0);
                    mma_m16n8k32_mxfp8(acc[0][k16 * 2 + 1], a_reg[0], b1, sa0, sb1);
                    mma_m16n8k32_mxfp8(acc[1][k16 * 2 + 0], a_reg[1], b0, sa1, sb0);
                    mma_m16n8k32_mxfp8(acc[1][k16 * 2 + 1], a_reg[1], b1, sa1, sb1);
                }
            }
            cp_async_wait<2>();
            __syncthreads();
            cur_stage = (cur_stage + 1) & 3;
        }
        cp_async_wait<0>();
        __syncthreads();

        const int r_base = warp_n * 32 + gid;
        float* dW_e = dW_f32 + static_cast<size_t>(cur_e) * static_cast<size_t>(N) * K;
        const bool is_single = (CHUNK_M_TILES == 0) || (cur_msplits == 1);

        #pragma unroll
        for (int k8 = 0; k8 < 4; ++k8) {
            const int g_k = k0 + warp_k * 32 + (k8 << 3) + tid * 2;
            if (!full_tile && g_k + 1 >= K) continue;
            #pragma unroll
            for (int n16 = 0; n16 < 2; ++n16) {
                const int g_n0 = n0 + r_base + n16 * 16;
                const int g_n1 = g_n0 + 8;
                if (full_tile || g_n0 < N) {
                    float* p0 = dW_e + static_cast<size_t>(g_n0) * K + g_k;
                    const float v0x = acc[n16][k8][0];
                    const float v0y = acc[n16][k8][1];
                    if (is_single) {
                        float2 old0 = *reinterpret_cast<float2*>(p0);
                        old0.x += v0x; old0.y += v0y;
                        *reinterpret_cast<float2*>(p0) = old0;
                    } else if (v0x != 0.0f || v0y != 0.0f) {
                        red_global_add_f32x2_moe(p0, v0x, v0y);
                    }
                }
                if (full_tile || g_n1 < N) {
                    float* p1 = dW_e + static_cast<size_t>(g_n1) * K + g_k;
                    const float v1x = acc[n16][k8][2];
                    const float v1y = acc[n16][k8][3];
                    if (is_single) {
                        float2 old1 = *reinterpret_cast<float2*>(p1);
                        old1.x += v1x; old1.y += v1y;
                        *reinterpret_cast<float2*>(p1) = old1;
                    } else if (v1x != 0.0f || v1y != 0.0f) {
                        red_global_add_f32x2_moe(p1, v1x, v1y);
                    }
                }
            }
        }
        __syncthreads();
    }
}

} /* namespace qv7_moe */

#endif /* QUARTZ_V7_MOE_FP8_CUH */
