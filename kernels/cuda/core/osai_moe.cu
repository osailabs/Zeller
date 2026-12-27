#include "osai_moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ===========================================================================
 * Constants & Lock-Free Device Property Cache
 * =========================================================================== */

constexpr int kMaxExperts = 128;
constexpr int kMaxTopK    = 8;
constexpr int kMaxDevCache = 64;

constexpr int kGemmBM = 128;
constexpr int kGemmBN = 128;
constexpr int kGemmBK = 32;
constexpr int kGemmStages = 3;
constexpr int kGemmThreads = 256; /* 8 warps: 4 (M) x 2 (N), each warp 32x64 */
constexpr int kGemmSmemBytes =
    kGemmStages * (kGemmBM * kGemmBK + kGemmBN * kGemmBK) * 2; /* 49,152 B exact */

static_assert(kGemmSmemBytes == 49152, "Grouped GEMM static smem must be 48 KB");
static_assert(kGemmSmemBytes >= kGemmBM * kGemmBN * 2,
              "48 KB smem must accommodate 32 KB [128,128] BF16 epilogue buffer");

std::atomic<int> g_dev_sm_count[kMaxDevCache];

static inline int get_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 48;
    }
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
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
        return sm;
    }
    return 48;
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

static inline bool safe_mul_add(size_t& acc, size_t a, size_t b, size_t elem_bytes) {
    if (b != 0u && a > (SIZE_MAX / b)) return false;
    size_t prod = a * b;
    if (elem_bytes != 0u && prod > (SIZE_MAX / elem_bytes)) return false;
    size_t aligned = align_up_256(prod * elem_bytes);
    if (aligned < prod * elem_bytes) return false;
    if (acc > SIZE_MAX - aligned) return false;
    acc += aligned;
    return true;
}

static inline cudaStream_t as_stream(void* ctx_stream) {
    return static_cast<cudaStream_t>(ctx_stream);
}

static inline int check_launch() {
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* ===========================================================================
 * Low-Level PTX & Vector Helpers (sm_80+ / sm_90a / sm_120a)
 * =========================================================================== */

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
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(saddr), "l"(gmem_ptr)
    );
#else
    (void)smem_ptr; (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cp_async_16b_zero(void* smem_ptr, const void* gmem_ptr, int valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = smem_u32addr(smem_ptr);
    const int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_ptr), "r"(src_size)
    );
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
    /* PTX cvt.rn.bf16x2.f32 d, a, b packs a -> bits[31:16], b -> bits[15:0]. */
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
#else
    __nv_bfloat162 p = __float22bfloat162_rn(make_float2(lo, hi));
    uint32_t out;
    std::memcpy(&out, &p, sizeof(out));
    return out;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
#else
    (void)d; (void)a; (void)b;
#endif
}

/* XOR swizzle for 32-BF16 (64 B = 4 chunks = 16 banks) row stride:
 *   c8_swz = c8 ^ ((r >> 1) & 3)
 * Rows 0,2,4,6 map to distinct chunks across banks 0..15;
 * Rows 1,3,5,7 map to distinct chunks across banks 16..31.
 * Zero bank conflicts on cp.async writes and ldmatrix reads.
 */
__device__ __forceinline__ void ldmatrix_a_16x16_swz32(
    uint32_t (&a)[4],
    const __nv_bfloat16* smem_base,
    int row0,
    int col0_8
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane = threadIdx.x & 31;
    const int r = row0 + (lane & 15);
    const int c8 = (col0_8 + (lane >> 4)) ^ ((r >> 1) & 3);
    const uint32_t addr = smem_u32addr(smem_base + r * 32 + (c8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr)
    );
#else
    (void)a; (void)smem_base; (void)row0; (void)col0_8;
#endif
}

__device__ __forceinline__ void ldmatrix_b_nt_16x16_swz32(
    uint32_t (&b0)[2],
    uint32_t (&b1)[2],
    const __nv_bfloat16* smem_base,
    int n_row0,
    int k_col0_8
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane = threadIdx.x & 31;
    const int n = n_row0 + (lane & 7) + ((lane >> 4) << 3);
    const int k8 = (k_col0_8 + ((lane >> 3) & 1)) ^ ((n >> 1) & 3);
    const uint32_t addr = smem_u32addr(smem_base + n * 32 + (k8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
#else
    (void)b0; (void)b1; (void)smem_base; (void)n_row0; (void)k_col0_8;
#endif
}

/* XOR swizzle for 128-BF16 (256 B = 16 chunks) row stride:
 *   c8_swz = c8 ^ (r & 7)
 * Zero bank conflicts on cp.async writes, ldmatrix[.trans] reads, and epilogue.
 */
__device__ __forceinline__ void ldmatrix_a_trans_16x16_swz128(
    uint32_t (&a)[4],
    const __nv_bfloat16* smem_base,
    int k_row0,
    int m_col0_8
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane = threadIdx.x & 31;
    const int k = k_row0 + (lane & 7) + ((lane >> 4) << 3);
    const int m8 = (m_col0_8 + ((lane >> 3) & 1)) ^ (k & 7);
    const uint32_t addr = smem_u32addr(smem_base + k * 128 + (m8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr)
    );
#else
    (void)a; (void)smem_base; (void)k_row0; (void)m_col0_8;
#endif
}

__device__ __forceinline__ void ldmatrix_b_trans_16x16_swz128(
    uint32_t (&b0)[2],
    uint32_t (&b1)[2],
    const __nv_bfloat16* smem_base,
    int k_row0,
    int n_col0_8
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane = threadIdx.x & 31;
    const int k = k_row0 + (lane & 15);
    const int n8 = (n_col0_8 + (lane >> 4)) ^ (k & 7);
    const uint32_t addr = smem_u32addr(smem_base + k * 128 + (n8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
#else
    (void)b0; (void)b1; (void)smem_base; (void)k_row0; (void)n_col0_8;
#endif
}

/* Async tile loader: [128 rows, 32 cols] into swz32 shared memory.
 * 128 * (32 / 8) = 512 16-byte chunks -> 2 chunks/thread for 256 threads.
 */
template <bool FULL_ROW, bool FULL_COL>
__device__ __forceinline__ void load_128x32_swz32(
    __nv_bfloat16* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    constexpr int VEC_PER_ROW = 4; /* 32 / 8 */
    constexpr int TOTAL_VEC   = 128 * VEC_PER_ROW;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kGemmThreads) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int c8_swz = c8 ^ ((r >> 1) & 3);
        __nv_bfloat16* dst = smem_dst + r * 32 + (c8_swz << 3);
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if constexpr (FULL_ROW && FULL_COL) {
            cp_async_16b(dst, src_base + static_cast<size_t>(g_r) * row_stride + g_c);
        } else {
            const int r_ok = FULL_ROW ? 1 : (g_r < row_lim);
            const int c_ok = FULL_COL ? 1 : (g_c + 8 <= col_lim);
            const int valid = r_ok & c_ok;
            const void* gptr = valid
                ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + g_c)
                : static_cast<const void*>(src_base);
            cp_async_16b_zero(dst, gptr, valid);
        }
    }
}

/* Async tile loader: [32 rows, 128 cols] into swz128 shared memory.
 * 32 * (128 / 8) = 512 16-byte chunks -> 2 chunks/thread for 256 threads.
 */
template <bool FULL_ROW, bool FULL_COL>
__device__ __forceinline__ void load_32x128_swz128(
    __nv_bfloat16* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    constexpr int VEC_PER_ROW = 16; /* 128 / 8 */
    constexpr int TOTAL_VEC   = 32 * VEC_PER_ROW;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kGemmThreads) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int c8_swz = c8 ^ (r & 7);
        __nv_bfloat16* dst = smem_dst + r * 128 + (c8_swz << 3);
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if constexpr (FULL_ROW && FULL_COL) {
            cp_async_16b(dst, src_base + static_cast<size_t>(g_r) * row_stride + g_c);
        } else {
            const int r_ok = FULL_ROW ? 1 : (g_r < row_lim);
            const int c_ok = FULL_COL ? 1 : (g_c + 8 <= col_lim);
            const int valid = r_ok & c_ok;
            const void* gptr = valid
                ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + g_c)
                : static_cast<const void*>(src_base);
            cp_async_16b_zero(dst, gptr, valid);
        }
    }
}

/* Epilogue helper: stage 128x128 accumulators through XOR-swizzled smem (32 KB)
 * for zero-bank-conflict warp writes and 100%-coalesced 128-bit uint4 stores.
 *   Warp layout: 4 (M) x 2 (N); each warp owns [32, 64] = 2 m16 x 8 n8.
 */
template <bool FULL_MN, bool HAS_BETA>
__device__ __forceinline__ void epilogue_store_128x128(
    __nv_bfloat16* __restrict__ sC,
    const float (&acc)[2][8][4],
    __nv_bfloat16* __restrict__ dst_base,
    size_t dst_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim,
    float beta
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int warp_m = warp >> 1; /* 0..3 -> 32 rows */
    const int warp_n = warp & 1;  /* 0..1 -> 64 cols (8 chunks of 8 BF16) */

    #pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        const int r0 = warp_m * 32 + m16 * 16 + gid;
        const int r1 = r0 + 8;
        const int r0_swz = r0 & 7; /* == r1_swz because r1 = r0 + 8 */
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int c8 = warp_n * 8 + n8;
            const int c8_swz = c8 ^ r0_swz;
            *reinterpret_cast<uint32_t*>(sC + r0 * 128 + (c8_swz << 3) + tid * 2) =
                pack_bf16x2(acc[m16][n8][0], acc[m16][n8][1]);
            *reinterpret_cast<uint32_t*>(sC + r1 * 128 + (c8_swz << 3) + tid * 2) =
                pack_bf16x2(acc[m16][n8][2], acc[m16][n8][3]);
        }
    }
    __syncthreads();

    constexpr int TOTAL_VEC = 128 * 16; /* 16 uint4s per row = 2048 chunks */
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kGemmThreads) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if (!FULL_MN && (g_r >= row_lim || g_c + 8 > col_lim)) continue;
        const int c8_swz = c8 ^ (r & 7);
        uint4 v = *reinterpret_cast<const uint4*>(sC + r * 128 + (c8_swz << 3));
        __nv_bfloat16* gptr = dst_base + static_cast<size_t>(g_r) * dst_stride + g_c;
        if constexpr (HAS_BETA) {
            uint4 old_raw = *reinterpret_cast<const uint4*>(gptr);
            BF16x8 nv, ov;
            std::memcpy(&nv, &v, sizeof(nv));
            std::memcpy(&ov, &old_raw, sizeof(ov));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 nf = __bfloat1622float2(nv.p[i]);
                float2 of = __bfloat1622float2(ov.p[i]);
                nv.p[i] = __float22bfloat162_rn(
                    make_float2(fmaf(beta, of.x, nf.x), fmaf(beta, of.y, nf.y)));
            }
            std::memcpy(&v, &nv, sizeof(v));
        }
        *reinterpret_cast<uint4*>(gptr) = v;
    }
}

/* Direct beta-only epilogue for m_e == 0 in bwd_dw (avoids K-loop & smem). */
template <bool FULL_MN>
__device__ __forceinline__ void epilogue_empty_expert_dw(
    __nv_bfloat16* __restrict__ dst_base,
    size_t dst_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim,
    float beta
) {
    if (beta == 1.0f) return;
    constexpr int TOTAL_VEC = 128 * 16;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if (beta == 0.0f) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kGemmThreads) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int g_r = row0 + r;
            const int g_c = col0 + (c8 << 3);
            if (!FULL_MN && (g_r >= row_lim || g_c + 8 > col_lim)) continue;
            *reinterpret_cast<uint4*>(dst_base + static_cast<size_t>(g_r) * dst_stride + g_c) = zero4;
        }
    } else {
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kGemmThreads) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int g_r = row0 + r;
            const int g_c = col0 + (c8 << 3);
            if (!FULL_MN && (g_r >= row_lim || g_c + 8 > col_lim)) continue;
            __nv_bfloat16* gptr = dst_base + static_cast<size_t>(g_r) * dst_stride + g_c;
            BF16x8 ov = load_bf16x8(gptr);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 of = __bfloat1622float2(ov.p[i]);
                ov.p[i] = __float22bfloat162_rn(make_float2(beta * of.x, beta * of.y));
            }
            store_bf16x8(gptr, ov);
        }
    }
}

/* ===========================================================================
 * 1. Dynamic Aux-Loss-Free Top-K Router & Token Permutation Kernels
 * =========================================================================== */

__global__ void k_moe_zero_i32(int32_t* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0;
}

template <int ITEMS_PER_LANE, bool USE_SIGMOID>
__global__ void k_moe_router_topk_and_count(
    const __nv_bfloat16* __restrict__ router_logits,
    const float* __restrict__ expert_bias,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ expert_counts,
    int BT,
    int E,
    int top_k,
    float route_scale
) {
    __shared__ int32_t smem_counts[kMaxExperts];
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        smem_counts[e] = 0;
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    for (int t = global_warp; t < BT; t += total_warps) {
        const __nv_bfloat16* row = router_logits + static_cast<size_t>(t) * E;
        float z[ITEMS_PER_LANE];
        float p[ITEMS_PER_LANE];
        float s[ITEMS_PER_LANE];

        float local_max = -INFINITY;
        #pragma unroll
        for (int i = 0; i < ITEMS_PER_LANE; ++i) {
            int e = lane + (i << 5);
            if (e < E) {
                z[i] = __bfloat162float(__ldg(row + e));
                local_max = fmaxf(local_max, z[i]);
            } else {
                z[i] = -INFINITY;
            }
        }

        if constexpr (USE_SIGMOID) {
            #pragma unroll
            for (int i = 0; i < ITEMS_PER_LANE; ++i) {
                int e = lane + (i << 5);
                if (e < E) {
                    float prob = 1.0f / (1.0f + expf(-z[i]));
                    p[i] = prob;
                    float b = (expert_bias != nullptr) ? __ldg(expert_bias + e) : 0.0f;
                    s[i] = prob + b;
                } else {
                    p[i] = 0.0f;
                    s[i] = -INFINITY;
                }
            }
        } else {
            float max_z = warp_reduce_max(local_max);
            float local_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < ITEMS_PER_LANE; ++i) {
                int e = lane + (i << 5);
                if (e < E) {
                    float ev = expf(z[i] - max_z);
                    p[i] = ev;
                    local_sum += ev;
                } else {
                    p[i] = 0.0f;
                }
            }
            float inv_sum = 1.0f / fmaxf(warp_reduce_sum(local_sum), 1e-20f);
            #pragma unroll
            for (int i = 0; i < ITEMS_PER_LANE; ++i) {
                int e = lane + (i << 5);
                if (e < E) {
                    p[i] *= inv_sum;
                    float b = (expert_bias != nullptr) ? __ldg(expert_bias + e) : 0.0f;
                    s[i] = p[i] + b;
                } else {
                    s[i] = -INFINITY;
                }
            }
        }

        bool used[ITEMS_PER_LANE];
        #pragma unroll
        for (int i = 0; i < ITEMS_PER_LANE; ++i) {
            used[i] = false;
        }

        /* Lanes 0..top_k-1 collect selected expert IDs and score/logit payload. */
        int   my_win_e = 0;
        float my_win_val = USE_SIGMOID ? 0.0f : -INFINITY;

        for (int k = 0; k < top_k; ++k) {
            float best_s = -INFINITY;
            int   best_e = 0x7fffffff;
            float best_val = USE_SIGMOID ? 0.0f : -INFINITY;
            #pragma unroll
            for (int i = 0; i < ITEMS_PER_LANE; ++i) {
                int e = lane + (i << 5);
                if (e < E && !used[i]) {
                    if ((s[i] > best_s) || (s[i] == best_s && e < best_e) || (best_e == 0x7fffffff)) {
                        best_s = s[i];
                        best_e = e;
                        best_val = USE_SIGMOID ? p[i] : z[i];
                    }
                }
            }

            float red_s = best_s;
            int   red_e = best_e;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float os = __shfl_xor_sync(0xffffffffu, red_s, off);
                int   oe = __shfl_xor_sync(0xffffffffu, red_e, off);
                bool take_other = (oe != 0x7fffffff) &&
                    ((red_e == 0x7fffffff) || (os > red_s) || (os == red_s && oe < red_e));
                if (take_other) {
                    red_s = os;
                    red_e = oe;
                }
            }

            int has_match = (best_e == red_e) ? 1 : 0;
            unsigned match_mask = __ballot_sync(0xffffffffu, has_match);
            int src_lane = __ffs(match_mask) - 1;
            float win_val = __shfl_sync(0xffffffffu, best_val, src_lane);

            if (has_match) {
                #pragma unroll
                for (int i = 0; i < ITEMS_PER_LANE; ++i) {
                    if (lane + (i << 5) == red_e) {
                        used[i] = true;
                        s[i] = -INFINITY;
                    }
                }
            }
            if (lane == k) {
                my_win_e = red_e;
                my_win_val = win_val;
            }
        }

        if constexpr (USE_SIGMOID) {
            float p_sel = (lane < top_k) ? my_win_val : 0.0f;
            float sum_p = warp_reduce_sum(p_sel);
            float w = (p_sel / (sum_p + 1e-20f)) * route_scale;
            if (lane < top_k) {
                size_t out_idx = static_cast<size_t>(t) * top_k + lane;
                topk_idx[out_idx] = my_win_e;
                topk_weights[out_idx] = w;
                atomicAdd(&smem_counts[my_win_e], 1);
            }
        } else {
            /* Exact equivalence to softmax-then-renorm over top-K without FP32 underflow. */
            float z_sel = (lane < top_k) ? my_win_val : -INFINITY;
            float max_z_sel = warp_reduce_max(z_sel);
            float e_sel = (lane < top_k) ? expf(z_sel - max_z_sel) : 0.0f;
            float sum_e = warp_reduce_sum(e_sel);
            float w = (e_sel / (sum_e + 1e-20f)) * route_scale;
            if (lane < top_k) {
                size_t out_idx = static_cast<size_t>(t) * top_k + lane;
                topk_idx[out_idx] = my_win_e;
                topk_weights[out_idx] = w;
                atomicAdd(&smem_counts[my_win_e], 1);
            }
        }
    }

    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int32_t c = smem_counts[e];
        if (c > 0) {
            atomicAdd(&expert_counts[e], c);
        }
    }
}

/* Single-block exclusive prefix sum for E <= 128; resets expert_counts to 0
 * so the subsequent permutation kernel can reserve per-CTA slices and restore
 * expert_counts identically to the exact per-expert counts.
 */
__global__ void k_moe_prefix_sum_and_reset(
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int E
) {
    __shared__ int32_t smem_vals[kMaxExperts];
    const int tid = threadIdx.x;
    if (tid < E) {
        smem_vals[tid] = expert_counts[tid];
        expert_counts[tid] = 0;
    } else if (tid < kMaxExperts) {
        smem_vals[tid] = 0;
    }
    __syncthreads();

    /* Blelloch/Hillis-Steele inclusive scan inside 128 threads (4 warps) */
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t warp_sums[4];

    int32_t v = smem_vals[tid];
    int32_t orig = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) warp_sums[warp] = v;
    __syncthreads();

    if (warp == 0) {
        int32_t ws = (lane < 4) ? warp_sums[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            int32_t n = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += n;
        }
        if (lane < 4) warp_sums[lane] = ws;
    }
    __syncthreads();

    int32_t prefix_before_warp = (warp > 0) ? warp_sums[warp - 1] : 0;
    int32_t incl = v + prefix_before_warp;
    if (tid < E) {
        expert_offsets[tid] = incl - orig;
    }
    if (tid == E - 1) {
        expert_offsets[E] = incl;
    }
}

/* Per-CTA aggregated slot assignment (at most 1 global atomic per expert per CTA,
 * safe even under 100% routing collapse to a single expert; restores expert_counts!).
 */
__global__ void k_moe_build_perm(
    const int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ perm_tok,
    int32_t* __restrict__ perm_slot_of_tk,
    int total_tk,
    int E,
    int top_k
) {
    __shared__ int32_t smem_cnt[kMaxExperts];
    __shared__ int32_t smem_base[kMaxExperts];

    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        smem_cnt[e] = 0;
    }
    __syncthreads();

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t e = -1;
    int32_t local_pos = 0;
    if (idx < total_tk) {
        e = topk_idx[idx];
        local_pos = atomicAdd(&smem_cnt[e], 1);
    }
    __syncthreads();

    for (int ex = threadIdx.x; ex < E; ex += blockDim.x) {
        int32_t c = smem_cnt[ex];
        if (c > 0) {
            smem_base[ex] = expert_offsets[ex] + atomicAdd(&expert_counts[ex], c);
        }
    }
    __syncthreads();

    if (idx < total_tk) {
        int32_t slot = smem_base[e] + local_pos;
        perm_tok[slot] = idx / top_k;
        perm_slot_of_tk[idx] = slot;
    }
}

/* ===========================================================================
 * 2. Gather / Scatter-Combine / Router Backward / Gather Backward Kernels
 * =========================================================================== */

__global__ void k_moe_gather_vec8(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ perm_tok,
    __nv_bfloat16* __restrict__ X_perm,
    int total_rows,
    int D8
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x * warps_per_block + warp_in_block;
    if (slot >= total_rows) return;

    const int32_t tok = __ldg(perm_tok + slot);
    const uint4* src = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(tok) * D8;
    uint4* dst = reinterpret_cast<uint4*>(X_perm) + static_cast<size_t>(slot) * D8;
    for (int d8 = lane; d8 < D8; d8 += 32) {
        dst[d8] = __ldg(src + d8);
    }
}

__global__ void k_moe_gather_scalar(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ perm_tok,
    __nv_bfloat16* __restrict__ X_perm,
    int total_rows,
    int D
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x * warps_per_block + warp_in_block;
    if (slot >= total_rows) return;

    const int32_t tok = __ldg(perm_tok + slot);
    const __nv_bfloat16* src = X + static_cast<size_t>(tok) * D;
    __nv_bfloat16* dst = X_perm + static_cast<size_t>(slot) * D;
    for (int d = lane; d < D; d += 32) {
        dst[d] = __ldg(src + d);
    }
}

__global__ void k_moe_scatter_combine_fwd_vec8(
    const __nv_bfloat16* __restrict__ Y_perm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ Y,
    int BT,
    int D8,
    int top_k
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= BT) return;

    float w_k[kMaxTopK];
    int32_t s_k[kMaxTopK];
    const float my_w = (lane < top_k) ? __ldg(topk_weights + static_cast<size_t>(t) * top_k + lane) : 0.0f;
    const int32_t my_s = (lane < top_k) ? __ldg(perm_slot_of_tk + static_cast<size_t>(t) * top_k + lane) : 0;
    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < top_k) {
            w_k[k] = __shfl_sync(0xffffffffu, my_w, k);
            s_k[k] = __shfl_sync(0xffffffffu, my_s, k);
        }
    }

    const uint4* y_perm_v = reinterpret_cast<const uint4*>(Y_perm);
    uint4* y_out_v = reinterpret_cast<uint4*>(Y) + static_cast<size_t>(t) * D8;

    for (int d8 = lane; d8 < D8; d8 += 32) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < top_k; ++k) {
            uint4 raw = __ldg(y_perm_v + static_cast<size_t>(s_k[k]) * D8 + d8);
            BF16x8 v;
            std::memcpy(&v, &raw, sizeof(v));
            const float wk = w_k[k];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(v.p[i]);
                acc[i * 2 + 0] = fmaf(wk, f.x, acc[i * 2 + 0]);
                acc[i * 2 + 1] = fmaf(wk, f.y, acc[i * 2 + 1]);
            }
        }
        BF16x8 out_v;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_v.p[i] = __float22bfloat162_rn(make_float2(acc[i * 2 + 0], acc[i * 2 + 1]));
        }
        uint4 out_raw;
        std::memcpy(&out_raw, &out_v, sizeof(out_raw));
        y_out_v[d8] = out_raw;
    }
}

__global__ void k_moe_scatter_combine_fwd_scalar(
    const __nv_bfloat16* __restrict__ Y_perm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ Y,
    int BT,
    int D,
    int top_k
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= BT) return;

    float w_k[kMaxTopK];
    int32_t s_k[kMaxTopK];
    const float my_w = (lane < top_k) ? __ldg(topk_weights + static_cast<size_t>(t) * top_k + lane) : 0.0f;
    const int32_t my_s = (lane < top_k) ? __ldg(perm_slot_of_tk + static_cast<size_t>(t) * top_k + lane) : 0;
    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < top_k) {
            w_k[k] = __shfl_sync(0xffffffffu, my_w, k);
            s_k[k] = __shfl_sync(0xffffffffu, my_s, k);
        }
    }

    __nv_bfloat16* y_out = Y + static_cast<size_t>(t) * D;
    for (int d = lane; d < D; d += 32) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc = fmaf(w_k[k], __bfloat162float(__ldg(Y_perm + static_cast<size_t>(s_k[k]) * D + d)), acc);
        }
        y_out[d] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_moe_scatter_combine_bwd_vec8(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ Y_perm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ dY_perm,
    float* __restrict__ d_topk_weights,
    int BT,
    int D8,
    int top_k
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= BT) return;

    float w_k[kMaxTopK];
    int32_t s_k[kMaxTopK];
    float dot_k[kMaxTopK];
    const float my_w = (lane < top_k) ? __ldg(topk_weights + static_cast<size_t>(t) * top_k + lane) : 0.0f;
    const int32_t my_s = (lane < top_k) ? __ldg(perm_slot_of_tk + static_cast<size_t>(t) * top_k + lane) : 0;
    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        dot_k[k] = 0.0f;
        if (k < top_k) {
            w_k[k] = __shfl_sync(0xffffffffu, my_w, k);
            s_k[k] = __shfl_sync(0xffffffffu, my_s, k);
        } else {
            w_k[k] = 0.0f;
            s_k[k] = 0;
        }
    }

    const uint4* dy_row = reinterpret_cast<const uint4*>(dY) + static_cast<size_t>(t) * D8;
    const uint4* y_perm_v = reinterpret_cast<const uint4*>(Y_perm);
    uint4* dy_perm_v = reinterpret_cast<uint4*>(dY_perm);

    for (int d8 = lane; d8 < D8; d8 += 32) {
        uint4 dy_raw = __ldg(dy_row + d8);
        BF16x8 dy8;
        std::memcpy(&dy8, &dy_raw, sizeof(dy8));
        float2 dyf[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dyf[i] = __bfloat1622float2(dy8.p[i]);
        }

        #pragma unroll
        for (int k = 0; k < kMaxTopK; ++k) {
            if (k < top_k) {
                const size_t idx = static_cast<size_t>(s_k[k]) * D8 + d8;
                const float wk = w_k[k];
                uint4 yp_raw = __ldg(y_perm_v + idx);
                BF16x8 yp8, dyp8;
                std::memcpy(&yp8, &yp_raw, sizeof(yp8));
                float acc = dot_k[k];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 yf = __bfloat1622float2(yp8.p[i]);
                    acc = fmaf(dyf[i].x, yf.x, acc);
                    acc = fmaf(dyf[i].y, yf.y, acc);
                    dyp8.p[i] = __float22bfloat162_rn(make_float2(wk * dyf[i].x, wk * dyf[i].y));
                }
                dot_k[k] = acc;
                uint4 dyp_raw;
                std::memcpy(&dyp_raw, &dyp8, sizeof(dyp_raw));
                dy_perm_v[idx] = dyp_raw;
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < top_k) {
            float sum = warp_reduce_sum(dot_k[k]);
            if (lane == 0) {
                d_topk_weights[static_cast<size_t>(t) * top_k + k] = sum;
            }
        }
    }
}

__global__ void k_moe_scatter_combine_bwd_scalar(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ Y_perm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ dY_perm,
    float* __restrict__ d_topk_weights,
    int BT,
    int D,
    int top_k
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= BT) return;

    float w_k[kMaxTopK];
    int32_t s_k[kMaxTopK];
    float dot_k[kMaxTopK];
    const float my_w = (lane < top_k) ? __ldg(topk_weights + static_cast<size_t>(t) * top_k + lane) : 0.0f;
    const int32_t my_s = (lane < top_k) ? __ldg(perm_slot_of_tk + static_cast<size_t>(t) * top_k + lane) : 0;
    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        dot_k[k] = 0.0f;
        if (k < top_k) {
            w_k[k] = __shfl_sync(0xffffffffu, my_w, k);
            s_k[k] = __shfl_sync(0xffffffffu, my_s, k);
        } else {
            w_k[k] = 0.0f;
            s_k[k] = 0;
        }
    }

    const __nv_bfloat16* dy_row = dY + static_cast<size_t>(t) * D;
    for (int d = lane; d < D; d += 32) {
        float dyf = __bfloat162float(__ldg(dy_row + d));
        #pragma unroll
        for (int k = 0; k < kMaxTopK; ++k) {
            if (k < top_k) {
                size_t idx = static_cast<size_t>(s_k[k]) * D + d;
                float yf = __bfloat162float(__ldg(Y_perm + idx));
                dot_k[k] = fmaf(dyf, yf, dot_k[k]);
                dY_perm[idx] = __float2bfloat16_rn(w_k[k] * dyf);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < top_k) {
            float sum = warp_reduce_sum(dot_k[k]);
            if (lane == 0) {
                d_topk_weights[static_cast<size_t>(t) * top_k + k] = sum;
            }
        }
    }
}

template <bool USE_SIGMOID>
__global__ void k_moe_router_bwd(
    const __nv_bfloat16* __restrict__ router_logits,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ d_topk_weights,
    __nv_bfloat16* __restrict__ d_router_logits,
    int BT,
    int E,
    int top_k,
    float route_scale
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= BT) return;

    const __nv_bfloat16* logits_row = router_logits + static_cast<size_t>(t) * E;
    __nv_bfloat16* dlogits_row = d_router_logits + static_cast<size_t>(t) * E;

    const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);
    for (int e = lane; e < E; e += 32) {
        dlogits_row[e] = zero_bf16;
    }

    int32_t idx_k = 0;
    float   z_k   = -INFINITY;
    float   g_k   = 0.0f;
    if (lane < top_k) {
        size_t tk_idx = static_cast<size_t>(t) * top_k + lane;
        idx_k = __ldg(topk_idx + tk_idx);
        z_k   = __bfloat162float(__ldg(logits_row + idx_k));
        g_k   = __ldg(d_topk_weights + tk_idx);
    }

    float dz_k = 0.0f;
    if constexpr (USE_SIGMOID) {
        float p_k = (lane < top_k) ? (1.0f / (1.0f + expf(-z_k))) : 0.0f;
        float sum_p = warp_reduce_sum(p_k);
        float inv_denom = 1.0f / (sum_p + 1e-20f);
        float p_norm = p_k * inv_denom;
        float dot_pg = warp_reduce_sum(p_norm * g_k);
        dz_k = route_scale * inv_denom * (g_k - dot_pg) * p_k * (1.0f - p_k);
    } else {
        float max_z = warp_reduce_max(z_k);
        float e_k = (lane < top_k) ? expf(z_k - max_z) : 0.0f;
        float sum_e = warp_reduce_sum(e_k);
        float p_norm = e_k / (sum_e + 1e-20f);
        float dot_pg = warp_reduce_sum(p_norm * g_k);
        dz_k = route_scale * p_norm * (g_k - dot_pg);
    }

    __syncwarp();
    if (lane < top_k) {
        dlogits_row[idx_k] = __float2bfloat16_rn(dz_k);
    }
}

__global__ void k_moe_gather_bwd_vec8(
    const __nv_bfloat16* __restrict__ dX_perm,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ dX,
    int BT,
    int D8,
    int top_k
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= BT) return;

    int32_t s_k[kMaxTopK];
    const int32_t my_s = (lane < top_k) ? __ldg(perm_slot_of_tk + static_cast<size_t>(t) * top_k + lane) : 0;
    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < top_k) s_k[k] = __shfl_sync(0xffffffffu, my_s, k);
    }

    const uint4* dxp_v = reinterpret_cast<const uint4*>(dX_perm);
    uint4* dx_out_v = reinterpret_cast<uint4*>(dX) + static_cast<size_t>(t) * D8;

    for (int d8 = lane; d8 < D8; d8 += 32) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < top_k; ++k) {
            uint4 raw = __ldg(dxp_v + static_cast<size_t>(s_k[k]) * D8 + d8);
            BF16x8 v;
            std::memcpy(&v, &raw, sizeof(v));
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(v.p[i]);
                acc[i * 2 + 0] += f.x;
                acc[i * 2 + 1] += f.y;
            }
        }
        BF16x8 out_v;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_v.p[i] = __float22bfloat162_rn(make_float2(acc[i * 2 + 0], acc[i * 2 + 1]));
        }
        uint4 out_raw;
        std::memcpy(&out_raw, &out_v, sizeof(out_raw));
        dx_out_v[d8] = out_raw;
    }
}

__global__ void k_moe_gather_bwd_scalar(
    const __nv_bfloat16* __restrict__ dX_perm,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ dX,
    int BT,
    int D,
    int top_k
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= BT) return;

    int32_t s_k[kMaxTopK];
    const int32_t my_s = (lane < top_k) ? __ldg(perm_slot_of_tk + static_cast<size_t>(t) * top_k + lane) : 0;
    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < top_k) s_k[k] = __shfl_sync(0xffffffffu, my_s, k);
    }

    __nv_bfloat16* dx_out = dX + static_cast<size_t>(t) * D;
    for (int d = lane; d < D; d += 32) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += __bfloat162float(__ldg(dX_perm + static_cast<size_t>(s_k[k]) * D + d));
        }
        dx_out[d] = __float2bfloat16_rn(acc);
    }
}

/* ===========================================================================
 * 3. GPU-Dynamic Persistent PTX mma.sync.m16n8k16 Grouped BF16 GEMMs
 *    (Zero host sync; 3-stage cp.async; XOR-swizzled 48 KB static smem)
 * =========================================================================== */

/* ---- Kernel A: Forward Y_perm[off[e]:off[e+1], N] = X_perm @ W[e, N, K]^T ---- */
template <bool FULL_NK>
__global__ void __launch_bounds__(kGemmThreads, 2) k_moe_grouped_gemm_fwd_mma(
    const __nv_bfloat16* __restrict__ X_perm,
    const __nv_bfloat16* __restrict__ W,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ Y_perm,
    int E,
    int N,
    int K
) {
    struct __align__(16) SmemFwd {
        __nv_bfloat16 sA[kGemmStages][kGemmBM * kGemmBK]; /* 24 KB */
        __nv_bfloat16 sB[kGemmStages][kGemmBN * kGemmBK]; /* 24 KB */
    };
    __shared__ SmemFwd smem;
    __nv_bfloat16* sC_alias = &smem.sA[0][0];

    const int warp = threadIdx.x >> 5;
    const int warp_m = warp >> 1; /* 0..3 -> 32 rows */
    const int warp_n = warp & 1;  /* 0..1 -> 64 cols */

    const int n_tiles = (N + kGemmBN - 1) / kGemmBN;
    const int num_k_tiles = (K + kGemmBK - 1) / kGemmBK;
    const size_t stride_w_exp = static_cast<size_t>(N) * K;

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
            cur_off0 = __ldg(expert_offsets + cur_e);
            int cur_off1 = __ldg(expert_offsets + cur_e + 1);
            cur_me = cur_off1 - cur_off0;
            int mt = (cur_me > 0) ? ((cur_me + kGemmBM - 1) / kGemmBM) : 0;
            cur_tile_end = cur_tile_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / n_tiles;
        const int n_tile = local - m_tile * n_tiles;
        const int m0 = m_tile * kGemmBM;
        const int n0 = n_tile * kGemmBN;
        const bool full_m = (m0 + kGemmBM <= cur_me);
        const bool full_n = FULL_NK || (n0 + kGemmBN <= N);

        const __nv_bfloat16* X_e = X_perm + static_cast<size_t>(cur_off0) * K;
        const __nv_bfloat16* W_e = W + static_cast<size_t>(cur_e) * stride_w_exp;
        __nv_bfloat16* Y_e = Y_perm + static_cast<size_t>(cur_off0) * N;

        auto issue_k_tile = [&](int kt, int stage) {
            const int k0 = kt * kGemmBK;
            const bool full_k = FULL_NK || (k0 + kGemmBK <= K);
            if (FULL_NK) {
                if (full_m) {
                    load_128x32_swz32<true, true>(smem.sA[stage], X_e, static_cast<size_t>(K), m0, cur_me, k0, K);
                } else {
                    load_128x32_swz32<false, true>(smem.sA[stage], X_e, static_cast<size_t>(K), m0, cur_me, k0, K);
                }
                load_128x32_swz32<true, true>(smem.sB[stage], W_e, static_cast<size_t>(K), n0, N, k0, K);
            } else if (full_m && full_n && full_k) {
                load_128x32_swz32<true, true>(smem.sA[stage], X_e, static_cast<size_t>(K), m0, cur_me, k0, K);
                load_128x32_swz32<true, true>(smem.sB[stage], W_e, static_cast<size_t>(K), n0, N, k0, K);
            } else {
                load_128x32_swz32<false, false>(smem.sA[stage], X_e, static_cast<size_t>(K), m0, cur_me, k0, K);
                load_128x32_swz32<false, false>(smem.sB[stage], W_e, static_cast<size_t>(K), n0, N, k0, K);
            }
        };

        /* Prologue: preload up to 2 stages */
        if (0 < num_k_tiles) issue_k_tile(0, 0);
        cp_async_commit();
        if (1 < num_k_tiles) issue_k_tile(1, 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        float acc[2][8][4];
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            #pragma unroll
            for (int n8 = 0; n8 < 8; ++n8) {
                acc[m16][n8][0] = 0.0f; acc[m16][n8][1] = 0.0f;
                acc[m16][n8][2] = 0.0f; acc[m16][n8][3] = 0.0f;
            }
        }

        int cur_stage = 0;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int nxt_load_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
            if (kt + 2 < num_k_tiles) {
                issue_k_tile(kt + 2, nxt_load_stage);
            }
            cp_async_commit();

            const __nv_bfloat16* sA_cur = smem.sA[cur_stage];
            const __nv_bfloat16* sB_cur = smem.sB[cur_stage];

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int m16 = 0; m16 < 2; ++m16) {
                    ldmatrix_a_16x16_swz32(a_reg[m16], sA_cur, warp_m * 32 + m16 * 16, ks * 2);
                }
                #pragma unroll
                for (int n16 = 0; n16 < 4; ++n16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x16_swz32(b0, b1, sB_cur, warp_n * 64 + n16 * 16, ks * 2);
                    #pragma unroll
                    for (int m16 = 0; m16 < 2; ++m16) {
                        mma_m16n8k16_bf16(acc[m16][n16 * 2 + 0], a_reg[m16], b0);
                        mma_m16n8k16_bf16(acc[m16][n16 * 2 + 1], a_reg[m16], b1);
                    }
                }
            }

            cp_async_wait<1>();
            __syncthreads();
            if (++cur_stage == kGemmStages) cur_stage = 0;
        }

        cp_async_wait<0>();
        __syncthreads();

        if (full_m && full_n) {
            epilogue_store_128x128<true, false>(sC_alias, acc, Y_e, static_cast<size_t>(N), m0, cur_me, n0, N, 0.0f);
        } else {
            epilogue_store_128x128<false, false>(sC_alias, acc, Y_e, static_cast<size_t>(N), m0, cur_me, n0, N, 0.0f);
        }
        __syncthreads();

        /* Move to next expert only when tile_idx advances past cur_tiles_e */
    }
}

/* ---- Kernel B: Backward dX_perm[off[e]:off[e+1], K] = dY_perm @ W[e, N, K] ---- */
template <bool FULL_NK>
__global__ void __launch_bounds__(kGemmThreads, 2) k_moe_grouped_gemm_bwd_dx_mma(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ W,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ dX_perm,
    int E,
    int N,
    int K
) {
    struct __align__(16) SmemDx {
        __nv_bfloat16 sA[kGemmStages][kGemmBM * kGemmBK]; /* dY [128, 32] = 24 KB */
        __nv_bfloat16 sB[kGemmStages][kGemmBK * kGemmBN]; /* W  [32, 128] = 24 KB */
    };
    __shared__ SmemDx smem;
    __nv_bfloat16* sC_alias = &smem.sA[0][0];

    const int warp = threadIdx.x >> 5;
    const int warp_m = warp >> 1; /* 0..3 -> 32 rows */
    const int warp_n = warp & 1;  /* 0..1 -> 64 k-cols */

    const int k_tiles = (K + kGemmBN - 1) / kGemmBN;
    const int num_n_tiles = (N + kGemmBK - 1) / kGemmBK;
    const size_t stride_w_exp = static_cast<size_t>(N) * K;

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
            cur_off0 = __ldg(expert_offsets + cur_e);
            int cur_off1 = __ldg(expert_offsets + cur_e + 1);
            cur_me = cur_off1 - cur_off0;
            int mt = (cur_me > 0) ? ((cur_me + kGemmBM - 1) / kGemmBM) : 0;
            cur_tile_end = cur_tile_base + mt * k_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / k_tiles;
        const int k_tile = local - m_tile * k_tiles;
        const int m0 = m_tile * kGemmBM;
        const int k0 = k_tile * kGemmBN;
        const bool full_m = (m0 + kGemmBM <= cur_me);
        const bool full_k = FULL_NK || (k0 + kGemmBN <= K);

        const __nv_bfloat16* dY_e = dY_perm + static_cast<size_t>(cur_off0) * N;
        const __nv_bfloat16* W_e = W + static_cast<size_t>(cur_e) * stride_w_exp;
        __nv_bfloat16* dX_e = dX_perm + static_cast<size_t>(cur_off0) * K;

        auto issue_n_tile = [&](int nt, int stage) {
            const int n0 = nt * kGemmBK;
            const bool full_n = FULL_NK || (n0 + kGemmBK <= N);
            if (FULL_NK) {
                if (full_m) {
                    load_128x32_swz32<true, true>(smem.sA[stage], dY_e, static_cast<size_t>(N), m0, cur_me, n0, N);
                } else {
                    load_128x32_swz32<false, true>(smem.sA[stage], dY_e, static_cast<size_t>(N), m0, cur_me, n0, N);
                }
                load_32x128_swz128<true, true>(smem.sB[stage], W_e, static_cast<size_t>(K), n0, N, k0, K);
            } else if (full_m && full_n && full_k) {
                load_128x32_swz32<true, true>(smem.sA[stage], dY_e, static_cast<size_t>(N), m0, cur_me, n0, N);
                load_32x128_swz128<true, true>(smem.sB[stage], W_e, static_cast<size_t>(K), n0, N, k0, K);
            } else {
                load_128x32_swz32<false, false>(smem.sA[stage], dY_e, static_cast<size_t>(N), m0, cur_me, n0, N);
                load_32x128_swz128<false, false>(smem.sB[stage], W_e, static_cast<size_t>(K), n0, N, k0, K);
            }
        };

        if (0 < num_n_tiles) issue_n_tile(0, 0);
        cp_async_commit();
        if (1 < num_n_tiles) issue_n_tile(1, 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        float acc[2][8][4];
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            #pragma unroll
            for (int n8 = 0; n8 < 8; ++n8) {
                acc[m16][n8][0] = 0.0f; acc[m16][n8][1] = 0.0f;
                acc[m16][n8][2] = 0.0f; acc[m16][n8][3] = 0.0f;
            }
        }

        int cur_stage = 0;
        for (int nt = 0; nt < num_n_tiles; ++nt) {
            const int nxt_load_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
            if (nt + 2 < num_n_tiles) {
                issue_n_tile(nt + 2, nxt_load_stage);
            }
            cp_async_commit();

            const __nv_bfloat16* sA_cur = smem.sA[cur_stage];
            const __nv_bfloat16* sB_cur = smem.sB[cur_stage];

            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int m16 = 0; m16 < 2; ++m16) {
                    ldmatrix_a_16x16_swz32(a_reg[m16], sA_cur, warp_m * 32 + m16 * 16, ns * 2);
                }
                #pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_trans_16x16_swz128(b0, b1, sB_cur, ns * 16, warp_n * 8 + k16 * 2);
                    #pragma unroll
                    for (int m16 = 0; m16 < 2; ++m16) {
                        mma_m16n8k16_bf16(acc[m16][k16 * 2 + 0], a_reg[m16], b0);
                        mma_m16n8k16_bf16(acc[m16][k16 * 2 + 1], a_reg[m16], b1);
                    }
                }
            }

            cp_async_wait<1>();
            __syncthreads();
            if (++cur_stage == kGemmStages) cur_stage = 0;
        }

        cp_async_wait<0>();
        __syncthreads();

        if (full_m && full_k) {
            epilogue_store_128x128<true, false>(sC_alias, acc, dX_e, static_cast<size_t>(K), m0, cur_me, k0, K, 0.0f);
        } else {
            epilogue_store_128x128<false, false>(sC_alias, acc, dX_e, static_cast<size_t>(K), m0, cur_me, k0, K, 0.0f);
        }
        __syncthreads();
    }
}

/* ---- Kernel C: Backward dW[e, N, K] = dY_perm^T @ X_perm + beta * dW[e] ---- */
template <bool FULL_NK, bool HAS_BETA>
__global__ void __launch_bounds__(kGemmThreads, 2) k_moe_grouped_gemm_bwd_dw_mma(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ X_perm,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ dW,
    int E,
    int N,
    int K,
    float beta
) {
    struct __align__(16) SmemDw {
        __nv_bfloat16 sA[kGemmStages][kGemmBK * kGemmBM]; /* dY [32, 128] = 24 KB */
        __nv_bfloat16 sB[kGemmStages][kGemmBK * kGemmBN]; /* X  [32, 128] = 24 KB */
    };
    __shared__ SmemDw smem;
    __nv_bfloat16* sC_alias = &smem.sA[0][0];

    const int warp = threadIdx.x >> 5;
    const int warp_n = warp >> 1; /* 0..3 -> 32 N-rows */
    const int warp_k = warp & 1;  /* 0..1 -> 64 K-cols */

    const int n_tiles = (N + kGemmBM - 1) / kGemmBM;
    const int k_tiles = (K + kGemmBN - 1) / kGemmBN;
    const int tiles_per_exp = n_tiles * k_tiles;
    const int total_tiles = E * tiles_per_exp;
    const size_t stride_w_exp = static_cast<size_t>(N) * K;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const int e = tile_idx / tiles_per_exp;
        const int rem = tile_idx - e * tiles_per_exp;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * kGemmBM;
        const int k0 = k_tile * kGemmBN;
        const bool full_nk_tile = FULL_NK || (n0 + kGemmBM <= N && k0 + kGemmBN <= K);

        const int off0 = __ldg(expert_offsets + e);
        const int off1 = __ldg(expert_offsets + e + 1);
        const int m_e = off1 - off0;
        __nv_bfloat16* dW_e = dW + static_cast<size_t>(e) * stride_w_exp;

        if (m_e <= 0) {
            if (full_nk_tile) {
                epilogue_empty_expert_dw<true>(dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
            } else {
                epilogue_empty_expert_dw<false>(dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
            }
            continue;
        }

        const int num_m_tiles = (m_e + kGemmBK - 1) / kGemmBK;
        const __nv_bfloat16* dY_e = dY_perm + static_cast<size_t>(off0) * N;
        const __nv_bfloat16* X_e  = X_perm  + static_cast<size_t>(off0) * K;

        auto issue_m_tile = [&](int mt, int stage) {
            const int m0 = mt * kGemmBK;
            const bool full_m = (m0 + kGemmBK <= m_e);
            if (FULL_NK) {
                if (full_m) {
                    load_32x128_swz128<true, true>(smem.sA[stage], dY_e, static_cast<size_t>(N), m0, m_e, n0, N);
                    load_32x128_swz128<true, true>(smem.sB[stage], X_e,  static_cast<size_t>(K), m0, m_e, k0, K);
                } else {
                    load_32x128_swz128<false, true>(smem.sA[stage], dY_e, static_cast<size_t>(N), m0, m_e, n0, N);
                    load_32x128_swz128<false, true>(smem.sB[stage], X_e,  static_cast<size_t>(K), m0, m_e, k0, K);
                }
            } else if (full_m && full_nk_tile) {
                load_32x128_swz128<true, true>(smem.sA[stage], dY_e, static_cast<size_t>(N), m0, m_e, n0, N);
                load_32x128_swz128<true, true>(smem.sB[stage], X_e,  static_cast<size_t>(K), m0, m_e, k0, K);
            } else {
                load_32x128_swz128<false, false>(smem.sA[stage], dY_e, static_cast<size_t>(N), m0, m_e, n0, N);
                load_32x128_swz128<false, false>(smem.sB[stage], X_e,  static_cast<size_t>(K), m0, m_e, k0, K);
            }
        };

        if (0 < num_m_tiles) issue_m_tile(0, 0);
        cp_async_commit();
        if (1 < num_m_tiles) issue_m_tile(1, 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        float acc[2][8][4];
        #pragma unroll
        for (int n16 = 0; n16 < 2; ++n16) {
            #pragma unroll
            for (int k8 = 0; k8 < 8; ++k8) {
                acc[n16][k8][0] = 0.0f; acc[n16][k8][1] = 0.0f;
                acc[n16][k8][2] = 0.0f; acc[n16][k8][3] = 0.0f;
            }
        }

        int cur_stage = 0;
        for (int mt = 0; mt < num_m_tiles; ++mt) {
            const int nxt_load_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
            if (mt + 2 < num_m_tiles) {
                issue_m_tile(mt + 2, nxt_load_stage);
            }
            cp_async_commit();

            const __nv_bfloat16* sA_cur = smem.sA[cur_stage];
            const __nv_bfloat16* sB_cur = smem.sB[cur_stage];

            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                uint32_t a_reg[2][4];
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    ldmatrix_a_trans_16x16_swz128(a_reg[n16], sA_cur, ms * 16, warp_n * 4 + n16 * 2);
                }
                #pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_trans_16x16_swz128(b0, b1, sB_cur, ms * 16, warp_k * 8 + k16 * 2);
                    #pragma unroll
                    for (int n16 = 0; n16 < 2; ++n16) {
                        mma_m16n8k16_bf16(acc[n16][k16 * 2 + 0], a_reg[n16], b0);
                        mma_m16n8k16_bf16(acc[n16][k16 * 2 + 1], a_reg[n16], b1);
                    }
                }
            }

            cp_async_wait<1>();
            __syncthreads();
            if (++cur_stage == kGemmStages) cur_stage = 0;
        }

        cp_async_wait<0>();
        __syncthreads();

        if (full_nk_tile) {
            epilogue_store_128x128<true, HAS_BETA>(sC_alias, acc, dW_e, static_cast<size_t>(K), n0, N, k0, K, beta);
        } else {
            epilogue_store_128x128<false, HAS_BETA>(sC_alias, acc, dW_e, static_cast<size_t>(K), n0, N, k0, K, beta);
        }
        __syncthreads();
    }
}

/* ---- Exact FP32-Accum Scalar Fallbacks (for N%8 != 0, K%8 != 0, or unaligned ptrs) ---- */
__global__ void k_moe_grouped_gemm_fwd_scalar(
    const __nv_bfloat16* __restrict__ X_perm,
    const __nv_bfloat16* __restrict__ W,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ Y_perm,
    int E, int total_tokens, int N, int K
) {
    const int64_t total = static_cast<int64_t>(total_tokens) * N;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = tid; idx < total; idx += stride) {
        const int row = static_cast<int>(idx / N);
        const int n   = static_cast<int>(idx - static_cast<int64_t>(row) * N);
        int e = 0;
        while (e + 1 < E && row >= __ldg(expert_offsets + e + 1)) ++e;
        if (row < __ldg(expert_offsets + e) || row >= __ldg(expert_offsets + e + 1)) continue;
        const __nv_bfloat16* x_row = X_perm + static_cast<size_t>(row) * K;
        const __nv_bfloat16* w_row = W + (static_cast<size_t>(e) * N + n) * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(w_row[k]), acc);
        }
        Y_perm[idx] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_moe_grouped_gemm_bwd_dx_scalar(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ W,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ dX_perm,
    int E, int total_tokens, int N, int K
) {
    const int64_t total = static_cast<int64_t>(total_tokens) * K;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = tid; idx < total; idx += stride) {
        const int row = static_cast<int>(idx / K);
        const int k   = static_cast<int>(idx - static_cast<int64_t>(row) * K);
        int e = 0;
        while (e + 1 < E && row >= __ldg(expert_offsets + e + 1)) ++e;
        if (row < __ldg(expert_offsets + e) || row >= __ldg(expert_offsets + e + 1)) continue;
        const __nv_bfloat16* dy_row = dY_perm + static_cast<size_t>(row) * N;
        const __nv_bfloat16* w_e = W + static_cast<size_t>(e) * N * K;
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            acc = fmaf(__bfloat162float(dy_row[n]), __bfloat162float(w_e[static_cast<size_t>(n) * K + k]), acc);
        }
        dX_perm[idx] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_moe_grouped_gemm_bwd_dw_scalar(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ X_perm,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ dW,
    int E, int N, int K, float beta
) {
    const size_t nk = static_cast<size_t>(N) * K;
    const size_t total = static_cast<size_t>(E) * nk;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < total; idx += stride) {
        const int e = static_cast<int>(idx / nk);
        const size_t rem = idx - static_cast<size_t>(e) * nk;
        const int n = static_cast<int>(rem / K);
        const int k = static_cast<int>(rem - static_cast<size_t>(n) * K);
        const int off0 = __ldg(expert_offsets + e);
        const int off1 = __ldg(expert_offsets + e + 1);
        float acc = 0.0f;
        for (int row = off0; row < off1; ++row) {
            float dy = __bfloat162float(dY_perm[static_cast<size_t>(row) * N + n]);
            float x  = __bfloat162float(X_perm[static_cast<size_t>(row) * K + k]);
            acc = fmaf(dy, x, acc);
        }
        if (off0 >= off1 && beta == 1.0f) continue;
        if (beta != 0.0f) {
            acc = fmaf(beta, __bfloat162float(dW[idx]), acc);
        }
        dW[idx] = __float2bfloat16_rn(acc);
    }
}

} /* anonymous namespace */

/* ===========================================================================
 * Public C ABI Entry Points
 * =========================================================================== */

extern "C" size_t osai_moe_scratch_bytes(int BT, int D, int FF_exp, int E, int top_k) {
    if (BT <= 0 || D <= 0 || FF_exp <= 0 || E <= 0 || E > kMaxExperts ||
        top_k <= 0 || top_k > kMaxTopK || top_k > E) {
        return 0u;
    }
    const size_t bt = static_cast<size_t>(BT);
    const size_t d  = static_cast<size_t>(D);
    const size_t ff = static_cast<size_t>(FF_exp);
    const size_t e  = static_cast<size_t>(E);
    const size_t k  = static_cast<size_t>(top_k);
    if (k > SIZE_MAX / bt) return 0u;
    const size_t btk = bt * k;

    size_t total = 0u;
    if (!safe_mul_add(total, btk, 1u, sizeof(int32_t))) return 0u; /* topk_idx_i32 */
    if (!safe_mul_add(total, btk, 1u, sizeof(float)))   return 0u; /* topk_weights_f32 */
    if (!safe_mul_add(total, btk, 1u, sizeof(float)))   return 0u; /* d_topk_weights_f32 */
    if (!safe_mul_add(total, e,   1u, sizeof(int32_t))) return 0u; /* expert_counts_i32 */
    if (!safe_mul_add(total, e + 1u, 1u, sizeof(int32_t))) return 0u; /* expert_offsets_i32 */
    if (!safe_mul_add(total, btk, 1u, sizeof(int32_t))) return 0u; /* perm_tok_i32 */
    if (!safe_mul_add(total, btk, 1u, sizeof(int32_t))) return 0u; /* perm_slot_of_tk_i32 */

    if (!safe_mul_add(total, btk, d,  sizeof(uint16_t))) return 0u; /* X_perm */
    if (!safe_mul_add(total, btk, 2u * ff, sizeof(uint16_t))) return 0u; /* GU_perm */
    if (!safe_mul_add(total, btk, ff, sizeof(uint16_t))) return 0u; /* H_perm */
    if (!safe_mul_add(total, btk, d,  sizeof(uint16_t))) return 0u; /* Y_perm */
    if (!safe_mul_add(total, btk, d,  sizeof(uint16_t))) return 0u; /* dY_perm */
    if (!safe_mul_add(total, btk, ff, sizeof(uint16_t))) return 0u; /* dH_perm */
    if (!safe_mul_add(total, btk, 2u * ff, sizeof(uint16_t))) return 0u; /* dGU_perm */
    if (!safe_mul_add(total, btk, d,  sizeof(uint16_t))) return 0u; /* dX_perm */
    return total;
}

extern "C" int osai_moe_router_topk_fwd(
    void* ctx_stream,
    const void* router_logits_bf16,
    const float* expert_bias_f32,
    int32_t* topk_idx_i32,
    float* topk_weights_f32,
    int32_t* expert_counts_i32,
    int32_t* expert_offsets_i32,
    int32_t* perm_tok_i32,
    int32_t* perm_slot_of_tk_i32,
    int BT,
    int E,
    int top_k,
    float route_scale,
    int use_sigmoid
) {
    if (!router_logits_bf16 || !topk_idx_i32 || !topk_weights_f32 ||
        !expert_counts_i32 || !expert_offsets_i32 || !perm_tok_i32 ||
        !perm_slot_of_tk_i32) {
        return -1;
    }
    if (BT <= 0 || E <= 0 || E > kMaxExperts || top_k <= 0 || top_k > kMaxTopK || top_k > E) {
        return -2;
    }
    cudaStream_t stream = as_stream(ctx_stream);

    /* 1. Zero expert_counts[0..E-1] on device (zero host sync) */
    k_moe_zero_i32<<<1, 128, 0, stream>>>(expert_counts_i32, E);
    int rc = check_launch();
    if (rc != 0) return rc;

    /* 2. Top-K selection + unbiased renorm + per-CTA aggregated count */
    const int threads = 256; /* 8 warps = 8 tokens/block */
    const int warps_per_block = threads >> 5;
    const int blocks_router = (BT + warps_per_block - 1) / warps_per_block;
    const int max_blocks = get_sm_count() * 8;
    const int grid_router = (blocks_router < max_blocks) ? blocks_router : max_blocks;

    const __nv_bfloat16* logits = static_cast<const __nv_bfloat16*>(router_logits_bf16);
    if (E <= 32) {
        if (use_sigmoid) {
            k_moe_router_topk_and_count<1, true><<<grid_router, threads, 0, stream>>>(
                logits, expert_bias_f32, topk_idx_i32, topk_weights_f32,
                expert_counts_i32, BT, E, top_k, route_scale);
        } else {
            k_moe_router_topk_and_count<1, false><<<grid_router, threads, 0, stream>>>(
                logits, expert_bias_f32, topk_idx_i32, topk_weights_f32,
                expert_counts_i32, BT, E, top_k, route_scale);
        }
    } else {
        if (use_sigmoid) {
            k_moe_router_topk_and_count<4, true><<<grid_router, threads, 0, stream>>>(
                logits, expert_bias_f32, topk_idx_i32, topk_weights_f32,
                expert_counts_i32, BT, E, top_k, route_scale);
        } else {
            k_moe_router_topk_and_count<4, false><<<grid_router, threads, 0, stream>>>(
                logits, expert_bias_f32, topk_idx_i32, topk_weights_f32,
                expert_counts_i32, BT, E, top_k, route_scale);
        }
    }
    rc = check_launch();
    if (rc != 0) return rc;

    /* 3. Exclusive prefix sum expert_counts -> expert_offsets[0..E], reset counts to 0 */
    k_moe_prefix_sum_and_reset<<<1, 128, 0, stream>>>(expert_counts_i32, expert_offsets_i32, E);
    rc = check_launch();
    if (rc != 0) return rc;

    /* 4. Per-CTA aggregated slot scatter (also restores expert_counts[0..E-1]) */
    const int total_tk = BT * top_k;
    const int perm_threads = 256;
    const int perm_blocks = (total_tk + perm_threads - 1) / perm_threads;
    k_moe_build_perm<<<perm_blocks, perm_threads, 0, stream>>>(
        topk_idx_i32, expert_counts_i32, expert_offsets_i32,
        perm_tok_i32, perm_slot_of_tk_i32, total_tk, E, top_k);
    return check_launch();
}

extern "C" int osai_moe_gather_tokens(
    void* ctx_stream,
    const void* X_bf16,
    const int32_t* perm_tok_i32,
    void* X_perm_bf16,
    int BT,
    int D,
    int top_k
) {
    if (!X_bf16 || !perm_tok_i32 || !X_perm_bf16) return -1;
    if (BT <= 0 || D <= 0 || top_k <= 0 || top_k > kMaxTopK) return -2;

    cudaStream_t stream = as_stream(ctx_stream);
    const int total_rows = BT * top_k;
    const int threads = 128; /* 4 warps = 4 rows/CTA */
    const int warps_per_block = threads >> 5;
    const int grid = (total_rows + warps_per_block - 1) / warps_per_block;

    if ((D & 7) == 0 && is_aligned16(X_bf16) && is_aligned16(X_perm_bf16)) {
        k_moe_gather_vec8<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), perm_tok_i32,
            static_cast<__nv_bfloat16*>(X_perm_bf16), total_rows, D >> 3);
    } else {
        k_moe_gather_scalar<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), perm_tok_i32,
            static_cast<__nv_bfloat16*>(X_perm_bf16), total_rows, D);
    }
    return check_launch();
}

extern "C" int osai_moe_scatter_combine_fwd(
    void* ctx_stream,
    const void* Y_perm_bf16,
    const float* topk_weights_f32,
    const int32_t* perm_slot_of_tk_i32,
    void* Y_bf16,
    int BT,
    int D,
    int top_k
) {
    if (!Y_perm_bf16 || !topk_weights_f32 || !perm_slot_of_tk_i32 || !Y_bf16) return -1;
    if (BT <= 0 || D <= 0 || top_k <= 0 || top_k > kMaxTopK) return -2;

    cudaStream_t stream = as_stream(ctx_stream);
    const int threads = 128; /* 4 warps = 4 tokens/CTA */
    const int warps_per_block = threads >> 5;
    const int grid = (BT + warps_per_block - 1) / warps_per_block;

    if ((D & 7) == 0 && is_aligned16(Y_perm_bf16) && is_aligned16(Y_bf16)) {
        k_moe_scatter_combine_fwd_vec8<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(Y_perm_bf16), topk_weights_f32,
            perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(Y_bf16), BT, D >> 3, top_k);
    } else {
        k_moe_scatter_combine_fwd_scalar<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(Y_perm_bf16), topk_weights_f32,
            perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(Y_bf16), BT, D, top_k);
    }
    return check_launch();
}

extern "C" int osai_moe_scatter_combine_bwd(
    void* ctx_stream,
    const void* dY_bf16,
    const void* Y_perm_bf16,
    const float* topk_weights_f32,
    const int32_t* perm_slot_of_tk_i32,
    void* dY_perm_bf16,
    float* d_topk_weights_f32,
    int BT,
    int D,
    int top_k
) {
    if (!dY_bf16 || !Y_perm_bf16 || !topk_weights_f32 || !perm_slot_of_tk_i32 ||
        !dY_perm_bf16 || !d_topk_weights_f32) {
        return -1;
    }
    if (BT <= 0 || D <= 0 || top_k <= 0 || top_k > kMaxTopK) return -2;

    cudaStream_t stream = as_stream(ctx_stream);
    const int threads = 128; /* 4 warps = 4 tokens/CTA */
    const int warps_per_block = threads >> 5;
    const int grid = (BT + warps_per_block - 1) / warps_per_block;

    if ((D & 7) == 0 && is_aligned16(dY_bf16) && is_aligned16(Y_perm_bf16) && is_aligned16(dY_perm_bf16)) {
        k_moe_scatter_combine_bwd_vec8<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dY_bf16),
            static_cast<const __nv_bfloat16*>(Y_perm_bf16),
            topk_weights_f32, perm_slot_of_tk_i32,
            static_cast<__nv_bfloat16*>(dY_perm_bf16), d_topk_weights_f32,
            BT, D >> 3, top_k);
    } else {
        k_moe_scatter_combine_bwd_scalar<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dY_bf16),
            static_cast<const __nv_bfloat16*>(Y_perm_bf16),
            topk_weights_f32, perm_slot_of_tk_i32,
            static_cast<__nv_bfloat16*>(dY_perm_bf16), d_topk_weights_f32,
            BT, D, top_k);
    }
    return check_launch();
}

extern "C" int osai_moe_router_bwd(
    void* ctx_stream,
    const void* router_logits_bf16,
    const int32_t* topk_idx_i32,
    const float* topk_weights_f32,
    const float* d_topk_weights_f32,
    void* d_router_logits_bf16,
    int BT,
    int E,
    int top_k,
    float route_scale,
    int use_sigmoid
) {
    (void)topk_weights_f32;
    if (!router_logits_bf16 || !topk_idx_i32 || !d_topk_weights_f32 || !d_router_logits_bf16) {
        return -1;
    }
    if (BT <= 0 || E <= 0 || E > kMaxExperts || top_k <= 0 || top_k > kMaxTopK || top_k > E) {
        return -2;
    }
    cudaStream_t stream = as_stream(ctx_stream);
    const int threads = 128; /* 4 warps = 4 tokens/CTA */
    const int warps_per_block = threads >> 5;
    const int grid = (BT + warps_per_block - 1) / warps_per_block;

    if (use_sigmoid) {
        k_moe_router_bwd<true><<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(router_logits_bf16),
            topk_idx_i32, d_topk_weights_f32,
            static_cast<__nv_bfloat16*>(d_router_logits_bf16),
            BT, E, top_k, route_scale);
    } else {
        k_moe_router_bwd<false><<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(router_logits_bf16),
            topk_idx_i32, d_topk_weights_f32,
            static_cast<__nv_bfloat16*>(d_router_logits_bf16),
            BT, E, top_k, route_scale);
    }
    return check_launch();
}

extern "C" int osai_moe_gather_bwd(
    void* ctx_stream,
    const void* dX_perm_bf16,
    const int32_t* perm_slot_of_tk_i32,
    void* dX_bf16,
    int BT,
    int D,
    int top_k
) {
    if (!dX_perm_bf16 || !perm_slot_of_tk_i32 || !dX_bf16) return -1;
    if (BT <= 0 || D <= 0 || top_k <= 0 || top_k > kMaxTopK) return -2;

    cudaStream_t stream = as_stream(ctx_stream);
    const int threads = 128; /* 4 warps = 4 tokens/CTA */
    const int warps_per_block = threads >> 5;
    const int grid = (BT + warps_per_block - 1) / warps_per_block;

    if ((D & 7) == 0 && is_aligned16(dX_perm_bf16) && is_aligned16(dX_bf16)) {
        k_moe_gather_bwd_vec8<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dX_perm_bf16),
            perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(dX_bf16), BT, D >> 3, top_k);
    } else {
        k_moe_gather_bwd_scalar<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dX_perm_bf16),
            perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(dX_bf16), BT, D, top_k);
    }
    return check_launch();
}

extern "C" int osai_moe_grouped_gemm_fwd(
    void* ctx_stream,
    const void* X_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* Y_perm_bf16,
    int E,
    int total_tokens,
    int N,
    int K
) {
    if (!W_bf16 || !expert_offsets_i32) return -1;
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) return -2;
    if (total_tokens == 0) return 0;
    if (!X_perm_bf16 || !Y_perm_bf16) return -1;

    cudaStream_t stream = as_stream(ctx_stream);
    const bool vec_ok = ((N & 7) == 0) && ((K & 7) == 0) &&
                        is_aligned16(X_perm_bf16) && is_aligned16(W_bf16) && is_aligned16(Y_perm_bf16);

    if (vec_ok) {
        const int n_tiles = (N + kGemmBN - 1) / kGemmBN;
        const int64_t max_m_tiles = static_cast<int64_t>(total_tokens / kGemmBM) + E;
        const int64_t max_tiles = max_m_tiles * n_tiles;
        const int max_grid = get_sm_count() * 2;
        const int grid = static_cast<int>((max_tiles < max_grid) ? max_tiles : max_grid);
        const bool full_nk = ((N & 127) == 0) && ((K & 127) == 0);
        if (full_nk) {
            k_moe_grouped_gemm_fwd_mma<true><<<grid, kGemmThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(X_perm_bf16),
                static_cast<const __nv_bfloat16*>(W_bf16),
                expert_offsets_i32,
                static_cast<__nv_bfloat16*>(Y_perm_bf16),
                E, N, K);
        } else {
            k_moe_grouped_gemm_fwd_mma<false><<<grid, kGemmThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(X_perm_bf16),
                static_cast<const __nv_bfloat16*>(W_bf16),
                expert_offsets_i32,
                static_cast<__nv_bfloat16*>(Y_perm_bf16),
                E, N, K);
        }
    } else {
        const int64_t total = static_cast<int64_t>(total_tokens) * N;
        const int threads = 256;
        int64_t blocks = (total + threads - 1) / threads;
        const int64_t max_blocks = static_cast<int64_t>(get_sm_count()) * 16;
        if (blocks > max_blocks) blocks = max_blocks;
        k_moe_grouped_gemm_fwd_scalar<<<static_cast<int>(blocks), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_perm_bf16),
            static_cast<const __nv_bfloat16*>(W_bf16),
            expert_offsets_i32,
            static_cast<__nv_bfloat16*>(Y_perm_bf16),
            E, total_tokens, N, K);
    }
    return check_launch();
}

extern "C" int osai_moe_grouped_gemm_bwd_dx(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* dX_perm_bf16,
    int E,
    int total_tokens,
    int N,
    int K
) {
    if (!W_bf16 || !expert_offsets_i32) return -1;
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) return -2;
    if (total_tokens == 0) return 0;
    if (!dY_perm_bf16 || !dX_perm_bf16) return -1;

    cudaStream_t stream = as_stream(ctx_stream);
    const bool vec_ok = ((N & 7) == 0) && ((K & 7) == 0) &&
                        is_aligned16(dY_perm_bf16) && is_aligned16(W_bf16) && is_aligned16(dX_perm_bf16);

    if (vec_ok) {
        const int k_tiles = (K + kGemmBN - 1) / kGemmBN;
        const int64_t max_m_tiles = static_cast<int64_t>(total_tokens / kGemmBM) + E;
        const int64_t max_tiles = max_m_tiles * k_tiles;
        const int max_grid = get_sm_count() * 2;
        const int grid = static_cast<int>((max_tiles < max_grid) ? max_tiles : max_grid);
        const bool full_nk = ((N & 127) == 0) && ((K & 127) == 0);
        if (full_nk) {
            k_moe_grouped_gemm_bwd_dx_mma<true><<<grid, kGemmThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                static_cast<const __nv_bfloat16*>(W_bf16),
                expert_offsets_i32,
                static_cast<__nv_bfloat16*>(dX_perm_bf16),
                E, N, K);
        } else {
            k_moe_grouped_gemm_bwd_dx_mma<false><<<grid, kGemmThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                static_cast<const __nv_bfloat16*>(W_bf16),
                expert_offsets_i32,
                static_cast<__nv_bfloat16*>(dX_perm_bf16),
                E, N, K);
        }
    } else {
        const int64_t total = static_cast<int64_t>(total_tokens) * K;
        const int threads = 256;
        int64_t blocks = (total + threads - 1) / threads;
        const int64_t max_blocks = static_cast<int64_t>(get_sm_count()) * 16;
        if (blocks > max_blocks) blocks = max_blocks;
        k_moe_grouped_gemm_bwd_dx_scalar<<<static_cast<int>(blocks), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dY_perm_bf16),
            static_cast<const __nv_bfloat16*>(W_bf16),
            expert_offsets_i32,
            static_cast<__nv_bfloat16*>(dX_perm_bf16),
            E, total_tokens, N, K);
    }
    return check_launch();
}

extern "C" int osai_moe_grouped_gemm_bwd_dw(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* X_perm_bf16,
    const int32_t* expert_offsets_i32,
    void* dW_bf16,
    int E,
    int total_tokens,
    int N,
    int K,
    float beta
) {
    if (!expert_offsets_i32 || !dW_bf16) return -1;
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) return -2;
    if (total_tokens > 0 && (!dY_perm_bf16 || !X_perm_bf16)) return -1;

    cudaStream_t stream = as_stream(ctx_stream);
    const bool vec_ok = ((N & 7) == 0) && ((K & 7) == 0) &&
                        is_aligned16(dW_bf16) &&
                        (total_tokens == 0 || (is_aligned16(dY_perm_bf16) && is_aligned16(X_perm_bf16)));

    if (vec_ok) {
        const int n_tiles = (N + kGemmBM - 1) / kGemmBM;
        const int k_tiles = (K + kGemmBN - 1) / kGemmBN;
        const int64_t total_tiles = static_cast<int64_t>(E) * n_tiles * k_tiles;
        const int max_grid = get_sm_count() * 2;
        const int grid = static_cast<int>((total_tiles < max_grid) ? total_tiles : max_grid);
        const bool full_nk = ((N & 127) == 0) && ((K & 127) == 0);
        const bool has_beta = (beta != 0.0f);
        if (full_nk) {
            if (has_beta) {
                k_moe_grouped_gemm_bwd_dw_mma<true, true><<<grid, kGemmThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                    static_cast<const __nv_bfloat16*>(X_perm_bf16),
                    expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
                    E, N, K, beta);
            } else {
                k_moe_grouped_gemm_bwd_dw_mma<true, false><<<grid, kGemmThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                    static_cast<const __nv_bfloat16*>(X_perm_bf16),
                    expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
                    E, N, K, 0.0f);
            }
        } else {
            if (has_beta) {
                k_moe_grouped_gemm_bwd_dw_mma<false, true><<<grid, kGemmThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                    static_cast<const __nv_bfloat16*>(X_perm_bf16),
                    expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
                    E, N, K, beta);
            } else {
                k_moe_grouped_gemm_bwd_dw_mma<false, false><<<grid, kGemmThreads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                    static_cast<const __nv_bfloat16*>(X_perm_bf16),
                    expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
                    E, N, K, 0.0f);
            }
        }
    } else {
        const size_t total = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K);
        const int threads = 256;
        size_t blocks = (total + threads - 1u) / threads;
        const size_t max_blocks = static_cast<size_t>(get_sm_count()) * 16u;
        if (blocks > max_blocks) blocks = max_blocks;
        k_moe_grouped_gemm_bwd_dw_scalar<<<static_cast<int>(blocks), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dY_perm_bf16),
            static_cast<const __nv_bfloat16*>(X_perm_bf16),
            expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
            E, N, K, beta);
    }
    return check_launch();
}
