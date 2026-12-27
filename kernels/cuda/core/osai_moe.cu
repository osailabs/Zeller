#include "osai_moe.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <climits>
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

constexpr int kFp8GemmBM = 128;
constexpr int kFp8GemmBN = 128;
constexpr int kFp8GemmBK = 64;
constexpr int kFp8GemmStages = 3;
constexpr int kFp8GemmThreads = 256; /* 8 warps: 4 (M) x 2 (N), each warp 32x64 */
constexpr int kFp8GemmSmemBytes =
    kFp8GemmStages * (kFp8GemmBM * kFp8GemmBK + kFp8GemmBN * kFp8GemmBK); /* 49,152 B exact */

static_assert(kFp8GemmSmemBytes == 49152, "FP8 Grouped GEMM static smem must be 48 KB");
static_assert(kFp8GemmSmemBytes >= kFp8GemmBM * kFp8GemmBN * 2,
              "48 KB smem must accommodate 32 KB [128,128] BF16 epilogue buffer");

constexpr int kWgmmaBM = 128;
constexpr int kWgmmaBf16BK = 64;
constexpr int kWgmmaFp8BK = 128;
constexpr int kWgmmaThreads = 256; /* 2 warp-groups x 128 threads */
constexpr int kWgmmaStageABytes = 16384; /* 128*64*2 BF16 == 128*128*1 FP8 == 2*64*64*2 */
constexpr int kWgmmaStages128 = 3;       /* BN=128: 3 * 32 KB = 96 KB (2 CTAs/SM, prefetch 2) */
constexpr int kWgmmaStages256 = 4;       /* BN=256: 4 * 48 KB = 192 KB (1 CTA/SM, 1 bar/stage, prefetch 2) */
constexpr int kWgmmaSmem128 = kWgmmaStages128 * (kWgmmaStageABytes + kWgmmaStageABytes);     /* 98,304 B */
constexpr int kWgmmaSmem256 = kWgmmaStages256 * (kWgmmaStageABytes + 2 * kWgmmaStageABytes); /* 196,608 B */
constexpr int kWgmmaInitSlots = 32;

static_assert(kWgmmaStageABytes == kWgmmaBM * kWgmmaBf16BK * 2,
              "BF16 WGMMA A-stage bytes must equal 16 KB");
static_assert(kWgmmaStageABytes == kWgmmaBM * kWgmmaFp8BK,
              "FP8 WGMMA A-stage bytes must equal 16 KB");
static_assert(kWgmmaSmem128 == 98304 && kWgmmaSmem128 <= 114688,
              "BN=128 Hopper WGMMA dynamic smem must fit 2 CTAs/SM on H200 (228 KB)");
static_assert(kWgmmaSmem256 == 196608 && kWgmmaSmem256 <= 232448,
              "BN=256 Hopper WGMMA dynamic smem must fit H200 opt-in limit");
static_assert(kWgmmaSmem128 >= kWgmmaBM * 128 * 2,
              "BN=128 smem must accommodate [128,128] BF16 epilogue buffer");
static_assert(kWgmmaSmem256 >= kWgmmaBM * 256 * 2,
              "BN=256 smem must accommodate [128,256] BF16 epilogue buffer");

constexpr float kFp8E4m3Max = 448.0f;
constexpr float kFp8MinAmax = 1e-32f;

std::atomic<int> g_dev_sm_count[kMaxDevCache];
std::atomic<int> g_dev_fp8_cap[kMaxDevCache];
std::atomic<int> g_dev_sm90_cap[kMaxDevCache];
std::atomic<int> g_dev_wgmma_init[kWgmmaInitSlots][kMaxDevCache];

static inline bool device_is_sm90() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    if (dev >= 0 && dev < kMaxDevCache) {
        int cached = g_dev_sm90_cap[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int major = 0, minor = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
              (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
              (major == 9 && minor == 0);
    if (dev >= 0 && dev < kMaxDevCache) {
        g_dev_sm90_cap[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    return ok;
}

template <int SLOT, int SMEM_BYTES, typename KernelFn>
static inline bool ensure_wgmma_smem_attr(KernelFn fn) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevCache) {
        return false;
    }
    int cached = g_dev_wgmma_init[SLOT][dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached > 0;

    int max_optin = 0;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        max_optin < SMEM_BYTES) {
        (void)cudaGetLastError();
        g_dev_wgmma_init[SLOT][dev].store(-1, std::memory_order_relaxed);
        return false;
    }
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess || attr.numRegs < 64) {
        /* Reject empty non-sm_90a stubs if compiled without the 'a' suffix. */
        (void)cudaGetLastError();
        g_dev_wgmma_init[SLOT][dev].store(-1, std::memory_order_relaxed);
        return false;
    }
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void)cudaGetLastError();
    }
    g_dev_wgmma_init[SLOT][dev].store(1, std::memory_order_relaxed);
    return true;
}

static inline bool device_supports_fp8_mma() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    if (dev >= 0 && dev < kMaxDevCache) {
        int cached = g_dev_fp8_cap[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int major = 0, minor = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
              (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
              (major > 8 || (major == 8 && minor >= 9));
    if (dev >= 0 && dev < kMaxDevCache) {
        g_dev_fp8_cap[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    return ok;
}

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

[[maybe_unused]] __device__ __forceinline__ void cp_async_16b_l2(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t saddr = smem_u32addr(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :: "r"(saddr), "l"(gmem_ptr)
    );
#else
    cp_async_16b(smem_ptr, gmem_ptr);
#endif
}

[[maybe_unused]] __device__ __forceinline__ void cp_async_16b_zero_l2(void* smem_ptr, const void* gmem_ptr, int valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t saddr = smem_u32addr(smem_ptr);
    const int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_ptr), "r"(src_size)
    );
#else
    cp_async_16b_zero(smem_ptr, gmem_ptr, valid);
#endif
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

__device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    *ptr = v;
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
template <int BM, int BN, bool FULL_MN>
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
    constexpr int VEC_PER_ROW = BN >> 3;
    constexpr int TOTAL_VEC = BM * VEC_PER_ROW;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if (beta == 0.0f) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kGemmThreads) {
            const int r = idx / VEC_PER_ROW;
            const int c8 = idx - r * VEC_PER_ROW;
            const int g_r = row0 + r;
            const int g_c = col0 + (c8 << 3);
            if (!FULL_MN && (g_r >= row_lim || g_c + 8 > col_lim)) continue;
            st_cs_u4(reinterpret_cast<uint4*>(dst_base + static_cast<size_t>(g_r) * dst_stride + g_c), zero4);
        }
    } else {
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kGemmThreads) {
            const int r = idx / VEC_PER_ROW;
            const int c8 = idx - r * VEC_PER_ROW;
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
            uint4 raw;
            std::memcpy(&raw, &ov, sizeof(raw));
            st_cs_u4(reinterpret_cast<uint4*>(gptr), raw);
        }
    }
}

/* ===========================================================================
 * Low-Level FP8 E4M3 PTX & Swizzled Tile Helpers (sm_89 / sm_90a / sm_120a)
 * =========================================================================== */

__device__ __forceinline__ uint32_t pack_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t lo, hi;
    /* PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b packs a -> bits[15:8], b -> bits[7:0]. */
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

/* XOR swizzle for 64-byte (64-FP8 = 4 chunks = 16 banks) row stride:
 *   c16_swz = c16 ^ ((r >> 1) & 3)
 * Byte-for-byte identical bank geometry to BF16 swz32:
 *   0 bank conflicts on cp.async writes and ldmatrix.m8n8.x4.shared.b16 reads.
 * Each .b16 holds 2 consecutive FP8 elements along K, so m8n8.x4.b16 delivers
 * the exact A and B register fragment layouts required by mma.m16n8k32.e4m3.
 */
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

/* Async tile loader: [128 rows, 64 bytes] FP8 into swz64b shared memory.
 * 128 * (64 / 16) = 512 16-byte chunks -> 2 chunks/thread for 256 threads.
 */
template <bool FULL_ROW, bool FULL_COL>
__device__ __forceinline__ void load_128x64_swz64b(
    uint8_t* __restrict__ smem_dst,
    const uint8_t* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    constexpr int TOTAL_VEC = 128 * 4; /* 64 / 16 = 4 uint4 chunks per row */
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kFp8GemmThreads) {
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

/* Epilogue helper for FP8 GEMM: dequantize FP32 accumulators by
 * row_scale[row] * col_scale[col] in registers, stage through XOR-swizzled
 * 32 KB [128,128] BF16 smem, then issue coalesced 128-bit uint4 stores.
 */
template <bool FULL_MN, bool HAS_BETA = false>
__device__ __forceinline__ void epilogue_store_128x128_fp8_scaled(
    __nv_bfloat16* __restrict__ sC,
    const float (&acc)[2][8][4],
    const float* __restrict__ sA_scale,
    const float* __restrict__ sB_scale,
    __nv_bfloat16* __restrict__ dst_base,
    size_t dst_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim,
    float beta = 0.0f
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int warp_m = warp >> 1; /* 0..3 -> 32 rows */
    const int warp_n = warp & 1;  /* 0..1 -> 64 cols */

    const int r_base = warp_m * 32 + gid;
    const int r_swz = r_base & 7; /* Identical for r_base, +8, +16, +24 */
    #pragma unroll
    for (int n8 = 0; n8 < 8; ++n8) {
        const int c8 = warp_n * 8 + n8;
        const int g_c = col0 + (c8 << 3) + tid * 2;
        const float2 sb = (FULL_MN || g_c < col_lim)
            ? __ldg(reinterpret_cast<const float2*>(sB_scale + g_c))
            : make_float2(0.0f, 0.0f);
        const int c8_swz = c8 ^ r_swz;
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            const int rr0 = r_base + m16 * 16;
            const int rr1 = rr0 + 8;
            const int g_r0 = row0 + rr0;
            const int g_r1 = g_r0 + 8;
            const float sa0 = (FULL_MN || g_r0 < row_lim) ? __ldg(sA_scale + g_r0) : 0.0f;
            const float sa1 = (FULL_MN || g_r1 < row_lim) ? __ldg(sA_scale + g_r1) : 0.0f;
            *reinterpret_cast<uint32_t*>(sC + rr0 * 128 + (c8_swz << 3) + tid * 2) =
                pack_bf16x2(acc[m16][n8][0] * (sa0 * sb.x),
                            acc[m16][n8][1] * (sa0 * sb.y));
            *reinterpret_cast<uint32_t*>(sC + rr1 * 128 + (c8_swz << 3) + tid * 2) =
                pack_bf16x2(acc[m16][n8][2] * (sa1 * sb.x),
                            acc[m16][n8][3] * (sa1 * sb.y));
        }
    }
    __syncthreads();

    constexpr int TOTAL_VEC = 128 * 16;
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kFp8GemmThreads) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if (!FULL_MN && (g_r >= row_lim || g_c + 8 > col_lim)) continue;
        const int c8_swz = c8 ^ (r & 7);
        uint4 v = *reinterpret_cast<const uint4*>(sC + r * 128 + (c8_swz << 3));
        __nv_bfloat16* gptr = dst_base + static_cast<size_t>(g_r) * dst_stride + g_c;
        if constexpr (HAS_BETA) {
            uint4 old_raw = ld_cs_u4(reinterpret_cast<const uint4*>(gptr));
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
            st_cs_u4(reinterpret_cast<uint4*>(gptr), v);
        } else {
            *reinterpret_cast<uint4*>(gptr) = v;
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
    const int warp_stride = gridDim.x * warps_per_block;

    for (int slot = blockIdx.x * warps_per_block + warp_in_block;
         slot < total_rows;
         slot += warp_stride) {
        const int32_t tok = __ldg(perm_tok + slot);
        const uint4* src = reinterpret_cast<const uint4*>(X) + static_cast<size_t>(tok) * D8;
        uint4* dst = reinterpret_cast<uint4*>(X_perm) + static_cast<size_t>(slot) * D8;

        int d8 = lane;
        for (; d8 + 96 < D8; d8 += 128) {
            uint4 r0 = __ldg(src + d8);
            uint4 r1 = __ldg(src + d8 + 32);
            uint4 r2 = __ldg(src + d8 + 64);
            uint4 r3 = __ldg(src + d8 + 96);
            st_cs_u4(dst + d8, r0);
            st_cs_u4(dst + d8 + 32, r1);
            st_cs_u4(dst + d8 + 64, r2);
            st_cs_u4(dst + d8 + 96, r3);
        }
        for (; d8 < D8; d8 += 32) {
            st_cs_u4(dst + d8, __ldg(src + d8));
        }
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

template <int TOP_K>
__global__ void k_moe_scatter_combine_fwd_vec8(
    const __nv_bfloat16* __restrict__ Y_perm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ Y,
    int BT,
    int D8,
    int top_k_arg
) {
    const int top_k = (TOP_K > 0) ? TOP_K : top_k_arg;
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
        if (TOP_K == 8 || k < top_k) {
            w_k[k] = __shfl_sync(0xffffffffu, my_w, k);
            s_k[k] = __shfl_sync(0xffffffffu, my_s, k);
        }
    }

    const uint4* y_perm_v = reinterpret_cast<const uint4*>(Y_perm);
    uint4* y_out_v = reinterpret_cast<uint4*>(Y) + static_cast<size_t>(t) * D8;

    for (int d8 = lane; d8 < D8; d8 += 32) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if constexpr (TOP_K == 8) {
            uint4 r0 = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[0]) * D8 + d8);
            uint4 r1 = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[1]) * D8 + d8);
            uint4 r2 = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[2]) * D8 + d8);
            uint4 r3 = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[3]) * D8 + d8);
            uint4 rb[4] = {r0, r1, r2, r3};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                BF16x8 v;
                std::memcpy(&v, &rb[k], sizeof(v));
                const float wk = w_k[k];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(v.p[i]);
                    acc[i * 2 + 0] = fmaf(wk, f.x, acc[i * 2 + 0]);
                    acc[i * 2 + 1] = fmaf(wk, f.y, acc[i * 2 + 1]);
                }
            }
            uint4 r4 = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[4]) * D8 + d8);
            uint4 r5 = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[5]) * D8 + d8);
            uint4 r6 = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[6]) * D8 + d8);
            uint4 r7 = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[7]) * D8 + d8);
            uint4 rc[4] = {r4, r5, r6, r7};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                BF16x8 v;
                std::memcpy(&v, &rc[k], sizeof(v));
                const float wk = w_k[k + 4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(v.p[i]);
                    acc[i * 2 + 0] = fmaf(wk, f.x, acc[i * 2 + 0]);
                    acc[i * 2 + 1] = fmaf(wk, f.y, acc[i * 2 + 1]);
                }
            }
        } else {
            for (int k = 0; k < top_k; ++k) {
                uint4 raw = ld_cs_u4(y_perm_v + static_cast<size_t>(s_k[k]) * D8 + d8);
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
        }
        BF16x8 out_v;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_v.p[i] = __float22bfloat162_rn(make_float2(acc[i * 2 + 0], acc[i * 2 + 1]));
        }
        uint4 out_raw;
        std::memcpy(&out_raw, &out_v, sizeof(out_raw));
        st_cs_u4(y_out_v + d8, out_raw);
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

/* 1 CTA (256 threads = 8 warps) per token t for top_k == 8, D <= 4096:
 *   - Loads dY[t, :] ONCE into smem (8 KB max) so dY is never re-read from HBM
 *     even when BT * D * 2 > L2 (e.g., 75.5 MB > 50 MB L2 on H200).
 *   - Warp k streams Y_perm[s_k[k], :] (__ldg) & dY_perm[s_k[k], :] (st.cs),
 *     keeping only 1 random row stream & ~32 regs/thread per warp (100% occupancy).
 */
__global__ void __launch_bounds__(256) k_moe_scatter_combine_bwd_cta8(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ Y_perm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ dY_perm,
    float* __restrict__ d_topk_weights,
    int BT,
    int D8
) {
    __shared__ __align__(16) uint4 s_dy[512]; /* fits up to D = 4096 */
    const int t = blockIdx.x;
    if (t >= BT) return;
    const int k = threadIdx.x >> 5;   /* 0..7 */
    const int lane = threadIdx.x & 31;

    const uint4* dy_row = reinterpret_cast<const uint4*>(dY) + static_cast<size_t>(t) * D8;
    for (int d8 = threadIdx.x; d8 < D8; d8 += 256) {
        s_dy[d8] = __ldg(dy_row + d8);
    }
    __syncthreads();

    const float wk = __ldg(topk_weights + static_cast<size_t>(t) * 8 + k);
    const int32_t sk = __ldg(perm_slot_of_tk + static_cast<size_t>(t) * 8 + k);
    const uint4* yp_row = reinterpret_cast<const uint4*>(Y_perm) + static_cast<size_t>(sk) * D8;
    uint4* dyp_row = reinterpret_cast<uint4*>(dY_perm) + static_cast<size_t>(sk) * D8;

    float dot = 0.0f;
    for (int d8 = lane; d8 < D8; d8 += 32) {
        uint4 dy_raw = s_dy[d8];
        uint4 yp_raw = __ldg(yp_row + d8);
        BF16x8 dy8, yp8, dyp8;
        std::memcpy(&dy8, &dy_raw, sizeof(dy8));
        std::memcpy(&yp8, &yp_raw, sizeof(yp8));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 df = __bfloat1622float2(dy8.p[i]);
            float2 yf = __bfloat1622float2(yp8.p[i]);
            dot = fmaf(df.x, yf.x, dot);
            dot = fmaf(df.y, yf.y, dot);
            dyp8.p[i] = __float22bfloat162_rn(make_float2(wk * df.x, wk * df.y));
        }
        uint4 dyp_raw;
        std::memcpy(&dyp_raw, &dyp8, sizeof(dyp_raw));
        st_cs_u4(dyp_row + d8, dyp_raw);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        d_topk_weights[static_cast<size_t>(t) * 8 + k] = dot;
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
                st_cs_u4(dy_perm_v + idx, dyp_raw);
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

template <int TOP_K>
__global__ void k_moe_gather_bwd_vec8(
    const __nv_bfloat16* __restrict__ dX_perm,
    const int32_t* __restrict__ perm_slot_of_tk,
    __nv_bfloat16* __restrict__ dX,
    int BT,
    int D8,
    int top_k_arg
) {
    const int top_k = (TOP_K > 0) ? TOP_K : top_k_arg;
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * warps_per_block + warp_in_block;
    if (t >= BT) return;

    int32_t s_k[kMaxTopK];
    const int32_t my_s = (lane < top_k) ? __ldg(perm_slot_of_tk + static_cast<size_t>(t) * top_k + lane) : 0;
    #pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (TOP_K == 8 || k < top_k) s_k[k] = __shfl_sync(0xffffffffu, my_s, k);
    }

    const uint4* dxp_v = reinterpret_cast<const uint4*>(dX_perm);
    uint4* dx_out_v = reinterpret_cast<uint4*>(dX) + static_cast<size_t>(t) * D8;

    for (int d8 = lane; d8 < D8; d8 += 32) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if constexpr (TOP_K == 8) {
            uint4 r0 = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[0]) * D8 + d8);
            uint4 r1 = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[1]) * D8 + d8);
            uint4 r2 = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[2]) * D8 + d8);
            uint4 r3 = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[3]) * D8 + d8);
            uint4 rb[4] = {r0, r1, r2, r3};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                BF16x8 v;
                std::memcpy(&v, &rb[k], sizeof(v));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(v.p[i]);
                    acc[i * 2 + 0] += f.x;
                    acc[i * 2 + 1] += f.y;
                }
            }
            uint4 r4 = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[4]) * D8 + d8);
            uint4 r5 = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[5]) * D8 + d8);
            uint4 r6 = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[6]) * D8 + d8);
            uint4 r7 = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[7]) * D8 + d8);
            uint4 rc[4] = {r4, r5, r6, r7};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                BF16x8 v;
                std::memcpy(&v, &rc[k], sizeof(v));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(v.p[i]);
                    acc[i * 2 + 0] += f.x;
                    acc[i * 2 + 1] += f.y;
                }
            }
        } else {
            for (int k = 0; k < top_k; ++k) {
                uint4 raw = ld_cs_u4(dxp_v + static_cast<size_t>(s_k[k]) * D8 + d8);
                BF16x8 v;
                std::memcpy(&v, &raw, sizeof(v));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(v.p[i]);
                    acc[i * 2 + 0] += f.x;
                    acc[i * 2 + 1] += f.y;
                }
            }
        }
        BF16x8 out_v;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out_v.p[i] = __float22bfloat162_rn(make_float2(acc[i * 2 + 0], acc[i * 2 + 1]));
        }
        uint4 out_raw;
        std::memcpy(&out_raw, &out_v, sizeof(out_raw));
        st_cs_u4(dx_out_v + d8, out_raw);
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
                epilogue_empty_expert_dw<kGemmBM, kGemmBN, true>(dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
            } else {
                epilogue_empty_expert_dw<kGemmBM, kGemmBN, false>(dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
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

__global__ void k_moe_grouped_gemm_fwd_gather_scalar(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ perm_tok,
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
        const int src_row = __ldg(perm_tok + row);
        const __nv_bfloat16* x_row = X + static_cast<size_t>(src_row) * K;
        const __nv_bfloat16* w_row = W + (static_cast<size_t>(e) * N + n) * K;
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc = fmaf(__bfloat162float(__ldg(x_row + k)), __bfloat162float(__ldg(w_row + k)), acc);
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

__global__ void k_moe_grouped_gemm_bwd_dw_gather_scalar(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ perm_tok,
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
            const int src_row = __ldg(perm_tok + row);
            float dy = __bfloat162float(__ldg(dY_perm + static_cast<size_t>(row) * N + n));
            float x  = __bfloat162float(__ldg(X + static_cast<size_t>(src_row) * K + k));
            acc = fmaf(dy, x, acc);
        }
        if (off0 >= off1 && beta == 1.0f) continue;
        if (beta != 0.0f) {
            acc = fmaf(beta, __bfloat162float(dW[idx]), acc);
        }
        dW[idx] = __float2bfloat16_rn(acc);
    }
}

/* ===========================================================================
 * 4. Aux-Loss-Free Expert Bias Update (DeepSeek-V3 / Model-1)
 * =========================================================================== */

__global__ void k_moe_update_expert_bias(
    float* __restrict__ expert_bias,
    const int32_t* __restrict__ expert_counts,
    int BT,
    int E,
    int top_k,
    float gamma,
    float max_abs_bias
) {
    const int e = threadIdx.x;
    if (e >= E) return;
    const float target = __fdiv_rn(
        static_cast<float>(static_cast<int64_t>(BT) * static_cast<int64_t>(top_k)),
        static_cast<float>(E));
    const float count = static_cast<float>(__ldg(expert_counts + e));
    const float delta = (count < target) ? gamma : ((count > target) ? -gamma : 0.0f);
    float b = expert_bias[e] + delta;
    if (max_abs_bias > 0.0f) {
        b = fminf(fmaxf(b, -max_abs_bias), max_abs_bias);
    }
    expert_bias[e] = b;
}

/* ===========================================================================
 * 5. Vectorized FP8 E4M3 Quantization & Persistent Grouped FP8 GEMM Kernels
 * =========================================================================== */

__device__ __forceinline__ float bf16x8_amax(uint4 r) {
    BF16x8 v;
    std::memcpy(&v, &r, sizeof(v));
    __nv_bfloat162 m = __habs2(v.p[0]);
    m = __hmax2(m, __habs2(v.p[1]));
    m = __hmax2(m, __habs2(v.p[2]));
    m = __hmax2(m, __habs2(v.p[3]));
    float2 f = __bfloat1622float2(m);
    return fmaxf(f.x, f.y);
}

__device__ __forceinline__ uint2 bf16x8_to_fp8x8(uint4 r, float inv_scale) {
    BF16x8 v;
    std::memcpy(&v, &r, sizeof(v));
    float2 f0 = __bfloat1622float2(v.p[0]);
    float2 f1 = __bfloat1622float2(v.p[1]);
    float2 f2 = __bfloat1622float2(v.p[2]);
    float2 f3 = __bfloat1622float2(v.p[3]);
    uint2 q;
    q.x = pack_e4m3x4(f0.x * inv_scale, f0.y * inv_scale,
                      f1.x * inv_scale, f1.y * inv_scale);
    q.y = pack_e4m3x4(f2.x * inv_scale, f2.y * inv_scale,
                      f3.x * inv_scale, f3.y * inv_scale);
    return q;
}

template <int MAX_U4, bool CACHE_SRC = false>
__device__ __forceinline__ void quant_row_bf16_to_fp8_warp(
    const __nv_bfloat16* __restrict__ src_row,
    uint8_t* __restrict__ dst_row,
    float* __restrict__ scale_out,
    int cols8,
    int lane
) {
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
    uint2* dst_u2 = reinterpret_cast<uint2*>(dst_row);

    if constexpr (MAX_U4 > 0) {
        uint4 raw[MAX_U4];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_U4; ++i) {
            const int c8 = lane + (i << 5);
            if (c8 < cols8) {
                uint4 r = CACHE_SRC ? __ldg(src_u4 + c8) : ld_cs_u4(src_u4 + c8);
                raw[i] = r;
                amax = fmaxf(amax, bf16x8_amax(r));
            }
        }
        amax = warp_reduce_max(amax);
        const bool nonzero = (amax > kFp8MinAmax);
        const float scale = nonzero ? __fdiv_rn(amax, kFp8E4m3Max) : 1.0f;
        const float inv_scale = nonzero ? __fdiv_rn(kFp8E4m3Max, amax) : 0.0f;
        if (lane == 0) *scale_out = scale;

        #pragma unroll
        for (int i = 0; i < MAX_U4; ++i) {
            const int c8 = lane + (i << 5);
            if (c8 < cols8) {
                dst_u2[c8] = bf16x8_to_fp8x8(raw[i], inv_scale);
            }
        }
    } else {
        float amax = 0.0f;
        for (int c8 = lane; c8 < cols8; c8 += 32) {
            uint4 r = __ldg(src_u4 + c8);
            amax = fmaxf(amax, bf16x8_amax(r));
        }
        amax = warp_reduce_max(amax);
        const bool nonzero = (amax > kFp8MinAmax);
        const float scale = nonzero ? __fdiv_rn(amax, kFp8E4m3Max) : 1.0f;
        const float inv_scale = nonzero ? __fdiv_rn(kFp8E4m3Max, amax) : 0.0f;
        if (lane == 0) *scale_out = scale;

        for (int c8 = lane; c8 < cols8; c8 += 32) {
            uint4 r = CACHE_SRC ? __ldg(src_u4 + c8) : ld_cs_u4(src_u4 + c8);
            dst_u2[c8] = bf16x8_to_fp8x8(r, inv_scale);
        }
    }
}

/* Fused per-row quantizer for X_perm (or gathered X[perm_tok[row]]) and W in one launch. */
template <int MAX_U4, bool GATHER_X>
__global__ void k_moe_quant_two_rowmajor(
    const __nv_bfloat16* __restrict__ A_bf16,
    const int32_t* __restrict__ perm_tok,
    uint8_t* __restrict__ A_fp8,
    float* __restrict__ A_scale,
    int rows_a,
    const __nv_bfloat16* __restrict__ B_bf16,
    uint8_t* __restrict__ B_fp8,
    float* __restrict__ B_scale,
    int rows_b,
    int cols
) {
    const int warps_per_block = blockDim.x >> 5;
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;
    const int total_rows = rows_a + rows_b;
    const int cols8 = cols >> 3;
    (void)cols8;
    const size_t row_elems = static_cast<size_t>(cols);

    for (int row = global_warp; row < total_rows; row += total_warps) {
        if (row < rows_a) {
            const int src_row = GATHER_X ? __ldg(perm_tok + row) : row;
            const size_t src_off = static_cast<size_t>(src_row) * row_elems;
            const size_t dst_off = static_cast<size_t>(row) * row_elems;
            quant_row_bf16_to_fp8_warp<MAX_U4, GATHER_X>(
                A_bf16 + src_off, A_fp8 + dst_off, A_scale + row, cols8, lane);
        } else {
            const int b_row = row - rows_a;
            const size_t off = static_cast<size_t>(b_row) * row_elems;
            quant_row_bf16_to_fp8_warp<MAX_U4, false>(
                B_bf16 + off, B_fp8 + off, B_scale + b_row, cols8, lane);
        }
    }
}

/* Single-pass register-cached CTA-per-row quantizer for 1024 < cols <= 4096
 * (exact 1 uint4/thread at THREADS=288 for Inkling-2 K=2304 -> 1 HBM read!).
 * Supports fused gather (GATHER_X=true) so X_bf16[perm_tok[row]] stays in L2.
 */
template <int THREADS, int U4_PER_THREAD, bool GATHER_X>
__global__ void __launch_bounds__(THREADS) k_moe_quant_two_cta1pass(
    const __nv_bfloat16* __restrict__ A_bf16,
    const int32_t* __restrict__ perm_tok,
    uint8_t* __restrict__ A_fp8,
    float* __restrict__ A_scale,
    int rows_a,
    const __nv_bfloat16* __restrict__ B_bf16,
    uint8_t* __restrict__ B_fp8,
    float* __restrict__ B_scale,
    int rows_b,
    int cols
) {
    constexpr int NUM_WARPS = THREADS >> 5;
    __shared__ float smem_wmax[NUM_WARPS];
    __shared__ float smem_inv;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total_rows = rows_a + rows_b;
    const int cols8 = cols >> 3;
    (void)cols8;
    const size_t row_elems = static_cast<size_t>(cols);

    for (int row = blockIdx.x; row < total_rows; row += gridDim.x) {
        const bool is_a = (row < rows_a);
        const int src_row = is_a ? (GATHER_X ? __ldg(perm_tok + row) : row) : (row - rows_a);
        const int dst_row = is_a ? row : (row - rows_a);
        const uint4* src_u4 = reinterpret_cast<const uint4*>(
            (is_a ? A_bf16 : B_bf16) + static_cast<size_t>(src_row) * row_elems);
        uint2* dst_u2 = reinterpret_cast<uint2*>(
            (is_a ? A_fp8 : B_fp8) + static_cast<size_t>(dst_row) * row_elems);
        float* scale_out = (is_a ? A_scale : B_scale) + dst_row;

        uint4 raw[U4_PER_THREAD];
        float amax = 0.0f;
        if constexpr (THREADS == 288 && U4_PER_THREAD == 1) {
            /* Exact fast path for cols == 2304 (cols8 == 288): cache gathered X in L2, stream W / X_perm. */
            uint4 r = (GATHER_X && is_a) ? __ldg(src_u4 + tid) : ld_cs_u4(src_u4 + tid);
            raw[0] = r;
            amax = bf16x8_amax(r);
        } else {
            #pragma unroll
            for (int i = 0; i < U4_PER_THREAD; ++i) {
                const int c8 = tid + i * THREADS;
                if (c8 < cols8) {
                    uint4 r = (GATHER_X && is_a) ? __ldg(src_u4 + c8) : ld_cs_u4(src_u4 + c8);
                    raw[i] = r;
                    amax = fmaxf(amax, bf16x8_amax(r));
                }
            }
        }

        amax = warp_reduce_max(amax);
        if (lane == 0) smem_wmax[warp] = amax;
        __syncthreads();

        if (warp == 0) {
            float m = (lane < NUM_WARPS) ? smem_wmax[lane] : 0.0f;
            m = warp_reduce_max(m);
            if (lane == 0) {
                const bool nonzero = (m > kFp8MinAmax);
                *scale_out = nonzero ? __fdiv_rn(m, kFp8E4m3Max) : 1.0f;
                smem_inv = nonzero ? __fdiv_rn(kFp8E4m3Max, m) : 0.0f;
            }
        }
        __syncthreads();

        const float inv_scale = smem_inv;
        if constexpr (THREADS == 288 && U4_PER_THREAD == 1) {
            dst_u2[tid] = bf16x8_to_fp8x8(raw[0], inv_scale);
        } else {
            #pragma unroll
            for (int i = 0; i < U4_PER_THREAD; ++i) {
                const int c8 = tid + i * THREADS;
                if (c8 < cols8) {
                    dst_u2[c8] = bf16x8_to_fp8x8(raw[i], inv_scale);
                }
            }
        }
        __syncthreads();
    }
}

/* Fused bwd_dx quantizer:
 *   - First wt_blocks CTAs transpose-quantize W[e, N, K] -> W_t_fp8[e, K, N]
 *     with per-input-col scale sw_t[e, K] (1 CTA per (e, k_tile=32), zero atomics).
 *     Pass 1 keeps W[e, :, k0:k0+32] compact in L1/L2 (64 B/row); Pass 2 writes
 *     128-byte cache-line coalesced tiles (32 x 128 B) into W_t_fp8.
 *   - Remaining dy_blocks CTAs per-row quantize dY_perm[total_tokens, N].
 * Precondition: (N & 15) == 0, (K & 31) == 0.
 */
template <int DY_MAX_U4>
__global__ void k_moe_quant_dy_and_wt(
    const __nv_bfloat16* __restrict__ dY_bf16,
    uint8_t* __restrict__ dY_fp8,
    float* __restrict__ s_dy,
    int total_tokens,
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_t_fp8,
    float* __restrict__ sw_t,
    int E,
    int N,
    int K,
    int wt_blocks
) {
    constexpr int TK = 32;
    constexpr int THREADS_PER_ROW = 4;  /* TK / 8 */
    constexpr int ROWS_PER_ITER   = 64; /* 256 / 4 */
    constexpr int T_STRIDE        = 132; /* 128 B payload + 4 B pad -> bank shift 33%32=1 */

    union __align__(16) SmemWt {
        float col[ROWS_PER_ITER][TK + 1]; /* 8,448 B */
        uint8_t tile[TK][T_STRIDE];       /* 4,224 B */
    };
    __shared__ SmemWt smem;
    __shared__ __align__(16) float smem_inv[TK];

    if (blockIdx.x < wt_blocks) {
        const int tid = threadIdx.x;
        const int r_local = tid >> 2;  /* 0..63 */
        const int c8 = tid & 3;        /* 0..3  */
        const int kb = c8 << 3;
        const int k_tiles = K >> 5;
        const int e = blockIdx.x / k_tiles;
        const int k_tile = blockIdx.x - e * k_tiles;
        const int k0 = k_tile << 5;

        const __nv_bfloat16* W_e = W_bf16 + static_cast<size_t>(e) * static_cast<size_t>(N) * K;
        uint8_t* Wt_e = W_t_fp8 + static_cast<size_t>(e) * static_cast<size_t>(K) * N;
        float* sw_e = sw_t + static_cast<size_t>(e) * K;

        /* Pass 1: fast bf16x2 absmax along each column (no f32 conversions inside loop). */
        __nv_bfloat162 amax2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            amax2[j] = __float2bfloat162_rn(0.0f);
        }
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
            const bool nonzero = (m > kFp8MinAmax);
            const float scale = nonzero ? __fdiv_rn(m, kFp8E4m3Max) : 1.0f;
            const float inv   = nonzero ? __fdiv_rn(kFp8E4m3Max, m) : 0.0f;
            sw_e[k0 + tid] = scale;
            smem_inv[tid] = inv;
        }
        __syncthreads();

        float inv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            inv[j] = smem_inv[kb + j];
        }

        /* Pass 2: transpose into 32x128 FP8 tile, then full 128B cache-line stores. */
        const int kl = tid >> 3;  /* 0..31 */
        const int n16 = tid & 7;  /* 0..7  */
        for (int n0 = 0; n0 < N; n0 += 128) {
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
                    uint32_t p0 = pack_e4m3x4(f0.x * inv[0], f0.y * inv[1],
                                              f1.x * inv[2], f1.y * inv[3]);
                    uint32_t p1 = pack_e4m3x4(f2.x * inv[4], f2.y * inv[5],
                                              f3.x * inv[6], f3.y * inv[7]);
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
            __syncthreads();

            const int gn = n0 + (n16 << 4);
            if (gn + 16 <= N) {
                uint4 out4;
                std::memcpy(&out4, &smem.tile[kl][n16 << 4], sizeof(out4));
                *reinterpret_cast<uint4*>(
                    Wt_e + static_cast<size_t>(k0 + kl) * N + gn) = out4;
            }
            __syncthreads();
        }
    } else {
        const int dy_blocks = gridDim.x - wt_blocks;
        const int dy_bid = blockIdx.x - wt_blocks;
        const int n8 = N >> 3;
        const size_t row_elems = static_cast<size_t>(N);
        if constexpr (DY_MAX_U4 == -1) {
            /* Cooperative 1-pass CTA-per-row for 1024 < N <= 4096 (e.g., w2 bwd_dx N=2304). */
            const int tid = threadIdx.x;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            for (int row = dy_bid; row < total_tokens; row += dy_blocks) {
                const size_t off = static_cast<size_t>(row) * row_elems;
                const uint4* src_u4 = reinterpret_cast<const uint4*>(dY_bf16 + off);
                uint2* dst_u2 = reinterpret_cast<uint2*>(dY_fp8 + off);
                uint4 raw[2];
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int c8 = tid + i * 256;
                    if (c8 < n8) {
                        uint4 r = ld_cs_u4(src_u4 + c8);
                        raw[i] = r;
                        amax = fmaxf(amax, bf16x8_amax(r));
                    }
                }
                amax = warp_reduce_max(amax);
                if (lane == 0) smem_inv[warp] = amax;
                __syncthreads();
                if (warp == 0) {
                    float m = (lane < 8) ? smem_inv[lane] : 0.0f;
                    m = warp_reduce_max(m);
                    if (lane == 0) {
                        const bool nonzero = (m > kFp8MinAmax);
                        s_dy[row] = nonzero ? __fdiv_rn(m, kFp8E4m3Max) : 1.0f;
                        smem_inv[8] = nonzero ? __fdiv_rn(kFp8E4m3Max, m) : 0.0f;
                    }
                }
                __syncthreads();
                const float inv_scale = smem_inv[8];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int c8 = tid + i * 256;
                    if (c8 < n8) {
                        dst_u2[c8] = bf16x8_to_fp8x8(raw[i], inv_scale);
                    }
                }
                __syncthreads();
            }
        } else {
            const int warps_per_block = blockDim.x >> 5;
            const int warp_in_block = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int global_warp = dy_bid * warps_per_block + warp_in_block;
            const int total_warps = dy_blocks * warps_per_block;
            for (int row = global_warp; row < total_tokens; row += total_warps) {
                const size_t off = static_cast<size_t>(row) * row_elems;
                quant_row_bf16_to_fp8_warp<DY_MAX_U4, false>(
                    dY_bf16 + off, dY_fp8 + off, s_dy + row, n8, lane);
            }
        }
    }
    (void)E;
    (void)THREADS_PER_ROW;
}

/* GPU-Dynamic Persistent PTX mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32
 * Grouped GEMM:
 *   C_bf16[off[e]:off[e+1], N_out] =
 *       (A_fp8[off[e]:off[e+1], K_red] @ B_fp8[e, N_out, K_red]^T)
 *       * (sA[off[e]:off[e+1]] outer sB[e, N_out])
 *
 * Reused identically for both fwd (N_out=N, K_red=K) and bwd_dx (N_out=K, K_red=N).
 * Static smem: 3 * (128*64 + 128*64) * 1 B = 49,152 B exact (2 CTAs/SM).
 */
template <bool FULL_NK>
__global__ void __launch_bounds__(kFp8GemmThreads, 2) k_moe_grouped_gemm_fp8_mma(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ sA_scale,
    const float* __restrict__ sB_scale,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ C_bf16,
    int E,
    int N_out,
    int K_red
) {
    struct __align__(16) SmemFp8 {
        uint8_t sA[kFp8GemmStages][kFp8GemmBM * kFp8GemmBK]; /* 24 KB */
        uint8_t sB[kFp8GemmStages][kFp8GemmBN * kFp8GemmBK]; /* 24 KB */
    };
    __shared__ SmemFp8 smem;
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(&smem.sA[0][0]);

    const int warp = threadIdx.x >> 5;
    const int warp_m = warp >> 1; /* 0..3 -> 32 rows */
    const int warp_n = warp & 1;  /* 0..1 -> 64 cols */

    const int n_tiles = (N_out + kFp8GemmBN - 1) / kFp8GemmBN;
    const int num_k_tiles = (K_red + kFp8GemmBK - 1) / kFp8GemmBK;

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
            int mt = (cur_me > 0) ? ((cur_me + kFp8GemmBM - 1) / kFp8GemmBM) : 0;
            cur_tile_end = cur_tile_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / n_tiles;
        const int n_tile = local - m_tile * n_tiles;
        const int m0 = m_tile * kFp8GemmBM;
        const int n0 = n_tile * kFp8GemmBN;
        const size_t stride_b_exp = static_cast<size_t>(N_out) * K_red;

        const uint8_t* A_e = A_fp8 + static_cast<size_t>(cur_off0) * K_red;
        const uint8_t* B_e = B_fp8 + static_cast<size_t>(cur_e) * stride_b_exp;

        auto issue_k_tile = [&](int kt, int stage) {
            const int k0 = kt * kFp8GemmBK;
            if constexpr (FULL_NK) {
                if (m0 + kFp8GemmBM <= cur_me) {
                    load_128x64_swz64b<true, true>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                } else {
                    load_128x64_swz64b<false, true>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                }
                load_128x64_swz64b<true, true>(smem.sB[stage], B_e, static_cast<size_t>(K_red), n0, N_out, k0, K_red);
            } else {
                load_128x64_swz64b<false, false>(smem.sA[stage], A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                load_128x64_swz64b<false, false>(smem.sB[stage], B_e, static_cast<size_t>(K_red), n0, N_out, k0, K_red);
            }
        };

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
                for (int n16 = 0; n16 < 4; ++n16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x32_swz64b(b0, b1, sB_cur, warp_n * 64 + n16 * 16, ks * 2);
                    #pragma unroll
                    for (int m16 = 0; m16 < 2; ++m16) {
                        mma_m16n8k32_e4m3(acc[m16][n16 * 2 + 0], a_reg[m16], b0);
                        mma_m16n8k32_e4m3(acc[m16][n16 * 2 + 1], a_reg[m16], b1);
                    }
                }
            }

            cp_async_wait<1>();
            __syncthreads();
            if (++cur_stage == kFp8GemmStages) cur_stage = 0;
        }

        cp_async_wait<0>();
        __syncthreads();

        const float* sA_e = sA_scale + cur_off0;
        const float* sB_e = sB_scale + static_cast<size_t>(cur_e) * N_out;
        __nv_bfloat16* C_e = C_bf16 + static_cast<size_t>(cur_off0) * N_out;
        const bool full_m = (m0 + kFp8GemmBM <= cur_me);
        const bool full_n = FULL_NK || (n0 + kFp8GemmBN <= N_out);
        if (full_m && full_n) {
            epilogue_store_128x128_fp8_scaled<true>(
                sC_alias, acc, sA_e, sB_e, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out);
        } else {
            epilogue_store_128x128_fp8_scaled<false>(
                sC_alias, acc, sA_e, sB_e, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out);
        }
        __syncthreads();
    }
}

/* Single-block exclusive prefix sum of 128-row-padded per-expert counts.
 * Zero host sync; m_e <= 0 maps to m_pad = 0, m_e > 0 maps to ceil_128(m_e).
 */
__global__ void k_moe_compute_pad_offsets(
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ pad_offsets,
    int E
) {
    __shared__ int32_t smem_vals[kMaxExperts];
    const int tid = threadIdx.x;
    if (tid < E) {
        int32_t m_e = __ldg(expert_offsets + tid + 1) - __ldg(expert_offsets + tid);
        smem_vals[tid] = (m_e > 0) ? ((m_e + 127) & ~127) : 0;
    } else if (tid < kMaxExperts) {
        smem_vals[tid] = 0;
    }
    __syncthreads();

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
        pad_offsets[tid] = incl - orig;
    }
    if (tid == E - 1) {
        pad_offsets[E] = incl;
    }
}

/* Fused per-expert transpose-quantizer for FP8 grouped bwd_dw:
 *   - First dy_blocks = E * cdiv(N, 32) CTAs emit dY_t_fp8[e, N, m_e_pad] + s_dy[e, N].
 *   - Next  x_blocks  = E * cdiv(K, 32) CTAs emit X_t_fp8[e, K, m_e_pad]  + s_x[e, K].
 *   - When GATHER_X == true, X reads X_bf16[perm_tok[off0 + m], :] directly and maps
 *     x_blocks as (f_tile, e) so all experts share each ~1 MB column slice hot in L2.
 *   - Both outputs are K-major along m_e_pad (multiple of 128) with exact zero padding
 *     in [m_e, m_e_pad). Precondition: (N & 15) == 0, (K & 31) == 0.
 */
template <bool GATHER_X>
__global__ void __launch_bounds__(256) k_moe_quant_dw_pair(
    const __nv_bfloat16* __restrict__ dY_perm_bf16,
    const __nv_bfloat16* __restrict__ X_bf16,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pad_offsets,
    uint8_t* __restrict__ dY_t_fp8,
    uint8_t* __restrict__ X_t_fp8,
    float* __restrict__ s_dy,
    float* __restrict__ s_x,
    int E,
    int N,
    int K,
    int dy_f_tiles,
    int x_f_tiles,
    int dy_blocks
) {
    constexpr int TK = 32;
    constexpr int T_STRIDE = 132; /* 128 B payload + 4 B pad -> bank shift 33%32=1 */

    union __align__(16) SmemDwQuant {
        float col[8][TK];         /* 1,024 B */
        uint8_t tile[TK][T_STRIDE]; /* 4,224 B */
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

    const int off0 = __ldg(expert_offsets + e);
    const int off1 = __ldg(expert_offsets + e + 1);
    const int m_e = off1 - off0;
    if (m_e <= 0) return;

    const int pad_off0 = __ldg(pad_offsets + e);
    const int pad_off1 = __ldg(pad_offsets + e + 1);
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

    /* Pass 1: vectorized bf16x2 absmax along each feature column (2x unrolled). */
    __nv_bfloat162 amax2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        amax2[j] = __float2bfloat162_rn(0.0f);
    }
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
            }
        }
        if (m < m_e) {
            const int r0 = do_gather ? __ldg(perm_tok + off0 + m) : m;
            BF16x8 v0 = load_bf16x8(src_base + static_cast<size_t>(r0) * F + f0 + kb);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                amax2[j] = __hmax2(amax2[j], __habs2(v0.p[j]));
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(amax2[j]);
        float x = f.x;
        float y = f.y;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
            y = fmaxf(y, __shfl_xor_sync(0xffffffffu, y, off));
        }
        if ((r_local & 7) == 0) {
            smem.col[warp][kb + j * 2 + 0] = x;
            smem.col[warp][kb + j * 2 + 1] = y;
        }
    }
    __syncthreads();

    if (tid < TK) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            m = fmaxf(m, smem.col[w][tid]);
        }
        const bool nonzero = (m > kFp8MinAmax);
        const float scale = nonzero ? __fdiv_rn(m, kFp8E4m3Max) : 1.0f;
        const float inv   = nonzero ? __fdiv_rn(kFp8E4m3Max, m) : 0.0f;
        if (f0 + tid < F) {
            scale_e[f0 + tid] = scale;
        }
        smem_inv[tid] = inv;
    }
    __syncthreads();

    float inv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        inv[j] = smem_inv[kb + j];
    }

    /* Pass 2: transpose [128 m, 32 f] tiles into FP8 E4M3 with zero-padded [m_e, m_e_pad),
     * then emit full 128-byte coalesced cache-line writes (8 threads x uint4 per feature row).
     */
    const int fl = tid >> 3;  /* 0..31 */
    const int m16 = tid & 7;  /* 0..7 -> 16 B each = 128 B */
    for (int m0 = 0; m0 < m_e_pad; m0 += 128) {
        if (col_ok) {
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int ml = (s << 6) + r_local;
                const int gm = m0 + ml;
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
                smem.tile[kb + 0][ml] = static_cast<uint8_t>(p0 & 0xffu);
                smem.tile[kb + 1][ml] = static_cast<uint8_t>((p0 >> 8) & 0xffu);
                smem.tile[kb + 2][ml] = static_cast<uint8_t>((p0 >> 16) & 0xffu);
                smem.tile[kb + 3][ml] = static_cast<uint8_t>((p0 >> 24) & 0xffu);
                smem.tile[kb + 4][ml] = static_cast<uint8_t>(p1 & 0xffu);
                smem.tile[kb + 5][ml] = static_cast<uint8_t>((p1 >> 8) & 0xffu);
                smem.tile[kb + 6][ml] = static_cast<uint8_t>((p1 >> 16) & 0xffu);
                smem.tile[kb + 7][ml] = static_cast<uint8_t>((p1 >> 24) & 0xffu);
            }
        }
        __syncthreads();

        if (f0 + fl < F) {
            uint4 out4;
            std::memcpy(&out4, &smem.tile[fl][m16 << 4], sizeof(out4));
            *reinterpret_cast<uint4*>(
                dst_e + static_cast<size_t>(f0 + fl) * m_e_pad + m0 + (m16 << 4)) = out4;
        }
        __syncthreads();
    }
}

/* GPU-Dynamic Persistent PTX mma.sync.m16n8k32.e4m3 Grouped bwd_dw GEMM
 * (Blackwell sm_120a / non-SM90 fallback, 48 KB static smem, 2 CTAs/SM):
 *   dW[e, N, K] = (s_dy[e, n] * s_x[e, k]) * (dY_t_fp8[e, N, m_e_pad] @ X_t_fp8[e, K, m_e_pad]^T)
 *                 + beta * dW[e, N, K]
 * Because m_e_pad is always a positive multiple of 128, inner-loop FULL_COL is always true.
 */
template <bool FULL_NK, bool HAS_BETA>
__global__ void __launch_bounds__(kFp8GemmThreads, 2) k_moe_grouped_gemm_fp8_dw_mma(
    const uint8_t* __restrict__ dY_t_fp8,
    const uint8_t* __restrict__ X_t_fp8,
    const float* __restrict__ s_dy,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pad_offsets,
    __nv_bfloat16* __restrict__ dW,
    int E,
    int N,
    int K,
    float beta
) {
    struct __align__(16) SmemFp8Dw {
        uint8_t sA[kFp8GemmStages][kFp8GemmBM * kFp8GemmBK]; /* 24 KB */
        uint8_t sB[kFp8GemmStages][kFp8GemmBN * kFp8GemmBK]; /* 24 KB */
    };
    __shared__ SmemFp8Dw smem;
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(&smem.sA[0][0]);

    const int warp = threadIdx.x >> 5;
    const int warp_n = warp >> 1; /* 0..3 -> 32 N-rows */
    const int warp_k = warp & 1;  /* 0..1 -> 64 K-cols */

    for (int tile_idx = blockIdx.x; ; tile_idx += gridDim.x) {
        const int n_tiles_0 = FULL_NK ? (N >> 7) : ((N + kFp8GemmBM - 1) / kFp8GemmBM);
        const int k_tiles_0 = FULL_NK ? (K >> 7) : ((K + kFp8GemmBN - 1) / kFp8GemmBN);
        const int total_tiles = E * n_tiles_0 * k_tiles_0;
        if (tile_idx >= total_tiles) break;

        int num_m_tiles;
        const uint8_t* dYt_e;
        const uint8_t* Xt_e;
        bool full_nk_tile_init;
        {
            const int tiles_per_exp = n_tiles_0 * k_tiles_0;
            const int e = tile_idx / tiles_per_exp;
            const int rem = tile_idx - e * tiles_per_exp;
            const int n_tile = rem / k_tiles_0;
            const int k_tile = rem - n_tile * k_tiles_0;
            const int n0 = n_tile * kFp8GemmBM;
            const int k0 = k_tile * kFp8GemmBN;
            full_nk_tile_init = FULL_NK || (n0 + kFp8GemmBM <= N && k0 + kFp8GemmBN <= K);

            const int off0 = __ldg(expert_offsets + e);
            const int off1 = __ldg(expert_offsets + e + 1);
            if (off1 - off0 <= 0) {
                __nv_bfloat16* dW_e = dW + static_cast<size_t>(e) * static_cast<size_t>(N) * K;
                if (full_nk_tile_init) {
                    epilogue_empty_expert_dw<kFp8GemmBM, kFp8GemmBN, true>(
                        dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
                } else {
                    epilogue_empty_expert_dw<kFp8GemmBM, kFp8GemmBN, false>(
                        dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
                }
                continue;
            }

            const int pad_off0 = __ldg(pad_offsets + e);
            const int pad_off1 = __ldg(pad_offsets + e + 1);
            const int m_e_pad = pad_off1 - pad_off0;
            num_m_tiles = m_e_pad >> 6;
            dYt_e = dY_t_fp8 + static_cast<size_t>(pad_off0) * N + static_cast<size_t>(n0) * m_e_pad;
            Xt_e  = X_t_fp8  + static_cast<size_t>(pad_off0) * K + static_cast<size_t>(k0) * m_e_pad;

            auto issue_init = [&](int mt, int stage) {
                const int m0 = mt * kFp8GemmBK;
                if constexpr (FULL_NK) {
                    load_128x64_swz64b<true, true>(smem.sA[stage], dYt_e, static_cast<size_t>(m_e_pad), 0, N - n0, m0, m_e_pad);
                    load_128x64_swz64b<true, true>(smem.sB[stage], Xt_e,  static_cast<size_t>(m_e_pad), 0, K - k0, m0, m_e_pad);
                } else if (full_nk_tile_init) {
                    load_128x64_swz64b<true, true>(smem.sA[stage], dYt_e, static_cast<size_t>(m_e_pad), 0, N - n0, m0, m_e_pad);
                    load_128x64_swz64b<true, true>(smem.sB[stage], Xt_e,  static_cast<size_t>(m_e_pad), 0, K - k0, m0, m_e_pad);
                } else {
                    load_128x64_swz64b<false, true>(smem.sA[stage], dYt_e, static_cast<size_t>(m_e_pad), 0, N - n0, m0, m_e_pad);
                    load_128x64_swz64b<false, true>(smem.sB[stage], Xt_e,  static_cast<size_t>(m_e_pad), 0, K - k0, m0, m_e_pad);
                }
            };
            if (0 < num_m_tiles) issue_init(0, 0);
            cp_async_commit();
            if (1 < num_m_tiles) issue_init(1, 1);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();
        }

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
                const int m_pad = num_m_tiles << 6;
                const size_t row_stride = static_cast<size_t>(m_pad);
                const int m0 = (mt + 2) * kFp8GemmBK;
                if constexpr (FULL_NK) {
                    load_128x64_swz64b<true, true>(smem.sA[nxt_load_stage], dYt_e, row_stride, 0, kFp8GemmBM, m0, m_pad);
                    load_128x64_swz64b<true, true>(smem.sB[nxt_load_stage], Xt_e,  row_stride, 0, kFp8GemmBN, m0, m_pad);
                } else if (full_nk_tile_init) {
                    load_128x64_swz64b<true, true>(smem.sA[nxt_load_stage], dYt_e, row_stride, 0, kFp8GemmBM, m0, m_pad);
                    load_128x64_swz64b<true, true>(smem.sB[nxt_load_stage], Xt_e,  row_stride, 0, kFp8GemmBN, m0, m_pad);
                } else {
                    const int nt_l = (N + kFp8GemmBM - 1) / kFp8GemmBM;
                    const int kt_l = (K + kFp8GemmBN - 1) / kFp8GemmBN;
                    const int rem_l = tile_idx % (nt_l * kt_l);
                    const int n_rem = N - (rem_l / kt_l) * kFp8GemmBM;
                    const int k_rem = K - (rem_l % kt_l) * kFp8GemmBN;
                    load_128x64_swz64b<false, true>(smem.sA[nxt_load_stage], dYt_e, row_stride, 0, n_rem, m0, m_pad);
                    load_128x64_swz64b<false, true>(smem.sB[nxt_load_stage], Xt_e,  row_stride, 0, k_rem, m0, m_pad);
                }
            }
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
                for (int k16 = 0; k16 < 4; ++k16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x32_swz64b(b0, b1, sB_cur, warp_k * 64 + k16 * 16, ms * 2);
                    #pragma unroll
                    for (int n16 = 0; n16 < 2; ++n16) {
                        mma_m16n8k32_e4m3(acc[n16][k16 * 2 + 0], a_reg[n16], b0);
                        mma_m16n8k32_e4m3(acc[n16][k16 * 2 + 1], a_reg[n16], b1);
                    }
                }
            }

            cp_async_wait<1>();
            __syncthreads();
            if (++cur_stage == kFp8GemmStages) cur_stage = 0;
        }

        cp_async_wait<0>();
        __syncthreads();

        const int n_tiles = FULL_NK ? (N >> 7) : ((N + kFp8GemmBM - 1) / kFp8GemmBM);
        const int k_tiles = FULL_NK ? (K >> 7) : ((K + kFp8GemmBN - 1) / kFp8GemmBN);
        const int tiles_per_exp = n_tiles * k_tiles;
        const int e = tile_idx / tiles_per_exp;
        const int rem = tile_idx - e * tiles_per_exp;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * kFp8GemmBM;
        const int k0 = k_tile * kFp8GemmBN;
        const bool full_nk_tile = FULL_NK || (n0 + kFp8GemmBM <= N && k0 + kFp8GemmBN <= K);
        __nv_bfloat16* dW_e = dW + static_cast<size_t>(e) * static_cast<size_t>(N) * K;
        const float* sdy_e = s_dy + static_cast<size_t>(e) * N;
        const float* sx_e  = s_x  + static_cast<size_t>(e) * K;
        if (full_nk_tile) {
            epilogue_store_128x128_fp8_scaled<true, HAS_BETA>(
                sC_alias, acc, sdy_e, sx_e, dW_e, static_cast<size_t>(K), n0, N, k0, K, beta);
        } else {
            epilogue_store_128x128_fp8_scaled<false, HAS_BETA>(
                sC_alias, acc, sdy_e, sx_e, dW_e, static_cast<size_t>(K), n0, N, k0, K, beta);
        }
        __syncthreads();
    }
}

/* ===========================================================================
 * 6. Native Hopper (sm_90a) Warp-Group WGMMA BF16 & FP8 Grouped GEMMs (Round 3)
 *    - Overlapped ring pipelines:
 *        BN=256: STAGES=4 (192 KB, 1 CTA/SM, prefetch 2, 1-barrier Ordering B)
 *        BN=128: STAGES=3 ( 96 KB, 2 CTAs/SM, prefetch 2, wgmma_wait<0> + cp_async_wait<1>)
 *    - K-major (fwd / fp8 / fp8_dw): native m64n256k16 BF16 / m64n{128,256}k32 FP8 QGMMA
 *    - MN-major (bwd_dx / bwd_dw): 2x m64n64k16 (BN=128, 2 CTAs/SM)
 *    - L2::128B cp.async prefetch hints + cache-streaming (st.global.cs.v4.u32) epilogue
 *    - Zero ldmatrix, 0 spills, 0 stack frame.
 * =========================================================================== */

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OSAI_IS_SM90A 1
#else
#define OSAI_IS_SM90A 0
#endif

#if OSAI_IS_SM90A
__device__ __forceinline__ void wgmma_fence() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

/* 64-bit Hopper WGMMA shared-memory matrix descriptor for a 128B-swizzled
 * tile panel whose base address is 1024B-aligned (base_offset == 0):
 *   - bits [13:0]:  start_addr = (cvta_shared(ptr) >> 4) & 0x3FFF (up to 256 KB)
 *   - bits [29:16]: LBO = 16 >> 4 = 1 (single 128B swizzle atom wide; ignored)
 *   - bits [45:32]: SBO = 1024 >> 4 = 64 (8 rows * 128 B/row)
 *   - bits [51:49]: base_offset = 0
 *   - bits [63:62]: layout_type = 1 (SWIZZLE_128B)
 */
__device__ __forceinline__ uint64_t wgmma_make_desc_sw128(const void* smem_ptr) {
    const uint32_t addr = smem_u32addr(smem_ptr);
    uint64_t desc = 0ull;
    desc |= static_cast<uint64_t>((addr >> 4) & 0x3FFFu);
    desc |= static_cast<uint64_t>(1u) << 16;
    desc |= static_cast<uint64_t>(64u) << 32;
    desc |= static_cast<uint64_t>(1u) << 62;
    return desc;
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n256k16_bf16_ss(
    float (&d)[128],
    uint64_t desc_a,
    uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{"
        "%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        "%8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        "%16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        "%24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        "%32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        "%40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        "%48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        "%56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        "%64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        "%72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        "%80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        "%88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        "%96,  %97,  %98,  %99,  %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123, %124, %125, %126, %127"
        "}, %128, %129, p, 1, 1, %131, %132;\n"
        "}\n"
        : "+f"(d[0]),   "+f"(d[1]),   "+f"(d[2]),   "+f"(d[3]),
          "+f"(d[4]),   "+f"(d[5]),   "+f"(d[6]),   "+f"(d[7]),
          "+f"(d[8]),   "+f"(d[9]),   "+f"(d[10]),  "+f"(d[11]),
          "+f"(d[12]),  "+f"(d[13]),  "+f"(d[14]),  "+f"(d[15]),
          "+f"(d[16]),  "+f"(d[17]),  "+f"(d[18]),  "+f"(d[19]),
          "+f"(d[20]),  "+f"(d[21]),  "+f"(d[22]),  "+f"(d[23]),
          "+f"(d[24]),  "+f"(d[25]),  "+f"(d[26]),  "+f"(d[27]),
          "+f"(d[28]),  "+f"(d[29]),  "+f"(d[30]),  "+f"(d[31]),
          "+f"(d[32]),  "+f"(d[33]),  "+f"(d[34]),  "+f"(d[35]),
          "+f"(d[36]),  "+f"(d[37]),  "+f"(d[38]),  "+f"(d[39]),
          "+f"(d[40]),  "+f"(d[41]),  "+f"(d[42]),  "+f"(d[43]),
          "+f"(d[44]),  "+f"(d[45]),  "+f"(d[46]),  "+f"(d[47]),
          "+f"(d[48]),  "+f"(d[49]),  "+f"(d[50]),  "+f"(d[51]),
          "+f"(d[52]),  "+f"(d[53]),  "+f"(d[54]),  "+f"(d[55]),
          "+f"(d[56]),  "+f"(d[57]),  "+f"(d[58]),  "+f"(d[59]),
          "+f"(d[60]),  "+f"(d[61]),  "+f"(d[62]),  "+f"(d[63]),
          "+f"(d[64]),  "+f"(d[65]),  "+f"(d[66]),  "+f"(d[67]),
          "+f"(d[68]),  "+f"(d[69]),  "+f"(d[70]),  "+f"(d[71]),
          "+f"(d[72]),  "+f"(d[73]),  "+f"(d[74]),  "+f"(d[75]),
          "+f"(d[76]),  "+f"(d[77]),  "+f"(d[78]),  "+f"(d[79]),
          "+f"(d[80]),  "+f"(d[81]),  "+f"(d[82]),  "+f"(d[83]),
          "+f"(d[84]),  "+f"(d[85]),  "+f"(d[86]),  "+f"(d[87]),
          "+f"(d[88]),  "+f"(d[89]),  "+f"(d[90]),  "+f"(d[91]),
          "+f"(d[92]),  "+f"(d[93]),  "+f"(d[94]),  "+f"(d[95]),
          "+f"(d[96]),  "+f"(d[97]),  "+f"(d[98]),  "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
          "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
          "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
          "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]),
          "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]),
          "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(desc_a), "l"(desc_b), "n"(1), "n"(TRANS_A), "n"(TRANS_B)
        : "memory"
    );
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n128k16_bf16_ss(
    float (&d)[64],
    uint64_t desc_a,
    uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{"
        "%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        "%8,  %9,  %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63"
        "}, %64, %65, p, 1, 1, %67, %68;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "n"(1), "n"(TRANS_A), "n"(TRANS_B)
        : "memory"
    );
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_bf16_ss(
    float (&d)[32],
    uint64_t desc_a,
    uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{"
        "%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        "%8,  %9,  %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31"
        "}, %32, %33, p, 1, 1, %35, %36;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(1), "n"(TRANS_A), "n"(TRANS_B)
        : "memory"
    );
}

__device__ __forceinline__ void wgmma_m64n256k32_e4m3_ss(
    float (&d)[128],
    uint64_t desc_a,
    uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
        "{"
        "%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        "%8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        "%16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        "%24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        "%32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        "%40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        "%48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        "%56,  %57,  %58,  %59,  %60,  %61,  %62,  %63,  "
        "%64,  %65,  %66,  %67,  %68,  %69,  %70,  %71,  "
        "%72,  %73,  %74,  %75,  %76,  %77,  %78,  %79,  "
        "%80,  %81,  %82,  %83,  %84,  %85,  %86,  %87,  "
        "%88,  %89,  %90,  %91,  %92,  %93,  %94,  %95,  "
        "%96,  %97,  %98,  %99,  %100, %101, %102, %103, "
        "%104, %105, %106, %107, %108, %109, %110, %111, "
        "%112, %113, %114, %115, %116, %117, %118, %119, "
        "%120, %121, %122, %123, %124, %125, %126, %127"
        "}, %128, %129, p, 1, 1;\n"
        "}\n"
        : "+f"(d[0]),   "+f"(d[1]),   "+f"(d[2]),   "+f"(d[3]),
          "+f"(d[4]),   "+f"(d[5]),   "+f"(d[6]),   "+f"(d[7]),
          "+f"(d[8]),   "+f"(d[9]),   "+f"(d[10]),  "+f"(d[11]),
          "+f"(d[12]),  "+f"(d[13]),  "+f"(d[14]),  "+f"(d[15]),
          "+f"(d[16]),  "+f"(d[17]),  "+f"(d[18]),  "+f"(d[19]),
          "+f"(d[20]),  "+f"(d[21]),  "+f"(d[22]),  "+f"(d[23]),
          "+f"(d[24]),  "+f"(d[25]),  "+f"(d[26]),  "+f"(d[27]),
          "+f"(d[28]),  "+f"(d[29]),  "+f"(d[30]),  "+f"(d[31]),
          "+f"(d[32]),  "+f"(d[33]),  "+f"(d[34]),  "+f"(d[35]),
          "+f"(d[36]),  "+f"(d[37]),  "+f"(d[38]),  "+f"(d[39]),
          "+f"(d[40]),  "+f"(d[41]),  "+f"(d[42]),  "+f"(d[43]),
          "+f"(d[44]),  "+f"(d[45]),  "+f"(d[46]),  "+f"(d[47]),
          "+f"(d[48]),  "+f"(d[49]),  "+f"(d[50]),  "+f"(d[51]),
          "+f"(d[52]),  "+f"(d[53]),  "+f"(d[54]),  "+f"(d[55]),
          "+f"(d[56]),  "+f"(d[57]),  "+f"(d[58]),  "+f"(d[59]),
          "+f"(d[60]),  "+f"(d[61]),  "+f"(d[62]),  "+f"(d[63]),
          "+f"(d[64]),  "+f"(d[65]),  "+f"(d[66]),  "+f"(d[67]),
          "+f"(d[68]),  "+f"(d[69]),  "+f"(d[70]),  "+f"(d[71]),
          "+f"(d[72]),  "+f"(d[73]),  "+f"(d[74]),  "+f"(d[75]),
          "+f"(d[76]),  "+f"(d[77]),  "+f"(d[78]),  "+f"(d[79]),
          "+f"(d[80]),  "+f"(d[81]),  "+f"(d[82]),  "+f"(d[83]),
          "+f"(d[84]),  "+f"(d[85]),  "+f"(d[86]),  "+f"(d[87]),
          "+f"(d[88]),  "+f"(d[89]),  "+f"(d[90]),  "+f"(d[91]),
          "+f"(d[92]),  "+f"(d[93]),  "+f"(d[94]),  "+f"(d[95]),
          "+f"(d[96]),  "+f"(d[97]),  "+f"(d[98]),  "+f"(d[99]),
          "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
          "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]),
          "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
          "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]),
          "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
          "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]),
          "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(desc_a), "l"(desc_b), "n"(1)
        : "memory"
    );
}

__device__ __forceinline__ void wgmma_m64n128k32_e4m3_ss(
    float (&d)[64],
    uint64_t desc_a,
    uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{"
        "%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        "%8,  %9,  %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31, "
        "%32, %33, %34, %35, %36, %37, %38, %39, "
        "%40, %41, %42, %43, %44, %45, %46, %47, "
        "%48, %49, %50, %51, %52, %53, %54, %55, "
        "%56, %57, %58, %59, %60, %61, %62, %63"
        "}, %64, %65, p, 1, 1;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "n"(1)
        : "memory"
    );
}
#endif /* OSAI_IS_SM90A */

/* Async tile loader: [ROWS rows, 64 BF16 (= 128 B)] into SWIZZLE_128B smem. */
template <int ROWS, bool FULL_ROW, bool FULL_COL>
__device__ __forceinline__ void load_ROWSx64_bf16_sw128(
    __nv_bfloat16* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    constexpr int TOTAL_VEC = ROWS * 8;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kWgmmaThreads) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        const int c8_swz = c8 ^ (r & 7);
        __nv_bfloat16* dst = smem_dst + r * 64 + (c8_swz << 3);
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if constexpr (FULL_ROW && FULL_COL) {
            cp_async_16b_l2(dst, src_base + static_cast<size_t>(g_r) * row_stride + g_c);
        } else {
            const int r_ok = FULL_ROW ? 1 : (g_r < row_lim);
            const int c_ok = FULL_COL ? 1 : (g_c + 8 <= col_lim);
            const int valid = r_ok & c_ok;
            const void* gptr = valid
                ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + g_c)
                : static_cast<const void*>(src_base);
            cp_async_16b_zero_l2(dst, gptr, valid);
        }
    }
}

/* Async tile loader: [64 K-rows, BN MN-BF16] split into BN/64 [64, 64] (8 KB)
 * single-atom SWIZZLE_128B panels so MN-major wgmma never crosses an atom boundary.
 */
template <int BN, bool FULL_ROW, bool FULL_COL>
__device__ __forceinline__ void load_64xBN_bf16_sw128(
    __nv_bfloat16* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    constexpr int VEC_PER_ROW = BN >> 3; /* 16 for BN=128, 32 for BN=256 */
    constexpr int TOTAL_VEC = 64 * VEC_PER_ROW;
    constexpr int VEC_SHIFT = (BN == 256) ? 5 : 4;
    constexpr int VEC_MASK = VEC_PER_ROW - 1;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kWgmmaThreads) {
        const int r = idx >> VEC_SHIFT;
        const int c8_full = idx & VEC_MASK;
        const int panel = c8_full >> 3; /* 0..BN/64-1 -> +4096 BF16 (+8192 B) */
        const int c8 = c8_full & 7;
        const int c8_swz = c8 ^ (r & 7);
        __nv_bfloat16* dst = smem_dst + panel * 4096 + r * 64 + (c8_swz << 3);
        const int g_r = row0 + r;
        const int g_c = col0 + (c8_full << 3);
        if constexpr (FULL_ROW && FULL_COL) {
            cp_async_16b_l2(dst, src_base + static_cast<size_t>(g_r) * row_stride + g_c);
        } else {
            const int r_ok = FULL_ROW ? 1 : (g_r < row_lim);
            const int c_ok = FULL_COL ? 1 : (g_c + 8 <= col_lim);
            const int valid = r_ok & c_ok;
            const void* gptr = valid
                ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + g_c)
                : static_cast<const void*>(src_base);
            cp_async_16b_zero_l2(dst, gptr, valid);
        }
    }
}

/* Async tile loader: [ROWS rows, 128 FP8 bytes] into SWIZZLE_128B smem. */
template <int ROWS, bool FULL_ROW, bool FULL_COL>
__device__ __forceinline__ void load_ROWSx128_u8_sw128(
    uint8_t* __restrict__ smem_dst,
    const uint8_t* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim
) {
    constexpr int TOTAL_VEC = ROWS * 8;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kWgmmaThreads) {
        const int r = idx >> 3;
        const int c16 = idx & 7;
        const int c16_swz = c16 ^ (r & 7);
        uint8_t* dst = smem_dst + r * 128 + (c16_swz << 4);
        const int g_r = row0 + r;
        const int g_c = col0 + (c16 << 4);
        if constexpr (FULL_ROW && FULL_COL) {
            cp_async_16b_l2(dst, src_base + static_cast<size_t>(g_r) * row_stride + g_c);
        } else {
            const int r_ok = FULL_ROW ? 1 : (g_r < row_lim);
            const int c_ok = FULL_COL ? 1 : (g_c + 16 <= col_lim);
            const int valid = r_ok & c_ok;
            const void* gptr = valid
                ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + g_c)
                : static_cast<const void*>(src_base);
            cp_async_16b_zero_l2(dst, gptr, valid);
        }
    }
}

/* Flush one WGMMA accumulator slice [64, N_GROUPS*8] into XOR-swizzled sC[128, BN]. */
template <int BN, int N_GROUPS>
__device__ __forceinline__ void wgmma_stage_slice_to_sc(
    __nv_bfloat16* __restrict__ sC,
    const float (&acc)[N_GROUPS * 4],
    int n_group_base
) {
    const int wg = threadIdx.x >> 7;
    const int tid_in_wg = threadIdx.x & 127;
    const int warp_in_wg = tid_in_wg >> 5;
    const int lane = tid_in_wg & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int r0 = wg * 64 + warp_in_wg * 16 + gid;
    const int r1 = r0 + 8;
    const int r_swz = r0 & 7;

    #pragma unroll
    for (int ng = 0; ng < N_GROUPS; ++ng) {
        const int c8 = n_group_base + ng;
        const int c8_swz = c8 ^ r_swz;
        *reinterpret_cast<uint32_t*>(sC + r0 * BN + (c8_swz << 3) + tid * 2) =
            pack_bf16x2(acc[ng * 4 + 0], acc[ng * 4 + 1]);
        *reinterpret_cast<uint32_t*>(sC + r1 * BN + (c8_swz << 3) + tid * 2) =
            pack_bf16x2(acc[ng * 4 + 2], acc[ng * 4 + 3]);
    }
}

template <int BN, bool FULL_MN, bool HAS_BETA>
__device__ __forceinline__ void wgmma_flush_sc_to_gmem(
    const __nv_bfloat16* __restrict__ sC,
    __nv_bfloat16* __restrict__ dst_base,
    size_t dst_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim,
    float beta
) {
    constexpr int VEC_PER_ROW = BN >> 3; /* 16 for BN=128, 32 for BN=256 */
    constexpr int VEC_SHIFT = (BN == 256) ? 5 : 4;
    constexpr int VEC_MASK = VEC_PER_ROW - 1;
    constexpr int TOTAL_VEC = 128 * VEC_PER_ROW;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kWgmmaThreads) {
        const int r = idx >> VEC_SHIFT;
        const int c8 = idx & VEC_MASK;
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if (!FULL_MN && (g_r >= row_lim || g_c + 8 > col_lim)) continue;
        const int c8_swz = c8 ^ (r & 7);
        uint4 v = *reinterpret_cast<const uint4*>(sC + r * BN + (c8_swz << 3));
        __nv_bfloat16* gptr = dst_base + static_cast<size_t>(g_r) * dst_stride + g_c;
        if constexpr (HAS_BETA) {
            uint4 old_raw = ld_cs_u4(reinterpret_cast<const uint4*>(gptr));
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
        st_cs_u4(reinterpret_cast<uint4*>(gptr), v);
    }
}

template <int BN, bool FULL_MN, bool HAS_BETA = false>
__device__ __forceinline__ void epilogue_store_128xBN_wgmma_fp8_scaled(
    __nv_bfloat16* __restrict__ sC,
    const float (&acc)[BN / 2],
    const float* __restrict__ sA_scale,
    const float* __restrict__ sB_scale,
    __nv_bfloat16* __restrict__ dst_base,
    size_t dst_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim,
    float beta = 0.0f
) {
    constexpr int N_GROUPS = BN >> 3; /* 16 for BN=128, 32 for BN=256 */
    const int wg = threadIdx.x >> 7;
    const int tid_in_wg = threadIdx.x & 127;
    const int warp_in_wg = tid_in_wg >> 5;
    const int lane = tid_in_wg & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int r0 = wg * 64 + warp_in_wg * 16 + gid;
    const int r1 = r0 + 8;
    const int r_swz = r0 & 7;
    const int g_r0 = row0 + r0;
    const int g_r1 = g_r0 + 8;
    const float sa0 = (FULL_MN || g_r0 < row_lim) ? __ldg(sA_scale + g_r0) : 0.0f;
    const float sa1 = (FULL_MN || g_r1 < row_lim) ? __ldg(sA_scale + g_r1) : 0.0f;

    #pragma unroll
    for (int ng = 0; ng < N_GROUPS; ++ng) {
        const int g_c = col0 + (ng << 3) + tid * 2;
        const float2 sb = (FULL_MN || g_c < col_lim)
            ? __ldg(reinterpret_cast<const float2*>(sB_scale + g_c))
            : make_float2(0.0f, 0.0f);
        const int c8_swz = ng ^ r_swz;
        *reinterpret_cast<uint32_t*>(sC + r0 * BN + (c8_swz << 3) + tid * 2) =
            pack_bf16x2(acc[ng * 4 + 0] * (sa0 * sb.x),
                        acc[ng * 4 + 1] * (sa0 * sb.y));
        *reinterpret_cast<uint32_t*>(sC + r1 * BN + (c8_swz << 3) + tid * 2) =
            pack_bf16x2(acc[ng * 4 + 2] * (sa1 * sb.x),
                        acc[ng * 4 + 3] * (sa1 * sb.y));
    }
    __syncthreads();
    wgmma_flush_sc_to_gmem<BN, FULL_MN, HAS_BETA>(sC, dst_base, dst_stride, row0, row_lim, col0, col_lim, beta);
}

/* ---- Hopper Kernel A: Forward BF16 WGMMA m64n{128,256}k16 ---- */
template <int BN, bool FULL_NK>
__global__ void __launch_bounds__(kWgmmaThreads, (BN == 256) ? 1 : 2) k_moe_grouped_gemm_fwd_wgmma(
    const __nv_bfloat16* __restrict__ X_perm,
    const __nv_bfloat16* __restrict__ W,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ Y_perm,
    int E,
    int N,
    int K
) {
#if OSAI_IS_SM90A
    constexpr int STAGES = (BN == 256) ? kWgmmaStages256 : kWgmmaStages128;
    constexpr int PREFETCH = 2; /* 2 tiles in flight for both S=3 (BN=128) and S=4 (BN=256) */
    constexpr int STAGE_B_BYTES = (BN == 256) ? (2 * kWgmmaStageABytes) : kWgmmaStageABytes;
    constexpr int ALL_A_BYTES = STAGES * kWgmmaStageABytes;
    constexpr int ACC_LEN = BN / 2; /* 64 for BN=128, 128 for BN=256 */

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    const int wg = threadIdx.x >> 7;
    const int wg_a_byte_off = wg * 8192;

    const int n_tiles = (N + BN - 1) / BN;
    const int num_k_tiles = (K + kWgmmaBf16BK - 1) / kWgmmaBf16BK;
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
            int mt = (cur_me > 0) ? ((cur_me + kWgmmaBM - 1) / kWgmmaBM) : 0;
            cur_tile_end = cur_tile_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / n_tiles;
        const int n_tile = local - m_tile * n_tiles;
        const int m0 = m_tile * kWgmmaBM;
        const int n0 = n_tile * BN;
        const bool full_m = (m0 + kWgmmaBM <= cur_me);
        const bool full_n = FULL_NK || (n0 + BN <= N);

        const __nv_bfloat16* X_e = X_perm + static_cast<size_t>(cur_off0) * K;
        const __nv_bfloat16* W_e = W + static_cast<size_t>(cur_e) * stride_w_exp;
        __nv_bfloat16* Y_e = Y_perm + static_cast<size_t>(cur_off0) * N;

        auto issue_k_tile = [&](int kt, int stage) {
            const int k0 = kt * kWgmmaBf16BK;
            __nv_bfloat16* sA_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + stage * kWgmmaStageABytes);
            __nv_bfloat16* sB_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + ALL_A_BYTES + stage * STAGE_B_BYTES);
            if constexpr (FULL_NK) {
                if (full_m) {
                    load_ROWSx64_bf16_sw128<kWgmmaBM, true, true>(sA_dst, X_e, static_cast<size_t>(K), m0, cur_me, k0, K);
                } else {
                    load_ROWSx64_bf16_sw128<kWgmmaBM, false, true>(sA_dst, X_e, static_cast<size_t>(K), m0, cur_me, k0, K);
                }
                load_ROWSx64_bf16_sw128<BN, true, true>(sB_dst, W_e, static_cast<size_t>(K), n0, N, k0, K);
            } else {
                load_ROWSx64_bf16_sw128<kWgmmaBM, false, false>(sA_dst, X_e, static_cast<size_t>(K), m0, cur_me, k0, K);
                load_ROWSx64_bf16_sw128<BN, false, false>(sB_dst, W_e, static_cast<size_t>(K), n0, N, k0, K);
            }
        };

        #pragma unroll
        for (int p = 0; p < PREFETCH; ++p) {
            if (p < num_k_tiles) issue_k_tile(p, p);
            cp_async_commit();
        }
        cp_async_wait<PREFETCH - 1>();
        __syncthreads();

        float acc[ACC_LEN];
        #pragma unroll
        for (int i = 0; i < ACC_LEN; ++i) acc[i] = 0.0f;

        int cur_stage = 0;
        int nxt_stage = PREFETCH;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const uint64_t desc_a_base = wgmma_make_desc_sw128(smem_raw + cur_stage * kWgmmaStageABytes + wg_a_byte_off);
            const uint64_t desc_b_base = wgmma_make_desc_sw128(smem_raw + ALL_A_BYTES + cur_stage * STAGE_B_BYTES);

            /* BN=256 (STAGES=4): Ordering B 1-barrier ring (wgmma_wait<1> + cp_async_wait<1>).
             * BN=128 (STAGES=3): Round-1 prefetch-2 pipeline (wgmma_wait<0> + cp_async_wait<1>). */
            wgmma_fence();
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if constexpr (BN == 256) {
                    wgmma_m64n256k16_bf16_ss<0, 0>(acc, desc_a_base + ks * 2ull, desc_b_base + ks * 2ull);
                } else {
                    wgmma_m64n128k16_bf16_ss<0, 0>(acc, desc_a_base + ks * 2ull, desc_b_base + ks * 2ull);
                }
            }
            wgmma_commit_group();

            if (kt + PREFETCH < num_k_tiles) {
                issue_k_tile(kt + PREFETCH, nxt_stage);
            }
            cp_async_commit();

            if constexpr (BN == 256) {
                wgmma_wait_group<1>();
            } else {
                wgmma_wait_group<0>();
            }
            cp_async_wait<PREFETCH - 1>();
            __syncthreads();

            if (++cur_stage == STAGES) cur_stage = 0;
            if (++nxt_stage == STAGES) nxt_stage = 0;
        }

        wgmma_wait_group<0>();
        cp_async_wait<0>();
        __syncthreads();

        wgmma_stage_slice_to_sc<BN, BN / 8>(sC_alias, acc, 0);
        __syncthreads();
        if (full_m && full_n) {
            wgmma_flush_sc_to_gmem<BN, true, false>(sC_alias, Y_e, static_cast<size_t>(N), m0, cur_me, n0, N, 0.0f);
        } else {
            wgmma_flush_sc_to_gmem<BN, false, false>(sC_alias, Y_e, static_cast<size_t>(N), m0, cur_me, n0, N, 0.0f);
        }
        __syncthreads();
    }
#else
    (void)X_perm; (void)W; (void)expert_offsets; (void)Y_perm; (void)E; (void)N; (void)K;
#endif
}

/* ---- Hopper Kernel B: Backward dX BF16 WGMMA (BN/64)x m64n64k16 ---- */
template <int BN, bool FULL_NK>
__global__ void __launch_bounds__(kWgmmaThreads, (BN == 256) ? 1 : 2) k_moe_grouped_gemm_bwd_dx_wgmma(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ W,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ dX_perm,
    int E,
    int N,
    int K
) {
#if OSAI_IS_SM90A
    constexpr int STAGES = (BN == 256) ? kWgmmaStages256 : kWgmmaStages128;
    constexpr int PREFETCH = 2;
    constexpr int STAGE_B_BYTES = (BN == 256) ? (2 * kWgmmaStageABytes) : kWgmmaStageABytes;
    constexpr int ALL_A_BYTES = STAGES * kWgmmaStageABytes;
    constexpr int N_PANELS = BN / 64; /* 2 for BN=128, 4 for BN=256 */

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    const int wg = threadIdx.x >> 7;
    const int wg_a_byte_off = wg * 8192;

    const int k_tiles = (K + BN - 1) / BN;
    const int num_n_tiles = (N + kWgmmaBf16BK - 1) / kWgmmaBf16BK;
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
            int mt = (cur_me > 0) ? ((cur_me + kWgmmaBM - 1) / kWgmmaBM) : 0;
            cur_tile_end = cur_tile_base + mt * k_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / k_tiles;
        const int k_tile = local - m_tile * k_tiles;
        const int m0 = m_tile * kWgmmaBM;
        const int k0 = k_tile * BN;
        const bool full_m = (m0 + kWgmmaBM <= cur_me);
        const bool full_k = FULL_NK || (k0 + BN <= K);

        const __nv_bfloat16* dY_e = dY_perm + static_cast<size_t>(cur_off0) * N;
        const __nv_bfloat16* W_e = W + static_cast<size_t>(cur_e) * stride_w_exp;
        __nv_bfloat16* dX_e = dX_perm + static_cast<size_t>(cur_off0) * K;

        auto issue_n_tile = [&](int nt, int stage) {
            const int n0 = nt * kWgmmaBf16BK;
            __nv_bfloat16* sA_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + stage * kWgmmaStageABytes);
            __nv_bfloat16* sB_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + ALL_A_BYTES + stage * STAGE_B_BYTES);
            if constexpr (FULL_NK) {
                if (full_m) {
                    load_ROWSx64_bf16_sw128<kWgmmaBM, true, true>(sA_dst, dY_e, static_cast<size_t>(N), m0, cur_me, n0, N);
                } else {
                    load_ROWSx64_bf16_sw128<kWgmmaBM, false, true>(sA_dst, dY_e, static_cast<size_t>(N), m0, cur_me, n0, N);
                }
                load_64xBN_bf16_sw128<BN, true, true>(sB_dst, W_e, static_cast<size_t>(K), n0, N, k0, K);
            } else {
                load_ROWSx64_bf16_sw128<kWgmmaBM, false, false>(sA_dst, dY_e, static_cast<size_t>(N), m0, cur_me, n0, N);
                load_64xBN_bf16_sw128<BN, false, false>(sB_dst, W_e, static_cast<size_t>(K), n0, N, k0, K);
            }
        };

        #pragma unroll
        for (int p = 0; p < PREFETCH; ++p) {
            if (p < num_n_tiles) issue_n_tile(p, p);
            cp_async_commit();
        }
        cp_async_wait<PREFETCH - 1>();
        __syncthreads();

        float acc[N_PANELS][32];
        #pragma unroll
        for (int p = 0; p < N_PANELS; ++p) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) acc[p][i] = 0.0f;
        }

        int cur_stage = 0;
        int nxt_stage = PREFETCH;
        for (int nt = 0; nt < num_n_tiles; ++nt) {
            const uint8_t* sB_cur = smem_raw + ALL_A_BYTES + cur_stage * STAGE_B_BYTES;
            const uint64_t desc_a_base = wgmma_make_desc_sw128(smem_raw + cur_stage * kWgmmaStageABytes + wg_a_byte_off);
            const uint64_t desc_b_base = wgmma_make_desc_sw128(sB_cur);

            wgmma_fence();
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const uint64_t da = desc_a_base + ns * 2ull;
                const uint64_t step_b = ns * 128ull; /* 16 rows * 128 B = 2048 B >> 4 */
                #pragma unroll
                for (int p = 0; p < N_PANELS; ++p) {
                    wgmma_m64n64k16_bf16_ss<0, 1>(acc[p], da, desc_b_base + p * 512ull + step_b);
                }
            }
            wgmma_commit_group();

            if (nt + PREFETCH < num_n_tiles) {
                issue_n_tile(nt + PREFETCH, nxt_stage);
            }
            cp_async_commit();

            if constexpr (BN == 256) {
                wgmma_wait_group<1>();
            } else {
                wgmma_wait_group<0>();
            }
            cp_async_wait<PREFETCH - 1>();
            __syncthreads();

            if (++cur_stage == STAGES) cur_stage = 0;
            if (++nxt_stage == STAGES) nxt_stage = 0;
        }

        wgmma_wait_group<0>();
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < N_PANELS; ++p) {
            wgmma_stage_slice_to_sc<BN, 8>(sC_alias, acc[p], p * 8);
        }
        __syncthreads();
        if (full_m && full_k) {
            wgmma_flush_sc_to_gmem<BN, true, false>(sC_alias, dX_e, static_cast<size_t>(K), m0, cur_me, k0, K, 0.0f);
        } else {
            wgmma_flush_sc_to_gmem<BN, false, false>(sC_alias, dX_e, static_cast<size_t>(K), m0, cur_me, k0, K, 0.0f);
        }
        __syncthreads();
    }
#else
    (void)dY_perm; (void)W; (void)expert_offsets; (void)dX_perm; (void)E; (void)N; (void)K;
#endif
}

/* ---- Hopper Kernel C: Backward dW BF16 WGMMA (BN/64)x m64n64k16 ---- */
template <int BN, bool FULL_NK, bool HAS_BETA>
__global__ void __launch_bounds__(kWgmmaThreads, (BN == 256) ? 1 : 2) k_moe_grouped_gemm_bwd_dw_wgmma(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ X_perm,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ dW,
    int E,
    int N,
    int K,
    float beta
) {
#if OSAI_IS_SM90A
    constexpr int STAGES = (BN == 256) ? kWgmmaStages256 : kWgmmaStages128;
    constexpr int PREFETCH = 2;
    constexpr int STAGE_B_BYTES = (BN == 256) ? (2 * kWgmmaStageABytes) : kWgmmaStageABytes;
    constexpr int ALL_A_BYTES = STAGES * kWgmmaStageABytes;
    constexpr int N_PANELS = BN / 64; /* 2 for BN=128, 4 for BN=256 */

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    const int wg = threadIdx.x >> 7;
    const int wg_a_byte_off = wg * 8192;

    const int n_tiles = (N + kWgmmaBM - 1) / kWgmmaBM;
    const int k_tiles = (K + BN - 1) / BN;
    const int tiles_per_exp = n_tiles * k_tiles;
    const int total_tiles = E * tiles_per_exp;
    const size_t stride_w_exp = static_cast<size_t>(N) * K;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const int e = tile_idx / tiles_per_exp;
        const int rem = tile_idx - e * tiles_per_exp;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * kWgmmaBM;
        const int k0 = k_tile * BN;
        const bool full_nk_tile = FULL_NK || (n0 + kWgmmaBM <= N && k0 + BN <= K);

        const int off0 = __ldg(expert_offsets + e);
        const int off1 = __ldg(expert_offsets + e + 1);
        const int m_e = off1 - off0;
        __nv_bfloat16* dW_e = dW + static_cast<size_t>(e) * stride_w_exp;

        if (m_e <= 0) {
            if (full_nk_tile) {
                epilogue_empty_expert_dw<kWgmmaBM, BN, true>(dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
            } else {
                epilogue_empty_expert_dw<kWgmmaBM, BN, false>(dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
            }
            continue;
        }

        const int num_m_tiles = (m_e + kWgmmaBf16BK - 1) / kWgmmaBf16BK;
        const __nv_bfloat16* dY_e = dY_perm + static_cast<size_t>(off0) * N;
        const __nv_bfloat16* X_e  = X_perm  + static_cast<size_t>(off0) * K;

        auto issue_m_tile = [&](int mt, int stage) {
            const int m0 = mt * kWgmmaBf16BK;
            const bool full_m = (m0 + kWgmmaBf16BK <= m_e);
            __nv_bfloat16* sA_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + stage * kWgmmaStageABytes);
            __nv_bfloat16* sB_dst = reinterpret_cast<__nv_bfloat16*>(smem_raw + ALL_A_BYTES + stage * STAGE_B_BYTES);
            if constexpr (FULL_NK) {
                if (full_m) {
                    load_64xBN_bf16_sw128<kWgmmaBM, true, true>(sA_dst, dY_e, static_cast<size_t>(N), m0, m_e, n0, N);
                    load_64xBN_bf16_sw128<BN, true, true>(sB_dst, X_e, static_cast<size_t>(K), m0, m_e, k0, K);
                } else {
                    load_64xBN_bf16_sw128<kWgmmaBM, false, true>(sA_dst, dY_e, static_cast<size_t>(N), m0, m_e, n0, N);
                    load_64xBN_bf16_sw128<BN, false, true>(sB_dst, X_e, static_cast<size_t>(K), m0, m_e, k0, K);
                }
            } else if (full_m && full_nk_tile) {
                load_64xBN_bf16_sw128<kWgmmaBM, true, true>(sA_dst, dY_e, static_cast<size_t>(N), m0, m_e, n0, N);
                load_64xBN_bf16_sw128<BN, true, true>(sB_dst, X_e, static_cast<size_t>(K), m0, m_e, k0, K);
            } else {
                load_64xBN_bf16_sw128<kWgmmaBM, false, false>(sA_dst, dY_e, static_cast<size_t>(N), m0, m_e, n0, N);
                load_64xBN_bf16_sw128<BN, false, false>(sB_dst, X_e, static_cast<size_t>(K), m0, m_e, k0, K);
            }
        };

        #pragma unroll
        for (int p = 0; p < PREFETCH; ++p) {
            if (p < num_m_tiles) issue_m_tile(p, p);
            cp_async_commit();
        }
        cp_async_wait<PREFETCH - 1>();
        __syncthreads();

        float acc[N_PANELS][32];
        #pragma unroll
        for (int p = 0; p < N_PANELS; ++p) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) acc[p][i] = 0.0f;
        }

        int cur_stage = 0;
        int nxt_stage = PREFETCH;
        for (int mt = 0; mt < num_m_tiles; ++mt) {
            const uint8_t* sB_cur = smem_raw + ALL_A_BYTES + cur_stage * STAGE_B_BYTES;
            const uint64_t desc_a_base = wgmma_make_desc_sw128(smem_raw + cur_stage * kWgmmaStageABytes + wg_a_byte_off);
            const uint64_t desc_b_base = wgmma_make_desc_sw128(sB_cur);

            wgmma_fence();
            #pragma unroll
            for (int ms = 0; ms < 4; ++ms) {
                const uint64_t step_m = ms * 128ull; /* 16 rows * 128 B = 2048 B >> 4 */
                const uint64_t da = desc_a_base + step_m;
                #pragma unroll
                for (int p = 0; p < N_PANELS; ++p) {
                    wgmma_m64n64k16_bf16_ss<1, 1>(acc[p], da, desc_b_base + p * 512ull + step_m);
                }
            }
            wgmma_commit_group();

            if (mt + PREFETCH < num_m_tiles) {
                issue_m_tile(mt + PREFETCH, nxt_stage);
            }
            cp_async_commit();

            if constexpr (BN == 256) {
                wgmma_wait_group<1>();
            } else {
                wgmma_wait_group<0>();
            }
            cp_async_wait<PREFETCH - 1>();
            __syncthreads();

            if (++cur_stage == STAGES) cur_stage = 0;
            if (++nxt_stage == STAGES) nxt_stage = 0;
        }

        wgmma_wait_group<0>();
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll
        for (int p = 0; p < N_PANELS; ++p) {
            wgmma_stage_slice_to_sc<BN, 8>(sC_alias, acc[p], p * 8);
        }
        __syncthreads();
        if (full_nk_tile) {
            wgmma_flush_sc_to_gmem<BN, true, HAS_BETA>(sC_alias, dW_e, static_cast<size_t>(K), n0, N, k0, K, beta);
        } else {
            wgmma_flush_sc_to_gmem<BN, false, HAS_BETA>(sC_alias, dW_e, static_cast<size_t>(K), n0, N, k0, K, beta);
        }
        __syncthreads();
    }
#else
    (void)dY_perm; (void)X_perm; (void)expert_offsets; (void)dW;
    (void)E; (void)N; (void)K; (void)beta;
#endif
}

/* ---- Hopper Kernel D: FP8 E4M3 WGMMA m64n{128,256}k32 ---- */
template <int BN, bool FULL_NK>
__global__ void __launch_bounds__(kWgmmaThreads, (BN == 256) ? 1 : 2) k_moe_grouped_gemm_fp8_wgmma(
    const uint8_t* __restrict__ A_fp8,
    const uint8_t* __restrict__ B_fp8,
    const float* __restrict__ sA_scale,
    const float* __restrict__ sB_scale,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ C_bf16,
    int E,
    int N_out,
    int K_red
) {
#if OSAI_IS_SM90A
    constexpr int STAGES = (BN == 256) ? kWgmmaStages256 : kWgmmaStages128;
    constexpr int PREFETCH = 2;
    constexpr int STAGE_B_BYTES = (BN == 256) ? (2 * kWgmmaStageABytes) : kWgmmaStageABytes;
    constexpr int ALL_A_BYTES = STAGES * kWgmmaStageABytes;
    constexpr int ACC_LEN = BN / 2; /* 64 for BN=128, 128 for BN=256 */

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    const int wg = threadIdx.x >> 7;
    const int wg_a_byte_off = wg * 8192; /* 64 * 128 * 1 */

    const int n_tiles = (N_out + BN - 1) / BN;
    const int num_k_tiles = (K_red + kWgmmaFp8BK - 1) / kWgmmaFp8BK;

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
            int mt = (cur_me > 0) ? ((cur_me + kWgmmaBM - 1) / kWgmmaBM) : 0;
            cur_tile_end = cur_tile_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / n_tiles;
        const int n_tile = local - m_tile * n_tiles;
        const int m0 = m_tile * kWgmmaBM;
        const int n0 = n_tile * BN;
        const size_t stride_b_exp = static_cast<size_t>(N_out) * K_red;

        const uint8_t* A_e = A_fp8 + static_cast<size_t>(cur_off0) * K_red;
        const uint8_t* B_e = B_fp8 + static_cast<size_t>(cur_e) * stride_b_exp;
        const bool full_m = (m0 + kWgmmaBM <= cur_me);
        const bool full_n = FULL_NK || (n0 + BN <= N_out);

        auto issue_k_tile = [&](int kt, int stage) {
            const int k0 = kt * kWgmmaFp8BK;
            uint8_t* sA_dst = smem_raw + stage * kWgmmaStageABytes;
            uint8_t* sB_dst = smem_raw + ALL_A_BYTES + stage * STAGE_B_BYTES;
            if constexpr (FULL_NK) {
                if (full_m) {
                    load_ROWSx128_u8_sw128<kWgmmaBM, true, true>(sA_dst, A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                } else {
                    load_ROWSx128_u8_sw128<kWgmmaBM, false, true>(sA_dst, A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                }
                load_ROWSx128_u8_sw128<BN, true, true>(sB_dst, B_e, static_cast<size_t>(K_red), n0, N_out, k0, K_red);
            } else {
                load_ROWSx128_u8_sw128<kWgmmaBM, false, false>(sA_dst, A_e, static_cast<size_t>(K_red), m0, cur_me, k0, K_red);
                load_ROWSx128_u8_sw128<BN, false, false>(sB_dst, B_e, static_cast<size_t>(K_red), n0, N_out, k0, K_red);
            }
        };

        #pragma unroll
        for (int p = 0; p < PREFETCH; ++p) {
            if (p < num_k_tiles) issue_k_tile(p, p);
            cp_async_commit();
        }
        cp_async_wait<PREFETCH - 1>();
        __syncthreads();

        float acc[ACC_LEN];
        #pragma unroll
        for (int i = 0; i < ACC_LEN; ++i) acc[i] = 0.0f;

        int cur_stage = 0;
        int nxt_stage = PREFETCH;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const uint64_t desc_a_base = wgmma_make_desc_sw128(smem_raw + cur_stage * kWgmmaStageABytes + wg_a_byte_off);
            const uint64_t desc_b_base = wgmma_make_desc_sw128(smem_raw + ALL_A_BYTES + cur_stage * STAGE_B_BYTES);

            wgmma_fence();
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if constexpr (BN == 256) {
                    wgmma_m64n256k32_e4m3_ss(acc, desc_a_base + ks * 2ull, desc_b_base + ks * 2ull);
                } else {
                    wgmma_m64n128k32_e4m3_ss(acc, desc_a_base + ks * 2ull, desc_b_base + ks * 2ull);
                }
            }
            wgmma_commit_group();

            if (kt + PREFETCH < num_k_tiles) {
                issue_k_tile(kt + PREFETCH, nxt_stage);
            }
            cp_async_commit();

            if constexpr (BN == 256) {
                wgmma_wait_group<1>();
            } else {
                wgmma_wait_group<0>();
            }
            cp_async_wait<PREFETCH - 1>();
            __syncthreads();

            if (++cur_stage == STAGES) cur_stage = 0;
            if (++nxt_stage == STAGES) nxt_stage = 0;
        }

        wgmma_wait_group<0>();
        cp_async_wait<0>();
        __syncthreads();

        const float* sA_e = sA_scale + cur_off0;
        const float* sB_e = sB_scale + static_cast<size_t>(cur_e) * N_out;
        __nv_bfloat16* C_e = C_bf16 + static_cast<size_t>(cur_off0) * N_out;
        if (full_m && full_n) {
            epilogue_store_128xBN_wgmma_fp8_scaled<BN, true>(
                sC_alias, acc, sA_e, sB_e, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out);
        } else {
            epilogue_store_128xBN_wgmma_fp8_scaled<BN, false>(
                sC_alias, acc, sA_e, sB_e, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out);
        }
        __syncthreads();
    }
#else
    (void)A_fp8; (void)B_fp8; (void)sA_scale; (void)sB_scale;
    (void)expert_offsets; (void)C_bf16; (void)E; (void)N_out; (void)K_red;
#endif
}

/* ---- Hopper Kernel E: Backward dW FP8 E4M3 QGMMA m64n{128,256}k32 ---- */
template <int BN, bool FULL_NK, bool HAS_BETA>
__global__ void __launch_bounds__(kWgmmaThreads, (BN == 256) ? 1 : 2) k_moe_grouped_gemm_fp8_dw_wgmma(
    const uint8_t* __restrict__ dY_t_fp8,
    const uint8_t* __restrict__ X_t_fp8,
    const float* __restrict__ s_dy,
    const float* __restrict__ s_x,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ pad_offsets,
    __nv_bfloat16* __restrict__ dW,
    int E,
    int N,
    int K,
    float beta
) {
#if OSAI_IS_SM90A
    constexpr int STAGES = (BN == 256) ? kWgmmaStages256 : kWgmmaStages128;
    constexpr int PREFETCH = 2;
    constexpr int STAGE_B_BYTES = (BN == 256) ? (2 * kWgmmaStageABytes) : kWgmmaStageABytes;
    constexpr int ALL_A_BYTES = STAGES * kWgmmaStageABytes;
    constexpr int ACC_LEN = BN / 2; /* 64 for BN=128, 128 for BN=256 */

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(smem_raw);

    const int wg = threadIdx.x >> 7;
    const int wg_a_byte_off = wg * 8192; /* 64 * 128 * 1 */

    const int n_tiles = (N + kWgmmaBM - 1) / kWgmmaBM;
    const int k_tiles = (K + BN - 1) / BN;
    const int tiles_per_exp = n_tiles * k_tiles;
    const int total_tiles = E * tiles_per_exp;

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        int m_e_pad;
        const uint8_t* dYt_e;
        const uint8_t* Xt_e;
        bool full_nk_tile_init;
        {
            const int e = tile_idx / tiles_per_exp;
            const int rem = tile_idx - e * tiles_per_exp;
            const int n_tile = rem / k_tiles;
            const int k_tile = rem - n_tile * k_tiles;
            const int n0 = n_tile * kWgmmaBM;
            const int k0 = k_tile * BN;
            full_nk_tile_init = FULL_NK || (n0 + kWgmmaBM <= N && k0 + BN <= K);

            const int off0 = __ldg(expert_offsets + e);
            const int off1 = __ldg(expert_offsets + e + 1);
            if (off1 - off0 <= 0) {
                __nv_bfloat16* dW_e = dW + static_cast<size_t>(e) * static_cast<size_t>(N) * K;
                if (full_nk_tile_init) {
                    epilogue_empty_expert_dw<kWgmmaBM, BN, true>(
                        dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
                } else {
                    epilogue_empty_expert_dw<kWgmmaBM, BN, false>(
                        dW_e, static_cast<size_t>(K), n0, N, k0, K, HAS_BETA ? beta : 0.0f);
                }
                continue;
            }

            const int pad_off0 = __ldg(pad_offsets + e);
            const int pad_off1 = __ldg(pad_offsets + e + 1);
            m_e_pad = pad_off1 - pad_off0;
            dYt_e = dY_t_fp8 + static_cast<size_t>(pad_off0) * N + static_cast<size_t>(n0) * m_e_pad;
            Xt_e  = X_t_fp8  + static_cast<size_t>(pad_off0) * K + static_cast<size_t>(k0) * m_e_pad;

            const int num_m_tiles_init = m_e_pad >> 7;
            #pragma unroll
            for (int p = 0; p < PREFETCH; ++p) {
                if (p < num_m_tiles_init) {
                    const int m0 = p * kWgmmaFp8BK;
                    uint8_t* sA_dst = smem_raw + p * kWgmmaStageABytes;
                    uint8_t* sB_dst = smem_raw + ALL_A_BYTES + p * STAGE_B_BYTES;
                    if constexpr (FULL_NK) {
                        load_ROWSx128_u8_sw128<kWgmmaBM, true, true>(sA_dst, dYt_e, static_cast<size_t>(m_e_pad), 0, N - n0, m0, m_e_pad);
                        load_ROWSx128_u8_sw128<BN, true, true>(sB_dst, Xt_e, static_cast<size_t>(m_e_pad), 0, K - k0, m0, m_e_pad);
                    } else if (full_nk_tile_init) {
                        load_ROWSx128_u8_sw128<kWgmmaBM, true, true>(sA_dst, dYt_e, static_cast<size_t>(m_e_pad), 0, N - n0, m0, m_e_pad);
                        load_ROWSx128_u8_sw128<BN, true, true>(sB_dst, Xt_e, static_cast<size_t>(m_e_pad), 0, K - k0, m0, m_e_pad);
                    } else {
                        load_ROWSx128_u8_sw128<kWgmmaBM, false, true>(sA_dst, dYt_e, static_cast<size_t>(m_e_pad), 0, N - n0, m0, m_e_pad);
                        load_ROWSx128_u8_sw128<BN, false, true>(sB_dst, Xt_e, static_cast<size_t>(m_e_pad), 0, K - k0, m0, m_e_pad);
                    }
                }
                cp_async_commit();
            }
            cp_async_wait<PREFETCH - 1>();
            __syncthreads();
        }

        const int num_m_tiles = m_e_pad >> 7; /* kWgmmaFp8BK == 128; m_e_pad % 128 == 0 */

        float acc[ACC_LEN];
        #pragma unroll
        for (int i = 0; i < ACC_LEN; ++i) acc[i] = 0.0f;

        int cur_stage = 0;
        int nxt_stage = PREFETCH;
        for (int mt = 0; mt < num_m_tiles; ++mt) {
            const uint64_t desc_a_base = wgmma_make_desc_sw128(smem_raw + cur_stage * kWgmmaStageABytes + wg_a_byte_off);
            const uint64_t desc_b_base = wgmma_make_desc_sw128(smem_raw + ALL_A_BYTES + cur_stage * STAGE_B_BYTES);

            wgmma_fence();
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if constexpr (BN == 256) {
                    wgmma_m64n256k32_e4m3_ss(acc, desc_a_base + ks * 2ull, desc_b_base + ks * 2ull);
                } else {
                    wgmma_m64n128k32_e4m3_ss(acc, desc_a_base + ks * 2ull, desc_b_base + ks * 2ull);
                }
            }
            wgmma_commit_group();

            if (mt + PREFETCH < num_m_tiles) {
                const int m0 = (mt + PREFETCH) * kWgmmaFp8BK;
                uint8_t* sA_dst = smem_raw + nxt_stage * kWgmmaStageABytes;
                uint8_t* sB_dst = smem_raw + ALL_A_BYTES + nxt_stage * STAGE_B_BYTES;
                if constexpr (FULL_NK) {
                    load_ROWSx128_u8_sw128<kWgmmaBM, true, true>(sA_dst, dYt_e, static_cast<size_t>(m_e_pad), 0, kWgmmaBM, m0, m_e_pad);
                    load_ROWSx128_u8_sw128<BN, true, true>(sB_dst, Xt_e, static_cast<size_t>(m_e_pad), 0, BN, m0, m_e_pad);
                } else if (full_nk_tile_init) {
                    load_ROWSx128_u8_sw128<kWgmmaBM, true, true>(sA_dst, dYt_e, static_cast<size_t>(m_e_pad), 0, kWgmmaBM, m0, m_e_pad);
                    load_ROWSx128_u8_sw128<BN, true, true>(sB_dst, Xt_e, static_cast<size_t>(m_e_pad), 0, BN, m0, m_e_pad);
                } else {
                    const int rem_l = tile_idx % tiles_per_exp;
                    const int n_rem = N - (rem_l / k_tiles) * kWgmmaBM;
                    const int k_rem = K - (rem_l % k_tiles) * BN;
                    load_ROWSx128_u8_sw128<kWgmmaBM, false, true>(sA_dst, dYt_e, static_cast<size_t>(m_e_pad), 0, n_rem, m0, m_e_pad);
                    load_ROWSx128_u8_sw128<BN, false, true>(sB_dst, Xt_e, static_cast<size_t>(m_e_pad), 0, k_rem, m0, m_e_pad);
                }
            }
            cp_async_commit();

            if constexpr (BN == 256) {
                wgmma_wait_group<1>();
            } else {
                wgmma_wait_group<0>();
            }
            cp_async_wait<PREFETCH - 1>();
            __syncthreads();

            if (++cur_stage == STAGES) cur_stage = 0;
            if (++nxt_stage == STAGES) nxt_stage = 0;
        }

        wgmma_wait_group<0>();
        cp_async_wait<0>();
        __syncthreads();

        const int e = tile_idx / tiles_per_exp;
        const int rem = tile_idx - e * tiles_per_exp;
        const int n_tile = rem / k_tiles;
        const int k_tile = rem - n_tile * k_tiles;
        const int n0 = n_tile * kWgmmaBM;
        const int k0 = k_tile * BN;
        const bool full_nk_tile = FULL_NK || (n0 + kWgmmaBM <= N && k0 + BN <= K);
        __nv_bfloat16* dW_e = dW + static_cast<size_t>(e) * static_cast<size_t>(N) * K;
        const float* sdy_e = s_dy + static_cast<size_t>(e) * N;
        const float* sx_e  = s_x  + static_cast<size_t>(e) * K;
        if (full_nk_tile) {
            epilogue_store_128xBN_wgmma_fp8_scaled<BN, true, HAS_BETA>(
                sC_alias, acc, sdy_e, sx_e, dW_e, static_cast<size_t>(K), n0, N, k0, K, beta);
        } else {
            epilogue_store_128xBN_wgmma_fp8_scaled<BN, false, HAS_BETA>(
                sC_alias, acc, sdy_e, sx_e, dW_e, static_cast<size_t>(K), n0, N, k0, K, beta);
        }
        __syncthreads();
    }
#else
    (void)dY_t_fp8; (void)X_t_fp8; (void)s_dy; (void)s_x;
    (void)expert_offsets; (void)pad_offsets; (void)dW;
    (void)E; (void)N; (void)K; (void)beta;
#endif
}

#undef OSAI_IS_SM90A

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
    if ((D & 7) == 0 && is_aligned16(X_bf16) && is_aligned16(X_perm_bf16)) {
        const int threads = 256; /* 8 warps = 8 rows/CTA */
        const int warps_per_block = threads >> 5;
        const int blocks_needed = (total_rows + warps_per_block - 1) / warps_per_block;
        const int max_blocks = get_sm_count() * 16;
        const int grid = (blocks_needed < max_blocks) ? blocks_needed : max_blocks;
        k_moe_gather_vec8<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), perm_tok_i32,
            static_cast<__nv_bfloat16*>(X_perm_bf16), total_rows, D >> 3);
    } else {
        const int threads = 128; /* 4 warps = 4 rows/CTA */
        const int warps_per_block = threads >> 5;
        const int grid = (total_rows + warps_per_block - 1) / warps_per_block;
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
    if ((D & 7) == 0 && is_aligned16(Y_perm_bf16) && is_aligned16(Y_bf16)) {
        const int threads = 256; /* 8 warps = 8 tokens/CTA */
        const int warps_per_block = threads >> 5;
        const int grid = (BT + warps_per_block - 1) / warps_per_block;
        if (top_k == 8) {
            k_moe_scatter_combine_fwd_vec8<8><<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(Y_perm_bf16), topk_weights_f32,
                perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(Y_bf16), BT, D >> 3, 8);
        } else {
            k_moe_scatter_combine_fwd_vec8<0><<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(Y_perm_bf16), topk_weights_f32,
                perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(Y_bf16), BT, D >> 3, top_k);
        }
    } else {
        const int threads = 128; /* 4 warps = 4 tokens/CTA */
        const int warps_per_block = threads >> 5;
        const int grid = (BT + warps_per_block - 1) / warps_per_block;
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
    if ((D & 7) == 0 && is_aligned16(dY_bf16) && is_aligned16(Y_perm_bf16) && is_aligned16(dY_perm_bf16)) {
        const int D8 = D >> 3;
        if (top_k == 8 && D8 <= 512) {
            k_moe_scatter_combine_bwd_cta8<<<BT, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dY_bf16),
                static_cast<const __nv_bfloat16*>(Y_perm_bf16),
                topk_weights_f32, perm_slot_of_tk_i32,
                static_cast<__nv_bfloat16*>(dY_perm_bf16), d_topk_weights_f32,
                BT, D8);
        } else {
            const int threads = 256; /* 8 warps = 8 tokens/CTA */
            const int warps_per_block = threads >> 5;
            const int grid = (BT + warps_per_block - 1) / warps_per_block;
            k_moe_scatter_combine_bwd_vec8<<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dY_bf16),
                static_cast<const __nv_bfloat16*>(Y_perm_bf16),
                topk_weights_f32, perm_slot_of_tk_i32,
                static_cast<__nv_bfloat16*>(dY_perm_bf16), d_topk_weights_f32,
                BT, D8, top_k);
        }
    } else {
        const int threads = 128; /* 4 warps = 4 tokens/CTA */
        const int warps_per_block = threads >> 5;
        const int grid = (BT + warps_per_block - 1) / warps_per_block;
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
    if ((D & 7) == 0 && is_aligned16(dX_perm_bf16) && is_aligned16(dX_bf16)) {
        const int threads = 256; /* 8 warps = 8 tokens/CTA */
        const int warps_per_block = threads >> 5;
        const int grid = (BT + warps_per_block - 1) / warps_per_block;
        if (top_k == 8) {
            k_moe_gather_bwd_vec8<8><<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dX_perm_bf16),
                perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(dX_bf16), BT, D >> 3, 8);
        } else {
            k_moe_gather_bwd_vec8<0><<<grid, threads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(dX_perm_bf16),
                perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(dX_bf16), BT, D >> 3, top_k);
        }
    } else {
        const int threads = 128; /* 4 warps = 4 tokens/CTA */
        const int warps_per_block = threads >> 5;
        const int grid = (BT + warps_per_block - 1) / warps_per_block;
        k_moe_gather_bwd_scalar<<<grid, threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dX_perm_bf16),
            perm_slot_of_tk_i32, static_cast<__nv_bfloat16*>(dX_bf16), BT, D, top_k);
    }
    return check_launch();
}

static inline int wgmma_grid_for_mn(int E, int total_tokens, int N_out, int BN) {
    const int n_tiles = (N_out + BN - 1) / BN;
    const int64_t max_m_tiles = static_cast<int64_t>(total_tokens / kWgmmaBM) + E;
    const int64_t max_tiles = max_m_tiles * n_tiles;
    const int max_grid = get_sm_count() * ((BN == 256) ? 1 : 2); /* 1 CTA/SM (BN=256), 2 CTAs/SM (BN=128) */
    return static_cast<int>((max_tiles < max_grid) ? max_tiles : max_grid);
}

static inline int wgmma_grid_for_dw(int E, int N, int K, int BN) {
    const int n_tiles = (N + kWgmmaBM - 1) / kWgmmaBM;
    const int k_tiles = (K + BN - 1) / BN;
    const int64_t total_tiles = static_cast<int64_t>(E) * n_tiles * k_tiles;
    const int max_grid = get_sm_count() * ((BN == 256) ? 1 : 2); /* 1 CTA/SM (BN=256), 2 CTAs/SM (BN=128) */
    return static_cast<int>((total_tiles < max_grid) ? total_tiles : max_grid);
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
        if (device_is_sm90() && ((N & 63) == 0) && ((K & 63) == 0)) {
            if (((N & 255) == 0) && (K >= 1024)) {
                const int grid_wg = wgmma_grid_for_mn(E, total_tokens, N, 256);
                if (ensure_wgmma_smem_attr<2, kWgmmaSmem256>(k_moe_grouped_gemm_fwd_wgmma<256, true>)) {
                    k_moe_grouped_gemm_fwd_wgmma<256, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem256, stream>>>(
                        static_cast<const __nv_bfloat16*>(X_perm_bf16),
                        static_cast<const __nv_bfloat16*>(W_bf16),
                        expert_offsets_i32,
                        static_cast<__nv_bfloat16*>(Y_perm_bf16),
                        E, N, K);
                    return check_launch();
                }
            }
            const int grid_wg = wgmma_grid_for_mn(E, total_tokens, N, 128);
            const bool full_nk_wg = ((N & 127) == 0) && ((K & 63) == 0);
            if (full_nk_wg) {
                if (ensure_wgmma_smem_attr<0, kWgmmaSmem128>(k_moe_grouped_gemm_fwd_wgmma<128, true>)) {
                    k_moe_grouped_gemm_fwd_wgmma<128, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                        static_cast<const __nv_bfloat16*>(X_perm_bf16),
                        static_cast<const __nv_bfloat16*>(W_bf16),
                        expert_offsets_i32,
                        static_cast<__nv_bfloat16*>(Y_perm_bf16),
                        E, N, K);
                    return check_launch();
                }
            } else {
                if (ensure_wgmma_smem_attr<1, kWgmmaSmem128>(k_moe_grouped_gemm_fwd_wgmma<128, false>)) {
                    k_moe_grouped_gemm_fwd_wgmma<128, false><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                        static_cast<const __nv_bfloat16*>(X_perm_bf16),
                        static_cast<const __nv_bfloat16*>(W_bf16),
                        expert_offsets_i32,
                        static_cast<__nv_bfloat16*>(Y_perm_bf16),
                        E, N, K);
                    return check_launch();
                }
            }
        }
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
        if (device_is_sm90() && ((N & 63) == 0) && ((K & 63) == 0)) {
            const int grid_wg = wgmma_grid_for_mn(E, total_tokens, K, 128);
            const bool full_nk_wg = ((K & 127) == 0) && ((N & 63) == 0);
            if (full_nk_wg) {
                if (ensure_wgmma_smem_attr<3, kWgmmaSmem128>(k_moe_grouped_gemm_bwd_dx_wgmma<128, true>)) {
                    k_moe_grouped_gemm_bwd_dx_wgmma<128, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                        static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                        static_cast<const __nv_bfloat16*>(W_bf16),
                        expert_offsets_i32,
                        static_cast<__nv_bfloat16*>(dX_perm_bf16),
                        E, N, K);
                    return check_launch();
                }
            } else {
                if (ensure_wgmma_smem_attr<4, kWgmmaSmem128>(k_moe_grouped_gemm_bwd_dx_wgmma<128, false>)) {
                    k_moe_grouped_gemm_bwd_dx_wgmma<128, false><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                        static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                        static_cast<const __nv_bfloat16*>(W_bf16),
                        expert_offsets_i32,
                        static_cast<__nv_bfloat16*>(dX_perm_bf16),
                        E, N, K);
                    return check_launch();
                }
            }
        }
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
        const bool full_nk = ((N & 127) == 0) && ((K & 127) == 0);
        const bool has_beta = (beta != 0.0f);
        if (device_is_sm90() && ((N & 63) == 0) && ((K & 63) == 0)) {
            const int grid_wg = wgmma_grid_for_dw(E, N, K, 128);
            if (full_nk) {
                if (has_beta) {
                    if (ensure_wgmma_smem_attr<6, kWgmmaSmem128>(k_moe_grouped_gemm_bwd_dw_wgmma<128, true, true>)) {
                        k_moe_grouped_gemm_bwd_dw_wgmma<128, true, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                            static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                            static_cast<const __nv_bfloat16*>(X_perm_bf16),
                            expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
                            E, N, K, beta);
                        return check_launch();
                    }
                } else {
                    if (ensure_wgmma_smem_attr<7, kWgmmaSmem128>(k_moe_grouped_gemm_bwd_dw_wgmma<128, true, false>)) {
                        k_moe_grouped_gemm_bwd_dw_wgmma<128, true, false><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                            static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                            static_cast<const __nv_bfloat16*>(X_perm_bf16),
                            expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
                            E, N, K, 0.0f);
                        return check_launch();
                    }
                }
            } else {
                if (has_beta) {
                    if (ensure_wgmma_smem_attr<8, kWgmmaSmem128>(k_moe_grouped_gemm_bwd_dw_wgmma<128, false, true>)) {
                        k_moe_grouped_gemm_bwd_dw_wgmma<128, false, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                            static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                            static_cast<const __nv_bfloat16*>(X_perm_bf16),
                            expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
                            E, N, K, beta);
                        return check_launch();
                    }
                } else {
                    if (ensure_wgmma_smem_attr<9, kWgmmaSmem128>(k_moe_grouped_gemm_bwd_dw_wgmma<128, false, false>)) {
                        k_moe_grouped_gemm_bwd_dw_wgmma<128, false, false><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                            static_cast<const __nv_bfloat16*>(dY_perm_bf16),
                            static_cast<const __nv_bfloat16*>(X_perm_bf16),
                            expert_offsets_i32, static_cast<__nv_bfloat16*>(dW_bf16),
                            E, N, K, 0.0f);
                        return check_launch();
                    }
                }
            }
        }
        const int n_tiles = (N + kGemmBM - 1) / kGemmBM;
        const int k_tiles = (K + kGemmBN - 1) / kGemmBN;
        const int64_t total_tiles = static_cast<int64_t>(E) * n_tiles * k_tiles;
        const int max_grid = get_sm_count() * 2;
        const int grid = static_cast<int>((total_tiles < max_grid) ? total_tiles : max_grid);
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

extern "C" int osai_moe_update_expert_bias(
    void* ctx_stream,
    float* expert_bias_f32,
    const int32_t* expert_counts_i32,
    int BT,
    int E,
    int top_k,
    float gamma,
    float max_abs_bias
) {
    if (!expert_bias_f32 || !expert_counts_i32) return -1;
    if (BT <= 0 || E <= 0 || E > kMaxExperts || top_k <= 0 || top_k > kMaxTopK || top_k > E) {
        return -2;
    }
    cudaStream_t stream = as_stream(ctx_stream);
    k_moe_update_expert_bias<<<1, kMaxExperts, 0, stream>>>(
        expert_bias_f32, expert_counts_i32, BT, E, top_k, gamma, max_abs_bias);
    return check_launch();
}

extern "C" size_t osai_moe_fp8_scratch_bytes(int E, int total_tokens, int N, int K) {
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) {
        return 0u;
    }
    const size_t e = static_cast<size_t>(E);
    const size_t tok = static_cast<size_t>(total_tokens);
    const size_t n = static_cast<size_t>(N);
    const size_t k = static_cast<size_t>(K);
    const size_t max_nk = (n > k) ? n : k;

    size_t total = 0u;
    if (!safe_mul_add(total, tok, max_nk, sizeof(uint8_t))) return 0u; /* A_fp8 / dY_fp8 */
    if (!safe_mul_add(total, e * n, k, sizeof(uint8_t))) return 0u;    /* W_fp8 / W_t_fp8 */
    if (!safe_mul_add(total, tok, 1u, sizeof(float))) return 0u;       /* sA / s_dy */
    if (!safe_mul_add(total, e, max_nk, sizeof(float))) return 0u;     /* sW / sw_t */
    return total;
}

static inline bool compute_fp8_scratch_ptrs(
    void* fp8_scratch,
    int E,
    int total_tokens,
    int N,
    int K,
    uint8_t*& act_fp8,
    uint8_t*& w_fp8,
    float*& s_act,
    float*& s_w
) {
    const size_t e = static_cast<size_t>(E);
    const size_t tok = static_cast<size_t>(total_tokens);
    const size_t n = static_cast<size_t>(N);
    const size_t k = static_cast<size_t>(K);
    const size_t max_nk = (n > k) ? n : k;

    uint8_t* base = static_cast<uint8_t*>(fp8_scratch);
    size_t off = 0u;
    act_fp8 = base + off;
    if (!safe_mul_add(off, tok, max_nk, sizeof(uint8_t))) return false;
    w_fp8 = base + off;
    if (!safe_mul_add(off, e * n, k, sizeof(uint8_t))) return false;
    s_act = reinterpret_cast<float*>(base + off);
    if (!safe_mul_add(off, tok, 1u, sizeof(float))) return false;
    s_w = reinterpret_cast<float*>(base + off);
    if (!safe_mul_add(off, e, max_nk, sizeof(float))) return false;
    return true;
}

template <bool GATHER_X>
static inline void launch_fp8_quant_two(
    cudaStream_t stream,
    const __nv_bfloat16* A_bf16, const int32_t* perm_tok, uint8_t* A_fp8, float* A_scale, int rows_a,
    const __nv_bfloat16* B_bf16, uint8_t* B_fp8, float* B_scale, int rows_b,
    int cols
) {
    const int total_rows = rows_a + rows_b;
    if (cols == 2304) {
        const int max_blocks = get_sm_count() * 24;
        const int grid = (total_rows < max_blocks) ? total_rows : max_blocks;
        k_moe_quant_two_cta1pass<288, 1, GATHER_X><<<grid, 288, 0, stream>>>(
            A_bf16, perm_tok, A_fp8, A_scale, rows_a, B_bf16, B_fp8, B_scale, rows_b, cols);
    } else if (cols > 1024 && cols <= 2048) {
        const int max_blocks = get_sm_count() * 24;
        const int grid = (total_rows < max_blocks) ? total_rows : max_blocks;
        k_moe_quant_two_cta1pass<256, 1, GATHER_X><<<grid, 256, 0, stream>>>(
            A_bf16, perm_tok, A_fp8, A_scale, rows_a, B_bf16, B_fp8, B_scale, rows_b, cols);
    } else if (cols > 2048 && cols <= 4096) {
        const int max_blocks = get_sm_count() * 24;
        const int grid = (total_rows < max_blocks) ? total_rows : max_blocks;
        k_moe_quant_two_cta1pass<256, 2, GATHER_X><<<grid, 256, 0, stream>>>(
            A_bf16, perm_tok, A_fp8, A_scale, rows_a, B_bf16, B_fp8, B_scale, rows_b, cols);
    } else {
        const int threads = 256; /* 8 warps = 8 rows/CTA */
        const int warps_per_block = threads >> 5;
        const int blocks_needed = (total_rows + warps_per_block - 1) / warps_per_block;
        const int max_blocks = get_sm_count() * 16;
        const int grid = (blocks_needed < max_blocks) ? blocks_needed : max_blocks;
        if (cols <= 512) {
            k_moe_quant_two_rowmajor<2, GATHER_X><<<grid, threads, 0, stream>>>(
                A_bf16, perm_tok, A_fp8, A_scale, rows_a, B_bf16, B_fp8, B_scale, rows_b, cols);
        } else if (cols <= 1024) {
            k_moe_quant_two_rowmajor<4, GATHER_X><<<grid, threads, 0, stream>>>(
                A_bf16, perm_tok, A_fp8, A_scale, rows_a, B_bf16, B_fp8, B_scale, rows_b, cols);
        } else {
            k_moe_quant_two_rowmajor<0, GATHER_X><<<grid, threads, 0, stream>>>(
                A_bf16, perm_tok, A_fp8, A_scale, rows_a, B_bf16, B_fp8, B_scale, rows_b, cols);
        }
    }
}

static inline void launch_fp8_quant_dy_and_wt(
    cudaStream_t stream,
    const __nv_bfloat16* dY_bf16, uint8_t* dY_fp8, float* s_dy, int total_tokens,
    const __nv_bfloat16* W_bf16, uint8_t* W_t_fp8, float* sw_t,
    int E, int N, int K
) {
    const int threads = 256;
    const int wt_blocks = E * (K >> 5);
    if (N > 1024 && N <= 4096) {
        const int max_dy_blocks = get_sm_count() * 24;
        const int dy_blocks = (total_tokens < max_dy_blocks) ? total_tokens : max_dy_blocks;
        const int grid = wt_blocks + dy_blocks;
        k_moe_quant_dy_and_wt<-1><<<grid, threads, 0, stream>>>(
            dY_bf16, dY_fp8, s_dy, total_tokens, W_bf16, W_t_fp8, sw_t, E, N, K, wt_blocks);
    } else {
        const int warps_per_block = threads >> 5;
        const int dy_needed = (total_tokens + warps_per_block - 1) / warps_per_block;
        const int max_dy_blocks = get_sm_count() * 16;
        const int dy_blocks = (dy_needed < max_dy_blocks) ? dy_needed : max_dy_blocks;
        const int grid = wt_blocks + dy_blocks;
        if (N <= 512) {
            k_moe_quant_dy_and_wt<2><<<grid, threads, 0, stream>>>(
                dY_bf16, dY_fp8, s_dy, total_tokens, W_bf16, W_t_fp8, sw_t, E, N, K, wt_blocks);
        } else if (N <= 1024) {
            k_moe_quant_dy_and_wt<4><<<grid, threads, 0, stream>>>(
                dY_bf16, dY_fp8, s_dy, total_tokens, W_bf16, W_t_fp8, sw_t, E, N, K, wt_blocks);
        } else {
            k_moe_quant_dy_and_wt<0><<<grid, threads, 0, stream>>>(
                dY_bf16, dY_fp8, s_dy, total_tokens, W_bf16, W_t_fp8, sw_t, E, N, K, wt_blocks);
        }
    }
}

static inline int launch_fp8_gemm(
    cudaStream_t stream,
    const uint8_t* A_fp8,
    const uint8_t* B_fp8,
    const float* sA,
    const float* sB,
    const int32_t* expert_offsets_i32,
    __nv_bfloat16* C_bf16,
    int E,
    int total_tokens,
    int N_out,
    int K_red
) {
    if (device_is_sm90() && ((N_out & 63) == 0) && ((K_red & 63) == 0)) {
        if (((N_out & 255) == 0) && ((K_red & 127) == 0) && (K_red >= 384)) {
            const int grid_wg = wgmma_grid_for_mn(E, total_tokens, N_out, 256);
            if (ensure_wgmma_smem_attr<14, kWgmmaSmem256>(k_moe_grouped_gemm_fp8_wgmma<256, true>)) {
                k_moe_grouped_gemm_fp8_wgmma<256, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem256, stream>>>(
                    A_fp8, B_fp8, sA, sB, expert_offsets_i32, C_bf16, E, N_out, K_red);
                return check_launch();
            }
        }
        const int grid_wg = wgmma_grid_for_mn(E, total_tokens, N_out, 128);
        const bool full_nk_wg = ((N_out & 127) == 0) && ((K_red & 127) == 0);
        if (full_nk_wg) {
            if (ensure_wgmma_smem_attr<12, kWgmmaSmem128>(k_moe_grouped_gemm_fp8_wgmma<128, true>)) {
                k_moe_grouped_gemm_fp8_wgmma<128, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                    A_fp8, B_fp8, sA, sB, expert_offsets_i32, C_bf16, E, N_out, K_red);
                return check_launch();
            }
        } else {
            if (ensure_wgmma_smem_attr<13, kWgmmaSmem128>(k_moe_grouped_gemm_fp8_wgmma<128, false>)) {
                k_moe_grouped_gemm_fp8_wgmma<128, false><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                    A_fp8, B_fp8, sA, sB, expert_offsets_i32, C_bf16, E, N_out, K_red);
                return check_launch();
            }
        }
    }
    const int n_tiles = (N_out + kFp8GemmBN - 1) / kFp8GemmBN;
    const int64_t max_m_tiles = static_cast<int64_t>(total_tokens / kFp8GemmBM) + E;
    const int64_t max_tiles = max_m_tiles * n_tiles;
    const int max_grid = get_sm_count() * 2;
    const int grid = static_cast<int>((max_tiles < max_grid) ? max_tiles : max_grid);
    const bool full_nk = ((N_out & 127) == 0) && ((K_red & 63) == 0);
    if (full_nk) {
        k_moe_grouped_gemm_fp8_mma<true><<<grid, kFp8GemmThreads, 0, stream>>>(
            A_fp8, B_fp8, sA, sB, expert_offsets_i32, C_bf16, E, N_out, K_red);
    } else {
        k_moe_grouped_gemm_fp8_mma<false><<<grid, kFp8GemmThreads, 0, stream>>>(
            A_fp8, B_fp8, sA, sB, expert_offsets_i32, C_bf16, E, N_out, K_red);
    }
    return check_launch();
}

extern "C" int osai_moe_grouped_gemm_fp8_fwd(
    void* ctx_stream,
    const void* X_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* Y_perm_bf16,
    void* fp8_scratch,
    size_t fp8_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K
) {
    if (!W_bf16 || !expert_offsets_i32) return -1;
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) return -2;
    if (total_tokens == 0) return 0;
    if (!X_perm_bf16 || !Y_perm_bf16) return -1;

    const bool fp8_ok = ((N & 15) == 0) && ((K & 31) == 0) &&
                        is_aligned16(X_perm_bf16) && is_aligned16(W_bf16) &&
                        is_aligned16(Y_perm_bf16) &&
                        (fp8_scratch == nullptr || is_aligned16(fp8_scratch)) &&
                        device_supports_fp8_mma();
    if (!fp8_ok) {
        return osai_moe_grouped_gemm_fwd(
            ctx_stream, X_perm_bf16, W_bf16, expert_offsets_i32, Y_perm_bf16,
            E, total_tokens, N, K);
    }

    const size_t need = osai_moe_fp8_scratch_bytes(E, total_tokens, N, K);
    if (need == 0u) return -2;
    if (!fp8_scratch) return -1;
    if (fp8_scratch_bytes < need) return -3;

    uint8_t* X_fp8 = nullptr;
    uint8_t* W_fp8 = nullptr;
    float* sx = nullptr;
    float* sw = nullptr;
    if (!compute_fp8_scratch_ptrs(fp8_scratch, E, total_tokens, N, K, X_fp8, W_fp8, sx, sw)) {
        return -2;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    launch_fp8_quant_two<false>(
        stream,
        static_cast<const __nv_bfloat16*>(X_perm_bf16), nullptr, X_fp8, sx, total_tokens,
        static_cast<const __nv_bfloat16*>(W_bf16), W_fp8, sw, E * N,
        K);
    int rc = check_launch();
    if (rc != 0) return rc;

    return launch_fp8_gemm(
        stream, X_fp8, W_fp8, sx, sw, expert_offsets_i32,
        static_cast<__nv_bfloat16*>(Y_perm_bf16), E, total_tokens, N, K);
}

extern "C" int osai_moe_grouped_gemm_fp8_gather_fwd(
    void* ctx_stream,
    const void* X_bf16,
    const int32_t* perm_tok_i32,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* Y_perm_bf16,
    void* fp8_scratch,
    size_t fp8_scratch_bytes,
    int BT,
    int E,
    int top_k,
    int N,
    int K
) {
    if (!X_bf16 || !perm_tok_i32 || !W_bf16 || !expert_offsets_i32 || !Y_perm_bf16) return -1;
    if (BT <= 0 || E <= 0 || E > kMaxExperts || top_k <= 0 || top_k > kMaxTopK || N <= 0 || K <= 0) {
        return -2;
    }
    if (BT > INT_MAX / top_k) return -2;
    const int total_tokens = BT * top_k;

    const bool fp8_ok = ((N & 15) == 0) && ((K & 31) == 0) &&
                        is_aligned16(X_bf16) && is_aligned16(W_bf16) &&
                        is_aligned16(Y_perm_bf16) &&
                        (fp8_scratch == nullptr || is_aligned16(fp8_scratch)) &&
                        device_supports_fp8_mma();
    if (!fp8_ok) {
        const size_t xperm_bytes = static_cast<size_t>(total_tokens) * static_cast<size_t>(K) * sizeof(uint16_t);
        if (fp8_scratch != nullptr && is_aligned16(fp8_scratch) && fp8_scratch_bytes >= xperm_bytes) {
            int rc = osai_moe_gather_tokens(ctx_stream, X_bf16, perm_tok_i32, fp8_scratch, BT, K, top_k);
            if (rc != 0) return rc;
            return osai_moe_grouped_gemm_fwd(
                ctx_stream, fp8_scratch, W_bf16, expert_offsets_i32, Y_perm_bf16,
                E, total_tokens, N, K);
        }
        cudaStream_t stream = as_stream(ctx_stream);
        const int64_t total = static_cast<int64_t>(total_tokens) * N;
        const int threads = 256;
        int64_t blocks = (total + threads - 1) / threads;
        const int64_t max_blocks = static_cast<int64_t>(get_sm_count()) * 16;
        if (blocks > max_blocks) blocks = max_blocks;
        k_moe_grouped_gemm_fwd_gather_scalar<<<static_cast<int>(blocks), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), perm_tok_i32,
            static_cast<const __nv_bfloat16*>(W_bf16), expert_offsets_i32,
            static_cast<__nv_bfloat16*>(Y_perm_bf16), E, total_tokens, N, K);
        return check_launch();
    }

    const size_t need = osai_moe_fp8_scratch_bytes(E, total_tokens, N, K);
    if (need == 0u) return -2;
    if (!fp8_scratch) return -1;
    if (fp8_scratch_bytes < need) return -3;

    uint8_t* X_fp8 = nullptr;
    uint8_t* W_fp8 = nullptr;
    float* sx = nullptr;
    float* sw = nullptr;
    if (!compute_fp8_scratch_ptrs(fp8_scratch, E, total_tokens, N, K, X_fp8, W_fp8, sx, sw)) {
        return -2;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    launch_fp8_quant_two<true>(
        stream,
        static_cast<const __nv_bfloat16*>(X_bf16), perm_tok_i32, X_fp8, sx, total_tokens,
        static_cast<const __nv_bfloat16*>(W_bf16), W_fp8, sw, E * N,
        K);
    int rc = check_launch();
    if (rc != 0) return rc;

    return launch_fp8_gemm(
        stream, X_fp8, W_fp8, sx, sw, expert_offsets_i32,
        static_cast<__nv_bfloat16*>(Y_perm_bf16), E, total_tokens, N, K);
}

extern "C" int osai_moe_grouped_gemm_fp8_bwd_dx(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* dX_perm_bf16,
    void* fp8_scratch,
    size_t fp8_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K
) {
    if (!W_bf16 || !expert_offsets_i32) return -1;
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) return -2;
    if (total_tokens == 0) return 0;
    if (!dY_perm_bf16 || !dX_perm_bf16) return -1;

    const bool fp8_ok = ((N & 15) == 0) && ((K & 31) == 0) &&
                        is_aligned16(dY_perm_bf16) && is_aligned16(W_bf16) &&
                        is_aligned16(dX_perm_bf16) &&
                        (fp8_scratch == nullptr || is_aligned16(fp8_scratch)) &&
                        device_supports_fp8_mma();
    if (!fp8_ok) {
        return osai_moe_grouped_gemm_bwd_dx(
            ctx_stream, dY_perm_bf16, W_bf16, expert_offsets_i32, dX_perm_bf16,
            E, total_tokens, N, K);
    }

    const size_t need = osai_moe_fp8_scratch_bytes(E, total_tokens, N, K);
    if (need == 0u) return -2;
    if (!fp8_scratch) return -1;
    if (fp8_scratch_bytes < need) return -3;

    uint8_t* dY_fp8 = nullptr;
    uint8_t* W_t_fp8 = nullptr;
    float* s_dy = nullptr;
    float* sw_t = nullptr;
    if (!compute_fp8_scratch_ptrs(fp8_scratch, E, total_tokens, N, K, dY_fp8, W_t_fp8, s_dy, sw_t)) {
        return -2;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    launch_fp8_quant_dy_and_wt(
        stream,
        static_cast<const __nv_bfloat16*>(dY_perm_bf16), dY_fp8, s_dy, total_tokens,
        static_cast<const __nv_bfloat16*>(W_bf16), W_t_fp8, sw_t,
        E, N, K);
    int rc = check_launch();
    if (rc != 0) return rc;

    return launch_fp8_gemm(
        stream, dY_fp8, W_t_fp8, s_dy, sw_t, expert_offsets_i32,
        static_cast<__nv_bfloat16*>(dX_perm_bf16), E, total_tokens, K, N);
}

extern "C" size_t osai_moe_fp8_dw_scratch_bytes(int E, int total_tokens, int N, int K) {
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) {
        return 0u;
    }
    const size_t e = static_cast<size_t>(E);
    const size_t tok = static_cast<size_t>(total_tokens);
    const size_t n = static_cast<size_t>(N);
    const size_t k = static_cast<size_t>(K);
    if (e > static_cast<size_t>(INT_MAX) / 128u || tok > static_cast<size_t>(INT_MAX) - e * 128u) {
        return 0u;
    }
    const size_t max_pad_rows = tok + e * 128u;

    size_t total = 0u;
    if (!safe_mul_add(total, e + 1u, 1u, sizeof(int32_t))) return 0u;        /* pad_offsets_i32 */
    if (!safe_mul_add(total, max_pad_rows, n, sizeof(uint8_t))) return 0u;   /* dY_t_fp8 */
    if (!safe_mul_add(total, max_pad_rows, k, sizeof(uint8_t))) return 0u;   /* X_t_fp8 */
    if (!safe_mul_add(total, e, n, sizeof(float))) return 0u;                /* s_dy */
    if (!safe_mul_add(total, e, k, sizeof(float))) return 0u;                /* s_x */
    return total;
}

static inline bool compute_fp8_dw_scratch_ptrs(
    void* fp8_scratch,
    int E,
    int total_tokens,
    int N,
    int K,
    int32_t*& pad_offsets,
    uint8_t*& dY_t_fp8,
    uint8_t*& X_t_fp8,
    float*& s_dy,
    float*& s_x
) {
    const size_t e = static_cast<size_t>(E);
    const size_t tok = static_cast<size_t>(total_tokens);
    const size_t n = static_cast<size_t>(N);
    const size_t k = static_cast<size_t>(K);
    if (e > static_cast<size_t>(INT_MAX) / 128u || tok > static_cast<size_t>(INT_MAX) - e * 128u) {
        return false;
    }
    const size_t max_pad_rows = tok + e * 128u;

    uint8_t* base = static_cast<uint8_t*>(fp8_scratch);
    size_t off = 0u;
    pad_offsets = reinterpret_cast<int32_t*>(base + off);
    if (!safe_mul_add(off, e + 1u, 1u, sizeof(int32_t))) return false;
    dY_t_fp8 = base + off;
    if (!safe_mul_add(off, max_pad_rows, n, sizeof(uint8_t))) return false;
    X_t_fp8 = base + off;
    if (!safe_mul_add(off, max_pad_rows, k, sizeof(uint8_t))) return false;
    s_dy = reinterpret_cast<float*>(base + off);
    if (!safe_mul_add(off, e, n, sizeof(float))) return false;
    s_x = reinterpret_cast<float*>(base + off);
    if (!safe_mul_add(off, e, k, sizeof(float))) return false;
    return true;
}

static inline int launch_fp8_dw_gemm(
    cudaStream_t stream,
    const uint8_t* dY_t_fp8,
    const uint8_t* X_t_fp8,
    const float* s_dy,
    const float* s_x,
    const int32_t* expert_offsets_i32,
    const int32_t* pad_offsets_i32,
    __nv_bfloat16* dW_bf16,
    int E,
    int N,
    int K,
    float beta
) {
    const bool has_beta = (beta != 0.0f);
    if (device_is_sm90() && ((N & 63) == 0) && ((K & 63) == 0)) {
        if (((N & 127) == 0) && ((K & 255) == 0)) {
            const int grid_wg = wgmma_grid_for_dw(E, N, K, 256);
            if (has_beta) {
                if (ensure_wgmma_smem_attr<16, kWgmmaSmem256>(k_moe_grouped_gemm_fp8_dw_wgmma<256, true, true>)) {
                    k_moe_grouped_gemm_fp8_dw_wgmma<256, true, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem256, stream>>>(
                        dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                        dW_bf16, E, N, K, beta);
                    return check_launch();
                }
            } else {
                if (ensure_wgmma_smem_attr<17, kWgmmaSmem256>(k_moe_grouped_gemm_fp8_dw_wgmma<256, true, false>)) {
                    k_moe_grouped_gemm_fp8_dw_wgmma<256, true, false><<<grid_wg, kWgmmaThreads, kWgmmaSmem256, stream>>>(
                        dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                        dW_bf16, E, N, K, 0.0f);
                    return check_launch();
                }
            }
        }
        const int grid_wg = wgmma_grid_for_dw(E, N, K, 128);
        const bool full_nk_wg = ((N & 127) == 0) && ((K & 127) == 0);
        if (full_nk_wg) {
            if (has_beta) {
                if (ensure_wgmma_smem_attr<18, kWgmmaSmem128>(k_moe_grouped_gemm_fp8_dw_wgmma<128, true, true>)) {
                    k_moe_grouped_gemm_fp8_dw_wgmma<128, true, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                        dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                        dW_bf16, E, N, K, beta);
                    return check_launch();
                }
            } else {
                if (ensure_wgmma_smem_attr<19, kWgmmaSmem128>(k_moe_grouped_gemm_fp8_dw_wgmma<128, true, false>)) {
                    k_moe_grouped_gemm_fp8_dw_wgmma<128, true, false><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                        dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                        dW_bf16, E, N, K, 0.0f);
                    return check_launch();
                }
            }
        } else {
            if (has_beta) {
                if (ensure_wgmma_smem_attr<20, kWgmmaSmem128>(k_moe_grouped_gemm_fp8_dw_wgmma<128, false, true>)) {
                    k_moe_grouped_gemm_fp8_dw_wgmma<128, false, true><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                        dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                        dW_bf16, E, N, K, beta);
                    return check_launch();
                }
            } else {
                if (ensure_wgmma_smem_attr<21, kWgmmaSmem128>(k_moe_grouped_gemm_fp8_dw_wgmma<128, false, false>)) {
                    k_moe_grouped_gemm_fp8_dw_wgmma<128, false, false><<<grid_wg, kWgmmaThreads, kWgmmaSmem128, stream>>>(
                        dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                        dW_bf16, E, N, K, 0.0f);
                    return check_launch();
                }
            }
        }
    }
    const int n_tiles = (N + kFp8GemmBM - 1) / kFp8GemmBM;
    const int k_tiles = (K + kFp8GemmBN - 1) / kFp8GemmBN;
    const int64_t total_tiles = static_cast<int64_t>(E) * n_tiles * k_tiles;
    const int max_grid = get_sm_count() * 2;
    const int grid = static_cast<int>((total_tiles < max_grid) ? total_tiles : max_grid);
    const bool full_nk = ((N & 127) == 0) && ((K & 127) == 0);
    if (full_nk) {
        if (has_beta) {
            k_moe_grouped_gemm_fp8_dw_mma<true, true><<<grid, kFp8GemmThreads, 0, stream>>>(
                dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                dW_bf16, E, N, K, beta);
        } else {
            k_moe_grouped_gemm_fp8_dw_mma<true, false><<<grid, kFp8GemmThreads, 0, stream>>>(
                dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                dW_bf16, E, N, K, 0.0f);
        }
    } else {
        if (has_beta) {
            k_moe_grouped_gemm_fp8_dw_mma<false, true><<<grid, kFp8GemmThreads, 0, stream>>>(
                dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                dW_bf16, E, N, K, beta);
        } else {
            k_moe_grouped_gemm_fp8_dw_mma<false, false><<<grid, kFp8GemmThreads, 0, stream>>>(
                dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets_i32,
                dW_bf16, E, N, K, 0.0f);
        }
    }
    return check_launch();
}

template <bool GATHER_X>
static inline int launch_fp8_bwd_dw_impl(
    cudaStream_t stream,
    const __nv_bfloat16* dY_perm_bf16,
    const __nv_bfloat16* X_bf16,
    const int32_t* perm_tok_i32,
    const int32_t* expert_offsets_i32,
    __nv_bfloat16* dW_bf16,
    void* fp8_scratch,
    size_t fp8_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K,
    float beta
) {
    const size_t need = osai_moe_fp8_dw_scratch_bytes(E, total_tokens, N, K);
    if (need == 0u) return -2;
    if (!fp8_scratch) return -1;
    if (fp8_scratch_bytes < need) return -3;

    int32_t* pad_offsets = nullptr;
    uint8_t* dY_t_fp8 = nullptr;
    uint8_t* X_t_fp8 = nullptr;
    float* s_dy = nullptr;
    float* s_x = nullptr;
    if (!compute_fp8_dw_scratch_ptrs(
            fp8_scratch, E, total_tokens, N, K, pad_offsets, dY_t_fp8, X_t_fp8, s_dy, s_x)) {
        return -2;
    }

    k_moe_compute_pad_offsets<<<1, kMaxExperts, 0, stream>>>(expert_offsets_i32, pad_offsets, E);
    int rc = check_launch();
    if (rc != 0) return rc;

    const int dy_f_tiles = (N + 31) >> 5;
    const int x_f_tiles  = (K + 31) >> 5;
    const int dy_blocks  = E * dy_f_tiles;
    const int x_blocks   = E * x_f_tiles;
    k_moe_quant_dw_pair<GATHER_X><<<dy_blocks + x_blocks, 256, 0, stream>>>(
        dY_perm_bf16, X_bf16, perm_tok_i32, expert_offsets_i32, pad_offsets,
        dY_t_fp8, X_t_fp8, s_dy, s_x, E, N, K, dy_f_tiles, x_f_tiles, dy_blocks);
    rc = check_launch();
    if (rc != 0) return rc;

    return launch_fp8_dw_gemm(
        stream, dY_t_fp8, X_t_fp8, s_dy, s_x, expert_offsets_i32, pad_offsets,
        dW_bf16, E, N, K, beta);
}

extern "C" int osai_moe_grouped_gemm_fp8_bwd_dw(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* X_perm_bf16,
    const int32_t* expert_offsets_i32,
    void* dW_bf16,
    void* fp8_scratch,
    size_t fp8_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K,
    float beta
) {
    if (!expert_offsets_i32 || !dW_bf16) return -1;
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) return -2;
    if (total_tokens > 0 && (!dY_perm_bf16 || !X_perm_bf16)) return -1;

    if (total_tokens == 0) {
        return osai_moe_grouped_gemm_bwd_dw(
            ctx_stream, dY_perm_bf16, X_perm_bf16, expert_offsets_i32, dW_bf16,
            E, total_tokens, N, K, beta);
    }

    const bool fp8_ok = ((N & 15) == 0) && ((K & 31) == 0) &&
                        is_aligned16(dY_perm_bf16) && is_aligned16(X_perm_bf16) &&
                        is_aligned16(dW_bf16) &&
                        (fp8_scratch == nullptr || is_aligned16(fp8_scratch)) &&
                        device_supports_fp8_mma();
    if (!fp8_ok) {
        return osai_moe_grouped_gemm_bwd_dw(
            ctx_stream, dY_perm_bf16, X_perm_bf16, expert_offsets_i32, dW_bf16,
            E, total_tokens, N, K, beta);
    }

    return launch_fp8_bwd_dw_impl<false>(
        as_stream(ctx_stream),
        static_cast<const __nv_bfloat16*>(dY_perm_bf16),
        static_cast<const __nv_bfloat16*>(X_perm_bf16),
        nullptr,
        expert_offsets_i32,
        static_cast<__nv_bfloat16*>(dW_bf16),
        fp8_scratch,
        fp8_scratch_bytes,
        E, total_tokens, N, K, beta);
}

extern "C" int osai_moe_grouped_gemm_fp8_gather_bwd_dw(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* X_bf16,
    const int32_t* perm_tok_i32,
    const int32_t* expert_offsets_i32,
    void* dW_bf16,
    void* fp8_scratch,
    size_t fp8_scratch_bytes,
    int BT,
    int E,
    int top_k,
    int N,
    int K,
    float beta
) {
    if (!dY_perm_bf16 || !X_bf16 || !perm_tok_i32 || !expert_offsets_i32 || !dW_bf16) {
        return -1;
    }
    if (BT <= 0 || E <= 0 || E > kMaxExperts || top_k <= 0 || top_k > kMaxTopK || N <= 0 || K <= 0) {
        return -2;
    }
    if (BT > INT_MAX / top_k) return -2;
    const int total_tokens = BT * top_k;

    const bool fp8_ok = ((N & 15) == 0) && ((K & 31) == 0) &&
                        is_aligned16(dY_perm_bf16) && is_aligned16(X_bf16) &&
                        is_aligned16(dW_bf16) &&
                        (fp8_scratch == nullptr || is_aligned16(fp8_scratch)) &&
                        device_supports_fp8_mma();
    if (!fp8_ok) {
        size_t xperm_bytes = 0u;
        const bool can_gather = (static_cast<size_t>(K) <= SIZE_MAX / static_cast<size_t>(total_tokens)) &&
                                (static_cast<size_t>(total_tokens) * static_cast<size_t>(K) <= SIZE_MAX / sizeof(uint16_t));
        if (can_gather) {
            xperm_bytes = static_cast<size_t>(total_tokens) * static_cast<size_t>(K) * sizeof(uint16_t);
        }
        if (can_gather && fp8_scratch != nullptr && is_aligned16(fp8_scratch) && fp8_scratch_bytes >= xperm_bytes) {
            int rc = osai_moe_gather_tokens(ctx_stream, X_bf16, perm_tok_i32, fp8_scratch, BT, K, top_k);
            if (rc != 0) return rc;
            return osai_moe_grouped_gemm_bwd_dw(
                ctx_stream, dY_perm_bf16, fp8_scratch, expert_offsets_i32, dW_bf16,
                E, total_tokens, N, K, beta);
        }
        cudaStream_t stream = as_stream(ctx_stream);
        const size_t total = static_cast<size_t>(E) * static_cast<size_t>(N) * static_cast<size_t>(K);
        const int threads = 256;
        size_t blocks = (total + threads - 1u) / threads;
        const size_t max_blocks = static_cast<size_t>(get_sm_count()) * 16u;
        if (blocks > max_blocks) blocks = max_blocks;
        k_moe_grouped_gemm_bwd_dw_gather_scalar<<<static_cast<int>(blocks), threads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(dY_perm_bf16),
            static_cast<const __nv_bfloat16*>(X_bf16),
            perm_tok_i32,
            expert_offsets_i32,
            static_cast<__nv_bfloat16*>(dW_bf16),
            E, N, K, beta);
        return check_launch();
    }

    return launch_fp8_bwd_dw_impl<true>(
        as_stream(ctx_stream),
        static_cast<const __nv_bfloat16*>(dY_perm_bf16),
        static_cast<const __nv_bfloat16*>(X_bf16),
        perm_tok_i32,
        expert_offsets_i32,
        static_cast<__nv_bfloat16*>(dW_bf16),
        fp8_scratch,
        fp8_scratch_bytes,
        E, total_tokens, N, K, beta);
}
