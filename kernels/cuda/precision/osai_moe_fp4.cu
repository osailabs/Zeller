#include "osai_moe_fp4.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>

namespace {

/* ===========================================================================
 * Constants & Architecture Guards
 * =========================================================================== */

constexpr int kMaxExperts  = 128;
constexpr int kMaxDevCache = 64;
constexpr size_t kSlabAlign = 256u;

constexpr float kE2M1Max            = 6.0f;
constexpr float kFp8E4M3Max         = 448.0f;
constexpr float kNvfp4MaxCombined   = kE2M1Max * kFp8E4M3Max; /* 2688.0f */
constexpr float kInvNvfp4MaxCombined = 1.0f / kNvfp4MaxCombined;
constexpr float kMinAmax            = 1e-12f;

/* Balanced 16-bit Rademacher sign mask matching osai_fp4.cu (8 ones=-1, 8 zeros=+1). */
constexpr uint32_t kRhtSignMask = 0x6B54u;

/* Philox-4x32-7 multipliers and Weyl constants matching osai_fp4.cu. */
constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;

/* Operand salt constants so concurrent operands get independent Philox streams. */
constexpr uint32_t kSaltMoeFwdX   = 0x40000001u;
constexpr uint32_t kSaltMoeFwdW   = 0x40000002u;
constexpr uint32_t kSaltMoeDxDY   = 0x50000001u;
constexpr uint32_t kSaltMoeDxW    = 0x50000002u;

/* Native Blackwell sm_120a OMMA.SF.16864 grouped GEMM tile geometry (48 KB static smem). */
constexpr int kFp4BM      = 128;
constexpr int kFp4BN      = 128;
constexpr int kFp4BK      = 128; /* 128 E2M1 elems == 64 bytes/row (matches FP8 swz64b!) */
constexpr int kFp4BKBytes = kFp4BK >> 1;
constexpr int kFp4Stages  = 3;
constexpr int kFp4Threads = 256; /* 8 warps: 4(M) x 2(N), each warp 32x64 */
constexpr int kFp4SmemBytes =
    kFp4Stages * (kFp4BM * kFp4BKBytes + kFp4BN * kFp4BKBytes); /* 49,152 B exact */

static_assert(kFp4SmemBytes == 49152, "FP4 OMMA static smem must be 48 KB");
static_assert(kFp4SmemBytes >= kFp4BM * kFp4BN * 2,
              "48 KB smem must accommodate 32 KB [128,128] BF16 epilogue buffer");

/* Hopper sm_90a / non-sm_120a exact-dequant mma.sync.m16n8k16.bf16 geometry (48 KB static smem). */
constexpr int kEmuBM      = 128;
constexpr int kEmuBN      = 128;
constexpr int kEmuBK      = 32;  /* 32 elems * 2 B = 64 B/row (swz32 BF16) */
constexpr int kEmuStages  = 3;
constexpr int kEmuThreads = 256;
constexpr int kEmuSmemBytes =
    kEmuStages * (kEmuBM * kEmuBK + kEmuBN * kEmuBK) * 2; /* 49,152 B exact */

static_assert(kEmuSmemBytes == 49152, "Emulated FP4 BF16-MMA static smem must be 48 KB");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define OSAI_MOE_FP4_HAS_PTX_E2M1 1
#else
#define OSAI_MOE_FP4_HAS_PTX_E2M1 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define OSAI_MOE_FP4_HAS_SM120A 1
#else
#define OSAI_MOE_FP4_HAS_SM120A 0
#endif

/* ===========================================================================
 * Lock-Free Device Property Cache (Zero std::mutex / std::lock_guard)
 * =========================================================================== */

std::atomic<int> g_sm_count[kMaxDevCache];
std::atomic<int> g_sm120_cap[kMaxDevCache];
std::atomic<int> g_sm120_stub_ok[4][kMaxDevCache];

static inline int get_sm_count() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 48;
    if (dev >= 0 && dev < kMaxDevCache) {
        int c = g_sm_count[dev].load(std::memory_order_relaxed);
        if (c > 0) return c;
        int sm = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
            g_sm_count[dev].store(sm, std::memory_order_relaxed);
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

static inline bool device_is_sm120_plus() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev >= 0 && dev < kMaxDevCache) {
        int c = g_sm120_cap[dev].load(std::memory_order_relaxed);
        if (c != 0) return c > 0;
    }
    int major = 0, minor = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
              (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
              (major >= 12);
    if (dev >= 0 && dev < kMaxDevCache) {
        g_sm120_cap[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    return ok;
}

template <int SLOT, typename KernelFn>
static inline bool sm120_kernel_real(KernelFn fn) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevCache) return false;
    int c = g_sm120_stub_ok[SLOT][dev].load(std::memory_order_relaxed);
    if (c != 0) return c > 0;
    cudaFuncAttributes attr{};
    bool ok = (cudaFuncGetAttributes(&attr, fn) == cudaSuccess) && (attr.numRegs >= 32);
    if (!ok) (void)cudaGetLastError();
    g_sm120_stub_ok[SLOT][dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    return ok;
}

static inline cudaStream_t as_stream(void* ctx_stream) {
    return static_cast<cudaStream_t>(ctx_stream);
}

static inline int check_launch() {
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

/* ===========================================================================
 * Scratch Layout & Overflow-Safe Sizing
 * =========================================================================== */

__host__ __device__ __forceinline__ size_t align_up_sz(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

__host__ __device__ __forceinline__ uintptr_t align_up_ptr(uintptr_t p, size_t a) {
    return (p + (a - 1u)) & ~(a - 1u);
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__host__ __device__ __forceinline__ int fmt_block_size(int format) {
    return (format == OSAI_MOE_FP4_NVFP4) ? 16 : 32;
}

static inline bool fmt_valid(int format) {
    return format == OSAI_MOE_FP4_MXFP4 || format == OSAI_MOE_FP4_NVFP4;
}

static inline bool safe_mul(size_t a, size_t b, size_t& out) {
    if (b != 0u && a > (SIZE_MAX / b)) return false;
    out = a * b;
    return true;
}

static inline bool safe_add_aligned(size_t& acc, size_t bytes) {
    const size_t aligned = align_up_sz(bytes, kSlabAlign);
    if (aligned < bytes) return false;
    if (acc > SIZE_MAX - aligned) return false;
    acc += aligned;
    return true;
}

struct __align__(16) MoeFp4Ctrl {
    float amax_a;
    float amax_b;
    float ts_a;
    float ts_b;
    float alpha;
    uint32_t pad[3];
};

static_assert(sizeof(MoeFp4Ctrl) == 32u, "MoeFp4Ctrl must be 32 bytes");

struct MoeFp4ScratchLayout {
    uint8_t* a_fp4;    /* [total_tokens, k_pad / 2] packed E2M1 */
    uint8_t* b_fp4;    /* [E, n_out, k_pad / 2] packed E2M1 */
    uint8_t* sf_a;     /* [total_tokens, sf_stride] UE4M3 or UE8M0 */
    uint8_t* sf_b;     /* [E, n_out, sf_stride] UE4M3 or UE8M0 */
    MoeFp4Ctrl* ctrl;
    int k_pad;
    int sf_stride;
};

static bool op_scratch_bytes(int E, int total_tokens, int n_out, int k_red, int format, size_t& out_bytes) {
    const int bs = fmt_block_size(format);
    const size_t k_pad = align_up_sz(static_cast<size_t>(k_red), 128u);
    if (k_pad < static_cast<size_t>(k_red)) return false;
    const size_t k_packed = k_pad >> 1;
    const size_t sf_raw = (static_cast<size_t>(k_red) + static_cast<size_t>(bs) - 1u) / static_cast<size_t>(bs);
    const size_t sf_stride = align_up_sz(sf_raw, 8u);
    if (sf_stride < sf_raw) return false;

    size_t a_fp4 = 0u, b_fp4 = 0u, en = 0u, sf_a = 0u, sf_b = 0u;
    if (!safe_mul(static_cast<size_t>(E), static_cast<size_t>(n_out), en)) return false;
    if (!safe_mul(static_cast<size_t>(total_tokens), k_packed, a_fp4)) return false;
    if (!safe_mul(en, k_packed, b_fp4)) return false;
    if (!safe_mul(static_cast<size_t>(total_tokens), sf_stride, sf_a)) return false;
    if (!safe_mul(en, sf_stride, sf_b)) return false;

    size_t acc = kSlabAlign; /* head alignment slack */
    if (!safe_add_aligned(acc, a_fp4)) return false;
    if (!safe_add_aligned(acc, b_fp4)) return false;
    if (!safe_add_aligned(acc, sf_a)) return false;
    if (!safe_add_aligned(acc, sf_b)) return false;
    if (!safe_add_aligned(acc, sizeof(MoeFp4Ctrl))) return false;
    out_bytes = acc;
    return true;
}

static bool carve_scratch(
    void* scratch,
    size_t scratch_bytes,
    int E,
    int total_tokens,
    int n_out,
    int k_red,
    int format,
    MoeFp4ScratchLayout& out
) {
    if (!scratch || scratch_bytes == 0u) return false;
    const uintptr_t base0 = reinterpret_cast<uintptr_t>(scratch);
    const uintptr_t base = align_up_ptr(base0, kSlabAlign);
    const size_t head_pad = static_cast<size_t>(base - base0);
    if (head_pad > scratch_bytes) return false;

    const int bs = fmt_block_size(format);
    const size_t k_pad = align_up_sz(static_cast<size_t>(k_red), 128u);
    const size_t k_packed = k_pad >> 1;
    const size_t sf_raw = (static_cast<size_t>(k_red) + static_cast<size_t>(bs) - 1u) / static_cast<size_t>(bs);
    const size_t sf_stride = align_up_sz(sf_raw, 8u);

    const size_t en = static_cast<size_t>(E) * static_cast<size_t>(n_out);
    const size_t a_fp4 = align_up_sz(static_cast<size_t>(total_tokens) * k_packed, kSlabAlign);
    const size_t b_fp4 = align_up_sz(en * k_packed, kSlabAlign);
    const size_t sf_a  = align_up_sz(static_cast<size_t>(total_tokens) * sf_stride, kSlabAlign);
    const size_t sf_b  = align_up_sz(en * sf_stride, kSlabAlign);
    const size_t ctrl_b = align_up_sz(sizeof(MoeFp4Ctrl), kSlabAlign);
    if (head_pad + a_fp4 + b_fp4 + sf_a + sf_b + ctrl_b > scratch_bytes) return false;

    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    out.a_fp4 = p; p += a_fp4;
    out.b_fp4 = p; p += b_fp4;
    out.sf_a  = p; p += sf_a;
    out.sf_b  = p; p += sf_b;
    out.ctrl  = reinterpret_cast<MoeFp4Ctrl*>(p);
    out.k_pad = static_cast<int>(k_pad);
    out.sf_stride = static_cast<int>(sf_stride);
    return true;
}

/* ===========================================================================
 * Low-Level PTX & FP4 Math Helpers (matching osai_fp4.cu exactly)
 * =========================================================================== */

__device__ __forceinline__ bool is_nan_f32_bits(float x) {
    return (__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

template <int GROUP_LANES>
__device__ __forceinline__ float group_reduce_max(float v) {
    #pragma unroll
    for (int m = GROUP_LANES >> 1; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

__device__ __forceinline__ void atomic_max_nonneg_f32(float* addr, float val) {
    if (val > 0.0f) {
        const int cur = __ldcg(reinterpret_cast<const int*>(addr));
        if (val > __int_as_float(cur)) {
            atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
        }
    }
}

template <int MAX_WARPS>
__device__ __forceinline__ void block_reduce_amax_atomic(float local_max, float* out_amax) {
    local_max = warp_reduce_max(local_max);
    __shared__ float s_warp_max[MAX_WARPS];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        const int n_warps = blockDim.x >> 5;
        float v = (lane < n_warps) ? s_warp_max[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) atomic_max_nonneg_f32(out_amax, v);
    }
}

__device__ __forceinline__ float e2m1_to_f32(uint32_t code) {
    const uint32_t sign = (code & 8u) << 28;
    const uint32_t mag  = code & 7u;
    const uint32_t exp  = (126u + (mag >> 1)) << 23;
    const uint32_t mant = ((mag >= 2u) ? (mag & 1u) : 0u) << 22;
    const uint32_t bits = (mag == 0u) ? sign : (sign | exp | mant);
    return __uint_as_float(bits);
}

#if !OSAI_MOE_FP4_HAS_PTX_E2M1
__device__ __forceinline__ uint32_t f32_to_e2m1_rtne_sw(float x) {
    if (is_nan_f32_bits(x)) return 7u;
    const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
    const float a = fabsf(x);
    uint32_t mag = 0u;
    mag += static_cast<uint32_t>(a >  0.25f);
    mag += static_cast<uint32_t>(a >= 0.75f);
    mag += static_cast<uint32_t>(a >  1.25f);
    mag += static_cast<uint32_t>(a >= 1.75f);
    mag += static_cast<uint32_t>(a >  2.50f);
    mag += static_cast<uint32_t>(a >= 3.50f);
    mag += static_cast<uint32_t>(a >  5.00f);
    return sign | mag;
}
#endif

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_rtne(float x0, float x1) {
#if OSAI_MOE_FP4_HAS_PTX_E2M1
    unsigned short tmp;
    asm("{ .reg .b8 __t;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 __t, %2, %1;\n"
        "  mov.b16 %0, {__t, 0}; }\n"
        : "=h"(tmp)
        : "f"(x0), "f"(x1));
    return static_cast<uint8_t>(tmp & 0xffu);
#else
    return static_cast<uint8_t>(f32_to_e2m1_rtne_sw(x0) | (f32_to_e2m1_rtne_sw(x1) << 4));
#endif
}

__device__ __forceinline__ uint2 philox4x32_pair(
    uint64_t seed,
    uint32_t step,
    uint32_t salt,
    uint64_t elem_pair_idx
) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(elem_pair_idx);
    uint32_t c1 = static_cast<uint32_t>(elem_pair_idx >> 32);
    uint32_t c2 = step;
    uint32_t c3 = salt;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        const uint32_t hi0 = __umulhi(kPhiloxM0, c0);
        const uint32_t lo0 = kPhiloxM0 * c0;
        const uint32_t hi1 = __umulhi(kPhiloxM1, c2);
        const uint32_t lo1 = kPhiloxM1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }
    return make_uint2(c0, c1);
}

__device__ __forceinline__ uint32_t f32_to_e2m1_sr(float x, uint32_t rng) {
    if (is_nan_f32_bits(x)) return 7u;
    const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
    const float a = fminf(fabsf(x), kE2M1Max);
    uint32_t lo_idx = 0u;
    lo_idx += static_cast<uint32_t>(a >= 0.5f);
    lo_idx += static_cast<uint32_t>(a >= 1.0f);
    lo_idx += static_cast<uint32_t>(a >= 1.5f);
    lo_idx += static_cast<uint32_t>(a >= 2.0f);
    lo_idx += static_cast<uint32_t>(a >= 3.0f);
    lo_idx += static_cast<uint32_t>(a >= 4.0f);
    lo_idx += static_cast<uint32_t>(a >= 6.0f);
    const float lo_val = e2m1_to_f32(lo_idx);
    const float inv_w = (lo_idx < 4u) ? 2.0f : ((lo_idx < 6u) ? 1.0f : ((lo_idx == 6u) ? 0.5f : 0.0f));
    const float p = (a - lo_val) * inv_w;
    const float u = static_cast<float>(rng >> 8) * (1.0f / 16777216.0f);
    const uint32_t mag = lo_idx + static_cast<uint32_t>((lo_idx < 7u) && (u < p));
    return sign | mag;
}

template <bool USE_SR>
__device__ __forceinline__ uint8_t cvt_pair_e2m1(
    float x0,
    float x1,
    uint64_t seed,
    uint32_t step,
    uint32_t salt,
    uint64_t pair_idx
) {
    if constexpr (USE_SR) {
        const uint2 r = philox4x32_pair(seed, step, salt, pair_idx);
        return static_cast<uint8_t>(f32_to_e2m1_sr(x0, r.x) | (f32_to_e2m1_sr(x1, r.y) << 4));
    } else {
        return f32x2_to_e2m1x2_rtne(x0, x1);
    }
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    const uint32_t u = static_cast<uint32_t>(b & 0x7fu);
    if (u == 0x7fu) return 0.0f;
    const uint32_t exp = u >> 3;
    const uint32_t mant = u & 7u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    if (b == 0xffu) return 0.0f;
    if (b == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

template <bool IS_NVFP4>
__device__ __forceinline__ void compute_block_scale(
    float block_amax,
    float inv_ts,
    float& out_inv_eff,
    uint8_t& out_byte
) {
    if constexpr (IS_NVFP4) {
        const float rel_s = block_amax * (inv_ts * (1.0f / kE2M1Max));
        const float clamped = fminf(fmaxf(rel_s, 0.0f), kFp8E4M3Max);
        const uint8_t b = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3)) & 0x7fu;
        const float dec = ue4m3_to_f32(b);
        out_byte = b;
        out_inv_eff = (dec > 0.0f) ? __fdiv_rn(inv_ts, dec) : 0.0f;
    } else {
        int e = 1;
        if (block_amax > 0.0f) {
            const int biased = static_cast<int>((__float_as_uint(block_amax) >> 23) & 0xffu);
            e = biased - 2; /* floor(log2(amax)) - emax(E2M1=2) + 127 */
            if (e < 1) e = 1;
            if (e > 253) e = 253;
        }
        out_byte = static_cast<uint8_t>(e);
        out_inv_eff = __uint_as_float(static_cast<uint32_t>(254 - e) << 23);
    }
}

/* Exact register-resident 16x16 Random Hadamard Transform across 8 consecutive lanes. */
__device__ __forceinline__ float rht_sign(int idx16) {
    return ((kRhtSignMask >> (idx16 & 15)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void rht16_fwd_pair(float& x0, float& x1, int lane8) {
    x0 *= rht_sign(lane8 << 1);
    x1 *= rht_sign((lane8 << 1) | 1);
    const float t0 = x0 + x1;
    const float t1 = x0 - x1;
    x0 = t0;
    x1 = t1;
    #pragma unroll
    for (int m = 1; m < 8; m <<= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, x0, m);
        const float o1 = __shfl_xor_sync(0xffffffffu, x1, m);
        const bool hi = (lane8 & m) != 0;
        x0 = hi ? (o0 - x0) : (x0 + o0);
        x1 = hi ? (o1 - x1) : (x1 + o1);
    }
    x0 *= 0.25f;
    x1 *= 0.25f;
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#else
    (void)smem_ptr;
    return 0u;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = smem_u32addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
#else
    (void)smem_ptr; (void)gmem_ptr;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void cp_async_16b_zero(void* smem_ptr, const void* gmem_ptr, int valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = smem_u32addr(smem_ptr);
    const int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(gmem_ptr), "r"(src_size));
#else
    (void)smem_ptr; (void)gmem_ptr; (void)valid;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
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

__device__ __forceinline__ void load_bf16_pair_safe(
    const __nv_bfloat16* __restrict__ row_ptr,
    int col0,
    int cols,
    bool valid_row,
    float& x0,
    float& x1
) {
    if (valid_row && (col0 + 1) < cols) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(row_ptr + col0);
        const float2 f2 = __bfloat1622float2(b2);
        x0 = f2.x;
        x1 = f2.y;
    } else if (valid_row && col0 < cols) {
        x0 = __bfloat162float(row_ptr[col0]);
        x1 = 0.0f;
    } else {
        x0 = 0.0f;
        x1 = 0.0f;
    }
}

__device__ __forceinline__ float max_abs_bf16x8(uint4 r) {
    __nv_bfloat162 b[4];
    std::memcpy(b, &r, sizeof(b));
    __nv_bfloat162 m = __habs2(b[0]);
    m = __hmax2(m, __habs2(b[1]));
    m = __hmax2(m, __habs2(b[2]));
    m = __hmax2(m, __habs2(b[3]));
    const float2 f = __bfloat1622float2(m);
    return fmaxf(f.x, f.y);
}

/* ===========================================================================
 * Stage 1: NVFP4 Control Block & Global Tensor Amax Reduction (CUDA-Graph Safe)
 * =========================================================================== */

__global__ void __launch_bounds__(32) k_moefp4_reset_ctrl(MoeFp4Ctrl* ctrl) {
    if (threadIdx.x == 0) {
        ctrl->amax_a = 0.0f;
        ctrl->amax_b = 0.0f;
        ctrl->ts_a   = 1.0f;
        ctrl->ts_b   = 1.0f;
        ctrl->alpha  = 1.0f;
    }
}

__device__ __forceinline__ float absmax_raw_slice(
    const __nv_bfloat16* __restrict__ src,
    size_t n,
    int local_bid,
    int local_grid
) {
    float local_max = 0.0f;
    const size_t tid = static_cast<size_t>(local_bid) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(local_grid) * blockDim.x;
    if (is_aligned16(src)) {
        const size_t n_vec = n >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n_vec; i += stride) {
            local_max = fmaxf(local_max, max_abs_bf16x8(ld_cs_u4(src_v + i)));
        }
        const size_t tail = n_vec << 3;
        for (size_t i = tail + tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    }
    return local_max;
}

__device__ __forceinline__ float absmax_rht16_row_slice(
    const __nv_bfloat16* __restrict__ src,
    int rows,
    int cols,
    int local_bid,
    int local_grid
) {
    float local_max = 0.0f;
    const int n_chunks_row = cols >> 4;
    const int64_t total_chunks = static_cast<int64_t>(rows) * n_chunks_row;
    const int grp_global = local_bid * (blockDim.x >> 3) + (threadIdx.x >> 3);
    const int grp_stride = local_grid * (blockDim.x >> 3);
    const int lane8 = threadIdx.x & 7;
    const int64_t iters = (total_chunks + grp_stride - 1) / grp_stride;
    for (int64_t it = 0; it < iters; ++it) {
        const int64_t ch = static_cast<int64_t>(grp_global) + it * grp_stride;
        const bool ok = (ch < total_chunks);
        const int r = ok ? static_cast<int>(ch / n_chunks_row) : 0;
        const int cb = ok ? static_cast<int>(ch - static_cast<int64_t>(r) * n_chunks_row) : 0;
        float x0, x1;
        load_bf16_pair_safe(src + static_cast<size_t>(r) * cols, (cb << 4) + (lane8 << 1), cols, ok, x0, x1);
        rht16_fwd_pair(x0, x1, lane8);
        if (ok) local_max = fmaxf(local_max, fmaxf(fabsf(x0), fabsf(x1)));
    }
    return local_max;
}

/* Column-wise post-RHT-16 absmax on W[E, N, K] for bwd_dx (reduction along N). */
__device__ __forceinline__ float absmax_rht16_w_col_slice(
    const __nv_bfloat16* __restrict__ W,
    int E,
    int N,
    int K,
    int local_bid,
    int local_grid
) {
    float local_max = 0.0f;
    const int n_chunks_col = N >> 4;
    const int64_t total_chunks = static_cast<int64_t>(E) * K * n_chunks_col;
    const int grp_global = local_bid * (blockDim.x >> 3) + (threadIdx.x >> 3);
    const int grp_stride = local_grid * (blockDim.x >> 3);
    const int lane8 = threadIdx.x & 7;
    const int64_t iters = (total_chunks + grp_stride - 1) / grp_stride;
    const int64_t k_chunks = static_cast<int64_t>(K) * n_chunks_col;
    for (int64_t it = 0; it < iters; ++it) {
        const int64_t ch = static_cast<int64_t>(grp_global) + it * grp_stride;
        float x0 = 0.0f, x1 = 0.0f;
        const bool ok = (ch < total_chunks);
        if (ok) {
            const int e = static_cast<int>(ch / k_chunks);
            const int64_t rem = ch - static_cast<int64_t>(e) * k_chunks;
            const int nb = static_cast<int>(rem / K);
            const int k = static_cast<int>(rem - static_cast<int64_t>(nb) * K);
            const int n0 = (nb << 4) + (lane8 << 1);
            const __nv_bfloat16* We = W + static_cast<size_t>(e) * N * K;
            x0 = __bfloat162float(We[static_cast<size_t>(n0) * K + k]);
            x1 = __bfloat162float(We[static_cast<size_t>(n0 + 1) * K + k]);
        }
        rht16_fwd_pair(x0, x1, lane8);
        if (ok) local_max = fmaxf(local_max, fmaxf(fabsf(x0), fabsf(x1)));
    }
    return local_max;
}

template <bool USE_RHT, bool B_TRANS>
__global__ void __launch_bounds__(256) k_moefp4_amax_pair(
    const __nv_bfloat16* __restrict__ A,
    const int32_t* __restrict__ expert_offsets,
    int E,
    int cols_a,
    int blocks_a,
    const __nv_bfloat16* __restrict__ W,
    int N,
    int K,
    MoeFp4Ctrl* ctrl
) {
    if (blockIdx.x < blocks_a) {
        const int valid_toks = __ldg(expert_offsets + E);
        const float m = (valid_toks <= 0)
            ? 0.0f
            : (USE_RHT
                ? absmax_rht16_row_slice(A, valid_toks, cols_a, blockIdx.x, blocks_a)
                : absmax_raw_slice(A, static_cast<size_t>(valid_toks) * cols_a, blockIdx.x, blocks_a));
        block_reduce_amax_atomic<8>(m, &ctrl->amax_a);
    } else {
        const int lb = blockIdx.x - blocks_a;
        const int lg = gridDim.x - blocks_a;
        const float m = USE_RHT
            ? (B_TRANS
                ? absmax_rht16_w_col_slice(W, E, N, K, lb, lg)
                : absmax_rht16_row_slice(W, E * N, K, lb, lg))
            : absmax_raw_slice(W, static_cast<size_t>(E) * N * K, lb, lg);
        block_reduce_amax_atomic<8>(m, &ctrl->amax_b);
    }
}

__global__ void __launch_bounds__(32) k_moefp4_finalize_ctrl(MoeFp4Ctrl* ctrl) {
    if (threadIdx.x == 0) {
        const float ts_a = fmaxf(ctrl->amax_a, kMinAmax) * kInvNvfp4MaxCombined;
        const float ts_b = fmaxf(ctrl->amax_b, kMinAmax) * kInvNvfp4MaxCombined;
        ctrl->ts_a  = ts_a;
        ctrl->ts_b  = ts_b;
        ctrl->alpha = ts_a * ts_b;
    }
}

/* ===========================================================================
 * Stage 2: Exact FP4 Quantizers (1D Fast, 1D Generic w/ RHT+SR, 2D, Transpose)
 * =========================================================================== */

/* Zero any padded bytes in [cols_raw .. cols_pad) when k_red % 128 != 0. */
__device__ __forceinline__ void zero_row_tails(
    uint8_t* __restrict__ fp4_row,
    uint8_t* __restrict__ sf_row,
    int k_red,
    int k_pad,
    int sf_raw,
    int sf_stride
) {
    const int p_raw = (k_red + 1) >> 1;
    const int p_pad = k_pad >> 1;
    for (int i = p_raw; i < p_pad; ++i) fp4_row[i] = 0u;
    for (int i = sf_raw; i < sf_stride; ++i) sf_row[i] = 0u;
}

/* Fast vectorized 1D quantizer (!RHT, !SR, !2D, k_red % 64 == 0, 16B aligned).
 * 1 thread = 1 uint4 (8 BF16) -> 1 uint32 (8 packed E2M1). */
template <bool IS_NVFP4>
__device__ __forceinline__ void quant_1d_fast_u4_slice(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    const float* __restrict__ ts_ptr,
    int rows,
    int k_red,
    int k_pad,
    int sf_stride,
    int local_bid,
    int local_grid
) {
    constexpr int kBlockSize = IS_NVFP4 ? 16 : 32;
    constexpr int kThreadsPerBlk = kBlockSize >> 3; /* 2 for NVFP4, 4 for MXFP4 */
    const float inv_ts = (IS_NVFP4 && ts_ptr) ? __fdiv_rn(1.0f, *ts_ptr) : 1.0f;

    const int vec_per_row = k_red >> 3;
    const int pad_u32_per_row = k_pad >> 3;
    const int sf_raw = k_red / kBlockSize;
    const int chunks_per_row = k_red >> 6; /* 64 elems = 8 threads */
    const int64_t total_chunks = static_cast<int64_t>(rows) * chunks_per_row;
    const int chunks_per_cta = blockDim.x >> 3;
    const int64_t ch_start = static_cast<int64_t>(local_bid) * chunks_per_cta + (threadIdx.x >> 3);
    const int64_t ch_stride = static_cast<int64_t>(local_grid) * chunks_per_cta;
    const int sub = threadIdx.x & 7;
    const int64_t iters = (total_chunks + ch_stride - 1) / ch_stride;

    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_fp4);

    for (int64_t it = 0; it < iters; ++it) {
        const int64_t ch = ch_start + it * ch_stride;
        const bool valid = (ch < total_chunks);
        const int r = valid ? static_cast<int>(ch / chunks_per_row) : 0;
        const int c_ch = valid ? static_cast<int>(ch - static_cast<int64_t>(r) * chunks_per_row) : 0;

        float2 f0 = make_float2(0.0f, 0.0f);
        float2 f1 = make_float2(0.0f, 0.0f);
        float2 f2 = make_float2(0.0f, 0.0f);
        float2 f3 = make_float2(0.0f, 0.0f);
        if (valid) {
            const uint4 raw = ld_cs_u4(src_v + static_cast<size_t>(r) * vec_per_row + (c_ch << 3) + sub);
            __nv_bfloat162 b[4];
            std::memcpy(b, &raw, sizeof(b));
            f0 = __bfloat1622float2(b[0]);
            f1 = __bfloat1622float2(b[1]);
            f2 = __bfloat1622float2(b[2]);
            f3 = __bfloat1622float2(b[3]);
        }

        float lmax = fmaxf(fabsf(f0.x), fabsf(f0.y));
        lmax = fmaxf(lmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        lmax = fmaxf(lmax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        lmax = fmaxf(lmax, fmaxf(fabsf(f3.x), fabsf(f3.y)));

        const float bmax = group_reduce_max<kThreadsPerBlk>(lmax);
        float inv_eff = 0.0f;
        uint8_t s_byte = 0u;
        compute_block_scale<IS_NVFP4>(bmax, inv_ts, inv_eff, s_byte);

        const uint32_t s_u = static_cast<uint32_t>(s_byte);
        if constexpr (IS_NVFP4) {
            const uint32_t s1 = __shfl_down_sync(0xffffffffu, s_u, 2);
            const uint32_t s2 = __shfl_down_sync(0xffffffffu, s_u, 4);
            const uint32_t s3 = __shfl_down_sync(0xffffffffu, s_u, 6);
            if (valid && sub == 0) {
                const uint32_t sf4 = s_u | (s1 << 8) | (s2 << 16) | (s3 << 24);
                *reinterpret_cast<uint32_t*>(dst_sf + static_cast<size_t>(r) * sf_stride + (c_ch << 2)) = sf4;
            }
        } else {
            const uint32_t s1 = __shfl_down_sync(0xffffffffu, s_u, 4);
            if (valid && sub == 0) {
                const uint16_t sf2 = static_cast<uint16_t>(s_u | (s1 << 8));
                *reinterpret_cast<uint16_t*>(dst_sf + static_cast<size_t>(r) * sf_stride + (c_ch << 1)) = sf2;
            }
        }

        if (valid) {
            const uint32_t p0 = f32x2_to_e2m1x2_rtne(f0.x * inv_eff, f0.y * inv_eff);
            const uint32_t p1 = f32x2_to_e2m1x2_rtne(f1.x * inv_eff, f1.y * inv_eff);
            const uint32_t p2 = f32x2_to_e2m1x2_rtne(f2.x * inv_eff, f2.y * inv_eff);
            const uint32_t p3 = f32x2_to_e2m1x2_rtne(f3.x * inv_eff, f3.y * inv_eff);
            dst_u32[static_cast<size_t>(r) * pad_u32_per_row + (c_ch << 3) + sub] =
                p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
            if (c_ch == chunks_per_row - 1 && sub == 0) {
                if (k_pad > k_red || sf_stride > sf_raw) {
                    zero_row_tails(
                        dst_fp4 + static_cast<size_t>(r) * (k_pad >> 1),
                        dst_sf + static_cast<size_t>(r) * sf_stride,
                        k_red, k_pad, sf_raw, sf_stride);
                }
            }
        }
    }
}

template <bool IS_NVFP4>
__global__ void __launch_bounds__(256) k_moefp4_quant_1d_fast(
    const __nv_bfloat16* __restrict__ A,
    uint8_t* __restrict__ A_fp4,
    uint8_t* __restrict__ sfA,
    const int32_t* __restrict__ expert_offsets,
    int E,
    int k_red,
    int k_pad,
    int sf_stride,
    const MoeFp4Ctrl* __restrict__ ctrl
) {
    const int valid_toks = __ldg(expert_offsets + E);
    if (valid_toks > 0) {
        quant_1d_fast_u4_slice<IS_NVFP4>(
            A, A_fp4, sfA, IS_NVFP4 ? &ctrl->ts_a : nullptr,
            valid_toks, k_red, k_pad, sf_stride, blockIdx.x, gridDim.x);
    }
}

template <bool IS_NVFP4>
__global__ void __launch_bounds__(256) k_moefp4_quant_pair_fast(
    const __nv_bfloat16* __restrict__ A,
    uint8_t* __restrict__ A_fp4,
    uint8_t* __restrict__ sfA,
    const int32_t* __restrict__ expert_offsets,
    int E,
    int blocks_a,
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ sfW,
    int rows_w,
    int k_red,
    int k_pad,
    int sf_stride,
    const MoeFp4Ctrl* __restrict__ ctrl
) {
    if (blockIdx.x < blocks_a) {
        const int valid_toks = __ldg(expert_offsets + E);
        if (valid_toks > 0) {
            quant_1d_fast_u4_slice<IS_NVFP4>(
                A, A_fp4, sfA, IS_NVFP4 ? &ctrl->ts_a : nullptr,
                valid_toks, k_red, k_pad, sf_stride, blockIdx.x, blocks_a);
        }
    } else {
        quant_1d_fast_u4_slice<IS_NVFP4>(
            W, W_fp4, sfW, IS_NVFP4 ? &ctrl->ts_b : nullptr,
            rows_w, k_red, k_pad, sf_stride, blockIdx.x - blocks_a, gridDim.x - blocks_a);
    }
}

/* Generic 1D row-major quantizer supporting RHT-16, Philox SR, and arbitrary k_red. */
template <bool IS_NVFP4, bool USE_RHT, bool USE_SR>
__device__ __forceinline__ void quant_1d_generic_slice(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    const float* __restrict__ ts_ptr,
    int rows,
    int k_red,
    int k_pad,
    int sf_stride,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt,
    int local_bid,
    int local_grid
) {
    constexpr int kBlockSize  = IS_NVFP4 ? 16 : 32;
    constexpr int kGroupLanes = kBlockSize >> 1; /* 8 for NVFP4, 16 for MXFP4 */
    const float inv_ts = (IS_NVFP4 && ts_ptr) ? __fdiv_rn(1.0f, *ts_ptr) : 1.0f;
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;

    const int sf_raw = (k_red + kBlockSize - 1) / kBlockSize;
    const int packed_pad = k_pad >> 1;
    const int64_t total_blocks = static_cast<int64_t>(rows) * sf_raw;

    const int groups_per_cta = blockDim.x / kGroupLanes;
    const int64_t g_start = static_cast<int64_t>(local_bid) * groups_per_cta + (threadIdx.x / kGroupLanes);
    const int64_t g_stride = static_cast<int64_t>(local_grid) * groups_per_cta;
    const int glane = threadIdx.x & (kGroupLanes - 1);
    const int64_t iters = (total_blocks + g_stride - 1) / g_stride;

    for (int64_t it = 0; it < iters; ++it) {
        const int64_t blk_idx = g_start + it * g_stride;
        const bool valid_blk = (blk_idx < total_blocks);
        const int r = valid_blk ? static_cast<int>(blk_idx / sf_raw) : 0;
        const int c_blk = valid_blk ? static_cast<int>(blk_idx - static_cast<int64_t>(r) * sf_raw) : 0;
        const int col0 = c_blk * kBlockSize + (glane << 1);

        float x0, x1;
        load_bf16_pair_safe(src + static_cast<size_t>(r) * k_red, col0, k_red, valid_blk, x0, x1);
        if constexpr (USE_RHT) {
            rht16_fwd_pair(x0, x1, threadIdx.x & 7);
        }

        const float block_amax = group_reduce_max<kGroupLanes>(fmaxf(fabsf(x0), fabsf(x1)));
        float inv_eff = 0.0f;
        uint8_t s_byte = 0u;
        compute_block_scale<IS_NVFP4>(block_amax, inv_ts, inv_eff, s_byte);

        if (valid_blk && glane == 0) {
            dst_sf[static_cast<size_t>(r) * sf_stride + c_blk] = s_byte;
            if (c_blk == sf_raw - 1 && (k_pad > k_red || sf_stride > sf_raw)) {
                zero_row_tails(
                    dst_fp4 + static_cast<size_t>(r) * packed_pad,
                    dst_sf + static_cast<size_t>(r) * sf_stride,
                    k_red, k_pad, sf_raw, sf_stride);
            }
        }
        if (valid_blk && col0 < k_red) {
            const uint64_t pair_idx = static_cast<uint64_t>(r) * packed_pad + static_cast<uint64_t>(col0 >> 1);
            dst_fp4[pair_idx] = cvt_pair_e2m1<USE_SR>(x0 * inv_eff, x1 * inv_eff, sr_seed, step, salt, pair_idx);
        }
    }
}

template <bool IS_NVFP4, bool USE_RHT, bool USE_SR>
__global__ void __launch_bounds__(256) k_moefp4_quant_1d_generic(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    const MoeFp4Ctrl* __restrict__ ctrl,
    int is_b,
    const int32_t* __restrict__ expert_offsets,
    int E,
    int rows_fixed,
    int k_red,
    int k_pad,
    int sf_stride,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    const int rows = (expert_offsets != nullptr) ? __ldg(expert_offsets + E) : rows_fixed;
    if (rows <= 0) return;
    const float* ts_ptr = IS_NVFP4 ? (is_b ? &ctrl->ts_b : &ctrl->ts_a) : nullptr;
    quant_1d_generic_slice<IS_NVFP4, USE_RHT, USE_SR>(
        src, dst_fp4, dst_sf, ts_ptr, rows, k_red, k_pad, sf_stride,
        sr_seed, step_ptr, salt, blockIdx.x, gridDim.x);
}

/* 2D block-scaled per-expert row-major quantizer (16x16 NVFP4 / 32x32 MXFP4). */
template <bool IS_NVFP4, bool USE_RHT, bool USE_SR>
__global__ void __launch_bounds__(256) k_moefp4_quant_2d_rowmajor_exp(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ sfW,
    const MoeFp4Ctrl* __restrict__ ctrl,
    int E,
    int N,
    int K,
    int k_pad,
    int sf_stride,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    __shared__ float s_quad_max[4][8];
    __shared__ float s_tile_amax[4];

    constexpr int kBlockSize = IS_NVFP4 ? 16 : 32;
    const float inv_ts = IS_NVFP4 ? __fdiv_rn(1.0f, ctrl->ts_b) : 1.0f;
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;
    const int packed_pad = k_pad >> 1;
    const int sf_raw = (K + kBlockSize - 1) / kBlockSize;

    const int tiles_r = (N + 31) >> 5;
    const int tiles_c = (K + 31) >> 5;
    const int64_t tiles_per_exp = static_cast<int64_t>(tiles_r) * tiles_c;
    const int64_t total_tiles = static_cast<int64_t>(E) * tiles_per_exp;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rl = tid >> 4;
    const int cp = tid & 15;
    const int side = cp >> 3;

    for (int64_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {
        const int e = static_cast<int>(t / tiles_per_exp);
        const int64_t te = t - static_cast<int64_t>(e) * tiles_per_exp;
        const int tr = static_cast<int>(te / tiles_c);
        const int tc = static_cast<int>(te - static_cast<int64_t>(tr) * tiles_c);
        const int r_base = tr << 5;
        const int c_base = tc << 5;
        const int c0 = c_base + (cp << 1);
        const int r0 = r_base + rl;
        const int r1 = r0 + 16;
        const bool vr0 = (r0 < N);
        const bool vr1 = (r1 < N);

        const __nv_bfloat16* W_e = W + static_cast<size_t>(e) * N * K;
        uint8_t* Wf_e = W_fp4 + static_cast<size_t>(e) * N * packed_pad;
        uint8_t* sf_e = sfW + static_cast<size_t>(e) * N * sf_stride;

        float a0, a1, b0, b1;
        load_bf16_pair_safe(W_e + static_cast<size_t>(r0) * K, c0, K, vr0, a0, a1);
        load_bf16_pair_safe(W_e + static_cast<size_t>(r1) * K, c0, K, vr1, b0, b1);

        if constexpr (USE_RHT) {
            rht16_fwd_pair(a0, a1, tid & 7);
            rht16_fwd_pair(b0, b1, tid & 7);
        }

        const float max_p0 = fmaxf(fabsf(a0), fabsf(a1));
        const float max_p1 = fmaxf(fabsf(b0), fabsf(b1));

        if constexpr (IS_NVFP4) {
            const float m0_l = group_reduce_max<8>(side == 0 ? max_p0 : 0.0f);
            const float m0_r = group_reduce_max<8>(side == 1 ? max_p0 : 0.0f);
            const float m1_l = group_reduce_max<8>(side == 0 ? max_p1 : 0.0f);
            const float m1_r = group_reduce_max<8>(side == 1 ? max_p1 : 0.0f);
            const float w0_l = fmaxf(m0_l, __shfl_xor_sync(0xffffffffu, m0_l, 16));
            const float w0_r = fmaxf(m0_r, __shfl_xor_sync(0xffffffffu, m0_r, 16));
            const float w1_l = fmaxf(m1_l, __shfl_xor_sync(0xffffffffu, m1_l, 16));
            const float w1_r = fmaxf(m1_r, __shfl_xor_sync(0xffffffffu, m1_r, 16));
            if (lane == 0) { s_quad_max[0][warp] = w0_l; s_quad_max[2][warp] = w1_l; }
            if (lane == 8) { s_quad_max[1][warp] = w0_r; s_quad_max[3][warp] = w1_r; }
            __syncthreads();
            if (warp == 0 && lane < 4) {
                float qm = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) qm = fmaxf(qm, s_quad_max[lane][w]);
                s_tile_amax[lane] = qm;
            }
            __syncthreads();
        } else {
            const float wmax = warp_reduce_max(fmaxf(max_p0, max_p1));
            if (lane == 0) s_quad_max[0][warp] = wmax;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? s_quad_max[0][lane] : 0.0f;
                v = warp_reduce_max(v);
                if (lane == 0) s_tile_amax[0] = v;
            }
            __syncthreads();
        }

        const int q0 = IS_NVFP4 ? side : 0;
        const int q1 = IS_NVFP4 ? (2 + side) : 0;
        float inv0, inv1; uint8_t sb0, sb1;
        compute_block_scale<IS_NVFP4>(s_tile_amax[q0], inv_ts, inv0, sb0);
        compute_block_scale<IS_NVFP4>(s_tile_amax[q1], inv_ts, inv1, sb1);

        if constexpr (IS_NVFP4) {
            const int c_sf = (c_base >> 4) + side;
            if (((tid & 7) == 0) && c_sf < sf_raw) {
                if (vr0) sf_e[static_cast<size_t>(r0) * sf_stride + c_sf] = sb0;
                if (vr1) sf_e[static_cast<size_t>(r1) * sf_stride + c_sf] = sb1;
            }
        } else {
            const int c_sf = c_base >> 5;
            if (cp == 0 && c_sf < sf_raw) {
                if (vr0) sf_e[static_cast<size_t>(r0) * sf_stride + c_sf] = sb0;
                if (vr1) sf_e[static_cast<size_t>(r1) * sf_stride + c_sf] = sb1;
            }
        }

        const uint64_t exp_base_p = static_cast<uint64_t>(e) * N * packed_pad;
        if (vr0 && c0 < K) {
            const uint64_t p_idx = exp_base_p + static_cast<uint64_t>(r0) * packed_pad + static_cast<uint64_t>(c0 >> 1);
            Wf_e[static_cast<size_t>(r0) * packed_pad + (c0 >> 1)] =
                cvt_pair_e2m1<USE_SR>(a0 * inv0, a1 * inv0, sr_seed, step, salt, p_idx);
        }
        if (vr1 && c0 < K) {
            const uint64_t p_idx = exp_base_p + static_cast<uint64_t>(r1) * packed_pad + static_cast<uint64_t>(c0 >> 1);
            Wf_e[static_cast<size_t>(r1) * packed_pad + (c0 >> 1)] =
                cvt_pair_e2m1<USE_SR>(b0 * inv1, b1 * inv1, sr_seed, step, salt, p_idx);
        }
        if (tc == tiles_c - 1 && cp == 0 && (k_pad > K || sf_stride > sf_raw)) {
            if (vr0) zero_row_tails(Wf_e + static_cast<size_t>(r0) * packed_pad, sf_e + static_cast<size_t>(r0) * sf_stride, K, k_pad, sf_raw, sf_stride);
            if (vr1) zero_row_tails(Wf_e + static_cast<size_t>(r1) * packed_pad, sf_e + static_cast<size_t>(r1) * sf_stride, K, k_pad, sf_raw, sf_stride);
        }
        __syncthreads();
    }
}

/* Per-expert coalesced 32x32 transpose + quantize W[E, N, K] -> W_t_fp4[E, K, N_pad] for bwd_dx. */
template <bool IS_NVFP4, bool USE_RHT, bool USE_SR, bool USE_2D>
__global__ void __launch_bounds__(256) k_moefp4_transpose_quant_w(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ Wt_fp4,
    uint8_t* __restrict__ sfWt,
    const MoeFp4Ctrl* __restrict__ ctrl,
    int E,
    int N,
    int K,
    int n_pad,
    int sf_stride,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    __shared__ __align__(16) __nv_bfloat16 smem[32][33];

    constexpr int kBlockSize  = IS_NVFP4 ? 16 : 32;
    constexpr int kGroupLanes = kBlockSize >> 1;
    const float inv_ts = IS_NVFP4 ? __fdiv_rn(1.0f, ctrl->ts_b) : 1.0f;
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;

    const int packed_pad = n_pad >> 1;
    const int sf_raw = (N + kBlockSize - 1) / kBlockSize;
    const int tiles_n = (N + 31) >> 5;
    const int tiles_k = (K + 31) >> 5;
    const int64_t tiles_per_exp = static_cast<int64_t>(tiles_n) * tiles_k;
    const int64_t total_tiles = static_cast<int64_t>(E) * tiles_per_exp;

    const int tid = threadIdx.x;
    const int rl = tid >> 4;
    const int cp = tid & 15;

    for (int64_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {
        const int e = static_cast<int>(t / tiles_per_exp);
        const int64_t te = t - static_cast<int64_t>(e) * tiles_per_exp;
        const int tn = static_cast<int>(te / tiles_k);
        const int tk = static_cast<int>(te - static_cast<int64_t>(tn) * tiles_k);
        const int n_base = tn << 5;
        const int k_base = tk << 5;

        const __nv_bfloat16* W_e = W + static_cast<size_t>(e) * N * K;
        uint8_t* Wtf_e = Wt_fp4 + static_cast<size_t>(e) * K * packed_pad;
        uint8_t* sf_e = sfWt + static_cast<size_t>(e) * K * sf_stride;

        const int gk = k_base + (cp << 1);
        const int gn0 = n_base + rl;
        const int gn1 = gn0 + 16;

        __nv_bfloat16 v00 = __float2bfloat16(0.0f), v01 = __float2bfloat16(0.0f);
        __nv_bfloat16 v10 = __float2bfloat16(0.0f), v11 = __float2bfloat16(0.0f);
        if (gn0 < N && (gk + 1) < K) {
            const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(W_e + static_cast<size_t>(gn0) * K + gk);
            v00 = p.x; v01 = p.y;
        } else if (gn0 < N && gk < K) {
            v00 = W_e[static_cast<size_t>(gn0) * K + gk];
        }
        if (gn1 < N && (gk + 1) < K) {
            const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(W_e + static_cast<size_t>(gn1) * K + gk);
            v10 = p.x; v11 = p.y;
        } else if (gn1 < N && gk < K) {
            v10 = W_e[static_cast<size_t>(gn1) * K + gk];
        }

        smem[rl][cp << 1] = v00;
        smem[rl][(cp << 1) | 1] = v01;
        smem[rl + 16][cp << 1] = v10;
        smem[rl + 16][(cp << 1) | 1] = v11;
        __syncthreads();

        float a0 = __bfloat162float(smem[cp << 1][rl]);
        float a1 = __bfloat162float(smem[(cp << 1) | 1][rl]);
        float b0 = __bfloat162float(smem[cp << 1][rl + 16]);
        float b1 = __bfloat162float(smem[(cp << 1) | 1][rl + 16]);

        if constexpr (USE_RHT) {
            rht16_fwd_pair(a0, a1, tid & 7);
            rht16_fwd_pair(b0, b1, tid & 7);
        }

        const float max_p0 = fmaxf(fabsf(a0), fabsf(a1));
        const float max_p1 = fmaxf(fabsf(b0), fabsf(b1));
        float amax0, amax1;

        if constexpr (USE_2D) {
            __shared__ float s_quad_max[4][8];
            __shared__ float s_tile_amax[4];
            const int warp = tid >> 5;
            const int lane = tid & 31;
            if constexpr (IS_NVFP4) {
                const int side = cp >> 3;
                const float m0_l = group_reduce_max<8>(side == 0 ? max_p0 : 0.0f);
                const float m0_r = group_reduce_max<8>(side == 1 ? max_p0 : 0.0f);
                const float m1_l = group_reduce_max<8>(side == 0 ? max_p1 : 0.0f);
                const float m1_r = group_reduce_max<8>(side == 1 ? max_p1 : 0.0f);
                const float w0_l = fmaxf(m0_l, __shfl_xor_sync(0xffffffffu, m0_l, 16));
                const float w0_r = fmaxf(m0_r, __shfl_xor_sync(0xffffffffu, m0_r, 16));
                const float w1_l = fmaxf(m1_l, __shfl_xor_sync(0xffffffffu, m1_l, 16));
                const float w1_r = fmaxf(m1_r, __shfl_xor_sync(0xffffffffu, m1_r, 16));
                if (lane == 0) { s_quad_max[0][warp] = w0_l; s_quad_max[2][warp] = w1_l; }
                if (lane == 8) { s_quad_max[1][warp] = w0_r; s_quad_max[3][warp] = w1_r; }
                __syncthreads();
                if (warp == 0 && lane < 4) {
                    float qm = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) qm = fmaxf(qm, s_quad_max[lane][w]);
                    s_tile_amax[lane] = qm;
                }
                __syncthreads();
                amax0 = s_tile_amax[side];
                amax1 = s_tile_amax[2 + side];
            } else {
                const float wmax = warp_reduce_max(fmaxf(max_p0, max_p1));
                if (lane == 0) s_quad_max[0][warp] = wmax;
                __syncthreads();
                if (warp == 0) {
                    float v = (lane < 8) ? s_quad_max[0][lane] : 0.0f;
                    v = warp_reduce_max(v);
                    if (lane == 0) s_tile_amax[0] = v;
                }
                __syncthreads();
                amax0 = s_tile_amax[0];
                amax1 = s_tile_amax[0];
            }
        } else {
            amax0 = group_reduce_max<kGroupLanes>(max_p0);
            amax1 = group_reduce_max<kGroupLanes>(max_p1);
        }

        float inv0, inv1; uint8_t sb0, sb1;
        compute_block_scale<IS_NVFP4>(amax0, inv_ts, inv0, sb0);
        compute_block_scale<IS_NVFP4>(amax1, inv_ts, inv1, sb1);

        const int or0 = k_base + rl;
        const int or1 = or0 + 16;
        const int oc0 = n_base + (cp << 1);
        const bool vor0 = (or0 < K);
        const bool vor1 = (or1 < K);

        if ((tid & (kGroupLanes - 1)) == 0) {
            const int c_sf = oc0 / kBlockSize;
            if (c_sf < sf_raw) {
                if (vor0) sf_e[static_cast<size_t>(or0) * sf_stride + c_sf] = sb0;
                if (vor1) sf_e[static_cast<size_t>(or1) * sf_stride + c_sf] = sb1;
            }
        }

        const uint64_t exp_base_p = static_cast<uint64_t>(e) * K * packed_pad;
        if (vor0 && oc0 < N) {
            const uint64_t p_idx = exp_base_p + static_cast<uint64_t>(or0) * packed_pad + static_cast<uint64_t>(oc0 >> 1);
            Wtf_e[static_cast<size_t>(or0) * packed_pad + (oc0 >> 1)] =
                cvt_pair_e2m1<USE_SR>(a0 * inv0, a1 * inv0, sr_seed, step, salt, p_idx);
        }
        if (vor1 && oc0 < N) {
            const uint64_t p_idx = exp_base_p + static_cast<uint64_t>(or1) * packed_pad + static_cast<uint64_t>(oc0 >> 1);
            Wtf_e[static_cast<size_t>(or1) * packed_pad + (oc0 >> 1)] =
                cvt_pair_e2m1<USE_SR>(b0 * inv1, b1 * inv1, sr_seed, step, salt, p_idx);
        }
        if (tn == tiles_n - 1 && cp == 0 && (n_pad > N || sf_stride > sf_raw)) {
            if (vor0) zero_row_tails(Wtf_e + static_cast<size_t>(or0) * packed_pad, sf_e + static_cast<size_t>(or0) * sf_stride, N, n_pad, sf_raw, sf_stride);
            if (vor1) zero_row_tails(Wtf_e + static_cast<size_t>(or1) * packed_pad, sf_e + static_cast<size_t>(or1) * sf_stride, N, n_pad, sf_raw, sf_stride);
        }
        __syncthreads();
    }
}

/* ===========================================================================
 * Stage 3A: Native Blackwell sm_120a OMMA.SF.16864 Persistent Grouped GEMM
 * =========================================================================== */

template <bool IS_NVFP4, int KS_SUB>
__device__ __forceinline__ void mma_m16n8k64_e2m1(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    uint32_t sfa,
    uint32_t sfb
) {
#if OSAI_MOE_FP4_HAS_SM120A
    if constexpr (IS_NVFP4) {
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "{%10}, {0, 0}, {%11}, {0, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(sfa), "r"(sfb)
        );
    } else {
        /* MXFP4 scale_vec::2X ue8m0: bid=0 selects bytes [0,1] (k=0..63), bid=2 selects bytes [2,3] (k=64..127). */
        constexpr int BID = (KS_SUB == 0) ? 0 : 2;
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "{%10}, {%11, 0}, {%12}, {%11, 0};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "r"(sfa), "n"(BID), "r"(sfb)
        );
    }
#else
    (void)d; (void)a; (void)b; (void)sfa; (void)sfb;
#endif
}

/* XOR-swizzled 64-byte/row (128 E2M1/row) ldmatrix matching OMMA.SF.16864 layout exactly. */
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_a_16x32b_swz64b(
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

[[maybe_unused]] __device__ __forceinline__ void ldmatrix_b_nt_16x32b_swz64b(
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

template <bool FULL_ROW>
__device__ __forceinline__ void load_128x64b_swz64b(
    uint8_t* __restrict__ smem_dst,
    const uint8_t* __restrict__ src_base,
    size_t row_stride_bytes,
    int row0,
    int row_lim,
    int k_byte0
) {
    constexpr int TOTAL_VEC = 128 * 4; /* 64 / 16 = 4 uint4 chunks per row */
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kFp4Threads) {
        const int r = idx >> 2;
        const int c16 = idx & 3;
        const int c16_swz = c16 ^ ((r >> 1) & 3);
        uint8_t* dst = smem_dst + r * 64 + (c16_swz << 4);
        const int g_r = row0 + r;
        const int g_b = k_byte0 + (c16 << 4);
        if constexpr (FULL_ROW) {
            cp_async_16b(dst, src_base + static_cast<size_t>(g_r) * row_stride_bytes + g_b);
        } else {
            const int valid = (g_r < row_lim);
            const void* gptr = valid
                ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride_bytes + g_b)
                : static_cast<const void*>(src_base);
            cp_async_16b_zero(dst, gptr, valid);
        }
    }
}

template <bool FULL_MN, bool APPLY_ALPHA>
__device__ __forceinline__ void epilogue_store_128x128_alpha(
    __nv_bfloat16* __restrict__ sC,
    const float (&acc)[2][8][4],
    __nv_bfloat16* __restrict__ dst_base,
    size_t dst_stride,
    int row0,
    int row_lim,
    int col0,
    int col_lim,
    float alpha
) {
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;
    const int tid    = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    #pragma unroll
    for (int m16 = 0; m16 < 2; ++m16) {
        const int r0 = warp_m * 32 + m16 * 16 + gid;
        const int r1 = r0 + 8;
        const int r0_swz = r0 & 7;
        #pragma unroll
        for (int n8 = 0; n8 < 8; ++n8) {
            const int c8 = warp_n * 8 + n8;
            const int c8_swz = c8 ^ r0_swz;
            const float v0 = APPLY_ALPHA ? (acc[m16][n8][0] * alpha) : acc[m16][n8][0];
            const float v1 = APPLY_ALPHA ? (acc[m16][n8][1] * alpha) : acc[m16][n8][1];
            const float v2 = APPLY_ALPHA ? (acc[m16][n8][2] * alpha) : acc[m16][n8][2];
            const float v3 = APPLY_ALPHA ? (acc[m16][n8][3] * alpha) : acc[m16][n8][3];
            *reinterpret_cast<uint32_t*>(sC + r0 * 128 + (c8_swz << 3) + tid * 2) = pack_bf16x2(v0, v1);
            *reinterpret_cast<uint32_t*>(sC + r1 * 128 + (c8_swz << 3) + tid * 2) = pack_bf16x2(v2, v3);
        }
    }
    __syncthreads();

    constexpr int TOTAL_VEC = 128 * 16;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kFp4Threads) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int g_r = row0 + r;
        const int g_c = col0 + (c8 << 3);
        if constexpr (FULL_MN) {
            const int c8_swz = c8 ^ (r & 7);
            const uint4 v = *reinterpret_cast<const uint4*>(sC + r * 128 + (c8_swz << 3));
            *reinterpret_cast<uint4*>(dst_base + static_cast<size_t>(g_r) * dst_stride + g_c) = v;
        } else {
            if (g_r < row_lim) {
                if (g_c + 8 <= col_lim) {
                    const int c8_swz = c8 ^ (r & 7);
                    const uint4 v = *reinterpret_cast<const uint4*>(sC + r * 128 + (c8_swz << 3));
                    *reinterpret_cast<uint4*>(dst_base + static_cast<size_t>(g_r) * dst_stride + g_c) = v;
                } else if (g_c < col_lim) {
                    const int c8_swz = c8 ^ (r & 7);
                    const __nv_bfloat16* sp = sC + r * 128 + (c8_swz << 3);
                    for (int i = 0; i < col_lim - g_c; ++i) {
                        dst_base[static_cast<size_t>(g_r) * dst_stride + g_c + i] = sp[i];
                    }
                }
            }
        }
    }
}

template <bool IS_NVFP4, bool FULL_N>
__global__ void __launch_bounds__(kFp4Threads, FULL_N ? 2 : 1) k_moefp4_grouped_gemm_omma(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ sfA,
    const uint8_t* __restrict__ sfB,
    const MoeFp4Ctrl* __restrict__ ctrl,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ C_bf16,
    int E,
    int N_out,
    int k_pad,
    int sf_stride
) {
#if OSAI_MOE_FP4_HAS_SM120A
    struct __align__(16) SmemFp4 {
        uint8_t sA[kFp4Stages][kFp4BM * kFp4BKBytes]; /* 24 KB */
        uint8_t sB[kFp4Stages][kFp4BN * kFp4BKBytes]; /* 24 KB */
    };
    __shared__ SmemFp4 smem;
    __nv_bfloat16* sC_alias = reinterpret_cast<__nv_bfloat16*>(&smem.sA[0][0]);

    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int gid    = lane >> 2;
    const int tid    = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    const int n_tiles = (N_out + kFp4BN - 1) / kFp4BN;
    const int num_k_tiles = k_pad >> 7; /* k_pad is always a multiple of 128 */
    const size_t k_packed = static_cast<size_t>(k_pad >> 1);
    const size_t stride_b_exp = static_cast<size_t>(N_out) * k_packed;
    const size_t stride_sfb_exp = static_cast<size_t>(N_out) * sf_stride;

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
            const int cur_off1 = __ldg(expert_offsets + cur_e + 1);
            cur_me = cur_off1 - cur_off0;
            const int mt = (cur_me > 0) ? ((cur_me + kFp4BM - 1) / kFp4BM) : 0;
            cur_tile_end = cur_tile_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / n_tiles;
        const int n_tile = local - m_tile * n_tiles;
        const int m0 = m_tile * kFp4BM;
        const int n0 = n_tile * kFp4BN;

        const uint8_t* A_e = A_fp4 + static_cast<size_t>(cur_off0) * k_packed;
        const uint8_t* B_e = B_fp4 + static_cast<size_t>(cur_e) * stride_b_exp;
        const uint8_t* sfA_e = sfA + static_cast<size_t>(cur_off0) * sf_stride;
        const uint8_t* sfB_e = sfB + static_cast<size_t>(cur_e) * stride_sfb_exp;

        auto issue_k = [&](int kt, int stage) {
            const int kb = kt << 6; /* 64 bytes per BK=128 E2M1 tile */
            if (m0 + kFp4BM <= cur_me) {
                load_128x64b_swz64b<true>(smem.sA[stage], A_e, k_packed, m0, cur_me, kb);
            } else {
                load_128x64b_swz64b<false>(smem.sA[stage], A_e, k_packed, m0, cur_me, kb);
            }
            if (FULL_N || (n0 + kFp4BN <= N_out)) {
                load_128x64b_swz64b<true>(smem.sB[stage], B_e, k_packed, n0, N_out, kb);
            } else {
                load_128x64b_swz64b<false>(smem.sB[stage], B_e, k_packed, n0, N_out, kb);
            }
        };

        if (0 < num_k_tiles) issue_k(0, 0);
        cp_async_commit();
        if (1 < num_k_tiles) issue_k(1, 1);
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

        const int sfa_r0 = m0 + warp_m * 32 + gid + ((tid == 1) ? 8 : 0);
        const bool sfa_ok0 = (tid <= 1) && (sfa_r0 < cur_me);
        const bool sfa_ok1 = (tid <= 1) && ((sfa_r0 + 16) < cur_me);
        /* Pack per-thread N_out bounds into 16 bits in `sfb_state` (low 16b = col mask, high 16b = N_out - n0_base) */
        const bool is_t0 = (tid == 0);

        int cur_stage = 0;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int nxt_stage = (cur_stage == 0) ? 2 : (cur_stage - 1);
            if (kt + 2 < num_k_tiles) issue_k(kt + 2, nxt_stage);
            cp_async_commit();

            const uint8_t* sA_cur = smem.sA[cur_stage];
            const uint8_t* sB_cur = smem.sB[cur_stage];

            if constexpr (IS_NVFP4) {
                const int sf_off = kt << 3; /* 8 UE4M3 bytes per BK=128 */
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const uint32_t sfa0 = sfa_ok0
                        ? __ldg(reinterpret_cast<const uint32_t*>(sfA_e + static_cast<size_t>(sfa_r0) * sf_stride + sf_off + ks * 4))
                        : 0u;
                    const uint32_t sfa1 = sfa_ok1
                        ? __ldg(reinterpret_cast<const uint32_t*>(sfA_e + static_cast<size_t>(sfa_r0 + 16) * sf_stride + sf_off + ks * 4))
                        : 0u;
                    uint32_t a_reg[2][4];
                    ldmatrix_a_16x32b_swz64b(a_reg[0], sA_cur, warp_m * 32 + 0,  ks * 2);
                    ldmatrix_a_16x32b_swz64b(a_reg[1], sA_cur, warp_m * 32 + 16, ks * 2);
                    #pragma unroll
                    for (int n16 = 0; n16 < 4; ++n16) {
                        const int bn0 = n0 + warp_n * 64 + n16 * 16 + gid;
                        uint32_t b0[2], b1[2];
                        ldmatrix_b_nt_16x32b_swz64b(b0, b1, sB_cur, warp_n * 64 + n16 * 16, ks * 2);
                        {
                            const uint32_t sfb0 = (is_t0 && (FULL_N || bn0 < N_out))
                                ? __ldg(reinterpret_cast<const uint32_t*>(sfB_e + static_cast<size_t>(bn0) * sf_stride + sf_off + ks * 4))
                                : 0u;
                            mma_m16n8k64_e2m1<true, 0>(acc[0][n16 * 2 + 0], a_reg[0], b0, sfa0, sfb0);
                            mma_m16n8k64_e2m1<true, 0>(acc[1][n16 * 2 + 0], a_reg[1], b0, sfa1, sfb0);
                        }
                        {
                            const uint32_t sfb1 = (is_t0 && (FULL_N || (bn0 + 8) < N_out))
                                ? __ldg(reinterpret_cast<const uint32_t*>(sfB_e + static_cast<size_t>(bn0 + 8) * sf_stride + sf_off + ks * 4))
                                : 0u;
                            mma_m16n8k64_e2m1<true, 0>(acc[0][n16 * 2 + 1], a_reg[0], b1, sfa0, sfb1);
                            mma_m16n8k64_e2m1<true, 0>(acc[1][n16 * 2 + 1], a_reg[1], b1, sfa1, sfb1);
                        }
                    }
                }
            } else {
                const int sf_off = kt << 2; /* 4 UE8M0 bytes per BK=128 */
                const uint32_t sfa0 = sfa_ok0
                    ? __ldg(reinterpret_cast<const uint32_t*>(sfA_e + static_cast<size_t>(sfa_r0) * sf_stride + sf_off))
                    : 0u;
                const uint32_t sfa1 = sfa_ok1
                    ? __ldg(reinterpret_cast<const uint32_t*>(sfA_e + static_cast<size_t>(sfa_r0 + 16) * sf_stride + sf_off))
                    : 0u;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t a_reg[2][4];
                    ldmatrix_a_16x32b_swz64b(a_reg[0], sA_cur, warp_m * 32 + 0,  ks * 2);
                    ldmatrix_a_16x32b_swz64b(a_reg[1], sA_cur, warp_m * 32 + 16, ks * 2);
                    #pragma unroll
                    for (int n16 = 0; n16 < 4; ++n16) {
                        const int bn0 = n0 + warp_n * 64 + n16 * 16 + gid;
                        uint32_t b0[2], b1[2];
                        ldmatrix_b_nt_16x32b_swz64b(b0, b1, sB_cur, warp_n * 64 + n16 * 16, ks * 2);
                        const uint32_t sfb0 = (is_t0 && (FULL_N || bn0 < N_out))
                            ? __ldg(reinterpret_cast<const uint32_t*>(sfB_e + static_cast<size_t>(bn0) * sf_stride + sf_off))
                            : 0u;
                        if (ks == 0) {
                            mma_m16n8k64_e2m1<false, 0>(acc[0][n16 * 2 + 0], a_reg[0], b0, sfa0, sfb0);
                            mma_m16n8k64_e2m1<false, 0>(acc[1][n16 * 2 + 0], a_reg[1], b0, sfa1, sfb0);
                        } else {
                            mma_m16n8k64_e2m1<false, 1>(acc[0][n16 * 2 + 0], a_reg[0], b0, sfa0, sfb0);
                            mma_m16n8k64_e2m1<false, 1>(acc[1][n16 * 2 + 0], a_reg[1], b0, sfa1, sfb0);
                        }
                        const uint32_t sfb1 = (is_t0 && (FULL_N || (bn0 + 8) < N_out))
                            ? __ldg(reinterpret_cast<const uint32_t*>(sfB_e + static_cast<size_t>(bn0 + 8) * sf_stride + sf_off))
                            : 0u;
                        if (ks == 0) {
                            mma_m16n8k64_e2m1<false, 0>(acc[0][n16 * 2 + 1], a_reg[0], b1, sfa0, sfb1);
                            mma_m16n8k64_e2m1<false, 0>(acc[1][n16 * 2 + 1], a_reg[1], b1, sfa1, sfb1);
                        } else {
                            mma_m16n8k64_e2m1<false, 1>(acc[0][n16 * 2 + 1], a_reg[0], b1, sfa0, sfb1);
                            mma_m16n8k64_e2m1<false, 1>(acc[1][n16 * 2 + 1], a_reg[1], b1, sfa1, sfb1);
                        }
                    }
                }
            }

            cp_async_wait<1>();
            __syncthreads();
            if (++cur_stage == kFp4Stages) cur_stage = 0;
        }

        cp_async_wait<0>();
        __syncthreads();

        const float alpha = IS_NVFP4 ? __ldg(&ctrl->alpha) : 1.0f;
        __nv_bfloat16* C_e = C_bf16 + static_cast<size_t>(cur_off0) * N_out;
        if ((m0 + kFp4BM <= cur_me) && (FULL_N || (n0 + kFp4BN <= N_out))) {
            epilogue_store_128x128_alpha<true, IS_NVFP4>(sC_alias, acc, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out, alpha);
        } else {
            epilogue_store_128x128_alpha<false, IS_NVFP4>(sC_alias, acc, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out, alpha);
        }
        __syncthreads();
    }
#else
    (void)A_fp4; (void)B_fp4; (void)sfA; (void)sfB; (void)ctrl;
    (void)expert_offsets; (void)C_bf16; (void)E; (void)N_out; (void)k_pad; (void)sf_stride;
#endif
}

/* ===========================================================================
 * Stage 3B: Hopper sm_90a / Portable Exact-Dequant mma.sync.m16n8k16.bf16
 * =========================================================================== */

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

/* Dequantize [128 rows x 32 E2M1] -> XOR-swizzled [128 x 32] BF16 smem tile (100% exact). */
template <bool IS_NVFP4>
__device__ __forceinline__ void load_dequant_128x32_swz32(
    __nv_bfloat16* __restrict__ smem_dst,
    const uint8_t* __restrict__ fp4_base,
    const uint8_t* __restrict__ sf_base,
    size_t fp4_stride,
    size_t sf_stride,
    int row0,
    int row_lim,
    int k0
) {
    constexpr int TOTAL_VEC = 128 * 4; /* 4 chunks of 8 elems per row */
    const int k_byte_off = k0 >> 1;
    const int sf_shift = IS_NVFP4 ? 4 : 5;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += kEmuThreads) {
        const int r = idx >> 2;
        const int c8 = idx & 3;
        const int c8_swz = c8 ^ ((r >> 1) & 3);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(smem_dst + r * 32 + (c8_swz << 3));
        const int g_r = row0 + r;
        if (g_r < row_lim) {
            const uint32_t pk = __ldg(reinterpret_cast<const uint32_t*>(
                fp4_base + static_cast<size_t>(g_r) * fp4_stride + k_byte_off + (c8 << 2)));
            const int c_sf = (k0 + (c8 << 3)) >> sf_shift;
            const uint8_t sb = __ldg(sf_base + static_cast<size_t>(g_r) * sf_stride + c_sf);
            const float sf = IS_NVFP4 ? ue4m3_to_f32(sb) : ue8m0_to_f32(sb);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t b = (pk >> (i << 3)) & 0xffu;
                const float v0 = e2m1_to_f32(b & 0xfu) * sf;
                const float v1 = e2m1_to_f32(b >> 4) * sf;
                dst_u32[i] = pack_bf16x2(v0, v1);
            }
        } else {
            dst_u32[0] = 0u; dst_u32[1] = 0u; dst_u32[2] = 0u; dst_u32[3] = 0u;
        }
    }
}

template <bool IS_NVFP4>
__global__ void __launch_bounds__(kEmuThreads, 2) k_moefp4_grouped_gemm_emu_bf16(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ sfA,
    const uint8_t* __restrict__ sfB,
    const MoeFp4Ctrl* __restrict__ ctrl,
    const int32_t* __restrict__ expert_offsets,
    __nv_bfloat16* __restrict__ C_bf16,
    int E,
    int N_out,
    int k_pad,
    int sf_stride
) {
    struct __align__(16) SmemEmu {
        __nv_bfloat16 sA[kEmuStages][kEmuBM * kEmuBK]; /* 24 KB */
        __nv_bfloat16 sB[kEmuStages][kEmuBN * kEmuBK]; /* 24 KB */
    };
    __shared__ SmemEmu smem;
    __nv_bfloat16* sC_alias = &smem.sA[0][0];

    const int warp   = threadIdx.x >> 5;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    const int n_tiles = (N_out + kEmuBN - 1) / kEmuBN;
    const int num_k_tiles = k_pad / kEmuBK;
    const size_t k_packed = static_cast<size_t>(k_pad >> 1);
    const size_t stride_b_exp = static_cast<size_t>(N_out) * k_packed;
    const size_t stride_sfb_exp = static_cast<size_t>(N_out) * sf_stride;
    const float alpha = IS_NVFP4 ? ctrl->alpha : 1.0f;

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
            const int cur_off1 = __ldg(expert_offsets + cur_e + 1);
            cur_me = cur_off1 - cur_off0;
            const int mt = (cur_me > 0) ? ((cur_me + kEmuBM - 1) / kEmuBM) : 0;
            cur_tile_end = cur_tile_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_tile_base;
        const int m_tile = local / n_tiles;
        const int n_tile = local - m_tile * n_tiles;
        const int m0 = m_tile * kEmuBM;
        const int n0 = n_tile * kEmuBN;

        const uint8_t* A_e   = A_fp4 + static_cast<size_t>(cur_off0) * k_packed;
        const uint8_t* B_e   = B_fp4 + static_cast<size_t>(cur_e) * stride_b_exp;
        const uint8_t* sfA_e = sfA + static_cast<size_t>(cur_off0) * sf_stride;
        const uint8_t* sfB_e = sfB + static_cast<size_t>(cur_e) * stride_sfb_exp;

        float acc[2][8][4];
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            #pragma unroll
            for (int n8 = 0; n8 < 8; ++n8) {
                acc[m16][n8][0] = 0.0f; acc[m16][n8][1] = 0.0f;
                acc[m16][n8][2] = 0.0f; acc[m16][n8][3] = 0.0f;
            }
        }

        if (num_k_tiles > 0) {
            load_dequant_128x32_swz32<IS_NVFP4>(smem.sA[0], A_e, sfA_e, k_packed, sf_stride, m0, cur_me, 0);
            load_dequant_128x32_swz32<IS_NVFP4>(smem.sB[0], B_e, sfB_e, k_packed, sf_stride, n0, N_out, 0);
            __syncthreads();
        }

        int cur_stage = 0;
        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int nxt_stage = (cur_stage + 1 == kEmuStages) ? 0 : (cur_stage + 1);
            if (kt + 1 < num_k_tiles) {
                const int k_nxt = (kt + 1) * kEmuBK;
                load_dequant_128x32_swz32<IS_NVFP4>(smem.sA[nxt_stage], A_e, sfA_e, k_packed, sf_stride, m0, cur_me, k_nxt);
                load_dequant_128x32_swz32<IS_NVFP4>(smem.sB[nxt_stage], B_e, sfB_e, k_packed, sf_stride, n0, N_out, k_nxt);
            }

            const __nv_bfloat16* sA_cur = smem.sA[cur_stage];
            const __nv_bfloat16* sB_cur = smem.sB[cur_stage];
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a_reg[2][4];
                ldmatrix_a_16x16_swz32(a_reg[0], sA_cur, warp_m * 32 + 0,  ks * 2);
                ldmatrix_a_16x16_swz32(a_reg[1], sA_cur, warp_m * 32 + 16, ks * 2);
                #pragma unroll
                for (int n16 = 0; n16 < 4; ++n16) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x16_swz32(b0, b1, sB_cur, warp_n * 64 + n16 * 16, ks * 2);
                    mma_m16n8k16_bf16(acc[0][n16 * 2 + 0], a_reg[0], b0);
                    mma_m16n8k16_bf16(acc[0][n16 * 2 + 1], a_reg[0], b1);
                    mma_m16n8k16_bf16(acc[1][n16 * 2 + 0], a_reg[1], b0);
                    mma_m16n8k16_bf16(acc[1][n16 * 2 + 1], a_reg[1], b1);
                }
            }
            __syncthreads();
            cur_stage = nxt_stage;
        }

        __nv_bfloat16* C_e = C_bf16 + static_cast<size_t>(cur_off0) * N_out;
        const bool full_mn = (m0 + kEmuBM <= cur_me) && (n0 + kEmuBN <= N_out);
        if (full_mn) {
            epilogue_store_128x128_alpha<true, IS_NVFP4>(sC_alias, acc, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out, alpha);
        } else {
            epilogue_store_128x128_alpha<false, IS_NVFP4>(sC_alias, acc, C_e, static_cast<size_t>(N_out), m0, cur_me, n0, N_out, alpha);
        }
        __syncthreads();
    }
}

/* ===========================================================================
 * Launch Helpers
 * =========================================================================== */

template <bool IS_NVFP4, bool USE_RHT, bool USE_SR>
static int launch_quant_1d_generic(
    cudaStream_t stream,
    const __nv_bfloat16* src,
    uint8_t* dst_fp4,
    uint8_t* dst_sf,
    const MoeFp4Ctrl* ctrl,
    int is_b,
    const int32_t* expert_offsets,
    int E,
    int rows_fixed,
    int k_red,
    int k_pad,
    int sf_stride,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt,
    int max_grid
) {
    const int bs = IS_NVFP4 ? 16 : 32;
    const int sf_raw = (k_red + bs - 1) / bs;
    const int64_t blks = (static_cast<int64_t>(rows_fixed) * sf_raw + (256 / (bs >> 1)) - 1) / (256 / (bs >> 1));
    int grid = static_cast<int>((blks < 1) ? 1 : ((blks > max_grid) ? max_grid : blks));
    k_moefp4_quant_1d_generic<IS_NVFP4, USE_RHT, USE_SR><<<grid, 256, 0, stream>>>(
        src, dst_fp4, dst_sf, ctrl, is_b, expert_offsets, E, rows_fixed,
        k_red, k_pad, sf_stride, sr_seed, step_ptr, salt);
    return check_launch();
}

template <bool IS_NVFP4, bool USE_RHT, bool USE_SR, bool USE_2D>
static int launch_quant_w_2d_or_trans(
    cudaStream_t stream,
    const __nv_bfloat16* W,
    uint8_t* W_fp4,
    uint8_t* sfW,
    const MoeFp4Ctrl* ctrl,
    int E,
    int N,
    int K,
    int k_pad_out,
    int sf_stride,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt,
    bool b_trans,
    int max_grid
) {
    const int64_t tn = (N + 31) >> 5;
    const int64_t tk = (K + 31) >> 5;
    const int64_t total = static_cast<int64_t>(E) * tn * tk;
    const int grid = static_cast<int>((total < 1) ? 1 : ((total > max_grid) ? max_grid : total));
    if (b_trans) {
        k_moefp4_transpose_quant_w<IS_NVFP4, USE_RHT, USE_SR, USE_2D><<<grid, 256, 0, stream>>>(
            W, W_fp4, sfW, ctrl, E, N, K, k_pad_out, sf_stride, sr_seed, step_ptr, salt);
    } else if constexpr (USE_2D) {
        k_moefp4_quant_2d_rowmajor_exp<IS_NVFP4, USE_RHT, USE_SR><<<grid, 256, 0, stream>>>(
            W, W_fp4, sfW, ctrl, E, N, K, k_pad_out, sf_stride, sr_seed, step_ptr, salt);
    }
    return check_launch();
}

template <bool IS_NVFP4>
static int run_grouped_gemm_fp4_impl(
    void* ctx_stream,
    const void* A_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* C_bf16,
    void* fp4_scratch,
    size_t fp4_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev,
    bool is_bwd_dx
) {
    const int n_out = is_bwd_dx ? K : N;
    const int k_red = is_bwd_dx ? N : K;
    const bool use_rht = (flags & OSAI_MOE_FP4_FLAG_RHT) != 0u;
    const bool use_sr  = (flags & OSAI_MOE_FP4_FLAG_SR) != 0u;
    const bool use_2d  = (flags & OSAI_MOE_FP4_FLAG_2D_WEIGHTS) != 0u;

    if (use_rht && (k_red & 15) != 0) return -5;

    MoeFp4ScratchLayout sc{};
    if (!carve_scratch(fp4_scratch, fp4_scratch_bytes, E, total_tokens, n_out, k_red,
                       IS_NVFP4 ? OSAI_MOE_FP4_NVFP4 : OSAI_MOE_FP4_MXFP4, sc)) {
        return -4;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    const int sm = get_sm_count();
    const int max_quant_grid = sm * 16;

    const __nv_bfloat16* A_ptr = static_cast<const __nv_bfloat16*>(A_bf16);
    const __nv_bfloat16* W_ptr = static_cast<const __nv_bfloat16*>(W_bf16);
    __nv_bfloat16* C_ptr = static_cast<__nv_bfloat16*>(C_bf16);

    /* Stage 1: NVFP4 per-tensor global scales (zero host sync, CUDA-Graph safe). */
    if constexpr (IS_NVFP4) {
        k_moefp4_reset_ctrl<<<1, 32, 0, stream>>>(sc.ctrl);
        int rc = check_launch();
        if (rc != 0) return rc;

        const size_t elems_a = static_cast<size_t>(total_tokens) * k_red;
        const size_t elems_w = static_cast<size_t>(E) * N * K;
        const size_t elems_tot = elems_a + elems_w;
        int grid_amax = max_quant_grid;
        const int blocks_a = (elems_tot > 0u)
            ? static_cast<int>(1u + ((static_cast<size_t>(grid_amax - 2) * elems_a) / elems_tot))
            : 1;
        if (use_rht) {
            if (is_bwd_dx) {
                k_moefp4_amax_pair<true, true><<<grid_amax, 256, 0, stream>>>(
                    A_ptr, expert_offsets_i32, E, k_red, blocks_a, W_ptr, N, K, sc.ctrl);
            } else {
                k_moefp4_amax_pair<true, false><<<grid_amax, 256, 0, stream>>>(
                    A_ptr, expert_offsets_i32, E, k_red, blocks_a, W_ptr, N, K, sc.ctrl);
            }
        } else {
            k_moefp4_amax_pair<false, false><<<grid_amax, 256, 0, stream>>>(
                A_ptr, expert_offsets_i32, E, k_red, blocks_a, W_ptr, N, K, sc.ctrl);
        }
        rc = check_launch();
        if (rc != 0) return rc;

        k_moefp4_finalize_ctrl<<<1, 32, 0, stream>>>(sc.ctrl);
        rc = check_launch();
        if (rc != 0) return rc;
    }

    /* Stage 2: Exact E2M1 + UE8M0/UE4M3 Quantization. */
    const uint32_t salt_a = is_bwd_dx ? kSaltMoeDxDY : kSaltMoeFwdX;
    const uint32_t salt_b = is_bwd_dx ? kSaltMoeDxW  : kSaltMoeFwdW;
    const bool fast_1d_ok = !use_rht && !use_sr && !use_2d && !is_bwd_dx &&
                            ((k_red & 63) == 0) && is_aligned16(A_ptr) && is_aligned16(W_ptr);
    int rc = 0;
    if (fast_1d_ok) {
        const size_t rows_a = static_cast<size_t>(total_tokens);
        const size_t rows_w = static_cast<size_t>(E) * n_out;
        const int blocks_a = static_cast<int>(
            1u + ((static_cast<size_t>(max_quant_grid - 2) * rows_a) / (rows_a + rows_w)));
        k_moefp4_quant_pair_fast<IS_NVFP4><<<max_quant_grid, 256, 0, stream>>>(
            A_ptr, sc.a_fp4, sc.sf_a, expert_offsets_i32, E, blocks_a,
            W_ptr, sc.b_fp4, sc.sf_b, E * n_out, k_red, sc.k_pad, sc.sf_stride, sc.ctrl);
        rc = check_launch();
        if (rc != 0) return rc;
    } else {
        /* Quantize operand A (X_perm for fwd, dY_perm for bwd_dx). */
        if (!use_rht && !use_sr && ((k_red & 63) == 0) && is_aligned16(A_ptr)) {
            k_moefp4_quant_1d_fast<IS_NVFP4><<<max_quant_grid, 256, 0, stream>>>(
                A_ptr, sc.a_fp4, sc.sf_a, expert_offsets_i32, E, k_red, sc.k_pad, sc.sf_stride, sc.ctrl);
            rc = check_launch();
        } else if (use_rht) {
            if (use_sr) rc = launch_quant_1d_generic<IS_NVFP4, true, true>(stream, A_ptr, sc.a_fp4, sc.sf_a, sc.ctrl, 0, expert_offsets_i32, E, total_tokens, k_red, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_a, max_quant_grid);
            else        rc = launch_quant_1d_generic<IS_NVFP4, true, false>(stream, A_ptr, sc.a_fp4, sc.sf_a, sc.ctrl, 0, expert_offsets_i32, E, total_tokens, k_red, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_a, max_quant_grid);
        } else {
            if (use_sr) rc = launch_quant_1d_generic<IS_NVFP4, false, true>(stream, A_ptr, sc.a_fp4, sc.sf_a, sc.ctrl, 0, expert_offsets_i32, E, total_tokens, k_red, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_a, max_quant_grid);
            else        rc = launch_quant_1d_generic<IS_NVFP4, false, false>(stream, A_ptr, sc.a_fp4, sc.sf_a, sc.ctrl, 0, expert_offsets_i32, E, total_tokens, k_red, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_a, max_quant_grid);
        }
        if (rc != 0) return rc;

        /* Quantize operand B (W for fwd, W^T for bwd_dx). */
        if (!is_bwd_dx && !use_2d) {
            if (use_rht) {
                if (use_sr) rc = launch_quant_1d_generic<IS_NVFP4, true, true>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, 1, nullptr, E, E * N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, max_quant_grid);
                else        rc = launch_quant_1d_generic<IS_NVFP4, true, false>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, 1, nullptr, E, E * N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, max_quant_grid);
            } else {
                if (use_sr) rc = launch_quant_1d_generic<IS_NVFP4, false, true>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, 1, nullptr, E, E * N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, max_quant_grid);
                else        rc = launch_quant_1d_generic<IS_NVFP4, false, false>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, 1, nullptr, E, E * N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, max_quant_grid);
            }
        } else {
            if (use_2d) {
                if (use_rht) {
                    if (use_sr) rc = launch_quant_w_2d_or_trans<IS_NVFP4, true, true, true>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, E, N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, is_bwd_dx, max_quant_grid);
                    else        rc = launch_quant_w_2d_or_trans<IS_NVFP4, true, false, true>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, E, N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, is_bwd_dx, max_quant_grid);
                } else {
                    if (use_sr) rc = launch_quant_w_2d_or_trans<IS_NVFP4, false, true, true>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, E, N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, is_bwd_dx, max_quant_grid);
                    else        rc = launch_quant_w_2d_or_trans<IS_NVFP4, false, false, true>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, E, N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, is_bwd_dx, max_quant_grid);
                }
            } else {
                if (use_rht) {
                    if (use_sr) rc = launch_quant_w_2d_or_trans<IS_NVFP4, true, true, false>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, E, N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, true, max_quant_grid);
                    else        rc = launch_quant_w_2d_or_trans<IS_NVFP4, true, false, false>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, E, N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, true, max_quant_grid);
                } else {
                    if (use_sr) rc = launch_quant_w_2d_or_trans<IS_NVFP4, false, true, false>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, E, N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, true, max_quant_grid);
                    else        rc = launch_quant_w_2d_or_trans<IS_NVFP4, false, false, false>(stream, W_ptr, sc.b_fp4, sc.sf_b, sc.ctrl, E, N, K, sc.k_pad, sc.sf_stride, sr_seed, step_counter_dev, salt_b, true, max_quant_grid);
                }
            }
        }
        if (rc != 0) return rc;
    }

    /* Stage 3: Zero-Host-Sync Persistent Grouped Tensor-Core GEMM. */
    const int n_tiles = (n_out + kFp4BN - 1) / kFp4BN;
    const int64_t max_m_tiles = static_cast<int64_t>(total_tokens / kFp4BM) + E;
    const int64_t max_tiles = max_m_tiles * n_tiles;
    const int max_grid = sm * 2;
    const int grid = static_cast<int>((max_tiles < max_grid) ? max_tiles : max_grid);

    const bool full_n = ((n_out & 127) == 0);
    const bool use_native_sm120 = device_is_sm120_plus() && ((n_out & 7) == 0) && is_aligned16(C_ptr);

    if (use_native_sm120) {
        if constexpr (IS_NVFP4) {
            if (full_n && sm120_kernel_real<0>(k_moefp4_grouped_gemm_omma<true, true>)) {
                k_moefp4_grouped_gemm_omma<true, true><<<grid, kFp4Threads, 0, stream>>>(
                    sc.a_fp4, sc.b_fp4, sc.sf_a, sc.sf_b, sc.ctrl,
                    expert_offsets_i32, C_ptr, E, n_out, sc.k_pad, sc.sf_stride);
                return check_launch();
            }
            if (!full_n && sm120_kernel_real<1>(k_moefp4_grouped_gemm_omma<true, false>)) {
                k_moefp4_grouped_gemm_omma<true, false><<<grid, kFp4Threads, 0, stream>>>(
                    sc.a_fp4, sc.b_fp4, sc.sf_a, sc.sf_b, sc.ctrl,
                    expert_offsets_i32, C_ptr, E, n_out, sc.k_pad, sc.sf_stride);
                return check_launch();
            }
        } else {
            if (full_n && sm120_kernel_real<2>(k_moefp4_grouped_gemm_omma<false, true>)) {
                k_moefp4_grouped_gemm_omma<false, true><<<grid, kFp4Threads, 0, stream>>>(
                    sc.a_fp4, sc.b_fp4, sc.sf_a, sc.sf_b, sc.ctrl,
                    expert_offsets_i32, C_ptr, E, n_out, sc.k_pad, sc.sf_stride);
                return check_launch();
            }
            if (!full_n && sm120_kernel_real<3>(k_moefp4_grouped_gemm_omma<false, false>)) {
                k_moefp4_grouped_gemm_omma<false, false><<<grid, kFp4Threads, 0, stream>>>(
                    sc.a_fp4, sc.b_fp4, sc.sf_a, sc.sf_b, sc.ctrl,
                    expert_offsets_i32, C_ptr, E, n_out, sc.k_pad, sc.sf_stride);
                return check_launch();
            }
        }
    }

    /* Hopper sm_90a / non-sm_120a exact-dequant BF16 Tensor Core path. */
    k_moefp4_grouped_gemm_emu_bf16<IS_NVFP4><<<grid, kEmuThreads, 0, stream>>>(
        sc.a_fp4, sc.b_fp4, sc.sf_a, sc.sf_b, sc.ctrl,
        expert_offsets_i32, C_ptr, E, n_out, sc.k_pad, sc.sf_stride);
    return check_launch();
}

} /* anonymous namespace */

/* ===========================================================================
 * Public C ABI Entry Points
 * =========================================================================== */

extern "C" size_t osai_moe_fp4_scratch_bytes(int E, int total_tokens, int N, int K, int format) {
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0 || !fmt_valid(format)) {
        return 0u;
    }
    const int toks = (total_tokens == 0) ? 1 : total_tokens;
    size_t fwd_b = 0u, dx_b = 0u;
    if (!op_scratch_bytes(E, toks, N, K, format, fwd_b)) return 0u;
    if (!op_scratch_bytes(E, toks, K, N, format, dx_b))  return 0u;
    return (fwd_b > dx_b) ? fwd_b : dx_b;
}

extern "C" int osai_moe_grouped_gemm_fp4_fwd(
    void* ctx_stream,
    const void* X_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* Y_perm_bf16,
    void* fp4_scratch,
    size_t fp4_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K,
    int format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
) {
    if (!W_bf16 || !expert_offsets_i32) return -1;
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) return -2;
    if (!fmt_valid(format)) return -3;
    if (total_tokens == 0) return 0;
    if (!X_perm_bf16 || !Y_perm_bf16 || !fp4_scratch) return -1;

    if (format == OSAI_MOE_FP4_NVFP4) {
        return run_grouped_gemm_fp4_impl<true>(
            ctx_stream, X_perm_bf16, W_bf16, expert_offsets_i32, Y_perm_bf16,
            fp4_scratch, fp4_scratch_bytes, E, total_tokens, N, K,
            flags, sr_seed, step_counter_dev, false);
    }
    return run_grouped_gemm_fp4_impl<false>(
        ctx_stream, X_perm_bf16, W_bf16, expert_offsets_i32, Y_perm_bf16,
        fp4_scratch, fp4_scratch_bytes, E, total_tokens, N, K,
        flags, sr_seed, step_counter_dev, false);
}

extern "C" int osai_moe_grouped_gemm_fp4_bwd_dx(
    void* ctx_stream,
    const void* dY_perm_bf16,
    const void* W_bf16,
    const int32_t* expert_offsets_i32,
    void* dX_perm_bf16,
    void* fp4_scratch,
    size_t fp4_scratch_bytes,
    int E,
    int total_tokens,
    int N,
    int K,
    int format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
) {
    if (!W_bf16 || !expert_offsets_i32) return -1;
    if (E <= 0 || E > kMaxExperts || total_tokens < 0 || N <= 0 || K <= 0) return -2;
    if (!fmt_valid(format)) return -3;
    if (total_tokens == 0) return 0;
    if (!dY_perm_bf16 || !dX_perm_bf16 || !fp4_scratch) return -1;

    if (format == OSAI_MOE_FP4_NVFP4) {
        return run_grouped_gemm_fp4_impl<true>(
            ctx_stream, dY_perm_bf16, W_bf16, expert_offsets_i32, dX_perm_bf16,
            fp4_scratch, fp4_scratch_bytes, E, total_tokens, N, K,
            flags, sr_seed, step_counter_dev, true);
    }
    return run_grouped_gemm_fp4_impl<false>(
        ctx_stream, dY_perm_bf16, W_bf16, expert_offsets_i32, dX_perm_bf16,
        fp4_scratch, fp4_scratch_bytes, E, total_tokens, N, K,
        flags, sr_seed, step_counter_dev, true);
}
