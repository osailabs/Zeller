#include "osai_fp4.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr float kE2M1Max = 6.0f;
constexpr float kFp8E4M3Max = 448.0f;
constexpr float kNvfp4MaxCombined = kE2M1Max * kFp8E4M3Max; /* 2688.0f */
constexpr float kInvNvfp4MaxCombined = 1.0f / kNvfp4MaxCombined;
constexpr float kMinAmax = 1e-12f;
constexpr int kMaxGridBlocks = 1024;
constexpr int kPlanCacheSlots = 128;
constexpr size_t kSlabAlign = 256u;

/* Balanced 16-bit Rademacher sign mask (8 ones = -1, 8 zeros = +1). */
constexpr uint32_t kRhtSignMask = 0x6B54u;

/* Philox-4x32-7 multipliers and Weyl constants. */
constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;

/* Operand salt constants so concurrent operands get independent Philox streams. */
constexpr uint32_t kSaltStandalone = 0x00000001u;
constexpr uint32_t kSaltFwdX       = 0x10000001u;
constexpr uint32_t kSaltFwdW       = 0x10000002u;
constexpr uint32_t kSaltBwdDxDY    = 0x20000001u;
constexpr uint32_t kSaltBwdDxW     = 0x20000002u;
constexpr uint32_t kSaltBwdDwDY    = 0x30000001u;
constexpr uint32_t kSaltBwdDwX     = 0x30000002u;

#define OSAI_FP4_CUDA_CHECK(expr)                                                     \
    do {                                                                              \
        cudaError_t _err = (expr);                                                    \
        if (_err != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[OSAI-FP4] %s failed: %s (%s:%d)\n",                \
                         #expr, cudaGetErrorString(_err), __FILE__, __LINE__);        \
            return (int)_err;                                                         \
        }                                                                             \
    } while (0)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define OSAI_FP4_HAS_PTX_E2M1 1
#else
#define OSAI_FP4_HAS_PTX_E2M1 0
#endif

/* ---------------------------------------------------------------------------
 * Host/Device Helpers
 * --------------------------------------------------------------------------- */

__host__ __device__ __forceinline__ size_t align_up_sz(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

__host__ __device__ __forceinline__ uintptr_t align_up_ptr(uintptr_t p, size_t a) {
    return (p + (a - 1u)) & ~(a - 1u);
}

__host__ __device__ __forceinline__ bool is_aligned(const void* p, size_t a) {
    return (((uintptr_t)p) & (a - 1u)) == 0u;
}

__host__ __device__ __forceinline__ int min_i(int a, int b) {
    return (a < b) ? a : b;
}

__host__ __device__ __forceinline__ int max_i(int a, int b) {
    return (a > b) ? a : b;
}

__host__ __device__ __forceinline__ size_t min_sz(size_t a, size_t b) {
    return (a < b) ? a : b;
}

__host__ __device__ __forceinline__ int format_block_size(OsaiFp4Format fmt) {
    return (fmt == OSAI_FP4_NVFP4) ? 16 : 32;
}

__host__ __device__ __forceinline__ bool format_valid(OsaiFp4Format fmt) {
    return fmt == OSAI_FP4_BLOCKFP4 || fmt == OSAI_FP4_MXFP4 || fmt == OSAI_FP4_NVFP4;
}

/* Exact cuBLASLt 128x4 swizzled scale buffer sizing (1 byte per scale element). */
__host__ __device__ __forceinline__ size_t sf_swizzled_bytes(int rows, int cols, int block_size) {
    if (rows <= 0 || cols <= 0) return 0u;
    const size_t k_sf = (size_t)((cols + block_size - 1) / block_size);
    const size_t m_pad = ((size_t)rows + 127u) & ~127u;
    const size_t k_sf_pad = (k_sf + 3u) & ~3u;
    return m_pad * k_sf_pad;
}

/* Exact cuBLASLt 128x4 atom offset: [M_pad/128, K_sf_pad/4, 32, 4, 4]. */
__device__ __forceinline__ size_t sf_swizzle_offset(int r, int c_sf, int num_col_tiles) {
    const int row_tile = r >> 7;
    const int col_tile = c_sf >> 2;
    const int r_in = r & 127;
    const int r_outer = r_in & 31;
    const int r_inner = r_in >> 5;
    const int c_in = c_sf & 3;
    const size_t atom_idx = (size_t)row_tile * (size_t)num_col_tiles + (size_t)col_tile;
    return (atom_idx << 9) + (size_t)((r_outer << 4) | (r_inner << 2) | c_in);
}

struct Fp4ControlBlock {
    float amax_a;
    float amax_b;
    float ts_a;
    float ts_b;
    float alpha_dev;
    float beta_dev;
    uint32_t pad[2];
};

static_assert(sizeof(Fp4ControlBlock) == 32u, "Fp4ControlBlock must be 32 bytes");

struct Fp4GemmScratchLayout {
    uint8_t* a_buf;     /* row-major lt-A: [m_lt, k_lt] (FP4 packed OR BF16 emulated) */
    uint8_t* b_buf;     /* row-major lt-B: [n_lt, k_lt] (FP4 packed OR BF16 emulated) */
    uint8_t* a_scale;   /* swizzled 128x4 scales for lt-A (native only) */
    uint8_t* b_scale;   /* swizzled 128x4 scales for lt-B (native only) */
    size_t a_scale_bytes;
    size_t b_scale_bytes;
    Fp4ControlBlock* ctrl;
};

size_t compute_native_op_bytes(int m_lt, int n_lt, int k_lt, OsaiFp4Format fmt) {
    /* Reserve VEC16 (block 16) swizzled scale size for MXFP4 too so the sm_120a
     * lossless UE8M0->UE4M3 bridge always fits inside the same scratch slab. */
    const int bs = (fmt == OSAI_FP4_MXFP4 || fmt == OSAI_FP4_NVFP4) ? 16 : format_block_size(fmt);
    const size_t a_fp4 = align_up_sz(((size_t)m_lt * (size_t)k_lt + 1u) >> 1, kSlabAlign);
    const size_t b_fp4 = align_up_sz(((size_t)n_lt * (size_t)k_lt + 1u) >> 1, kSlabAlign);
    const size_t a_sf = align_up_sz(sf_swizzled_bytes(m_lt, k_lt, bs), kSlabAlign);
    const size_t b_sf = align_up_sz(sf_swizzled_bytes(n_lt, k_lt, bs), kSlabAlign);
    return a_fp4 + b_fp4 + a_sf + b_sf + kSlabAlign;
}

size_t compute_emu_op_bytes(int m_lt, int n_lt, int k_lt) {
    const size_t a_bf16 = align_up_sz((size_t)m_lt * (size_t)k_lt * 2u, kSlabAlign);
    const size_t b_bf16 = align_up_sz((size_t)n_lt * (size_t)k_lt * 2u, kSlabAlign);
    return a_bf16 + b_bf16 + kSlabAlign;
}

bool carve_native_scratch(
    void* scratch,
    size_t scratch_bytes,
    int m_lt,
    int n_lt,
    int k_lt,
    int scale_block_size,
    Fp4GemmScratchLayout& out
) {
    if (!scratch || scratch_bytes == 0u) return false;
    const uintptr_t base0 = reinterpret_cast<uintptr_t>(scratch);
    const uintptr_t base = align_up_ptr(base0, kSlabAlign);
    const size_t head_pad = (size_t)(base - base0);
    if (head_pad > scratch_bytes) return false;

    const size_t a_fp4 = align_up_sz(((size_t)m_lt * (size_t)k_lt + 1u) >> 1, kSlabAlign);
    const size_t b_fp4 = align_up_sz(((size_t)n_lt * (size_t)k_lt + 1u) >> 1, kSlabAlign);
    const size_t a_sf_raw = sf_swizzled_bytes(m_lt, k_lt, scale_block_size);
    const size_t b_sf_raw = sf_swizzled_bytes(n_lt, k_lt, scale_block_size);
    const size_t a_sf = align_up_sz(a_sf_raw, kSlabAlign);
    const size_t b_sf = align_up_sz(b_sf_raw, kSlabAlign);
    const size_t need = head_pad + a_fp4 + b_fp4 + a_sf + b_sf + kSlabAlign;
    if (need > scratch_bytes) return false;

    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    out.a_buf = p;         p += a_fp4;
    out.b_buf = p;         p += b_fp4;
    out.a_scale = p;       p += a_sf;
    out.b_scale = p;       p += b_sf;
    out.ctrl = reinterpret_cast<Fp4ControlBlock*>(p);
    out.a_scale_bytes = a_sf_raw;
    out.b_scale_bytes = b_sf_raw;
    return true;
}

bool carve_emu_scratch(
    void* scratch,
    size_t scratch_bytes,
    int m_lt,
    int n_lt,
    int k_lt,
    Fp4GemmScratchLayout& out
) {
    if (!scratch || scratch_bytes == 0u) return false;
    const uintptr_t base0 = reinterpret_cast<uintptr_t>(scratch);
    const uintptr_t base = align_up_ptr(base0, kSlabAlign);
    const size_t head_pad = (size_t)(base - base0);
    if (head_pad > scratch_bytes) return false;

    const size_t a_bf16 = align_up_sz((size_t)m_lt * (size_t)k_lt * 2u, kSlabAlign);
    const size_t b_bf16 = align_up_sz((size_t)n_lt * (size_t)k_lt * 2u, kSlabAlign);
    const size_t need = head_pad + a_bf16 + b_bf16 + kSlabAlign;
    if (need > scratch_bytes) return false;

    uint8_t* p = reinterpret_cast<uint8_t*>(base);
    out.a_buf = p;   p += a_bf16;
    out.b_buf = p;   p += b_bf16;
    out.a_scale = nullptr;
    out.b_scale = nullptr;
    out.a_scale_bytes = 0u;
    out.b_scale_bytes = 0u;
    out.ctrl = reinterpret_cast<Fp4ControlBlock*>(p);
    return true;
}

/* ---------------------------------------------------------------------------
 * Device Math: E2M1, UE8M0, UE4M3, Philox-4x32-7, RHT-16, Amax Reduction
 * --------------------------------------------------------------------------- */

__device__ __forceinline__ bool is_nan_f32_bits(float x) {
    return (__float_as_uint(x) & 0x7fffffffu) > 0x7f800000u;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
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
    if (lane == 0) {
        s_warp_max[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
        const int n_warps = blockDim.x >> 5;
        float v = (lane < n_warps) ? s_warp_max[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            atomic_max_nonneg_f32(out_amax, v);
        }
    }
}

/* Branchless E2M1 -> FP32 (exact for all 16 codes, zero LUT / zero spills). */
__device__ __forceinline__ float e2m1_to_f32(uint32_t code) {
    const uint32_t sign = (code & 8u) << 28;
    const uint32_t mag = code & 7u;
    const uint32_t exp = (126u + (mag >> 1)) << 23;
    const uint32_t mant = ((mag >= 2u) ? (mag & 1u) : 0u) << 22;
    const uint32_t bits = (mag == 0u) ? sign : (sign | exp | mant);
    return __uint_as_float(bits);
}

#if !OSAI_FP4_HAS_PTX_E2M1
/* Branchless IEEE-754 RTNE FP32 -> E2M1 nibble (exact match to PTX cvt.rn.satfinite). */
__device__ __forceinline__ uint32_t f32_to_e2m1_rtne_sw(float x) {
    if (is_nan_f32_bits(x)) return 7u;
    const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
    const float a = fabsf(x);
    uint32_t mag = 0u;
    mag += (uint32_t)(a >  0.25f);
    mag += (uint32_t)(a >= 0.75f);
    mag += (uint32_t)(a >  1.25f);
    mag += (uint32_t)(a >= 1.75f);
    mag += (uint32_t)(a >  2.50f);
    mag += (uint32_t)(a >= 3.50f);
    mag += (uint32_t)(a >  5.00f);
    return sign | mag;
}
#endif

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_rtne(float x0, float x1) {
#if OSAI_FP4_HAS_PTX_E2M1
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

/* Stateless Philox-4x32-7 returning 2 independent 32-bit uniform words for a pair. */
__device__ __forceinline__ uint2 philox4x32_pair(
    uint64_t seed,
    uint32_t step,
    uint32_t salt,
    uint64_t elem_pair_idx
) {
    uint32_t k0 = (uint32_t)(seed);
    uint32_t k1 = (uint32_t)(seed >> 32);
    uint32_t c0 = (uint32_t)(elem_pair_idx);
    uint32_t c1 = (uint32_t)(elem_pair_idx >> 32);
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

/* Unbiased branchless stochastic rounding FP32 -> E2M1 nibble. */
__device__ __forceinline__ uint32_t f32_to_e2m1_sr(float x, uint32_t rng) {
    if (is_nan_f32_bits(x)) return 7u;
    const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
    const float a = fminf(fabsf(x), kE2M1Max);
    uint32_t lo_idx = 0u;
    lo_idx += (uint32_t)(a >= 0.5f);
    lo_idx += (uint32_t)(a >= 1.0f);
    lo_idx += (uint32_t)(a >= 1.5f);
    lo_idx += (uint32_t)(a >= 2.0f);
    lo_idx += (uint32_t)(a >= 3.0f);
    lo_idx += (uint32_t)(a >= 4.0f);
    lo_idx += (uint32_t)(a >= 6.0f);
    const float lo_val = e2m1_to_f32(lo_idx);
    const float inv_w = (lo_idx < 4u) ? 2.0f : ((lo_idx < 6u) ? 1.0f : ((lo_idx == 6u) ? 0.5f : 0.0f));
    const float p = (a - lo_val) * inv_w;
    const float u = static_cast<float>(rng >> 8) * (1.0f / 16777216.0f);
    const uint32_t mag = lo_idx + (uint32_t)((lo_idx < 7u) && (u < p));
    return sign | mag;
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_sr(
    float x0,
    float x1,
    uint64_t seed,
    uint32_t step,
    uint32_t salt,
    uint64_t pair_idx
) {
    const uint2 r = philox4x32_pair(seed, step, salt, pair_idx);
    return static_cast<uint8_t>(f32_to_e2m1_sr(x0, r.x) | (f32_to_e2m1_sr(x1, r.y) << 4));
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
        return f32x2_to_e2m1x2_sr(x0, x1, seed, step, salt, pair_idx);
    } else {
        return f32x2_to_e2m1x2_rtne(x0, x1);
    }
}

/* Exact UE4M3 decode (unsigned E4M3, clamps NaN 0x7F -> 0.0f, zero LUT/FTZ). */
__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    const uint32_t u = (uint32_t)(b & 0x7fu);
    if (u == 0x7fu) return 0.0f;
    const uint32_t exp = u >> 3;
    const uint32_t mant = u & 7u;
    if (exp == 0u) {
        return static_cast<float>(mant) * (1.0f / 512.0f);
    }
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

/* Exact UE8M0 decode (2^(e - 127), handles e == 0 and e == 255 safely). */
__device__ __forceinline__ float ue8m0_to_f32(uint8_t b) {
    if (b == 0xffu) return 0.0f;
    if (b == 0u) return __uint_as_float(0x00400000u); /* 2^-127 */
    return __uint_as_float(((uint32_t)b) << 23);
}

/* Exact power-of-2 projection of relative exponent d = e_blk - e_ts into UE4M3.
 * Covers d in [-9, +8] (17 powers of 2 = 131,072x dynamic range) with zero mantissa loss! */
__device__ __forceinline__ uint8_t ue8m0_rel_to_ue4m3(int d, bool& out_underflow) {
    out_underflow = false;
    if (d > 8) d = 8;
    if (d >= -6) return static_cast<uint8_t>((d + 7) << 3);
    if (d == -7) return 0x04u;
    if (d == -8) return 0x02u;
    if (d == -9) return 0x01u;
    out_underflow = true;
    return 0x00u;
}

__device__ __forceinline__ void compute_mx_vec16_scale(
    float block_amax,
    int e_ts,
    float& out_inv_eff,
    uint8_t& out_ue4m3
) {
    if (block_amax <= 0.0f) {
        out_inv_eff = 0.0f;
        out_ue4m3 = 0u;
        return;
    }
    const int biased = (int)((__float_as_uint(block_amax) >> 23) & 0xffu);
    int e = biased - 2;
    if (e < 1) e = 1;
    if (e > 253) e = 253;
    bool under = false;
    out_ue4m3 = ue8m0_rel_to_ue4m3(e - e_ts, under);
    out_inv_eff = under ? 0.0f : __uint_as_float((uint32_t)(254 - e) << 23);
}

/* Compute block scale encoding byte + float inv_scale for quantization.
 * - BLOCKFP4: scale = amax / 6.0f (FP32), inv_scale = 6.0f / amax
 * - MXFP4:    OCP MX v1.0 UE8M0, e = clamp(floor(log2(amax)) - 2 + 127, 1, 253)
 *             (both scale and inv_scale stay pure normal FP32 under --use_fast_math)
 * - NVFP4:    UE4M3 micro-scale = e4m3_rn(clamp(amax / (6 * ts), 0, 448))
 */
template <OsaiFp4Format FMT>
__device__ __forceinline__ void compute_block_scale(
    float block_amax,
    float inv_tensor_scale,
    float& out_inv_eff_scale,
    float& out_eff_scale,
    uint8_t& out_byte,
    float& out_f32
) {
    if constexpr (FMT == OSAI_FP4_BLOCKFP4) {
        if (block_amax > 0.0f) {
            const float s = block_amax * (1.0f / kE2M1Max);
            out_f32 = s;
            out_eff_scale = s;
            out_inv_eff_scale = __fdiv_rn(kE2M1Max, block_amax);
        } else {
            out_f32 = 0.0f;
            out_eff_scale = 0.0f;
            out_inv_eff_scale = 0.0f;
        }
        out_byte = 0u;
    } else if constexpr (FMT == OSAI_FP4_MXFP4) {
        int e = 1;
        if (block_amax > 0.0f) {
            const uint32_t bits = __float_as_uint(block_amax);
            const int biased = (int)((bits >> 23) & 0xffu);
            e = biased - 2; /* floor(log2(amax)) - emax(E2M1=2) + 127 */
            if (e < 1) e = 1;
            if (e > 253) e = 253;
        }
        out_byte = static_cast<uint8_t>(e);
        out_eff_scale = __uint_as_float((uint32_t)e << 23);
        out_inv_eff_scale = __uint_as_float((uint32_t)(254 - e) << 23);
        out_f32 = out_eff_scale;
    } else { /* OSAI_FP4_NVFP4 */
        const float rel_s = block_amax * (inv_tensor_scale * (1.0f / kE2M1Max));
        const float clamped = fminf(fmaxf(rel_s, 0.0f), kFp8E4M3Max);
        const uint8_t b = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3)) & 0x7fu;
        const float dec = ue4m3_to_f32(b);
        out_byte = b;
        if (dec > 0.0f) {
            out_inv_eff_scale = __fdiv_rn(inv_tensor_scale, dec);
            out_eff_scale = __fdiv_rn(dec, inv_tensor_scale);
        } else {
            out_inv_eff_scale = 0.0f;
            out_eff_scale = 0.0f;
        }
        out_f32 = dec;
    }
}

/* 16x16 Random Hadamard Transform across 8 consecutive lanes holding 2 elems/lane.
 * Forward: Q = (H_16 / 4) * diag(s). Inverse: Q^T = diag(s) * (H_16 / 4).
 * Zero shared memory; uniform across full warp so mask=0xffffffffu is deadlock-free.
 */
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

__device__ __forceinline__ void rht16_inv_pair(float& x0, float& x1, int lane8) {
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
    x0 *= 0.25f * rht_sign(lane8 << 1);
    x1 *= 0.25f * rht_sign((lane8 << 1) | 1);
}

template <int GROUP_LANES>
__device__ __forceinline__ float group_reduce_max(float v) {
    #pragma unroll
    for (int m = GROUP_LANES >> 1; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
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

__device__ __forceinline__ void store_bf16_pair_safe(
    __nv_bfloat16* __restrict__ row_ptr,
    int col0,
    int cols,
    bool valid_row,
    float x0,
    float x1
) {
    if (!valid_row) return;
    if ((col0 + 1) < cols) {
        *reinterpret_cast<__nv_bfloat162*>(row_ptr + col0) = __float22bfloat162_rn(make_float2(x0, x1));
    } else if (col0 < cols) {
        row_ptr[col0] = __float2bfloat16_rn(x0);
    }
}

/* ---------------------------------------------------------------------------
 * Control Block & Tensor Amax Kernels (NVFP4 global scale, CUDA-Graph safe)
 * --------------------------------------------------------------------------- */

__device__ __forceinline__ float max_abs_bf16x4(uint32_t lo, uint32_t hi, float amax) {
    __nv_bfloat162 b0, b1;
    std::memcpy(&b0, &lo, sizeof(b0));
    std::memcpy(&b1, &hi, sizeof(b1));
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
    amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    return amax;
}

__device__ __forceinline__ float absmax_bf16_raw_slice(
    const __nv_bfloat16* __restrict__ src,
    size_t n,
    int local_bid,
    int local_grid
) {
    float local_max = 0.0f;
    const size_t tid = (size_t)local_bid * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)local_grid * blockDim.x;
    if (is_aligned(src, 16u)) {
        const size_t n_vec = n >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < n_vec; i += stride) {
            const uint4 v = src_v[i];
            local_max = max_abs_bf16x4(v.x, v.y, local_max);
            local_max = max_abs_bf16x4(v.z, v.w, local_max);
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

/* Exact post-RHT-16 row-wise absmax (requires cols % 16 == 0). */
__device__ __forceinline__ float absmax_bf16_rht16_slice(
    const __nv_bfloat16* __restrict__ src,
    int rows,
    int cols,
    int local_bid,
    int local_grid
) {
    float local_max = 0.0f;
    const int n_chunks_row = cols >> 4; /* 16 elems per chunk */
    const int64_t total_chunks = (int64_t)rows * (int64_t)n_chunks_row;
    const int warp_global = local_bid * (blockDim.x >> 3) + (threadIdx.x >> 3);
    const int warp_stride = local_grid * (blockDim.x >> 3);
    const int lane8 = threadIdx.x & 7;

    /* Round total iterations up so all 32 lanes in a warp stay active for __shfl_xor_sync. */
    const int64_t iters = (total_chunks + warp_stride - 1) / warp_stride;
    for (int64_t it = 0; it < iters; ++it) {
        const int64_t chunk_idx = (int64_t)warp_global + it * (int64_t)warp_stride;
        float x0 = 0.0f, x1 = 0.0f;
        if (chunk_idx < total_chunks) {
            const int r = (int)(chunk_idx / n_chunks_row);
            const int c_blk = (int)(chunk_idx - (int64_t)r * n_chunks_row);
            const int c0 = (c_blk << 4) + (lane8 << 1);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(
                src + (size_t)r * (size_t)cols + (size_t)c0
            );
            const float2 f2 = __bfloat1622float2(b2);
            x0 = f2.x;
            x1 = f2.y;
        }
        rht16_fwd_pair(x0, x1, lane8);
        if (chunk_idx < total_chunks) {
            local_max = fmaxf(local_max, fmaxf(fabsf(x0), fabsf(x1)));
        }
    }
    return local_max;
}

__global__ void __launch_bounds__(32) k_fp4_reset_amax_f32(float* amax_ptr) {
    if (threadIdx.x == 0) *amax_ptr = 0.0f;
}

__global__ void __launch_bounds__(32) k_fp4_write_f32(float* ptr, float val) {
    if (threadIdx.x == 0) *ptr = val;
}

__global__ void __launch_bounds__(32) k_fp4_reset_ctrl(Fp4ControlBlock* ctrl) {
    if (threadIdx.x == 0) {
        ctrl->amax_a = 0.0f;
        ctrl->amax_b = 0.0f;
    }
}

__global__ void __launch_bounds__(32) k_fp4_finalize_ts_single(const float* amax_ptr, float* ts_out) {
    if (threadIdx.x == 0) {
        const float amax = fmaxf(*amax_ptr, kMinAmax);
        *ts_out = amax * kInvNvfp4MaxCombined;
    }
}

__global__ void __launch_bounds__(32) k_fp4_finalize_ctrl(
    Fp4ControlBlock* ctrl,
    float mult_a,
    float mult_b,
    float beta,
    int mode /* 0=MX32(alpha=1), 1=NVFP4, 2=MX-as-VEC16 power-of-2 bridge */
) {
    if (threadIdx.x == 0) {
        if (mode == 1) {
            const float ts_a = fmaxf(ctrl->amax_a * mult_a, kMinAmax) * kInvNvfp4MaxCombined;
            const float ts_b = fmaxf(ctrl->amax_b * mult_b, kMinAmax) * kInvNvfp4MaxCombined;
            ctrl->ts_a = ts_a;
            ctrl->ts_b = ts_b;
            ctrl->alpha_dev = ts_a * ts_b;
        } else if (mode == 2) {
            const float ma = fmaxf(ctrl->amax_a * mult_a, kMinAmax);
            const float mb = fmaxf(ctrl->amax_b * mult_b, kMinAmax);
            const int emax_a = (int)((__float_as_uint(ma) >> 23) & 0xffu) - 2;
            const int emax_b = (int)((__float_as_uint(mb) >> 23) & 0xffu) - 2;
            const int ets_a = max_i(1, min_i(245, emax_a - 8));
            const int ets_b = max_i(1, min_i(245, emax_b - 8));
            const float ts_a = __uint_as_float((uint32_t)ets_a << 23);
            const float ts_b = __uint_as_float((uint32_t)ets_b << 23);
            ctrl->ts_a = ts_a;
            ctrl->ts_b = ts_b;
            ctrl->alpha_dev = ts_a * ts_b;
        } else {
            ctrl->ts_a = 1.0f;
            ctrl->ts_b = 1.0f;
            ctrl->alpha_dev = 1.0f;
        }
        ctrl->beta_dev = beta;
    }
}

__global__ void __launch_bounds__(256) k_fp4_amax_single(
    const __nv_bfloat16* __restrict__ src,
    int rows,
    int cols,
    int use_rht_rows,
    float* out_amax
) {
    float local_max;
    if (use_rht_rows) {
        local_max = absmax_bf16_rht16_slice(src, rows, cols, blockIdx.x, gridDim.x);
    } else {
        local_max = absmax_bf16_raw_slice(src, (size_t)rows * (size_t)cols, blockIdx.x, gridDim.x);
    }
    block_reduce_amax_atomic<8>(local_max, out_amax);
}

__global__ void __launch_bounds__(256) k_fp4_amax_pair(
    const __nv_bfloat16* __restrict__ src_a,
    int rows_a,
    int cols_a,
    int rht_a,
    int blocks_a,
    const __nv_bfloat16* __restrict__ src_b,
    int rows_b,
    int cols_b,
    int rht_b,
    Fp4ControlBlock* ctrl
) {
    if (blockIdx.x < blocks_a) {
        const float m = rht_a
            ? absmax_bf16_rht16_slice(src_a, rows_a, cols_a, blockIdx.x, blocks_a)
            : absmax_bf16_raw_slice(src_a, (size_t)rows_a * (size_t)cols_a, blockIdx.x, blocks_a);
        block_reduce_amax_atomic<8>(m, &ctrl->amax_a);
    } else {
        const int lb = blockIdx.x - blocks_a;
        const int lg = gridDim.x - blocks_a;
        const float m = rht_b
            ? absmax_bf16_rht16_slice(src_b, rows_b, cols_b, lb, lg)
            : absmax_bf16_raw_slice(src_b, (size_t)rows_b * (size_t)cols_b, lb, lg);
        block_reduce_amax_atomic<8>(m, &ctrl->amax_b);
    }
}

/* ---------------------------------------------------------------------------
 * Row-Major 1D Block Quantization / FakeQuant Kernels
 *
 * Geometry: 256 threads = 8 warps = 64 elems/warp (2 elems/thread, 1 byte FP4/thread).
 *   - NVFP4 (block 16): 8 lanes/block, 4 blocks/warp
 *   - MXFP4 / BlockFP4 (block 32): 16 lanes/block, 2 blocks/warp
 *
 * Supports:
 *   - Unswizzled scales (standalone osai_fp4_quantize)
 *   - 128x4 swizzled scales (native Blackwell cuBLASLt)
 *   - Dequantized BF16 output (Hopper / BlockFP4 / FORCE_EMULATE)
 *   - Exact register-resident RHT-16 (3 shuffles, zero shared memory!)
 *   - Exact Philox-4x32-7 Stochastic Rounding or RTNE
 * --------------------------------------------------------------------------- */

template <OsaiFp4Format FMT, bool USE_RHT, bool USE_SR, bool SWIZZLE_SCALES, bool OUT_BF16>
__device__ __forceinline__ void quant_rowmajor_slice(
    const __nv_bfloat16* __restrict__ src,
    void* __restrict__ dst_data,
    void* __restrict__ dst_scales,
    const float* __restrict__ ts_ptr,
    int rows,
    int cols,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt,
    int local_bid,
    int local_grid
) {
    constexpr int kBlockSize = (FMT == OSAI_FP4_NVFP4) ? 16 : 32;
    constexpr int kGroupLanes = kBlockSize >> 1; /* 8 for NVFP4, 16 for MXFP4/BlockFP4 */

    const float inv_ts = (FMT == OSAI_FP4_NVFP4 && ts_ptr) ? __fdiv_rn(1.0f, *ts_ptr) : 1.0f;
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;

    const int scale_cols = (cols + kBlockSize - 1) / kBlockSize;
    const int packed_cols = (cols + 1) >> 1;
    const int64_t total_blocks = (int64_t)rows * (int64_t)scale_cols;

    const int groups_per_block = blockDim.x / kGroupLanes;
    const int64_t g_start = (int64_t)local_bid * groups_per_block + (threadIdx.x / kGroupLanes);
    const int64_t g_stride = (int64_t)local_grid * groups_per_block;
    const int glane = threadIdx.x & (kGroupLanes - 1);

    /* Round iterations up so every lane in every warp executes __shfl_xor_sync uniformly. */
    const int64_t iters = (total_blocks + g_stride - 1) / g_stride;

    for (int64_t it = 0; it < iters; ++it) {
        const int64_t blk_idx = g_start + it * g_stride;
        const bool valid_blk = (blk_idx < total_blocks);
        const int r = valid_blk ? (int)(blk_idx / scale_cols) : 0;
        const int c_blk = valid_blk ? (int)(blk_idx - (int64_t)r * scale_cols) : 0;
        const int col0 = c_blk * kBlockSize + (glane << 1);

        float x0, x1;
        load_bf16_pair_safe(src + (size_t)r * (size_t)cols, col0, cols, valid_blk, x0, x1);

        if constexpr (USE_RHT) {
            rht16_fwd_pair(x0, x1, threadIdx.x & 7);
        }

        const float local_amax = fmaxf(fabsf(x0), fabsf(x1));
        const float block_amax = group_reduce_max<kGroupLanes>(local_amax);

        float inv_eff = 0.0f;
        float eff_scale = 0.0f;
        uint8_t s_byte = 0u;
        float s_f32 = 0.0f;
        compute_block_scale<FMT>(block_amax, inv_ts, inv_eff, eff_scale, s_byte, s_f32);

        if constexpr (!OUT_BF16) {
            if (valid_blk && glane == 0) {
                if constexpr (FMT == OSAI_FP4_BLOCKFP4) {
                    static_cast<float*>(dst_scales)[(size_t)r * (size_t)scale_cols + (size_t)c_blk] = s_f32;
                } else if constexpr (SWIZZLE_SCALES) {
                    const int num_col_tiles = (scale_cols + 3) >> 2;
                    static_cast<uint8_t*>(dst_scales)[sf_swizzle_offset(r, c_blk, num_col_tiles)] = s_byte;
                } else {
                    static_cast<uint8_t*>(dst_scales)[(size_t)r * (size_t)scale_cols + (size_t)c_blk] = s_byte;
                }
            }
        }

        if (valid_blk && col0 < cols) {
            const uint64_t pair_idx = (uint64_t)r * (uint64_t)packed_cols + (uint64_t)(col0 >> 1);
            const uint8_t packed = cvt_pair_e2m1<USE_SR>(
                x0 * inv_eff, x1 * inv_eff, sr_seed, step, salt, pair_idx
            );
            if constexpr (OUT_BF16) {
                const float dq0 = e2m1_to_f32(packed & 0xfu) * eff_scale;
                const float dq1 = e2m1_to_f32(packed >> 4) * eff_scale;
                store_bf16_pair_safe(static_cast<__nv_bfloat16*>(dst_data) + (size_t)r * (size_t)cols, col0, cols, true, dq0, dq1);
            } else {
                static_cast<uint8_t*>(dst_data)[(size_t)r * (size_t)packed_cols + (size_t)(col0 >> 1)] = packed;
            }
        }
    }
}

template <OsaiFp4Format FMT, bool USE_RHT, bool USE_SR, bool SWIZZLE_SCALES, bool OUT_BF16>
__global__ void __launch_bounds__(256) k_fp4_quant_rowmajor(
    const __nv_bfloat16* __restrict__ src,
    void* __restrict__ dst_data,
    void* __restrict__ dst_scales,
    const float* __restrict__ ts_ptr,
    int rows,
    int cols,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    quant_rowmajor_slice<FMT, USE_RHT, USE_SR, SWIZZLE_SCALES, OUT_BF16>(
        src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt,
        blockIdx.x, gridDim.x
    );
}

/* Fused pair kernel for fwd (quantizes X and W simultaneously in one launch). */
template <OsaiFp4Format FMT, bool USE_RHT, bool USE_SR, bool SWIZZLE_SCALES, bool OUT_BF16>
__global__ void __launch_bounds__(256) k_fp4_quant_rowmajor_pair(
    const __nv_bfloat16* __restrict__ src_a,
    void* __restrict__ dst_a,
    void* __restrict__ sf_a,
    const float* __restrict__ ts_a,
    int rows_a,
    int cols_a,
    uint32_t salt_a,
    int blocks_a,
    const __nv_bfloat16* __restrict__ src_b,
    void* __restrict__ dst_b,
    void* __restrict__ sf_b,
    const float* __restrict__ ts_b,
    int rows_b,
    int cols_b,
    uint32_t salt_b,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr
) {
    if (blockIdx.x < blocks_a) {
        quant_rowmajor_slice<FMT, USE_RHT, USE_SR, SWIZZLE_SCALES, OUT_BF16>(
            src_a, dst_a, sf_a, ts_a, rows_a, cols_a, sr_seed, step_ptr, salt_a,
            blockIdx.x, blocks_a
        );
    } else {
        quant_rowmajor_slice<FMT, USE_RHT, USE_SR, SWIZZLE_SCALES, OUT_BF16>(
            src_b, dst_b, sf_b, ts_b, rows_b, cols_b, sr_seed, step_ptr, salt_b,
            blockIdx.x - blocks_a, gridDim.x - blocks_a
        );
    }
}

/* ---------------------------------------------------------------------------
 * 2D Block-Scaled Row-Major Kernel (16x16 for NVFP4, 32x32 for MXFP4/BlockFP4)
 *
 * CTA = 256 threads = 16 rows x 16 pairs/row (32 cols).
 * 2 row passes handle a full 32x32 tile (four 16x16 quadrants for NVFP4,
 * one 32x32 block for MXFP4/BlockFP4).
 * Guarantee: quant(W)^T == quant(W^T) under RTNE with no RHT.
 * --------------------------------------------------------------------------- */

template <OsaiFp4Format FMT, bool USE_RHT, bool USE_SR, bool SWIZZLE_SCALES, bool OUT_BF16>
__global__ void __launch_bounds__(256) k_fp4_quant_2d_rowmajor(
    const __nv_bfloat16* __restrict__ src,
    void* __restrict__ dst_data,
    void* __restrict__ dst_scales,
    const float* __restrict__ ts_ptr,
    int rows,
    int cols,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    __shared__ float s_quad_max[4][8]; /* [quadrant][warp] */
    __shared__ float s_tile_amax[4];

    const float inv_ts = (FMT == OSAI_FP4_NVFP4 && ts_ptr) ? __fdiv_rn(1.0f, *ts_ptr) : 1.0f;
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;
    const int packed_cols = (cols + 1) >> 1;

    const int tiles_r = (rows + 31) >> 5;
    const int tiles_c = (cols + 31) >> 5;
    const int64_t total_tiles = (int64_t)tiles_r * (int64_t)tiles_c;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rl = tid >> 4;        /* 0..15 */
    const int cp = tid & 15;        /* 0..15 (cols 2*cp, 2*cp+1) */
    const int side = cp >> 3;       /* 0 (cols 0..15), 1 (cols 16..31) */

    for (int64_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {
        const int tr = (int)(t / tiles_c);
        const int tc = (int)(t - (int64_t)tr * tiles_c);
        const int r_base = tr << 5;
        const int c_base = tc << 5;
        const int c0 = c_base + (cp << 1);

        const int r0 = r_base + rl;
        const int r1 = r0 + 16;
        const bool vr0 = (r0 < rows);
        const bool vr1 = (r1 < rows);

        float a0, a1, b0, b1;
        load_bf16_pair_safe(src + (size_t)r0 * (size_t)cols, c0, cols, vr0, a0, a1);
        load_bf16_pair_safe(src + (size_t)r1 * (size_t)cols, c0, cols, vr1, b0, b1);

        if constexpr (USE_RHT) {
            rht16_fwd_pair(a0, a1, tid & 7);
            rht16_fwd_pair(b0, b1, tid & 7);
        }

        const float max_p0 = fmaxf(fabsf(a0), fabsf(a1));
        const float max_p1 = fmaxf(fabsf(b0), fabsf(b1));

        if constexpr (FMT == OSAI_FP4_NVFP4) {
            /* Each warp holds 2 consecutive rows x 32 cols -> side 0 = lanes [0..7,16..23], side 1 = [8..15,24..31]. */
            const float m0_l = group_reduce_max<8>(side == 0 ? max_p0 : 0.0f);
            const float m0_r = group_reduce_max<8>(side == 1 ? max_p0 : 0.0f);
            const float m1_l = group_reduce_max<8>(side == 0 ? max_p1 : 0.0f);
            const float m1_r = group_reduce_max<8>(side == 1 ? max_p1 : 0.0f);
            const float w0_l = fmaxf(m0_l, __shfl_xor_sync(0xffffffffu, m0_l, 16));
            const float w0_r = fmaxf(m0_r, __shfl_xor_sync(0xffffffffu, m0_r, 16));
            const float w1_l = fmaxf(m1_l, __shfl_xor_sync(0xffffffffu, m1_l, 16));
            const float w1_r = fmaxf(m1_r, __shfl_xor_sync(0xffffffffu, m1_r, 16));
            if (lane == 0) {
                s_quad_max[0][warp] = w0_l;
                s_quad_max[2][warp] = w1_l;
            }
            if (lane == 8) {
                s_quad_max[1][warp] = w0_r;
                s_quad_max[3][warp] = w1_r;
            }
            __syncthreads();
            if (warp == 0 && lane < 4) {
                float qm = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) qm = fmaxf(qm, s_quad_max[lane][w]);
                s_tile_amax[lane] = qm;
            }
            __syncthreads();
        } else {
            /* Single 32x32 block amax across entire tile. */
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

        const int q0 = (FMT == OSAI_FP4_NVFP4) ? side : 0;
        const int q1 = (FMT == OSAI_FP4_NVFP4) ? (2 + side) : 0;

        float inv0, eff0, f0; uint8_t sb0;
        float inv1, eff1, f1; uint8_t sb1;
        compute_block_scale<FMT>(s_tile_amax[q0], inv_ts, inv0, eff0, sb0, f0);
        compute_block_scale<FMT>(s_tile_amax[q1], inv_ts, inv1, eff1, sb1, f1);

        if constexpr (!OUT_BF16) {
            constexpr int kBlockSize = (FMT == OSAI_FP4_NVFP4) ? 16 : 32;
            const int scale_cols = (cols + kBlockSize - 1) / kBlockSize;
            if constexpr (FMT == OSAI_FP4_NVFP4) {
                const int c_sf = (c_base >> 4) + side;
                if (((tid & 7) == 0) && c_sf < scale_cols) {
                    if (vr0) {
                        if constexpr (SWIZZLE_SCALES) {
                            const int num_col_tiles = (scale_cols + 3) >> 2;
                            static_cast<uint8_t*>(dst_scales)[sf_swizzle_offset(r0, c_sf, num_col_tiles)] = sb0;
                        } else {
                            static_cast<uint8_t*>(dst_scales)[(size_t)r0 * (size_t)scale_cols + (size_t)c_sf] = sb0;
                        }
                    }
                    if (vr1) {
                        if constexpr (SWIZZLE_SCALES) {
                            const int num_col_tiles = (scale_cols + 3) >> 2;
                            static_cast<uint8_t*>(dst_scales)[sf_swizzle_offset(r1, c_sf, num_col_tiles)] = sb1;
                        } else {
                            static_cast<uint8_t*>(dst_scales)[(size_t)r1 * (size_t)scale_cols + (size_t)c_sf] = sb1;
                        }
                    }
                }
            } else {
                const int c_sf = c_base >> 5;
                if (cp == 0 && c_sf < scale_cols) {
                    if (vr0) {
                        if constexpr (FMT == OSAI_FP4_BLOCKFP4) {
                            static_cast<float*>(dst_scales)[(size_t)r0 * (size_t)scale_cols + (size_t)c_sf] = f0;
                        } else if constexpr (SWIZZLE_SCALES) {
                            const int num_col_tiles = (scale_cols + 3) >> 2;
                            static_cast<uint8_t*>(dst_scales)[sf_swizzle_offset(r0, c_sf, num_col_tiles)] = sb0;
                        } else {
                            static_cast<uint8_t*>(dst_scales)[(size_t)r0 * (size_t)scale_cols + (size_t)c_sf] = sb0;
                        }
                    }
                    if (vr1) {
                        if constexpr (FMT == OSAI_FP4_BLOCKFP4) {
                            static_cast<float*>(dst_scales)[(size_t)r1 * (size_t)scale_cols + (size_t)c_sf] = f1;
                        } else if constexpr (SWIZZLE_SCALES) {
                            const int num_col_tiles = (scale_cols + 3) >> 2;
                            static_cast<uint8_t*>(dst_scales)[sf_swizzle_offset(r1, c_sf, num_col_tiles)] = sb1;
                        } else {
                            static_cast<uint8_t*>(dst_scales)[(size_t)r1 * (size_t)scale_cols + (size_t)c_sf] = sb1;
                        }
                    }
                }
            }
        }

        if (vr0 && c0 < cols) {
            const uint64_t p_idx = (uint64_t)r0 * (uint64_t)packed_cols + (uint64_t)(c0 >> 1);
            const uint8_t pk = cvt_pair_e2m1<USE_SR>(a0 * inv0, a1 * inv0, sr_seed, step, salt, p_idx);
            if constexpr (OUT_BF16) {
                store_bf16_pair_safe(static_cast<__nv_bfloat16*>(dst_data) + (size_t)r0 * (size_t)cols, c0, cols, true,
                                     e2m1_to_f32(pk & 0xfu) * eff0, e2m1_to_f32(pk >> 4) * eff0);
            } else {
                static_cast<uint8_t*>(dst_data)[(size_t)r0 * (size_t)packed_cols + (size_t)(c0 >> 1)] = pk;
            }
        }
        if (vr1 && c0 < cols) {
            const uint64_t p_idx = (uint64_t)r1 * (uint64_t)packed_cols + (uint64_t)(c0 >> 1);
            const uint8_t pk = cvt_pair_e2m1<USE_SR>(b0 * inv1, b1 * inv1, sr_seed, step, salt, p_idx);
            if constexpr (OUT_BF16) {
                store_bf16_pair_safe(static_cast<__nv_bfloat16*>(dst_data) + (size_t)r1 * (size_t)cols, c0, cols, true,
                                     e2m1_to_f32(pk & 0xfu) * eff1, e2m1_to_f32(pk >> 4) * eff1);
            } else {
                static_cast<uint8_t*>(dst_data)[(size_t)r1 * (size_t)packed_cols + (size_t)(c0 >> 1)] = pk;
            }
        }
        __syncthreads();
    }
}

/* ---------------------------------------------------------------------------
 * Coalesced 32x32 Transpose + Quantize (1D or 2D) Kernel
 *
 * Reads row-major src[R, C] BF16, transposes via conflict-free smem[32][33]
 * (2,112 bytes), then runs optional RHT-16, 1D/2D block scaling, SR/RTNE, and
 * writes row-major dst[C, R] (packed FP4 + swizzled scales OR dequantized BF16).
 * --------------------------------------------------------------------------- */

template <OsaiFp4Format FMT, bool USE_RHT, bool USE_SR, bool USE_2D, bool SWIZZLE_SCALES, bool OUT_BF16>
__global__ void __launch_bounds__(256) k_fp4_transpose_quant_32x32(
    const __nv_bfloat16* __restrict__ src,
    void* __restrict__ dst_data,
    void* __restrict__ dst_scales,
    const float* __restrict__ ts_ptr,
    int R,
    int C,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    __shared__ __align__(16) __nv_bfloat16 smem[32][33];

    const float inv_ts = (FMT == OSAI_FP4_NVFP4 && ts_ptr) ? __fdiv_rn(1.0f, *ts_ptr) : 1.0f;
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;

    const int out_rows = C;
    const int out_cols = R;
    const int packed_cols = (out_cols + 1) >> 1;

    const int tiles_r = (R + 31) >> 5;
    const int tiles_c = (C + 31) >> 5;
    const int64_t total_tiles = (int64_t)tiles_r * (int64_t)tiles_c;

    const int tid = threadIdx.x;
    const int rl = tid >> 4;   /* 0..15 */
    const int cp = tid & 15;   /* 0..15 */

    for (int64_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {
        const int tr = (int)(t / tiles_c);
        const int tc = (int)(t - (int64_t)tr * tiles_c);
        const int r_base = tr << 5;
        const int c_base = tc << 5;

        /* 1. Coalesced load of src[r_base..+32, c_base..+32] into smem[32][33]. */
        const int gc = c_base + (cp << 1);
        const int gr0 = r_base + rl;
        const int gr1 = gr0 + 16;

        __nv_bfloat16 v00 = __float2bfloat16(0.0f), v01 = __float2bfloat16(0.0f);
        __nv_bfloat16 v10 = __float2bfloat16(0.0f), v11 = __float2bfloat16(0.0f);
        if (gr0 < R && (gc + 1) < C) {
            const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(src + (size_t)gr0 * (size_t)C + (size_t)gc);
            v00 = p.x; v01 = p.y;
        } else if (gr0 < R && gc < C) {
            v00 = src[(size_t)gr0 * (size_t)C + (size_t)gc];
        }
        if (gr1 < R && (gc + 1) < C) {
            const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(src + (size_t)gr1 * (size_t)C + (size_t)gc);
            v10 = p.x; v11 = p.y;
        } else if (gr1 < R && gc < C) {
            v10 = src[(size_t)gr1 * (size_t)C + (size_t)gc];
        }

        smem[rl][cp << 1] = v00;
        smem[rl][(cp << 1) | 1] = v01;
        smem[rl + 16][cp << 1] = v10;
        smem[rl + 16][(cp << 1) | 1] = v11;
        __syncthreads();

        /* 2. Read transposed rows from smem: row or = c_base + rl (+16), cols oc = r_base + 2*cp. */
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
            if constexpr (FMT == OSAI_FP4_NVFP4) {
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
            constexpr int kBlockSize = (FMT == OSAI_FP4_NVFP4) ? 16 : 32;
            constexpr int kGroupLanes = kBlockSize >> 1;
            amax0 = group_reduce_max<kGroupLanes>(max_p0);
            amax1 = group_reduce_max<kGroupLanes>(max_p1);
        }

        float inv0, eff0, f0; uint8_t sb0;
        float inv1, eff1, f1; uint8_t sb1;
        compute_block_scale<FMT>(amax0, inv_ts, inv0, eff0, sb0, f0);
        compute_block_scale<FMT>(amax1, inv_ts, inv1, eff1, sb1, f1);

        const int or0 = c_base + rl;
        const int or1 = or0 + 16;
        const int oc0 = r_base + (cp << 1);
        const bool vor0 = (or0 < out_rows);
        const bool vor1 = (or1 < out_rows);

        if constexpr (!OUT_BF16) {
            constexpr int kBlockSize = (FMT == OSAI_FP4_NVFP4) ? 16 : 32;
            constexpr int kGroupLanes = kBlockSize >> 1;
            const int glane = tid & (kGroupLanes - 1);
            if (glane == 0) {
                const int scale_cols = (out_cols + kBlockSize - 1) / kBlockSize;
                const int c_sf = oc0 / kBlockSize;
                if (c_sf < scale_cols) {
                    const int num_col_tiles = (scale_cols + 3) >> 2;
                    if (vor0) {
                        if constexpr (FMT == OSAI_FP4_BLOCKFP4) {
                            static_cast<float*>(dst_scales)[(size_t)or0 * (size_t)scale_cols + (size_t)c_sf] = f0;
                        } else if constexpr (SWIZZLE_SCALES) {
                            static_cast<uint8_t*>(dst_scales)[sf_swizzle_offset(or0, c_sf, num_col_tiles)] = sb0;
                        } else {
                            static_cast<uint8_t*>(dst_scales)[(size_t)or0 * (size_t)scale_cols + (size_t)c_sf] = sb0;
                        }
                    }
                    if (vor1) {
                        if constexpr (FMT == OSAI_FP4_BLOCKFP4) {
                            static_cast<float*>(dst_scales)[(size_t)or1 * (size_t)scale_cols + (size_t)c_sf] = f1;
                        } else if constexpr (SWIZZLE_SCALES) {
                            static_cast<uint8_t*>(dst_scales)[sf_swizzle_offset(or1, c_sf, num_col_tiles)] = sb1;
                        } else {
                            static_cast<uint8_t*>(dst_scales)[(size_t)or1 * (size_t)scale_cols + (size_t)c_sf] = sb1;
                        }
                    }
                }
            }
        }

        if (vor0 && oc0 < out_cols) {
            const uint64_t p_idx = (uint64_t)or0 * (uint64_t)packed_cols + (uint64_t)(oc0 >> 1);
            const uint8_t pk = cvt_pair_e2m1<USE_SR>(a0 * inv0, a1 * inv0, sr_seed, step, salt, p_idx);
            if constexpr (OUT_BF16) {
                store_bf16_pair_safe(static_cast<__nv_bfloat16*>(dst_data) + (size_t)or0 * (size_t)out_cols, oc0, out_cols, true,
                                     e2m1_to_f32(pk & 0xfu) * eff0, e2m1_to_f32(pk >> 4) * eff0);
            } else {
                static_cast<uint8_t*>(dst_data)[(size_t)or0 * (size_t)packed_cols + (size_t)(oc0 >> 1)] = pk;
            }
        }
        if (vor1 && oc0 < out_cols) {
            const uint64_t p_idx = (uint64_t)or1 * (uint64_t)packed_cols + (uint64_t)(oc0 >> 1);
            const uint8_t pk = cvt_pair_e2m1<USE_SR>(b0 * inv1, b1 * inv1, sr_seed, step, salt, p_idx);
            if constexpr (OUT_BF16) {
                store_bf16_pair_safe(static_cast<__nv_bfloat16*>(dst_data) + (size_t)or1 * (size_t)out_cols, oc0, out_cols, true,
                                     e2m1_to_f32(pk & 0xfu) * eff1, e2m1_to_f32(pk >> 4) * eff1);
            } else {
                static_cast<uint8_t*>(dst_data)[(size_t)or1 * (size_t)packed_cols + (size_t)(oc0 >> 1)] = pk;
            }
        }
        __syncthreads();
    }
}

/* ---------------------------------------------------------------------------
 * Fast Vectorized uint4 (8 BF16/thread -> uint32 FP4 + uint32 swizzled SF)
 * Pair Kernel for Non-RHT, Non-SR Native Blackwell VEC16_UE4M3
 *
 * Requires (cols_a & 63) == 0, (cols_b & 63) == 0, and 16B-aligned inputs.
 * Handles both:
 *   - MX_AS_VEC16 = false : NVFP4 (1x16 UE4M3 micro-scales, 2 threads/block)
 *   - MX_AS_VEC16 = true  : MXFP4 -> VEC16_UE4M3 lossless power-of-2 bridge
 *                           (1x32 OCP MX UE8M0 duplicated to 2x UE4M3, 4 threads/block)
 * --------------------------------------------------------------------------- */

template <bool MX_AS_VEC16>
__device__ __forceinline__ void quant_vec16_u4_slice(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales,
    const float* __restrict__ ts_ptr,
    int rows,
    int cols,
    int local_bid,
    int local_grid
) {
    const float ts = *ts_ptr;

    const int chunks_per_row = cols >> 6;          /* 64 elems = 8 threads = 4 UE4M3 scales */
    const int num_col_tiles = cols >> 6;           /* (cols / 16) / 4 == cols / 64 */
    const int64_t total_chunks = (int64_t)rows * (int64_t)chunks_per_row;
    const int chunks_per_cta = blockDim.x >> 3;    /* 32 chunks / 256-thread CTA */
    const int64_t ch_start = (int64_t)local_bid * chunks_per_cta + (threadIdx.x >> 3);
    const int64_t ch_stride = (int64_t)local_grid * chunks_per_cta;
    const int sub = threadIdx.x & 7;               /* 0..7 within 64-elem chunk */
    const int64_t iters = (total_chunks + ch_stride - 1) / ch_stride;

    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_fp4);
    const int vec_per_row = cols >> 3;             /* 8 BF16 per uint4 */

    for (int64_t it = 0; it < iters; ++it) {
        const int64_t ch = ch_start + it * ch_stride;
        const bool valid = (ch < total_chunks);
        const int r = valid ? (int)(ch / chunks_per_row) : 0;
        const int c_ch = valid ? (int)(ch - (int64_t)r * chunks_per_row) : 0;
        const size_t v_idx = (size_t)r * (size_t)vec_per_row + (size_t)((c_ch << 3) + sub);

        float2 f0 = make_float2(0.0f, 0.0f);
        float2 f1 = make_float2(0.0f, 0.0f);
        float2 f2 = make_float2(0.0f, 0.0f);
        float2 f3 = make_float2(0.0f, 0.0f);
        if (valid) {
            const uint4 raw = src_v[v_idx];
            __nv_bfloat162 b0, b1, b2, b3;
            std::memcpy(&b0, &raw.x, sizeof(b0));
            std::memcpy(&b1, &raw.y, sizeof(b1));
            std::memcpy(&b2, &raw.z, sizeof(b2));
            std::memcpy(&b3, &raw.w, sizeof(b3));
            f0 = __bfloat1622float2(b0);
            f1 = __bfloat1622float2(b1);
            f2 = __bfloat1622float2(b2);
            f3 = __bfloat1622float2(b3);
        }

        float lmax = fmaxf(fabsf(f0.x), fabsf(f0.y));
        lmax = fmaxf(lmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        lmax = fmaxf(lmax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        lmax = fmaxf(lmax, fmaxf(fabsf(f3.x), fabsf(f3.y)));

        float inv_eff = 0.0f;
        uint32_t s_byte = 0u;
        if constexpr (MX_AS_VEC16) {
            const int e_ts = (int)((__float_as_uint(ts) >> 23) & 0xffu);
            const float bmax = group_reduce_max<4>(lmax);
            uint8_t b = 0u;
            compute_mx_vec16_scale(bmax, e_ts, inv_eff, b);
            s_byte = (uint32_t)b;
            const uint32_t b_hi = __shfl_down_sync(0xffffffffu, s_byte, 4);
            if (valid && sub == 0) {
                const uint32_t sf4 = (s_byte | (s_byte << 8)) | ((b_hi | (b_hi << 8)) << 16);
                *reinterpret_cast<uint32_t*>(dst_scales + sf_swizzle_offset(r, c_ch << 2, num_col_tiles)) = sf4;
            }
        } else {
            const float inv_ts = __fdiv_rn(1.0f, ts);
            const float bmax = group_reduce_max<2>(lmax);
            const float rel_s = bmax * (inv_ts * (1.0f / kE2M1Max));
            const float clamped = fminf(fmaxf(rel_s, 0.0f), kFp8E4M3Max);
            const uint8_t b = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3)) & 0x7fu;
            const float dec = ue4m3_to_f32(b);
            inv_eff = (dec > 0.0f) ? __fdiv_rn(inv_ts, dec) : 0.0f;
            s_byte = (uint32_t)b;
            const uint32_t b1 = __shfl_down_sync(0xffffffffu, s_byte, 2);
            const uint32_t b2 = __shfl_down_sync(0xffffffffu, s_byte, 4);
            const uint32_t b3 = __shfl_down_sync(0xffffffffu, s_byte, 6);
            if (valid && sub == 0) {
                const uint32_t sf4 = s_byte | (b1 << 8) | (b2 << 16) | (b3 << 24);
                *reinterpret_cast<uint32_t*>(dst_scales + sf_swizzle_offset(r, c_ch << 2, num_col_tiles)) = sf4;
            }
        }

        if (valid) {
            const uint32_t p0 = f32x2_to_e2m1x2_rtne(f0.x * inv_eff, f0.y * inv_eff);
            const uint32_t p1 = f32x2_to_e2m1x2_rtne(f1.x * inv_eff, f1.y * inv_eff);
            const uint32_t p2 = f32x2_to_e2m1x2_rtne(f2.x * inv_eff, f2.y * inv_eff);
            const uint32_t p3 = f32x2_to_e2m1x2_rtne(f3.x * inv_eff, f3.y * inv_eff);
            dst_u32[v_idx] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
    }
}

template <bool MX_AS_VEC16>
__global__ void __launch_bounds__(256) k_fp4_quant_vec16_pair_u4(
    const __nv_bfloat16* __restrict__ src_a,
    uint8_t* __restrict__ dst_a,
    uint8_t* __restrict__ sf_a,
    const float* __restrict__ ts_a,
    int rows_a,
    int cols_a,
    int blocks_a,
    const __nv_bfloat16* __restrict__ src_b,
    uint8_t* __restrict__ dst_b,
    uint8_t* __restrict__ sf_b,
    const float* __restrict__ ts_b,
    int rows_b,
    int cols_b
) {
    if (blockIdx.x < blocks_a) {
        quant_vec16_u4_slice<MX_AS_VEC16>(src_a, dst_a, sf_a, ts_a, rows_a, cols_a, blockIdx.x, blocks_a);
    } else {
        quant_vec16_u4_slice<MX_AS_VEC16>(src_b, dst_b, sf_b, ts_b, rows_b, cols_b, blockIdx.x - blocks_a, gridDim.x - blocks_a);
    }
}

/* Generic MXFP4 -> VEC16_UE4M3 bridge kernels supporting RHT, SR, 2D 32x32, and transpose. */
template <bool USE_RHT, bool USE_SR, bool USE_2D>
__global__ void __launch_bounds__(256) k_fp4_quant_mx_vec16_generic(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales,
    const float* __restrict__ ts_ptr,
    int rows,
    int cols,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    const int e_ts = (int)((__float_as_uint(*ts_ptr) >> 23) & 0xffu);
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;
    const int scale_cols16 = (cols + 15) >> 4;
    const int packed_cols = (cols + 1) >> 1;
    const int num_col_tiles = (scale_cols16 + 3) >> 2;
    const int tid = threadIdx.x;

    if constexpr (USE_2D) {
        __shared__ float s_w[8];
        __shared__ float s_amax;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int rl = tid >> 4;
        const int cp = tid & 15;
        const int tiles_r = (rows + 31) >> 5;
        const int tiles_c = (cols + 31) >> 5;
        const int64_t total_tiles = (int64_t)tiles_r * (int64_t)tiles_c;
        for (int64_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {
            const int tr = (int)(t / tiles_c);
            const int tc = (int)(t - (int64_t)tr * tiles_c);
            const int r_base = tr << 5;
            const int c_base = tc << 5;
            const int c0 = c_base + (cp << 1);
            const int r0 = r_base + rl;
            const int r1 = r0 + 16;
            const bool vr0 = (r0 < rows);
            const bool vr1 = (r1 < rows);
            float a0, a1, b0, b1;
            load_bf16_pair_safe(src + (size_t)r0 * (size_t)cols, c0, cols, vr0, a0, a1);
            load_bf16_pair_safe(src + (size_t)r1 * (size_t)cols, c0, cols, vr1, b0, b1);
            if constexpr (USE_RHT) {
                rht16_fwd_pair(a0, a1, tid & 7);
                rht16_fwd_pair(b0, b1, tid & 7);
            }
            const float wmax = warp_reduce_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(b0), fabsf(b1))));
            if (lane == 0) s_w[warp] = wmax;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? s_w[lane] : 0.0f;
                v = warp_reduce_max(v);
                if (lane == 0) s_amax = v;
            }
            __syncthreads();
            float inv_s = 0.0f; uint8_t sb = 0u;
            compute_mx_vec16_scale(s_amax, e_ts, inv_s, sb);
            const int c_sf16 = c_base >> 4;
            if (cp == 0) {
                if (vr0 && c_sf16 < scale_cols16) {
                    dst_scales[sf_swizzle_offset(r0, c_sf16, num_col_tiles)] = sb;
                    if (c_sf16 + 1 < scale_cols16) dst_scales[sf_swizzle_offset(r0, c_sf16 + 1, num_col_tiles)] = sb;
                }
                if (vr1 && c_sf16 < scale_cols16) {
                    dst_scales[sf_swizzle_offset(r1, c_sf16, num_col_tiles)] = sb;
                    if (c_sf16 + 1 < scale_cols16) dst_scales[sf_swizzle_offset(r1, c_sf16 + 1, num_col_tiles)] = sb;
                }
            }
            if (vr0 && c0 < cols) {
                const uint64_t p_idx = (uint64_t)r0 * (uint64_t)packed_cols + (uint64_t)(c0 >> 1);
                dst_fp4[p_idx] = cvt_pair_e2m1<USE_SR>(a0 * inv_s, a1 * inv_s, sr_seed, step, salt, p_idx);
            }
            if (vr1 && c0 < cols) {
                const uint64_t p_idx = (uint64_t)r1 * (uint64_t)packed_cols + (uint64_t)(c0 >> 1);
                dst_fp4[p_idx] = cvt_pair_e2m1<USE_SR>(b0 * inv_s, b1 * inv_s, sr_seed, step, salt, p_idx);
            }
            __syncthreads();
        }
    } else {
        const int scale_cols32 = (cols + 31) >> 5;
        const int64_t total_blocks = (int64_t)rows * (int64_t)scale_cols32;
        const int groups_per_block = blockDim.x >> 4;
        const int64_t g_start = (int64_t)blockIdx.x * groups_per_block + (tid >> 4);
        const int64_t g_stride = (int64_t)gridDim.x * groups_per_block;
        const int glane = tid & 15;
        const int64_t iters = (total_blocks + g_stride - 1) / g_stride;
        for (int64_t it = 0; it < iters; ++it) {
            const int64_t blk_idx = g_start + it * g_stride;
            const bool valid_blk = (blk_idx < total_blocks);
            const int r = valid_blk ? (int)(blk_idx / scale_cols32) : 0;
            const int c_blk = valid_blk ? (int)(blk_idx - (int64_t)r * scale_cols32) : 0;
            const int col0 = (c_blk << 5) + (glane << 1);
            float x0, x1;
            load_bf16_pair_safe(src + (size_t)r * (size_t)cols, col0, cols, valid_blk, x0, x1);
            if constexpr (USE_RHT) {
                rht16_fwd_pair(x0, x1, tid & 7);
            }
            const float bmax = group_reduce_max<16>(fmaxf(fabsf(x0), fabsf(x1)));
            float inv_s = 0.0f; uint8_t sb = 0u;
            compute_mx_vec16_scale(bmax, e_ts, inv_s, sb);
            if (valid_blk && glane == 0) {
                const int c_sf16 = c_blk << 1;
                if (c_sf16 < scale_cols16) dst_scales[sf_swizzle_offset(r, c_sf16, num_col_tiles)] = sb;
                if (c_sf16 + 1 < scale_cols16) dst_scales[sf_swizzle_offset(r, c_sf16 + 1, num_col_tiles)] = sb;
            }
            if (valid_blk && col0 < cols) {
                const uint64_t p_idx = (uint64_t)r * (uint64_t)packed_cols + (uint64_t)(col0 >> 1);
                dst_fp4[p_idx] = cvt_pair_e2m1<USE_SR>(x0 * inv_s, x1 * inv_s, sr_seed, step, salt, p_idx);
            }
        }
    }
}

template <bool USE_RHT, bool USE_SR, bool USE_2D>
__global__ void __launch_bounds__(256) k_fp4_transpose_mx_vec16_32x32(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_scales,
    const float* __restrict__ ts_ptr,
    int R,
    int C,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    __shared__ __align__(16) __nv_bfloat16 smem[32][33];
    const int e_ts = (int)((__float_as_uint(*ts_ptr) >> 23) & 0xffu);
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;
    const int out_rows = C, out_cols = R;
    const int scale_cols16 = (out_cols + 15) >> 4;
    const int packed_cols = (out_cols + 1) >> 1;
    const int num_col_tiles = (scale_cols16 + 3) >> 2;
    const int tiles_r = (R + 31) >> 5;
    const int tiles_c = (C + 31) >> 5;
    const int64_t total_tiles = (int64_t)tiles_r * (int64_t)tiles_c;
    const int tid = threadIdx.x;
    const int rl = tid >> 4;
    const int cp = tid & 15;

    for (int64_t t = blockIdx.x; t < total_tiles; t += gridDim.x) {
        const int tr = (int)(t / tiles_c);
        const int tc = (int)(t - (int64_t)tr * tiles_c);
        const int r_base = tr << 5;
        const int c_base = tc << 5;
        const int gc = c_base + (cp << 1);
        const int gr0 = r_base + rl;
        const int gr1 = gr0 + 16;
        __nv_bfloat16 v00 = __float2bfloat16(0.0f), v01 = __float2bfloat16(0.0f);
        __nv_bfloat16 v10 = __float2bfloat16(0.0f), v11 = __float2bfloat16(0.0f);
        if (gr0 < R && (gc + 1) < C) {
            const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(src + (size_t)gr0 * (size_t)C + (size_t)gc);
            v00 = p.x; v01 = p.y;
        } else if (gr0 < R && gc < C) {
            v00 = src[(size_t)gr0 * (size_t)C + (size_t)gc];
        }
        if (gr1 < R && (gc + 1) < C) {
            const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(src + (size_t)gr1 * (size_t)C + (size_t)gc);
            v10 = p.x; v11 = p.y;
        } else if (gr1 < R && gc < C) {
            v10 = src[(size_t)gr1 * (size_t)C + (size_t)gc];
        }
        smem[rl][cp << 1] = v00; smem[rl][(cp << 1) | 1] = v01;
        smem[rl + 16][cp << 1] = v10; smem[rl + 16][(cp << 1) | 1] = v11;
        __syncthreads();

        float a0 = __bfloat162float(smem[cp << 1][rl]);
        float a1 = __bfloat162float(smem[(cp << 1) | 1][rl]);
        float b0 = __bfloat162float(smem[cp << 1][rl + 16]);
        float b1 = __bfloat162float(smem[(cp << 1) | 1][rl + 16]);
        if constexpr (USE_RHT) {
            rht16_fwd_pair(a0, a1, tid & 7);
            rht16_fwd_pair(b0, b1, tid & 7);
        }
        const float mp0 = fmaxf(fabsf(a0), fabsf(a1));
        const float mp1 = fmaxf(fabsf(b0), fabsf(b1));
        float am0, am1;
        if constexpr (USE_2D) {
            __shared__ float s_w[8];
            __shared__ float s_amax;
            const int warp = tid >> 5, lane = tid & 31;
            const float wmax = warp_reduce_max(fmaxf(mp0, mp1));
            if (lane == 0) s_w[warp] = wmax;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 8) ? s_w[lane] : 0.0f;
                v = warp_reduce_max(v);
                if (lane == 0) s_amax = v;
            }
            __syncthreads();
            am0 = s_amax; am1 = s_amax;
        } else {
            am0 = group_reduce_max<16>(mp0);
            am1 = group_reduce_max<16>(mp1);
        }
        float inv0, inv1; uint8_t sb0, sb1;
        compute_mx_vec16_scale(am0, e_ts, inv0, sb0);
        compute_mx_vec16_scale(am1, e_ts, inv1, sb1);

        const int or0 = c_base + rl, or1 = or0 + 16;
        const int oc0 = r_base + (cp << 1);
        if (cp == 0) {
            const int c_sf16 = r_base >> 4;
            if (or0 < out_rows && c_sf16 < scale_cols16) {
                dst_scales[sf_swizzle_offset(or0, c_sf16, num_col_tiles)] = sb0;
                if (c_sf16 + 1 < scale_cols16) dst_scales[sf_swizzle_offset(or0, c_sf16 + 1, num_col_tiles)] = sb0;
            }
            if (or1 < out_rows && c_sf16 < scale_cols16) {
                dst_scales[sf_swizzle_offset(or1, c_sf16, num_col_tiles)] = sb1;
                if (c_sf16 + 1 < scale_cols16) dst_scales[sf_swizzle_offset(or1, c_sf16 + 1, num_col_tiles)] = sb1;
            }
        }
        if (or0 < out_rows && oc0 < out_cols) {
            const uint64_t p_idx = (uint64_t)or0 * (uint64_t)packed_cols + (uint64_t)(oc0 >> 1);
            dst_fp4[p_idx] = cvt_pair_e2m1<USE_SR>(a0 * inv0, a1 * inv0, sr_seed, step, salt, p_idx);
        }
        if (or1 < out_rows && oc0 < out_cols) {
            const uint64_t p_idx = (uint64_t)or1 * (uint64_t)packed_cols + (uint64_t)(oc0 >> 1);
            dst_fp4[p_idx] = cvt_pair_e2m1<USE_SR>(b0 * inv1, b1 * inv1, sr_seed, step, salt, p_idx);
        }
        __syncthreads();
    }
}

/* ---------------------------------------------------------------------------
 * Standalone Dequantization Kernel (unswizzled scales -> row-major BF16)
 * --------------------------------------------------------------------------- */

template <OsaiFp4Format FMT, bool USE_RHT>
__global__ void __launch_bounds__(256) k_fp4_dequant_rowmajor(
    const uint8_t* __restrict__ src_fp4,
    const void* __restrict__ src_scales,
    const float* __restrict__ ts_ptr,
    __nv_bfloat16* __restrict__ dst_bf16,
    int rows,
    int cols
) {
    constexpr int kBlockSize = (FMT == OSAI_FP4_NVFP4) ? 16 : 32;
    constexpr int kGroupLanes = kBlockSize >> 1;

    const int scale_cols = (cols + kBlockSize - 1) / kBlockSize;
    const int packed_cols = (cols + 1) >> 1;
    const int64_t total_blocks = (int64_t)rows * (int64_t)scale_cols;

    const int groups_per_block = blockDim.x / kGroupLanes;
    const int64_t g_start = (int64_t)blockIdx.x * groups_per_block + (threadIdx.x / kGroupLanes);
    const int64_t g_stride = (int64_t)gridDim.x * groups_per_block;
    const int glane = threadIdx.x & (kGroupLanes - 1);

    const int64_t iters = (total_blocks + g_stride - 1) / g_stride;
    for (int64_t it = 0; it < iters; ++it) {
        const int64_t blk_idx = g_start + it * g_stride;
        const bool valid_blk = (blk_idx < total_blocks);
        const int r = valid_blk ? (int)(blk_idx / scale_cols) : 0;
        const int c_blk = valid_blk ? (int)(blk_idx - (int64_t)r * scale_cols) : 0;
        const int col0 = c_blk * kBlockSize + (glane << 1);

        float x0 = 0.0f, x1 = 0.0f;
        if (valid_blk && col0 < cols) {
            float s;
            if constexpr (FMT == OSAI_FP4_BLOCKFP4) {
                s = static_cast<const float*>(src_scales)[(size_t)r * (size_t)scale_cols + (size_t)c_blk];
            } else if constexpr (FMT == OSAI_FP4_MXFP4) {
                s = ue8m0_to_f32(static_cast<const uint8_t*>(src_scales)[(size_t)r * (size_t)scale_cols + (size_t)c_blk]);
            } else {
                const float ts = ts_ptr ? *ts_ptr : 1.0f;
                s = ue4m3_to_f32(static_cast<const uint8_t*>(src_scales)[(size_t)r * (size_t)scale_cols + (size_t)c_blk]) * ts;
            }
            const uint8_t pk = src_fp4[(size_t)r * (size_t)packed_cols + (size_t)(col0 >> 1)];
            x0 = e2m1_to_f32(pk & 0xfu) * s;
            x1 = e2m1_to_f32(pk >> 4) * s;
        }

        if constexpr (USE_RHT) {
            rht16_inv_pair(x0, x1, threadIdx.x & 7);
        }

        if (valid_blk && col0 < cols) {
            store_bf16_pair_safe(dst_bf16 + (size_t)r * (size_t)cols, col0, cols, true, x0, x1);
        }
    }
}

/* ---------------------------------------------------------------------------
 * Grid Sizing & Typed Kernel Dispatchers
 * --------------------------------------------------------------------------- */

int grid_for_linear_elems(size_t n) {
    if (n == 0u) return 1;
    const size_t blocks = ((n + 7u) >> 3) / 256u + 1u;
    return (int)min_sz(blocks, (size_t)kMaxGridBlocks);
}

int grid_for_blocks(int rows, int cols, OsaiFp4Format fmt) {
    const int bs = format_block_size(fmt);
    const int64_t total_blk = (int64_t)rows * (int64_t)((cols + bs - 1) / bs);
    const int64_t groups_per_cta = 256 / (bs >> 1);
    const int64_t ctas = (total_blk + groups_per_cta - 1) / groups_per_cta;
    return max_i(1, min_i((int)ctas, kMaxGridBlocks));
}

int grid_for_tiles_32x32(int rows, int cols) {
    const int64_t tr = (rows + 31) >> 5;
    const int64_t tc = (cols + 31) >> 5;
    const int64_t total = tr * tc;
    if (total <= 0) return 1;
    return (int)((total < kMaxGridBlocks) ? total : kMaxGridBlocks);
}

void split_blocks_proportional(size_t wa, size_t wb, int max_total, int* out_a, int* out_b) {
    const int ia = max_i(1, (int)min_sz((wa + 4095u) >> 12, (size_t)max_total));
    const int ib = max_i(1, (int)min_sz((wb + 4095u) >> 12, (size_t)max_total));
    if (ia + ib <= max_total) {
        *out_a = ia;
        *out_b = ib;
        return;
    }
    const double tot = (double)wa + (double)wb;
    const double fa = (tot > 0.0) ? ((double)wa / tot) : 0.5;
    int ba = (int)(fa * (double)max_total + 0.5);
    ba = max_i(1, min_i(max_total - 1, ba));
    *out_a = ba;
    *out_b = max_total - ba;
}

template <OsaiFp4Format FMT, bool SWIZZLE_SCALES, bool OUT_BF16>
int dispatch_quant_rowmajor(
    cudaStream_t stream,
    const __nv_bfloat16* src,
    void* dst_data,
    void* dst_scales,
    const float* ts_ptr,
    int rows,
    int cols,
    bool use_rht,
    bool use_sr,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt
) {
    const int grid = grid_for_blocks(rows, cols, FMT);
    if (use_rht) {
        if (use_sr) {
            k_fp4_quant_rowmajor<FMT, true, true, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt);
        } else {
            k_fp4_quant_rowmajor<FMT, true, false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt);
        }
    } else {
        if (use_sr) {
            k_fp4_quant_rowmajor<FMT, false, true, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt);
        } else {
            k_fp4_quant_rowmajor<FMT, false, false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt);
        }
    }
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    return 0;
}

template <OsaiFp4Format FMT, bool SWIZZLE_SCALES, bool OUT_BF16>
int dispatch_quant_rowmajor_pair(
    cudaStream_t stream,
    const __nv_bfloat16* src_a,
    void* dst_a,
    void* sf_a,
    const float* ts_a,
    int rows_a,
    int cols_a,
    uint32_t salt_a,
    const __nv_bfloat16* src_b,
    void* dst_b,
    void* sf_b,
    const float* ts_b,
    int rows_b,
    int cols_b,
    uint32_t salt_b,
    bool use_rht,
    bool use_sr,
    uint64_t sr_seed,
    const uint32_t* step_ptr
) {
    int ba = 1, bb = 1;
    split_blocks_proportional(
        (size_t)rows_a * (size_t)cols_a, (size_t)rows_b * (size_t)cols_b,
        kMaxGridBlocks, &ba, &bb
    );
    const int grid = ba + bb;
    if (use_rht) {
        if (use_sr) {
            k_fp4_quant_rowmajor_pair<FMT, true, true, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src_a, dst_a, sf_a, ts_a, rows_a, cols_a, salt_a, ba,
                src_b, dst_b, sf_b, ts_b, rows_b, cols_b, salt_b, sr_seed, step_ptr);
        } else {
            k_fp4_quant_rowmajor_pair<FMT, true, false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src_a, dst_a, sf_a, ts_a, rows_a, cols_a, salt_a, ba,
                src_b, dst_b, sf_b, ts_b, rows_b, cols_b, salt_b, sr_seed, step_ptr);
        }
    } else {
        if (use_sr) {
            k_fp4_quant_rowmajor_pair<FMT, false, true, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src_a, dst_a, sf_a, ts_a, rows_a, cols_a, salt_a, ba,
                src_b, dst_b, sf_b, ts_b, rows_b, cols_b, salt_b, sr_seed, step_ptr);
        } else {
            k_fp4_quant_rowmajor_pair<FMT, false, false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src_a, dst_a, sf_a, ts_a, rows_a, cols_a, salt_a, ba,
                src_b, dst_b, sf_b, ts_b, rows_b, cols_b, salt_b, sr_seed, step_ptr);
        }
    }
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    return 0;
}

template <OsaiFp4Format FMT, bool SWIZZLE_SCALES, bool OUT_BF16>
int dispatch_quant_2d_rowmajor(
    cudaStream_t stream,
    const __nv_bfloat16* src,
    void* dst_data,
    void* dst_scales,
    const float* ts_ptr,
    int rows,
    int cols,
    bool use_rht,
    bool use_sr,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt
) {
    const int grid = grid_for_tiles_32x32(rows, cols);
    if (use_rht) {
        if (use_sr) {
            k_fp4_quant_2d_rowmajor<FMT, true, true, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt);
        } else {
            k_fp4_quant_2d_rowmajor<FMT, true, false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt);
        }
    } else {
        if (use_sr) {
            k_fp4_quant_2d_rowmajor<FMT, false, true, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt);
        } else {
            k_fp4_quant_2d_rowmajor<FMT, false, false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(
                src, dst_data, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt);
        }
    }
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    return 0;
}

template <OsaiFp4Format FMT, bool SWIZZLE_SCALES, bool OUT_BF16>
int dispatch_transpose_quant(
    cudaStream_t stream,
    const __nv_bfloat16* src,
    void* dst_data,
    void* dst_scales,
    const float* ts_ptr,
    int R,
    int C,
    bool use_rht,
    bool use_sr,
    bool use_2d,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt
) {
    const int grid = grid_for_tiles_32x32(R, C);
    const int key = (use_rht ? 4 : 0) | (use_sr ? 2 : 0) | (use_2d ? 1 : 0);
    switch (key) {
        case 0: k_fp4_transpose_quant_32x32<FMT, false, false, false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(src, dst_data, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 1: k_fp4_transpose_quant_32x32<FMT, false, false, true,  SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(src, dst_data, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 2: k_fp4_transpose_quant_32x32<FMT, false, true,  false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(src, dst_data, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 3: k_fp4_transpose_quant_32x32<FMT, false, true,  true,  SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(src, dst_data, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 4: k_fp4_transpose_quant_32x32<FMT, true,  false, false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(src, dst_data, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 5: k_fp4_transpose_quant_32x32<FMT, true,  false, true,  SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(src, dst_data, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 6: k_fp4_transpose_quant_32x32<FMT, true,  true,  false, SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(src, dst_data, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        default: k_fp4_transpose_quant_32x32<FMT, true,  true,  true,  SWIZZLE_SCALES, OUT_BF16><<<grid, 256, 0, stream>>>(src, dst_data, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
    }
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    return 0;
}

template <bool SWIZZLE_SCALES, bool OUT_BF16>
int dispatch_quant_any(
    cudaStream_t stream,
    OsaiFp4Format fmt,
    const __nv_bfloat16* src,
    void* dst_data,
    void* dst_scales,
    const float* ts_ptr,
    int rows,
    int cols,
    bool use_rht,
    bool use_sr,
    bool use_2d,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt
) {
    if (use_2d) {
        switch (fmt) {
            case OSAI_FP4_BLOCKFP4:
                if constexpr (!SWIZZLE_SCALES) return dispatch_quant_2d_rowmajor<OSAI_FP4_BLOCKFP4, false, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, rows, cols, use_rht, use_sr, sr_seed, step_ptr, salt);
                return -1;
            case OSAI_FP4_MXFP4: return dispatch_quant_2d_rowmajor<OSAI_FP4_MXFP4, SWIZZLE_SCALES, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, rows, cols, use_rht, use_sr, sr_seed, step_ptr, salt);
            case OSAI_FP4_NVFP4: return dispatch_quant_2d_rowmajor<OSAI_FP4_NVFP4, SWIZZLE_SCALES, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, rows, cols, use_rht, use_sr, sr_seed, step_ptr, salt);
            default: return -1;
        }
    }
    switch (fmt) {
        case OSAI_FP4_BLOCKFP4:
            if constexpr (!SWIZZLE_SCALES) return dispatch_quant_rowmajor<OSAI_FP4_BLOCKFP4, false, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, rows, cols, use_rht, use_sr, sr_seed, step_ptr, salt);
            return -1;
        case OSAI_FP4_MXFP4: return dispatch_quant_rowmajor<OSAI_FP4_MXFP4, SWIZZLE_SCALES, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, rows, cols, use_rht, use_sr, sr_seed, step_ptr, salt);
        case OSAI_FP4_NVFP4: return dispatch_quant_rowmajor<OSAI_FP4_NVFP4, SWIZZLE_SCALES, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, rows, cols, use_rht, use_sr, sr_seed, step_ptr, salt);
        default: return -1;
    }
}

template <bool SWIZZLE_SCALES, bool OUT_BF16>
int dispatch_quant_pair_any(
    cudaStream_t stream,
    OsaiFp4Format fmt,
    const __nv_bfloat16* src_a,
    void* dst_a,
    void* sf_a,
    const float* ts_a,
    int rows_a,
    int cols_a,
    uint32_t salt_a,
    const __nv_bfloat16* src_b,
    void* dst_b,
    void* sf_b,
    const float* ts_b,
    int rows_b,
    int cols_b,
    uint32_t salt_b,
    bool use_rht,
    bool use_sr,
    uint64_t sr_seed,
    const uint32_t* step_ptr
) {
    switch (fmt) {
        case OSAI_FP4_BLOCKFP4:
            if constexpr (!SWIZZLE_SCALES) return dispatch_quant_rowmajor_pair<OSAI_FP4_BLOCKFP4, false, OUT_BF16>(stream, src_a, dst_a, sf_a, ts_a, rows_a, cols_a, salt_a, src_b, dst_b, sf_b, ts_b, rows_b, cols_b, salt_b, use_rht, use_sr, sr_seed, step_ptr);
            return -1;
        case OSAI_FP4_MXFP4: return dispatch_quant_rowmajor_pair<OSAI_FP4_MXFP4, SWIZZLE_SCALES, OUT_BF16>(stream, src_a, dst_a, sf_a, ts_a, rows_a, cols_a, salt_a, src_b, dst_b, sf_b, ts_b, rows_b, cols_b, salt_b, use_rht, use_sr, sr_seed, step_ptr);
        case OSAI_FP4_NVFP4: return dispatch_quant_rowmajor_pair<OSAI_FP4_NVFP4, SWIZZLE_SCALES, OUT_BF16>(stream, src_a, dst_a, sf_a, ts_a, rows_a, cols_a, salt_a, src_b, dst_b, sf_b, ts_b, rows_b, cols_b, salt_b, use_rht, use_sr, sr_seed, step_ptr);
        default: return -1;
    }
}

template <bool SWIZZLE_SCALES, bool OUT_BF16>
int dispatch_transpose_quant_any(
    cudaStream_t stream,
    OsaiFp4Format fmt,
    const __nv_bfloat16* src,
    void* dst_data,
    void* dst_scales,
    const float* ts_ptr,
    int R,
    int C,
    bool use_rht,
    bool use_sr,
    bool use_2d,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt
) {
    switch (fmt) {
        case OSAI_FP4_BLOCKFP4:
            if constexpr (!SWIZZLE_SCALES) return dispatch_transpose_quant<OSAI_FP4_BLOCKFP4, false, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, R, C, use_rht, use_sr, use_2d, sr_seed, step_ptr, salt);
            return -1;
        case OSAI_FP4_MXFP4: return dispatch_transpose_quant<OSAI_FP4_MXFP4, SWIZZLE_SCALES, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, R, C, use_rht, use_sr, use_2d, sr_seed, step_ptr, salt);
        case OSAI_FP4_NVFP4: return dispatch_transpose_quant<OSAI_FP4_NVFP4, SWIZZLE_SCALES, OUT_BF16>(stream, src, dst_data, dst_scales, ts_ptr, R, C, use_rht, use_sr, use_2d, sr_seed, step_ptr, salt);
        default: return -1;
    }
}

/* ---------------------------------------------------------------------------
 * Fixed-Slot LRU cuBLASLt Plan Cache (SpinLock only — zero std::mutex!)
 * --------------------------------------------------------------------------- */

enum Fp4PlanMode {
    kPlanModeBf16  = 0,
    kPlanModeMxfp4 = 1, /* CUDA_R_4F_E2M1 + VEC32_UE8M0, HOST alpha=1/beta */
    kPlanModeNvfp4 = 2  /* CUDA_R_4F_E2M1 + VEC16_UE4M3, DEVICE alpha/beta */
};

struct Fp4PlanKey {
    int device_id;
    int m_lt;
    int n_lt;
    int k_lt;
    int beta_nz;
    int mode;
    int ta_cm;
    int tb_cm;
    size_t ws_bytes;

    bool operator==(const Fp4PlanKey& o) const {
        return device_id == o.device_id &&
               m_lt == o.m_lt &&
               n_lt == o.n_lt &&
               k_lt == o.k_lt &&
               beta_nz == o.beta_nz &&
               mode == o.mode &&
               ta_cm == o.ta_cm &&
               tb_cm == o.tb_cm &&
               ws_bytes == o.ws_bytes;
    }
};

struct Fp4PlanEntry {
    int valid;
    int supported;
    uint64_t last_use;
    Fp4PlanKey key;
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

struct Fp4PlanCache {
    SpinLock mu;
    uint64_t clock_tick;
    Fp4PlanEntry slots[kPlanCacheSlots];
};

Fp4PlanCache& get_plan_cache() {
    static Fp4PlanCache cache{};
    return cache;
}

void destroy_plan_entry(Fp4PlanEntry& e) {
    if (!e.valid) return;
    if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
    if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
    if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
    if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
    std::memset(&e, 0, sizeof(e));
}

int build_plan_entry(
    cublasLtHandle_t lt_handle,
    const Fp4PlanKey& key,
    const void* init_scale_a,
    const void* init_scale_b,
    Fp4PlanEntry& out
) {
    std::memset(&out, 0, sizeof(out));
    out.key = key;
    out.valid = 1;
    out.supported = 0;

    cublasStatus_t st = cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        out.op_desc = nullptr;
        return (int)st;
    }

    const cublasOperation_t op_a = key.ta_cm ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = key.tb_cm ? CUBLAS_OP_T : CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    }

    const bool is_fp4 = (key.mode == kPlanModeMxfp4 || key.mode == kPlanModeNvfp4);
    if (st == CUBLAS_STATUS_SUCCESS && is_fp4) {
        const cublasLtMatmulMatrixScale_t sm = (key.mode == kPlanModeNvfp4)
            ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
            : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        const int32_t sm_i32 = (int32_t)sm;
        st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm_i32, sizeof(sm_i32));
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm_i32, sizeof(sm_i32));
        }
        if (st == CUBLAS_STATUS_SUCCESS && init_scale_a && init_scale_b) {
            st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &init_scale_a, sizeof(init_scale_a));
            if (st == CUBLAS_STATUS_SUCCESS) {
                st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &init_scale_b, sizeof(init_scale_b));
            }
        }
        if (st == CUBLAS_STATUS_SUCCESS && key.mode == kPlanModeNvfp4) {
            const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
            st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
        }
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (is_fp4) {
            out.supported = 0;
            out.has_algo = 0;
            return 0;
        }
        destroy_plan_entry(out);
        return (int)st;
    }

    const cudaDataType_t ab_type = is_fp4 ? CUDA_R_4F_E2M1 : CUDA_R_16BF;
    const int64_t rows_a = key.ta_cm ? (int64_t)key.k_lt : (int64_t)key.m_lt;
    const int64_t cols_a = key.ta_cm ? (int64_t)key.m_lt : (int64_t)key.k_lt;
    const int64_t rows_b = key.tb_cm ? (int64_t)key.n_lt : (int64_t)key.k_lt;
    const int64_t cols_b = key.tb_cm ? (int64_t)key.k_lt : (int64_t)key.n_lt;

    st = cublasLtMatrixLayoutCreate(&out.a_desc, ab_type, rows_a, cols_a, rows_a);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&out.b_desc, ab_type, rows_b, cols_b, rows_b);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&out.c_desc, CUDA_R_16BF, (int64_t)key.m_lt, (int64_t)key.n_lt, (int64_t)key.m_lt);
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        if (is_fp4) {
            out.supported = 0;
            out.has_algo = 0;
            return 0;
        }
        destroy_plan_entry(out);
        return (int)st;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    st = cublasLtMatmulPreferenceCreate(&pref);
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return (int)st;
    }
    st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &key.ws_bytes, sizeof(key.ws_bytes)
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        destroy_plan_entry(out);
        return (int)st;
    }

    cublasLtMatmulHeuristicResult_t heurs[8]{};
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(
        lt_handle, out.op_desc, out.a_desc, out.b_desc, out.c_desc, out.c_desc,
        pref, 8, heurs, &returned
    );
    cublasLtMatmulPreferenceDestroy(pref);

    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        for (int i = 0; i < returned; ++i) {
            if (heurs[i].state == CUBLAS_STATUS_SUCCESS) {
                out.algo = heurs[i].algo;
                out.has_algo = 1;
                out.supported = 1;
                return 0;
            }
        }
    }

    if (is_fp4) {
        /* Cache negative result so unsupported shapes skip heuristic lookup on future steps. */
        out.supported = 0;
        out.has_algo = 0;
        return 0;
    }

    destroy_plan_entry(out);
    return (int)((st != CUBLAS_STATUS_SUCCESS) ? st : CUBLAS_STATUS_NOT_SUPPORTED);
}

Fp4PlanEntry* lookup_or_create_plan(
    cublasLtHandle_t lt_handle,
    Fp4PlanCache& cache,
    const Fp4PlanKey& key,
    const void* init_scale_a,
    const void* init_scale_b,
    int* out_err
) {
    int free_idx = -1;
    int lru_idx = 0;
    uint64_t lru_tick = UINT64_MAX;
    for (int i = 0; i < kPlanCacheSlots; ++i) {
        Fp4PlanEntry& e = cache.slots[i];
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
    if (cache.slots[slot_idx].valid) {
        destroy_plan_entry(cache.slots[slot_idx]);
    }
    const int rc = build_plan_entry(lt_handle, key, init_scale_a, init_scale_b, cache.slots[slot_idx]);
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
    cudaGetDevice(&device_id);
    const Fp4PlanKey key{
        device_id, m_lt, n_lt, k_lt, (beta != 0.0f) ? 1 : 0, kPlanModeBf16, ta_cm, tb_cm, ws_bytes
    };
    Fp4PlanCache& cache = get_plan_cache();
    SpinLockGuard lock(cache.mu);
    int rc = 0;
    Fp4PlanEntry* e = lookup_or_create_plan(lt_handle, cache, key, nullptr, nullptr, &rc);
    if (!e || !e->supported) {
        return (rc != 0) ? rc : (int)CUBLAS_STATUS_NOT_SUPPORTED;
    }
    const cublasStatus_t st = cublasLtMatmul(
        lt_handle, e->op_desc, &alpha,
        a_lt, e->a_desc,
        b_lt, e->b_desc,
        &beta,
        c_lt, e->c_desc,
        c_lt, e->c_desc,
        e->has_algo ? &e->algo : nullptr,
        ws, ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[OSAI-FP4] BF16 GEMM failed st=%d m=%d n=%d k=%d ta=%d tb=%d\n",
                     (int)st, m_lt, n_lt, k_lt, ta_cm, tb_cm);
    }
    return (int)st;
}

int run_cached_fp4_tn_gemm(
    cudaStream_t stream,
    cublasLtHandle_t lt_handle,
    void* ws,
    size_t ws_bytes,
    int m_lt,
    int n_lt,
    int k_lt,
    OsaiFp4Format fmt,
    const void* a_fp4_lt,
    const void* b_fp4_lt,
    const void* a_scale_dev,
    const void* b_scale_dev,
    const float* alpha_dev,
    const float* beta_dev,
    float beta_host,
    void* c_bf16_lt
) {
    int device_id = 0;
    cudaGetDevice(&device_id);
    const int mode = (fmt == OSAI_FP4_NVFP4) ? kPlanModeNvfp4 : kPlanModeMxfp4;
    const Fp4PlanKey key{
        device_id, m_lt, n_lt, k_lt, (beta_host != 0.0f) ? 1 : 0, mode, 1, 0, ws_bytes
    };

    Fp4PlanCache& cache = get_plan_cache();
    SpinLockGuard lock(cache.mu);
    int rc = 0;
    Fp4PlanEntry* e = lookup_or_create_plan(lt_handle, cache, key, a_scale_dev, b_scale_dev, &rc);
    if (!e || !e->supported) {
        return (int)CUBLAS_STATUS_NOT_SUPPORTED;
    }

    cublasStatus_t st = cublasLtMatmulDescSetAttribute(
        e->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_dev, sizeof(a_scale_dev)
    );
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulDescSetAttribute(
            e->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_dev, sizeof(b_scale_dev)
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        e->supported = 0;
        return (int)st;
    }

    const float alpha_host = 1.0f;
    const void* p_alpha = (mode == kPlanModeNvfp4) ? static_cast<const void*>(alpha_dev) : static_cast<const void*>(&alpha_host);
    const void* p_beta = (mode == kPlanModeNvfp4) ? static_cast<const void*>(beta_dev) : static_cast<const void*>(&beta_host);

    st = cublasLtMatmul(
        lt_handle, e->op_desc, p_alpha,
        a_fp4_lt, e->a_desc,
        b_fp4_lt, e->b_desc,
        p_beta,
        c_bf16_lt, e->c_desc,
        c_bf16_lt, e->c_desc,
        e->has_algo ? &e->algo : nullptr,
        ws, ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[OSAI-FP4] Native FP4 GEMM failed st=%d fmt=%d m=%d n=%d k=%d\n",
                     (int)st, (int)fmt, m_lt, n_lt, k_lt);
        e->supported = 0;
        return (int)st;
    }
    return 0;
}

bool can_try_native_fp4(
    OsaiFp4Format fmt,
    uint32_t flags,
    int m_lt,
    int n_lt,
    int k_lt,
    const void* c_bf16
) {
    if (flags & OSAI_FP4_FLAG_FORCE_EMULATE) return false;
    if (fmt != OSAI_FP4_MXFP4 && fmt != OSAI_FP4_NVFP4) return false;
    if (osai_fp4_device_supports_native(-1) == 0) return false;
    if (!is_aligned(c_bf16, 16u)) return false;
    const int align_req = (fmt == OSAI_FP4_NVFP4) ? 16 : 32;
    if ((m_lt % align_req) != 0 || (n_lt % align_req) != 0 || (k_lt % align_req) != 0) return false;
    return true;
}

int dispatch_mx_vec16_generic(
    cudaStream_t stream,
    const __nv_bfloat16* src,
    uint8_t* dst_fp4,
    uint8_t* dst_scales,
    const float* ts_ptr,
    int rows,
    int cols,
    bool use_rht,
    bool use_sr,
    bool use_2d,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt
) {
    const int grid = use_2d ? grid_for_tiles_32x32(rows, cols) : grid_for_blocks(rows, cols, OSAI_FP4_MXFP4);
    const int key = (use_rht ? 4 : 0) | (use_sr ? 2 : 0) | (use_2d ? 1 : 0);
    switch (key) {
        case 0: k_fp4_quant_mx_vec16_generic<false, false, false><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt); break;
        case 1: k_fp4_quant_mx_vec16_generic<false, false, true><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt); break;
        case 2: k_fp4_quant_mx_vec16_generic<false, true,  false><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt); break;
        case 3: k_fp4_quant_mx_vec16_generic<false, true,  true><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt); break;
        case 4: k_fp4_quant_mx_vec16_generic<true,  false, false><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt); break;
        case 5: k_fp4_quant_mx_vec16_generic<true,  false, true><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt); break;
        case 6: k_fp4_quant_mx_vec16_generic<true,  true,  false><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt); break;
        default: k_fp4_quant_mx_vec16_generic<true, true,  true><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, rows, cols, sr_seed, step_ptr, salt); break;
    }
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    return 0;
}

int dispatch_mx_vec16_transpose(
    cudaStream_t stream,
    const __nv_bfloat16* src,
    uint8_t* dst_fp4,
    uint8_t* dst_scales,
    const float* ts_ptr,
    int R,
    int C,
    bool use_rht,
    bool use_sr,
    bool use_2d,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt
) {
    const int grid = grid_for_tiles_32x32(R, C);
    const int key = (use_rht ? 4 : 0) | (use_sr ? 2 : 0) | (use_2d ? 1 : 0);
    switch (key) {
        case 0: k_fp4_transpose_mx_vec16_32x32<false, false, false><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 1: k_fp4_transpose_mx_vec16_32x32<false, false, true><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 2: k_fp4_transpose_mx_vec16_32x32<false, true,  false><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 3: k_fp4_transpose_mx_vec16_32x32<false, true,  true><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 4: k_fp4_transpose_mx_vec16_32x32<true,  false, false><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 5: k_fp4_transpose_mx_vec16_32x32<true,  false, true><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        case 6: k_fp4_transpose_mx_vec16_32x32<true,  true,  false><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
        default: k_fp4_transpose_mx_vec16_32x32<true, true,  true><<<grid, 256, 0, stream>>>(src, dst_fp4, dst_scales, ts_ptr, R, C, sr_seed, step_ptr, salt); break;
    }
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    return 0;
}

bool sf_has_padding(int rows, int cols, int block_size) {
    const int k_sf = (cols + block_size - 1) / block_size;
    return ((rows & 127) != 0) || ((k_sf & 3) != 0);
}

bool probe_plan_supported(
    cublasLtHandle_t lt_handle,
    size_t ws_bytes,
    int m_lt,
    int n_lt,
    int k_lt,
    int beta_nz,
    int mode,
    const void* init_scale_a,
    const void* init_scale_b
) {
    int device_id = 0;
    cudaGetDevice(&device_id);
    const Fp4PlanKey key{device_id, m_lt, n_lt, k_lt, beta_nz, mode, 1, 0, ws_bytes};
    Fp4PlanCache& cache = get_plan_cache();
    SpinLockGuard lock(cache.mu);
    int rc = 0;
    Fp4PlanEntry* e = lookup_or_create_plan(lt_handle, cache, key, init_scale_a, init_scale_b, &rc);
    return (e != nullptr && e->supported != 0);
}

int launch_tensor_amax_pair(
    cudaStream_t stream,
    const __nv_bfloat16* src_a,
    int rows_a,
    int cols_a,
    bool rht_a_rows,
    float mult_a,
    const __nv_bfloat16* src_b,
    int rows_b,
    int cols_b,
    bool rht_b_rows,
    float mult_b,
    float beta,
    int finalize_mode, /* 1=NVFP4, 2=MX-as-VEC16 */
    Fp4ControlBlock* ctrl
) {
    k_fp4_reset_ctrl<<<1, 32, 0, stream>>>(ctrl);
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());

    int ba = 1, bb = 1;
    split_blocks_proportional(
        (size_t)rows_a * (size_t)cols_a, (size_t)rows_b * (size_t)cols_b,
        kMaxGridBlocks, &ba, &bb
    );
    k_fp4_amax_pair<<<ba + bb, 256, 0, stream>>>(
        src_a, rows_a, cols_a, rht_a_rows ? 1 : 0, ba,
        src_b, rows_b, cols_b, rht_b_rows ? 1 : 0, ctrl
    );
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());

    k_fp4_finalize_ctrl<<<1, 32, 0, stream>>>(ctrl, mult_a, mult_b, beta, finalize_mode);
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    return 0;
}

/* Shared internal runner for Linear GEMM:
 * Computes row-major D[out_r, out_c] = (opA) @ (opB)^T + beta * D
 * where col-major cuBLASLt has m_lt = out_c, n_lt = out_r, k_lt = inner.
 */
int run_fp4_gemm_dispatch(
    cudaStream_t stream,
    cublasLtHandle_t lt,
    void* ws,
    size_t ws_bytes,
    int m_lt, int n_lt, int k_lt,
    const __nv_bfloat16* src_lt_a, int ra, int ca, bool tr_a, bool use_2d_a, uint32_t salt_a,
    const __nv_bfloat16* src_lt_b, int rb, int cb, bool tr_b, bool use_2d_b, uint32_t salt_b,
    float beta,
    void* dst_bf16,
    void* scratch,
    size_t scratch_bytes,
    OsaiFp4Format format,
    uint32_t flags,
    bool use_sr,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
) {
    const bool use_rht = (flags & OSAI_FP4_FLAG_RHT) != 0;
    if (use_rht && (k_lt & 15) != 0) {
        return -1;
    }

    /* Try native Blackwell hardware FP4 path first when eligible. */
    if (can_try_native_fp4(format, flags, m_lt, n_lt, k_lt, dst_bf16)) {
        bool use_mx_vec16_bridge = false;
        int scale_bs = format_block_size(format);
        const int beta_nz = (beta != 0.0f) ? 1 : 0;

        Fp4GemmScratchLayout lay{};
        if (!carve_native_scratch(scratch, scratch_bytes, m_lt, n_lt, k_lt, scale_bs, lay)) {
            return -1;
        }

        if (format == OSAI_FP4_MXFP4) {
            /* Prefer native VEC32_UE8M0 (sm_100a / B200). On consumer Blackwell (sm_120a)
             * where cuBLASLt lacks VEC32_UE8M0 E2M1 kernels, project UE8M0 losslessly into
             * duplicated 1x16 UE4M3 + power-of-2 alpha_dev on VEC16_UE4M3 Tensor Cores! */
            if (!probe_plan_supported(lt, ws_bytes, m_lt, n_lt, k_lt, beta_nz, kPlanModeMxfp4, lay.a_scale, lay.b_scale)) {
                scale_bs = 16;
                if (!carve_native_scratch(scratch, scratch_bytes, m_lt, n_lt, k_lt, 16, lay)) {
                    return -1;
                }
                if (probe_plan_supported(lt, ws_bytes, m_lt, n_lt, k_lt, beta_nz, kPlanModeNvfp4, lay.a_scale, lay.b_scale)) {
                    use_mx_vec16_bridge = true;
                }
            }
        }

        const bool run_native = (format == OSAI_FP4_NVFP4) ||
                                (use_mx_vec16_bridge) ||
                                probe_plan_supported(lt, ws_bytes, m_lt, n_lt, k_lt, beta_nz, kPlanModeMxfp4, lay.a_scale, lay.b_scale);
        if (run_native) {
            const OsaiFp4Format gemm_fmt = (format == OSAI_FP4_NVFP4 || use_mx_vec16_bridge) ? OSAI_FP4_NVFP4 : OSAI_FP4_MXFP4;
            /* Zero scale buffers ONLY if 128x4 atoms contain padding bytes. */
            if (sf_has_padding(m_lt, k_lt, scale_bs)) {
                OSAI_FP4_CUDA_CHECK(cudaMemsetAsync(lay.a_scale, 0, lay.a_scale_bytes, stream));
            }
            if (sf_has_padding(n_lt, k_lt, scale_bs)) {
                OSAI_FP4_CUDA_CHECK(cudaMemsetAsync(lay.b_scale, 0, lay.b_scale_bytes, stream));
            }

            const float* ts_a = nullptr;
            const float* ts_b = nullptr;
            if (format == OSAI_FP4_NVFP4 || use_mx_vec16_bridge) {
                const bool rht_a_rows = use_rht && !tr_a;
                const bool rht_b_rows = use_rht && !tr_b;
                const float mult_a = (use_rht && tr_a) ? 4.0f : 1.0f;
                const float mult_b = (use_rht && tr_b) ? 4.0f : 1.0f;
                const int rc_am = launch_tensor_amax_pair(
                    stream, src_lt_a, ra, ca, rht_a_rows, mult_a,
                    src_lt_b, rb, cb, rht_b_rows, mult_b,
                    beta, use_mx_vec16_bridge ? 2 : 1, lay.ctrl
                );
                if (rc_am != 0) return rc_am;
                ts_a = &lay.ctrl->ts_a;
                ts_b = &lay.ctrl->ts_b;
            }

            const bool fast_u4_ok =
                (format == OSAI_FP4_NVFP4 || use_mx_vec16_bridge) &&
                !tr_a && !tr_b && !use_2d_a && !use_2d_b &&
                !use_rht && !use_sr &&
                ((k_lt & 63) == 0) &&
                is_aligned(src_lt_a, 16u) && is_aligned(src_lt_b, 16u);

            int rc_q = 0;
            if (fast_u4_ok) {
                int ba = 1, bb = 1;
                split_blocks_proportional(
                    (size_t)ra * (size_t)ca, (size_t)rb * (size_t)cb,
                    kMaxGridBlocks, &ba, &bb
                );
                if (use_mx_vec16_bridge) {
                    k_fp4_quant_vec16_pair_u4<true><<<ba + bb, 256, 0, stream>>>(
                        src_lt_a, lay.a_buf, lay.a_scale, ts_a, ra, ca, ba,
                        src_lt_b, lay.b_buf, lay.b_scale, ts_b, rb, cb
                    );
                } else {
                    k_fp4_quant_vec16_pair_u4<false><<<ba + bb, 256, 0, stream>>>(
                        src_lt_a, lay.a_buf, lay.a_scale, ts_a, ra, ca, ba,
                        src_lt_b, lay.b_buf, lay.b_scale, ts_b, rb, cb
                    );
                }
                OSAI_FP4_CUDA_CHECK(cudaGetLastError());
            } else if (use_mx_vec16_bridge) {
                rc_q = tr_a
                    ? dispatch_mx_vec16_transpose(stream, src_lt_a, lay.a_buf, lay.a_scale, ts_a, ra, ca, use_rht, use_sr, use_2d_a, sr_seed, step_counter_dev, salt_a)
                    : dispatch_mx_vec16_generic(stream, src_lt_a, lay.a_buf, lay.a_scale, ts_a, ra, ca, use_rht, use_sr, use_2d_a, sr_seed, step_counter_dev, salt_a);
                if (rc_q == 0) {
                    rc_q = tr_b
                        ? dispatch_mx_vec16_transpose(stream, src_lt_b, lay.b_buf, lay.b_scale, ts_b, rb, cb, use_rht, use_sr, use_2d_b, sr_seed, step_counter_dev, salt_b)
                        : dispatch_mx_vec16_generic(stream, src_lt_b, lay.b_buf, lay.b_scale, ts_b, rb, cb, use_rht, use_sr, use_2d_b, sr_seed, step_counter_dev, salt_b);
                }
            } else if (!tr_a && !tr_b && !use_2d_a && !use_2d_b) {
                rc_q = dispatch_quant_pair_any<true, false>(
                    stream, format,
                    src_lt_a, lay.a_buf, lay.a_scale, ts_a, ra, ca, salt_a,
                    src_lt_b, lay.b_buf, lay.b_scale, ts_b, rb, cb, salt_b,
                    use_rht, use_sr, sr_seed, step_counter_dev
                );
            } else {
                rc_q = tr_a
                    ? dispatch_transpose_quant_any<true, false>(stream, format, src_lt_a, lay.a_buf, lay.a_scale, ts_a, ra, ca, use_rht, use_sr, use_2d_a, sr_seed, step_counter_dev, salt_a)
                    : dispatch_quant_any<true, false>(stream, format, src_lt_a, lay.a_buf, lay.a_scale, ts_a, ra, ca, use_rht, use_sr, use_2d_a, sr_seed, step_counter_dev, salt_a);
                if (rc_q == 0) {
                    rc_q = tr_b
                        ? dispatch_transpose_quant_any<true, false>(stream, format, src_lt_b, lay.b_buf, lay.b_scale, ts_b, rb, cb, use_rht, use_sr, use_2d_b, sr_seed, step_counter_dev, salt_b)
                        : dispatch_quant_any<true, false>(stream, format, src_lt_b, lay.b_buf, lay.b_scale, ts_b, rb, cb, use_rht, use_sr, use_2d_b, sr_seed, step_counter_dev, salt_b);
                }
            }
            if (rc_q != 0) return rc_q;

            const int rc_g = run_cached_fp4_tn_gemm(
                stream, lt, ws, ws_bytes, m_lt, n_lt, k_lt, gemm_fmt,
                lay.a_buf, lay.b_buf, lay.a_scale, lay.b_scale,
                &lay.ctrl->alpha_dev, &lay.ctrl->beta_dev, beta, dst_bf16
            );
            if (rc_g == 0) return 0;
        }
        /* Unsupported shape in cuBLASLt FP4 -> fall through to exact format-faithful emulation! */
    }

    /* Hopper (sm_90a) / BlockFP4 / FORCE_EMULATE / unsupported-shape fallback:
     * Exact format-faithful fake-quant (quantize -> dequantize in FP32 -> BF16) + TN BF16 GEMM. */
    Fp4GemmScratchLayout lay{};
    if (!carve_emu_scratch(scratch, scratch_bytes, m_lt, n_lt, k_lt, lay)) {
        return -1;
    }

    const float* ts_a = nullptr;
    const float* ts_b = nullptr;
    if (format == OSAI_FP4_NVFP4) {
        const bool rht_a_rows = use_rht && !tr_a;
        const bool rht_b_rows = use_rht && !tr_b;
        const float mult_a = (use_rht && tr_a) ? 4.0f : 1.0f;
        const float mult_b = (use_rht && tr_b) ? 4.0f : 1.0f;
        const int rc_am = launch_tensor_amax_pair(
            stream, src_lt_a, ra, ca, rht_a_rows, mult_a,
            src_lt_b, rb, cb, rht_b_rows, mult_b,
            beta, 1, lay.ctrl
        );
        if (rc_am != 0) return rc_am;
        ts_a = &lay.ctrl->ts_a;
        ts_b = &lay.ctrl->ts_b;
    }

    int rc_q = 0;
    if (!tr_a && !tr_b && !use_2d_a && !use_2d_b) {
        rc_q = dispatch_quant_pair_any<false, true>(
            stream, format,
            src_lt_a, lay.a_buf, nullptr, ts_a, ra, ca, salt_a,
            src_lt_b, lay.b_buf, nullptr, ts_b, rb, cb, salt_b,
            use_rht, use_sr, sr_seed, step_counter_dev
        );
    } else {
        if (tr_a) {
            rc_q = dispatch_transpose_quant_any<false, true>(
                stream, format, src_lt_a, lay.a_buf, nullptr, ts_a, ra, ca,
                use_rht, use_sr, use_2d_a, sr_seed, step_counter_dev, salt_a
            );
        } else {
            rc_q = dispatch_quant_any<false, true>(
                stream, format, src_lt_a, lay.a_buf, nullptr, ts_a, ra, ca,
                use_rht, use_sr, use_2d_a, sr_seed, step_counter_dev, salt_a
            );
        }
        if (rc_q == 0) {
            if (tr_b) {
                rc_q = dispatch_transpose_quant_any<false, true>(
                    stream, format, src_lt_b, lay.b_buf, nullptr, ts_b, rb, cb,
                    use_rht, use_sr, use_2d_b, sr_seed, step_counter_dev, salt_b
                );
            } else {
                rc_q = dispatch_quant_any<false, true>(
                    stream, format, src_lt_b, lay.b_buf, nullptr, ts_b, rb, cb,
                    use_rht, use_sr, use_2d_b, sr_seed, step_counter_dev, salt_b
                );
            }
        }
    }
    if (rc_q != 0) return rc_q;

    return run_cached_bf16_gemm(
        stream, lt, ws, ws_bytes,
        m_lt, n_lt, k_lt,
        1, 0,
        lay.a_buf, lay.b_buf,
        1.0f, beta, dst_bf16
    );
}

} /* anonymous namespace */

/* ---------------------------------------------------------------------------
 * Public C ABI
 * --------------------------------------------------------------------------- */

extern "C" int osai_fp4_device_supports_native(int device_id) {
    if (device_id < 0) {
        if (cudaGetDevice(&device_id) != cudaSuccess) return 0;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id) != cudaSuccess) {
        return 0;
    }
    return (major >= 10) ? 1 : 0;
}

extern "C" size_t osai_fp4_scratch_bytes(int max_M, int max_N, int max_K, OsaiFp4Format format) {
    if (max_M <= 0 || max_N <= 0 || max_K <= 0 || !format_valid(format)) {
        return 0u;
    }
    size_t best = 0u;
    const size_t fwd_emu = compute_emu_op_bytes(max_N, max_M, max_K);
    const size_t dx_emu  = compute_emu_op_bytes(max_K, max_M, max_N);
    const size_t dw_emu  = compute_emu_op_bytes(max_K, max_N, max_M);
    if (fwd_emu > best) best = fwd_emu;
    if (dx_emu  > best) best = dx_emu;
    if (dw_emu  > best) best = dw_emu;

    if (format == OSAI_FP4_MXFP4 || format == OSAI_FP4_NVFP4) {
        const size_t fwd_nat = compute_native_op_bytes(max_N, max_M, max_K, format);
        const size_t dx_nat  = compute_native_op_bytes(max_K, max_M, max_N, format);
        const size_t dw_nat  = compute_native_op_bytes(max_K, max_N, max_M, format);
        if (fwd_nat > best) best = fwd_nat;
        if (dx_nat  > best) best = dx_nat;
        if (dw_nat  > best) best = dw_nat;
    }
    /* Extra kSlabAlign bytes guarantee internal 256B alignment even for 16B-aligned input slabs. */
    return align_up_sz(best + kSlabAlign, kSlabAlign);
}

extern "C" int osai_fp4_quantize(
    void* ctx_stream,
    const void* src_bf16,
    void* dst_fp4_packed,
    void* dst_scales,
    float* dst_tensor_scale_f32,
    int rows,
    int cols,
    OsaiFp4Format format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
) {
    if (!src_bf16 || !dst_fp4_packed || !dst_scales || !format_valid(format)) return -1;
    if (rows <= 0 || cols <= 0 || (cols & 1) != 0) return -1;
    const bool use_rht = (flags & OSAI_FP4_FLAG_RHT) != 0;
    const bool use_sr = (flags & (OSAI_FP4_FLAG_SR_ALL | OSAI_FP4_FLAG_SR_BWD)) != 0;
    const bool use_2d = (flags & OSAI_FP4_FLAG_2D_WEIGHT_SCALE) != 0;
    if (use_rht && (cols & 15) != 0) return -1;
    if (format == OSAI_FP4_NVFP4 && !dst_tensor_scale_f32) return -1;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const auto* src = static_cast<const __nv_bfloat16*>(src_bf16);

    if (format == OSAI_FP4_NVFP4) {
        /* Note: dst_tensor_scale_f32 serves temporarily as amax accumulator before finalize. */
        k_fp4_reset_amax_f32<<<1, 32, 0, stream>>>(dst_tensor_scale_f32);
        OSAI_FP4_CUDA_CHECK(cudaGetLastError());
        const int blocks = use_rht ? grid_for_blocks(rows, cols, OSAI_FP4_NVFP4)
                                   : grid_for_linear_elems((size_t)rows * (size_t)cols);
        k_fp4_amax_single<<<blocks, 256, 0, stream>>>(src, rows, cols, use_rht ? 1 : 0, dst_tensor_scale_f32);
        OSAI_FP4_CUDA_CHECK(cudaGetLastError());
        k_fp4_finalize_ts_single<<<1, 32, 0, stream>>>(dst_tensor_scale_f32, dst_tensor_scale_f32);
        OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    } else if (dst_tensor_scale_f32) {
        /* Set 1.0f on-device without host stack pointer reference (CUDA-Graph safe). */
        k_fp4_write_f32<<<1, 32, 0, stream>>>(dst_tensor_scale_f32, 1.0f);
        OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    }

    return dispatch_quant_any<false, false>(
        stream, format, src, dst_fp4_packed, dst_scales, dst_tensor_scale_f32,
        rows, cols, use_rht, use_sr, use_2d, sr_seed, step_counter_dev, kSaltStandalone
    );
}

extern "C" int osai_fp4_dequantize(
    void* ctx_stream,
    const void* src_fp4_packed,
    const void* src_scales,
    const float* src_tensor_scale_f32,
    void* dst_bf16,
    int rows,
    int cols,
    OsaiFp4Format format,
    uint32_t flags
) {
    if (!src_fp4_packed || !src_scales || !dst_bf16 || !format_valid(format)) return -1;
    if (rows <= 0 || cols <= 0 || (cols & 1) != 0) return -1;
    const bool use_rht = (flags & OSAI_FP4_FLAG_RHT) != 0;
    if (use_rht && (cols & 15) != 0) return -1;
    if (format == OSAI_FP4_NVFP4 && !src_tensor_scale_f32) return -1;

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    const auto* src_fp4 = static_cast<const uint8_t*>(src_fp4_packed);
    auto* dst = static_cast<__nv_bfloat16*>(dst_bf16);
    const int grid = grid_for_blocks(rows, cols, format);

    switch (format) {
        case OSAI_FP4_BLOCKFP4:
            if (use_rht) k_fp4_dequant_rowmajor<OSAI_FP4_BLOCKFP4, true><<<grid, 256, 0, stream>>>(src_fp4, src_scales, src_tensor_scale_f32, dst, rows, cols);
            else         k_fp4_dequant_rowmajor<OSAI_FP4_BLOCKFP4, false><<<grid, 256, 0, stream>>>(src_fp4, src_scales, src_tensor_scale_f32, dst, rows, cols);
            break;
        case OSAI_FP4_MXFP4:
            if (use_rht) k_fp4_dequant_rowmajor<OSAI_FP4_MXFP4, true><<<grid, 256, 0, stream>>>(src_fp4, src_scales, src_tensor_scale_f32, dst, rows, cols);
            else         k_fp4_dequant_rowmajor<OSAI_FP4_MXFP4, false><<<grid, 256, 0, stream>>>(src_fp4, src_scales, src_tensor_scale_f32, dst, rows, cols);
            break;
        case OSAI_FP4_NVFP4:
            if (use_rht) k_fp4_dequant_rowmajor<OSAI_FP4_NVFP4, true><<<grid, 256, 0, stream>>>(src_fp4, src_scales, src_tensor_scale_f32, dst, rows, cols);
            else         k_fp4_dequant_rowmajor<OSAI_FP4_NVFP4, false><<<grid, 256, 0, stream>>>(src_fp4, src_scales, src_tensor_scale_f32, dst, rows, cols);
            break;
        default:
            return -1;
    }
    OSAI_FP4_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_fp4_linear_fwd(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* X_bf16,
    const void* W_bf16,
    void* Y_bf16,
    void* scratch,
    size_t scratch_bytes,
    OsaiFp4Format format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
) {
    if (!lt_handle || !X_bf16 || !W_bf16 || !Y_bf16 || !scratch || !format_valid(format)) return -1;
    if (M <= 0 || N <= 0 || K <= 0) return -1;
    const bool use_sr = (flags & OSAI_FP4_FLAG_SR_ALL) != 0;
    const bool use_2d_w = (flags & OSAI_FP4_FLAG_2D_WEIGHT_SCALE) != 0;
    /* Y[M, N] = X[M, K] @ W[N, K]^T  ->  col-major Y_cm[N, M] = W_cm^T[N, K] @ X_cm[K, M] */
    return run_fp4_gemm_dispatch(
        static_cast<cudaStream_t>(ctx_stream),
        static_cast<cublasLtHandle_t>(lt_handle),
        ws, ws_bytes,
        N, M, K,
        static_cast<const __nv_bfloat16*>(W_bf16), N, K, false, use_2d_w, kSaltFwdW,
        static_cast<const __nv_bfloat16*>(X_bf16), M, K, false, false,    kSaltFwdX,
        0.0f, Y_bf16, scratch, scratch_bytes,
        format, flags, use_sr, sr_seed, step_counter_dev
    );
}

extern "C" int osai_fp4_linear_bwd_dx(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* dY_bf16,
    const void* W_bf16,
    void* dX_bf16,
    void* scratch,
    size_t scratch_bytes,
    OsaiFp4Format format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
) {
    if (!lt_handle || !dY_bf16 || !W_bf16 || !dX_bf16 || !scratch || !format_valid(format)) return -1;
    if (M <= 0 || N <= 0 || K <= 0) return -1;
    const bool use_sr = (flags & (OSAI_FP4_FLAG_SR_ALL | OSAI_FP4_FLAG_SR_BWD)) != 0;
    const bool use_2d_w = (flags & OSAI_FP4_FLAG_2D_WEIGHT_SCALE) != 0;
    /* dX[M, K] = dY[M, N] @ W[N, K]  ->  col-major dX_cm[K, M] = (W^T)^T[K, N] @ dY_cm[N, M] */
    return run_fp4_gemm_dispatch(
        static_cast<cudaStream_t>(ctx_stream),
        static_cast<cublasLtHandle_t>(lt_handle),
        ws, ws_bytes,
        K, M, N,
        static_cast<const __nv_bfloat16*>(W_bf16),  N, K, true,  use_2d_w, kSaltBwdDxW,
        static_cast<const __nv_bfloat16*>(dY_bf16), M, N, false, false,    kSaltBwdDxDY,
        0.0f, dX_bf16, scratch, scratch_bytes,
        format, flags, use_sr, sr_seed, step_counter_dev
    );
}

extern "C" int osai_fp4_linear_bwd_dw(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    int M, int N, int K,
    const void* dY_bf16,
    const void* X_bf16,
    float beta,
    void* dW_bf16,
    void* scratch,
    size_t scratch_bytes,
    OsaiFp4Format format,
    uint32_t flags,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
) {
    if (!lt_handle || !dY_bf16 || !X_bf16 || !dW_bf16 || !scratch || !format_valid(format)) return -1;
    if (M <= 0 || N <= 0 || K <= 0) return -1;
    const bool use_sr = (flags & (OSAI_FP4_FLAG_SR_ALL | OSAI_FP4_FLAG_SR_BWD)) != 0;
    /* dW[N, K] = dY[M, N]^T @ X[M, K] + beta * dW[N, K]  ->  col-major dW_cm[K, N] = (X^T)^T[K, M] @ (dY^T)_cm[M, N] */
    return run_fp4_gemm_dispatch(
        static_cast<cudaStream_t>(ctx_stream),
        static_cast<cublasLtHandle_t>(lt_handle),
        ws, ws_bytes,
        K, N, M,
        static_cast<const __nv_bfloat16*>(X_bf16),  M, K, true, false, kSaltBwdDwX,
        static_cast<const __nv_bfloat16*>(dY_bf16), M, N, true, false, kSaltBwdDwDY,
        beta, dW_bf16, scratch, scratch_bytes,
        format, flags, use_sr, sr_seed, step_counter_dev
    );
}

extern "C" void osai_fp4_plan_cache_clear(void) {
    Fp4PlanCache& cache = get_plan_cache();
    SpinLockGuard lock(cache.mu);
    for (int i = 0; i < kPlanCacheSlots; ++i) {
        destroy_plan_entry(cache.slots[i]);
    }
    cache.clock_tick = 0;
}
