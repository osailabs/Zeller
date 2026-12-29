#include "osai_sub1x_bwd.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace {

/* ============================================================================
 * Constants & Helpers (Zero std::mutex, Zero Runtime cudaMalloc)
 * ============================================================================ */

constexpr size_t kAlign = 256u;
constexpr int kPlanSlots = 128;
constexpr int kCscBlockW = 8;

inline __host__ __device__ size_t align_up(size_t v, size_t a = kAlign) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

inline __host__ __device__ int ceil_div_i(int a, int b) noexcept {
    return (a + b - 1) / b;
}

/* Exact cuBLASLt 128x4 swizzled scale buffer sizing (1 byte per 1x16 E4M3 scale). */
inline __host__ __device__ size_t sf_swizzled_bytes_v16(int rows, int cols) noexcept {
    const int n_kb = ceil_div_i(cols, 16);
    const size_t r_pad = static_cast<size_t>(ceil_div_i(rows, 128) * 128);
    const size_t c_pad = static_cast<size_t>(ceil_div_i(n_kb, 4) * 4);
    return r_pad * c_pad;
}

__device__ __forceinline__ size_t sf_swz_off(int r, int c_sf, int n_c_tiles) noexcept {
    const int r_tile = r >> 7;
    const int r_rem = r & 127;
    const int r_sub4 = r_rem >> 5;
    const int r_32 = r_rem & 31;
    const int c_tile = c_sf >> 2;
    const int c_4 = c_sf & 3;
    return static_cast<size_t>((((r_tile * n_c_tiles + c_tile) * 32 + r_32) * 4 + r_sub4) * 4 + c_4);
}

/* Lock-free SpinLock (zero std::mutex). */
struct SpinLock {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
    void lock() noexcept {
        while (flag.test_and_set(std::memory_order_acquire)) {}
    }
    void unlock() noexcept {
        flag.clear(std::memory_order_release);
    }
};

struct SpinGuard {
    SpinLock& l;
    explicit SpinGuard(SpinLock& mu) noexcept : l(mu) { l.lock(); }
    ~SpinGuard() noexcept { l.unlock(); }
};

struct PlanKey {
    int device_id;
    int m_lt;
    int n_lt;
    int k_lt;
    int is_nvfp4;
    int ta;
    int tb;
    int use_dev_alpha_beta;
    size_t ws_bytes;

    bool operator==(const PlanKey& o) const noexcept {
        return device_id == o.device_id &&
               m_lt == o.m_lt && n_lt == o.n_lt && k_lt == o.k_lt &&
               is_nvfp4 == o.is_nvfp4 && ta == o.ta && tb == o.tb &&
               use_dev_alpha_beta == o.use_dev_alpha_beta &&
               ws_bytes == o.ws_bytes;
    }
};

struct PlanEntry {
    int valid;
    int supported;
    uint64_t tick;
    PlanKey key;
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc;
    cublasLtMatrixLayout_t b_desc;
    cublasLtMatrixLayout_t c_desc;
    cublasLtMatmulAlgo_t algo;
};

struct PlanCache {
    SpinLock mu;
    uint64_t clock_tick;
    PlanEntry slots[kPlanSlots];
};

PlanCache& get_cache() {
    static PlanCache c{};
    return c;
}

void destroy_entry(PlanEntry& e) noexcept {
    if (!e.valid) return;
    if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
    if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
    if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
    if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
    std::memset(&e, 0, sizeof(e));
}

/* ============================================================================
 * Device Primitives: Philox-4x32-7, E2M1 RTNE/SR, E4M3, BF16x2 Atomics
 * ============================================================================ */

__device__ __forceinline__ uint32_t philox_u32(uint64_t seed, uint32_t step, uint32_t salt, uint32_t idx) noexcept {
    uint32_t k0 = static_cast<uint32_t>(seed) ^ salt;
    uint32_t k1 = static_cast<uint32_t>(seed >> 32) ^ step;
    uint32_t c0 = idx;
    uint32_t c1 = idx ^ 0x9E3779B9u;
    uint32_t c2 = salt;
    uint32_t c3 = step;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        const uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        const uint32_t lo0 = 0xD2511F53u * c0;
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        const uint32_t lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

__device__ __forceinline__ uint8_t encode_e2m1_rtne_scalar(float x) noexcept {
    const uint8_t s = (x < 0.0f) ? 8u : 0u;
    const float a = fminf(fabsf(x), 6.0f);
    uint8_t c = 0u;
    if (a >= 0.25f) c = 1u;
    if (a >= 0.75f) c = 2u;
    if (a >= 1.25f) c = 3u;
    if (a >= 1.75f) c = 4u;
    if (a >= 2.50f) c = 5u;
    if (a >= 3.50f) c = 6u;
    if (a >= 5.00f) c = 7u;
    return static_cast<uint8_t>(s | c);
}

__device__ __forceinline__ uint8_t encode_e2m1_sr_scalar(float x, uint32_t r) noexcept {
    const uint8_t s = (x < 0.0f) ? 8u : 0u;
    const float a = fminf(fabsf(x), 6.0f);
    const float u = static_cast<float>(r >> 8) * (1.0f / 16777216.0f);
    uint8_t c = 0u;
    if (a > (0.0f + 0.5f * u)) c = 1u;
    if (a > (0.5f + 0.5f * u)) c = 2u;
    if (a > (1.0f + 0.5f * u)) c = 3u;
    if (a > (1.5f + 0.5f * u)) c = 4u;
    if (a > (2.0f + 1.0f * u)) c = 5u;
    if (a > (3.0f + 1.0f * u)) c = 6u;
    if (a > (4.0f + 2.0f * u)) c = 7u;
    return static_cast<uint8_t>(s | c);
}

template <bool USE_SR>
__device__ __forceinline__ uint8_t pack_e2m1x2(
    float x0, float x1, uint64_t seed, uint32_t step, uint32_t salt, uint32_t pair_idx
) noexcept {
    if constexpr (USE_SR) {
        const uint32_t r0 = philox_u32(seed, step, salt, pair_idx);
        const uint32_t r1 = r0 ^ 0xA5A5A5A5u;
        return static_cast<uint8_t>(
            encode_e2m1_sr_scalar(x0, r0) | (encode_e2m1_sr_scalar(x1, r1) << 4)
        );
    } else {
        (void)seed; (void)step; (void)salt; (void)pair_idx;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        uint32_t out = 0u;
        asm("{\n"
            ".reg .b8 b0;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
            "cvt.u32.u8 %0, b0;\n"
            "}\n"
            : "=r"(out) : "f"(x0), "f"(x1));
        return static_cast<uint8_t>(out);
#else
        return static_cast<uint8_t>(
            encode_e2m1_rtne_scalar(x0) | (encode_e2m1_rtne_scalar(x1) << 4)
        );
#endif
    }
}

__device__ __forceinline__ void compute_e4m3_scale(float amax, float inv_gs, uint8_t& s_byte, float& inv_eff) noexcept {
    if (amax <= 0.0f) {
        s_byte = 0u;
        inv_eff = 0.0f;
        return;
    }
    const float scaled = amax * inv_gs;
    const float raw = fminf(fmaxf(scaled * (1.0f / 6.0f), 1.953125e-3f), 448.0f);
    const __nv_fp8_storage_t st = __nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
    s_byte = static_cast<uint8_t>(st);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(st, __NV_E4M3);
    __half h;
    std::memcpy(&h, &hr, sizeof(h));
    const float s_dec = __half2float(h);
    inv_eff = (s_dec > 0.0f) ? (inv_gs / s_dec) : 0.0f;
}

__device__ __forceinline__ float warp_reduce_max(float v) noexcept {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) noexcept {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

__device__ __forceinline__ void atomic_add_bf16_scalar(__nv_bfloat16* addr, float val) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    atomicAdd(addr, __float2bfloat16_rn(val));
#else
    (void)addr; (void)val;
#endif
}

__device__ __forceinline__ void atomic_add_bf16x2(__nv_bfloat162* addr, float v0, float v1) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    atomicAdd(addr, __float22bfloat162_rn(make_float2(v0, v1)));
#else
    (void)addr; (void)v0; (void)v1;
#endif
}

/* ============================================================================
 * Family K Kernels: ReLU^2 Fwd+RowMask, Transpose, ModeSelect, CSR, CSC
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_sub1x_relu2_fwd_plain(
    const __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* __restrict__ h,
    size_t n
) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2u;
    if (idx + 1u < n) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(z + idx);
        const float2 f2 = __bfloat1622float2(b2);
        const float r0 = fmaxf(f2.x, 0.0f);
        const float r1 = fmaxf(f2.y, 0.0f);
        *reinterpret_cast<__nv_bfloat162*>(h + idx) = __float22bfloat162_rn(make_float2(r0 * r0, r1 * r1));
    } else if (idx < n) {
        const float r0 = fmaxf(__bfloat162float(z[idx]), 0.0f);
        h[idx] = __float2bfloat16_rn(r0 * r0);
    }
}

__global__ void __launch_bounds__(256) k_sub1x_relu2_bwd_from_h_plain(
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ dh,
    __nv_bfloat16* __restrict__ dz,
    size_t n
) {
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 2u;
    if (idx + 1u < n) {
        const float2 hv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h + idx));
        const float2 dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dh + idx));
        const float z0 = (hv.x > 0.0f) ? (2.0f * sqrtf(hv.x) * dv.x) : 0.0f;
        const float z1 = (hv.y > 0.0f) ? (2.0f * sqrtf(hv.y) * dv.y) : 0.0f;
        *reinterpret_cast<__nv_bfloat162*>(dz + idx) = __float22bfloat162_rn(make_float2(z0, z1));
    } else if (idx < n) {
        const float hv = __bfloat162float(h[idx]);
        const float dv = __bfloat162float(dh[idx]);
        dz[idx] = __float2bfloat16_rn((hv > 0.0f) ? (2.0f * sqrtf(hv) * dv) : 0.0f);
    }
}

/* 1 warp per token row. Supports arbitrary F divisible by 32 with zero spills! */
template <bool USE_THRESH>
__global__ void __launch_bounds__(256) k_sub1x_relu2_fwd_rowmask(
    const __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* __restrict__ h,
    uint32_t* __restrict__ row_mask,
    unsigned long long* __restrict__ nnz_out,
    int M,
    int F,
    int n_fw,
    float alpha_tok
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= M) return;

    const __nv_bfloat16* z_row = z + static_cast<size_t>(t) * F;
    __nv_bfloat16* h_row = h + static_cast<size_t>(t) * F;
    uint32_t* m_row = row_mask + static_cast<size_t>(t) * n_fw;

    unsigned long long local_nnz = 0ull;
    if constexpr (!USE_THRESH) {
        for (int fw = 0; fw < n_fw; ++fw) {
            const int c = fw * 32 + lane;
            const float r = fmaxf(__bfloat162float(z_row[c]), 0.0f);
            const float hv = r * r;
            h_row[c] = __float2bfloat16_rn(hv);
            const uint32_t bits = __ballot_sync(0xffffffffu, hv > 0.0f);
            if (lane == 0) {
                m_row[fw] = bits;
                local_nnz += static_cast<unsigned long long>(__popc(bits));
            }
        }
    } else {
        float h_max = 0.0f;
        for (int fw = 0; fw < n_fw; ++fw) {
            const int c = fw * 32 + lane;
            const float r = fmaxf(__bfloat162float(z_row[c]), 0.0f);
            const float hv = r * r;
            h_row[c] = __float2bfloat16_rn(hv);
            h_max = fmaxf(h_max, hv);
        }
        h_max = warp_reduce_max(h_max);
        const float thresh = h_max * alpha_tok;
        for (int fw = 0; fw < n_fw; ++fw) {
            const int c = fw * 32 + lane;
            const float hv = __bfloat162float(h_row[c]);
            const uint32_t bits = __ballot_sync(0xffffffffu, hv > thresh);
            if (lane == 0) {
                m_row[fw] = bits;
                local_nnz += static_cast<unsigned long long>(__popc(bits));
            }
        }
    }

    if (lane == 0 && local_nnz > 0ull && nnz_out) {
        atomicAdd(nnz_out, local_nnz);
    }
}

__global__ void __launch_bounds__(1) k_sub1x_select_mode(
    const unsigned long long* __restrict__ nnz_ptr,
    uint64_t total_elems,
    int is_dense_layer,
    float csr_thr,
    float csc_thr,
    int dense_mode,
    int32_t* __restrict__ mode_out,
    unsigned long long* __restrict__ stats_u64
) {
    const unsigned long long nnz = nnz_ptr ? *nnz_ptr : 0ull;
    int32_t mode = dense_mode;
    if (!is_dense_layer && total_elems > 0u) {
        const float frac = static_cast<float>(static_cast<double>(nnz) / static_cast<double>(total_elems));
        if (frac <= csr_thr) mode = OSAI_SUB1X_MODE_CSR;
        else if (frac <= csc_thr) mode = OSAI_SUB1X_MODE_CSC;
        else mode = dense_mode;
    }
    *mode_out = mode;
    if (stats_u64) {
        stats_u64[0] += 1ull;
        if (mode == OSAI_SUB1X_MODE_CSR) stats_u64[1] += 1ull;
        else if (mode == OSAI_SUB1X_MODE_CSC) stats_u64[2] += 1ull;
        else stats_u64[3] += 1ull;
        stats_u64[4] += nnz;
        stats_u64[5] += static_cast<unsigned long long>(total_elems);
    }
}

/* Exact 32x32 warp-ballot bit-matrix transpose (zero smem bank conflicts, GPU-predicated).
 * Runs whenever mode != MODE_CSR so transient nnz spikes inside a sparse CUDA Graph stay exact. */
__global__ void __launch_bounds__(128) k_sub1x_bitmask_transpose_32x32(
    const uint32_t* __restrict__ row_mask,
    uint32_t* __restrict__ col_mask,
    int n_sw,
    int n_fw,
    const int32_t* __restrict__ mode_ptr
) {
    if (mode_ptr && *mode_ptr == OSAI_SUB1X_MODE_CSR) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_idx = blockIdx.x * 4 + warp;
    const int total_tiles = n_sw * n_fw;
    if (tile_idx >= total_tiles) return;

    const int sw = tile_idx / n_fw;
    const int fw = tile_idx - sw * n_fw;
    const uint32_t rword = row_mask[static_cast<size_t>(sw * 32 + lane) * n_fw + fw];

    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        const uint32_t cword = __ballot_sync(0xffffffffu, (rword >> b) & 1u);
        if (lane == b) {
            col_mask[static_cast<size_t>(fw * 32 + b) * n_sw + sw] = cword;
        }
    }
}

/* GPU-predicated BF16 transpose src[R, C] -> dst[C, R] (32x32 smem tile, zero bank conflicts). */
__global__ void __launch_bounds__(256) k_sub1x_transpose_bf16_pred(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int R,
    int C,
    const int32_t* __restrict__ mode_ptr,
    int allow_mode_a,
    int allow_mode_b,
    int accum_to_dst
) {
    if (mode_ptr) {
        const int m = *mode_ptr;
        if (m != allow_mode_a && m != allow_mode_b) return;
    }
    __shared__ __nv_bfloat16 tile[32][33];
    const int tiles_c = ceil_div_i(C, 32);
    const int tiles_r = ceil_div_i(R, 32);
    const int total_t = tiles_r * tiles_c;
    const int tx = threadIdx.x & 31;
    const int ty = threadIdx.x >> 5;

    for (int tidx = blockIdx.x; tidx < total_t; tidx += gridDim.x) {
        const int tr = tidx / tiles_c;
        const int tc = tidx - tr * tiles_c;
        const int r0 = tr * 32;
        const int c0 = tc * 32;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lr = ty + i * 8;
            const int gr = r0 + lr;
            const int gc = c0 + tx;
            tile[lr][tx] = (gr < R && gc < C) ? src[static_cast<size_t>(gr) * C + gc] : __float2bfloat16_rn(0.0f);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int lr = ty + i * 8;
            const int gc = c0 + lr;
            const int gr = r0 + tx;
            if (gc < C && gr < R) {
                const __nv_bfloat16 v = tile[tx][lr];
                __nv_bfloat16* out = dst + static_cast<size_t>(gc) * R + gr;
                if (accum_to_dst) {
                    *out = __float2bfloat16_rn(__bfloat162float(*out) + __bfloat162float(v));
                } else {
                    *out = v;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) k_sub1x_zero_sparse_bufs(
    __nv_bfloat16* __restrict__ dx,
    size_t dx_elems,
    __nv_bfloat16* __restrict__ dw1,
    size_t dw1_elems,
    __nv_bfloat16* __restrict__ dw2t,
    size_t dw2t_elems,
    int zero_dw1,
    const int32_t* __restrict__ mode_ptr
) {
    const int mode = mode_ptr ? *mode_ptr : OSAI_SUB1X_MODE_CSR;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if (mode != OSAI_SUB1X_MODE_CSR && dx) {
        const size_t nv = dx_elems >> 3;
        uint4* p = reinterpret_cast<uint4*>(dx);
        for (size_t i = tid; i < nv; i += stride) p[i] = zero4;
    }
    if (zero_dw1 && dw1) {
        const size_t nv = dw1_elems >> 3;
        uint4* p = reinterpret_cast<uint4*>(dw1);
        for (size_t i = tid; i < nv; i += stride) p[i] = zero4;
    }
    if (dw2t) {
        const size_t nv = dw2t_elems >> 3;
        uint4* p = reinterpret_cast<uint4*>(dw2t);
        for (size_t i = tid; i < nv; i += stride) p[i] = zero4;
    }
}

/* Row-parallel CSR ReLU^2 MLP Backward: 1 warp/token, ZERO dX atomics, BF16x2 atomics for dW!
 * Handles D <= D_MAX cleanly with zero register spills using shared memory per warp. */
template <int D_MAX>
__global__ void __launch_bounds__(128) k_sub1x_relu2_csr_bwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2t,
    const uint32_t* __restrict__ row_mask,
    __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ dw1,
    __nv_bfloat16* __restrict__ dw2t,
    int M,
    int D,
    int F,
    int n_fw,
    const int32_t* __restrict__ mode_ptr
) {
    if (mode_ptr && *mode_ptr != OSAI_SUB1X_MODE_CSR) return;
    __shared__ __nv_bfloat16 s_x[4][D_MAX];
    __shared__ __nv_bfloat16 s_dy[4][D_MAX];
    __shared__ float s_dx[4][D_MAX];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 4 + warp;
    if (t >= M) return;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(t) * D;
    const __nv_bfloat16* dy_row = dy + static_cast<size_t>(t) * D;
    const __nv_bfloat16* h_row = h + static_cast<size_t>(t) * F;
    const uint32_t* m_row = row_mask + static_cast<size_t>(t) * n_fw;
    __nv_bfloat16* dx_row = dx + static_cast<size_t>(t) * D;

    for (int d = lane; d < D; d += 32) {
        s_x[warp][d] = x_row[d];
        s_dy[warp][d] = dy_row[d];
        s_dx[warp][d] = 0.0f;
    }
    __syncwarp();

    const int d_pairs = D >> 1;
    for (int fw = 0; fw < n_fw; ++fw) {
        uint32_t bits = m_row[fw];
        while (bits != 0u) {
            const int bit = __ffs(static_cast<int>(bits)) - 1;
            const int c = fw * 32 + bit;
            const float h_tc = __bfloat162float(h_row[c]);
            if (h_tc > 0.0f) {
                const __nv_bfloat16* w1_c = w1 + static_cast<size_t>(c) * D;
                const __nv_bfloat16* w2_c = w2t + static_cast<size_t>(c) * D;
                float dh_acc = 0.0f;
                for (int d = lane; d < D; d += 32) {
                    dh_acc += __bfloat162float(s_dy[warp][d]) * __bfloat162float(w2_c[d]);
                }
                const float dh_tc = warp_reduce_sum(dh_acc);
                const float dz_tc = 2.0f * sqrtf(h_tc) * dh_tc;
                __nv_bfloat162* dw1_c2 = reinterpret_cast<__nv_bfloat162*>(dw1 + static_cast<size_t>(c) * D);
                __nv_bfloat162* dw2_c2 = reinterpret_cast<__nv_bfloat162*>(dw2t + static_cast<size_t>(c) * D);
                for (int dp = lane; dp < d_pairs; dp += 32) {
                    const int d0 = dp << 1;
                    const float2 w1v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w1_c + d0));
                    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_x[warp][d0]));
                    const float2 dyv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_dy[warp][d0]));
                    s_dx[warp][d0] += dz_tc * w1v.x;
                    s_dx[warp][d0 + 1] += dz_tc * w1v.y;
                    atomic_add_bf16x2(dw1_c2 + dp, dz_tc * xv.x, dz_tc * xv.y);
                    atomic_add_bf16x2(dw2_c2 + dp, h_tc * dyv.x, h_tc * dyv.y);
                }
            }
            bits &= (bits - 1u);
        }
    }
    __syncwarp();
    for (int d = lane; d < D; d += 32) {
        dx_row[d] = __float2bfloat16_rn(s_dx[warp][d]);
    }
}

/* Channel-parallel CSC ReLU^2 MLP Backward with BLOCK_W=8 skew balance + BF16x2 atomics!
 * Uses shared memory for w1_c, w2t_c, dw1_acc, dw2_acc so D <= 1024 has ZERO spills. */
template <int D_MAX, int NUM_WARPS>
__global__ void __launch_bounds__(NUM_WARPS * 32) k_sub1x_relu2_csc_bwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ w2t,
    const uint32_t* __restrict__ col_mask,
    __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ dw1,
    __nv_bfloat16* __restrict__ dw2t,
    int M,
    int D,
    int F,
    int n_sw,
    const int32_t* __restrict__ mode_ptr
) {
    if (mode_ptr && *mode_ptr == OSAI_SUB1X_MODE_CSR) return;
    __shared__ __nv_bfloat16 s_w1[D_MAX];
    __shared__ __nv_bfloat16 s_w2t[D_MAX];
    __shared__ float s_dw1[D_MAX];
    __shared__ float s_dw2[D_MAX];
    __shared__ float s_part[NUM_WARPS];

    const int c = blockIdx.x;
    const int pid_s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w_start = pid_s * kCscBlockW;
    const int w_end = min(w_start + kCscBlockW, n_sw);
    const uint32_t* m_base = col_mask + static_cast<size_t>(c) * n_sw;
    const int d_pairs = D >> 1;
    bool loaded = false;

    for (int wid = w_start; wid < w_end; ++wid) {
        uint32_t bits = m_base[wid];
        while (bits != 0u) {
            if (!loaded) {
                const __nv_bfloat16* w1_c = w1 + static_cast<size_t>(c) * D;
                const __nv_bfloat16* w2_c = w2t + static_cast<size_t>(c) * D;
                for (int d = tid; d < D; d += NUM_WARPS * 32) {
                    s_w1[d] = w1_c[d];
                    s_w2t[d] = w2_c[d];
                    s_dw1[d] = 0.0f;
                    s_dw2[d] = 0.0f;
                }
                if constexpr (NUM_WARPS > 1) __syncthreads();
                else __syncwarp();
                loaded = true;
            }
            const int bit = __ffs(static_cast<int>(bits)) - 1;
            const int t = wid * 32 + bit;
            const float h_tc = __bfloat162float(h[static_cast<size_t>(t) * F + c]);
            if (h_tc > 0.0f) {
                const __nv_bfloat16* dy_t = dy + static_cast<size_t>(t) * D;
                const __nv_bfloat16* x_t = x + static_cast<size_t>(t) * D;
                float dh_acc = 0.0f;
                for (int d = tid; d < D; d += NUM_WARPS * 32) {
                    dh_acc += __bfloat162float(dy_t[d]) * __bfloat162float(s_w2t[d]);
                }
                dh_acc = warp_reduce_sum(dh_acc);
                float dh_tc = dh_acc;
                if constexpr (NUM_WARPS > 1) {
                    if (lane == 0) s_part[warp] = dh_acc;
                    __syncthreads();
                    dh_tc = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) dh_tc += s_part[w];
                }
                const float dz_tc = 2.0f * sqrtf(h_tc) * dh_tc;
                __nv_bfloat162* dx_t2 = reinterpret_cast<__nv_bfloat162*>(dx + static_cast<size_t>(t) * D);
                for (int dp = tid; dp < d_pairs; dp += NUM_WARPS * 32) {
                    const int d0 = dp << 1;
                    const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_t + d0));
                    const float2 dyv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dy_t + d0));
                    const float2 w1v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_w1[d0]));
                    s_dw1[d0] += dz_tc * xv.x;
                    s_dw1[d0 + 1] += dz_tc * xv.y;
                    s_dw2[d0] += h_tc * dyv.x;
                    s_dw2[d0 + 1] += h_tc * dyv.y;
                    atomic_add_bf16x2(dx_t2 + dp, dz_tc * w1v.x, dz_tc * w1v.y);
                }
                if constexpr (NUM_WARPS > 1) __syncthreads();
            }
            bits &= (bits - 1u);
        }
    }
    if (loaded) {
        __nv_bfloat162* dw1_c2 = reinterpret_cast<__nv_bfloat162*>(dw1 + static_cast<size_t>(c) * D);
        __nv_bfloat162* dw2_c2 = reinterpret_cast<__nv_bfloat162*>(dw2t + static_cast<size_t>(c) * D);
        for (int dp = tid; dp < d_pairs; dp += NUM_WARPS * 32) {
            const int d0 = dp << 1;
            atomic_add_bf16x2(dw1_c2 + dp, s_dw1[d0], s_dw1[d0 + 1]);
            atomic_add_bf16x2(dw2_c2 + dp, s_dw2[d0], s_dw2[d0 + 1]);
        }
    }
}

/* ============================================================================
 * Blackwell sm_120a NVFP4-SR (VEC16_UE4M3) Kernels
 * ============================================================================ */

struct __align__(16) Sub1xCtrl {
    int32_t gs_dy_i32;
    float gs_dy;
    float gs_act;
    float gs_w;
    float alpha_dx;
    float alpha_dw;
    float beta_zero;
    float beta_dw;
};

__global__ void __launch_bounds__(32) k_sub1x_reset_ctrl(
    Sub1xCtrl* ctrl,
    float gs_act,
    float gs_w,
    float beta_dw
) {
    if (threadIdx.x == 0) {
        ctrl->gs_dy_i32 = __float_as_int(1e-12f);
        ctrl->gs_dy = 1e-12f;
        ctrl->gs_act = gs_act;
        ctrl->gs_w = gs_w;
        ctrl->alpha_dx = 1.0f;
        ctrl->alpha_dw = 1.0f;
        ctrl->beta_zero = 0.0f;
        ctrl->beta_dw = beta_dw;
    }
}

/* Fast 64-row contiguous sample dynamic tensor scale for dY (monotonic IEEE754 atomicMax). */
__global__ void __launch_bounds__(256) k_sub1x_fast_gscale_dy(
    const __nv_bfloat16* __restrict__ x,
    int M,
    int K,
    size_t row_stride,
    int n_samp,
    float inv_div,
    Sub1xCtrl* ctrl
) {
    const int sid = blockIdx.x;
    if (sid >= n_samp) return;
    const int row = (sid * M) / n_samp;
    const __nv_bfloat16* base = x + static_cast<size_t>(row) * row_stride;
    float rmax = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        rmax = fmaxf(rmax, fabsf(__bfloat162float(base[k])));
    }
    rmax = warp_reduce_max(rmax);
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = rmax;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            const float gs = fmaxf(v, 1e-12f) * inv_div;
            atomicMax(&ctrl->gs_dy_i32, __float_as_int(gs));
        }
    }
}

__global__ void __launch_bounds__(32) k_sub1x_finalize_ctrl(
    Sub1xCtrl* ctrl,
    float dw_scale,
    float beta_dw
) {
    if (threadIdx.x == 0) {
        const float gs_dy = fmaxf(__int_as_float(ctrl->gs_dy_i32), 1e-12f);
        ctrl->gs_dy = gs_dy;
        ctrl->alpha_dx = gs_dy * ctrl->gs_w;
        ctrl->alpha_dw = gs_dy * ctrl->gs_act * dw_scale;
        ctrl->beta_zero = 0.0f;
        ctrl->beta_dw = beta_dw;
    }
}

/* 1-pass coalesced 64x64 dual NVFP4 quantizer (row=RTNE for dX, trans=optional SR for dW).
 * Template FUSE_RELU2_H computes x = 2 * sqrt(max(h, 0)) * dh on the fly. */
template <bool FUSE_RELU2_H, bool USE_SR_T>
__global__ void __launch_bounds__(256) k_sub1x_nvfp4_dual_64x64(
    const __nv_bfloat16* __restrict__ src_or_dh,
    const __nv_bfloat16* __restrict__ h_opt,
    uint8_t* __restrict__ qr,
    uint8_t* __restrict__ sr,
    uint8_t* __restrict__ qt,
    uint8_t* __restrict__ st,
    const Sub1xCtrl* __restrict__ ctrl,
    int M,
    int K,
    int n_cr_tiles,
    int n_ct_tiles,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    __shared__ float s_tile[64][65];
    const int m0 = blockIdx.x * 64;
    const int k0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const float gs = ctrl->gs_dy;
    const float inv_gs = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    const uint32_t step = (USE_SR_T && step_ptr) ? *step_ptr : 0u;

    /* Coalesced load 64x64 (16 elems/thread across 256 threads). */
    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = tid + it * 256;
        const int lr = idx >> 6;
        const int lc = idx & 63;
        const int gr = m0 + lr;
        const int gc = k0 + lc;
        float v = 0.0f;
        if (gr < M && gc < K) {
            const size_t off = static_cast<size_t>(gr) * K + gc;
            v = __bfloat162float(src_or_dh[off]);
            if constexpr (FUSE_RELU2_H) {
                const float hv = __bfloat162float(h_opt[off]);
                v = (hv > 0.0f) ? (2.0f * sqrtf(hv) * v) : 0.0f;
            }
        }
        s_tile[lr][lc] = v;
    }
    __syncthreads();

    /* Row-major quant: 256 threads = 64 rows x 4 (16-elem) K-blocks! */
    {
        const int lr = tid >> 2;
        const int kb = tid & 3;
        const int gr = m0 + lr;
        const int c_sf = (k0 >> 4) + kb;
        const int gc0 = k0 + (kb << 4);
        if (gr < M && gc0 < K) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                amax = fmaxf(amax, fabsf(s_tile[lr][(kb << 4) + i]));
            }
            uint8_t s_byte = 0u;
            float inv_eff = 0.0f;
            compute_e4m3_scale(amax, inv_gs, s_byte, inv_eff);
            sr[sf_swz_off(gr, c_sf, n_cr_tiles)] = s_byte;
            uint8_t* dst = qr + static_cast<size_t>(gr) * (K >> 1) + (gc0 >> 1);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float v0 = s_tile[lr][(kb << 4) + (p << 1)] * inv_eff;
                const float v1 = s_tile[lr][(kb << 4) + (p << 1) + 1] * inv_eff;
                dst[p] = pack_e2m1x2<false>(v0, v1, 0ull, 0u, 0u, 0u);
            }
        }
    }

    /* Transposed quant: 256 threads = 64 K-rows x 4 (16-elem) M-blocks! */
    {
        const int lk = tid >> 2;
        const int mb = tid & 3;
        const int gk = k0 + lk;
        const int m_sf = (m0 >> 4) + mb;
        const int gm0 = m0 + (mb << 4);
        if (gk < K && gm0 < M) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                amax = fmaxf(amax, fabsf(s_tile[(mb << 4) + i][lk]));
            }
            uint8_t s_byte = 0u;
            float inv_eff = 0.0f;
            compute_e4m3_scale(amax, inv_gs, s_byte, inv_eff);
            st[sf_swz_off(gk, m_sf, n_ct_tiles)] = s_byte;
            uint8_t* dst = qt + static_cast<size_t>(gk) * (M >> 1) + (gm0 >> 1);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float v0 = s_tile[(mb << 4) + (p << 1)][lk] * inv_eff;
                const float v1 = s_tile[(mb << 4) + (p << 1) + 1][lk] * inv_eff;
                const uint32_t pidx = static_cast<uint32_t>(gk) * static_cast<uint32_t>(M >> 1) + static_cast<uint32_t>((gm0 >> 1) + p);
                dst[p] = pack_e2m1x2<USE_SR_T>(v0, v1, sr_seed, step, salt, pidx);
            }
        }
    }
}

/* Row-major NVFP4 quantizer (used for dY in strided dW mode). */
__global__ void __launch_bounds__(256) k_sub1x_nvfp4_row_64x64(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ qr,
    uint8_t* __restrict__ sr,
    const Sub1xCtrl* __restrict__ ctrl,
    int M,
    int K,
    int n_cr_tiles
) {
    const int tid = threadIdx.x;
    const int row_blk = blockIdx.x * 64 + (tid >> 2);
    const int kb = blockIdx.y * 4 + (tid & 3);
    const int gc0 = kb << 4;
    if (row_blk >= M || gc0 >= K) return;
    const float inv_gs = (ctrl->gs_dy > 0.0f) ? (1.0f / ctrl->gs_dy) : 0.0f;
    const __nv_bfloat16* rptr = src + static_cast<size_t>(row_blk) * K + gc0;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(__bfloat162float(rptr[i])));
    uint8_t s_byte = 0u;
    float inv_eff = 0.0f;
    compute_e4m3_scale(amax, inv_gs, s_byte, inv_eff);
    sr[sf_swz_off(row_blk, kb, n_cr_tiles)] = s_byte;
    uint8_t* dst = qr + static_cast<size_t>(row_blk) * (K >> 1) + (gc0 >> 1);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float v0 = __bfloat162float(rptr[p << 1]) * inv_eff;
        const float v1 = __bfloat162float(rptr[(p << 1) + 1]) * inv_eff;
        dst[p] = pack_e2m1x2<false>(v0, v1, 0ull, 0u, 0u, 0u);
    }
}

/* Transposed NVFP4 quantizer supporting zero-copy strided source rows (`row_stride_elems = stride * K`).
 * Writes qt[K, M_eff/2] + swizzled st. */
template <bool USE_SR, int GS_ROLE>
__global__ void __launch_bounds__(256) k_sub1x_nvfp4_trans_strided(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ qt,
    uint8_t* __restrict__ st,
    const Sub1xCtrl* __restrict__ ctrl,
    int M_eff,
    int K,
    size_t row_stride_elems,
    int n_ct_tiles,
    uint64_t sr_seed,
    const uint32_t* __restrict__ step_ptr,
    uint32_t salt
) {
    __shared__ float s_tile[64][65];
    const int m0 = blockIdx.x * 64;
    const int k0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const float gs = (GS_ROLE == 0) ? ctrl->gs_w : ((GS_ROLE == 1) ? ctrl->gs_act : ctrl->gs_dy);
    const float inv_gs = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
    const uint32_t step = (USE_SR && step_ptr) ? *step_ptr : 0u;

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = tid + it * 256;
        const int lr = idx >> 6;
        const int lc = idx & 63;
        const int gr = m0 + lr;
        const int gc = k0 + lc;
        s_tile[lr][lc] = (gr < M_eff && gc < K)
            ? __bfloat162float(src[static_cast<size_t>(gr) * row_stride_elems + gc])
            : 0.0f;
    }
    __syncthreads();

    const int lk = tid >> 2;
    const int mb = tid & 3;
    const int gk = k0 + lk;
    const int m_sf = (m0 >> 4) + mb;
    const int gm0 = m0 + (mb << 4);
    if (gk < K && gm0 < M_eff) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            amax = fmaxf(amax, fabsf(s_tile[(mb << 4) + i][lk]));
        }
        uint8_t s_byte = 0u;
        float inv_eff = 0.0f;
        compute_e4m3_scale(amax, inv_gs, s_byte, inv_eff);
        st[sf_swz_off(gk, m_sf, n_ct_tiles)] = s_byte;
        uint8_t* dst = qt + static_cast<size_t>(gk) * (M_eff >> 1) + (gm0 >> 1);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float v0 = s_tile[(mb << 4) + (p << 1)][lk] * inv_eff;
            const float v1 = s_tile[(mb << 4) + (p << 1) + 1][lk] * inv_eff;
            const uint32_t pidx = static_cast<uint32_t>(gk) * static_cast<uint32_t>(M_eff >> 1) + static_cast<uint32_t>((gm0 >> 1) + p);
            dst[p] = pack_e2m1x2<USE_SR>(v0, v1, sr_seed, step, salt, pidx);
        }
    }
}

/* ============================================================================
 * cuBLASLt Plan Cache Lookup & Launcher (Zero std::mutex, Zero malloc)
 * ============================================================================ */

int build_plan(cublasLtHandle_t lt, const PlanKey& key, const void* sa, const void* sb, PlanEntry& out) {
    std::memset(&out, 0, sizeof(out));
    out.valid = 1;
    out.key = key;
    cublasStatus_t st = cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) { out.op_desc = nullptr; return 0; }
    const cublasOperation_t op_a = key.ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = key.tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    if (st == CUBLAS_STATUS_SUCCESS && key.is_nvfp4) {
        const int32_t sm = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        if (st == CUBLAS_STATUS_SUCCESS)
            st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        if (st == CUBLAS_STATUS_SUCCESS && sa && sb) {
            st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
            if (st == CUBLAS_STATUS_SUCCESS)
                st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
        }
    }
    if (st == CUBLAS_STATUS_SUCCESS && key.use_dev_alpha_beta) {
        const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
        st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
    }
    if (st != CUBLAS_STATUS_SUCCESS) return 0;

    const cudaDataType_t ab_t = key.is_nvfp4 ? CUDA_R_4F_E2M1 : CUDA_R_16BF;
    const int64_t ra = key.ta ? key.k_lt : key.m_lt;
    const int64_t ca = key.ta ? key.m_lt : key.k_lt;
    const int64_t rb = key.tb ? key.n_lt : key.k_lt;
    const int64_t cb = key.tb ? key.k_lt : key.n_lt;
    st = cublasLtMatrixLayoutCreate(&out.a_desc, ab_t, ra, ca, ra);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&out.b_desc, ab_t, rb, cb, rb);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&out.c_desc, CUDA_R_16BF, key.m_lt, key.n_lt, key.m_lt);
    if (st != CUBLAS_STATUS_SUCCESS) return 0;

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return 0;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &key.ws_bytes, sizeof(key.ws_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(lt, out.op_desc, out.a_desc, out.b_desc, out.c_desc, out.c_desc, pref, 1, &heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
        out.algo = heur.algo;
        out.supported = 1;
    }
    return 0;
}

int run_lt_nvfp4(
    cudaStream_t stream,
    cublasLtHandle_t lt,
    void* ws,
    size_t ws_bytes,
    int m_lt, int n_lt, int k_lt,
    const void* A, const void* sA,
    const void* B, const void* sB,
    void* C,
    const float* d_alpha,
    const float* d_beta
) {
    int dev = 0;
    cudaGetDevice(&dev);
    const PlanKey key{dev, m_lt, n_lt, k_lt, 1, 1, 0, 1, ws_bytes};
    PlanCache& cache = get_cache();
    PlanEntry local{};
    {
        SpinGuard g(cache.mu);
        int free_i = -1, lru_i = 0;
        uint64_t lru_t = UINT64_MAX;
        PlanEntry* hit = nullptr;
        for (int i = 0; i < kPlanSlots; ++i) {
            if (cache.slots[i].valid && cache.slots[i].key == key) { hit = &cache.slots[i]; break; }
            if (!cache.slots[i].valid && free_i < 0) free_i = i;
            if (cache.slots[i].valid && cache.slots[i].tick < lru_t) { lru_t = cache.slots[i].tick; lru_i = i; }
        }
        if (!hit) {
            const int idx = (free_i >= 0) ? free_i : lru_i;
            destroy_entry(cache.slots[idx]);
            build_plan(lt, key, sA, sB, cache.slots[idx]);
            hit = &cache.slots[idx];
        }
        hit->tick = ++cache.clock_tick;
        if (!hit->supported) return -42;
        local = *hit;
        cublasLtMatmulDescSetAttribute(local.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
        cublasLtMatmulDescSetAttribute(local.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
        const cublasStatus_t st = cublasLtMatmul(
            lt, local.op_desc, d_alpha,
            A, local.a_desc, B, local.b_desc,
            d_beta, C, local.c_desc, C, local.c_desc,
            &local.algo, ws, ws_bytes, stream
        );
        return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (10000 + static_cast<int>(st));
    }
}

int run_lt_bf16_strided(
    cudaStream_t stream,
    cublasLtHandle_t lt,
    void* ws,
    size_t ws_bytes,
    int m_lt, int n_lt, int k_lt,
    int ta, int tb,
    const void* A, int64_t ldA,
    const void* B, int64_t ldB,
    void* C, int64_t ldC,
    float alpha, float beta
) {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_d = nullptr, b_d = nullptr, c_d = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasOperation_t op_a = ta ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(st);
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    const int64_t ra = ta ? k_lt : m_lt;
    const int64_t ca = ta ? m_lt : k_lt;
    const int64_t rb = tb ? n_lt : k_lt;
    const int64_t cb = tb ? k_lt : n_lt;
    cublasLtMatrixLayoutCreate(&a_d, CUDA_R_16BF, ra, ca, ldA);
    cublasLtMatrixLayoutCreate(&b_d, CUDA_R_16BF, rb, cb, ldB);
    cublasLtMatrixLayoutCreate(&c_d, CUDA_R_16BF, m_lt, n_lt, ldC);
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(lt, op, a_d, b_d, c_d, c_d, pref, 1, &heur, &returned);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        st = cublasLtMatmul(lt, op, &alpha, A, a_d, B, b_d, &beta, C, c_d, C, c_d, &heur.algo, ws, ws_bytes, stream);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(c_d);
    cublasLtMatrixLayoutDestroy(b_d);
    cublasLtMatrixLayoutDestroy(a_d);
    cublasLtMatmulDescDestroy(op);
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(st);
}

/* Scratch carver for dense NVFP4 dual + sparse w2t/dw2t buffers (zero runtime cudaMalloc). */
struct Sub1xScratch {
    Sub1xCtrl* ctrl;
    uint8_t* dy_q;
    uint8_t* dy_sf;
    uint8_t* dyt_q;
    uint8_t* dyt_sf;
    uint8_t* wt_q;
    uint8_t* wt_sf;
    uint8_t* xt_q;
    uint8_t* xt_sf;
    __nv_bfloat16* w2t;
    __nv_bfloat16* dw2t;
    __nv_bfloat16* dz_tmp;
};

bool carve_scratch(void* base, size_t bytes, int max_m, int max_n, int max_k, Sub1xScratch& s) {
    if (!base || bytes == 0u) return false;
    uintptr_t p = align_up(reinterpret_cast<uintptr_t>(base), kAlign);
    const uintptr_t end = reinterpret_cast<uintptr_t>(base) + bytes;
    auto take = [&](size_t sz) -> void* {
        sz = align_up(sz, kAlign);
        if (p + sz > end) return nullptr;
        void* r = reinterpret_cast<void*>(p);
        p += sz;
        return r;
    };
    const int n_max = (max_n > max_k) ? max_n : max_k;
    const size_t q_mn = static_cast<size_t>(max_m) * (n_max >> 1);
    const size_t q_nk = static_cast<size_t>(n_max) * (n_max >> 1);
    const size_t q_mk = static_cast<size_t>(max_m) * (n_max >> 1);
    const size_t sf_r = sf_swizzled_bytes_v16(max_m, n_max);
    const size_t sf_t = sf_swizzled_bytes_v16(n_max, max_m);
    const size_t sf_wt = sf_swizzled_bytes_v16(n_max, n_max);
    const size_t sf_xt = sf_swizzled_bytes_v16(n_max, max_m);

    s.ctrl = static_cast<Sub1xCtrl*>(take(sizeof(Sub1xCtrl)));
    s.dy_q = static_cast<uint8_t*>(take(q_mn));
    s.dy_sf = static_cast<uint8_t*>(take(sf_r));
    s.dyt_q = static_cast<uint8_t*>(take(q_mn));
    s.dyt_sf = static_cast<uint8_t*>(take(sf_t));
    s.wt_q = static_cast<uint8_t*>(take(q_nk));
    s.wt_sf = static_cast<uint8_t*>(take(sf_wt));
    s.xt_q = static_cast<uint8_t*>(take(q_mk));
    s.xt_sf = static_cast<uint8_t*>(take(sf_xt));
    s.w2t = static_cast<__nv_bfloat16*>(take(static_cast<size_t>(n_max) * n_max * sizeof(__nv_bfloat16)));
    s.dw2t = static_cast<__nv_bfloat16*>(take(static_cast<size_t>(n_max) * n_max * sizeof(__nv_bfloat16)));
    s.dz_tmp = static_cast<__nv_bfloat16*>(take(static_cast<size_t>(max_m) * n_max * sizeof(__nv_bfloat16)));
    return s.ctrl && s.dy_q && s.dy_sf && s.dyt_q && s.dyt_sf &&
           s.wt_q && s.wt_sf && s.xt_q && s.xt_sf &&
           s.w2t && s.dw2t && s.dz_tmp;
}

int launch_nvfp4_linear_bwd_internal(
    cudaStream_t stream,
    cublasLtHandle_t lt,
    void* lt_ws,
    size_t lt_ws_bytes,
    int M, int N, int K,
    const __nv_bfloat16* dY,
    const __nv_bfloat16* h_relu2_opt,
    const __nv_bfloat16* W,
    const __nv_bfloat16* X,
    float beta_dw,
    __nv_bfloat16* dX,
    __nv_bfloat16* dW,
    Sub1xScratch& sc,
    int dw_stride,
    int use_sr,
    uint64_t sr_seed,
    const uint32_t* step_ptr,
    uint32_t salt
) {
    const bool aligned_nvfp4 = ((M & 31) == 0) && ((N & 31) == 0) && ((K & 31) == 0) &&
                               (M >= 32) && (N >= 32) && (K >= 32);
    if (!aligned_nvfp4) {
        if (dX) {
            int rc = run_lt_bf16_strided(stream, lt, lt_ws, lt_ws_bytes, K, M, N, 0, 0, W, K, dY, N, dX, K, 1.0f, 0.0f);
            if (rc != 0) return rc;
        }
        if (dW) {
            int rc = run_lt_bf16_strided(stream, lt, lt_ws, lt_ws_bytes, K, N, M, 0, 1, X, K, dY, N, dW, K, 1.0f, beta_dw);
            if (rc != 0) return rc;
        }
        return 0;
    }

    const int n_samp = (M >= 64) ? 64 : M;
    const float dy_div = h_relu2_opt ? (1.0f / 128.0f) : (1.0f / 256.0f);
    k_sub1x_reset_ctrl<<<1, 32, 0, stream>>>(sc.ctrl, 1.0f, 1.0f / 64.0f, beta_dw);
    k_sub1x_fast_gscale_dy<<<n_samp, 256, 0, stream>>>(dY, M, N, static_cast<size_t>(N), n_samp, dy_div, sc.ctrl);

    const bool strided_dw = (dw_stride > 1 && dW != nullptr);
    const int m_eff = strided_dw ? (((M + dw_stride - 1) / dw_stride) & ~31) : M;
    const bool use_strided_nvfp4 = strided_dw && (m_eff >= 32) && (N > K);
    const bool use_strided_bf16 = strided_dw && (m_eff >= 32) && (N <= K);
    const float dw_scale = strided_dw ? (static_cast<float>(M) / static_cast<float>(m_eff)) : 1.0f;

    k_sub1x_finalize_ctrl<<<1, 32, 0, stream>>>(sc.ctrl, dw_scale, beta_dw);

    const int n_cr_mn = ceil_div_i(ceil_div_i(N, 16), 4);
    const int n_ct_mn = ceil_div_i(ceil_div_i(M, 16), 4);
    const int n_ct_kn = ceil_div_i(ceil_div_i(N, 16), 4);

    if (!strided_dw || (!use_strided_nvfp4 && !use_strided_bf16)) {
        dim3 g_d(ceil_div_i(M, 64), ceil_div_i(N, 64));
        if (h_relu2_opt) {
            if (use_sr) {
                k_sub1x_nvfp4_dual_64x64<true, true><<<g_d, 256, 0, stream>>>(
                    dY, h_relu2_opt, sc.dy_q, sc.dy_sf, sc.dyt_q, sc.dyt_sf,
                    sc.ctrl, M, N, n_cr_mn, n_ct_mn, sr_seed, step_ptr, salt
                );
            } else {
                k_sub1x_nvfp4_dual_64x64<true, false><<<g_d, 256, 0, stream>>>(
                    dY, h_relu2_opt, sc.dy_q, sc.dy_sf, sc.dyt_q, sc.dyt_sf,
                    sc.ctrl, M, N, n_cr_mn, n_ct_mn, sr_seed, step_ptr, salt
                );
            }
        } else {
            if (use_sr) {
                k_sub1x_nvfp4_dual_64x64<false, true><<<g_d, 256, 0, stream>>>(
                    dY, nullptr, sc.dy_q, sc.dy_sf, sc.dyt_q, sc.dyt_sf,
                    sc.ctrl, M, N, n_cr_mn, n_ct_mn, sr_seed, step_ptr, salt
                );
            } else {
                k_sub1x_nvfp4_dual_64x64<false, false><<<g_d, 256, 0, stream>>>(
                    dY, nullptr, sc.dy_q, sc.dy_sf, sc.dyt_q, sc.dyt_sf,
                    sc.ctrl, M, N, n_cr_mn, n_ct_mn, sr_seed, step_ptr, salt
                );
            }
        }
    } else {
        dim3 g_r(ceil_div_i(M, 64), ceil_div_i(N, 64));
        k_sub1x_nvfp4_row_64x64<<<g_r, 256, 0, stream>>>(
            dY, sc.dy_q, sc.dy_sf, sc.ctrl, M, N, n_cr_mn
        );
    }

    if (dX) {
        dim3 g_w(ceil_div_i(N, 64), ceil_div_i(K, 64));
        k_sub1x_nvfp4_trans_strided<false, 0><<<g_w, 256, 0, stream>>>(
            W, sc.wt_q, sc.wt_sf, sc.ctrl, N, K, static_cast<size_t>(K), n_ct_kn, 0ull, nullptr, 0u
        );
        int rc = run_lt_nvfp4(
            stream, lt, lt_ws, lt_ws_bytes,
            K, M, N,
            sc.wt_q, sc.wt_sf,
            sc.dy_q, sc.dy_sf,
            dX,
            &sc.ctrl->alpha_dx, &sc.ctrl->beta_zero
        );
        if (rc != 0) return rc;
    }

    if (dW) {
        if (use_strided_bf16) {
            /* Zero-copy strided BF16 dW for square/small projections (e.g. wo). */
            return run_lt_bf16_strided(
                stream, lt, lt_ws, lt_ws_bytes,
                K, N, m_eff,
                0, 1,
                X, static_cast<int64_t>(dw_stride) * K,
                dY, static_cast<int64_t>(dw_stride) * N,
                dW, static_cast<int64_t>(K),
                dw_scale, beta_dw
            );
        }
        const float* beta_ptr = (beta_dw != 0.0f) ? &sc.ctrl->beta_dw : &sc.ctrl->beta_zero;
        if (use_strided_nvfp4) {
            const int n_ct_me = ceil_div_i(ceil_div_i(m_eff, 16), 4);
            dim3 g_dy(ceil_div_i(m_eff, 64), ceil_div_i(N, 64));
            dim3 g_x(ceil_div_i(m_eff, 64), ceil_div_i(K, 64));
            if (use_sr) {
                k_sub1x_nvfp4_trans_strided<true, 2><<<g_dy, 256, 0, stream>>>(
                    dY, sc.dyt_q, sc.dyt_sf, sc.ctrl, m_eff, N, static_cast<size_t>(dw_stride) * N, n_ct_me, sr_seed, step_ptr, salt
                );
            } else {
                k_sub1x_nvfp4_trans_strided<false, 2><<<g_dy, 256, 0, stream>>>(
                    dY, sc.dyt_q, sc.dyt_sf, sc.ctrl, m_eff, N, static_cast<size_t>(dw_stride) * N, n_ct_me, 0ull, nullptr, 0u
                );
            }
            k_sub1x_nvfp4_trans_strided<false, 1><<<g_x, 256, 0, stream>>>(
                X, sc.xt_q, sc.xt_sf, sc.ctrl, m_eff, K, static_cast<size_t>(dw_stride) * K, n_ct_me, 0ull, nullptr, 0u
            );
            return run_lt_nvfp4(
                stream, lt, lt_ws, lt_ws_bytes,
                K, N, m_eff,
                sc.xt_q, sc.xt_sf,
                sc.dyt_q, sc.dyt_sf,
                dW,
                &sc.ctrl->alpha_dw, beta_ptr
            );
        }
        dim3 g_x(ceil_div_i(M, 64), ceil_div_i(K, 64));
        k_sub1x_nvfp4_trans_strided<false, 1><<<g_x, 256, 0, stream>>>(
            X, sc.xt_q, sc.xt_sf, sc.ctrl, M, K, static_cast<size_t>(K), n_ct_mn, 0ull, nullptr, 0u
        );
        return run_lt_nvfp4(
            stream, lt, lt_ws, lt_ws_bytes,
            K, N, M,
            sc.xt_q, sc.xt_sf,
            sc.dyt_q, sc.dyt_sf,
            dW,
            &sc.ctrl->alpha_dw, beta_ptr
        );
    }
    return 0;
}

} /* anonymous namespace */

extern "C" void osai_sub1x_plan_cache_clear(void) {
    PlanCache& c = get_cache();
    SpinGuard g(c.mu);
    for (int i = 0; i < kPlanSlots; ++i) destroy_entry(c.slots[i]);
    c.clock_tick = 0;
}

extern "C" size_t osai_sub1x_scratch_bytes(int max_m, int max_n, int max_k) {
    const int n_max = (max_n > max_k) ? max_n : max_k;
    const size_t q_mn = align_up(static_cast<size_t>(max_m) * (n_max >> 1));
    const size_t q_nk = align_up(static_cast<size_t>(n_max) * (n_max >> 1));
    const size_t q_mk = align_up(static_cast<size_t>(max_m) * (n_max >> 1));
    const size_t sf_r = align_up(sf_swizzled_bytes_v16(max_m, n_max));
    const size_t sf_t = align_up(sf_swizzled_bytes_v16(n_max, max_m));
    const size_t sf_wt = align_up(sf_swizzled_bytes_v16(n_max, n_max));
    const size_t sf_xt = align_up(sf_swizzled_bytes_v16(n_max, max_m));
    const size_t wt_b = align_up(static_cast<size_t>(n_max) * n_max * sizeof(__nv_bfloat16));
    const size_t dz_b = align_up(static_cast<size_t>(max_m) * n_max * sizeof(__nv_bfloat16));
    return kAlign + align_up(sizeof(Sub1xCtrl)) + q_mn + sf_r + q_mn + sf_t +
           q_nk + sf_wt + q_mk + sf_xt + 2u * wt_b + dz_b;
}

extern "C" size_t osai_sub1x_layer_state_bytes(int max_m, int f_dim) {
    const int n_fw = ceil_div_i(f_dim, 32);
    const int n_sw = ceil_div_i(max_m, 32);
    const size_t rm = align_up(static_cast<size_t>(max_m) * n_fw * sizeof(uint32_t));
    const size_t cm = align_up(static_cast<size_t>(f_dim) * n_sw * sizeof(uint32_t));
    return kAlign + rm + cm + align_up(sizeof(unsigned long long)) + align_up(sizeof(int32_t));
}

extern "C" int osai_sub1x_relu2_fwd(
    void* stream, const void* z_bf16, void* h_bf16, size_t n_elems
) {
    if (!z_bf16 || !h_bf16 || n_elems == 0u) return 0;
    const int grid = static_cast<int>(((n_elems + 1u) / 2u + 255u) / 256u);
    k_sub1x_relu2_fwd_plain<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(z_bf16),
        static_cast<__nv_bfloat16*>(h_bf16),
        n_elems
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int osai_sub1x_relu2_bwd_from_h(
    void* stream, const void* h_bf16, const void* dh_bf16, void* dz_bf16, size_t n_elems
) {
    if (!h_bf16 || !dh_bf16 || !dz_bf16 || n_elems == 0u) return 0;
    const int grid = static_cast<int>(((n_elems + 1u) / 2u + 255u) / 256u);
    k_sub1x_relu2_bwd_from_h_plain<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(h_bf16),
        static_cast<const __nv_bfloat16*>(dh_bf16),
        static_cast<__nv_bfloat16*>(dz_bf16),
        n_elems
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int osai_sub1x_relu2_fwd_rowmask(
    void* stream,
    const void* z_bf16,
    void* h_bf16,
    uint32_t* row_mask_u32,
    unsigned long long* nnz_out_u64,
    int M,
    int F,
    float alpha_tok
) {
    if (!z_bf16 || !h_bf16 || !row_mask_u32 || M <= 0 || F <= 0 || (F & 31) != 0) return -1;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (nnz_out_u64) {
        cudaError_t ce = cudaMemsetAsync(nnz_out_u64, 0, sizeof(unsigned long long), cs);
        if (ce != cudaSuccess) return static_cast<int>(ce);
    }
    const int n_fw = F >> 5;
    const int grid = ceil_div_i(M, 8);
    if (alpha_tok > 0.0f) {
        k_sub1x_relu2_fwd_rowmask<true><<<grid, 256, 0, cs>>>(
            static_cast<const __nv_bfloat16*>(z_bf16),
            static_cast<__nv_bfloat16*>(h_bf16),
            row_mask_u32, nnz_out_u64, M, F, n_fw, alpha_tok
        );
    } else {
        k_sub1x_relu2_fwd_rowmask<false><<<grid, 256, 0, cs>>>(
            static_cast<const __nv_bfloat16*>(z_bf16),
            static_cast<__nv_bfloat16*>(h_bf16),
            row_mask_u32, nnz_out_u64, M, F, n_fw, 0.0f
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int osai_sub1x_select_mode(
    void* stream,
    const unsigned long long* nnz_u64,
    uint64_t total_elems,
    int is_dense_layer,
    float csr_thr,
    float csc_thr,
    int dense_mode,
    int32_t* mode_i32_out,
    unsigned long long* stats_u64
) {
    if (!mode_i32_out) return -1;
    k_sub1x_select_mode<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        nnz_u64, total_elems, is_dense_layer, csr_thr, csc_thr, dense_mode, mode_i32_out, stats_u64
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int osai_sub1x_family_k_mlp_bwd(
    void* stream,
    void* lt_handle,
    void* lt_ws,
    size_t lt_ws_bytes,
    const void* x_bf16,
    const void* w1_bf16,
    const void* w2_bf16,
    const void* h_bf16,
    const void* dy_bf16,
    uint32_t* row_mask_u32,
    uint32_t* col_mask_u32,
    const int32_t* mode_i32,
    void* dx_bf16,
    void* dw1_bf16,
    void* dw2_bf16,
    void* scratch,
    size_t scratch_bytes,
    int M,
    int D,
    int F,
    float beta_dw,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev,
    int use_sr
) {
    if (!x_bf16 || !w1_bf16 || !w2_bf16 || !h_bf16 || !dy_bf16 || !dx_bf16 || !dw1_bf16 || !dw2_bf16) return -1;
    if (M <= 0 || D <= 0 || F <= 0) return -1;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);
    Sub1xScratch sc{};
    if (!carve_scratch(scratch, scratch_bytes, M, F, D, sc)) return -2;

    /* Note: for GPU-predicated sparse execution (zero host sync, CUDA-Graph-safe),
     * we run predicated CSR and CSC paths only when mode_i32 selects them.
     * Dense fallback runs only if mode_i32 is null or caller uses dense mode.
     * To avoid running dense GEMMs unnecessarily when sparse is selected,
     * callers may pass mode_i32 = nullptr for forced dense, or rely on exact
     * dispatch below (note: cuBLASLt GEMMs cannot be early-returned inside CUDA kernels).
     *
     * Therefore: when mode_i32 != nullptr AND sparse kernels are invoked, we check
     * if D <= 1024 and (M & 31) == 0 and (F & 31) == 0 and (D & 1) == 0.
     * If `mode_i32` selects CSR or CSC on device, CSR/CSC executes; for dense layer
     * fallback (e.g. L0 or non-sparse call), `mode_i32 == nullptr` invokes dense NVFP4-SR! */
    const bool can_sparse = (mode_i32 != nullptr && row_mask_u32 != nullptr && col_mask_u32 != nullptr &&
                             D <= 1024 && (M & 31) == 0 && (F & 31) == 0 && (D & 1) == 0);
    if (can_sparse) {
        const int n_fw = F >> 5;
        const int n_sw = M >> 5;
        const int zero_dw1 = (beta_dw == 0.0f) ? 1 : 0;
        const int g_tr = std::min(ceil_div_i(D, 32) * ceil_div_i(F, 32), 256);
        k_sub1x_zero_sparse_bufs<<<128, 256, 0, cs>>>(
            static_cast<__nv_bfloat16*>(dx_bf16), static_cast<size_t>(M) * D,
            static_cast<__nv_bfloat16*>(dw1_bf16), static_cast<size_t>(F) * D,
            sc.dw2t, static_cast<size_t>(F) * D, zero_dw1, mode_i32
        );
        k_sub1x_transpose_bf16_pred<<<g_tr, 256, 0, cs>>>(
            static_cast<const __nv_bfloat16*>(w2_bf16), sc.w2t, D, F,
            nullptr, OSAI_SUB1X_MODE_CSR, OSAI_SUB1X_MODE_CSC, 0
        );
        const int g_bm = ceil_div_i(n_sw * n_fw, 4);
        k_sub1x_bitmask_transpose_32x32<<<g_bm, 128, 0, cs>>>(
            row_mask_u32, col_mask_u32, n_sw, n_fw, mode_i32
        );
        if (D <= 512) {
            k_sub1x_relu2_csr_bwd<512><<<ceil_div_i(M, 4), 128, 0, cs>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(dy_bf16),
                static_cast<const __nv_bfloat16*>(h_bf16),
                static_cast<const __nv_bfloat16*>(w1_bf16),
                sc.w2t, row_mask_u32,
                static_cast<__nv_bfloat16*>(dx_bf16),
                static_cast<__nv_bfloat16*>(dw1_bf16),
                sc.dw2t, M, D, F, n_fw, mode_i32
            );
            dim3 g_csc(F, ceil_div_i(n_sw, kCscBlockW));
            k_sub1x_relu2_csc_bwd<512, 1><<<g_csc, 32, 0, cs>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(dy_bf16),
                static_cast<const __nv_bfloat16*>(h_bf16),
                static_cast<const __nv_bfloat16*>(w1_bf16),
                sc.w2t, col_mask_u32,
                static_cast<__nv_bfloat16*>(dx_bf16),
                static_cast<__nv_bfloat16*>(dw1_bf16),
                sc.dw2t, M, D, F, n_sw, mode_i32
            );
        } else {
            k_sub1x_relu2_csr_bwd<1024><<<ceil_div_i(M, 4), 128, 0, cs>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(dy_bf16),
                static_cast<const __nv_bfloat16*>(h_bf16),
                static_cast<const __nv_bfloat16*>(w1_bf16),
                sc.w2t, row_mask_u32,
                static_cast<__nv_bfloat16*>(dx_bf16),
                static_cast<__nv_bfloat16*>(dw1_bf16),
                sc.dw2t, M, D, F, n_fw, mode_i32
            );
            dim3 g_csc(F, ceil_div_i(n_sw, kCscBlockW));
            k_sub1x_relu2_csc_bwd<1024, 2><<<g_csc, 64, 0, cs>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(dy_bf16),
                static_cast<const __nv_bfloat16*>(h_bf16),
                static_cast<const __nv_bfloat16*>(w1_bf16),
                sc.w2t, col_mask_u32,
                static_cast<__nv_bfloat16*>(dx_bf16),
                static_cast<__nv_bfloat16*>(dw1_bf16),
                sc.dw2t, M, D, F, n_sw, mode_i32
            );
        }
        k_sub1x_transpose_bf16_pred<<<g_tr, 256, 0, cs>>>(
            sc.dw2t, static_cast<__nv_bfloat16*>(dw2_bf16), F, D,
            nullptr, OSAI_SUB1X_MODE_CSR, OSAI_SUB1X_MODE_CSC, zero_dw1 ? 0 : 1
        );
        return static_cast<int>(cudaGetLastError());
    }

    /* Dense ReLU^2 NVFP4-SR backward: dh,dw2 -> fused 2*sqrt(h)*dh dual quant -> dx,dw1 */
    int rc = launch_nvfp4_linear_bwd_internal(
        cs, lt, lt_ws, lt_ws_bytes, M, D, F,
        static_cast<const __nv_bfloat16*>(dy_bf16), nullptr,
        static_cast<const __nv_bfloat16*>(w2_bf16),
        static_cast<const __nv_bfloat16*>(h_bf16),
        beta_dw, sc.dz_tmp, static_cast<__nv_bfloat16*>(dw2_bf16),
        sc, 1, use_sr, sr_seed, step_counter_dev, 0x31415926u
    );
    if (rc != 0) return rc;
    return launch_nvfp4_linear_bwd_internal(
        cs, lt, lt_ws, lt_ws_bytes, M, F, D,
        sc.dz_tmp, static_cast<const __nv_bfloat16*>(h_bf16),
        static_cast<const __nv_bfloat16*>(w1_bf16),
        static_cast<const __nv_bfloat16*>(x_bf16),
        beta_dw, static_cast<__nv_bfloat16*>(dx_bf16), static_cast<__nv_bfloat16*>(dw1_bf16),
        sc, 1, use_sr, sr_seed ^ 0x9E3779B97F4A7C15ull, step_counter_dev, 0x27182818u
    );
}

extern "C" int osai_sub1x_nvfp4_bwd_pair(
    void* stream,
    void* lt_handle,
    void* lt_ws,
    size_t lt_ws_bytes,
    int M,
    int N,
    int K,
    const void* dY_bf16,
    const void* W_bf16,
    const void* X_bf16,
    float beta_dw,
    void* dX_bf16,
    void* dW_bf16,
    void* scratch,
    size_t scratch_bytes,
    int dw_stride,
    int use_sr,
    uint64_t sr_seed,
    const uint32_t* step_counter_dev
) {
    if (!dY_bf16 || !W_bf16 || !X_bf16) return -1;
    Sub1xScratch sc{};
    if (!carve_scratch(scratch, scratch_bytes, M, N, K, sc)) return -2;
    return launch_nvfp4_linear_bwd_internal(
        static_cast<cudaStream_t>(stream),
        static_cast<cublasLtHandle_t>(lt_handle),
        lt_ws, lt_ws_bytes,
        M, N, K,
        static_cast<const __nv_bfloat16*>(dY_bf16), nullptr,
        static_cast<const __nv_bfloat16*>(W_bf16),
        static_cast<const __nv_bfloat16*>(X_bf16),
        beta_dw,
        static_cast<__nv_bfloat16*>(dX_bf16),
        static_cast<__nv_bfloat16*>(dW_bf16),
        sc, dw_stride, use_sr, sr_seed, step_counter_dev, 0x517CC1B7u
    );
}

extern "C" int osai_sub1x_read_stats(
    void* stream,
    const unsigned long long* stats_u64,
    OsaiSub1xStats* out_stats
) {
    if (!stats_u64 || !out_stats) return -1;
    unsigned long long tmp[6]{};
    cudaError_t ce = cudaMemcpyAsync(tmp, stats_u64, sizeof(tmp), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream));
    if (ce != cudaSuccess) return static_cast<int>(ce);
    ce = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    if (ce != cudaSuccess) return static_cast<int>(ce);
    out_stats->total_calls = tmp[0];
    out_stats->csr_hits = tmp[1];
    out_stats->csc_hits = tmp[2];
    out_stats->dense_hits = tmp[3];
    out_stats->nnz_sum = tmp[4];
    out_stats->elem_sum = tmp[5];
    return 0;
}
