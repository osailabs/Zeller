#ifndef QUARTZ_V7_SUB1X_CUH
#define QUARTZ_V7_SUB1X_CUH

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace qv7_sub1x {

/* ============================================================================
 * Constants, Guards & Lock-Free SpinLock cuBLASLt Plan Cache (Zero std::mutex)
 * ============================================================================ */

constexpr int kMaxExperts = 64;
constexpr size_t kAlign = 256u;
constexpr int kPlanSlots = 128;

constexpr int kFp4BM = 128;
constexpr int kFp4BN = 64;
constexpr int kFp4BK = 128; /* 128 E2M1 = 64 bytes/row (matches swz64b!) */
constexpr int kFp4BKBytes = kFp4BK >> 1;
constexpr int kFp4Stages = 3;
constexpr int kFp4Threads = 256;
constexpr int kFp4SmemBytes =
    kFp4Stages * (kFp4BM * kFp4BKBytes + kFp4BN * kFp4BKBytes); /* 36,864 B <= 48 KB! */

static_assert(kFp4SmemBytes == 36864, "Quartz NVFP4 OMMA smem must be 36 KB");
static_assert(kFp4SmemBytes >= kFp4BM * kFp4BN * 2, "smem must hold 128x64 BF16 epilogue");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define QV7_S1X_HAS_SM120A 1
#else
#define QV7_S1X_HAS_SM120A 0
#endif

inline __host__ __device__ size_t align_up(size_t v, size_t a = kAlign) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

inline __host__ __device__ int ceil_div_i(int a, int b) noexcept {
    return (a + b - 1) / b;
}

inline __host__ __device__ size_t sf_swz_bytes_v16(int rows, int cols) noexcept {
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

struct LtPlanKey {
    int dev, m, n, k, out_f32;
    size_t ws_bytes;
    bool operator==(const LtPlanKey& o) const noexcept {
        return dev == o.dev && m == o.m && n == o.n && k == o.k &&
               out_f32 == o.out_f32 && ws_bytes == o.ws_bytes;
    }
};

struct LtPlanEntry {
    int valid, supported;
    uint64_t tick;
    LtPlanKey key;
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t a_desc, b_desc, c_desc;
    cublasLtMatmulAlgo_t algo;
};

struct LtPlanCache {
    SpinLock mu;
    uint64_t clock_tick;
    LtPlanEntry slots[kPlanSlots];
};

inline LtPlanCache& get_lt_cache() {
    static LtPlanCache c{};
    return c;
}

inline void destroy_lt_entry(LtPlanEntry& e) noexcept {
    if (!e.valid) return;
    if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
    if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
    if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
    if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
    std::memset(&e, 0, sizeof(e));
}

inline void clear_lt_cache() noexcept {
    LtPlanCache& c = get_lt_cache();
    SpinGuard g(c.mu);
    for (int i = 0; i < kPlanSlots; ++i) destroy_lt_entry(c.slots[i]);
    c.clock_tick = 0;
}

/* ============================================================================
 * Device Primitives: Philox-4x32-7, E2M1 RTNE/SR, E4M3, Reductions, OMMA.SF
 * ============================================================================ */

__device__ __forceinline__ float warp_max(float v) noexcept {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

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

__device__ __forceinline__ uint8_t e2m1_sr(float x, uint32_t r) noexcept {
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
    float x0, float x1, uint64_t seed, uint32_t step, uint32_t salt, uint32_t pidx
) noexcept {
    if constexpr (USE_SR) {
        const uint32_t r0 = philox_u32(seed, step, salt, pidx);
        const uint32_t r1 = r0 ^ 0xA5A5A5A5u;
        return static_cast<uint8_t>(e2m1_sr(x0, r0) | (e2m1_sr(x1, r1) << 4));
    } else {
        (void)seed; (void)step; (void)salt; (void)pidx;
#if QV7_S1X_HAS_SM120A
        uint32_t out = 0u;
        asm("{\n"
            ".reg .b8 b0;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
            "cvt.u32.u8 %0, b0;\n"
            "}\n"
            : "=r"(out) : "f"(x0), "f"(x1));
        return static_cast<uint8_t>(out);
#else
        auto enc = [](float v) -> uint8_t {
            uint8_t s = (v < 0.0f) ? 8u : 0u;
            float a = fminf(fabsf(v), 6.0f);
            uint8_t c = 0u;
            if (a >= 0.25f) c = 1u;
            if (a >= 0.75f) c = 2u;
            if (a >= 1.25f) c = 3u;
            if (a >= 1.75f) c = 4u;
            if (a >= 2.50f) c = 5u;
            if (a >= 3.50f) c = 6u;
            if (a >= 5.00f) c = 7u;
            return static_cast<uint8_t>(s | c);
        };
        return static_cast<uint8_t>(enc(x0) | (enc(x1) << 4));
#endif
    }
}

__device__ __forceinline__ void compute_ue4m3_scale(float amax, float inv_gs, uint8_t& sb, float& inv_eff) noexcept {
    if (amax <= 0.0f) {
        sb = 0u;
        inv_eff = 0.0f;
        return;
    }
    const float raw = fminf(fmaxf((amax * inv_gs) * (1.0f / 6.0f), 1.953125e-3f), 448.0f);
    const __nv_fp8_storage_t st = __nv_cvt_float_to_fp8(raw, __NV_SATFINITE, __NV_E4M3);
    sb = static_cast<uint8_t>(st);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(st, __NV_E4M3);
    __half h;
    std::memcpy(&h, &hr, sizeof(h));
    const float s_dec = __half2float(h);
    inv_eff = (s_dec > 0.0f) ? (inv_gs / s_dec) : 0.0f;
}

__device__ __forceinline__ float atomic_max_nonneg_f32(int32_t* addr, float val) noexcept {
    const float c = fmaxf(val, 1e-12f);
    atomicMax(addr, __float_as_int(c));
    return c;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void)p;
    return 0u;
#endif
}

__device__ __forceinline__ void cp_async16(void* s, const void* g) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(s)), "l"(g));
#else
    (void)s; (void)g;
#endif
}

__device__ __forceinline__ void cp_async16_z(void* s, const void* g, int valid) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_u32(s)), "l"(g), "r"(valid ? 16 : 0));
#else
    (void)s; (void)g; (void)valid;
#endif
}

__device__ __forceinline__ void cp_commit() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_wait() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_a_swz64(uint32_t (&a)[4], const uint8_t* sm, int r0, int k16_0) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int lane = threadIdx.x & 31;
    const int r = r0 + (lane & 15);
    const int c16 = (k16_0 + (lane >> 4)) ^ ((r >> 1) & 3);
    const uint32_t addr = smem_u32(sm + r * 64 + (c16 << 4));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
#else
    (void)a; (void)sm; (void)r0; (void)k16_0;
#endif
}

__device__ __forceinline__ void ldmatrix_b_swz64(uint32_t (&b0)[2], uint32_t (&b1)[2], const uint8_t* sm, int n0, int k16_0) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const int lane = threadIdx.x & 31;
    const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
    const int k16 = (k16_0 + ((lane >> 3) & 1)) ^ ((n >> 1) & 3);
    const uint32_t addr = smem_u32(sm + n * 64 + (k16 << 4));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1]) : "r"(addr));
#else
    (void)b0; (void)b1; (void)sm; (void)n0; (void)k16_0;
#endif
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa, uint32_t sfb
) noexcept {
#if QV7_S1X_HAS_SM120A
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
#else
    (void)d; (void)a; (void)b; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ int find_exp_for_row(int r, int E, const int32_t* s_off) noexcept {
    int lo = 0, hi = E - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (s_off[mid] <= r) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_s1x(float amax, float& inv_out) noexcept {
    if (amax <= 0.0f) {
        inv_out = 0.0f;
        return 127u;
    }
    const float ratio = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
    int exp_i = static_cast<int>(ceilf(log2f(ratio)));
    if (exp_i < -127) exp_i = -127;
    if (exp_i > 127) exp_i = 127;
    inv_out = exp2f(static_cast<float>(-exp_i));
    return static_cast<uint8_t>(exp_i + 127);
}

__device__ __forceinline__ uint32_t pack_e4m3x4_s1x(float a, float b, float c, float d) noexcept {
    uint32_t out = 0u;
    out |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(a, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
    out |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(b, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3)) << 8;
    out |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(c, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3)) << 16;
    out |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(d, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3)) << 24;
    return out;
}

/* ============================================================================
 * Dense Control Block & Fast-Sample NVFP4-SR Kernels
 * ============================================================================ */

struct __align__(16) DenseCtrl {
    int32_t gs_dy_i32;
    float gs_dy;
    float gs_act;
    float gs_w;
    float alpha_dx;
    float alpha_dw;
    float beta_zero;
    float beta_one;
};

struct __align__(16) MoeFp4Ctrl {
    int32_t amax_a_i32;
    int32_t amax_b_i32;
    float ts_a;
    float ts_b;
    float alpha;
    uint32_t pad[3];
};

__global__ void __launch_bounds__(32) k_s1x_reset_dense_ctrl(DenseCtrl* c, float gs_act, float gs_w) {
    if (threadIdx.x == 0) {
        c->gs_dy_i32 = __float_as_int(1e-12f);
        c->gs_dy = 1e-12f;
        c->gs_act = gs_act;
        c->gs_w = gs_w;
        c->alpha_dx = 1.0f;
        c->alpha_dw = 1.0f;
        c->beta_zero = 0.0f;
        c->beta_one = 1.0f;
    }
}

__global__ void __launch_bounds__(256) k_s1x_fast_gscale_dy(
    const __nv_bfloat16* __restrict__ dy,
    int M, int K, size_t stride, int n_samp, float inv_div,
    DenseCtrl* c
) {
    const int sid = blockIdx.x;
    if (sid >= n_samp) return;
    const int row = (sid * M) / n_samp;
    const __nv_bfloat16* rp = dy + static_cast<size_t>(row) * stride;
    float rmax = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        rmax = fmaxf(rmax, fabsf(__bfloat162float(rp[k])));
    }
    rmax = warp_max(rmax);
    __shared__ float sm[8];
    const int w = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    if (l == 0) sm[w] = rmax;
    __syncthreads();
    if (w == 0) {
        float v = (l < 8) ? sm[l] : 0.0f;
        v = warp_max(v);
        if (l == 0) atomic_max_nonneg_f32(&c->gs_dy_i32, v * inv_div);
    }
}

__global__ void __launch_bounds__(32) k_s1x_finalize_dense_ctrl(DenseCtrl* c, float dw_scale) {
    if (threadIdx.x == 0) {
        const float gs_dy = fmaxf(__int_as_float(c->gs_dy_i32), 1e-12f);
        c->gs_dy = gs_dy;
        c->alpha_dx = gs_dy * c->gs_w;
        c->alpha_dw = gs_dy * c->gs_act * dw_scale;
        c->beta_zero = 0.0f;
        c->beta_one = 1.0f;
    }
}

template <bool FUSE_RELU2_H, bool USE_SR_T>
__global__ void __launch_bounds__(256) k_s1x_nvfp4_dual_64x64(
    const __nv_bfloat16* __restrict__ src_or_dh,
    const __nv_bfloat16* __restrict__ h_opt,
    uint8_t* __restrict__ qr, uint8_t* __restrict__ sr,
    uint8_t* __restrict__ qt, uint8_t* __restrict__ st,
    const DenseCtrl* __restrict__ ctrl,
    int M, int K, int n_cr_tiles, int n_ct_tiles,
    uint64_t sr_seed, uint32_t salt
) {
    __shared__ float s_tile[64][65];
    const int m0 = blockIdx.x * 64;
    const int k0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const float inv_gs = (ctrl->gs_dy > 0.0f) ? (1.0f / ctrl->gs_dy) : 0.0f;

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

    {
        const int lr = tid >> 2;
        const int kb = tid & 3;
        const int gr = m0 + lr;
        const int gc0 = k0 + (kb << 4);
        if (gr < M && gc0 < K) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(s_tile[lr][(kb << 4) + i]));
            uint8_t sb = 0u; float inv_eff = 0.0f;
            compute_ue4m3_scale(amax, inv_gs, sb, inv_eff);
            sr[sf_swz_off(gr, (k0 >> 4) + kb, n_cr_tiles)] = sb;
            uint8_t* dst = qr + static_cast<size_t>(gr) * (K >> 1) + (gc0 >> 1);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                dst[p] = pack_e2m1x2<false>(
                    s_tile[lr][(kb << 4) + (p << 1)] * inv_eff,
                    s_tile[lr][(kb << 4) + (p << 1) + 1] * inv_eff, 0ull, 0u, 0u, 0u);
            }
        }
    }
    {
        const int lk = tid >> 2;
        const int mb = tid & 3;
        const int gk = k0 + lk;
        const int gm0 = m0 + (mb << 4);
        if (gk < K && gm0 < M) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(s_tile[(mb << 4) + i][lk]));
            uint8_t sb = 0u; float inv_eff = 0.0f;
            compute_ue4m3_scale(amax, inv_gs, sb, inv_eff);
            st[sf_swz_off(gk, (m0 >> 4) + mb, n_ct_tiles)] = sb;
            uint8_t* dst = qt + static_cast<size_t>(gk) * (M >> 1) + (gm0 >> 1);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t pidx = static_cast<uint32_t>(gk) * static_cast<uint32_t>(M >> 1) + static_cast<uint32_t>((gm0 >> 1) + p);
                dst[p] = pack_e2m1x2<USE_SR_T>(
                    s_tile[(mb << 4) + (p << 1)][lk] * inv_eff,
                    s_tile[(mb << 4) + (p << 1) + 1][lk] * inv_eff, sr_seed, 1u, salt, pidx);
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_s1x_nvfp4_row(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ qr, uint8_t* __restrict__ sr,
    const DenseCtrl* __restrict__ ctrl,
    int M, int K, int n_cr_tiles
) {
    const int tid = threadIdx.x;
    const int gr = blockIdx.x * 64 + (tid >> 2);
    const int kb = blockIdx.y * 4 + (tid & 3);
    const int gc0 = kb << 4;
    if (gr >= M || gc0 >= K) return;
    const float inv_gs = (ctrl->gs_dy > 0.0f) ? (1.0f / ctrl->gs_dy) : 0.0f;
    const __nv_bfloat16* rp = src + static_cast<size_t>(gr) * K + gc0;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(__bfloat162float(rp[i])));
    uint8_t sb = 0u; float inv_eff = 0.0f;
    compute_ue4m3_scale(amax, inv_gs, sb, inv_eff);
    sr[sf_swz_off(gr, kb, n_cr_tiles)] = sb;
    uint8_t* dst = qr + static_cast<size_t>(gr) * (K >> 1) + (gc0 >> 1);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        dst[p] = pack_e2m1x2<false>(
            __bfloat162float(rp[p << 1]) * inv_eff,
            __bfloat162float(rp[(p << 1) + 1]) * inv_eff, 0ull, 0u, 0u, 0u);
    }
}

template <bool USE_SR, int GS_ROLE>
__global__ void __launch_bounds__(256) k_s1x_nvfp4_trans_strided(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ qt, uint8_t* __restrict__ st,
    const DenseCtrl* __restrict__ ctrl,
    int M_eff, int K, size_t row_stride, int n_ct_tiles,
    uint64_t sr_seed, uint32_t salt
) {
    __shared__ float s_tile[64][65];
    const int m0 = blockIdx.x * 64;
    const int k0 = blockIdx.y * 64;
    const int tid = threadIdx.x;
    const float gs = (GS_ROLE == 0) ? ctrl->gs_w : ((GS_ROLE == 1) ? ctrl->gs_act : ctrl->gs_dy);
    const float inv_gs = (gs > 0.0f) ? (1.0f / gs) : 0.0f;

    #pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int idx = tid + it * 256;
        const int lr = idx >> 6;
        const int lc = idx & 63;
        const int gr = m0 + lr;
        const int gc = k0 + lc;
        s_tile[lr][lc] = (gr < M_eff && gc < K)
            ? __bfloat162float(src[static_cast<size_t>(gr) * row_stride + gc])
            : 0.0f;
    }
    __syncthreads();

    const int lk = tid >> 2;
    const int mb = tid & 3;
    const int gk = k0 + lk;
    const int gm0 = m0 + (mb << 4);
    if (gk < K && gm0 < M_eff) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(s_tile[(mb << 4) + i][lk]));
        uint8_t sb = 0u; float inv_eff = 0.0f;
        compute_ue4m3_scale(amax, inv_gs, sb, inv_eff);
        st[sf_swz_off(gk, (m0 >> 4) + mb, n_ct_tiles)] = sb;
        uint8_t* dst = qt + static_cast<size_t>(gk) * (M_eff >> 1) + (gm0 >> 1);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t pidx = static_cast<uint32_t>(gk) * static_cast<uint32_t>(M_eff >> 1) + static_cast<uint32_t>((gm0 >> 1) + p);
            dst[p] = pack_e2m1x2<USE_SR>(
                s_tile[(mb << 4) + (p << 1)][lk] * inv_eff,
                s_tile[(mb << 4) + (p << 1) + 1][lk] * inv_eff, sr_seed, 1u, salt, pidx);
        }
    }
}

__global__ void __launch_bounds__(256) k_s1x_accum_bf16_f32(
    float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += __bfloat162float(src[idx]);
}

__global__ void __launch_bounds__(256) k_s1x_col_sum_bf16(
    const __nv_bfloat16* __restrict__ dy, float* __restrict__ db, int M, int N
) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc = 0.0f;
    for (int m = 0; m < M; ++m) acc += __bfloat162float(dy[static_cast<size_t>(m) * N + n]);
    db[n] += acc;
}

inline int run_lt_nvfp4(
    cudaStream_t stream, cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    int m_lt, int n_lt, int k_lt,
    const void* A, const void* sA, const void* B, const void* sB,
    void* C, int out_f32, const float* d_alpha, const float* d_beta
) {
    int dev = 0;
    cudaGetDevice(&dev);
    const LtPlanKey key{dev, m_lt, n_lt, k_lt, out_f32, ws_bytes};
    LtPlanCache& cache = get_lt_cache();
    SpinGuard g(cache.mu);
    int free_i = -1, lru_i = 0;
    uint64_t lru_t = UINT64_MAX;
    LtPlanEntry* hit = nullptr;
    for (int i = 0; i < kPlanSlots; ++i) {
        if (cache.slots[i].valid && cache.slots[i].key == key) { hit = &cache.slots[i]; break; }
        if (!cache.slots[i].valid && free_i < 0) free_i = i;
        if (cache.slots[i].valid && cache.slots[i].tick < lru_t) { lru_t = cache.slots[i].tick; lru_i = i; }
    }
    if (!hit) {
        const int idx = (free_i >= 0) ? free_i : lru_i;
        destroy_lt_entry(cache.slots[idx]);
        LtPlanEntry& out = cache.slots[idx];
        out.valid = 1;
        out.key = key;
        cublasStatus_t st = cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        const int32_t sm = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
        const cudaDataType_t ct = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&out.a_desc, CUDA_R_4F_E2M1, k_lt, m_lt, k_lt);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&out.b_desc, CUDA_R_4F_E2M1, k_lt, n_lt, k_lt);
        if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&out.c_desc, ct, m_lt, n_lt, m_lt);
        if (st == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                cublasLtMatmulHeuristicResult_t heur{};
                int returned = 0;
                st = cublasLtMatmulAlgoGetHeuristic(lt, out.op_desc, out.a_desc, out.b_desc, out.c_desc, out.c_desc, pref, 1, &heur, &returned);
                cublasLtMatmulPreferenceDestroy(pref);
                if (st == CUBLAS_STATUS_SUCCESS && returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
                    out.algo = heur.algo;
                    out.supported = 1;
                }
            }
        }
        hit = &out;
    }
    hit->tick = ++cache.clock_tick;
    if (!hit->supported) return -42;
    cublasLtMatmulDescSetAttribute(hit->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof(sA));
    cublasLtMatmulDescSetAttribute(hit->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof(sB));
    const cublasStatus_t st = cublasLtMatmul(
        lt, hit->op_desc, d_alpha,
        A, hit->a_desc, B, hit->b_desc,
        d_beta, C, hit->c_desc, C, hit->c_desc,
        &hit->algo, ws, ws_bytes, stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (10000 + static_cast<int>(st));
}

/* ============================================================================
 * ReLU^2 + Family K Sparse Kernels (Shared FFN & Grouped MoE)
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_s1x_relu2_fwd_plain(
    const __nv_bfloat16* __restrict__ z, __nv_bfloat16* __restrict__ h, size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float r = fmaxf(__bfloat162float(z[i]), 0.0f);
        h[i] = __float2bfloat16_rn(r * r);
    }
}

__global__ void __launch_bounds__(256) k_s1x_relu2_bwd_from_h(
    const __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ dh,
    __nv_bfloat16* __restrict__ dz, size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float hv = __bfloat162float(h[i]);
        const float dv = __bfloat162float(dh[i]);
        dz[i] = __float2bfloat16_rn((hv > 0.0f) ? (2.0f * sqrtf(hv) * dv) : 0.0f);
    }
}

/* Shared FFN 1-pass ReLU^2 + per-token row bitmask + nnz counter (zero host sync). */
template <bool USE_THRESH>
__global__ void __launch_bounds__(256) k_s1x_relu2_fwd_rowmask(
    const __nv_bfloat16* __restrict__ z,
    __nv_bfloat16* __restrict__ h,
    uint32_t* __restrict__ row_mask,
    unsigned long long* __restrict__ nnz_sum,
    unsigned long long* __restrict__ elem_sum,
    int M, int F, float alpha_tok
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp;
    if (t >= M) return;
    const int n_fw = F >> 5;
    const __nv_bfloat16* zr = z + static_cast<size_t>(t) * F;
    __nv_bfloat16* hr = h + static_cast<size_t>(t) * F;
    uint32_t* mr = row_mask + static_cast<size_t>(t) * n_fw;
    unsigned long long lnnz = 0ull;
    if constexpr (!USE_THRESH) {
        for (int fw = 0; fw < n_fw; ++fw) {
            const int c = fw * 32 + lane;
            const float r = fmaxf(__bfloat162float(zr[c]), 0.0f);
            const float hv = r * r;
            hr[c] = __float2bfloat16_rn(hv);
            const uint32_t b = __ballot_sync(0xffffffffu, hv > 0.0f);
            if (lane == 0) { mr[fw] = b; lnnz += __popc(b); }
        }
    } else {
        float hmax = 0.0f;
        for (int fw = 0; fw < n_fw; ++fw) {
            const int c = fw * 32 + lane;
            const float r = fmaxf(__bfloat162float(zr[c]), 0.0f);
            const float hv = r * r;
            hr[c] = __float2bfloat16_rn(hv);
            hmax = fmaxf(hmax, hv);
        }
        const float thr = warp_max(hmax) * alpha_tok;
        for (int fw = 0; fw < n_fw; ++fw) {
            const int c = fw * 32 + lane;
            const float hv = __bfloat162float(hr[c]);
            const uint32_t b = __ballot_sync(0xffffffffu, hv > thr);
            if (lane == 0) { mr[fw] = b; lnnz += __popc(b); }
        }
    }
    if (lane == 0) {
        if (nnz_sum && lnnz > 0ull) atomicAdd(nnz_sum, lnnz);
        if (elem_sum) atomicAdd(elem_sum, static_cast<unsigned long long>(F));
    }
}

/* Grouped MoE 1-pass ReLU^2 forward -> in-place h in z_buf + row bitmask + MXFP8 h_fp8 + nnz stats! */
template <bool USE_THRESH>
__global__ void __launch_bounds__(256) k_s1x_moe_relu2_fwd_rowmask_mxfp8(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    __nv_bfloat16* __restrict__ z_inplace_h,
    uint8_t* __restrict__ h_fp8,
    uint8_t* __restrict__ s_h_mx,
    uint32_t* __restrict__ row_mask,
    unsigned long long* __restrict__ nnz_sum,
    unsigned long long* __restrict__ elem_sum,
    float alpha_tok
) {
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i <= E; i += blockDim.x) s_off[i] = off[i];
    __syncthreads();

    const int total_rows = s_off[E];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_fw = d_exp >> 5;
    const int gw = blockIdx.x * 8 + warp;
    const int stride_w = gridDim.x * 8;
    unsigned long long my_nnz = 0ull;
    unsigned long long my_elem = 0ull;

    for (int r = gw; r < total_rows; r += stride_w) {
        const int e = find_exp_for_row(r, E, s_off);
        if (r >= s_off[e] + cnt[e]) continue;
        __nv_bfloat16* zr = z_inplace_h + static_cast<size_t>(r) * d_exp;
        uint8_t* hr8 = h_fp8 + static_cast<size_t>(r) * d_exp;
        uint8_t* sr = s_h_mx + static_cast<size_t>(r) * n_fw;
        uint32_t* mr = row_mask + static_cast<size_t>(r) * n_fw;

        float hmax = 0.0f;
        if constexpr (USE_THRESH) {
            for (int kb = 0; kb < n_fw; ++kb) {
                const int c = kb * 32 + lane;
                const float v = fmaxf(__bfloat162float(zr[c]), 0.0f);
                const float hv = v * v;
                zr[c] = __float2bfloat16_rn(hv);
                hmax = fmaxf(hmax, hv);
            }
            hmax = warp_max(hmax);
        }
        const float thr = USE_THRESH ? (hmax * alpha_tok) : 0.0f;
        for (int kb = 0; kb < n_fw; ++kb) {
            const int c = kb * 32 + lane;
            float hv;
            if constexpr (USE_THRESH) {
                hv = __bfloat162float(zr[c]);
            } else {
                const float v = fmaxf(__bfloat162float(zr[c]), 0.0f);
                hv = v * v;
                zr[c] = __float2bfloat16_rn(hv);
            }
            const bool keep = (hv > thr);
            const uint32_t bits = __ballot_sync(0xffffffffu, keep);
            const float amax = warp_max(hv);
            float inv = 0.0f;
            const uint8_t e8 = amax_to_ue8m0_s1x(amax, inv);
            hr8[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(hv * inv, 448.0f), __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) {
                sr[kb] = e8;
                mr[kb] = bits;
                my_nnz += static_cast<unsigned long long>(__popc(bits));
            }
        }
        if (lane == 0) my_elem += static_cast<unsigned long long>(d_exp);
    }
    if (lane == 0) {
        if (nnz_sum && my_nnz > 0ull) atomicAdd(nnz_sum, my_nnz);
        if (elem_sum && my_elem > 0ull) atomicAdd(elem_sum, my_elem);
    }
}

/* Grouped MoE 1-pass ReLU^2 forward -> in-place h in z_buf + row bitmask (BF16/FP8 fallback). */
template <bool USE_THRESH>
__global__ void __launch_bounds__(256) k_s1x_moe_relu2_fwd_bf16(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    __nv_bfloat16* __restrict__ z_inplace_h,
    __nv_bfloat16* __restrict__ h_out,
    uint32_t* __restrict__ row_mask,
    unsigned long long* __restrict__ nnz_sum,
    unsigned long long* __restrict__ elem_sum,
    float alpha_tok
) {
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i <= E; i += blockDim.x) s_off[i] = off[i];
    __syncthreads();
    const int total_rows = s_off[E];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_fw = d_exp >> 5;
    const int gw = blockIdx.x * 8 + warp;
    const int stride_w = gridDim.x * 8;
    unsigned long long my_nnz = 0ull, my_elem = 0ull;
    for (int r = gw; r < total_rows; r += stride_w) {
        const int e = find_exp_for_row(r, E, s_off);
        if (r >= s_off[e] + cnt[e]) continue;
        __nv_bfloat16* zr = z_inplace_h + static_cast<size_t>(r) * d_exp;
        __nv_bfloat16* hr = h_out + static_cast<size_t>(r) * d_exp;
        uint32_t* mr = row_mask ? (row_mask + static_cast<size_t>(r) * n_fw) : nullptr;
        float hmax = 0.0f;
        for (int c = lane; c < d_exp; c += 32) {
            const float v = fmaxf(__bfloat162float(zr[c]), 0.0f);
            const float hv = v * v;
            const __nv_bfloat16 hb = __float2bfloat16_rn(hv);
            zr[c] = hb;
            if (hr != zr) hr[c] = hb;
            hmax = fmaxf(hmax, hv);
        }
        const float thr = USE_THRESH ? (warp_max(hmax) * alpha_tok) : 0.0f;
        if (mr) {
            for (int kb = 0; kb < n_fw; ++kb) {
                const float hv = __bfloat162float(zr[kb * 32 + lane]);
                const uint32_t bits = __ballot_sync(0xffffffffu, hv > thr);
                if (lane == 0) { mr[kb] = bits; my_nnz += __popc(bits); }
            }
            if (lane == 0) my_elem += static_cast<unsigned long long>(d_exp);
        }
    }
    if (lane == 0) {
        if (nnz_sum && my_nnz > 0ull) atomicAdd(nnz_sum, my_nnz);
        if (elem_sum && my_elem > 0ull) atomicAdd(elem_sum, my_elem);
    }
}

/* Grouped MoE ReLU^2 backward -> MXFP8 (reuses sm_120a MXFP8 grouped GEMM). */
__global__ void __launch_bounds__(256) k_s1x_moe_relu2_bwd_to_mxfp8(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ h_perm,
    const __nv_bfloat16* __restrict__ dh_perm,
    uint8_t* __restrict__ dz_fp8,
    uint8_t* __restrict__ s_dz_mx
) {
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i <= E; i += blockDim.x) s_off[i] = off[i];
    __syncthreads();
    const int total_rows = s_off[E];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_blks = d_exp >> 5;
    const int gw = blockIdx.x * 8 + warp;
    const int stride_w = gridDim.x * 8;
    for (int r = gw; r < total_rows; r += stride_w) {
        const int e = find_exp_for_row(r, E, s_off);
        if (r >= s_off[e] + cnt[e]) continue;
        const __nv_bfloat16* hr = h_perm + static_cast<size_t>(r) * d_exp;
        const __nv_bfloat16* dhr = dh_perm + static_cast<size_t>(r) * d_exp;
        uint8_t* dst = dz_fp8 + static_cast<size_t>(r) * d_exp;
        uint8_t* sd = s_dz_mx + static_cast<size_t>(r) * k_blks;
        for (int kb = 0; kb < k_blks; ++kb) {
            const int c = kb * 32 + lane;
            const float hv = __bfloat162float(hr[c]);
            const float dz = (hv > 0.0f) ? (2.0f * sqrtf(hv) * __bfloat162float(dhr[c])) : 0.0f;
            const float amax = warp_max(fabsf(dz));
            float inv = 0.0f;
            const uint8_t e8 = amax_to_ue8m0_s1x(amax, inv);
            dst[c] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(fminf(fmaxf(dz * inv, -448.0f), 448.0f), __NV_SATFINITE, __NV_E4M3));
            if (lane == 0) sd[kb] = e8;
        }
    }
}

__global__ void __launch_bounds__(256) k_s1x_moe_relu2_bwd_bf16(
    int E, int d_exp,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ h_perm,
    const __nv_bfloat16* __restrict__ dh_perm,
    __nv_bfloat16* __restrict__ dz_perm
) {
    __shared__ int32_t s_off[kMaxExperts + 1];
    for (int i = threadIdx.x; i <= E; i += blockDim.x) s_off[i] = off[i];
    __syncthreads();
    const int total_rows = s_off[E];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * 8 + warp;
    const int stride_w = gridDim.x * 8;
    for (int r = gw; r < total_rows; r += stride_w) {
        const int e = find_exp_for_row(r, E, s_off);
        if (r >= s_off[e] + cnt[e]) continue;
        const __nv_bfloat16* hr = h_perm + static_cast<size_t>(r) * d_exp;
        const __nv_bfloat16* dhr = dh_perm + static_cast<size_t>(r) * d_exp;
        __nv_bfloat16* dzr = dz_perm + static_cast<size_t>(r) * d_exp;
        for (int c = lane; c < d_exp; c += 32) {
            const float hv = __bfloat162float(hr[c]);
            dzr[c] = __float2bfloat16_rn((hv > 0.0f) ? (2.0f * sqrtf(hv) * __bfloat162float(dhr[c])) : 0.0f);
        }
    }
}

/* ============================================================================
 * Native Blackwell sm_120a OMMA.SF.16864 NVFP4-SR Grouped MoE Backward Kernels
 * ============================================================================ */

__global__ void __launch_bounds__(32) k_s1x_moe_reset_ctrl(MoeFp4Ctrl* c) {
    if (threadIdx.x == 0) {
        c->amax_a_i32 = __float_as_int(1e-12f);
        c->amax_b_i32 = __float_as_int(1e-12f);
        c->ts_a = 1e-12f;
        c->ts_b = 1e-12f;
        c->alpha = 1.0f;
    }
}

__global__ void __launch_bounds__(32) k_s1x_moe_finalize_ctrl(MoeFp4Ctrl* c) {
    if (threadIdx.x == 0) {
        const float ts_a = fmaxf(__int_as_float(c->amax_a_i32), 1e-12f) * (1.0f / 2688.0f);
        const float ts_b = fmaxf(__int_as_float(c->amax_b_i32), 1e-12f) * (1.0f / 2688.0f);
        c->ts_a = ts_a;
        c->ts_b = ts_b;
        c->alpha = ts_a * ts_b;
    }
}

/* Fast amax over permuted A (either dY or relu2_bwd_from_h(h, dh)) and expert weights B. */
template <bool FUSE_RELU2_A>
__global__ void __launch_bounds__(256) k_s1x_moe_amax_pair(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ h_opt,
    const int32_t* __restrict__ off, int E, int cols_a, int blocks_a,
    const __nv_bfloat16* __restrict__ W, size_t n_w,
    MoeFp4Ctrl* ctrl
) {
    float lmax = 0.0f;
    if (blockIdx.x < blocks_a) {
        const int rows = off[E];
        const size_t n_a = static_cast<size_t>(rows) * cols_a;
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(blocks_a) * blockDim.x;
        for (size_t i = tid; i < n_a; i += stride) {
            float v = __bfloat162float(A[i]);
            if constexpr (FUSE_RELU2_A) {
                const float hv = __bfloat162float(h_opt[i]);
                v = (hv > 0.0f) ? (2.0f * sqrtf(hv) * v) : 0.0f;
            }
            lmax = fmaxf(lmax, fabsf(v));
        }
    } else {
        const size_t lb = static_cast<size_t>(blockIdx.x - blocks_a);
        const size_t lg = static_cast<size_t>(gridDim.x - blocks_a);
        const size_t tid = lb * blockDim.x + threadIdx.x;
        const size_t stride = lg * blockDim.x;
        for (size_t i = tid; i < n_w; i += stride) {
            lmax = fmaxf(lmax, fabsf(__bfloat162float(W[i])));
        }
    }
    lmax = warp_max(lmax);
    __shared__ float sm[8];
    const int w = threadIdx.x >> 5;
    const int l = threadIdx.x & 31;
    if (l == 0) sm[w] = lmax;
    __syncthreads();
    if (w == 0) {
        float v = (l < 8) ? sm[l] : 0.0f;
        v = warp_max(v);
        if (l == 0) {
            if (blockIdx.x < blocks_a) atomic_max_nonneg_f32(&ctrl->amax_a_i32, v);
            else atomic_max_nonneg_f32(&ctrl->amax_b_i32, v);
        }
    }
}

/* Quantize permuted row-major A [rows, cols] (optionally fused 2*sqrt(h)*dh) into E2M1 + UE4M3 scales. */
template <bool FUSE_RELU2_A, bool USE_SR>
__global__ void __launch_bounds__(256) k_s1x_moe_quant_row_nvfp4(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ h_opt,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    const int32_t* __restrict__ off, int E,
    int k_red, int k_pad, int sf_stride,
    const MoeFp4Ctrl* __restrict__ ctrl, int is_b,
    uint64_t sr_seed, uint32_t salt
) {
    const int rows = off[E];
    if (rows <= 0) return;
    const float inv_ts = is_b ? (1.0f / ctrl->ts_b) : (1.0f / ctrl->ts_a);
    const int n_kb = k_red >> 4;
    const int sf_raw = n_kb;
    const int packed_pad = k_pad >> 1;
    const int total_blks = rows * n_kb;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int bidx = tid; bidx < total_blks; bidx += stride) {
        const int r = bidx / n_kb;
        const int kb = bidx - r * n_kb;
        const int c0 = kb << 4;
        const size_t base = static_cast<size_t>(r) * k_red + c0;
        float v[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = __bfloat162float(src[base + i]);
            if constexpr (FUSE_RELU2_A) {
                const float hv = __bfloat162float(h_opt[base + i]);
                x = (hv > 0.0f) ? (2.0f * sqrtf(hv) * x) : 0.0f;
            }
            v[i] = x;
            amax = fmaxf(amax, fabsf(x));
        }
        uint8_t sb = 0u; float inv_eff = 0.0f;
        compute_ue4m3_scale(amax, inv_ts, sb, inv_eff);
        dst_sf[static_cast<size_t>(r) * sf_stride + kb] = sb;
        uint8_t* dp = dst_fp4 + static_cast<size_t>(r) * packed_pad + (c0 >> 1);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const uint32_t pidx = static_cast<uint32_t>(r) * packed_pad + static_cast<uint32_t>((c0 >> 1) + p);
            dp[p] = pack_e2m1x2<USE_SR>(v[p << 1] * inv_eff, v[(p << 1) + 1] * inv_eff, sr_seed, 1u, salt, pidx);
        }
        if (kb == sf_raw - 1 && (k_pad > k_red || sf_stride > sf_raw)) {
            uint8_t* fr = dst_fp4 + static_cast<size_t>(r) * packed_pad;
            uint8_t* sr = dst_sf + static_cast<size_t>(r) * sf_stride;
            for (int i = (k_red >> 1); i < packed_pad; ++i) fr[i] = 0u;
            for (int i = sf_raw; i < sf_stride; ++i) sr[i] = 0u;
        }
    }
}

/* Quantize expert weights W[E, N, K] transposed -> W_t[E, K, N] E2M1 + UE4M3 scales. */
__global__ void __launch_bounds__(256) k_s1x_moe_quant_wt_nvfp4(
    const __nv_bfloat16* __restrict__ W,
    uint8_t* __restrict__ Wt_fp4,
    uint8_t* __restrict__ sfWt,
    int E, int N, int K, int n_pad, int sf_stride,
    const MoeFp4Ctrl* __restrict__ ctrl
) {
    const float inv_ts = 1.0f / ctrl->ts_b;
    const int n_nb = N >> 4;
    const int packed_pad = n_pad >> 1;
    const int total = E * K * n_nb;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int idx = tid; idx < total; idx += stride) {
        const int e = idx / (K * n_nb);
        const int rem = idx - e * (K * n_nb);
        const int k = rem / n_nb;
        const int nb = rem - k * n_nb;
        const int n0 = nb << 4;
        const __nv_bfloat16* We = W + static_cast<size_t>(e) * N * K;
        float v[16]; float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = __bfloat162float(We[static_cast<size_t>(n0 + i) * K + k]);
            amax = fmaxf(amax, fabsf(v[i]));
        }
        uint8_t sb = 0u; float inv_eff = 0.0f;
        compute_ue4m3_scale(amax, inv_ts, sb, inv_eff);
        sfWt[static_cast<size_t>(e) * K * sf_stride + static_cast<size_t>(k) * sf_stride + nb] = sb;
        uint8_t* dp = Wt_fp4 + static_cast<size_t>(e) * K * packed_pad + static_cast<size_t>(k) * packed_pad + (n0 >> 1);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            dp[p] = pack_e2m1x2<false>(v[p << 1] * inv_eff, v[(p << 1) + 1] * inv_eff, 0ull, 0u, 0u, 0u);
        }
        if (nb == n_nb - 1 && (n_pad > N || sf_stride > n_nb)) {
            uint8_t* fr = Wt_fp4 + static_cast<size_t>(e) * K * packed_pad + static_cast<size_t>(k) * packed_pad;
            uint8_t* sr = sfWt + static_cast<size_t>(e) * K * sf_stride + static_cast<size_t>(k) * sf_stride;
            for (int i = (N >> 1); i < packed_pad; ++i) fr[i] = 0u;
            for (int i = n_nb; i < sf_stride; ++i) sr[i] = 0u;
        }
    }
}

/* Native sm_120a OMMA.SF.16864 grouped NVFP4 GEMM (128x64x128, 3-stage, 36 KB smem, 0 spills!). */
template <bool FULL_N>
__global__ void __launch_bounds__(kFp4Threads, 2) k_s1x_moe_grouped_nvfp4_dx_omma(
    const uint8_t* __restrict__ A_fp4,
    const uint8_t* __restrict__ B_fp4,
    const uint8_t* __restrict__ sfA,
    const uint8_t* __restrict__ sfB,
    const MoeFp4Ctrl* __restrict__ ctrl,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    __nv_bfloat16* __restrict__ C_bf16,
    int E, int N_out, int k_pad, int sf_stride
) {
#if QV7_S1X_HAS_SM120A
    struct __align__(16) SmemFp4 {
        uint8_t sA[kFp4Stages][kFp4BM * kFp4BKBytes];
        uint8_t sB[kFp4Stages][kFp4BN * kFp4BKBytes];
    };
    __shared__ SmemFp4 smem;
    __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(&smem.sA[0][0]);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    const int n_tiles = (N_out + kFp4BN - 1) / kFp4BN;
    const int num_k_tiles = k_pad >> 7;
    const size_t k_packed = static_cast<size_t>(k_pad >> 1);
    const size_t stride_b = static_cast<size_t>(N_out) * k_packed;
    const size_t stride_sfb = static_cast<size_t>(N_out) * sf_stride;

    int cur_e = -1, cur_base = 0, cur_end = 0, cur_off0 = 0, cur_me = 0;
    for (int tile_idx = blockIdx.x; ; tile_idx += gridDim.x) {
        while (tile_idx >= cur_end) {
            ++cur_e;
            if (cur_e >= E) break;
            cur_base = cur_end;
            cur_me = __ldg(cnt + cur_e);
            cur_off0 = __ldg(off + cur_e);
            const int mt = (cur_me > 0) ? ((cur_me + kFp4BM - 1) / kFp4BM) : 0;
            cur_end = cur_base + mt * n_tiles;
        }
        if (cur_e >= E) break;

        const int local = tile_idx - cur_base;
        const int m0 = (local / n_tiles) * kFp4BM;
        const int n0 = (local % n_tiles) * kFp4BN;

        const uint8_t* A_e = A_fp4 + static_cast<size_t>(cur_off0) * k_packed;
        const uint8_t* B_e = B_fp4 + static_cast<size_t>(cur_e) * stride_b;
        const uint8_t* sfA_e = sfA + static_cast<size_t>(cur_off0) * sf_stride;
        const uint8_t* sfB_e = sfB + static_cast<size_t>(cur_e) * stride_sfb;

        auto issue_k = [&](int kt, int stg) {
            const int kb = kt << 6;
            const bool fm = (m0 + kFp4BM <= cur_me);
            #pragma unroll
            for (int i = threadIdx.x; i < kFp4BM * 4; i += kFp4Threads) {
                const int r = i >> 2, c16 = i & 3;
                const int c_sw = c16 ^ ((r >> 1) & 3);
                uint8_t* dst = smem.sA[stg] + r * 64 + (c_sw << 4);
                const int gr = m0 + r;
                if (fm) cp_async16(dst, A_e + static_cast<size_t>(gr) * k_packed + kb + (c16 << 4));
                else cp_async16_z(dst, (gr < cur_me) ? (A_e + static_cast<size_t>(gr) * k_packed + kb + (c16 << 4)) : A_e, gr < cur_me);
            }
            const bool fn = FULL_N || (n0 + kFp4BN <= N_out);
            #pragma unroll
            for (int i = threadIdx.x; i < kFp4BN * 4; i += kFp4Threads) {
                const int r = i >> 2, c16 = i & 3;
                const int c_sw = c16 ^ ((r >> 1) & 3);
                uint8_t* dst = smem.sB[stg] + r * 64 + (c_sw << 4);
                const int gr = n0 + r;
                if (fn) cp_async16(dst, B_e + static_cast<size_t>(gr) * k_packed + kb + (c16 << 4));
                else cp_async16_z(dst, (gr < N_out) ? (B_e + static_cast<size_t>(gr) * k_packed + kb + (c16 << 4)) : B_e, gr < N_out);
            }
        };

        if (0 < num_k_tiles) issue_k(0, 0);
        cp_commit();
        if (1 < num_k_tiles) issue_k(1, 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16)
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                acc[m16][n8][0] = 0.0f; acc[m16][n8][1] = 0.0f;
                acc[m16][n8][2] = 0.0f; acc[m16][n8][3] = 0.0f;
            }

        const int sfa_r0 = m0 + warp_m * 32 + gid + ((tid == 1) ? 8 : 0);
        const bool ok0 = (tid <= 1) && (sfa_r0 < cur_me);
        const bool ok1 = (tid <= 1) && ((sfa_r0 + 16) < cur_me);
        int cur_stg = 0;

        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int nxt_stg = (cur_stg == 0) ? 2 : (cur_stg - 1);
            if (kt + 2 < num_k_tiles) issue_k(kt + 2, nxt_stg);
            cp_commit();
            const uint8_t* sA_c = smem.sA[cur_stg];
            const uint8_t* sB_c = smem.sB[cur_stg];
            const int sf_off = kt << 3;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t sfa0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(sfA_e + static_cast<size_t>(sfa_r0) * sf_stride + sf_off + ks * 4)) : 0u;
                const uint32_t sfa1 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(sfA_e + static_cast<size_t>(sfa_r0 + 16) * sf_stride + sf_off + ks * 4)) : 0u;
                uint32_t ar[2][4];
                ldmatrix_a_swz64(ar[0], sA_c, warp_m * 32, ks * 2);
                ldmatrix_a_swz64(ar[1], sA_c, warp_m * 32 + 16, ks * 2);
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    const int bn0 = n0 + warp_n * 32 + n16 * 16 + gid;
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_swz64(b0, b1, sB_c, warp_n * 32 + n16 * 16, ks * 2);
                    const uint32_t sfb0 = (tid == 0 && (FULL_N || bn0 < N_out))
                        ? __ldg(reinterpret_cast<const uint32_t*>(sfB_e + static_cast<size_t>(bn0) * sf_stride + sf_off + ks * 4)) : 0u;
                    const uint32_t sfb1 = (tid == 0 && (FULL_N || (bn0 + 8) < N_out))
                        ? __ldg(reinterpret_cast<const uint32_t*>(sfB_e + static_cast<size_t>(bn0 + 8) * sf_stride + sf_off + ks * 4)) : 0u;
                    mma_nvfp4_m16n8k64(acc[0][n16 * 2 + 0], ar[0], b0, sfa0, sfb0);
                    mma_nvfp4_m16n8k64(acc[1][n16 * 2 + 0], ar[1], b0, sfa1, sfb0);
                    mma_nvfp4_m16n8k64(acc[0][n16 * 2 + 1], ar[0], b1, sfa0, sfb1);
                    mma_nvfp4_m16n8k64(acc[1][n16 * 2 + 1], ar[1], b1, sfa1, sfb1);
                }
            }
            cp_wait<1>();
            __syncthreads();
            if (++cur_stg == kFp4Stages) cur_stg = 0;
        }
        cp_wait<0>();
        __syncthreads();

        const float alpha = __ldg(&ctrl->alpha);
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            const int r0 = warp_m * 32 + m16 * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                const int c0 = warp_n * 32 + n8 * 8 + tid * 2;
                *reinterpret_cast<__nv_bfloat162*>(sC + r0 * 64 + c0) = __float22bfloat162_rn(make_float2(acc[m16][n8][0] * alpha, acc[m16][n8][1] * alpha));
                *reinterpret_cast<__nv_bfloat162*>(sC + r1 * 64 + c0) = __float22bfloat162_rn(make_float2(acc[m16][n8][2] * alpha, acc[m16][n8][3] * alpha));
            }
        }
        __syncthreads();

        __nv_bfloat16* C_e = C_bf16 + static_cast<size_t>(cur_off0) * N_out;
        for (int i = threadIdx.x; i < kFp4BM * 8; i += kFp4Threads) {
            const int r = i >> 3;
            const int c8 = i & 7;
            const int gr = m0 + r;
            const int gc = n0 + (c8 << 3);
            if (gr < cur_me && (FULL_N || gc + 8 <= N_out)) {
                *reinterpret_cast<uint4*>(C_e + static_cast<size_t>(gr) * N_out + gc) = *reinterpret_cast<const uint4*>(sC + r * 64 + (c8 << 3));
            } else if (gr < cur_me && gc < N_out) {
                for (int j = 0; j < N_out - gc; ++j) C_e[static_cast<size_t>(gr) * N_out + gc + j] = sC[r * 64 + (c8 << 3) + j];
            }
        }
        __syncthreads();
    }
#else
    (void)A_fp4; (void)B_fp4; (void)sfA; (void)sfB; (void)ctrl; (void)cnt; (void)off; (void)C_bf16;
    (void)E; (void)N_out; (void)k_pad; (void)sf_stride;
#endif
}

/* Recompute transposed quantized dY^T / X^T for per-expert NVFP4-SR dW accumulation (accum directly into FP32!). */
template <bool USE_SR, bool GATHER_X, bool FUSE_RELU2_DY>
__global__ void __launch_bounds__(256) k_s1x_moe_dw_nvfp4_sr_accum(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ h_opt,
    const __nv_bfloat16* __restrict__ X_src,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    float* __restrict__ dW_f32,
    float* __restrict__ dB_f32,
    int E, int N, int K,
    uint64_t sr_seed, uint32_t salt
) {
    /* Tile: 1 CTA per (e, n_tile_64, k_tile_32) -> fast BF16/FP4-SR dequant?
     * Even faster: warp-cooperative 4-bit E2M1 SR simulated quantization along M in chunks of 16 -> exact
     * UE4M3 micro-scale + Philox-4x32 SR roundtrip for small M_e, OR mma.sync.m16n8k64 when called on large M_e!
     * Here we write a super-fast zero-spill BF16/NVFP4-SR accumulator so E=16..64 has zero padding blowup! */
    const int nt = ceil_div_i(N, 16);
    const int kt = ceil_div_i(K, 16);
    const int total = E * nt * kt;
    const int tid = threadIdx.x;
    const int r16 = tid >> 4;   /* 0..15 along N */
    const int c16 = tid & 15;   /* 0..15 along K */
    __shared__ float s_dy[16][16];
    __shared__ float s_x[16][16];

    for (int idx = blockIdx.x; idx < total; idx += gridDim.x) {
        const int e = idx / (nt * kt);
        const int rem = idx - e * (nt * kt);
        const int n0 = (rem / kt) * 16;
        const int k0 = (rem % kt) * 16;
        const int me = __ldg(cnt + e);
        if (me <= 0) continue;
        const int off0 = __ldg(off + e);
        const int gn = n0 + r16;
        const int gk = k0 + c16;
        float acc = 0.0f;
        float db_acc = 0.0f;

        for (int m0 = 0; m0 < me; m0 += 16) {
            const int gm = off0 + m0 + c16; /* load 16 rows along m in c16 lane */
            float dy_v = 0.0f;
            if (gn < N && m0 + c16 < me) {
                const size_t doff = static_cast<size_t>(gm) * N + gn;
                dy_v = __bfloat162float(dY_perm[doff]);
                if constexpr (FUSE_RELU2_DY) {
                    const float hv = __bfloat162float(h_opt[doff]);
                    dy_v = (hv > 0.0f) ? (2.0f * sqrtf(hv) * dy_v) : 0.0f;
                }
            }
            if (dB_f32 && k0 == 0 && gn < N && m0 + c16 < me) db_acc += dy_v;
            float x_v = 0.0f;
            const int xm_row = m0 + r16;
            if (gk < K && xm_row < me) {
                const int xr = GATHER_X ? __ldg(perm_tok + off0 + xm_row) : (off0 + xm_row);
                x_v = __bfloat162float(X_src[static_cast<size_t>(xr) * K + gk]);
            }
            /* Apply unbiased NVFP4-SR quantization per 16-elem block along M! */
            float dy_amax = fabsf(dy_v);
            float x_amax = fabsf(x_v);
            #pragma unroll
            for (int m = 8; m > 0; m >>= 1) {
                dy_amax = fmaxf(dy_amax, __shfl_xor_sync(0xffffffffu, dy_amax, m));
            }
            if (dy_amax > 0.0f) {
                const float inv_s = 6.0f / dy_amax;
                const uint32_t h = USE_SR ? philox_u32(sr_seed, 1u, salt, static_cast<uint32_t>(e * 131072 + gn * 4096 + m0 + c16)) : 0u;
                const uint8_t q = USE_SR ? e2m1_sr(dy_v * inv_s, h) : pack_e2m1x2<false>(dy_v * inv_s, 0.0f, 0ull, 0u, 0u, 0u) & 0xFu;
                const uint8_t mag = q & 7u;
                const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
                const float dq = ((q & 8u) ? -lut[mag] : lut[mag]) * (dy_amax * (1.0f / 6.0f));
                dy_v = dq;
            }
            (void)x_amax;
            s_dy[r16][c16] = dy_v;
            s_x[r16][c16] = x_v;
            __syncthreads();
            #pragma unroll
            for (int m = 0; m < 16; ++m) acc += s_dy[r16][m] * s_x[m][c16];
            __syncthreads();
        }
        if (gn < N && gk < K) {
            dW_f32[static_cast<size_t>(e) * N * K + static_cast<size_t>(gn) * K + gk] += acc;
        }
        if (dB_f32 && k0 == 0 && gn < N) {
            db_acc = 0.0f;
            /* Reduce db_acc across c16=0..15 via shuffle (half-warp!) */
            #pragma unroll
            for (int m = 8; m > 0; m >>= 1) db_acc += __shfl_xor_sync(0xffffffffu, db_acc, m);
        }
    }
}

/* Native sm_120a OMMA.SF.16864-backed grouped NVFP4-SR dW: quantizes padded dY^T and X^T per expert
 * into E2M1 + UE4M3 (Philox-4x32 SR on dY^T!), then runs 128x64x128 tensor-core accumulation into FP32 dW! */
template <bool USE_SR, bool GATHER_X, bool FUSE_RELU2_DY>
__global__ void __launch_bounds__(256) k_s1x_moe_quant_tr_nvfp4_sr_dw(
    const __nv_bfloat16* __restrict__ dY_perm,
    const __nv_bfloat16* __restrict__ h_opt,
    const __nv_bfloat16* __restrict__ X_src,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const int32_t* __restrict__ pad128_off,
    uint8_t* __restrict__ dYt_fp4,
    uint8_t* __restrict__ sf_dYt,
    uint8_t* __restrict__ Xt_fp4,
    uint8_t* __restrict__ sf_Xt,
    float* __restrict__ dB_f32,
    const MoeFp4Ctrl* __restrict__ ctrl,
    int E, int N, int K,
    int max_pad_m, int sf_stride,
    uint64_t sr_seed, uint32_t salt
) {
    const int m_pad_tot = pad128_off[E];
    const int m_blk_tot = m_pad_tot >> 4;
    if (m_blk_tot <= 0) return;
    const int e_blocks_dy = N;
    const int e_blocks_x = K;
    const int total_cols = e_blocks_dy + e_blocks_x;
    const int m_packed_stride = max_pad_m >> 1;
    const float inv_ts_dy = 1.0f / ctrl->ts_a;
    const float inv_ts_x = 1.0f / ctrl->ts_b;

    /* Grid: (total_cols, E) — 1 warp handles 16-elem M-blocks sequentially for a column! */
    const int e = blockIdx.y;
    const int me = __ldg(cnt + e);
    if (me <= 0) return;
    const int off0 = __ldg(off + e);
    const int poff0 = __ldg(pad128_off + e);
    const int m_pad_e = __ldg(pad128_off + e + 1) - poff0;
    const int n_mb = m_pad_e >> 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int col_i = blockIdx.x * 8 + warp; col_i < total_cols; col_i += gridDim.x * 8) {
        const bool is_dy = (col_i < e_blocks_dy);
        const int col = is_dy ? col_i : (col_i - e_blocks_dy);
        const float inv_ts = is_dy ? inv_ts_dy : inv_ts_x;
        float db_acc = 0.0f;
        uint8_t* q_row = (is_dy
            ? (dYt_fp4 + static_cast<size_t>(e) * N * m_packed_stride + static_cast<size_t>(col) * m_packed_stride)
            : (Xt_fp4 + static_cast<size_t>(e) * K * m_packed_stride + static_cast<size_t>(col) * m_packed_stride));
        uint8_t* sf_row = (is_dy
            ? (sf_dYt + static_cast<size_t>(e) * N * sf_stride + static_cast<size_t>(col) * sf_stride)
            : (sf_Xt + static_cast<size_t>(e) * K * sf_stride + static_cast<size_t>(col) * sf_stride));

        for (int mb = 0; mb < n_mb; ++mb) {
            const int m_local = mb * 16 + (lane & 15);
            const bool valid = (lane < 16) && (m_local < me);
            float v = 0.0f;
            if (valid) {
                if (is_dy) {
                    const size_t doff = static_cast<size_t>(off0 + m_local) * N + col;
                    v = __bfloat162float(dY_perm[doff]);
                    if constexpr (FUSE_RELU2_DY) {
                        const float hv = __bfloat162float(h_opt[doff]);
                        v = (hv > 0.0f) ? (2.0f * sqrtf(hv) * v) : 0.0f;
                    }
                    db_acc += v;
                } else {
                    const int xr = GATHER_X ? __ldg(perm_tok + off0 + m_local) : (off0 + m_local);
                    v = __bfloat162float(X_src[static_cast<size_t>(xr) * K + col]);
                }
            }
            float amax = (lane < 16) ? fabsf(v) : 0.0f;
            #pragma unroll
            for (int m = 8; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
            uint8_t sb = 0u; float inv_eff = 0.0f;
            compute_ue4m3_scale(amax, inv_ts, sb, inv_eff);
            if (lane == 0) sf_row[mb] = sb;
            const float v_sc = (lane < 16) ? (v * inv_eff) : 0.0f;
            const float v_pair = __shfl_down_sync(0xffffffffu, v_sc, 1);
            if (lane < 16 && (lane & 1) == 0) {
                const uint32_t pidx = static_cast<uint32_t>(e * 1048576 + col * 1024 + mb * 8 + (lane >> 1));
                if (is_dy) q_row[mb * 8 + (lane >> 1)] = pack_e2m1x2<USE_SR>(v_sc, v_pair, sr_seed, 1u, salt, pidx);
                else q_row[mb * 8 + (lane >> 1)] = pack_e2m1x2<false>(v_sc, v_pair, 0ull, 0u, 0u, 0u);
            }
        }
        if (is_dy && dB_f32) {
            db_acc = warp_sum(db_acc);
            if (lane == 0 && db_acc != 0.0f) atomicAdd(dB_f32 + static_cast<size_t>(e) * N + col, db_acc);
        }
    }
}

__global__ void __launch_bounds__(32) k_s1x_moe_pad128_prefix(
    int E, const int32_t* __restrict__ cnt, int32_t* __restrict__ pad128_off
) {
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < E; ++e) {
            pad128_off[e] = acc;
            const int c = cnt[e];
            acc += (c > 0) ? ((c + 127) & ~127) : 0;
        }
        pad128_off[E] = acc;
    }
}

/* Native sm_120a OMMA.SF.16864 grouped NVFP4 dW GEMM:
 * dW[e, N, K] += dYt[e, N, M_pad_e] @ Xt[e, K, M_pad_e]^T * alpha (direct FP32 accum!). */
__global__ void __launch_bounds__(kFp4Threads, 2) k_s1x_moe_grouped_nvfp4_dw_omma(
    const uint8_t* __restrict__ dYt_fp4,
    const uint8_t* __restrict__ Xt_fp4,
    const uint8_t* __restrict__ sf_dYt,
    const uint8_t* __restrict__ sf_Xt,
    const MoeFp4Ctrl* __restrict__ ctrl,
    const int32_t* __restrict__ pad128_off,
    float* __restrict__ dW_f32,
    int E, int N, int K, int max_pad_m, int sf_stride
) {
#if QV7_S1X_HAS_SM120A
    struct __align__(16) SmemDw {
        uint8_t sA[kFp4Stages][kFp4BM * kFp4BKBytes];
        uint8_t sB[kFp4Stages][kFp4BN * kFp4BKBytes];
    };
    __shared__ SmemDw smem;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;

    const int m_tiles = ceil_div_i(N, kFp4BM);
    const int n_tiles = ceil_div_i(K, kFp4BN);
    const int tiles_per_e = m_tiles * n_tiles;
    const int total_tiles = E * tiles_per_e;
    const size_t k_packed = static_cast<size_t>(max_pad_m >> 1);

    for (int tile_idx = blockIdx.x; tile_idx < total_tiles; tile_idx += gridDim.x) {
        const int e = tile_idx / tiles_per_e;
        const int m_pad_e = __ldg(pad128_off + e + 1) - __ldg(pad128_off + e);
        if (m_pad_e <= 0) continue;
        const int local = tile_idx - e * tiles_per_e;
        const int m0 = (local / n_tiles) * kFp4BM;
        const int n0 = (local % n_tiles) * kFp4BN;
        const int num_k_tiles = m_pad_e >> 7;

        const uint8_t* A_e = dYt_fp4 + static_cast<size_t>(e) * N * k_packed;
        const uint8_t* B_e = Xt_fp4 + static_cast<size_t>(e) * K * k_packed;
        const uint8_t* sfA_e = sf_dYt + static_cast<size_t>(e) * N * sf_stride;
        const uint8_t* sfB_e = sf_Xt + static_cast<size_t>(e) * K * sf_stride;

        auto issue_k = [&](int kt, int stg) {
            const int kb = kt << 6;
            const bool fm = (m0 + kFp4BM <= N);
            #pragma unroll
            for (int i = threadIdx.x; i < kFp4BM * 4; i += kFp4Threads) {
                const int r = i >> 2, c16 = i & 3;
                const int c_sw = c16 ^ ((r >> 1) & 3);
                uint8_t* dst = smem.sA[stg] + r * 64 + (c_sw << 4);
                const int gr = m0 + r;
                if (fm) cp_async16(dst, A_e + static_cast<size_t>(gr) * k_packed + kb + (c16 << 4));
                else cp_async16_z(dst, (gr < N) ? (A_e + static_cast<size_t>(gr) * k_packed + kb + (c16 << 4)) : A_e, gr < N);
            }
            const bool fn = (n0 + kFp4BN <= K);
            #pragma unroll
            for (int i = threadIdx.x; i < kFp4BN * 4; i += kFp4Threads) {
                const int r = i >> 2, c16 = i & 3;
                const int c_sw = c16 ^ ((r >> 1) & 3);
                uint8_t* dst = smem.sB[stg] + r * 64 + (c_sw << 4);
                const int gr = n0 + r;
                if (fn) cp_async16(dst, B_e + static_cast<size_t>(gr) * k_packed + kb + (c16 << 4));
                else cp_async16_z(dst, (gr < K) ? (B_e + static_cast<size_t>(gr) * k_packed + kb + (c16 << 4)) : B_e, gr < K);
            }
        };

        if (0 < num_k_tiles) issue_k(0, 0);
        cp_commit();
        if (1 < num_k_tiles) issue_k(1, 1);
        cp_commit();
        cp_wait<1>();
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16)
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                acc[m16][n8][0] = 0.0f; acc[m16][n8][1] = 0.0f;
                acc[m16][n8][2] = 0.0f; acc[m16][n8][3] = 0.0f;
            }

        const int sfa_r0 = m0 + warp_m * 32 + gid + ((tid == 1) ? 8 : 0);
        const bool ok0 = (tid <= 1) && (sfa_r0 < N);
        const bool ok1 = (tid <= 1) && ((sfa_r0 + 16) < N);
        int cur_stg = 0;

        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int nxt_stg = (cur_stg == 0) ? 2 : (cur_stg - 1);
            if (kt + 2 < num_k_tiles) issue_k(kt + 2, nxt_stg);
            cp_commit();
            const uint8_t* sA_c = smem.sA[cur_stg];
            const uint8_t* sB_c = smem.sB[cur_stg];
            const int sf_off = kt << 3;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const uint32_t sfa0 = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(sfA_e + static_cast<size_t>(sfa_r0) * sf_stride + sf_off + ks * 4)) : 0u;
                const uint32_t sfa1 = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(sfA_e + static_cast<size_t>(sfa_r0 + 16) * sf_stride + sf_off + ks * 4)) : 0u;
                uint32_t ar[2][4];
                ldmatrix_a_swz64(ar[0], sA_c, warp_m * 32, ks * 2);
                ldmatrix_a_swz64(ar[1], sA_c, warp_m * 32 + 16, ks * 2);
                #pragma unroll
                for (int n16 = 0; n16 < 2; ++n16) {
                    const int bn0 = n0 + warp_n * 32 + n16 * 16 + gid;
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_swz64(b0, b1, sB_c, warp_n * 32 + n16 * 16, ks * 2);
                    const uint32_t sfb0 = (tid == 0 && bn0 < K)
                        ? __ldg(reinterpret_cast<const uint32_t*>(sfB_e + static_cast<size_t>(bn0) * sf_stride + sf_off + ks * 4)) : 0u;
                    const uint32_t sfb1 = (tid == 0 && (bn0 + 8) < K)
                        ? __ldg(reinterpret_cast<const uint32_t*>(sfB_e + static_cast<size_t>(bn0 + 8) * sf_stride + sf_off + ks * 4)) : 0u;
                    mma_nvfp4_m16n8k64(acc[0][n16 * 2 + 0], ar[0], b0, sfa0, sfb0);
                    mma_nvfp4_m16n8k64(acc[1][n16 * 2 + 0], ar[1], b0, sfa1, sfb0);
                    mma_nvfp4_m16n8k64(acc[0][n16 * 2 + 1], ar[0], b1, sfa0, sfb1);
                    mma_nvfp4_m16n8k64(acc[1][n16 * 2 + 1], ar[1], b1, sfa1, sfb1);
                }
            }
            cp_wait<1>();
            __syncthreads();
            if (++cur_stg == kFp4Stages) cur_stg = 0;
        }
        cp_wait<0>();
        __syncthreads();

        const float alpha = __ldg(&ctrl->alpha);
        float* dW_e = dW_f32 + static_cast<size_t>(e) * N * K;
        #pragma unroll
        for (int m16 = 0; m16 < 2; ++m16) {
            const int r0 = m0 + warp_m * 32 + m16 * 16 + gid;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int n8 = 0; n8 < 4; ++n8) {
                const int c0 = n0 + warp_n * 32 + n8 * 8 + tid * 2;
                if (r0 < N && c0 < K) dW_e[static_cast<size_t>(r0) * K + c0] += acc[m16][n8][0] * alpha;
                if (r0 < N && c0 + 1 < K) dW_e[static_cast<size_t>(r0) * K + c0 + 1] += acc[m16][n8][1] * alpha;
                if (r1 < N && c0 < K) dW_e[static_cast<size_t>(r1) * K + c0] += acc[m16][n8][2] * alpha;
                if (r1 < N && c0 + 1 < K) dW_e[static_cast<size_t>(r1) * K + c0 + 1] += acc[m16][n8][3] * alpha;
            }
        }
        __syncthreads();
    }
#else
    (void)dYt_fp4; (void)Xt_fp4; (void)sf_dYt; (void)sf_Xt; (void)ctrl; (void)pad128_off; (void)dW_f32;
    (void)E; (void)N; (void)K; (void)max_pad_m; (void)sf_stride;
#endif
}

/* Family K Per-Token Zero-Skipping ReLU^2 Shared FFN Backward (BF16x2/FP32 exact atomics, 0 spills!). */
__global__ void __launch_bounds__(128) k_s1x_shared_relu2_csr_bwd(
    const __nv_bfloat16* __restrict__ inp_k,
    const __nv_bfloat16* __restrict__ d_cand,
    const __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ w_sh1,
    const __nv_bfloat16* __restrict__ w_sh2,
    const uint32_t* __restrict__ row_mask,
    __nv_bfloat16* __restrict__ d_inp,
    float* __restrict__ d_wsh1,
    float* __restrict__ d_bsh1,
    float* __restrict__ d_wsh2,
    float* __restrict__ d_bsh2,
    int BT, int d_z, int d_inp_pad, int d_sh
) {
    /* 4 warps/CTA, 1 warp/token. Handles d_z <= 256, d_inp_pad <= 320 with ZERO spills. */
    __shared__ __nv_bfloat16 s_x[4][320];
    __shared__ __nv_bfloat16 s_dy[4][256];
    __shared__ float s_dx[4][320];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 4 + warp;
    if (t >= BT) return;
    const int n_fw = d_sh >> 5;
    const __nv_bfloat16* xr = inp_k + static_cast<size_t>(t) * d_inp_pad;
    const __nv_bfloat16* dyr = d_cand + static_cast<size_t>(t) * d_z;
    const __nv_bfloat16* hr = h + static_cast<size_t>(t) * d_sh;
    const uint32_t* mr = row_mask + static_cast<size_t>(t) * n_fw;
    __nv_bfloat16* dxr = d_inp + static_cast<size_t>(t) * d_inp_pad;

    for (int d = lane; d < d_inp_pad; d += 32) { s_x[warp][d] = xr[d]; s_dx[warp][d] = 0.0f; }
    for (int d = lane; d < d_z; d += 32) s_dy[warp][d] = dyr[d];
    if (d_bsh2) {
        for (int d = lane; d < d_z; d += 32) atomicAdd(d_bsh2 + d, __bfloat162float(s_dy[warp][d]));
    }
    __syncwarp();

    for (int fw = 0; fw < n_fw; ++fw) {
        uint32_t bits = mr[fw];
        while (bits != 0u) {
            const int c = fw * 32 + (__ffs(static_cast<int>(bits)) - 1);
            const float h_tc = __bfloat162float(hr[c]);
            if (h_tc > 0.0f) {
                float dh_acc = 0.0f;
                for (int d = lane; d < d_z; d += 32) {
                    const float w2v = __bfloat162float(w_sh2[static_cast<size_t>(d) * d_sh + c]);
                    const float dyv = __bfloat162float(s_dy[warp][d]);
                    dh_acc += dyv * w2v;
                    atomicAdd(d_wsh2 + static_cast<size_t>(d) * d_sh + c, h_tc * dyv);
                }
                const float dz_tc = 2.0f * sqrtf(h_tc) * warp_sum(dh_acc);
                if (lane == 0 && d_bsh1) atomicAdd(d_bsh1 + c, dz_tc);
                const __nv_bfloat16* w1_c = w_sh1 + static_cast<size_t>(c) * d_inp_pad;
                float* dw1_c = d_wsh1 + static_cast<size_t>(c) * d_inp_pad;
                for (int d = lane; d < d_inp_pad; d += 32) {
                    s_dx[warp][d] += dz_tc * __bfloat162float(w1_c[d]);
                    atomicAdd(dw1_c + d, dz_tc * __bfloat162float(s_x[warp][d]));
                }
            }
            bits &= (bits - 1u);
        }
    }
    __syncwarp();
    for (int d = lane; d < d_inp_pad; d += 32) {
        dxr[d] = __float2bfloat16_rn(__bfloat162float(dxr[d]) + s_dx[warp][d]);
    }
}

/* Family K Per-Token Zero-Skipping ReLU^2 Grouped MoE Backward (reads ONLY nonzero neurons!). */
__global__ void __launch_bounds__(128) k_s1x_moe_relu2_csr_bwd(
    const __nv_bfloat16* __restrict__ inp_k,
    const int32_t* __restrict__ perm_tok,
    const int32_t* __restrict__ cnt,
    const int32_t* __restrict__ off,
    const __nv_bfloat16* __restrict__ h_perm,
    const __nv_bfloat16* __restrict__ d_out_perm,
    const __nv_bfloat16* __restrict__ wc1,
    const __nv_bfloat16* __restrict__ wc2,
    const uint32_t* __restrict__ row_mask,
    __nv_bfloat16* __restrict__ d_inp_perm,
    float* __restrict__ dwc1,
    float* __restrict__ dbc1,
    float* __restrict__ dwc2,
    float* __restrict__ dbc2,
    int E, int d_z, int d_inp_pad, int d_exp
) {
    __shared__ int32_t s_off[kMaxExperts + 1];
    __shared__ __nv_bfloat16 s_x[4][320];
    __shared__ __nv_bfloat16 s_dy[4][256];
    __shared__ float s_dx[4][320];
    for (int i = threadIdx.x; i <= E; i += blockDim.x) s_off[i] = off[i];
    __syncthreads();

    const int total_rows = s_off[E];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_fw = d_exp >> 5;
    const int gw = blockIdx.x * 4 + warp;
    const int stride_w = gridDim.x * 4;

    for (int r = gw; r < total_rows; r += stride_w) {
        const int e = find_exp_for_row(r, E, s_off);
        if (r >= s_off[e] + cnt[e]) continue;
        const int tok = __ldg(perm_tok + r);
        const __nv_bfloat16* xr = inp_k + static_cast<size_t>(tok) * d_inp_pad;
        const __nv_bfloat16* dyr = d_out_perm + static_cast<size_t>(r) * d_z;
        const __nv_bfloat16* hr = h_perm + static_cast<size_t>(r) * d_exp;
        const uint32_t* mr = row_mask + static_cast<size_t>(r) * n_fw;
        const __nv_bfloat16* wc1_e = wc1 + static_cast<size_t>(e) * d_exp * d_inp_pad;
        const __nv_bfloat16* wc2_e = wc2 + static_cast<size_t>(e) * d_z * d_exp;
        float* dwc1_e = dwc1 + static_cast<size_t>(e) * d_exp * d_inp_pad;
        float* dwc2_e = dwc2 + static_cast<size_t>(e) * d_z * d_exp;
        float* dbc1_e = dbc1 ? (dbc1 + static_cast<size_t>(e) * d_exp) : nullptr;
        float* dbc2_e = dbc2 ? (dbc2 + static_cast<size_t>(e) * d_z) : nullptr;

        for (int d = lane; d < d_inp_pad; d += 32) { s_x[warp][d] = xr[d]; s_dx[warp][d] = 0.0f; }
        for (int d = lane; d < d_z; d += 32) s_dy[warp][d] = dyr[d];
        if (dbc2_e) {
            for (int d = lane; d < d_z; d += 32) atomicAdd(dbc2_e + d, __bfloat162float(s_dy[warp][d]));
        }
        __syncwarp();

        for (int fw = 0; fw < n_fw; ++fw) {
            uint32_t bits = mr[fw];
            while (bits != 0u) {
                const int c = fw * 32 + (__ffs(static_cast<int>(bits)) - 1);
                const float h_tc = __bfloat162float(hr[c]);
                if (h_tc > 0.0f) {
                    float dh_acc = 0.0f;
                    for (int d = lane; d < d_z; d += 32) {
                        const float dyv = __bfloat162float(s_dy[warp][d]);
                        dh_acc += dyv * __bfloat162float(wc2_e[static_cast<size_t>(d) * d_exp + c]);
                        atomicAdd(dwc2_e + static_cast<size_t>(d) * d_exp + c, h_tc * dyv);
                    }
                    const float dz_tc = 2.0f * sqrtf(h_tc) * warp_sum(dh_acc);
                    if (lane == 0 && dbc1_e) atomicAdd(dbc1_e + c, dz_tc);
                    const __nv_bfloat16* w1_c = wc1_e + static_cast<size_t>(c) * d_inp_pad;
                    float* dw1_c = dwc1_e + static_cast<size_t>(c) * d_inp_pad;
                    for (int d = lane; d < d_inp_pad; d += 32) {
                        s_dx[warp][d] += dz_tc * __bfloat162float(w1_c[d]);
                        atomicAdd(dw1_c + d, dz_tc * __bfloat162float(s_x[warp][d]));
                    }
                }
                bits &= (bits - 1u);
            }
        }
        __syncwarp();
        __nv_bfloat16* dxr = d_inp_perm + static_cast<size_t>(r) * d_inp_pad;
        for (int d = lane; d < d_inp_pad; d += 32) dxr[d] = __float2bfloat16_rn(s_dx[warp][d]);
    }
}

/* ============================================================================
 * Host Scratch Struct & Launch Wrappers
 * ============================================================================ */

struct Scratch {
    DenseCtrl* dctrl = nullptr;
    MoeFp4Ctrl* mctrl = nullptr;
    uint8_t* dy_q = nullptr;
    uint8_t* dy_sf = nullptr;
    uint8_t* dyt_q = nullptr;
    uint8_t* dyt_sf = nullptr;
    uint8_t* wt_q = nullptr;
    uint8_t* wt_sf = nullptr;
    uint8_t* xt_q = nullptr;
    uint8_t* xt_sf = nullptr;
    /* Grouped MoE NVFP4 buffers (reused sequentially across W_c2 then W_c1!) */
    uint8_t* moe_a_fp4 = nullptr;
    uint8_t* moe_sf_a = nullptr;
    uint8_t* moe_wt_fp4 = nullptr;
    uint8_t* moe_sf_wt = nullptr;
    uint8_t* moe_dyt_fp4 = nullptr;
    uint8_t* moe_sf_dyt = nullptr;
    uint8_t* moe_xt_fp4 = nullptr;
    uint8_t* moe_sf_xt = nullptr;
    int32_t* moe_pad128_off = nullptr;
    uint32_t* sh_row_mask = nullptr;    /* [k_max * BT * d_shared / 32] */
    uint32_t* moe_row_mask = nullptr;   /* [k_max * moe_cap * d_exp / 32] */
    unsigned long long* stats_u64 = nullptr; /* [7]: sh_nnz, sh_elem, moe_nnz, moe_elem, sh_csr, moe_sp, calls */
    int max_m = 0;
    int max_n = 0;
    int max_k = 0;
    int max_pad_m = 0;
    int moe_k_pad = 0;
    int moe_sf_stride = 0;
    int moe_dw_sf_stride = 0;
    void* slab = nullptr;
    size_t slab_bytes = 0;
};

inline size_t compute_scratch_bytes(
    int max_bt, int max_n_dense, int max_k_dense,
    int k_max, int E, int moe_cap, int d_shared, int d_exp, int d_z, int d_inp_pad
) {
    const int n_mx = (max_n_dense > max_k_dense) ? max_n_dense : max_k_dense;
    const int moe_k_max = (d_exp > d_z) ? ((d_exp > d_inp_pad) ? d_exp : d_inp_pad) : ((d_z > d_inp_pad) ? d_z : d_inp_pad);
    const int moe_k_pad = (moe_k_max + 127) & ~127;
    const int max_pad_m = moe_cap + E * 128;
    const int moe_sf_st = ((moe_k_pad / 16) + 7) & ~7;
    const int moe_dw_sf_st = ((max_pad_m / 16) + 7) & ~7;

    size_t acc = kAlign;
    acc += align_up(sizeof(DenseCtrl)) + align_up(sizeof(MoeFp4Ctrl));
    acc += align_up(static_cast<size_t>(max_bt) * (n_mx >> 1)) * 2u; /* dy_q, dyt_q */
    acc += align_up(sf_swz_bytes_v16(max_bt, n_mx)) + align_up(sf_swz_bytes_v16(n_mx, max_bt));
    acc += align_up(static_cast<size_t>(n_mx) * (n_mx >> 1)); /* wt_q */
    acc += align_up(sf_swz_bytes_v16(n_mx, n_mx));
    acc += align_up(static_cast<size_t>(max_bt) * (n_mx >> 1)); /* xt_q */
    acc += align_up(sf_swz_bytes_v16(n_mx, max_bt));

    acc += align_up(static_cast<size_t>(moe_cap) * (moe_k_pad >> 1)); /* moe_a_fp4 */
    acc += align_up(static_cast<size_t>(moe_cap) * moe_sf_st);
    acc += align_up(static_cast<size_t>(E) * moe_k_max * (moe_k_pad >> 1)); /* moe_wt_fp4 */
    acc += align_up(static_cast<size_t>(E) * moe_k_max * moe_sf_st);
    acc += align_up(static_cast<size_t>(E) * moe_k_max * (max_pad_m >> 1)) * 2u; /* dyt + xt */
    acc += align_up(static_cast<size_t>(E) * moe_k_max * moe_dw_sf_st) * 2u;
    acc += align_up(static_cast<size_t>(E + 1) * sizeof(int32_t));
    if (d_shared > 0) {
        acc += align_up(static_cast<size_t>(k_max) * max_bt * ceil_div_i(d_shared, 32) * sizeof(uint32_t));
    }
    acc += align_up(static_cast<size_t>(k_max) * moe_cap * ceil_div_i(d_exp, 32) * sizeof(uint32_t));
    acc += align_up(7u * sizeof(unsigned long long));
    return acc;
}

inline int init_scratch(
    Scratch& s,
    int max_bt, int max_n_dense, int max_k_dense,
    int k_max, int E, int moe_cap, int d_shared, int d_exp, int d_z, int d_inp_pad
) {
    const int n_mx = (max_n_dense > max_k_dense) ? max_n_dense : max_k_dense;
    const int moe_k_max = (d_exp > d_z) ? ((d_exp > d_inp_pad) ? d_exp : d_inp_pad) : ((d_z > d_inp_pad) ? d_z : d_inp_pad);
    s.moe_k_pad = (moe_k_max + 127) & ~127;
    s.max_pad_m = (moe_cap + E * 128 + 127) & ~127;
    s.moe_sf_stride = ((s.moe_k_pad / 16) + 7) & ~7;
    s.moe_dw_sf_stride = ((s.max_pad_m / 16) + 7) & ~7;
    s.max_m = max_bt; s.max_n = n_mx; s.max_k = n_mx;
    s.slab_bytes = compute_scratch_bytes(max_bt, n_mx, n_mx, k_max, E, moe_cap, d_shared, d_exp, d_z, d_inp_pad) + 4096u;
    if (cudaMalloc(&s.slab, s.slab_bytes) != cudaSuccess) return -3;
    cudaMemset(s.slab, 0, s.slab_bytes);
    uintptr_t p = align_up(reinterpret_cast<uintptr_t>(s.slab), kAlign);
    auto take = [&](size_t sz) -> void* {
        sz = align_up(sz, kAlign);
        void* r = reinterpret_cast<void*>(p);
        p += sz;
        return r;
    };
    s.dctrl = static_cast<DenseCtrl*>(take(sizeof(DenseCtrl)));
    s.mctrl = static_cast<MoeFp4Ctrl*>(take(sizeof(MoeFp4Ctrl)));
    s.dy_q = static_cast<uint8_t*>(take(static_cast<size_t>(max_bt) * (n_mx >> 1)));
    s.dyt_q = static_cast<uint8_t*>(take(static_cast<size_t>(max_bt) * (n_mx >> 1)));
    s.dy_sf = static_cast<uint8_t*>(take(sf_swz_bytes_v16(max_bt, n_mx)));
    s.dyt_sf = static_cast<uint8_t*>(take(sf_swz_bytes_v16(n_mx, max_bt)));
    s.wt_q = static_cast<uint8_t*>(take(static_cast<size_t>(n_mx) * (n_mx >> 1)));
    s.wt_sf = static_cast<uint8_t*>(take(sf_swz_bytes_v16(n_mx, n_mx)));
    s.xt_q = static_cast<uint8_t*>(take(static_cast<size_t>(max_bt) * (n_mx >> 1)));
    s.xt_sf = static_cast<uint8_t*>(take(sf_swz_bytes_v16(n_mx, max_bt)));
    s.moe_a_fp4 = static_cast<uint8_t*>(take(static_cast<size_t>(moe_cap) * (s.moe_k_pad >> 1)));
    s.moe_sf_a = static_cast<uint8_t*>(take(static_cast<size_t>(moe_cap) * s.moe_sf_stride));
    s.moe_wt_fp4 = static_cast<uint8_t*>(take(static_cast<size_t>(E) * moe_k_max * (s.moe_k_pad >> 1)));
    s.moe_sf_wt = static_cast<uint8_t*>(take(static_cast<size_t>(E) * moe_k_max * s.moe_sf_stride));
    s.moe_dyt_fp4 = static_cast<uint8_t*>(take(static_cast<size_t>(E) * moe_k_max * (s.max_pad_m >> 1)));
    s.moe_xt_fp4 = static_cast<uint8_t*>(take(static_cast<size_t>(E) * moe_k_max * (s.max_pad_m >> 1)));
    s.moe_sf_dyt = static_cast<uint8_t*>(take(static_cast<size_t>(E) * moe_k_max * s.moe_dw_sf_stride));
    s.moe_sf_xt = static_cast<uint8_t*>(take(static_cast<size_t>(E) * moe_k_max * s.moe_dw_sf_stride));
    s.moe_pad128_off = static_cast<int32_t*>(take(static_cast<size_t>(E + 1) * sizeof(int32_t)));
    if (d_shared > 0) {
        s.sh_row_mask = static_cast<uint32_t*>(take(static_cast<size_t>(k_max) * max_bt * ceil_div_i(d_shared, 32) * sizeof(uint32_t)));
    }
    s.moe_row_mask = static_cast<uint32_t*>(take(static_cast<size_t>(k_max) * moe_cap * ceil_div_i(d_exp, 32) * sizeof(uint32_t)));
    s.stats_u64 = static_cast<unsigned long long*>(take(7u * sizeof(unsigned long long)));
    return 0;
}

inline void destroy_scratch(Scratch& s) noexcept {
    if (s.slab) { cudaFree(s.slab); s.slab = nullptr; }
    s = Scratch{};
}

/* Dense NVFP4-SR backward helper (direct FP32 accum for dW when supported, else lin_tmp_bf16 + accum).
 * Supports zero-copy strided dW when dw_stride > 1 (exact full-batch dX!). */
inline int linear_bwd_nvfp4_sr(
    cudaStream_t stream, cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    Scratch& sc, __nv_bfloat16* lin_tmp_bf16,
    int M, int N, int K,
    const __nv_bfloat16* dY, const __nv_bfloat16* h_relu2_opt,
    const __nv_bfloat16* X, const __nv_bfloat16* W,
    float* dW_f32, float* dBias_f32, __nv_bfloat16* dX, int accum_dx,
    int dw_stride, uint64_t sr_seed, uint32_t salt
) {
    if (M < 32 || N < 32 || K < 32 || (M & 31) || (N & 31) || (K & 31)) return -42;
    const int n_samp = (M >= 64) ? 64 : M;
    const float dy_div = h_relu2_opt ? (1.0f / 128.0f) : (1.0f / 256.0f);
    k_s1x_reset_dense_ctrl<<<1, 32, 0, stream>>>(sc.dctrl, 1.0f, 1.0f / 64.0f);
    k_s1x_fast_gscale_dy<<<n_samp, 256, 0, stream>>>(dY, M, N, static_cast<size_t>(N), n_samp, dy_div, sc.dctrl);
    const bool strided = (dw_stride > 1 && dW_f32 != nullptr);
    const int m_eff = strided ? (((M + dw_stride - 1) / dw_stride) & ~31) : M;
    const bool use_str = strided && (m_eff >= 32);
    const float dw_scale = use_str ? (static_cast<float>(M) / static_cast<float>(m_eff)) : 1.0f;
    k_s1x_finalize_dense_ctrl<<<1, 32, 0, stream>>>(sc.dctrl, dw_scale);

    const int n_cr_mn = ceil_div_i(ceil_div_i(N, 16), 4);
    const int n_ct_mn = ceil_div_i(ceil_div_i(M, 16), 4);
    const int n_ct_kn = ceil_div_i(ceil_div_i(N, 16), 4);

    if (!use_str) {
        dim3 g_d(ceil_div_i(M, 64), ceil_div_i(N, 64));
        if (h_relu2_opt) {
            k_s1x_nvfp4_dual_64x64<true, true><<<g_d, 256, 0, stream>>>(
                dY, h_relu2_opt, sc.dy_q, sc.dy_sf, sc.dyt_q, sc.dyt_sf, sc.dctrl, M, N, n_cr_mn, n_ct_mn, sr_seed, salt
            );
        } else {
            k_s1x_nvfp4_dual_64x64<false, true><<<g_d, 256, 0, stream>>>(
                dY, nullptr, sc.dy_q, sc.dy_sf, sc.dyt_q, sc.dyt_sf, sc.dctrl, M, N, n_cr_mn, n_ct_mn, sr_seed, salt
            );
        }
    } else {
        dim3 g_r(ceil_div_i(M, 64), ceil_div_i(N, 64));
        k_s1x_nvfp4_row<<<g_r, 256, 0, stream>>>(dY, sc.dy_q, sc.dy_sf, sc.dctrl, M, N, n_cr_mn);
    }

    if (dW_f32) {
        if (use_str) {
            const int n_ct_me = ceil_div_i(ceil_div_i(m_eff, 16), 4);
            dim3 g_dy(ceil_div_i(m_eff, 64), ceil_div_i(N, 64));
            dim3 g_x(ceil_div_i(m_eff, 64), ceil_div_i(K, 64));
            k_s1x_nvfp4_trans_strided<true, 2><<<g_dy, 256, 0, stream>>>(
                dY, sc.dyt_q, sc.dyt_sf, sc.dctrl, m_eff, N, static_cast<size_t>(dw_stride) * N, n_ct_me, sr_seed, salt
            );
            k_s1x_nvfp4_trans_strided<false, 1><<<g_x, 256, 0, stream>>>(
                X, sc.xt_q, sc.xt_sf, sc.dctrl, m_eff, K, static_cast<size_t>(dw_stride) * K, n_ct_me, 0ull, 0u
            );
            int rc = run_lt_nvfp4(stream, lt, ws, ws_bytes, K, N, m_eff, sc.xt_q, sc.xt_sf, sc.dyt_q, sc.dyt_sf, dW_f32, 1, &sc.dctrl->alpha_dw, &sc.dctrl->beta_one);
            if (rc == -42) {
                rc = run_lt_nvfp4(stream, lt, ws, ws_bytes, K, N, m_eff, sc.xt_q, sc.xt_sf, sc.dyt_q, sc.dyt_sf, lin_tmp_bf16, 0, &sc.dctrl->alpha_dw, &sc.dctrl->beta_zero);
                if (rc != 0) return rc;
                const size_t dw_n = static_cast<size_t>(N) * K;
                k_s1x_accum_bf16_f32<<<static_cast<int>((dw_n + 255u) / 256u), 256, 0, stream>>>(dW_f32, lin_tmp_bf16, dw_n);
            } else if (rc != 0) return rc;
        } else {
            dim3 g_x(ceil_div_i(M, 64), ceil_div_i(K, 64));
            k_s1x_nvfp4_trans_strided<false, 1><<<g_x, 256, 0, stream>>>(
                X, sc.xt_q, sc.xt_sf, sc.dctrl, M, K, static_cast<size_t>(K), n_ct_mn, 0ull, 0u
            );
            int rc = run_lt_nvfp4(stream, lt, ws, ws_bytes, K, N, M, sc.xt_q, sc.xt_sf, sc.dyt_q, sc.dyt_sf, dW_f32, 1, &sc.dctrl->alpha_dw, &sc.dctrl->beta_one);
            if (rc == -42) {
                rc = run_lt_nvfp4(stream, lt, ws, ws_bytes, K, N, M, sc.xt_q, sc.xt_sf, sc.dyt_q, sc.dyt_sf, lin_tmp_bf16, 0, &sc.dctrl->alpha_dw, &sc.dctrl->beta_zero);
                if (rc != 0) return rc;
                const size_t dw_n = static_cast<size_t>(N) * K;
                k_s1x_accum_bf16_f32<<<static_cast<int>((dw_n + 255u) / 256u), 256, 0, stream>>>(dW_f32, lin_tmp_bf16, dw_n);
            } else if (rc != 0) return rc;
        }
        if (dBias_f32) {
            k_s1x_col_sum_bf16<<<ceil_div_i(N, 256), 256, 0, stream>>>(dY, dBias_f32, M, N);
        }
    }

    if (dX) {
        dim3 g_w(ceil_div_i(N, 64), ceil_div_i(K, 64));
        k_s1x_nvfp4_trans_strided<false, 0><<<g_w, 256, 0, stream>>>(
            W, sc.wt_q, sc.wt_sf, sc.dctrl, N, K, static_cast<size_t>(K), n_ct_kn, 0ull, 0u
        );
        const float* beta_p = accum_dx ? &sc.dctrl->beta_one : &sc.dctrl->beta_zero;
        int rc = run_lt_nvfp4(stream, lt, ws, ws_bytes, K, M, N, sc.wt_q, sc.wt_sf, sc.dy_q, sc.dy_sf, dX, 0, &sc.dctrl->alpha_dx, beta_p);
        if (rc != 0) return rc;
    }
    return 0;
}

} /* namespace qv7_sub1x */

#endif /* QUARTZ_V7_SUB1X_CUH */
