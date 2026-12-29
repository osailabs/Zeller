#ifndef QUARTZ_V7_EP_TC_CUH
#define QUARTZ_V7_EP_TC_CUH

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstring>

namespace qv7_ep {

constexpr int kBR = 64;
constexpr int kBC = 64;
constexpr int kThreads = 128; /* 4 warps x 16 rows/warp */
constexpr float kLog2e = 1.44269504088896340736f;

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ bool better_pair(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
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

__device__ __forceinline__ void pack_f32_16x16_to_a(
    uint32_t (&a)[4],
    const float (&c0)[4],
    const float (&c1)[4]
) {
    a[0] = pack_bf16x2(c0[0], c0[1]);
    a[1] = pack_bf16x2(c0[2], c0[3]);
    a[2] = pack_bf16x2(c1[0], c1[1]);
    a[3] = pack_bf16x2(c1[2], c1[3]);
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

__device__ __forceinline__ void red_global_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void red_global_add_f32x2(float* addr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(addr), "f"(v0), "f"(v1) : "memory");
#else
    atomicAdd(addr, v0);
    atomicAdd(addr + 1, v1);
#endif
}

__device__ __forceinline__ void ldmatrix_a_16x16_swz64(
    uint32_t (&a)[4],
    const __nv_bfloat16* smem_base,
    int row0,
    int col0_8
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane = threadIdx.x & 31;
    const int r = row0 + (lane & 15);
    const int c8 = (col0_8 + (lane >> 4)) ^ (r & 7);
    const uint32_t addr = smem_u32addr(smem_base + r * 64 + (c8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr)
    );
#else
    (void)a; (void)smem_base; (void)row0; (void)col0_8;
#endif
}

__device__ __forceinline__ void ldmatrix_b_nt_16x16_swz64(
    uint32_t (&b0)[2],
    uint32_t (&b1)[2],
    const __nv_bfloat16* smem_base,
    int n_row0,
    int k_col0_8
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane = threadIdx.x & 31;
    const int n = n_row0 + (lane & 7) + ((lane >> 4) << 3);
    const int k8 = (k_col0_8 + ((lane >> 3) & 1)) ^ (n & 7);
    const uint32_t addr = smem_u32addr(smem_base + n * 64 + (k8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
#else
    (void)b0; (void)b1; (void)smem_base; (void)n_row0; (void)k_col0_8;
#endif
}

__device__ __forceinline__ void ldmatrix_b_trans_16x16_swz64(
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
    const uint32_t addr = smem_u32addr(smem_base + k * 64 + (n8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
#else
    (void)b0; (void)b1; (void)smem_base; (void)k_row0; (void)n_col0_8;
#endif
}

__device__ __forceinline__ void ldmatrix_a_trans_16x16_swz64(
    uint32_t (&a)[4],
    const __nv_bfloat16* smem_base,
    int k_row0,
    int m_col0_8
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane = threadIdx.x & 31;
    const int k = k_row0 + (lane & 7) + (((lane >> 4) & 1) << 3);
    const int m8 = (m_col0_8 + ((lane >> 3) & 1)) ^ (k & 7);
    const uint32_t addr = smem_u32addr(smem_base + k * 64 + (m8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr)
    );
#else
    (void)a; (void)smem_base; (void)k_row0; (void)m_col0_8;
#endif
}

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float x) {
    uint32_t bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint32_t redux_max_u32_mask(uint32_t v, unsigned mask) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm volatile("redux.sync.max.u32 %0, %1, %2;\n" : "=r"(out) : "r"(v), "r"(mask));
    return out;
#else
    (void)mask;
    return v;
#endif
}

__device__ __forceinline__ uint32_t redux_min_u32_mask(uint32_t v, unsigned mask) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm volatile("redux.sync.min.u32 %0, %1, %2;\n" : "=r"(out) : "r"(v), "r"(mask));
    return out;
#else
    (void)mask;
    return v;
#endif
}

__device__ __forceinline__ void half_warp_argmax_pair(float& val, int& idx, unsigned mask) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        float oval = __shfl_xor_sync(mask, val, off);
        int oidx = __shfl_xor_sync(mask, idx, off);
        if (better_pair(oval, oidx, val, idx)) {
            val = oval;
            idx = oidx;
        }
    }
}

__device__ __forceinline__ void zero_rows_64_swz(
    __nv_bfloat16* __restrict__ smem_dst,
    int n_rows
) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const int total_vec = n_rows * 8;
    for (int idx = threadIdx.x; idx < total_vec; idx += kThreads) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        const int c8_swz = c8 ^ (r & 7);
        *reinterpret_cast<uint4*>(smem_dst + r * 64 + (c8_swz << 3)) = z4;
    }
}

__device__ __forceinline__ float reduce_max_quad(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float reduce_sum_quad(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_argmax_pair(float& val, int& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float oval = __shfl_xor_sync(0xffffffffu, val, off);
        int oidx = __shfl_xor_sync(0xffffffffu, idx, off);
        if (better_pair(oval, oidx, val, idx)) {
            val = oval;
            idx = oidx;
        }
    }
}

__device__ __forceinline__ void load_rows_64_swz(
    __nv_bfloat16* __restrict__ smem_dst,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int n_rows,
    int max_row
) {
    const int total_vec = n_rows * 8;
    for (int idx = threadIdx.x; idx < total_vec; idx += kThreads) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        const int g_r = row0 + r;
        const int valid = (g_r < max_row) ? 1 : 0;
        const int c8_swz = c8 ^ (r & 7);
        const void* gptr = valid
            ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + (c8 << 3))
            : static_cast<const void*>(src_base);
        cp_async_16b_zero(smem_dst + r * 64 + (c8_swz << 3), gptr, valid);
    }
}

/* ============================================================================
 * Fast BF16x8 Prep Kernel for D_buf[b, h, t] = dot(out_r, d_out_r) (d_v_h == 64)
 * ============================================================================ */
__global__ void __launch_bounds__(256) k_qv7_ep_bwd_prep_D_d64(
    int B, int T, int H_ep,
    const __nv_bfloat16* __restrict__ out_r,
    const __nv_bfloat16* __restrict__ d_out_r,
    float* __restrict__ D_buf
) {
    /* 8 lanes per (b, h, t) -> 32 tokens per 256-thread CTA, 128B coalesced transactions! */
    const int lane8 = threadIdx.x & 7;
    const int t = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (b >= B || h >= H_ep || t >= T) return;
    const int d_v = H_ep * 64;
    const size_t off = (static_cast<size_t>(b) * T + t) * d_v + h * 64 + (lane8 << 3);
    const uint4 o4 = __ldg(reinterpret_cast<const uint4*>(out_r + off));
    const uint4 d4 = __ldg(reinterpret_cast<const uint4*>(d_out_r + off));
    const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&o4);
    const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&d4);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 of = __bfloat1622float2(op[i]);
        const float2 df = __bfloat1622float2(dp[i]);
        acc = fmaf(of.x, df.x, fmaf(of.y, df.y, acc));
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane8 == 0) {
        D_buf[(static_cast<size_t>(b) * H_ep + h) * T + t] = acc;
    }
}

/* ============================================================================
 * 1. Tensor-Core Sub-Quadratic Episodic Forward (d_k_h == 64, d_v_h == 64,
 *    W <= 64, n_chunks <= 64, m_ep <= 16).
 *    Static SMEM = 40 KB (<= 48 KB -> 2 CTAs/SM on sm_120a, zero attr!).
 * ============================================================================ */
template <int EP_MODE>
__global__ void __launch_bounds__(kThreads, 2) k_qv7_ep_fwd_d64_tc(
    int B, int T, int H_ep,
    int W, int C, int n_chunks, int m_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ land_k,
    const __nv_bfloat16* __restrict__ land_v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    __nv_bfloat16* __restrict__ out_r,
    float* __restrict__ lse_or_z,
    int32_t* __restrict__ top_land_idx
) {
    struct __align__(16) SmemEpFwd {
        union {
            struct {
                __nv_bfloat16 sK[128][64]; /* 16,384 B */
                __nv_bfloat16 sV[128][64]; /* 16,384 B */
            } win;
            struct {
                __nv_bfloat16 sL[64][64];  /* 8,192 B (also aliases prologue sQ!) */
                float s_lsc[64][64];       /* 16,384 B */
            } land;
        } u;
        float s_sel_sc[64][16];    /* 4,096 B */
        int32_t s_sel_idx[64][16]; /* 4,096 B */
    };
    __shared__ SmemEpFwd smem;
    static_assert(sizeof(SmemEpFwd) == 40960, "EpFwd static smem must be 40 KB");

    const int q_base = static_cast<int>(blockIdx.x) * kBR;
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= B || h >= H_ep) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2; /* 0..7 */
    const int tid = lane & 3;  /* 0..3 */

    const int q_warp0 = q_base + warp * 16;
    const int t0 = q_warp0 + gid;
    const int t1 = t0 + 8;

    const size_t stride = static_cast<size_t>(H_ep) * 64u;
    const size_t base_b = static_cast<size_t>(b) * T;
    const size_t land_base_b = static_cast<size_t>(b) * n_chunks;
    const __nv_bfloat16* q_head = q + base_b * stride + h * 64;
    const __nv_bfloat16* k_head = k + base_b * stride + h * 64;
    const __nv_bfloat16* v_head = v + base_b * stride + h * 64;

    constexpr float inv_sqrt_dk = 0.125f; /* 1 / sqrt(64) */
    const float decay = expf(log_decay[h]);
    const float b_null_v = b_null[h];
    const float b_null_l2 = b_null_v * kLog2e;

    /* Prologue: load Q[q_base .. q_base+63] into sL and ldmatrix into q_reg[4][4]. */
    const int q_load_rows = min(kBR, max(0, T - q_base));
    load_rows_64_swz(&smem.u.land.sL[0][0], q_head, stride, q_base, kBR, q_base + q_load_rows);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        ldmatrix_a_16x16_swz64(q_reg[kt], &smem.u.land.sL[0][0], warp * 16, kt * 2);
    }
    __syncthreads();

    /* Phase 1: Tensor-Core landmark scoring + deterministic Top-m_ep selection. */
    const int q_blk_hi = min(T - 1, q_base + kBR - 1);
    const int max_elig = (m_ep > 0 && n_chunks > 0 && C > 0 && q_blk_hi >= W)
        ? min(n_chunks, (q_blk_hi - W + 1) / C) : 0;

    if (max_elig > 0) {
        const __nv_bfloat16* lk_head = land_k + land_base_b * stride + h * 64;
        const int lk_pad_rows = (max_elig + 15) & ~15;
        load_rows_64_swz(&smem.u.land.sL[0][0], lk_head, stride, 0, lk_pad_rows, max_elig);
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    if (max_elig > 0) {
        const int lk_pad_rows = (max_elig + 15) & ~15;
        for (int c0 = 0; c0 < lk_pad_rows; c0 += 16) {
            float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t b0[2], b1[2];
                ldmatrix_b_nt_16x16_swz64(b0, b1, &smem.u.land.sL[0][0], c0, kt * 2);
                mma_m16n8k16_bf16(d0, q_reg[kt], b0);
                mma_m16n8k16_bf16(d1, q_reg[kt], b1);
            }
            const int ca = c0 + tid * 2;
            const int cb = c0 + 8 + tid * 2;
            const int r0 = warp * 16 + gid;
            const int r1 = r0 + 8;
            const int half_c = C >> 1;
            if (ca < max_elig) {
                const float pa0 = static_cast<float>(ca * C + half_c);
                const float pa1 = static_cast<float>((ca + 1) * C + half_c);
                smem.u.land.s_lsc[r0][ca + 0] = d0[0] * inv_sqrt_dk - decay * (static_cast<float>(t0) - pa0);
                smem.u.land.s_lsc[r1][ca + 0] = d0[2] * inv_sqrt_dk - decay * (static_cast<float>(t1) - pa0);
                if (ca + 1 < max_elig) {
                    smem.u.land.s_lsc[r0][ca + 1] = d0[1] * inv_sqrt_dk - decay * (static_cast<float>(t0) - pa1);
                    smem.u.land.s_lsc[r1][ca + 1] = d0[3] * inv_sqrt_dk - decay * (static_cast<float>(t1) - pa1);
                }
            }
            if (cb < max_elig) {
                const float pb0 = static_cast<float>(cb * C + half_c);
                const float pb1 = static_cast<float>((cb + 1) * C + half_c);
                smem.u.land.s_lsc[r0][cb + 0] = d1[0] * inv_sqrt_dk - decay * (static_cast<float>(t0) - pb0);
                smem.u.land.s_lsc[r1][cb + 0] = d1[2] * inv_sqrt_dk - decay * (static_cast<float>(t1) - pb0);
                if (cb + 1 < max_elig) {
                    smem.u.land.s_lsc[r0][cb + 1] = d1[1] * inv_sqrt_dk - decay * (static_cast<float>(t0) - pb1);
                    smem.u.land.s_lsc[r1][cb + 1] = d1[3] * inv_sqrt_dk - decay * (static_cast<float>(t1) - pb1);
                }
            }
        }
        __syncwarp();

        /* Parallel 16-lane-per-row register-resident Top-m_ep (2 rows/warp, 0 SMEM writes, 0 syncs!). */
        const int h_sub = lane >> 4;   /* 0 or 1 -> 2 rows processed simultaneously! */
        const int hl = lane & 15;      /* 0..15 -> 4 chunks/lane = 64 max chunks! */
        const unsigned h_mask = h_sub ? 0xffff0000u : 0x0000ffffu;
        for (int ri = 0; ri < 16; ri += 2) {
            const int qr = warp * 16 + ri + h_sub;
            const int t = q_base + qr;
            const bool t_ok = (t < T);
            const int n_elig = (t_ok && t >= W) ? min(n_chunks, (t - W + 1) / C) : 0;
            const int n_sel = min(n_elig, m_ep);
            const size_t meta_base = t_ok
                ? (((static_cast<size_t>(b) * H_ep + h) * T + t) * static_cast<size_t>(m_ep))
                : 0u;
            float* row_sc = smem.u.land.s_lsc[qr];
            if (n_elig <= m_ep) {
                for (int c = hl; c < n_elig; c += 16) {
                    smem.s_sel_sc[qr][c] = row_sc[c];
                    smem.s_sel_idx[qr][c] = c;
                    if (top_land_idx && t_ok) top_land_idx[meta_base + c] = c;
                }
                if (top_land_idx && t_ok) {
                    for (int a = n_elig + hl; a < m_ep; a += 16) top_land_idx[meta_base + a] = -1;
                }
            } else {
                const int i0 = hl, i1 = hl + 16, i2 = hl + 32, i3 = hl + 48;
                float v0 = (i0 < n_elig) ? row_sc[i0] : -FLT_MAX;
                float v1 = (i1 < n_elig) ? row_sc[i1] : -FLT_MAX;
                float v2 = (i2 < n_elig) ? row_sc[i2] : -FLT_MAX;
                float v3 = (i3 < n_elig) ? row_sc[i3] : -FLT_MAX;
                for (int a = 0; a < n_sel; ++a) {
                    float bv = v0; int bi = i0;
                    if (better_pair(v1, i1, bv, bi)) { bv = v1; bi = i1; }
                    if (better_pair(v2, i2, bv, bi)) { bv = v2; bi = i2; }
                    if (better_pair(v3, i3, bv, bi)) { bv = v3; bi = i3; }
                    half_warp_argmax_pair(bv, bi, h_mask);
                    if (bi == i0) v0 = -FLT_MAX;
                    else if (bi == i1) v1 = -FLT_MAX;
                    else if (bi == i2) v2 = -FLT_MAX;
                    else if (bi == i3) v3 = -FLT_MAX;
                    if (hl == 0) {
                        smem.s_sel_sc[qr][a] = bv;
                        smem.s_sel_idx[qr][a] = bi;
                        if (top_land_idx && t_ok) top_land_idx[meta_base + a] = bi;
                    }
                }
                if (top_land_idx && t_ok) {
                    for (int a = n_sel + hl; a < m_ep; a += 16) top_land_idx[meta_base + a] = -1;
                }
            }
        }
    } else if (m_ep > 0 && top_land_idx) {
        for (int ri = warp * 16 + lane; ri < (warp + 1) * 16; ri += 32) {
            const int t = q_base + ri;
            if (t < T) {
                const size_t meta_base = ((static_cast<size_t>(b) * H_ep + h) * T + t) * static_cast<size_t>(m_ep);
                for (int a = 0; a < m_ep; ++a) top_land_idx[meta_base + a] = -1;
            }
        }
    }
    __syncthreads();

    /* Phase 2: Async-load local window union [win_lo .. win_hi] into win.sK / win.sV. */
    const int win_lo = max(0, q_base - W + 1);
    const int win_hi = min(T - 1, q_base + kBR - 1);
    const int win_len = (win_hi >= win_lo) ? (win_hi - win_lo + 1) : 0;
    const int win_pad = (win_len + 15) & ~15;
    load_rows_64_swz(&smem.u.win.sK[0][0], k_head, stride, win_lo, win_pad, win_lo + win_len);
    load_rows_64_swz(&smem.u.win.sV[0][0], v_head, stride, win_lo, win_pad, win_lo + win_len);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int n_elig0 = (m_ep > 0 && n_chunks > 0 && C > 0 && t0 >= W && t0 < T)
        ? min(n_chunks, (t0 - W + 1) / C) : 0;
    const int n_elig1 = (m_ep > 0 && n_chunks > 0 && C > 0 && t1 >= W && t1 < T)
        ? min(n_chunks, (t1 - W + 1) / C) : 0;
    const int n_sel0 = min(n_elig0, m_ep);
    const int n_sel1 = min(n_elig1, m_ep);
    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;

    float m_r0 = b_null_l2;
    float m_r1 = b_null_l2;
    float l_r0 = 1.0f;
    float l_r1 = 1.0f;
    if constexpr (EP_MODE == 0) {
        for (int a = 0; a < n_sel0; ++a) m_r0 = fmaxf(m_r0, smem.s_sel_sc[r0][a] * kLog2e);
        for (int a = 0; a < n_sel1; ++a) m_r1 = fmaxf(m_r1, smem.s_sel_sc[r1][a] * kLog2e);
        l_r0 = fast_exp2f(b_null_l2 - m_r0);
        l_r1 = fast_exp2f(b_null_l2 - m_r1);
    }

    float o_acc[8][4];
    #pragma unroll
    for (int d8 = 0; d8 < 8; ++d8) {
        o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f;
        o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
    }

    /* Warp-local causal window tile bounds inside [win_lo .. win_hi]. */
    const int w_min_s = max(win_lo, q_warp0 - W + 1);
    const int w_max_s = min(win_hi, q_warp0 + 15);
    const int rel_start = (w_min_s - win_lo) & ~15;
    const int rel_end = w_max_s - win_lo;

    for (int rs0 = rel_start; rs0 <= rel_end; rs0 += 16) {
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t b0[2], b1[2];
            ldmatrix_b_nt_16x16_swz64(b0, b1, &smem.u.win.sK[0][0], rs0, kt * 2);
            mma_m16n8k16_bf16(s0, q_reg[kt], b0);
            mma_m16n8k16_bf16(s1, q_reg[kt], b1);
        }

        const int ka = win_lo + rs0 + tid * 2;
        const int kb = win_lo + rs0 + 8 + tid * 2;
        const int k_arr[4] = { ka, ka + 1, kb, kb + 1 };
        float sc_r0[4] = { s0[0], s0[1], s1[0], s1[1] };
        float sc_r1[4] = { s0[2], s0[3], s1[2], s1[3] };
        bool v_r0[4], v_r1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kj = k_arr[j];
            v_r0[j] = (t0 < T) && (kj <= t0) && (kj > t0 - W) && (kj <= w_max_s);
            v_r1[j] = (t1 < T) && (kj <= t1) && (kj > t1 - W) && (kj <= w_max_s);
        }

        if constexpr (EP_MODE == 0) {
            float tm0 = -1e30f;
            float tm1 = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc_r0[j] = v_r0[j] ? ((sc_r0[j] * inv_sqrt_dk - decay * static_cast<float>(t0 - k_arr[j])) * kLog2e) : -1e30f;
                sc_r1[j] = v_r1[j] ? ((sc_r1[j] * inv_sqrt_dk - decay * static_cast<float>(t1 - k_arr[j])) * kLog2e) : -1e30f;
                tm0 = fmaxf(tm0, sc_r0[j]);
                tm1 = fmaxf(tm1, sc_r1[j]);
            }
            tm0 = reduce_max_quad(tm0);
            tm1 = reduce_max_quad(tm1);
            const float m_new0 = fmaxf(m_r0, tm0);
            const float m_new1 = fmaxf(m_r1, tm1);
            const float alpha0 = (m_new0 == m_r0) ? 1.0f : fast_exp2f(m_r0 - m_new0);
            const float alpha1 = (m_new1 == m_r1) ? 1.0f : fast_exp2f(m_r1 - m_new1);
            if (alpha0 != 1.0f || alpha1 != 1.0f) {
                l_r0 *= alpha0;
                l_r1 *= alpha1;
                #pragma unroll
                for (int d8 = 0; d8 < 8; ++d8) {
                    o_acc[d8][0] *= alpha0; o_acc[d8][1] *= alpha0;
                    o_acc[d8][2] *= alpha1; o_acc[d8][3] *= alpha1;
                }
            }
            float ls0 = 0.0f, ls1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc_r0[j] = v_r0[j] ? fast_exp2f(sc_r0[j] - m_new0) : 0.0f;
                sc_r1[j] = v_r1[j] ? fast_exp2f(sc_r1[j] - m_new1) : 0.0f;
                ls0 += sc_r0[j];
                ls1 += sc_r1[j];
            }
            l_r0 += reduce_sum_quad(ls0);
            l_r1 += reduce_sum_quad(ls1);
            m_r0 = m_new0;
            m_r1 = m_new1;
        } else {
            float ls0 = 0.0f, ls1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float rv0 = sc_r0[j] * inv_sqrt_dk - decay * static_cast<float>(t0 - k_arr[j]) + b_null_v;
                const float rv1 = sc_r1[j] * inv_sqrt_dk - decay * static_cast<float>(t1 - k_arr[j]) + b_null_v;
                sc_r0[j] = (v_r0[j] && rv0 > 0.0f) ? (rv0 * rv0) : 0.0f;
                sc_r1[j] = (v_r1[j] && rv1 > 0.0f) ? (rv1 * rv1) : 0.0f;
                ls0 += sc_r0[j];
                ls1 += sc_r1[j];
            }
            l_r0 += reduce_sum_quad(ls0);
            l_r1 += reduce_sum_quad(ls1);
        }

        const float p0_c[4] = { sc_r0[0], sc_r0[1], sc_r1[0], sc_r1[1] };
        const float p1_c[4] = { sc_r0[2], sc_r0[3], sc_r1[2], sc_r1[3] };
        uint32_t p_reg[4];
        pack_f32_16x16_to_a(p_reg, p0_c, p1_c);
        if constexpr (EP_MODE == 1) {
            float p0_lo[4], p1_lo[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                p0_lo[e] = p0_c[e] - __bfloat162float(__float2bfloat16_rn(p0_c[e]));
                p1_lo[e] = p1_c[e] - __bfloat162float(__float2bfloat16_rn(p1_c[e]));
            }
            uint32_t p_lo_reg[4];
            pack_f32_16x16_to_a(p_lo_reg, p0_lo, p1_lo);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                uint32_t vb0[2], vb1[2];
                ldmatrix_b_trans_16x16_swz64(vb0, vb1, &smem.u.win.sV[0][0], rs0, dt * 2);
                mma_m16n8k16_bf16(o_acc[dt * 2 + 0], p_reg, vb0);
                mma_m16n8k16_bf16(o_acc[dt * 2 + 1], p_reg, vb1);
                mma_m16n8k16_bf16(o_acc[dt * 2 + 0], p_lo_reg, vb0);
                mma_m16n8k16_bf16(o_acc[dt * 2 + 1], p_lo_reg, vb1);
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                uint32_t vb0[2], vb1[2];
                ldmatrix_b_trans_16x16_swz64(vb0, vb1, &smem.u.win.sV[0][0], rs0, dt * 2);
                mma_m16n8k16_bf16(o_acc[dt * 2 + 0], p_reg, vb0);
                mma_m16n8k16_bf16(o_acc[dt * 2 + 1], p_reg, vb1);
            }
        }
    }

    /* Fold selected landmark V contributions via Tensor Core mma.sync.m16n8k16 (0 random gathers!). */
    if (max_elig > 0) {
        __syncthreads();
        const __nv_bfloat16* lv_head = land_v + land_base_b * stride + h * 64;
        const int lv_pad_rows = (max_elig + 15) & ~15;
        load_rows_64_swz(&smem.u.win.sK[0][0], lv_head, stride, 0, lv_pad_rows, max_elig);
        zero_rows_64_swz(&smem.u.win.sV[0][0], kBR);
        cp_async_commit();
        __syncthreads();

        /* Compute row normalizer l_r += sum(w_land) and scatter BF16 weights into swizzled s_P_land (sV). */
        float lw0 = 0.0f;
        if (t0 < T && n_sel0 > 0) {
            for (int a = tid; a < n_sel0; a += 4) {
                float w;
                if constexpr (EP_MODE == 0) {
                    w = fast_exp2f(smem.s_sel_sc[r0][a] * kLog2e - m_r0);
                } else {
                    const float rv = smem.s_sel_sc[r0][a] + b_null_v;
                    w = (rv > 0.0f) ? (rv * rv) : 0.0f;
                }
                lw0 += w;
                const int cc = smem.s_sel_idx[r0][a];
                const int c8_swz = (cc >> 3) ^ (r0 & 7);
                smem.u.win.sV[r0][(c8_swz << 3) | (cc & 7)] = __float2bfloat16_rn(w);
            }
        }
        l_r0 += reduce_sum_quad(lw0);
        float lw1 = 0.0f;
        if (t1 < T && n_sel1 > 0) {
            for (int a = tid; a < n_sel1; a += 4) {
                float w;
                if constexpr (EP_MODE == 0) {
                    w = fast_exp2f(smem.s_sel_sc[r1][a] * kLog2e - m_r1);
                } else {
                    const float rv = smem.s_sel_sc[r1][a] + b_null_v;
                    w = (rv > 0.0f) ? (rv * rv) : 0.0f;
                }
                lw1 += w;
                const int cc = smem.s_sel_idx[r1][a];
                const int c8_swz = (cc >> 3) ^ (r1 & 7);
                smem.u.win.sV[r1][(c8_swz << 3) | (cc & 7)] = __float2bfloat16_rn(w);
            }
        }
        l_r1 += reduce_sum_quad(lw1);
        cp_async_wait<0>();
        __syncthreads();

        for (int c0 = 0; c0 < lv_pad_rows; c0 += 16) {
            uint32_t pl_reg[4];
            ldmatrix_a_16x16_swz64(pl_reg, &smem.u.win.sV[0][0], warp * 16, (c0 >> 3));
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                uint32_t vb0[2], vb1[2];
                ldmatrix_b_trans_16x16_swz64(vb0, vb1, &smem.u.win.sK[0][0], c0, dt * 2);
                mma_m16n8k16_bf16(o_acc[dt * 2 + 0], pl_reg, vb0);
                mma_m16n8k16_bf16(o_acc[dt * 2 + 1], pl_reg, vb1);
            }
        }
    }

    __nv_bfloat16* o_head = out_r + base_b * stride + h * 64;
    if (t0 < T) {
        const float inv_l0 = 1.0f / l_r0;
        #pragma unroll
        for (int d8 = 0; d8 < 8; ++d8) {
            *reinterpret_cast<uint32_t*>(o_head + static_cast<size_t>(t0) * stride + d8 * 8 + tid * 2) =
                pack_bf16x2(o_acc[d8][0] * inv_l0, o_acc[d8][1] * inv_l0);
        }
        if (tid == 0) {
            const size_t idx_t = (static_cast<size_t>(b) * H_ep + h) * T + t0;
            lse_or_z[idx_t] = (EP_MODE == 0) ? (m_r0 / kLog2e + logf(l_r0)) : l_r0;
        }
    }
    if (t1 < T) {
        const float inv_l1 = 1.0f / l_r1;
        #pragma unroll
        for (int d8 = 0; d8 < 8; ++d8) {
            *reinterpret_cast<uint32_t*>(o_head + static_cast<size_t>(t1) * stride + d8 * 8 + tid * 2) =
                pack_bf16x2(o_acc[d8][2] * inv_l1, o_acc[d8][3] * inv_l1);
        }
        if (tid == 0) {
            const size_t idx_t = (static_cast<size_t>(b) * H_ep + h) * T + t1;
            lse_or_z[idx_t] = (EP_MODE == 0) ? (m_r1 / kLog2e + logf(l_r1)) : l_r1;
        }
    }
}

/* ============================================================================
 * 2. Tensor-Core Sub-Quadratic Episodic Backward dQ + Landmarks (d_k=d_v=64, W<=64)
 *    Static SMEM = 32 KB (<= 48 KB -> 3 CTAs/SM max smem on sm_120a).
 * ============================================================================ */
template <int EP_MODE>
__global__ void __launch_bounds__(kThreads, 2) k_qv7_ep_bwd_dq_d64_tc(
    int B, int T, int H_ep,
    int W, int C, int n_chunks, int m_ep,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ land_k,
    const __nv_bfloat16* __restrict__ land_v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    const float* __restrict__ lse_or_z,
    const float* __restrict__ D_buf,
    const int32_t* __restrict__ top_land_idx,
    const __nv_bfloat16* __restrict__ d_out_r,
    __nv_bfloat16* __restrict__ d_q,
    float* __restrict__ d_land_k_f32,
    float* __restrict__ d_land_v_f32,
    float* __restrict__ d_log_decay,
    float* __restrict__ d_b_null
) {
    struct __align__(16) SmemEpBwdDq {
        __nv_bfloat16 sK[128][64]; /* 16,384 B (prologue: sQ[64][64], epilogue: float s_dQ[64][64]!) */
        __nv_bfloat16 sV[128][64]; /* 16,384 B (prologue: sdO[64][64]) */
    };
    __shared__ SmemEpBwdDq smem;
    __shared__ float s_d_decay[4];
    __shared__ float s_d_bnull[4];
    static_assert(sizeof(SmemEpBwdDq) == 32768, "EpBwdDq static smem must be 32 KB");

    const int q_base = static_cast<int>(blockIdx.x) * kBR;
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= B || h >= H_ep) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int q_warp0 = q_base + warp * 16;
    const int t0 = q_warp0 + gid;
    const int t1 = t0 + 8;

    const size_t stride = static_cast<size_t>(H_ep) * 64u;
    const size_t base_b = static_cast<size_t>(b) * T;
    const size_t base_bh = (static_cast<size_t>(b) * H_ep + h) * T;
    const size_t land_base_b = static_cast<size_t>(b) * n_chunks;
    const __nv_bfloat16* q_head = q + base_b * stride + h * 64;
    const __nv_bfloat16* do_head = d_out_r + base_b * stride + h * 64;
    const __nv_bfloat16* k_head = k + base_b * stride + h * 64;
    const __nv_bfloat16* v_head = v + base_b * stride + h * 64;

    constexpr float inv_sqrt_dk = 0.125f;
    const float decay = expf(log_decay[h]);
    const float b_null_v = b_null[h];
    const float b_null_l2 = b_null_v * kLog2e;

    /* Prologue: load Q and dO into regs via sK/sV aliases. */
    const int q_load_rows = min(kBR, max(0, T - q_base));
    load_rows_64_swz(&smem.sK[0][0], q_head, stride, q_base, kBR, q_base + q_load_rows);
    load_rows_64_swz(&smem.sV[0][0], do_head, stride, q_base, kBR, q_base + q_load_rows);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t q_reg[4][4], do_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        ldmatrix_a_16x16_swz64(q_reg[kt], &smem.sK[0][0], warp * 16, kt * 2);
        ldmatrix_a_16x16_swz64(do_reg[kt], &smem.sV[0][0], warp * 16, kt * 2);
    }
    __syncthreads();

    /* Load K_win, V_win union [win_lo .. win_hi]. */
    const int win_lo = max(0, q_base - W + 1);
    const int win_hi = min(T - 1, q_base + kBR - 1);
    const int win_len = (win_hi >= win_lo) ? (win_hi - win_lo + 1) : 0;
    const int win_pad = (win_len + 15) & ~15;
    load_rows_64_swz(&smem.sK[0][0], k_head, stride, win_lo, win_pad, win_lo + win_len);
    load_rows_64_swz(&smem.sV[0][0], v_head, stride, win_lo, win_pad, win_lo + win_len);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const float stat0 = (t0 < T) ? ((EP_MODE == 0) ? (lse_or_z[base_bh + t0] * kLog2e) : lse_or_z[base_bh + t0]) : 1.0f;
    const float stat1 = (t1 < T) ? ((EP_MODE == 0) ? (lse_or_z[base_bh + t1] * kLog2e) : lse_or_z[base_bh + t1]) : 1.0f;
    const float inv_z0 = (EP_MODE == 1) ? (1.0f / stat0) : 0.0f;
    const float inv_z1 = (EP_MODE == 1) ? (1.0f / stat1) : 0.0f;
    const float D0 = (t0 < T) ? D_buf[base_bh + t0] : 0.0f;
    const float D1 = (t1 < T) ? D_buf[base_bh + t1] : 0.0f;

    float dq_acc[8][4];
    #pragma unroll
    for (int d8 = 0; d8 < 8; ++d8) {
        dq_acc[d8][0] = 0.0f; dq_acc[d8][1] = 0.0f;
        dq_acc[d8][2] = 0.0f; dq_acc[d8][3] = 0.0f;
    }
    float d_decay_local = 0.0f;
    float d_bnull_local = 0.0f;

    const int w_min_s = max(win_lo, q_warp0 - W + 1);
    const int w_max_s = min(win_hi, q_warp0 + 15);
    const int rel_start = (w_min_s - win_lo) & ~15;
    const int rel_end = w_max_s - win_lo;

    for (int rs0 = rel_start; rs0 <= rel_end; rs0 += 16) {
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t kb0[2], kb1[2], vb0[2], vb1[2];
            ldmatrix_b_nt_16x16_swz64(kb0, kb1, &smem.sK[0][0], rs0, kt * 2);
            ldmatrix_b_nt_16x16_swz64(vb0, vb1, &smem.sV[0][0], rs0, kt * 2);
            mma_m16n8k16_bf16(s0, q_reg[kt], kb0);
            mma_m16n8k16_bf16(s1, q_reg[kt], kb1);
            mma_m16n8k16_bf16(dp0, do_reg[kt], vb0);
            mma_m16n8k16_bf16(dp1, do_reg[kt], vb1);
        }

        const int ka = win_lo + rs0 + tid * 2;
        const int kb = win_lo + rs0 + 8 + tid * 2;
        const int k_arr[4] = { ka, ka + 1, kb, kb + 1 };
        const float qk0[4] = { s0[0], s0[1], s1[0], s1[1] };
        const float qk1[4] = { s0[2], s0[3], s1[2], s1[3] };
        const float dw0[4] = { dp0[0], dp0[1], dp1[0], dp1[1] };
        const float dw1[4] = { dp0[2], dp0[3], dp1[2], dp1[3] };
        float ds_r0[4], ds_r1[4];

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kj = k_arr[j];
            const bool v0 = (t0 < T) && (kj <= t0) && (kj > t0 - W) && (kj <= w_max_s);
            const bool v1 = (t1 < T) && (kj <= t1) && (kj > t1 - W) && (kj <= w_max_s);
            float g0 = 0.0f, g1 = 0.0f;
            if (v0) {
                const float dist = static_cast<float>(t0 - kj);
                if constexpr (EP_MODE == 0) {
                    const float sc_l2 = (qk0[j] * inv_sqrt_dk - decay * dist) * kLog2e;
                    const float w = fast_exp2f(sc_l2 - stat0);
                    const float d_sc = w * (dw0[j] - D0);
                    g0 = d_sc * inv_sqrt_dk;
                    d_decay_local -= d_sc * dist;
                } else {
                    const float rv = qk0[j] * inv_sqrt_dk - decay * dist + b_null_v;
                    if (rv > 0.0f) {
                        const float d_sc = (2.0f * rv * inv_z0) * (dw0[j] - D0);
                        g0 = d_sc * inv_sqrt_dk;
                        d_decay_local -= d_sc * dist;
                        d_bnull_local += d_sc;
                    }
                }
            }
            if (v1) {
                const float dist = static_cast<float>(t1 - kj);
                if constexpr (EP_MODE == 0) {
                    const float sc_l2 = (qk1[j] * inv_sqrt_dk - decay * dist) * kLog2e;
                    const float w = fast_exp2f(sc_l2 - stat1);
                    const float d_sc = w * (dw1[j] - D1);
                    g1 = d_sc * inv_sqrt_dk;
                    d_decay_local -= d_sc * dist;
                } else {
                    const float rv = qk1[j] * inv_sqrt_dk - decay * dist + b_null_v;
                    if (rv > 0.0f) {
                        const float d_sc = (2.0f * rv * inv_z1) * (dw1[j] - D1);
                        g1 = d_sc * inv_sqrt_dk;
                        d_decay_local -= d_sc * dist;
                        d_bnull_local += d_sc;
                    }
                }
            }
            ds_r0[j] = g0;
            ds_r1[j] = g1;
        }

        const float ds_c0[4] = { ds_r0[0], ds_r0[1], ds_r1[0], ds_r1[1] };
        const float ds_c1[4] = { ds_r0[2], ds_r0[3], ds_r1[2], ds_r1[3] };
        uint32_t ds_reg[4];
        pack_f32_16x16_to_a(ds_reg, ds_c0, ds_c1);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            uint32_t kb0[2], kb1[2];
            ldmatrix_b_trans_16x16_swz64(kb0, kb1, &smem.sK[0][0], rs0, dt * 2);
            mma_m16n8k16_bf16(dq_acc[dt * 2 + 0], ds_reg, kb0);
            mma_m16n8k16_bf16(dq_acc[dt * 2 + 1], ds_reg, kb1);
        }
    }

    if constexpr (EP_MODE == 0) {
        if (tid == 0) {
            if (t0 < T) d_bnull_local -= fast_exp2f(b_null_l2 - stat0) * D0;
            if (t1 < T) d_bnull_local -= fast_exp2f(b_null_l2 - stat1) * D1;
        }
    }

    __nv_bfloat16* dq_head = d_q + base_b * stride + h * 64;
    const int q_blk_hi = min(T - 1, q_base + kBR - 1);
    const int max_elig = (m_ep > 0 && n_chunks > 0 && C > 0 && q_blk_hi >= W &&
                          top_land_idx && d_land_k_f32 && d_land_v_f32)
        ? min(n_chunks, (q_blk_hi - W + 1) / C) : 0;

    if (max_elig > 0) {
        /* 100% Tensor-Core Landmark Backward (0 random gathers, 64x fewer global atomics!):
         * Reuse sK[0..63] for land_k, sV[0..63] for land_v,
         * sK[64..127] for s_P[64][64], sV[64..127] for s_dS[64][64]. */
        __syncthreads();
        const int lk_pad_rows = (max_elig + 15) & ~15;
        const __nv_bfloat16* lk_head = land_k + land_base_b * stride + h * 64;
        const __nv_bfloat16* lv_head = land_v + land_base_b * stride + h * 64;
        __nv_bfloat16* s_LK = &smem.sK[0][0];
        __nv_bfloat16* s_LV = &smem.sV[0][0];
        __nv_bfloat16* s_P  = &smem.sK[64][0];
        __nv_bfloat16* s_dS = &smem.sV[64][0];

        load_rows_64_swz(s_LK, lk_head, stride, 0, lk_pad_rows, max_elig);
        load_rows_64_swz(s_LV, lv_head, stride, 0, lk_pad_rows, max_elig);
        zero_rows_64_swz(s_P, kBR);
        zero_rows_64_swz(s_dS, kBR);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        const int half_c = C >> 1;
        const int r0 = warp * 16 + gid;
        const int r1 = r0 + 8;

        /* Step A: compute S_land = Q @ land_k^T and dP_land = dO @ land_v^T via mma.sync.m16n8k16,
         *         then scatter ONLY selected (qr, c) entries into swizzled s_P and s_dS! */
        uint64_t mask0 = 0ull, mask1 = 0ull;
        if (t0 < T && t0 >= W) {
            const size_t mb0 = ((static_cast<size_t>(b) * H_ep + h) * T + t0) * static_cast<size_t>(m_ep);
            for (int a = 0; a < m_ep; ++a) {
                const int c = __ldg(top_land_idx + mb0 + a);
                if (c < 0) break;
                mask0 |= (1ull << c);
            }
        }
        if (t1 < T && t1 >= W) {
            const size_t mb1 = ((static_cast<size_t>(b) * H_ep + h) * T + t1) * static_cast<size_t>(m_ep);
            for (int a = 0; a < m_ep; ++a) {
                const int c = __ldg(top_land_idx + mb1 + a);
                if (c < 0) break;
                mask1 |= (1ull << c);
            }
        }

        for (int c0 = 0; c0 < lk_pad_rows; c0 += 16) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float dp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t kb0[2], kb1[2], vb0[2], vb1[2];
                ldmatrix_b_nt_16x16_swz64(kb0, kb1, s_LK, c0, kt * 2);
                ldmatrix_b_nt_16x16_swz64(vb0, vb1, s_LV, c0, kt * 2);
                mma_m16n8k16_bf16(s0, q_reg[kt], kb0);
                mma_m16n8k16_bf16(s1, q_reg[kt], kb1);
                mma_m16n8k16_bf16(dp0, do_reg[kt], vb0);
                mma_m16n8k16_bf16(dp1, do_reg[kt], vb1);
            }
            const int ca = c0 + tid * 2;
            const int cb = c0 + 8 + tid * 2;
            const int c_arr[4] = { ca, ca + 1, cb, cb + 1 };
            const float qk0[4] = { s0[0], s0[1], s1[0], s1[1] };
            const float qk1[4] = { s0[2], s0[3], s1[2], s1[3] };
            const float dw0[4] = { dp0[0], dp0[1], dp1[0], dp1[1] };
            const float dw1[4] = { dp0[2], dp0[3], dp1[2], dp1[3] };
            float ds_r0[4], ds_r1[4];

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int cc = c_arr[j];
                float p0v = 0.0f, g0v = 0.0f, p1v = 0.0f, g1v = 0.0f;
                if (cc < max_elig) {
                    const float pos_c = static_cast<float>(cc * C + half_c);
                    if ((mask0 >> cc) & 1ull) {
                        const float dist = static_cast<float>(t0) - pos_c;
                        if constexpr (EP_MODE == 0) {
                            const float sc_l2 = (qk0[j] * inv_sqrt_dk - decay * dist) * kLog2e;
                            p0v = fast_exp2f(sc_l2 - stat0);
                            const float d_sc = p0v * (dw0[j] - D0);
                            g0v = d_sc * inv_sqrt_dk;
                            d_decay_local -= d_sc * dist;
                        } else {
                            const float rv = qk0[j] * inv_sqrt_dk - decay * dist + b_null_v;
                            if (rv > 0.0f) {
                                p0v = (rv * rv) * inv_z0;
                                const float d_sc = (2.0f * rv * inv_z0) * (dw0[j] - D0);
                                g0v = d_sc * inv_sqrt_dk;
                                d_decay_local -= d_sc * dist;
                                d_bnull_local += d_sc;
                            }
                        }
                        const int c8_swz0 = (cc >> 3) ^ (r0 & 7);
                        s_P[r0 * 64 + ((c8_swz0 << 3) | (cc & 7))] = __float2bfloat16_rn(p0v);
                        s_dS[r0 * 64 + ((c8_swz0 << 3) | (cc & 7))] = __float2bfloat16_rn(g0v);
                    }
                    if ((mask1 >> cc) & 1ull) {
                        const float dist = static_cast<float>(t1) - pos_c;
                        if constexpr (EP_MODE == 0) {
                            const float sc_l2 = (qk1[j] * inv_sqrt_dk - decay * dist) * kLog2e;
                            p1v = fast_exp2f(sc_l2 - stat1);
                            const float d_sc = p1v * (dw1[j] - D1);
                            g1v = d_sc * inv_sqrt_dk;
                            d_decay_local -= d_sc * dist;
                        } else {
                            const float rv = qk1[j] * inv_sqrt_dk - decay * dist + b_null_v;
                            if (rv > 0.0f) {
                                p1v = (rv * rv) * inv_z1;
                                const float d_sc = (2.0f * rv * inv_z1) * (dw1[j] - D1);
                                g1v = d_sc * inv_sqrt_dk;
                                d_decay_local -= d_sc * dist;
                                d_bnull_local += d_sc;
                            }
                        }
                        const int c8_swz1 = (cc >> 3) ^ (r1 & 7);
                        s_P[r1 * 64 + ((c8_swz1 << 3) | (cc & 7))] = __float2bfloat16_rn(p1v);
                        s_dS[r1 * 64 + ((c8_swz1 << 3) | (cc & 7))] = __float2bfloat16_rn(g1v);
                    }
                }
                ds_r0[j] = g0v;
                ds_r1[j] = g1v;
            }
            /* Accumulate dQ_land += dS_land_tile @ land_k_tile directly into dq_acc! */
            const float ds_c0[4] = { ds_r0[0], ds_r0[1], ds_r1[0], ds_r1[1] };
            const float ds_c1[4] = { ds_r0[2], ds_r0[3], ds_r1[2], ds_r1[3] };
            uint32_t ds_reg[4];
            pack_f32_16x16_to_a(ds_reg, ds_c0, ds_c1);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                uint32_t kb0[2], kb1[2];
                ldmatrix_b_trans_16x16_swz64(kb0, kb1, s_LK, c0, dt * 2);
                mma_m16n8k16_bf16(dq_acc[dt * 2 + 0], ds_reg, kb0);
                mma_m16n8k16_bf16(dq_acc[dt * 2 + 1], ds_reg, kb1);
            }
        }
        /* Synchronize before overwriting dead s_LK/s_LV with Q_tile/dO_tile for d_land_k / d_land_v! */
        __syncthreads();
        load_rows_64_swz(s_LK, q_head, stride, q_base, kBR, q_base + q_load_rows);
        load_rows_64_swz(s_LV, do_head, stride, q_base, kBR, q_base + q_load_rows);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        /* Each warp owns 16 landmark rows c0 = warp * 16 (4 warps x 16 = all 64 landmarks in parallel!). */
        const int c0 = warp * 16;
        if (c0 < max_elig) {
            float dlk[8][4], dlv[8][4];
            #pragma unroll
            for (int d8 = 0; d8 < 8; ++d8) {
                dlk[d8][0] = 0.0f; dlk[d8][1] = 0.0f; dlk[d8][2] = 0.0f; dlk[d8][3] = 0.0f;
                dlv[d8][0] = 0.0f; dlv[d8][1] = 0.0f; dlv[d8][2] = 0.0f; dlv[d8][3] = 0.0f;
            }
            for (int qr0 = 0; qr0 < kBR; qr0 += 16) {
                uint32_t dsa[4], pa[4];
                ldmatrix_a_trans_16x16_swz64(dsa, s_dS, qr0, c0 >> 3);
                ldmatrix_a_trans_16x16_swz64(pa,  s_P,  qr0, c0 >> 3);
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    uint32_t qb0[2], qb1[2], dob0[2], dob1[2];
                    ldmatrix_b_trans_16x16_swz64(qb0,  qb1,  s_LK, qr0, dt * 2);
                    ldmatrix_b_trans_16x16_swz64(dob0, dob1, s_LV, qr0, dt * 2);
                    mma_m16n8k16_bf16(dlk[dt * 2 + 0], dsa, qb0);
                    mma_m16n8k16_bf16(dlk[dt * 2 + 1], dsa, qb1);
                    mma_m16n8k16_bf16(dlv[dt * 2 + 0], pa,  dob0);
                    mma_m16n8k16_bf16(dlv[dt * 2 + 1], pa,  dob1);
                }
            }
            const int lc0 = c0 + gid;
            const int lc1 = lc0 + 8;
            if (lc0 < max_elig) {
                const size_t loff0 = (land_base_b + lc0) * stride + h * 64;
                #pragma unroll
                for (int d8 = 0; d8 < 8; ++d8) {
                    const int col = d8 * 8 + tid * 2;
                    if (dlk[d8][0] != 0.0f || dlk[d8][1] != 0.0f) red_global_add_f32x2(d_land_k_f32 + loff0 + col, dlk[d8][0], dlk[d8][1]);
                    if (dlv[d8][0] != 0.0f || dlv[d8][1] != 0.0f) red_global_add_f32x2(d_land_v_f32 + loff0 + col, dlv[d8][0], dlv[d8][1]);
                }
            }
            if (lc1 < max_elig) {
                const size_t loff1 = (land_base_b + lc1) * stride + h * 64;
                #pragma unroll
                for (int d8 = 0; d8 < 8; ++d8) {
                    const int col = d8 * 8 + tid * 2;
                    if (dlk[d8][2] != 0.0f || dlk[d8][3] != 0.0f) red_global_add_f32x2(d_land_k_f32 + loff1 + col, dlk[d8][2], dlk[d8][3]);
                    if (dlv[d8][2] != 0.0f || dlv[d8][3] != 0.0f) red_global_add_f32x2(d_land_v_f32 + loff1 + col, dlv[d8][2], dlv[d8][3]);
                }
            }
        }
    }

    if (t0 < T) {
        #pragma unroll
        for (int d8 = 0; d8 < 8; ++d8) {
            *reinterpret_cast<uint32_t*>(dq_head + static_cast<size_t>(t0) * stride + d8 * 8 + tid * 2) =
                pack_bf16x2(dq_acc[d8][0], dq_acc[d8][1]);
        }
    }
    if (t1 < T) {
        #pragma unroll
        for (int d8 = 0; d8 < 8; ++d8) {
            *reinterpret_cast<uint32_t*>(dq_head + static_cast<size_t>(t1) * stride + d8 * 8 + tid * 2) =
                pack_bf16x2(dq_acc[d8][2], dq_acc[d8][3]);
        }
    }

    d_decay_local = warp_reduce_sum(d_decay_local);
    d_bnull_local = warp_reduce_sum(d_bnull_local);
    if (lane == 0) {
        s_d_decay[warp] = d_decay_local;
        s_d_bnull[warp] = d_bnull_local;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const float tot_d = (s_d_decay[0] + s_d_decay[1]) + (s_d_decay[2] + s_d_decay[3]);
        const float tot_b = (s_d_bnull[0] + s_d_bnull[1]) + (s_d_bnull[2] + s_d_bnull[3]);
        if (tot_d != 0.0f) red_global_add_f32(&d_log_decay[h], tot_d * decay);
        if (tot_b != 0.0f) red_global_add_f32(&d_b_null[h], tot_b);
    }
}

/* ============================================================================
 * 3. Tensor-Core Sub-Quadratic Local-Window Backward dK + dV (d_k=d_v=64, W<=64)
 *    ZERO atomics on dK_win / dV_win (direct coalesced FP32 float2 +=!).
 *    Static SMEM = 33 KB (<= 48 KB -> 3 CTAs/SM max smem on sm_120a).
 * ============================================================================ */
template <int EP_MODE>
__global__ void __launch_bounds__(kThreads, 3) k_qv7_ep_bwd_dkv_d64_tc(
    int B, int T, int H_ep, int W,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    const float* __restrict__ lse_or_z,
    const float* __restrict__ D_buf,
    const __nv_bfloat16* __restrict__ d_out_r,
    float* __restrict__ d_k_f32,
    float* __restrict__ d_v_f32
) {
    struct __align__(16) SmemEpBwdDkv {
        __nv_bfloat16 sQ[128][64];  /* 16,384 B (prologue: sK[64][64]) */
        __nv_bfloat16 sdO[128][64]; /* 16,384 B (prologue: sV[64][64]) */
    };
    __shared__ SmemEpBwdDkv smem;
    static_assert(sizeof(SmemEpBwdDkv) == 32768, "EpBwdDkv static smem must be 32 KB (3 CTAs/SM!)");

    const int j_base = static_cast<int>(blockIdx.x) * kBC;
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    if (b >= B || h >= H_ep) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int j_warp0 = j_base + warp * 16;
    const int j0 = j_warp0 + gid;
    const int j1 = j0 + 8;

    const size_t stride = static_cast<size_t>(H_ep) * 64u;
    const size_t base_b = static_cast<size_t>(b) * T;
    const size_t base_bh = (static_cast<size_t>(b) * H_ep + h) * T;
    const __nv_bfloat16* q_head = q + base_b * stride + h * 64;
    const __nv_bfloat16* do_head = d_out_r + base_b * stride + h * 64;
    const __nv_bfloat16* k_head = k + base_b * stride + h * 64;
    const __nv_bfloat16* v_head = v + base_b * stride + h * 64;

    constexpr float inv_sqrt_dk = 0.125f;
    const float decay = expf(log_decay[h]);
    const float b_null_v = b_null[h];

    /* Prologue: load K, V for [j_base .. j_base+63] into regs via sQ/sdO aliases. */
    const int kv_rows = min(kBC, max(0, T - j_base));
    load_rows_64_swz(&smem.sQ[0][0], k_head, stride, j_base, kBC, j_base + kv_rows);
    load_rows_64_swz(&smem.sdO[0][0], v_head, stride, j_base, kBC, j_base + kv_rows);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t k_reg[4][4], v_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        ldmatrix_a_16x16_swz64(k_reg[kt], &smem.sQ[0][0], warp * 16, kt * 2);
        ldmatrix_a_16x16_swz64(v_reg[kt], &smem.sdO[0][0], warp * 16, kt * 2);
    }
    __syncthreads();

    /* Load Q, dO, stat, D for [q_lo .. q_hi]. */
    const int q_lo = j_base;
    const int q_hi = min(T - 1, j_base + kBC - 1 + W - 1);
    const int q_len = (q_hi >= q_lo) ? (q_hi - q_lo + 1) : 0;
    const int q_pad = (q_len + 15) & ~15;
    load_rows_64_swz(&smem.sQ[0][0], q_head, stride, q_lo, q_pad, q_lo + q_len);
    load_rows_64_swz(&smem.sdO[0][0], do_head, stride, q_lo, q_pad, q_lo + q_len);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float dk_acc[8][4], dv_acc[8][4];
    #pragma unroll
    for (int d8 = 0; d8 < 8; ++d8) {
        dk_acc[d8][0] = 0.0f; dk_acc[d8][1] = 0.0f;
        dk_acc[d8][2] = 0.0f; dk_acc[d8][3] = 0.0f;
        dv_acc[d8][0] = 0.0f; dv_acc[d8][1] = 0.0f;
        dv_acc[d8][2] = 0.0f; dv_acc[d8][3] = 0.0f;
    }

    const int rel_start = warp * 16;
    const int rel_end = min(q_len - 1, warp * 16 + 15 + W - 1);

    for (int rt0 = rel_start; rt0 <= rel_end; rt0 += 16) {
        float st0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float st1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dpt0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dpt1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t qb0[2], qb1[2], dob0[2], dob1[2];
            ldmatrix_b_nt_16x16_swz64(qb0, qb1, &smem.sQ[0][0], rt0, kt * 2);
            ldmatrix_b_nt_16x16_swz64(dob0, dob1, &smem.sdO[0][0], rt0, kt * 2);
            mma_m16n8k16_bf16(st0, k_reg[kt], qb0);
            mma_m16n8k16_bf16(st1, k_reg[kt], qb1);
            mma_m16n8k16_bf16(dpt0, v_reg[kt], dob0);
            mma_m16n8k16_bf16(dpt1, v_reg[kt], dob1);
        }

        const int ra = rt0 + tid * 2;
        const int rb = rt0 + 8 + tid * 2;
        const int r_arr[4] = { ra, ra + 1, rb, rb + 1 };
        const float qk0[4] = { st0[0], st0[1], st1[0], st1[1] };
        const float qk1[4] = { st0[2], st0[3], st1[2], st1[3] };
        const float dw0[4] = { dpt0[0], dpt0[1], dpt1[0], dpt1[1] };
        const float dw1[4] = { dpt0[2], dpt0[3], dpt1[2], dpt1[3] };
        float p_r0[4], p_r1[4], ds_r0[4], ds_r1[4];

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int rr = r_arr[c];
            const int t = q_lo + rr;
            const bool t_ok = (rr < q_len) && (t < T);
            const float st_raw = t_ok ? __ldg(lse_or_z + base_bh + t) : 1.0f;
            const float st_v = (t_ok && EP_MODE == 0) ? (st_raw * kLog2e) : st_raw;
            const float D_v = t_ok ? __ldg(D_buf + base_bh + t) : 0.0f;
            const float inv_z = (EP_MODE == 1) ? (1.0f / st_v) : 0.0f;

            float w0 = 0.0f, g0 = 0.0f;
            if (t_ok && j0 < T && t >= j0 && t < j0 + W) {
                const float dist = static_cast<float>(t - j0);
                if constexpr (EP_MODE == 0) {
                    const float sc_l2 = (qk0[c] * inv_sqrt_dk - decay * dist) * kLog2e;
                    w0 = fast_exp2f(sc_l2 - st_v);
                    g0 = w0 * (dw0[c] - D_v) * inv_sqrt_dk;
                } else {
                    const float rv = qk0[c] * inv_sqrt_dk - decay * dist + b_null_v;
                    if (rv > 0.0f) {
                        w0 = (rv * rv) * inv_z;
                        g0 = (2.0f * rv * inv_z) * (dw0[c] - D_v) * inv_sqrt_dk;
                    }
                }
            }
            float w1 = 0.0f, g1 = 0.0f;
            if (t_ok && j1 < T && t >= j1 && t < j1 + W) {
                const float dist = static_cast<float>(t - j1);
                if constexpr (EP_MODE == 0) {
                    const float sc_l2 = (qk1[c] * inv_sqrt_dk - decay * dist) * kLog2e;
                    w1 = fast_exp2f(sc_l2 - st_v);
                    g1 = w1 * (dw1[c] - D_v) * inv_sqrt_dk;
                } else {
                    const float rv = qk1[c] * inv_sqrt_dk - decay * dist + b_null_v;
                    if (rv > 0.0f) {
                        w1 = (rv * rv) * inv_z;
                        g1 = (2.0f * rv * inv_z) * (dw1[c] - D_v) * inv_sqrt_dk;
                    }
                }
            }
            p_r0[c] = w0;  p_r1[c] = w1;
            ds_r0[c] = g0; ds_r1[c] = g1;
        }

        const float pt_c0[4] = { p_r0[0], p_r0[1], p_r1[0], p_r1[1] };
        const float pt_c1[4] = { p_r0[2], p_r0[3], p_r1[2], p_r1[3] };
        const float dst_c0[4] = { ds_r0[0], ds_r0[1], ds_r1[0], ds_r1[1] };
        const float dst_c1[4] = { ds_r0[2], ds_r0[3], ds_r1[2], ds_r1[3] };
        uint32_t pt_reg[4], dst_reg[4];
        pack_f32_16x16_to_a(pt_reg, pt_c0, pt_c1);
        pack_f32_16x16_to_a(dst_reg, dst_c0, dst_c1);

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            uint32_t qb0[2], qb1[2], dob0[2], dob1[2];
            ldmatrix_b_trans_16x16_swz64(dob0, dob1, &smem.sdO[0][0], rt0, dt * 2);
            ldmatrix_b_trans_16x16_swz64(qb0, qb1, &smem.sQ[0][0], rt0, dt * 2);
            mma_m16n8k16_bf16(dv_acc[dt * 2 + 0], pt_reg, dob0);
            mma_m16n8k16_bf16(dv_acc[dt * 2 + 1], pt_reg, dob1);
            mma_m16n8k16_bf16(dk_acc[dt * 2 + 0], dst_reg, qb0);
            mma_m16n8k16_bf16(dk_acc[dt * 2 + 1], dst_reg, qb1);
        }
    }

    float* dk_head = d_k_f32 + base_b * stride + h * 64;
    float* dv_head = d_v_f32 + base_b * stride + h * 64;
    if (j0 < T) {
        const size_t off0 = static_cast<size_t>(j0) * stride;
        #pragma unroll
        for (int d8 = 0; d8 < 8; ++d8) {
            float2* pk = reinterpret_cast<float2*>(dk_head + off0 + d8 * 8 + tid * 2);
            float2* pv = reinterpret_cast<float2*>(dv_head + off0 + d8 * 8 + tid * 2);
            float2 ok = *pk, ov = *pv;
            ok.x += dk_acc[d8][0]; ok.y += dk_acc[d8][1];
            ov.x += dv_acc[d8][0]; ov.y += dv_acc[d8][1];
            *pk = ok;
            *pv = ov;
        }
    }
    if (j1 < T) {
        const size_t off1 = static_cast<size_t>(j1) * stride;
        #pragma unroll
        for (int d8 = 0; d8 < 8; ++d8) {
            float2* pk = reinterpret_cast<float2*>(dk_head + off1 + d8 * 8 + tid * 2);
            float2* pv = reinterpret_cast<float2*>(dv_head + off1 + d8 * 8 + tid * 2);
            float2 ok = *pk, ov = *pv;
            ok.x += dk_acc[d8][2]; ok.y += dk_acc[d8][3];
            ov.x += dv_acc[d8][2]; ov.y += dv_acc[d8][3];
            *pk = ok;
            *pv = ov;
        }
    }
}

} /* namespace qv7_ep */

#endif /* QUARTZ_V7_EP_TC_CUH */
