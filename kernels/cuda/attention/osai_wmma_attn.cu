#include "osai_advanced.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

constexpr float kLog2e = 1.44269504088896340736f;
constexpr float kLn2   = 0.69314718055994530942f;

/* ===========================================================================
 * Low-level PTX helpers for sm_80+ / sm_90a (Hopper) / sm_120a (Blackwell)
 *   - cp.async.cg.shared.global (16B async copy with hardware zero-fill)
 *   - XOR-swizzled shared memory (c8 ^ (r & 7), zero bank conflicts for DH=64/128)
 *   - ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16
 *   - mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
 *   - ex2.approx.ftz.f32 (single-instruction base-2 exponential)
 * =========================================================================== */

__device__ __forceinline__ uint32_t smem_u32addr(const void* smem_ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
}

__device__ __forceinline__ void cp_async_16b_zero(void* smem_ptr, const void* gmem_ptr, int valid) {
    const uint32_t saddr = smem_u32addr(smem_ptr);
    const int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t saddr = smem_u32addr(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(saddr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    /* PTX cvt.rn.bf16x2.f32 d, a, b packs a -> bits[31:16], b -> bits[15:0]. */
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
}

template <int DH>
__device__ __forceinline__ void ldmatrix_a_16x16_swz(
    uint32_t (&a)[4],
    const __nv_bfloat16* smem_base,
    int row0,
    int col0_8
) {
    const int lane = threadIdx.x & 31;
    const int r = row0 + (lane & 15);
    const int c8 = (col0_8 + (lane >> 4)) ^ (r & 7);
    const uint32_t addr = smem_u32addr(smem_base + r * DH + (c8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr)
    );
}

template <int DH>
__device__ __forceinline__ void ldmatrix_b_nt_16x16_swz(
    uint32_t (&b0)[2],
    uint32_t (&b1)[2],
    const __nv_bfloat16* smem_base,
    int n_row0,
    int k_col0_8
) {
    const int lane = threadIdx.x & 31;
    const int n = n_row0 + (lane & 7) + ((lane >> 4) << 3);
    const int k8 = (k_col0_8 + ((lane >> 3) & 1)) ^ (n & 7);
    const uint32_t addr = smem_u32addr(smem_base + n * DH + (k8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
}

template <int DH>
__device__ __forceinline__ void ldmatrix_b_trans_16x16_swz(
    uint32_t (&b0)[2],
    uint32_t (&b1)[2],
    const __nv_bfloat16* smem_base,
    int k_row0,
    int n_col0_8
) {
    const int lane = threadIdx.x & 31;
    const int k = k_row0 + (lane & 15);
    const int n8 = (n_col0_8 + (lane >> 4)) ^ (k & 7);
    const uint32_t addr = smem_u32addr(smem_base + k * DH + (n8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
}

/* Compile-time ALIGNED flag eliminates per-pointer runtime flags & register spills. */
template <int ROWS, int DH, int THREADS, bool FULL_TILE, bool ALIGNED>
__device__ __forceinline__ void load_tile_swz(
    __nv_bfloat16* __restrict__ smem_tile,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int T
) {
    static_assert((DH == 64) || (DH == 128), "DH must be 64 or 128");
    if constexpr (ALIGNED) {
        constexpr int VEC_PER_ROW = DH / 8;
        constexpr int TOTAL_VEC = ROWS * VEC_PER_ROW;
        if constexpr (FULL_TILE) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += THREADS) {
                const int r = idx / VEC_PER_ROW;
                const int c8 = idx & (VEC_PER_ROW - 1);
                const int c8_swz = c8 ^ (r & 7);
                const void* gptr = src_base + (size_t)(row0 + r) * row_stride + (c8 << 3);
                cp_async_16b(smem_tile + r * DH + (c8_swz << 3), gptr);
            }
        } else {
            #pragma unroll
            for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += THREADS) {
                const int r = idx / VEC_PER_ROW;
                const int c8 = idx & (VEC_PER_ROW - 1);
                const int g_r = row0 + r;
                const int valid = (g_r < T) ? 1 : 0;
                const int c8_swz = c8 ^ (r & 7);
                const void* gptr = valid
                    ? static_cast<const void*>(src_base + (size_t)g_r * row_stride + (c8 << 3))
                    : static_cast<const void*>(src_base);
                cp_async_16b_zero(smem_tile + r * DH + (c8_swz << 3), gptr, valid);
            }
        }
    } else {
        constexpr int TOTAL_ELEM = ROWS * DH;
        const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
        for (int idx = threadIdx.x; idx < TOTAL_ELEM; idx += THREADS) {
            const int r = idx / DH;
            const int c = idx & (DH - 1);
            const int c8_swz = (c >> 3) ^ (r & 7);
            const int g_r = row0 + r;
            smem_tile[r * DH + (c8_swz << 3) + (c & 7)] =
                (FULL_TILE || (g_r < T)) ? src_base[(size_t)g_r * row_stride + c] : zero;
        }
    }
}

/* Split-loads [ROWS, 128] into lo [ROWS, 64] and hi [ROWS, 64] XOR-swizzled tiles. */
template <int ROWS, int THREADS, bool FULL_TILE, bool ALIGNED>
__device__ __forceinline__ void load_tile_128_split_swz(
    __nv_bfloat16* __restrict__ smem_lo,
    __nv_bfloat16* __restrict__ smem_hi,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int T
) {
    if constexpr (ALIGNED) {
        constexpr int VEC_PER_ROW = 16;
        constexpr int TOTAL_VEC = ROWS * VEC_PER_ROW;
        if constexpr (FULL_TILE) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += THREADS) {
                const int r = idx / VEC_PER_ROW;
                const int c8 = idx & (VEC_PER_ROW - 1);
                const int is_hi = c8 >> 3;
                const int c8_swz = (c8 & 7) ^ (r & 7);
                __nv_bfloat16* dst = (is_hi ? smem_hi : smem_lo) + r * 64 + (c8_swz << 3);
                cp_async_16b(dst, src_base + (size_t)(row0 + r) * row_stride + (c8 << 3));
            }
        } else {
            #pragma unroll
            for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += THREADS) {
                const int r = idx / VEC_PER_ROW;
                const int c8 = idx & (VEC_PER_ROW - 1);
                const int g_r = row0 + r;
                const int valid = (g_r < T) ? 1 : 0;
                const int is_hi = c8 >> 3;
                const int c8_swz = (c8 & 7) ^ (r & 7);
                __nv_bfloat16* dst = (is_hi ? smem_hi : smem_lo) + r * 64 + (c8_swz << 3);
                const void* gptr = valid
                    ? static_cast<const void*>(src_base + (size_t)g_r * row_stride + (c8 << 3))
                    : static_cast<const void*>(src_base);
                cp_async_16b_zero(dst, gptr, valid);
            }
        }
    } else {
        constexpr int TOTAL_ELEM = ROWS * 128;
        const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
        for (int idx = threadIdx.x; idx < TOTAL_ELEM; idx += THREADS) {
            const int r = idx / 128;
            const int c = idx & 127;
            const int is_hi = c >> 6;
            const int c_local = c & 63;
            const int c8_swz = (c_local >> 3) ^ (r & 7);
            const int g_r = row0 + r;
            __nv_bfloat16* dst = (is_hi ? smem_hi : smem_lo) + r * 64 + (c8_swz << 3) + (c_local & 7);
            *dst = (FULL_TILE || (g_r < T)) ? src_base[(size_t)g_r * row_stride + c] : zero;
        }
    }
}

__device__ __forceinline__ float dot8_bf16_int4(const int4 a, const int4 b) {
    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 af = __bfloat1622float2(ap[i]);
        const float2 bf = __bfloat1622float2(bp[i]);
        acc = fmaf(af.x, bf.x, acc);
        acc = fmaf(af.y, bf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float row_dot_unaligned(
    const __nv_bfloat16* __restrict__ o_row,
    const __nv_bfloat16* __restrict__ do_row,
    int dh,
    int lane_in_row,
    int threads_per_row
) {
    float acc = 0.0f;
    for (int d = lane_in_row; d < dh; d += threads_per_row) {
        acc = fmaf(__bfloat162float(o_row[d]), __bfloat162float(do_row[d]), acc);
    }
    return acc;
}

template <int ROWS, int DH, int THREADS, bool ALIGNED>
__device__ __forceinline__ void compute_sD_sLSE(
    float* __restrict__ sD,
    float* __restrict__ sLSE,
    const __nv_bfloat16* __restrict__ sdO_swz,
    const __nv_bfloat16* __restrict__ o_head,
    const __nv_bfloat16* __restrict__ do_head,
    const float* __restrict__ lse_head,
    size_t o_row_stride,
    int q0,
    int T
) {
    static_assert((DH == 64) || (DH == 128), "DH must be 64 or 128");
    constexpr int THREADS_PER_ROW = DH / 8;
    constexpr int ROWS_PER_ITER = THREADS / THREADS_PER_ROW;
    const int lane_in_row = threadIdx.x & (THREADS_PER_ROW - 1);
    const int sub_row = threadIdx.x / THREADS_PER_ROW;

    #pragma unroll
    for (int base_r = 0; base_r < ROWS; base_r += ROWS_PER_ITER) {
        const int r = base_r + sub_row;
        const int g_q = q0 + r;
        float acc = 0.0f;
        if (g_q < T) {
            if constexpr (ALIGNED) {
                const int c8_swz = lane_in_row ^ (r & 7);
                const int4 dv = *reinterpret_cast<const int4*>(sdO_swz + r * DH + (c8_swz << 3));
                const int4 ov = __ldg(reinterpret_cast<const int4*>(
                    o_head + (size_t)g_q * o_row_stride + (lane_in_row << 3)));
                acc = dot8_bf16_int4(ov, dv);
            } else {
                acc = row_dot_unaligned(
                    o_head + (size_t)g_q * o_row_stride,
                    do_head + (size_t)g_q * o_row_stride,
                    DH, lane_in_row, THREADS_PER_ROW
                );
            }
        }
        #pragma unroll
        for (int off = THREADS_PER_ROW / 2; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane_in_row == 0) {
            sD[r] = acc;
        }
    }

    if (threadIdx.x < ROWS) {
        const int g_q = q0 + threadIdx.x;
        sLSE[threadIdx.x] = (g_q < T) ? (__ldg(lse_head + g_q) * kLog2e) : 0.0f;
    }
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

template <bool ALIGNED>
__device__ __forceinline__ void store_bf16_pair(__nv_bfloat16* dst, float v0, float v1) {
    if constexpr (ALIGNED) {
        *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(v0, v1);
    } else {
        dst[0] = __float2bfloat16_rn(v0);
        dst[1] = __float2bfloat16_rn(v1);
    }
}

__device__ __forceinline__ void atomic_add_bf16_pair(__nv_bfloat16* dst, float v0, float v1) {
#if __CUDA_ARCH__ >= 900
    const uint32_t pk = pack_bf16x2(v0, v1);
    asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;\n" :: "l"(dst), "r"(pk) : "memory");
#else
    atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst), __floats2bfloat162_rn(v0, v1));
#endif
}

/* ===========================================================================
 * Forward Kernel: PTX mma.sync.m16n8k16 Causal GQA FlashAttention-2
 *
 *   - 4 warps (128 threads), BR=64 query rows (16 Q-rows/warp), BC=32
 *   - Dh=64 : 16 KB static smem, 128 regs, 0 spills, 4 CTAs/SM (16 warps/SM)
 *   - Dh=128: 32 KB static smem, 168 regs, 0 spills, 3 CTAs/SM (12 warps/SM)
 *   - Q, O, S, P, m, l all 100% register-resident (ZERO smem round-trips!)
 *   - Unscaled running row-max m + fused fmaf + ex2.approx.ftz.f32
 *   - Warp-uniform skip when m did not increase (skips O rescale FMULs)
 *   - L2-friendly LPT causal grid: (cdiv(T, BR), H, B), q_tile descending
 * =========================================================================== */
template <int DH, int BC, int MIN_BLOCKS, bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? MIN_BLOCKS : 1) k_flash_attn_ptx_fwd(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O_bthd,
    float* __restrict__ lse_out,
    int T, int H, int Hkv
) {
    constexpr int THREADS = 128;
    constexpr int BR = 64;
    constexpr int NT_D = DH / 16;
    constexpr int NT_D8 = DH / 8;
    constexpr int NT_C8 = BC / 8;
    constexpr int NT_C16 = BC / 16;

    struct __align__(16) SmemFwd {
        __nv_bfloat16 sK[2][BC][DH];
        __nv_bfloat16 sV[2][BC][DH];
    };
    __shared__ SmemFwd smem;
    static_assert(sizeof(SmemFwd) <= 49152, "Forward static smem must be <= 48 KB");
    static_assert(sizeof(smem.sK) >= (size_t)BR * DH * sizeof(__nv_bfloat16),
                  "sK[2] must hold prologue sQ[BR][DH]");

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int q_tile = (gridDim.z - 1) - blockIdx.z;
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;
    const int g_q0 = q_warp0 + gid;
    const int g_q1 = g_q0 + 8;

    const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;

    __nv_bfloat16* sQ_alias = &smem.sK[0][0][0];
    if (q0 + BR <= T) {
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sQ_alias, q_head, (size_t)DH, q0, T);
    } else {
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sQ_alias, q_head, (size_t)DH, q0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t q_reg[NT_D][4];
    #pragma unroll
    for (int kt = 0; kt < NT_D; ++kt) {
        ldmatrix_a_16x16_swz<DH>(q_reg[kt], sQ_alias, warp * 16, kt * 2);
    }
    __syncthreads();

    float o_acc[NT_D8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_D8; ++d8) {
        o_acc[d8][0] = 0.0f; o_acc[d8][1] = 0.0f;
        o_acc[d8][2] = 0.0f; o_acc[d8][3] = 0.0f;
    }
    float m_r0 = -1e30f;
    float m_r1 = -1e30f;
    float l_r0 = 0.0f;
    float l_r1 = 0.0f;

    const float scale_log2 = rsqrtf((float)DH) * kLog2e;
    const int max_k = min(T, q0 + BR);
    const int num_k_tiles = (max_k + BC - 1) / BC;

    if (num_k_tiles > 0) {
        if (BC <= T) {
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[0][0][0], k_head, (size_t)DH, 0, T);
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[0][0][0], v_head, (size_t)DH, 0, T);
        } else {
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[0][0][0], k_head, (size_t)DH, 0, T);
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[0][0][0], v_head, (size_t)DH, 0, T);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    const bool warp_has_q = (q_warp0 < T);

    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int cur = kt_idx & 1;
        const int nxt = cur ^ 1;
        const int k0 = kt_idx * BC;

        if (kt_idx + 1 < num_k_tiles) {
            const int k_nxt = k0 + BC;
            if (k_nxt + BC <= T) {
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[nxt][0][0], k_head, (size_t)DH, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[nxt][0][0], v_head, (size_t)DH, k_nxt, T);
            } else {
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[nxt][0][0], k_head, (size_t)DH, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[nxt][0][0], v_head, (size_t)DH, k_nxt, T);
            }
            cp_async_commit();
        }

        if (warp_has_q && k0 <= q_warp0 + 15) {
            const __nv_bfloat16* sK_cur = &smem.sK[cur][0][0];
            const __nv_bfloat16* sV_cur = &smem.sV[cur][0][0];

            float s_acc[NT_C8][4];
            #pragma unroll
            for (int n8 = 0; n8 < NT_C8; ++n8) {
                s_acc[n8][0] = 0.0f; s_acc[n8][1] = 0.0f;
                s_acc[n8][2] = 0.0f; s_acc[n8][3] = 0.0f;
            }

            #pragma unroll
            for (int n16 = 0; n16 < NT_C16; ++n16) {
                #pragma unroll
                for (int kt = 0; kt < NT_D; ++kt) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x16_swz<DH>(b0, b1, sK_cur, n16 * 16, kt * 2);
                    mma_m16n8k16_bf16(s_acc[n16 * 2 + 0], q_reg[kt], b0);
                    mma_m16n8k16_bf16(s_acc[n16 * 2 + 1], q_reg[kt], b1);
                }
            }

            const bool full_tile = (q_warp0 + 15 < T) && (k0 + BC <= q_warp0);
            float tile_max0 = -1e30f;
            float tile_max1 = -1e30f;

            if (full_tile) {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[n8][0], s_acc[n8][1]));
                    tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[n8][2], s_acc[n8][3]));
                }
            } else {
                const bool q0_ok = (g_q0 < T);
                const bool q1_ok = (g_q1 < T);
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int gk0 = k0 + n8 * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    s_acc[n8][0] = (q0_ok && k0_ok && gk0 <= g_q0) ? s_acc[n8][0] : -1e30f;
                    s_acc[n8][1] = (q0_ok && k1_ok && gk1 <= g_q0) ? s_acc[n8][1] : -1e30f;
                    s_acc[n8][2] = (q1_ok && k0_ok && gk0 <= g_q1) ? s_acc[n8][2] : -1e30f;
                    s_acc[n8][3] = (q1_ok && k1_ok && gk1 <= g_q1) ? s_acc[n8][3] : -1e30f;
                    tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[n8][0], s_acc[n8][1]));
                    tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[n8][2], s_acc[n8][3]));
                }
            }

            tile_max0 = reduce_max_quad(tile_max0);
            tile_max1 = reduce_max_quad(tile_max1);

            const float m_new0 = (tile_max0 > -1e29f) ? fmaxf(m_r0, tile_max0) : m_r0;
            const float m_new1 = (tile_max1 > -1e29f) ? fmaxf(m_r1, tile_max1) : m_r1;
            const bool need_rescale = (m_new0 > m_r0) || (m_new1 > m_r1);
            if (__any_sync(0xffffffffu, need_rescale)) {
                const float alpha0 = (m_r0 > -1e29f) ? fast_exp2f((m_r0 - m_new0) * scale_log2) : 0.0f;
                const float alpha1 = (m_r1 > -1e29f) ? fast_exp2f((m_r1 - m_new1) * scale_log2) : 0.0f;
                l_r0 *= alpha0;
                l_r1 *= alpha1;
                #pragma unroll
                for (int d8 = 0; d8 < NT_D8; ++d8) {
                    o_acc[d8][0] *= alpha0;
                    o_acc[d8][1] *= alpha0;
                    o_acc[d8][2] *= alpha1;
                    o_acc[d8][3] *= alpha1;
                }
            }
            m_r0 = m_new0;
            m_r1 = m_new1;
            const float m_new0_log2 = m_r0 * scale_log2;
            const float m_new1_log2 = m_r1 * scale_log2;

            float tile_sum0 = 0.0f;
            float tile_sum1 = 0.0f;

            if (full_tile) {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    s_acc[n8][0] = fast_exp2f(fmaf(s_acc[n8][0], scale_log2, -m_new0_log2));
                    s_acc[n8][1] = fast_exp2f(fmaf(s_acc[n8][1], scale_log2, -m_new0_log2));
                    s_acc[n8][2] = fast_exp2f(fmaf(s_acc[n8][2], scale_log2, -m_new1_log2));
                    s_acc[n8][3] = fast_exp2f(fmaf(s_acc[n8][3], scale_log2, -m_new1_log2));
                    tile_sum0 += s_acc[n8][0] + s_acc[n8][1];
                    tile_sum1 += s_acc[n8][2] + s_acc[n8][3];
                }
            } else {
                const bool q0_ok = (g_q0 < T);
                const bool q1_ok = (g_q1 < T);
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int gk0 = k0 + n8 * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    s_acc[n8][0] = (q0_ok && k0_ok && gk0 <= g_q0)
                        ? fast_exp2f(fmaf(s_acc[n8][0], scale_log2, -m_new0_log2)) : 0.0f;
                    s_acc[n8][1] = (q0_ok && k1_ok && gk1 <= g_q0)
                        ? fast_exp2f(fmaf(s_acc[n8][1], scale_log2, -m_new0_log2)) : 0.0f;
                    s_acc[n8][2] = (q1_ok && k0_ok && gk0 <= g_q1)
                        ? fast_exp2f(fmaf(s_acc[n8][2], scale_log2, -m_new1_log2)) : 0.0f;
                    s_acc[n8][3] = (q1_ok && k1_ok && gk1 <= g_q1)
                        ? fast_exp2f(fmaf(s_acc[n8][3], scale_log2, -m_new1_log2)) : 0.0f;
                    tile_sum0 += s_acc[n8][0] + s_acc[n8][1];
                    tile_sum1 += s_acc[n8][2] + s_acc[n8][3];
                }
            }

            tile_sum0 = reduce_sum_quad(tile_sum0);
            tile_sum1 = reduce_sum_quad(tile_sum1);

            l_r0 += tile_sum0;
            l_r1 += tile_sum1;

            #pragma unroll
            for (int kt = 0; kt < NT_C16; ++kt) {
                uint32_t a_p[4];
                pack_f32_16x16_to_a(a_p, s_acc[kt * 2 + 0], s_acc[kt * 2 + 1]);
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(b0, b1, sV_cur, kt * 16, dt * 2);
                    mma_m16n8k16_bf16(o_acc[dt * 2 + 0], a_p, b0);
                    mma_m16n8k16_bf16(o_acc[dt * 2 + 1], a_p, b1);
                }
            }
        }

        if (kt_idx + 1 < num_k_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (warp_has_q) {
        const bool q0_ok = (g_q0 < T);
        const bool q1_ok = (g_q1 < T);
        const float l0 = fmaxf(l_r0, 1e-12f);
        const float l1 = fmaxf(l_r1, 1e-12f);
        const float inv_l0 = 1.0f / l0;
        const float inv_l1 = 1.0f / l1;

        if (q0_ok) {
            __nv_bfloat16* row_ptr = O_bthd + (((size_t)b * T + g_q0) * H + h) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    o_acc[d8][0] * inv_l0, o_acc[d8][1] * inv_l0);
            }
        }
        if (q1_ok) {
            __nv_bfloat16* row_ptr = O_bthd + (((size_t)b * T + g_q1) * H + h) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    o_acc[d8][2] * inv_l1, o_acc[d8][3] * inv_l1);
            }
        }
        if (tid == 0) {
            const size_t lse_base = ((size_t)b * H + h) * T;
            if (q0_ok) lse_out[lse_base + g_q0] = fmaf(m_r0, scale_log2, __log2f(l0)) * kLn2;
            if (q1_ok) lse_out[lse_base + g_q1] = fmaf(m_r1, scale_log2, __log2f(l1)) * kLn2;
        }
    }
}

/* ===========================================================================
 * Backward Pass 1: PTX mma.sync.m16n8k16 dQ Kernel (Dh=64, zero atomics!)
 *
 *   - 4 warps (128 threads), BR=64 query rows (16 Q-rows/warp), BC=32 K/V cols
 *   - 2-stage cp.async sK[2], sV[2] = 16 KB static smem
 *   - Q, dO, dQ, S, dP, dS, D, LSE ALL 100% register-resident!
 *   - 128 regs, 0 spills, 4 CTAs/SM (16 warps/SM) on both sm_90a & sm_120a!
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 4 : 1) k_flash_attn_ptx_bwd_dq_64(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ O_bthd,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dQ,
    float* __restrict__ D_out,
    int T, int H, int Hkv
) {
    constexpr int DH = 64;
    constexpr int THREADS = 128;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int NT_D = 4;
    constexpr int NT_D8 = 8;
    constexpr int NT_C8 = 4;
    constexpr int NT_C16 = 2;

    struct __align__(16) SmemBwdDQ64 {
        __nv_bfloat16 sK[2][BC][DH];
        __nv_bfloat16 sV[2][BC][DH];
    };
    __shared__ SmemBwdDQ64 smem;
    static_assert(sizeof(SmemBwdDQ64) <= 49152, "bwd_dq<64> static smem must be <= 48 KB");
    static_assert(sizeof(smem.sK) >= (size_t)BR * DH * sizeof(__nv_bfloat16),
                  "sK[2] must hold prologue sQ[BR][DH]");

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int q_tile = (gridDim.z - 1) - blockIdx.z;
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;

    const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* o_head = O_bthd + ((size_t)b * T * H + h) * DH;
    const __nv_bfloat16* do_head = dO_bthd + ((size_t)b * T * H + h) * DH;
    const float* lse_head = lse_buf + ((size_t)b * H + h) * T;
    const size_t o_row_stride = (size_t)H * DH;

    __nv_bfloat16* sQ_alias = &smem.sK[0][0][0];
    __nv_bfloat16* sdO_alias = &smem.sV[0][0][0];
    if (q0 + BR <= T) {
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sQ_alias, q_head, (size_t)DH, q0, T);
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sdO_alias, do_head, o_row_stride, q0, T);
    } else {
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sQ_alias, q_head, (size_t)DH, q0, T);
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sdO_alias, do_head, o_row_stride, q0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t q_reg[NT_D][4];
    uint32_t do_reg[NT_D][4];
    #pragma unroll
    for (int kt = 0; kt < NT_D; ++kt) {
        ldmatrix_a_16x16_swz<DH>(q_reg[kt], sQ_alias, warp * 16, kt * 2);
        ldmatrix_a_16x16_swz<DH>(do_reg[kt], sdO_alias, warp * 16, kt * 2);
    }

    float d_r0 = 0.0f;
    float d_r1 = 0.0f;
    {
        const int g_q0 = q_warp0 + gid;
        const int g_q1 = g_q0 + 8;
        if (g_q0 < T) {
            if constexpr (ALIGNED) {
                const int r = warp * 16 + gid;
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c8 = tid + e * 4;
                    const int c8_swz = c8 ^ (r & 7);
                    const int4 dv = *reinterpret_cast<const int4*>(sdO_alias + r * DH + (c8_swz << 3));
                    const int4 ov = __ldg(reinterpret_cast<const int4*>(
                        o_head + (size_t)g_q0 * o_row_stride + (c8 << 3)));
                    d_r0 += dot8_bf16_int4(ov, dv);
                }
            } else {
                d_r0 = row_dot_unaligned(
                    o_head + (size_t)g_q0 * o_row_stride,
                    do_head + (size_t)g_q0 * o_row_stride, DH, tid, 4);
            }
        }
        if (g_q1 < T) {
            if constexpr (ALIGNED) {
                const int r = warp * 16 + gid + 8;
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int c8 = tid + e * 4;
                    const int c8_swz = c8 ^ (r & 7);
                    const int4 dv = *reinterpret_cast<const int4*>(sdO_alias + r * DH + (c8_swz << 3));
                    const int4 ov = __ldg(reinterpret_cast<const int4*>(
                        o_head + (size_t)g_q1 * o_row_stride + (c8 << 3)));
                    d_r1 += dot8_bf16_int4(ov, dv);
                }
            } else {
                d_r1 = row_dot_unaligned(
                    o_head + (size_t)g_q1 * o_row_stride,
                    do_head + (size_t)g_q1 * o_row_stride, DH, tid, 4);
            }
        }
    }
    d_r0 = reduce_sum_quad(d_r0);
    d_r1 = reduce_sum_quad(d_r1);

    if (D_out != nullptr && tid == 0) {
        float* d_head = D_out + ((size_t)b * H + h) * T;
        if (q_warp0 + gid < T) d_head[q_warp0 + gid] = d_r0;
        if (q_warp0 + gid + 8 < T) d_head[q_warp0 + gid + 8] = d_r1;
    }

    const float lse_r0 = (q_warp0 + gid < T) ? (__ldg(lse_head + q_warp0 + gid) * kLog2e) : 0.0f;
    const float lse_r1 = (q_warp0 + gid + 8 < T) ? (__ldg(lse_head + q_warp0 + gid + 8) * kLog2e) : 0.0f;

    __syncthreads();

    float dq_acc[NT_D8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_D8; ++d8) {
        dq_acc[d8][0] = 0.0f; dq_acc[d8][1] = 0.0f;
        dq_acc[d8][2] = 0.0f; dq_acc[d8][3] = 0.0f;
    }

    const float scale = rsqrtf((float)DH);
    const float scale_log2 = scale * kLog2e;
    const int max_k = min(T, q0 + BR);
    const int num_k_tiles = (max_k + BC - 1) / BC;

    if (num_k_tiles > 0) {
        if (BC <= T) {
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[0][0][0], k_head, (size_t)DH, 0, T);
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[0][0][0], v_head, (size_t)DH, 0, T);
        } else {
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[0][0][0], k_head, (size_t)DH, 0, T);
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[0][0][0], v_head, (size_t)DH, 0, T);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    const bool warp_has_q = (q_warp0 < T);

    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int cur = kt_idx & 1;
        const int nxt = cur ^ 1;
        const int k0 = kt_idx * BC;

        if (kt_idx + 1 < num_k_tiles) {
            const int k_nxt = k0 + BC;
            if (k_nxt + BC <= T) {
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[nxt][0][0], k_head, (size_t)DH, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[nxt][0][0], v_head, (size_t)DH, k_nxt, T);
            } else {
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[nxt][0][0], k_head, (size_t)DH, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[nxt][0][0], v_head, (size_t)DH, k_nxt, T);
            }
            cp_async_commit();
        }

        if (warp_has_q && k0 <= q_warp0 + 15) {
            const __nv_bfloat16* sK_cur = &smem.sK[cur][0][0];
            const __nv_bfloat16* sV_cur = &smem.sV[cur][0][0];

            float s_acc[NT_C8][4];
            float dp_acc[NT_C8][4];
            #pragma unroll
            for (int n8 = 0; n8 < NT_C8; ++n8) {
                s_acc[n8][0] = 0.0f; s_acc[n8][1] = 0.0f;
                s_acc[n8][2] = 0.0f; s_acc[n8][3] = 0.0f;
                dp_acc[n8][0] = 0.0f; dp_acc[n8][1] = 0.0f;
                dp_acc[n8][2] = 0.0f; dp_acc[n8][3] = 0.0f;
            }

            #pragma unroll
            for (int kt = 0; kt < NT_D; ++kt) {
                #pragma unroll
                for (int n16 = 0; n16 < NT_C16; ++n16) {
                    uint32_t kb0[2], kb1[2];
                    ldmatrix_b_nt_16x16_swz<DH>(kb0, kb1, sK_cur, n16 * 16, kt * 2);
                    mma_m16n8k16_bf16(s_acc[n16 * 2 + 0], q_reg[kt], kb0);
                    mma_m16n8k16_bf16(s_acc[n16 * 2 + 1], q_reg[kt], kb1);
                }
            }
            #pragma unroll
            for (int kt = 0; kt < NT_D; ++kt) {
                #pragma unroll
                for (int n16 = 0; n16 < NT_C16; ++n16) {
                    uint32_t vb0[2], vb1[2];
                    ldmatrix_b_nt_16x16_swz<DH>(vb0, vb1, sV_cur, n16 * 16, kt * 2);
                    mma_m16n8k16_bf16(dp_acc[n16 * 2 + 0], do_reg[kt], vb0);
                    mma_m16n8k16_bf16(dp_acc[n16 * 2 + 1], do_reg[kt], vb1);
                }
            }

            const bool full_tile = (q_warp0 + 15 < T) && (k0 + BC <= q_warp0);
            if (full_tile) {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const float p0 = fast_exp2f(fmaf(s_acc[n8][0], scale_log2, -lse_r0));
                    const float p1 = fast_exp2f(fmaf(s_acc[n8][1], scale_log2, -lse_r0));
                    const float p2 = fast_exp2f(fmaf(s_acc[n8][2], scale_log2, -lse_r1));
                    const float p3 = fast_exp2f(fmaf(s_acc[n8][3], scale_log2, -lse_r1));
                    s_acc[n8][0] = p0 * (dp_acc[n8][0] - d_r0);
                    s_acc[n8][1] = p1 * (dp_acc[n8][1] - d_r0);
                    s_acc[n8][2] = p2 * (dp_acc[n8][2] - d_r1);
                    s_acc[n8][3] = p3 * (dp_acc[n8][3] - d_r1);
                }
            } else {
                const int g_q0 = q_warp0 + gid;
                const int g_q1 = g_q0 + 8;
                const bool q0_ok = (g_q0 < T);
                const bool q1_ok = (g_q1 < T);
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int gk0 = k0 + n8 * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    s_acc[n8][0] = (q0_ok && k0_ok && gk0 <= g_q0)
                        ? (fast_exp2f(fmaf(s_acc[n8][0], scale_log2, -lse_r0)) * (dp_acc[n8][0] - d_r0)) : 0.0f;
                    s_acc[n8][1] = (q0_ok && k1_ok && gk1 <= g_q0)
                        ? (fast_exp2f(fmaf(s_acc[n8][1], scale_log2, -lse_r0)) * (dp_acc[n8][1] - d_r0)) : 0.0f;
                    s_acc[n8][2] = (q1_ok && k0_ok && gk0 <= g_q1)
                        ? (fast_exp2f(fmaf(s_acc[n8][2], scale_log2, -lse_r1)) * (dp_acc[n8][2] - d_r1)) : 0.0f;
                    s_acc[n8][3] = (q1_ok && k1_ok && gk1 <= g_q1)
                        ? (fast_exp2f(fmaf(s_acc[n8][3], scale_log2, -lse_r1)) * (dp_acc[n8][3] - d_r1)) : 0.0f;
                }
            }

            #pragma unroll
            for (int n16 = 0; n16 < NT_C16; ++n16) {
                uint32_t a_ds[4];
                pack_f32_16x16_to_a(a_ds, s_acc[n16 * 2 + 0], s_acc[n16 * 2 + 1]);
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(b0, b1, sK_cur, n16 * 16, dt * 2);
                    mma_m16n8k16_bf16(dq_acc[dt * 2 + 0], a_ds, b0);
                    mma_m16n8k16_bf16(dq_acc[dt * 2 + 1], a_ds, b1);
                }
            }
        }

        if (kt_idx + 1 < num_k_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (warp_has_q) {
        const int g_q0 = q_warp0 + gid;
        const int g_q1 = g_q0 + 8;
        const size_t dq_base = ((size_t)b * H + h) * T;
        if (g_q0 < T) {
            __nv_bfloat16* row_ptr = dQ + (dq_base + g_q0) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    dq_acc[d8][0] * scale, dq_acc[d8][1] * scale);
            }
        }
        if (g_q1 < T) {
            __nv_bfloat16* row_ptr = dQ + (dq_base + g_q1) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    dq_acc[d8][2] * scale, dq_acc[d8][3] * scale);
            }
        }
    }
}

/* ===========================================================================
 * Backward Pass 1: PTX mma.sync.m16n8k16 dQ Kernel (Dh=128, zero atomics!)
 *
 *   - 4 warps (128 threads), BR=64 query rows (16 Q-rows/warp), BC=32 K/V cols
 *   - Static smem: 48 KB exact (sQ + sdO + sK + sV)
 *   - Overlaps V cp.async behind S = Q @ K^T via two separate commit groups.
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 3 : 1) k_flash_attn_ptx_bwd_dq_128(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ O_bthd,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dQ,
    float* __restrict__ D_out,
    int T, int H, int Hkv
) {
    constexpr int DH = 128;
    constexpr int THREADS = 128;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int NT_D = 8;
    constexpr int NT_D8 = 16;
    constexpr int NT_C8 = 4;
    constexpr int NT_C16 = 2;

    struct __align__(16) SmemBwdDQ128 {
        __nv_bfloat16 sQ[BR][DH];
        __nv_bfloat16 sdO[BR][DH];
        __nv_bfloat16 sK[BC][DH];
        __nv_bfloat16 sV[BC][DH];
    };
    __shared__ SmemBwdDQ128 smem;
    static_assert(sizeof(SmemBwdDQ128) <= 49152, "bwd_dq<128> static smem must be <= 48 KB");

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int q_tile = (gridDim.z - 1) - blockIdx.z;
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;
    const int g_q0 = q_warp0 + gid;
    const int g_q1 = g_q0 + 8;

    const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* o_head = O_bthd + ((size_t)b * T * H + h) * DH;
    const __nv_bfloat16* do_head = dO_bthd + ((size_t)b * T * H + h) * DH;
    const float* lse_head = lse_buf + ((size_t)b * H + h) * T;
    const size_t o_row_stride = (size_t)H * DH;

    if (q0 + BR <= T) {
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(&smem.sQ[0][0], q_head, (size_t)DH, q0, T);
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(&smem.sdO[0][0], do_head, o_row_stride, q0, T);
    } else {
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(&smem.sQ[0][0], q_head, (size_t)DH, q0, T);
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(&smem.sdO[0][0], do_head, o_row_stride, q0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float d_r0 = 0.0f;
    float d_r1 = 0.0f;
    if (g_q0 < T) {
        if constexpr (ALIGNED) {
            const int r = warp * 16 + gid;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c8 = tid + e * 4;
                const int c8_swz = c8 ^ (r & 7);
                const int4 dv = *reinterpret_cast<const int4*>(&smem.sdO[r][c8_swz << 3]);
                const int4 ov = __ldg(reinterpret_cast<const int4*>(
                    o_head + (size_t)g_q0 * o_row_stride + (c8 << 3)));
                d_r0 += dot8_bf16_int4(ov, dv);
            }
        } else {
            d_r0 = row_dot_unaligned(
                o_head + (size_t)g_q0 * o_row_stride,
                do_head + (size_t)g_q0 * o_row_stride, DH, tid, 4);
        }
    }
    if (g_q1 < T) {
        if constexpr (ALIGNED) {
            const int r = warp * 16 + gid + 8;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c8 = tid + e * 4;
                const int c8_swz = c8 ^ (r & 7);
                const int4 dv = *reinterpret_cast<const int4*>(&smem.sdO[r][c8_swz << 3]);
                const int4 ov = __ldg(reinterpret_cast<const int4*>(
                    o_head + (size_t)g_q1 * o_row_stride + (c8 << 3)));
                d_r1 += dot8_bf16_int4(ov, dv);
            }
        } else {
            d_r1 = row_dot_unaligned(
                o_head + (size_t)g_q1 * o_row_stride,
                do_head + (size_t)g_q1 * o_row_stride, DH, tid, 4);
        }
    }
    d_r0 = reduce_sum_quad(d_r0);
    d_r1 = reduce_sum_quad(d_r1);

    if (D_out != nullptr && tid == 0) {
        float* d_head = D_out + ((size_t)b * H + h) * T;
        if (g_q0 < T) d_head[g_q0] = d_r0;
        if (g_q1 < T) d_head[g_q1] = d_r1;
    }

    const float lse_r0 = (g_q0 < T) ? (__ldg(lse_head + g_q0) * kLog2e) : 0.0f;
    const float lse_r1 = (g_q1 < T) ? (__ldg(lse_head + g_q1) * kLog2e) : 0.0f;

    float dq_acc[NT_D8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_D8; ++d8) {
        dq_acc[d8][0] = 0.0f; dq_acc[d8][1] = 0.0f;
        dq_acc[d8][2] = 0.0f; dq_acc[d8][3] = 0.0f;
    }

    const float scale = rsqrtf((float)DH);
    const float scale_log2 = scale * kLog2e;
    const int max_k = min(T, q0 + BR);
    const bool warp_has_q = (q_warp0 < T);

    for (int k0 = 0; k0 < max_k; k0 += BC) {
        if (k0 + BC <= T) {
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[0][0], k_head, (size_t)DH, k0, T);
            cp_async_commit();
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[0][0], v_head, (size_t)DH, k0, T);
            cp_async_commit();
        } else {
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[0][0], k_head, (size_t)DH, k0, T);
            cp_async_commit();
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[0][0], v_head, (size_t)DH, k0, T);
            cp_async_commit();
        }
        cp_async_wait<1>();
        __syncthreads();

        float s_acc[NT_C8][4];
        float dp_acc[NT_C8][4];
        if (warp_has_q && k0 <= q_warp0 + 15) {
            #pragma unroll
            for (int n8 = 0; n8 < NT_C8; ++n8) {
                s_acc[n8][0] = 0.0f; s_acc[n8][1] = 0.0f;
                s_acc[n8][2] = 0.0f; s_acc[n8][3] = 0.0f;
                dp_acc[n8][0] = 0.0f; dp_acc[n8][1] = 0.0f;
                dp_acc[n8][2] = 0.0f; dp_acc[n8][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < NT_D; ++kt) {
                uint32_t aq[4];
                ldmatrix_a_16x16_swz<DH>(aq, &smem.sQ[0][0], warp * 16, kt * 2);
                #pragma unroll
                for (int n16 = 0; n16 < NT_C16; ++n16) {
                    uint32_t kb0[2], kb1[2];
                    ldmatrix_b_nt_16x16_swz<DH>(kb0, kb1, &smem.sK[0][0], n16 * 16, kt * 2);
                    mma_m16n8k16_bf16(s_acc[n16 * 2 + 0], aq, kb0);
                    mma_m16n8k16_bf16(s_acc[n16 * 2 + 1], aq, kb1);
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        if (warp_has_q && k0 <= q_warp0 + 15) {
            #pragma unroll
            for (int kt = 0; kt < NT_D; ++kt) {
                uint32_t ado[4];
                ldmatrix_a_16x16_swz<DH>(ado, &smem.sdO[0][0], warp * 16, kt * 2);
                #pragma unroll
                for (int n16 = 0; n16 < NT_C16; ++n16) {
                    uint32_t vb0[2], vb1[2];
                    ldmatrix_b_nt_16x16_swz<DH>(vb0, vb1, &smem.sV[0][0], n16 * 16, kt * 2);
                    mma_m16n8k16_bf16(dp_acc[n16 * 2 + 0], ado, vb0);
                    mma_m16n8k16_bf16(dp_acc[n16 * 2 + 1], ado, vb1);
                }
            }

            const bool full_tile = (q_warp0 + 15 < T) && (k0 + BC <= q_warp0);
            if (full_tile) {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    s_acc[n8][0] = fast_exp2f(fmaf(s_acc[n8][0], scale_log2, -lse_r0)) * (dp_acc[n8][0] - d_r0);
                    s_acc[n8][1] = fast_exp2f(fmaf(s_acc[n8][1], scale_log2, -lse_r0)) * (dp_acc[n8][1] - d_r0);
                    s_acc[n8][2] = fast_exp2f(fmaf(s_acc[n8][2], scale_log2, -lse_r1)) * (dp_acc[n8][2] - d_r1);
                    s_acc[n8][3] = fast_exp2f(fmaf(s_acc[n8][3], scale_log2, -lse_r1)) * (dp_acc[n8][3] - d_r1);
                }
            } else {
                const bool q0_ok = (g_q0 < T);
                const bool q1_ok = (g_q1 < T);
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int gk0 = k0 + n8 * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    s_acc[n8][0] = (q0_ok && k0_ok && gk0 <= g_q0)
                        ? (fast_exp2f(fmaf(s_acc[n8][0], scale_log2, -lse_r0)) * (dp_acc[n8][0] - d_r0)) : 0.0f;
                    s_acc[n8][1] = (q0_ok && k1_ok && gk1 <= g_q0)
                        ? (fast_exp2f(fmaf(s_acc[n8][1], scale_log2, -lse_r0)) * (dp_acc[n8][1] - d_r0)) : 0.0f;
                    s_acc[n8][2] = (q1_ok && k0_ok && gk0 <= g_q1)
                        ? (fast_exp2f(fmaf(s_acc[n8][2], scale_log2, -lse_r1)) * (dp_acc[n8][2] - d_r1)) : 0.0f;
                    s_acc[n8][3] = (q1_ok && k1_ok && gk1 <= g_q1)
                        ? (fast_exp2f(fmaf(s_acc[n8][3], scale_log2, -lse_r1)) * (dp_acc[n8][3] - d_r1)) : 0.0f;
                }
            }

            #pragma unroll
            for (int n16 = 0; n16 < NT_C16; ++n16) {
                uint32_t a_ds[4];
                pack_f32_16x16_to_a(a_ds, s_acc[n16 * 2 + 0], s_acc[n16 * 2 + 1]);
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(b0, b1, &smem.sK[0][0], n16 * 16, dt * 2);
                    mma_m16n8k16_bf16(dq_acc[dt * 2 + 0], a_ds, b0);
                    mma_m16n8k16_bf16(dq_acc[dt * 2 + 1], a_ds, b1);
                }
            }
        }
        __syncthreads();
    }

    if (warp_has_q) {
        const size_t dq_base = ((size_t)b * H + h) * T;
        if (g_q0 < T) {
            __nv_bfloat16* row_ptr = dQ + (dq_base + g_q0) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    dq_acc[d8][0] * scale, dq_acc[d8][1] * scale);
            }
        }
        if (g_q1 < T) {
            __nv_bfloat16* row_ptr = dQ + (dq_base + g_q1) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    dq_acc[d8][2] * scale, dq_acc[d8][3] * scale);
            }
        }
    }
}

/* ===========================================================================
 * Backward Pass 2: PTX mma.sync.m16n8k16 dK & dV Kernel (Dh=64, zero atomics!)
 *
 *   KEY INSIGHT: Compute S_T = K @ Q^T and dP_T = V @ dO^T (rows = K, cols = Q)!
 *   Then P_T and dS_T are ALREADY in mma.sync Operand A register layout for:
 *     dV += P_T  @ dO
 *     dK += dS_T @ Q
 *   -> ZERO smem for sP/sdS/sS/sdP, ZERO transpose, ZERO sync inside compute!
 *
 *   - 4 warps (128 threads), BK=64 K/V rows (16 K-rows/warp), BQ=32 Q rows
 *   - 2-stage cp.async sQ[2], sdO[2] + sK, sV = 33,024 B (<= 48 KB static!)
 *   - 168 regs, 0 spills, 3 CTAs/SM on both sm_90a and sm_120a!
 *   - L2-friendly grid: (cdiv(T, BK), Hkv, B) keeps all 16 k_tiles of (hkv, b)
 *     sharing a 1.57 MB Q+dO+O working set hot in L2 cache (~8.5x less HBM!)
 * =========================================================================== */
template <bool ALIGNED, bool SPLIT_H>
__global__ void __launch_bounds__(128, ALIGNED ? 3 : 1) k_flash_attn_ptx_bwd_dkdv_64(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ O_bthd,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T, int H, int Hkv
) {
    constexpr int DH = 64;
    constexpr int THREADS = 128;
    constexpr int BK = 64;
    constexpr int BQ = 32;
    constexpr int STAGES = 2;
    constexpr int NT_D = 4;
    constexpr int NT_D8 = 8;
    constexpr int NUM_QSUB = BQ / 16;

    struct __align__(16) SmemBwdDKDV64 {
        __nv_bfloat16 sK[BK][DH];
        __nv_bfloat16 sV[BK][DH];
        __nv_bfloat16 sQ[STAGES][BQ][DH];
        __nv_bfloat16 sdO[STAGES][BQ][DH];
        float sD[BQ];
        float sLSE[BQ];
    };
    __shared__ SmemBwdDKDV64 smem;
    static_assert(sizeof(SmemBwdDKDV64) <= 49152, "bwd_dkdv<64> static smem must be <= 48 KB");

    const int gqa_ratio = H / Hkv;
    const int h_base = SPLIT_H ? (int)blockIdx.x : ((int)blockIdx.x * gqa_ratio);
    const int hkv = SPLIT_H ? ((int)blockIdx.x / gqa_ratio) : (int)blockIdx.x;
    const int b = blockIdx.y;
    const int k_tile = blockIdx.z;
    const int head_iters = SPLIT_H ? 1 : gqa_ratio;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int k0 = k_tile * BK;
    const int k_warp0 = k0 + warp * 16;

    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const size_t o_row_stride = (size_t)H * DH;

    if (k0 + BK <= T) {
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(&smem.sK[0][0], k_head, (size_t)DH, k0, T);
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(&smem.sV[0][0], v_head, (size_t)DH, k0, T);
    } else {
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(&smem.sK[0][0], k_head, (size_t)DH, k0, T);
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(&smem.sV[0][0], v_head, (size_t)DH, k0, T);
    }
    cp_async_commit();

    float dk_acc[NT_D8][4];
    float dv_acc[NT_D8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_D8; ++d8) {
        dk_acc[d8][0] = 0.0f; dk_acc[d8][1] = 0.0f;
        dk_acc[d8][2] = 0.0f; dk_acc[d8][3] = 0.0f;
        dv_acc[d8][0] = 0.0f; dv_acc[d8][1] = 0.0f;
        dv_acc[d8][2] = 0.0f; dv_acc[d8][3] = 0.0f;
    }

    const float scale = rsqrtf((float)DH);
    const float scale_log2 = scale * kLog2e;
    const int num_q_tiles = (T - k0 + BQ - 1) / BQ;
    const int total_iters = head_iters * num_q_tiles;

    int pf_gh = 0;
    int pf_q0 = k0;
    auto issue_prefetch = [&](int stage) {
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
        const __nv_bfloat16* do_head = dO_bthd + ((size_t)b * T * H + h) * DH;
        if (pf_q0 + BQ <= T) {
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sQ[stage][0][0], q_head, (size_t)DH, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sdO[stage][0][0], do_head, o_row_stride, pf_q0, T);
        } else {
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sQ[stage][0][0], q_head, (size_t)DH, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sdO[stage][0][0], do_head, o_row_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= T) {
            pf_q0 = k0;
            ++pf_gh;
        }
    };

    if (total_iters > 0) {
        issue_prefetch(0);
        cp_async_wait<0>();
        __syncthreads();
    }

    int cur_gh = 0;
    int cur_q0 = k0;
    for (int iter = 0; iter < total_iters; ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        if (iter + 1 < total_iters) {
            issue_prefetch(nxt);
        }

        const int q0 = cur_q0;
        const int h = h_base + cur_gh;
        compute_sD_sLSE<BQ, DH, THREADS, ALIGNED>(
            smem.sD, smem.sLSE, &smem.sdO[cur][0][0],
            O_bthd + ((size_t)b * T * H + h) * DH,
            dO_bthd + ((size_t)b * T * H + h) * DH,
            lse_buf + ((size_t)b * H + h) * T,
            o_row_stride, q0, T
        );
        __syncthreads();

        if (k_warp0 < T && q0 + BQ > k_warp0) {
            const __nv_bfloat16* sQ_cur = &smem.sQ[cur][0][0];
            const __nv_bfloat16* sdO_cur = &smem.sdO[cur][0][0];
            const bool full_tile = (k_warp0 + 15 < T) && (q0 >= k_warp0 + 15) && (q0 + BQ <= T);

            #pragma unroll 1
            for (int qs = 0; qs < NUM_QSUB; ++qs) {
                const int q_sub_row = qs * 16;

                float s_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                float dp_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

                #pragma unroll
                for (int kt = 0; kt < NT_D; ++kt) {
                    uint32_t ka[4], qb0[2], qb1[2];
                    ldmatrix_a_16x16_swz<DH>(ka, &smem.sK[0][0], warp * 16, kt * 2);
                    ldmatrix_b_nt_16x16_swz<DH>(qb0, qb1, sQ_cur, q_sub_row, kt * 2);
                    mma_m16n8k16_bf16(s_t[0], ka, qb0);
                    mma_m16n8k16_bf16(s_t[1], ka, qb1);
                }
                #pragma unroll
                for (int kt = 0; kt < NT_D; ++kt) {
                    uint32_t va[4], dob0[2], dob1[2];
                    ldmatrix_a_16x16_swz<DH>(va, &smem.sV[0][0], warp * 16, kt * 2);
                    ldmatrix_b_nt_16x16_swz<DH>(dob0, dob1, sdO_cur, q_sub_row, kt * 2);
                    mma_m16n8k16_bf16(dp_t[0], va, dob0);
                    mma_m16n8k16_bf16(dp_t[1], va, dob1);
                }

                const int qc0 = q_sub_row + tid * 2;
                const int qc1 = qc0 + 1;
                const int qc2 = qc0 + 8;
                const int qc3 = qc2 + 1;
                const float l0 = smem.sLSE[qc0], l1 = smem.sLSE[qc1];
                const float l2 = smem.sLSE[qc2], l3 = smem.sLSE[qc3];
                const float d0 = smem.sD[qc0], d1 = smem.sD[qc1];
                const float d2 = smem.sD[qc2], d3 = smem.sD[qc3];

                float p00, p01, p02, p03, p10, p11, p12, p13;
                if (full_tile) {
                    p00 = fast_exp2f(fmaf(s_t[0][0], scale_log2, -l0));
                    p01 = fast_exp2f(fmaf(s_t[0][1], scale_log2, -l1));
                    p02 = fast_exp2f(fmaf(s_t[0][2], scale_log2, -l0));
                    p03 = fast_exp2f(fmaf(s_t[0][3], scale_log2, -l1));
                    p10 = fast_exp2f(fmaf(s_t[1][0], scale_log2, -l2));
                    p11 = fast_exp2f(fmaf(s_t[1][1], scale_log2, -l3));
                    p12 = fast_exp2f(fmaf(s_t[1][2], scale_log2, -l2));
                    p13 = fast_exp2f(fmaf(s_t[1][3], scale_log2, -l3));
                } else {
                    const int g_k0 = k_warp0 + gid;
                    const int g_k1 = g_k0 + 8;
                    const bool k0_ok = (g_k0 < T), k1_ok = (g_k1 < T);
                    const int gq0 = q0 + qc0;
                    const int gq1 = gq0 + 1;
                    const int gq2 = gq0 + 8;
                    const int gq3 = gq2 + 1;
                    const bool q0_ok = (gq0 < T), q1_ok = (gq1 < T);
                    const bool q2_ok = (gq2 < T), q3_ok = (gq3 < T);
                    p00 = (k0_ok && q0_ok && g_k0 <= gq0) ? fast_exp2f(fmaf(s_t[0][0], scale_log2, -l0)) : 0.0f;
                    p01 = (k0_ok && q1_ok && g_k0 <= gq1) ? fast_exp2f(fmaf(s_t[0][1], scale_log2, -l1)) : 0.0f;
                    p02 = (k1_ok && q0_ok && g_k1 <= gq0) ? fast_exp2f(fmaf(s_t[0][2], scale_log2, -l0)) : 0.0f;
                    p03 = (k1_ok && q1_ok && g_k1 <= gq1) ? fast_exp2f(fmaf(s_t[0][3], scale_log2, -l1)) : 0.0f;
                    p10 = (k0_ok && q2_ok && g_k0 <= gq2) ? fast_exp2f(fmaf(s_t[1][0], scale_log2, -l2)) : 0.0f;
                    p11 = (k0_ok && q3_ok && g_k0 <= gq3) ? fast_exp2f(fmaf(s_t[1][1], scale_log2, -l3)) : 0.0f;
                    p12 = (k1_ok && q2_ok && g_k1 <= gq2) ? fast_exp2f(fmaf(s_t[1][2], scale_log2, -l2)) : 0.0f;
                    p13 = (k1_ok && q3_ok && g_k1 <= gq3) ? fast_exp2f(fmaf(s_t[1][3], scale_log2, -l3)) : 0.0f;
                }

                uint32_t a_p[4] = {
                    pack_bf16x2(p00, p01), pack_bf16x2(p02, p03),
                    pack_bf16x2(p10, p11), pack_bf16x2(p12, p13)
                };
                uint32_t a_ds[4] = {
                    pack_bf16x2(p00 * (dp_t[0][0] - d0), p01 * (dp_t[0][1] - d1)),
                    pack_bf16x2(p02 * (dp_t[0][2] - d0), p03 * (dp_t[0][3] - d1)),
                    pack_bf16x2(p10 * (dp_t[1][0] - d2), p11 * (dp_t[1][1] - d3)),
                    pack_bf16x2(p12 * (dp_t[1][2] - d2), p13 * (dp_t[1][3] - d3))
                };

                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t dob0[2], dob1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(dob0, dob1, sdO_cur, q_sub_row, dt * 2);
                    mma_m16n8k16_bf16(dv_acc[dt * 2 + 0], a_p, dob0);
                    mma_m16n8k16_bf16(dv_acc[dt * 2 + 1], a_p, dob1);
                }
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t qb0[2], qb1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(qb0, qb1, sQ_cur, q_sub_row, dt * 2);
                    mma_m16n8k16_bf16(dk_acc[dt * 2 + 0], a_ds, qb0);
                    mma_m16n8k16_bf16(dk_acc[dt * 2 + 1], a_ds, qb1);
                }
            }
        }

        if (iter + 1 < total_iters) {
            cp_async_wait<0>();
            __syncthreads();
        }
        cur_q0 += BQ;
        if (cur_q0 >= T) {
            cur_q0 = k0;
            ++cur_gh;
        }
    }

    if (k_warp0 < T) {
        const int g_k0 = k_warp0 + gid;
        const int g_k1 = g_k0 + 8;
        const size_t base = ((size_t)b * Hkv + hkv) * T;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (base + g_k0) * DH;
            __nv_bfloat16* dv_row = dV + (base + g_k0) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                if constexpr (SPLIT_H) {
                    atomic_add_bf16_pair(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                    atomic_add_bf16_pair(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][0], dv_acc[d8][1]);
                } else {
                    store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                    store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][0], dv_acc[d8][1]);
                }
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (base + g_k1) * DH;
            __nv_bfloat16* dv_row = dV + (base + g_k1) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                if constexpr (SPLIT_H) {
                    atomic_add_bf16_pair(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                    atomic_add_bf16_pair(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][2], dv_acc[d8][3]);
                } else {
                    store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                    store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][2], dv_acc[d8][3]);
                }
            }
        }
    }
}

/* ===========================================================================
 * Backward Pass 2: PTX mma.sync.m16n8k16 dK & dV Kernel (Dh=128, zero atomics!)
 *
 *   - 4 warps arranged as 2x2: warp_k = warp >> 1 (16 K-rows each, BK=32),
 *                              warp_d = warp & 1  (64 D-cols each, half of 128)
 *   - BQ=32 Q rows, double-buffered XOR-swizzled sQ[2][32][128], sdO[2][32][128]
 *   - Tiny sPart[2][2][2][16][16] (8 KB) sums partial S_T and dP_T across D halves
 *   - Static shared memory: 40.25 KB (strictly <= 48 KB!), 168 regs, 0 spills!
 * =========================================================================== */
template <bool ALIGNED, bool SPLIT_H>
__global__ void __launch_bounds__(128, ALIGNED ? 3 : 1) k_flash_attn_ptx_bwd_dkdv_128(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ O_bthd,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T, int H, int Hkv
) {
    constexpr int DH = 128;
    constexpr int HALF_D = 64;
    constexpr int THREADS = 128;
    constexpr int BK = 32;
    constexpr int BQ = 32;
    constexpr int NT_HD = HALF_D / 16;
    constexpr int NT_HD8 = HALF_D / 8;
    constexpr int NUM_QSUB = BQ / 16;

    struct __align__(16) SmemBwdDKDV128 {
        __nv_bfloat16 sQ[2][BQ][DH];
        __nv_bfloat16 sdO[2][BQ][DH];
        float sPart[2][2][2][16][16];
        float sD[2][BQ];
        float sLSE[2][BQ];
    };
    __shared__ SmemBwdDKDV128 smem;
    static_assert(sizeof(SmemBwdDKDV128) <= 49152, "bwd_dkdv<128> static smem must be <= 48 KB");

    const int gqa_ratio = H / Hkv;
    const int h_base = SPLIT_H ? (int)blockIdx.x : ((int)blockIdx.x * gqa_ratio);
    const int hkv = SPLIT_H ? ((int)blockIdx.x / gqa_ratio) : (int)blockIdx.x;
    const int b = blockIdx.y;
    const int k_tile = blockIdx.z;
    const int head_iters = SPLIT_H ? 1 : gqa_ratio;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_k = warp >> 1;
    const int warp_d = warp & 1;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int d0_8 = warp_d * (HALF_D / 8);

    const int k0 = k_tile * BK;
    const int k_warp0 = k0 + warp_k * 16;
    const int g_k0 = k_warp0 + gid;
    const int g_k1 = g_k0 + 8;

    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const size_t o_row_stride = (size_t)H * DH;

    __nv_bfloat16* sK_alias = &smem.sQ[0][0][0];
    __nv_bfloat16* sV_alias = &smem.sdO[0][0][0];
    if (k0 + BK <= T) {
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(sK_alias, k_head, (size_t)DH, k0, T);
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(sV_alias, v_head, (size_t)DH, k0, T);
    } else {
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(sK_alias, k_head, (size_t)DH, k0, T);
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(sV_alias, v_head, (size_t)DH, k0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t k_reg[NT_HD][4];
    uint32_t v_reg[NT_HD][4];
    #pragma unroll
    for (int kt = 0; kt < NT_HD; ++kt) {
        ldmatrix_a_16x16_swz<DH>(k_reg[kt], sK_alias, warp_k * 16, d0_8 + kt * 2);
        ldmatrix_a_16x16_swz<DH>(v_reg[kt], sV_alias, warp_k * 16, d0_8 + kt * 2);
    }
    __syncthreads();

    float dk_acc[NT_HD8][4];
    float dv_acc[NT_HD8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_HD8; ++d8) {
        dk_acc[d8][0] = 0.0f; dk_acc[d8][1] = 0.0f;
        dk_acc[d8][2] = 0.0f; dk_acc[d8][3] = 0.0f;
        dv_acc[d8][0] = 0.0f; dv_acc[d8][1] = 0.0f;
        dv_acc[d8][2] = 0.0f; dv_acc[d8][3] = 0.0f;
    }

    const float scale = rsqrtf((float)DH);
    const float scale_log2 = scale * kLog2e;
    const int num_q_tiles = (T - k0 + BQ - 1) / BQ;
    const int total_iters = head_iters * num_q_tiles;
    const bool warp_has_k = (k_warp0 < T);
    const bool warp_full_k = (k_warp0 + 15 < T);

    int pf_gh = 0;
    int pf_q0 = k0;

    auto issue_prefetch = [&](int stage) {
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
        const __nv_bfloat16* do_head = dO_bthd + ((size_t)b * T * H + h) * DH;
        if (pf_q0 + BQ <= T) {
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sQ[stage][0][0], q_head, (size_t)DH, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sdO[stage][0][0], do_head, o_row_stride, pf_q0, T);
        } else {
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sQ[stage][0][0], q_head, (size_t)DH, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sdO[stage][0][0], do_head, o_row_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= T) {
            pf_q0 = k0;
            ++pf_gh;
        }
    };

    int cur_gh = 0;
    int cur_q0 = k0;
    if (total_iters > 0) {
        issue_prefetch(0);
        cp_async_wait<0>();
        __syncthreads();

        if (total_iters > 1) {
            issue_prefetch(1);
        }

        const int h0 = h_base + cur_gh;
        compute_sD_sLSE<BQ, DH, THREADS, ALIGNED>(
            &smem.sD[0][0], &smem.sLSE[0][0], &smem.sdO[0][0][0],
            O_bthd + ((size_t)b * T * H + h0) * DH,
            dO_bthd + ((size_t)b * T * H + h0) * DH,
            lse_buf + ((size_t)b * H + h0) * T,
            o_row_stride, cur_q0, T
        );
        __syncthreads();
    }

    for (int iter = 0; iter < total_iters; ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        const int q0 = cur_q0;

        int nxt_gh = cur_gh;
        int nxt_q0 = cur_q0 + BQ;
        if (nxt_q0 >= T) {
            nxt_q0 = k0;
            ++nxt_gh;
        }

        const __nv_bfloat16* sQ_cur = &smem.sQ[cur][0][0];
        const __nv_bfloat16* sdO_cur = &smem.sdO[cur][0][0];
        const bool full_tile = warp_full_k && (q0 >= k_warp0 + 15) && (q0 + BQ <= T);
        const bool k0_ok = (g_k0 < T);
        const bool k1_ok = (g_k1 < T);

        #pragma unroll
        for (int qs = 0; qs < NUM_QSUB; ++qs) {
            const int q_sub_row = qs * 16;
            const int q_sub_g = q0 + q_sub_row;

            float s_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float dp_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

            #pragma unroll
            for (int kt = 0; kt < NT_HD; ++kt) {
                uint32_t qb0[2], qb1[2], dob0[2], dob1[2];
                ldmatrix_b_nt_16x16_swz<DH>(qb0, qb1, sQ_cur, q_sub_row, d0_8 + kt * 2);
                mma_m16n8k16_bf16(s_t[0], k_reg[kt], qb0);
                mma_m16n8k16_bf16(s_t[1], k_reg[kt], qb1);

                ldmatrix_b_nt_16x16_swz<DH>(dob0, dob1, sdO_cur, q_sub_row, d0_8 + kt * 2);
                mma_m16n8k16_bf16(dp_t[0], v_reg[kt], dob0);
                mma_m16n8k16_bf16(dp_t[1], v_reg[kt], dob1);
            }

            *reinterpret_cast<float2*>(&smem.sPart[warp_k][warp_d][0][gid][tid * 2]) =
                make_float2(s_t[0][0], s_t[0][1]);
            *reinterpret_cast<float2*>(&smem.sPart[warp_k][warp_d][0][gid + 8][tid * 2]) =
                make_float2(s_t[0][2], s_t[0][3]);
            *reinterpret_cast<float2*>(&smem.sPart[warp_k][warp_d][0][gid][8 + tid * 2]) =
                make_float2(s_t[1][0], s_t[1][1]);
            *reinterpret_cast<float2*>(&smem.sPart[warp_k][warp_d][0][gid + 8][8 + tid * 2]) =
                make_float2(s_t[1][2], s_t[1][3]);

            *reinterpret_cast<float2*>(&smem.sPart[warp_k][warp_d][1][gid][tid * 2]) =
                make_float2(dp_t[0][0], dp_t[0][1]);
            *reinterpret_cast<float2*>(&smem.sPart[warp_k][warp_d][1][gid + 8][tid * 2]) =
                make_float2(dp_t[0][2], dp_t[0][3]);
            *reinterpret_cast<float2*>(&smem.sPart[warp_k][warp_d][1][gid][8 + tid * 2]) =
                make_float2(dp_t[1][0], dp_t[1][1]);
            *reinterpret_cast<float2*>(&smem.sPart[warp_k][warp_d][1][gid + 8][8 + tid * 2]) =
                make_float2(dp_t[1][2], dp_t[1][3]);

            __syncthreads();

            if (warp_has_k && q0 + BQ > k_warp0) {
                const int peer = warp_d ^ 1;
                const float2 ps00 = *reinterpret_cast<const float2*>(&smem.sPart[warp_k][peer][0][gid][tid * 2]);
                const float2 ps01 = *reinterpret_cast<const float2*>(&smem.sPart[warp_k][peer][0][gid + 8][tid * 2]);
                const float2 ps10 = *reinterpret_cast<const float2*>(&smem.sPart[warp_k][peer][0][gid][8 + tid * 2]);
                const float2 ps11 = *reinterpret_cast<const float2*>(&smem.sPart[warp_k][peer][0][gid + 8][8 + tid * 2]);
                const float2 pd00 = *reinterpret_cast<const float2*>(&smem.sPart[warp_k][peer][1][gid][tid * 2]);
                const float2 pd01 = *reinterpret_cast<const float2*>(&smem.sPart[warp_k][peer][1][gid + 8][tid * 2]);
                const float2 pd10 = *reinterpret_cast<const float2*>(&smem.sPart[warp_k][peer][1][gid][8 + tid * 2]);
                const float2 pd11 = *reinterpret_cast<const float2*>(&smem.sPart[warp_k][peer][1][gid + 8][8 + tid * 2]);

                s_t[0][0] += ps00.x; s_t[0][1] += ps00.y;
                s_t[0][2] += ps01.x; s_t[0][3] += ps01.y;
                s_t[1][0] += ps10.x; s_t[1][1] += ps10.y;
                s_t[1][2] += ps11.x; s_t[1][3] += ps11.y;

                dp_t[0][0] += pd00.x; dp_t[0][1] += pd00.y;
                dp_t[0][2] += pd01.x; dp_t[0][3] += pd01.y;
                dp_t[1][0] += pd10.x; dp_t[1][1] += pd10.y;
                dp_t[1][2] += pd11.x; dp_t[1][3] += pd11.y;

                const int qc0 = q_sub_row + tid * 2;
                const int qc1 = qc0 + 1;
                const int qc2 = qc0 + 8;
                const int qc3 = qc2 + 1;

                const float l0 = smem.sLSE[cur][qc0], l1 = smem.sLSE[cur][qc1];
                const float l2 = smem.sLSE[cur][qc2], l3 = smem.sLSE[cur][qc3];
                const float d0 = smem.sD[cur][qc0], d1 = smem.sD[cur][qc1];
                const float d2 = smem.sD[cur][qc2], d3 = smem.sD[cur][qc3];

                float p00, p01, p02, p03, p10, p11, p12, p13;
                if (full_tile) {
                    p00 = fast_exp2f(fmaf(s_t[0][0], scale_log2, -l0));
                    p01 = fast_exp2f(fmaf(s_t[0][1], scale_log2, -l1));
                    p02 = fast_exp2f(fmaf(s_t[0][2], scale_log2, -l0));
                    p03 = fast_exp2f(fmaf(s_t[0][3], scale_log2, -l1));
                    p10 = fast_exp2f(fmaf(s_t[1][0], scale_log2, -l2));
                    p11 = fast_exp2f(fmaf(s_t[1][1], scale_log2, -l3));
                    p12 = fast_exp2f(fmaf(s_t[1][2], scale_log2, -l2));
                    p13 = fast_exp2f(fmaf(s_t[1][3], scale_log2, -l3));
                } else {
                    const int gq0 = q_sub_g + tid * 2;
                    const int gq1 = gq0 + 1;
                    const int gq2 = gq0 + 8;
                    const int gq3 = gq2 + 1;
                    const bool q0_ok = (gq0 < T), q1_ok = (gq1 < T);
                    const bool q2_ok = (gq2 < T), q3_ok = (gq3 < T);
                    p00 = (k0_ok && q0_ok && g_k0 <= gq0) ? fast_exp2f(fmaf(s_t[0][0], scale_log2, -l0)) : 0.0f;
                    p01 = (k0_ok && q1_ok && g_k0 <= gq1) ? fast_exp2f(fmaf(s_t[0][1], scale_log2, -l1)) : 0.0f;
                    p02 = (k1_ok && q0_ok && g_k1 <= gq0) ? fast_exp2f(fmaf(s_t[0][2], scale_log2, -l0)) : 0.0f;
                    p03 = (k1_ok && q1_ok && g_k1 <= gq1) ? fast_exp2f(fmaf(s_t[0][3], scale_log2, -l1)) : 0.0f;
                    p10 = (k0_ok && q2_ok && g_k0 <= gq2) ? fast_exp2f(fmaf(s_t[1][0], scale_log2, -l2)) : 0.0f;
                    p11 = (k0_ok && q3_ok && g_k0 <= gq3) ? fast_exp2f(fmaf(s_t[1][1], scale_log2, -l3)) : 0.0f;
                    p12 = (k1_ok && q2_ok && g_k1 <= gq2) ? fast_exp2f(fmaf(s_t[1][2], scale_log2, -l2)) : 0.0f;
                    p13 = (k1_ok && q3_ok && g_k1 <= gq3) ? fast_exp2f(fmaf(s_t[1][3], scale_log2, -l3)) : 0.0f;
                }

                uint32_t a_p[4] = {
                    pack_bf16x2(p00, p01), pack_bf16x2(p02, p03),
                    pack_bf16x2(p10, p11), pack_bf16x2(p12, p13)
                };
                uint32_t a_ds[4] = {
                    pack_bf16x2(p00 * (dp_t[0][0] - d0), p01 * (dp_t[0][1] - d1)),
                    pack_bf16x2(p02 * (dp_t[0][2] - d0), p03 * (dp_t[0][3] - d1)),
                    pack_bf16x2(p10 * (dp_t[1][0] - d2), p11 * (dp_t[1][1] - d3)),
                    pack_bf16x2(p12 * (dp_t[1][2] - d2), p13 * (dp_t[1][3] - d3))
                };

                #pragma unroll
                for (int dt = 0; dt < NT_HD; ++dt) {
                    uint32_t dob0[2], dob1[2], qb0[2], qb1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(dob0, dob1, sdO_cur, q_sub_row, d0_8 + dt * 2);
                    mma_m16n8k16_bf16(dv_acc[dt * 2 + 0], a_p, dob0);
                    mma_m16n8k16_bf16(dv_acc[dt * 2 + 1], a_p, dob1);

                    ldmatrix_b_trans_16x16_swz<DH>(qb0, qb1, sQ_cur, q_sub_row, d0_8 + dt * 2);
                    mma_m16n8k16_bf16(dk_acc[dt * 2 + 0], a_ds, qb0);
                    mma_m16n8k16_bf16(dk_acc[dt * 2 + 1], a_ds, qb1);
                }
            }

            __syncthreads();
        }

        if (iter + 1 < total_iters) {
            cp_async_wait<0>();
            __syncthreads();

            if (iter + 2 < total_iters) {
                issue_prefetch(cur);
            }

            const int h_nxt = h_base + nxt_gh;
            compute_sD_sLSE<BQ, DH, THREADS, ALIGNED>(
                &smem.sD[nxt][0], &smem.sLSE[nxt][0], &smem.sdO[nxt][0][0],
                O_bthd + ((size_t)b * T * H + h_nxt) * DH,
                dO_bthd + ((size_t)b * T * H + h_nxt) * DH,
                lse_buf + ((size_t)b * H + h_nxt) * T,
                o_row_stride, nxt_q0, T
            );
            __syncthreads();

            cur_gh = nxt_gh;
            cur_q0 = nxt_q0;
        }
    }

    if (warp_has_k) {
        const size_t base = ((size_t)b * Hkv + hkv) * T;
        const int d_base = warp_d * HALF_D;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (base + g_k0) * DH + d_base;
            __nv_bfloat16* dv_row = dV + (base + g_k0) * DH + d_base;
            #pragma unroll
            for (int d8 = 0; d8 < NT_HD8; ++d8) {
                if constexpr (SPLIT_H) {
                    atomic_add_bf16_pair(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                    atomic_add_bf16_pair(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][0], dv_acc[d8][1]);
                } else {
                    store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                    store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][0], dv_acc[d8][1]);
                }
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (base + g_k1) * DH + d_base;
            __nv_bfloat16* dv_row = dV + (base + g_k1) * DH + d_base;
            #pragma unroll
            for (int d8 = 0; d8 < NT_HD8; ++d8) {
                if constexpr (SPLIT_H) {
                    atomic_add_bf16_pair(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                    atomic_add_bf16_pair(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][2], dv_acc[d8][3]);
                } else {
                    store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                    store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][2], dv_acc[d8][3]);
                }
            }
        }
    }
}

/* ===========================================================================
 * Fast Backward Pass 2 (HAS_D): PTX mma.sync.m16n8k16 dK & dV Kernel (Dh=64)
 *
 *   Used by `osai_flash_attn_wmma_bwd_ex` when `scratch_D_f32` is provided
 *   (computed once in `bwd_dq` prologue with zero extra kernel launch):
 *   - ZERO `O_bthd` global reads, ZERO `compute_sD_sLSE` barrier
 *   - `D` & `LSE` loaded directly via `__ldg` (L1/L2 broadcast across `gid`)
 *   - `K` & `V` 100% register-resident (aliased onto `sQ[0]`/`sdO[0]` in prologue)
 *   - 3-stage `cp.async` ring (`BQ=32, STAGES=3`) = 24 KB static smem (2 tiles in flight!)
 *   - 1 barrier per Q-tile (down from 2), L2-friendly grid `(H|Hkv, nk, B)`
 * =========================================================================== */
template <bool ALIGNED, bool SPLIT_H>
__global__ void __launch_bounds__(128, ALIGNED ? 3 : 1) k_flash_attn_ptx_bwd_dkdv_64_fast(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ D_buf,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T, int H, int Hkv
) {
    constexpr int DH = 64;
    constexpr int THREADS = 128;
    constexpr int BK = 64;
    constexpr int BQ = 32;
    constexpr int STAGES = 3;
    constexpr int NT_D = 4;
    constexpr int NT_D8 = 8;
    constexpr int NUM_QSUB = BQ / 16;

    struct __align__(16) SmemBwdDKDV64Fast {
        __nv_bfloat16 sQ[STAGES][BQ][DH];
        __nv_bfloat16 sdO[STAGES][BQ][DH];
    };
    __shared__ SmemBwdDKDV64Fast smem;
    static_assert(sizeof(SmemBwdDKDV64Fast) <= 49152, "bwd_dkdv_64_fast static smem must be <= 48 KB");
    static_assert(sizeof(smem.sQ) >= (size_t)BK * DH * sizeof(__nv_bfloat16),
                  "sQ must hold prologue sK[BK][DH]");
    static_assert(sizeof(smem.sdO) >= (size_t)BK * DH * sizeof(__nv_bfloat16),
                  "sdO must hold prologue sV[BK][DH]");

    const int gqa_ratio = H / Hkv;
    const int h_base = SPLIT_H ? (int)blockIdx.x : ((int)blockIdx.x * gqa_ratio);
    const int hkv = SPLIT_H ? ((int)blockIdx.x / gqa_ratio) : (int)blockIdx.x;
    const int k_tile = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int head_iters = SPLIT_H ? 1 : gqa_ratio;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int k0 = k_tile * BK;
    const int k_warp0 = k0 + warp * 16;
    const int g_k0 = k_warp0 + gid;
    const int g_k1 = g_k0 + 8;

    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const size_t o_row_stride = (size_t)H * DH;

    __nv_bfloat16* sK_alias = &smem.sQ[0][0][0];
    __nv_bfloat16* sV_alias = &smem.sdO[0][0][0];
    if (k0 + BK <= T) {
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(sK_alias, k_head, (size_t)DH, k0, T);
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(sV_alias, v_head, (size_t)DH, k0, T);
    } else {
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(sK_alias, k_head, (size_t)DH, k0, T);
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(sV_alias, v_head, (size_t)DH, k0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t k_reg[NT_D][4];
    uint32_t v_reg[NT_D][4];
    #pragma unroll
    for (int kt = 0; kt < NT_D; ++kt) {
        ldmatrix_a_16x16_swz<DH>(k_reg[kt], sK_alias, warp * 16, kt * 2);
        ldmatrix_a_16x16_swz<DH>(v_reg[kt], sV_alias, warp * 16, kt * 2);
    }
    __syncthreads();

    float dk_acc[NT_D8][4];
    float dv_acc[NT_D8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_D8; ++d8) {
        dk_acc[d8][0] = 0.0f; dk_acc[d8][1] = 0.0f;
        dk_acc[d8][2] = 0.0f; dk_acc[d8][3] = 0.0f;
        dv_acc[d8][0] = 0.0f; dv_acc[d8][1] = 0.0f;
        dv_acc[d8][2] = 0.0f; dv_acc[d8][3] = 0.0f;
    }

    const float scale = rsqrtf((float)DH);
    const float scale_log2 = scale * kLog2e;
    const int num_q_tiles = (T - k0 + BQ - 1) / BQ;
    const int total_iters = head_iters * num_q_tiles;

    int pf_gh = 0;
    int pf_q0 = k0;
    auto issue_prefetch = [&](int stage) {
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
        const __nv_bfloat16* do_head = dO_bthd + ((size_t)b * T * H + h) * DH;
        if (pf_q0 + BQ <= T) {
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sQ[stage][0][0], q_head, (size_t)DH, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sdO[stage][0][0], do_head, o_row_stride, pf_q0, T);
        } else {
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sQ[stage][0][0], q_head, (size_t)DH, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sdO[stage][0][0], do_head, o_row_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= T) {
            pf_q0 = k0;
            ++pf_gh;
        }
    };

    if (total_iters > 0) {
        issue_prefetch(0);
        if (total_iters > 1) {
            issue_prefetch(1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
    }

    int cur_gh = 0;
    int cur_q0 = k0;
    for (int iter = 0; iter < total_iters; ++iter) {
        const int cur = iter % STAGES;
        const int pf_iter = iter + (STAGES - 1);
        if (pf_iter < total_iters) {
            issue_prefetch(pf_iter % STAGES);
        }

        const int q0 = cur_q0;
        if (k_warp0 < T && q0 + BQ > k_warp0) {
            const int h = h_base + cur_gh;
            const float* lse_head = lse_buf + ((size_t)b * H + h) * T;
            const float* d_head = D_buf + ((size_t)b * H + h) * T;
            const __nv_bfloat16* sQ_cur = &smem.sQ[cur][0][0];
            const __nv_bfloat16* sdO_cur = &smem.sdO[cur][0][0];
            const bool full_tile = (k_warp0 + 15 < T) && (q0 >= k_warp0 + 15) && (q0 + BQ <= T);

            #pragma unroll 1
            for (int qs = 0; qs < NUM_QSUB; ++qs) {
                const int qr = qs * 16;
                const int gq0 = q0 + qr + tid * 2;
                const int gq1 = gq0 + 1;
                const int gq2 = gq0 + 8;
                const int gq3 = gq2 + 1;

                float l0, l1, l2, l3, d0, d1, d2, d3;
                if (full_tile) {
                    l0 = __ldg(lse_head + gq0) * kLog2e;
                    l1 = __ldg(lse_head + gq1) * kLog2e;
                    l2 = __ldg(lse_head + gq2) * kLog2e;
                    l3 = __ldg(lse_head + gq3) * kLog2e;
                    d0 = __ldg(d_head + gq0);
                    d1 = __ldg(d_head + gq1);
                    d2 = __ldg(d_head + gq2);
                    d3 = __ldg(d_head + gq3);
                } else {
                    l0 = (gq0 < T) ? (__ldg(lse_head + gq0) * kLog2e) : 0.0f;
                    l1 = (gq1 < T) ? (__ldg(lse_head + gq1) * kLog2e) : 0.0f;
                    l2 = (gq2 < T) ? (__ldg(lse_head + gq2) * kLog2e) : 0.0f;
                    l3 = (gq3 < T) ? (__ldg(lse_head + gq3) * kLog2e) : 0.0f;
                    d0 = (gq0 < T) ? __ldg(d_head + gq0) : 0.0f;
                    d1 = (gq1 < T) ? __ldg(d_head + gq1) : 0.0f;
                    d2 = (gq2 < T) ? __ldg(d_head + gq2) : 0.0f;
                    d3 = (gq3 < T) ? __ldg(d_head + gq3) : 0.0f;
                }

                float s_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                float dp_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

                #pragma unroll
                for (int kt = 0; kt < NT_D; ++kt) {
                    uint32_t qb0[2], qb1[2], dob0[2], dob1[2];
                    ldmatrix_b_nt_16x16_swz<DH>(qb0, qb1, sQ_cur, qr, kt * 2);
                    ldmatrix_b_nt_16x16_swz<DH>(dob0, dob1, sdO_cur, qr, kt * 2);
                    mma_m16n8k16_bf16(s_t[0], k_reg[kt], qb0);
                    mma_m16n8k16_bf16(s_t[1], k_reg[kt], qb1);
                    mma_m16n8k16_bf16(dp_t[0], v_reg[kt], dob0);
                    mma_m16n8k16_bf16(dp_t[1], v_reg[kt], dob1);
                }

                float p00, p01, p02, p03, p10, p11, p12, p13;
                if (full_tile) {
                    p00 = fast_exp2f(fmaf(s_t[0][0], scale_log2, -l0));
                    p01 = fast_exp2f(fmaf(s_t[0][1], scale_log2, -l1));
                    p02 = fast_exp2f(fmaf(s_t[0][2], scale_log2, -l0));
                    p03 = fast_exp2f(fmaf(s_t[0][3], scale_log2, -l1));
                    p10 = fast_exp2f(fmaf(s_t[1][0], scale_log2, -l2));
                    p11 = fast_exp2f(fmaf(s_t[1][1], scale_log2, -l3));
                    p12 = fast_exp2f(fmaf(s_t[1][2], scale_log2, -l2));
                    p13 = fast_exp2f(fmaf(s_t[1][3], scale_log2, -l3));
                } else {
                    const bool k0_ok = (g_k0 < T), k1_ok = (g_k1 < T);
                    const bool q0_ok = (gq0 < T), q1_ok = (gq1 < T);
                    const bool q2_ok = (gq2 < T), q3_ok = (gq3 < T);
                    p00 = (k0_ok && q0_ok && g_k0 <= gq0) ? fast_exp2f(fmaf(s_t[0][0], scale_log2, -l0)) : 0.0f;
                    p01 = (k0_ok && q1_ok && g_k0 <= gq1) ? fast_exp2f(fmaf(s_t[0][1], scale_log2, -l1)) : 0.0f;
                    p02 = (k1_ok && q0_ok && g_k1 <= gq0) ? fast_exp2f(fmaf(s_t[0][2], scale_log2, -l0)) : 0.0f;
                    p03 = (k1_ok && q1_ok && g_k1 <= gq1) ? fast_exp2f(fmaf(s_t[0][3], scale_log2, -l1)) : 0.0f;
                    p10 = (k0_ok && q2_ok && g_k0 <= gq2) ? fast_exp2f(fmaf(s_t[1][0], scale_log2, -l2)) : 0.0f;
                    p11 = (k0_ok && q3_ok && g_k0 <= gq3) ? fast_exp2f(fmaf(s_t[1][1], scale_log2, -l3)) : 0.0f;
                    p12 = (k1_ok && q2_ok && g_k1 <= gq2) ? fast_exp2f(fmaf(s_t[1][2], scale_log2, -l2)) : 0.0f;
                    p13 = (k1_ok && q3_ok && g_k1 <= gq3) ? fast_exp2f(fmaf(s_t[1][3], scale_log2, -l3)) : 0.0f;
                }

                uint32_t a_p[4] = {
                    pack_bf16x2(p00, p01), pack_bf16x2(p02, p03),
                    pack_bf16x2(p10, p11), pack_bf16x2(p12, p13)
                };
                uint32_t a_ds[4] = {
                    pack_bf16x2(p00 * (dp_t[0][0] - d0), p01 * (dp_t[0][1] - d1)),
                    pack_bf16x2(p02 * (dp_t[0][2] - d0), p03 * (dp_t[0][3] - d1)),
                    pack_bf16x2(p10 * (dp_t[1][0] - d2), p11 * (dp_t[1][1] - d3)),
                    pack_bf16x2(p12 * (dp_t[1][2] - d2), p13 * (dp_t[1][3] - d3))
                };

                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t dob0[2], dob1[2], qb0[2], qb1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(dob0, dob1, sdO_cur, qr, dt * 2);
                    mma_m16n8k16_bf16(dv_acc[dt * 2 + 0], a_p, dob0);
                    mma_m16n8k16_bf16(dv_acc[dt * 2 + 1], a_p, dob1);
                    ldmatrix_b_trans_16x16_swz<DH>(qb0, qb1, sQ_cur, qr, dt * 2);
                    mma_m16n8k16_bf16(dk_acc[dt * 2 + 0], a_ds, qb0);
                    mma_m16n8k16_bf16(dk_acc[dt * 2 + 1], a_ds, qb1);
                }
            }
        }

        if (iter + 1 < total_iters) {
            if (pf_iter < total_iters) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
        cur_q0 += BQ;
        if (cur_q0 >= T) {
            cur_q0 = k0;
            ++cur_gh;
        }
    }

    if (k_warp0 < T) {
        const size_t base = ((size_t)b * Hkv + hkv) * T;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (base + g_k0) * DH;
            __nv_bfloat16* dv_row = dV + (base + g_k0) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                if constexpr (SPLIT_H) {
                    atomic_add_bf16_pair(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                    atomic_add_bf16_pair(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][0], dv_acc[d8][1]);
                } else {
                    store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                    store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][0], dv_acc[d8][1]);
                }
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (base + g_k1) * DH;
            __nv_bfloat16* dv_row = dV + (base + g_k1) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                if constexpr (SPLIT_H) {
                    atomic_add_bf16_pair(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                    atomic_add_bf16_pair(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][2], dv_acc[d8][3]);
                } else {
                    store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                    store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][2], dv_acc[d8][3]);
                }
            }
        }
    }
}

/* ===========================================================================
 * Fast Backward Pass 2 (HAS_D): PTX mma.sync.m16n8k16 dK & dV Kernel (Dh=128)
 *
 *   Used by `osai_flash_attn_wmma_bwd_ex` when `scratch_D_f32` is provided:
 *   - Eliminates `warp_d` split, `sPart` shared-memory exchange, `O_bthd` reads,
 *     and `compute_sD_sLSE` barriers (5 barriers/32 Q-rows -> 1 barrier/32 Q-rows!)
 *   - 4 warps own 16 K-rows x FULL 128 D (`BK=64`, 2x less Q/dO L2/HBM traffic!)
 *   - Half-register K/V: `d=0..63` resident in registers (`k_lo`, `v_lo`),
 *     `d=64..127` resident in swizzled `sK_hi[64][64]`, `sV_hi[64][64]` (16 KB)
 *   - Double-buffered `sQ[2][32][128]`, `sdO[2][32][128]` (32 KB) -> 48 KB EXACT!
 *   - Sequential S_T / dP_T / dV / dK loops -> 255 regs, 0 spills (sm_90a & sm_120a)
 *   - L2-friendly grid `(H|Hkv, nk, B)` keeps batch Q/dO working set hot in L2!
 * =========================================================================== */
template <bool ALIGNED, bool SPLIT_H>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_flash_attn_ptx_bwd_dkdv_128_fast(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ D_buf,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T, int H, int Hkv
) {
    constexpr int DH = 128;
    constexpr int HALF = 64;
    constexpr int THREADS = 128;
    constexpr int BK = 64;
    constexpr int BQ = 32;
    constexpr int NT_D = 8;
    constexpr int NT_HD = 4;
    constexpr int NT_D8 = 16;
    constexpr int NUM_QSUB = BQ / 16;

    struct __align__(16) SmemBwdDKDV128Fast {
        __nv_bfloat16 sK_hi[BK][HALF];
        __nv_bfloat16 sV_hi[BK][HALF];
        __nv_bfloat16 sQ[2][BQ][DH];
        __nv_bfloat16 sdO[2][BQ][DH];
    };
    __shared__ SmemBwdDKDV128Fast smem;
    static_assert(sizeof(SmemBwdDKDV128Fast) <= 49152, "bwd_dkdv_128_fast static smem must be <= 48 KB");
    static_assert(sizeof(smem.sQ[0]) >= (size_t)BK * HALF * sizeof(__nv_bfloat16),
                  "sQ[0] must hold prologue sK_lo[BK][64]");
    static_assert(sizeof(smem.sdO[0]) >= (size_t)BK * HALF * sizeof(__nv_bfloat16),
                  "sdO[0] must hold prologue sV_lo[BK][64]");

    const int gqa_ratio = H / Hkv;
    const int h_base = SPLIT_H ? (int)blockIdx.x : ((int)blockIdx.x * gqa_ratio);
    const int hkv = SPLIT_H ? ((int)blockIdx.x / gqa_ratio) : (int)blockIdx.x;
    const int k_tile = (int)blockIdx.y;
    const int b = (int)blockIdx.z;
    const int head_iters = SPLIT_H ? 1 : gqa_ratio;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int k0 = k_tile * BK;
    const int k_warp0 = k0 + warp * 16;

    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const size_t o_row_stride = (size_t)H * DH;

    __nv_bfloat16* sK_lo_alias = &smem.sQ[0][0][0];
    __nv_bfloat16* sV_lo_alias = &smem.sdO[0][0][0];
    if (k0 + BK <= T) {
        load_tile_128_split_swz<BK, THREADS, true, ALIGNED>(sK_lo_alias, &smem.sK_hi[0][0], k_head, (size_t)DH, k0, T);
        load_tile_128_split_swz<BK, THREADS, true, ALIGNED>(sV_lo_alias, &smem.sV_hi[0][0], v_head, (size_t)DH, k0, T);
    } else {
        load_tile_128_split_swz<BK, THREADS, false, ALIGNED>(sK_lo_alias, &smem.sK_hi[0][0], k_head, (size_t)DH, k0, T);
        load_tile_128_split_swz<BK, THREADS, false, ALIGNED>(sV_lo_alias, &smem.sV_hi[0][0], v_head, (size_t)DH, k0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t k_lo[NT_HD][4];
    uint32_t v_lo[NT_HD][4];
    #pragma unroll
    for (int kt = 0; kt < NT_HD; ++kt) {
        ldmatrix_a_16x16_swz<HALF>(k_lo[kt], sK_lo_alias, warp * 16, kt * 2);
        ldmatrix_a_16x16_swz<HALF>(v_lo[kt], sV_lo_alias, warp * 16, kt * 2);
    }
    __syncthreads();

    float dk_acc[NT_D8][4];
    float dv_acc[NT_D8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_D8; ++d8) {
        dk_acc[d8][0] = 0.0f; dk_acc[d8][1] = 0.0f;
        dk_acc[d8][2] = 0.0f; dk_acc[d8][3] = 0.0f;
        dv_acc[d8][0] = 0.0f; dv_acc[d8][1] = 0.0f;
        dv_acc[d8][2] = 0.0f; dv_acc[d8][3] = 0.0f;
    }

    const float scale = rsqrtf((float)DH);
    const float scale_log2 = scale * kLog2e;
    const int num_q_tiles = (T - k0 + BQ - 1) / BQ;
    const int total_iters = head_iters * num_q_tiles;

    int pf_gh = 0;
    int pf_q0 = k0;
    auto issue_prefetch = [&](int stage) {
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
        const __nv_bfloat16* do_head = dO_bthd + ((size_t)b * T * H + h) * DH;
        if (pf_q0 + BQ <= T) {
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sQ[stage][0][0], q_head, (size_t)DH, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sdO[stage][0][0], do_head, o_row_stride, pf_q0, T);
        } else {
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sQ[stage][0][0], q_head, (size_t)DH, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sdO[stage][0][0], do_head, o_row_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= T) {
            pf_q0 = k0;
            ++pf_gh;
        }
    };

    if (total_iters > 0) {
        issue_prefetch(0);
        cp_async_wait<0>();
        __syncthreads();
    }

    int cur_gh = 0;
    int cur_q0 = k0;
    for (int iter = 0; iter < total_iters; ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        if (iter + 1 < total_iters) {
            issue_prefetch(nxt);
        }

        const int q0 = cur_q0;
        if (k_warp0 < T && q0 + BQ > k_warp0) {
            const int h = h_base + cur_gh;
            const float* lse_head = lse_buf + ((size_t)b * H + h) * T;
            const float* d_head = D_buf + ((size_t)b * H + h) * T;
            const __nv_bfloat16* sQ_cur = &smem.sQ[cur][0][0];
            const __nv_bfloat16* sdO_cur = &smem.sdO[cur][0][0];
            const bool full_tile = (k_warp0 + 15 < T) && (q0 >= k_warp0 + 15) && (q0 + BQ <= T);

            #pragma unroll 1
            for (int qs = 0; qs < NUM_QSUB; ++qs) {
                const int qr = qs * 16;

                float s_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                float dp_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

                #pragma unroll
                for (int kt = 0; kt < NT_HD; ++kt) {
                    uint32_t qb0[2], qb1[2];
                    ldmatrix_b_nt_16x16_swz<DH>(qb0, qb1, sQ_cur, qr, kt * 2);
                    mma_m16n8k16_bf16(s_t[0], k_lo[kt], qb0);
                    mma_m16n8k16_bf16(s_t[1], k_lo[kt], qb1);
                }
                #pragma unroll
                for (int kt = 0; kt < NT_HD; ++kt) {
                    uint32_t ka[4], qb0[2], qb1[2];
                    ldmatrix_a_16x16_swz<HALF>(ka, &smem.sK_hi[0][0], warp * 16, kt * 2);
                    ldmatrix_b_nt_16x16_swz<DH>(qb0, qb1, sQ_cur, qr, 8 + kt * 2);
                    mma_m16n8k16_bf16(s_t[0], ka, qb0);
                    mma_m16n8k16_bf16(s_t[1], ka, qb1);
                }
                #pragma unroll
                for (int kt = 0; kt < NT_HD; ++kt) {
                    uint32_t dob0[2], dob1[2];
                    ldmatrix_b_nt_16x16_swz<DH>(dob0, dob1, sdO_cur, qr, kt * 2);
                    mma_m16n8k16_bf16(dp_t[0], v_lo[kt], dob0);
                    mma_m16n8k16_bf16(dp_t[1], v_lo[kt], dob1);
                }
                #pragma unroll
                for (int kt = 0; kt < NT_HD; ++kt) {
                    uint32_t va[4], dob0[2], dob1[2];
                    ldmatrix_a_16x16_swz<HALF>(va, &smem.sV_hi[0][0], warp * 16, kt * 2);
                    ldmatrix_b_nt_16x16_swz<DH>(dob0, dob1, sdO_cur, qr, 8 + kt * 2);
                    mma_m16n8k16_bf16(dp_t[0], va, dob0);
                    mma_m16n8k16_bf16(dp_t[1], va, dob1);
                }

                uint32_t a_p[4];
                uint32_t a_ds[4];
                {
                    const int gq0 = q0 + qr + tid * 2;
                    const int gq1 = gq0 + 1;
                    const int gq2 = gq0 + 8;
                    const int gq3 = gq2 + 1;
                    if (full_tile) {
                        {
                            const float l0 = __ldg(lse_head + gq0) * kLog2e;
                            const float l1 = __ldg(lse_head + gq1) * kLog2e;
                            const float d0 = __ldg(d_head + gq0);
                            const float d1 = __ldg(d_head + gq1);
                            const float p00 = fast_exp2f(fmaf(s_t[0][0], scale_log2, -l0));
                            const float p01 = fast_exp2f(fmaf(s_t[0][1], scale_log2, -l1));
                            a_p[0] = pack_bf16x2(p00, p01);
                            a_ds[0] = pack_bf16x2(p00 * (dp_t[0][0] - d0), p01 * (dp_t[0][1] - d1));
                            const float p02 = fast_exp2f(fmaf(s_t[0][2], scale_log2, -l0));
                            const float p03 = fast_exp2f(fmaf(s_t[0][3], scale_log2, -l1));
                            a_p[1] = pack_bf16x2(p02, p03);
                            a_ds[1] = pack_bf16x2(p02 * (dp_t[0][2] - d0), p03 * (dp_t[0][3] - d1));
                        }
                        {
                            const float l2 = __ldg(lse_head + gq2) * kLog2e;
                            const float l3 = __ldg(lse_head + gq3) * kLog2e;
                            const float d2 = __ldg(d_head + gq2);
                            const float d3 = __ldg(d_head + gq3);
                            const float p10 = fast_exp2f(fmaf(s_t[1][0], scale_log2, -l2));
                            const float p11 = fast_exp2f(fmaf(s_t[1][1], scale_log2, -l3));
                            a_p[2] = pack_bf16x2(p10, p11);
                            a_ds[2] = pack_bf16x2(p10 * (dp_t[1][0] - d2), p11 * (dp_t[1][1] - d3));
                            const float p12 = fast_exp2f(fmaf(s_t[1][2], scale_log2, -l2));
                            const float p13 = fast_exp2f(fmaf(s_t[1][3], scale_log2, -l3));
                            a_p[3] = pack_bf16x2(p12, p13);
                            a_ds[3] = pack_bf16x2(p12 * (dp_t[1][2] - d2), p13 * (dp_t[1][3] - d3));
                        }
                    } else {
                        const int g_k0 = k_warp0 + gid;
                        const int g_k1 = g_k0 + 8;
                        const bool k0_ok = (g_k0 < T), k1_ok = (g_k1 < T);
                        {
                            const bool q0_ok = (gq0 < T), q1_ok = (gq1 < T);
                            const float l0 = q0_ok ? (__ldg(lse_head + gq0) * kLog2e) : 0.0f;
                            const float l1 = q1_ok ? (__ldg(lse_head + gq1) * kLog2e) : 0.0f;
                            const float d0 = q0_ok ? __ldg(d_head + gq0) : 0.0f;
                            const float d1 = q1_ok ? __ldg(d_head + gq1) : 0.0f;
                            const float p00 = (k0_ok && q0_ok && g_k0 <= gq0) ? fast_exp2f(fmaf(s_t[0][0], scale_log2, -l0)) : 0.0f;
                            const float p01 = (k0_ok && q1_ok && g_k0 <= gq1) ? fast_exp2f(fmaf(s_t[0][1], scale_log2, -l1)) : 0.0f;
                            a_p[0] = pack_bf16x2(p00, p01);
                            a_ds[0] = pack_bf16x2(p00 * (dp_t[0][0] - d0), p01 * (dp_t[0][1] - d1));
                            const float p02 = (k1_ok && q0_ok && g_k1 <= gq0) ? fast_exp2f(fmaf(s_t[0][2], scale_log2, -l0)) : 0.0f;
                            const float p03 = (k1_ok && q1_ok && g_k1 <= gq1) ? fast_exp2f(fmaf(s_t[0][3], scale_log2, -l1)) : 0.0f;
                            a_p[1] = pack_bf16x2(p02, p03);
                            a_ds[1] = pack_bf16x2(p02 * (dp_t[0][2] - d0), p03 * (dp_t[0][3] - d1));
                        }
                        {
                            const bool q2_ok = (gq2 < T), q3_ok = (gq3 < T);
                            const float l2 = q2_ok ? (__ldg(lse_head + gq2) * kLog2e) : 0.0f;
                            const float l3 = q3_ok ? (__ldg(lse_head + gq3) * kLog2e) : 0.0f;
                            const float d2 = q2_ok ? __ldg(d_head + gq2) : 0.0f;
                            const float d3 = q3_ok ? __ldg(d_head + gq3) : 0.0f;
                            const float p10 = (k0_ok && q2_ok && g_k0 <= gq2) ? fast_exp2f(fmaf(s_t[1][0], scale_log2, -l2)) : 0.0f;
                            const float p11 = (k0_ok && q3_ok && g_k0 <= gq3) ? fast_exp2f(fmaf(s_t[1][1], scale_log2, -l3)) : 0.0f;
                            a_p[2] = pack_bf16x2(p10, p11);
                            a_ds[2] = pack_bf16x2(p10 * (dp_t[1][0] - d2), p11 * (dp_t[1][1] - d3));
                            const float p12 = (k1_ok && q2_ok && g_k1 <= gq2) ? fast_exp2f(fmaf(s_t[1][2], scale_log2, -l2)) : 0.0f;
                            const float p13 = (k1_ok && q3_ok && g_k1 <= gq3) ? fast_exp2f(fmaf(s_t[1][3], scale_log2, -l3)) : 0.0f;
                            a_p[3] = pack_bf16x2(p12, p13);
                            a_ds[3] = pack_bf16x2(p12 * (dp_t[1][2] - d2), p13 * (dp_t[1][3] - d3));
                        }
                    }
                }

                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t dob0[2], dob1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(dob0, dob1, sdO_cur, qr, dt * 2);
                    mma_m16n8k16_bf16(dv_acc[dt * 2 + 0], a_p, dob0);
                    mma_m16n8k16_bf16(dv_acc[dt * 2 + 1], a_p, dob1);
                }
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t qb0[2], qb1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(qb0, qb1, sQ_cur, qr, dt * 2);
                    mma_m16n8k16_bf16(dk_acc[dt * 2 + 0], a_ds, qb0);
                    mma_m16n8k16_bf16(dk_acc[dt * 2 + 1], a_ds, qb1);
                }
            }
        }

        if (iter + 1 < total_iters) {
            cp_async_wait<0>();
            __syncthreads();
        }
        cur_q0 += BQ;
        if (cur_q0 >= T) {
            cur_q0 = k0;
            ++cur_gh;
        }
    }

    if (k_warp0 < T) {
        const int g_k0 = k_warp0 + gid;
        const int g_k1 = g_k0 + 8;
        const size_t base = ((size_t)b * Hkv + hkv) * T;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (base + g_k0) * DH;
            __nv_bfloat16* dv_row = dV + (base + g_k0) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                if constexpr (SPLIT_H) {
                    atomic_add_bf16_pair(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                    atomic_add_bf16_pair(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][0], dv_acc[d8][1]);
                } else {
                    store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                    store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][0], dv_acc[d8][1]);
                }
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (base + g_k1) * DH;
            __nv_bfloat16* dv_row = dV + (base + g_k1) * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                if constexpr (SPLIT_H) {
                    atomic_add_bf16_pair(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                    atomic_add_bf16_pair(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][2], dv_acc[d8][3]);
                } else {
                    store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                        dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                    store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                        dv_acc[d8][2], dv_acc[d8][3]);
                }
            }
        }
    }
}

} /* namespace */

extern "C" int osai_flash_attn_wmma_fwd(
    void* stream,
    const void* Q,
    const void* K,
    const void* V,
    void* O_bthd,
    float* lse,
    int B, int T, int H, int Hkv, int Dh
) {
    if (!Q || !K || !V || !O_bthd || !lse) return -1;
    if (B <= 0 || T <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if (Dh != 64 && Dh != 128) return -1;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 grid(H, B, (T + 63) / 64);
    const bool aligned16 = ((((uintptr_t)Q | (uintptr_t)K | (uintptr_t)V | (uintptr_t)O_bthd) & 15u) == 0u);
    if (Dh == 64) {
        if (aligned16) {
            k_flash_attn_ptx_fwd<64, 32, 4, true><<<grid, 128, 0, s>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                (__nv_bfloat16*)O_bthd, lse, T, H, Hkv
            );
        } else {
            k_flash_attn_ptx_fwd<64, 32, 4, false><<<grid, 128, 0, s>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                (__nv_bfloat16*)O_bthd, lse, T, H, Hkv
            );
        }
    } else {
        if (aligned16) {
            k_flash_attn_ptx_fwd<128, 32, 2, true><<<grid, 128, 0, s>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                (__nv_bfloat16*)O_bthd, lse, T, H, Hkv
            );
        } else {
            k_flash_attn_ptx_fwd<128, 32, 2, false><<<grid, 128, 0, s>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                (__nv_bfloat16*)O_bthd, lse, T, H, Hkv
            );
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[OSAI-WMMA-ATTN] fwd launch failed: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

extern "C" int osai_flash_attn_wmma_bwd_ex(
    void* stream,
    const void* Q,
    const void* K,
    const void* V,
    const void* O_bthd,
    const float* lse,
    const void* dO_bthd,
    void* dQ,
    void* dK,
    void* dV,
    int B, int T, int H, int Hkv, int Dh,
    float* scratch_D_f32
) {
    if (!Q || !K || !V || !O_bthd || !lse || !dO_bthd || !dQ || !dK || !dV) return -1;
    if (B <= 0 || T <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if (Dh != 64 && Dh != 128) return -1;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 grid_q(H, B, (T + 63) / 64);
    const bool aligned16 = ((((uintptr_t)Q | (uintptr_t)K | (uintptr_t)V | (uintptr_t)O_bthd |
                              (uintptr_t)dO_bthd | (uintptr_t)dQ | (uintptr_t)dK | (uintptr_t)dV) & 15u) == 0u);
    const bool split_h = aligned16 && (H > Hkv);
    const size_t kv_bytes = (size_t)B * (size_t)Hkv * (size_t)T * (size_t)Dh * sizeof(__nv_bfloat16);
    if (Dh == 64) {
        const int nk = (T + 63) / 64;
        if (aligned16) {
            k_flash_attn_ptx_bwd_dq_64<true><<<grid_q, 128, 0, s>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                (__nv_bfloat16*)dQ, scratch_D_f32, T, H, Hkv
            );
            if (scratch_D_f32 != nullptr) {
                if (split_h) {
                    cudaMemsetAsync(dK, 0, kv_bytes, s);
                    cudaMemsetAsync(dV, 0, kv_bytes, s);
                    dim3 grid_k(H, nk, B);
                    k_flash_attn_ptx_bwd_dkdv_64_fast<true, true><<<grid_k, 128, 0, s>>>(
                        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                        scratch_D_f32, lse, (const __nv_bfloat16*)dO_bthd,
                        (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                    );
                } else {
                    dim3 grid_k(Hkv, nk, B);
                    k_flash_attn_ptx_bwd_dkdv_64_fast<true, false><<<grid_k, 128, 0, s>>>(
                        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                        scratch_D_f32, lse, (const __nv_bfloat16*)dO_bthd,
                        (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                    );
                }
            } else if (split_h) {
                cudaMemsetAsync(dK, 0, kv_bytes, s);
                cudaMemsetAsync(dV, 0, kv_bytes, s);
                dim3 grid_k(H, B, nk);
                k_flash_attn_ptx_bwd_dkdv_64<true, true><<<grid_k, 128, 0, s>>>(
                    (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                    (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                    (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                );
            } else {
                dim3 grid_k(Hkv, B, nk);
                k_flash_attn_ptx_bwd_dkdv_64<true, false><<<grid_k, 128, 0, s>>>(
                    (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                    (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                    (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                );
            }
        } else {
            k_flash_attn_ptx_bwd_dq_64<false><<<grid_q, 128, 0, s>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                (__nv_bfloat16*)dQ, scratch_D_f32, T, H, Hkv
            );
            if (scratch_D_f32 != nullptr) {
                dim3 grid_k(Hkv, nk, B);
                k_flash_attn_ptx_bwd_dkdv_64_fast<false, false><<<grid_k, 128, 0, s>>>(
                    (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                    scratch_D_f32, lse, (const __nv_bfloat16*)dO_bthd,
                    (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                );
            } else {
                dim3 grid_k(Hkv, B, nk);
                k_flash_attn_ptx_bwd_dkdv_64<false, false><<<grid_k, 128, 0, s>>>(
                    (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                    (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                    (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                );
            }
        }
    } else {
        if (aligned16) {
            k_flash_attn_ptx_bwd_dq_128<true><<<grid_q, 128, 0, s>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                (__nv_bfloat16*)dQ, scratch_D_f32, T, H, Hkv
            );
            if (scratch_D_f32 != nullptr) {
                const int nk = (T + 63) / 64;
                if (split_h) {
                    cudaMemsetAsync(dK, 0, kv_bytes, s);
                    cudaMemsetAsync(dV, 0, kv_bytes, s);
                    dim3 grid_k(H, nk, B);
                    k_flash_attn_ptx_bwd_dkdv_128_fast<true, true><<<grid_k, 128, 0, s>>>(
                        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                        scratch_D_f32, lse, (const __nv_bfloat16*)dO_bthd,
                        (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                    );
                } else {
                    dim3 grid_k(Hkv, nk, B);
                    k_flash_attn_ptx_bwd_dkdv_128_fast<true, false><<<grid_k, 128, 0, s>>>(
                        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                        scratch_D_f32, lse, (const __nv_bfloat16*)dO_bthd,
                        (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                    );
                }
            } else {
                const int nk = (T + 31) / 32;
                if (split_h) {
                    cudaMemsetAsync(dK, 0, kv_bytes, s);
                    cudaMemsetAsync(dV, 0, kv_bytes, s);
                    dim3 grid_k(H, B, nk);
                    k_flash_attn_ptx_bwd_dkdv_128<true, true><<<grid_k, 128, 0, s>>>(
                        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                        (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                        (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                    );
                } else {
                    dim3 grid_k(Hkv, B, nk);
                    k_flash_attn_ptx_bwd_dkdv_128<true, false><<<grid_k, 128, 0, s>>>(
                        (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                        (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                        (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                    );
                }
            }
        } else {
            k_flash_attn_ptx_bwd_dq_128<false><<<grid_q, 128, 0, s>>>(
                (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                (__nv_bfloat16*)dQ, scratch_D_f32, T, H, Hkv
            );
            if (scratch_D_f32 != nullptr) {
                const int nk = (T + 63) / 64;
                dim3 grid_k(Hkv, nk, B);
                k_flash_attn_ptx_bwd_dkdv_128_fast<false, false><<<grid_k, 128, 0, s>>>(
                    (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                    scratch_D_f32, lse, (const __nv_bfloat16*)dO_bthd,
                    (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                );
            } else {
                const int nk = (T + 31) / 32;
                dim3 grid_k(Hkv, B, nk);
                k_flash_attn_ptx_bwd_dkdv_128<false, false><<<grid_k, 128, 0, s>>>(
                    (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
                    (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
                    (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
                );
            }
        }
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[OSAI-WMMA-ATTN] bwd launch failed: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}

extern "C" int osai_flash_attn_wmma_bwd(
    void* stream,
    const void* Q,
    const void* K,
    const void* V,
    const void* O_bthd,
    const float* lse,
    const void* dO_bthd,
    void* dQ,
    void* dK,
    void* dV,
    int B, int T, int H, int Hkv, int Dh
) {
    return osai_flash_attn_wmma_bwd_ex(
        stream, Q, K, V, O_bthd, lse, dO_bthd, dQ, dK, dV, B, T, H, Hkv, Dh, nullptr
    );
}
