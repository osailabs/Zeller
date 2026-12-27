#include "osai_advanced.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

using namespace nvcuda;

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

/* Cooperatively load [ROWS, DH] BF16 tile into padded shared memory [ROWS][STRIDE].
 * Uses 128-bit (8 x bf16) vectorized global loads when base pointer & row_stride
 * are 16-byte aligned; safely zero-pads rows with row0 + r >= T. */
template <int ROWS, int DH, int STRIDE>
__device__ __forceinline__ void load_tile_bf16(
    __nv_bfloat16* __restrict__ smem_tile,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int T
) {
    static_assert((DH % 8) == 0 && (STRIDE % 8) == 0, "DH and STRIDE must be multiples of 8");
    constexpr int VEC_PER_ROW = DH / 8;
    const bool aligned = (((uintptr_t)src_base & 15u) == 0u) && ((row_stride & 7u) == 0u);
    if (aligned) {
        constexpr int TOTAL_VEC = ROWS * VEC_PER_ROW;
        for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += blockDim.x) {
            int r = idx / VEC_PER_ROW;
            int c8 = idx - r * VEC_PER_ROW;
            int g_r = row0 + r;
            int4 v = (g_r < T)
                ? *reinterpret_cast<const int4*>(src_base + (size_t)g_r * row_stride + c8 * 8)
                : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(smem_tile + r * STRIDE + c8 * 8) = v;
        }
    } else {
        constexpr int TOTAL_ELEM = ROWS * DH;
        const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
        for (int idx = threadIdx.x; idx < TOTAL_ELEM; idx += blockDim.x) {
            int r = idx / DH;
            int c = idx - r * DH;
            int g_r = row0 + r;
            smem_tile[r * STRIDE + c] = (g_r < T)
                ? src_base[(size_t)g_r * row_stride + c]
                : zero;
        }
    }
}

/* ===========================================================================
 * Forward Kernel: Tensor-Core WMMA BF16 Causal GQA FlashAttention-2
 *
 * Block tile: BR=64 query rows (4 warps x 16 rows/warp), BC=32 K/V cols.
 * Shared memory budget (strictly <= 48 KB):
 *   Dh=64 : 31,488 B (30.75 KB)
 *   Dh=128: 47,872 B (46.75 KB)
 * =========================================================================== */
template <int DH>
__global__ void __launch_bounds__(128) k_flash_attn_wmma_fwd(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O_bthd,
    float* __restrict__ lse_out,
    int T, int H, int Hkv
) {
    constexpr int WARPS = 4;
    constexpr int BR = 64; /* WARPS * 16 */
    constexpr int BC = 32;
    constexpr int STRIDE_DH = DH + 8; /* 16-byte aligned + skews banks */
    constexpr int NT_D = DH / 16;
    constexpr int NT_C = BC / 16;     /* 2 */

    struct __align__(16) SmemFwd {
        __nv_bfloat16 sQ[BR][STRIDE_DH];
        __nv_bfloat16 sK[BC][STRIDE_DH];
        __nv_bfloat16 sV[BC][STRIDE_DH];
        float sS[WARPS][16][BC];          /* reused as sO_tmp[w][16][16] */
        __nv_bfloat16 sP[WARPS][16][BC];
        float sM[WARPS][16];
        float sL[WARPS][16];
        float sAlpha[WARPS][16];
    };
    __shared__ SmemFwd smem;
    static_assert(sizeof(SmemFwd) <= 49152, "Forward shared memory must be <= 48 KB");

    const int q_tile = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int gqa_ratio = H / Hkv;
    const int hkv = h / gqa_ratio;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;

    const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;

    /* Load Q tile [BR, DH] once for the entire block */
    load_tile_bf16<BR, DH, STRIDE_DH>(&smem.sQ[0][0], q_head, (size_t)DH, q0, T);

    if (lane < 16) {
        smem.sM[warp][lane] = -1e30f;
        smem.sL[warp][lane] = 0.0f;
        smem.sAlpha[warp][lane] = 1.0f;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_o[NT_D];
    #pragma unroll
    for (int dt = 0; dt < NT_D; ++dt) {
        wmma::fill_fragment(frag_o[dt], 0.0f);
    }

    const float scale = rsqrtf((float)DH);
    const int max_k_tile = min(T, q0 + BR);

    __syncthreads();

    for (int k0 = 0; k0 < max_k_tile; k0 += BC) {
        /* Cooperatively load K and V tiles [BC, DH] */
        load_tile_bf16<BC, DH, STRIDE_DH>(&smem.sK[0][0], k_head, (size_t)DH, k0, T);
        load_tile_bf16<BC, DH, STRIDE_DH>(&smem.sV[0][0], v_head, (size_t)DH, k0, T);
        __syncthreads();

        /* Skip tiles that are strictly future or completely past T for this warp */
        if (q_warp0 < T && k0 <= q_warp0 + 15) {
            /* 1) S = Q_w @ K^T  ([16, DH] @ [DH, 32] -> [16, 32]) */
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s[NT_C];
            #pragma unroll
            for (int nt = 0; nt < NT_C; ++nt) {
                wmma::fill_fragment(frag_s[nt], 0.0f);
            }

            #pragma unroll
            for (int kt = 0; kt < NT_D; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q;
                wmma::load_matrix_sync(frag_q, &smem.sQ[warp * 16][kt * 16], STRIDE_DH);
                #pragma unroll
                for (int nt = 0; nt < NT_C; ++nt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_kt;
                    wmma::load_matrix_sync(frag_kt, &smem.sK[nt * 16][kt * 16], STRIDE_DH);
                    wmma::mma_sync(frag_s[nt], frag_q, frag_kt, frag_s[nt]);
                }
            }

            #pragma unroll
            for (int nt = 0; nt < NT_C; ++nt) {
                wmma::store_matrix_sync(&smem.sS[warp][0][nt * 16], frag_s[nt], BC, wmma::mem_row_major);
            }
            __syncwarp();

            /* 2) Online softmax per row (warp-private, 1 lane per column across BC=32) */
            const int k_pos = k0 + lane;
            const bool k_valid = (k_pos < T);
            bool any_rescale = false;

            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int q_pos = q_warp0 + r;
                const bool valid = (q_pos < T) && k_valid && (k_pos <= q_pos);
                const float s_val = valid ? (smem.sS[warp][r][lane] * scale) : -1e30f;
                const float row_max = warp_reduce_max(s_val);

                const float m_old = smem.sM[warp][r];
                float alpha_m = 1.0f;
                float p = 0.0f;

                if (row_max > -1e29f) {
                    const float m_new = fmaxf(m_old, row_max);
                    alpha_m = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
                    p = valid ? expf(s_val - m_new) : 0.0f;
                    const float row_sum = warp_reduce_sum(p);
                    if (alpha_m != 1.0f) any_rescale = true;
                    if (lane == 0) {
                        smem.sAlpha[warp][r] = alpha_m;
                        smem.sL[warp][r] = smem.sL[warp][r] * alpha_m + row_sum;
                        smem.sM[warp][r] = m_new;
                    }
                } else {
                    if (lane == 0) {
                        smem.sAlpha[warp][r] = 1.0f;
                    }
                }
                smem.sP[warp][r][lane] = __float2bfloat16_rn(p);
            }
            __syncwarp();

            /* 3) Portable WMMA O rescale using sS[warp] as a [16, 16] FP32 scratch tile */
            if (__any_sync(0xffffffffu, any_rescale)) {
                float* sO_tmp = &smem.sS[warp][0][0];
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    wmma::store_matrix_sync(sO_tmp, frag_o[dt], 16, wmma::mem_row_major);
                    __syncwarp();
                    #pragma unroll
                    for (int idx = lane; idx < 256; idx += 32) {
                        sO_tmp[idx] *= smem.sAlpha[warp][idx >> 4];
                    }
                    __syncwarp();
                    wmma::load_matrix_sync(frag_o[dt], sO_tmp, 16, wmma::mem_row_major);
                    __syncwarp();
                }
            }

            /* 4) O += P @ V  ([16, 32] @ [32, DH] -> [16, DH]) */
            #pragma unroll
            for (int kt = 0; kt < NT_C; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_p;
                wmma::load_matrix_sync(frag_p, &smem.sP[warp][0][kt * 16], BC);
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_v;
                    wmma::load_matrix_sync(frag_v, &smem.sV[kt * 16][dt * 16], STRIDE_DH);
                    wmma::mma_sync(frag_o[dt], frag_p, frag_v, frag_o[dt]);
                }
            }
        }
        __syncthreads();
    }

    /* Epilogue: normalize by 1 / l_i and store O_bthd[B, T, H, DH] and lse[B, H, T] */
    if (q_warp0 < T) {
        float* sO_tmp = &smem.sS[warp][0][0];
        #pragma unroll
        for (int dt = 0; dt < NT_D; ++dt) {
            wmma::store_matrix_sync(sO_tmp, frag_o[dt], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4;
                const int c = idx & 15;
                const int g_q = q_warp0 + r;
                if (g_q < T) {
                    const float inv_l = 1.0f / fmaxf(smem.sL[warp][r], 1e-12f);
                    const size_t off = (((size_t)b * T + g_q) * H + h) * DH + dt * 16 + c;
                    O_bthd[off] = __float2bfloat16_rn(sO_tmp[idx] * inv_l);
                }
            }
            __syncwarp();
        }
        if (lane < 16) {
            const int g_q = q_warp0 + lane;
            if (g_q < T) {
                const float l = fmaxf(smem.sL[warp][lane], 1e-12f);
                lse_out[((size_t)b * H + h) * T + g_q] = smem.sM[warp][lane] + logf(l);
            }
        }
    }
}

/* ===========================================================================
 * Backward Pass 1: Tensor-Core WMMA dQ Kernel (Zero Atomics!)
 *
 * Block tile: BR=32 query rows, BC=32 K/V cols, 4 warps arranged as 2x2:
 *   warp_m = warp >> 1  (0..1 -> Q rows [0..15] or [16..31])
 *   warp_n = warp & 1   (0..1 -> K cols [0..15] or [16..31] in S/dP/dS;
 *                                DH half [0..DH/2-1] or [DH/2..DH-1] in dQ)
 *
 * Tensor-Core ops per K-tile:
 *   S  = Q @ K^T   (WMMA)
 *   dP = dO @ V^T  (WMMA)
 *   dQ += dS @ K   (WMMA)
 *
 * Shared memory budget (strictly <= 48 KB):
 *   Dh=64 : 28,928 B (28.25 KB)
 *   Dh=128: 45,312 B (44.25 KB)
 * =========================================================================== */
template <int DH>
__global__ void __launch_bounds__(128) k_flash_attn_wmma_bwd_dq(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ O_bthd,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO_bthd,
    __nv_bfloat16* __restrict__ dQ,
    int T, int H, int Hkv
) {
    constexpr int WARPS = 4;
    constexpr int BR = 32;
    constexpr int BC = 32;
    constexpr int STRIDE_DH = DH + 8;
    constexpr int HALF_D = DH / 2;
    constexpr int NT_HALF_D = HALF_D / 16; /* 2 for Dh=64, 4 for Dh=128 */
    constexpr int NT_D = DH / 16;

    struct __align__(16) SmemBwdDQ {
        __nv_bfloat16 sQ[BR][STRIDE_DH];
        __nv_bfloat16 sdO[BR][STRIDE_DH];
        __nv_bfloat16 sK[BC][STRIDE_DH];
        __nv_bfloat16 sV[BC][STRIDE_DH];
        float sS[WARPS][16][16];    /* reused as [16][16] dQ epilogue buffer */
        float sdP[WARPS][16][16];
        __nv_bfloat16 sdS[BR][BC];
        float sD[BR];
        float sLSE[BR];
    };
    __shared__ SmemBwdDQ smem;
    static_assert(sizeof(SmemBwdDQ) <= 49152, "Backward dQ shared memory must be <= 48 KB");

    const int q_tile = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int q0 = q_tile * BR;

    const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* o_head = O_bthd + ((size_t)b * T * H + h) * DH;
    const __nv_bfloat16* do_head = dO_bthd + ((size_t)b * T * H + h) * DH;
    const float* lse_head = lse_buf + ((size_t)b * H + h) * T;

    /* Load Q and dO [32, DH] once per block */
    load_tile_bf16<BR, DH, STRIDE_DH>(&smem.sQ[0][0], q_head, (size_t)DH, q0, T);
    load_tile_bf16<BR, DH, STRIDE_DH>(&smem.sdO[0][0], do_head, (size_t)H * DH, q0, T);

    /* Compute sD[r] = sum_d(dO[r, d] * O[r, d]) and load sLSE[r] */
    constexpr int ELEMS = DH / 32;
    for (int qr = warp; qr < BR; qr += WARPS) {
        const int g_q = q0 + qr;
        float d_val = 0.0f;
        if (g_q < T) {
            const __nv_bfloat16* o_row = o_head + (size_t)g_q * H * DH;
            const __nv_bfloat16* do_row = do_head + (size_t)g_q * H * DH;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                const int d = lane + e * 32;
                d_val += __bfloat162float(do_row[d]) * __bfloat162float(o_row[d]);
            }
            d_val = warp_reduce_sum(d_val);
            if (lane == 0) {
                smem.sD[qr] = d_val;
                smem.sLSE[qr] = lse_head[g_q];
            }
        } else if (lane == 0) {
            smem.sD[qr] = 0.0f;
            smem.sLSE[qr] = 0.0f;
        }
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dq[NT_HALF_D];
    #pragma unroll
    for (int dt = 0; dt < NT_HALF_D; ++dt) {
        wmma::fill_fragment(frag_dq[dt], 0.0f);
    }

    const float scale = rsqrtf((float)DH);
    const int max_k_tile = min(T, q0 + BR);

    __syncthreads();

    for (int k0 = 0; k0 < max_k_tile; k0 += BC) {
        load_tile_bf16<BC, DH, STRIDE_DH>(&smem.sK[0][0], k_head, (size_t)DH, k0, T);
        load_tile_bf16<BC, DH, STRIDE_DH>(&smem.sV[0][0], v_head, (size_t)DH, k0, T);
        __syncthreads();

        /* 1) Each warp (warp_m, warp_n) computes its [16, 16] S and dP tiles */
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dp;
        wmma::fill_fragment(frag_s, 0.0f);
        wmma::fill_fragment(frag_dp, 0.0f);

        #pragma unroll
        for (int kt = 0; kt < NT_D; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_kt;
            wmma::load_matrix_sync(frag_q, &smem.sQ[warp_m * 16][kt * 16], STRIDE_DH);
            wmma::load_matrix_sync(frag_kt, &smem.sK[warp_n * 16][kt * 16], STRIDE_DH);
            wmma::mma_sync(frag_s, frag_q, frag_kt, frag_s);

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_do;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_vt;
            wmma::load_matrix_sync(frag_do, &smem.sdO[warp_m * 16][kt * 16], STRIDE_DH);
            wmma::load_matrix_sync(frag_vt, &smem.sV[warp_n * 16][kt * 16], STRIDE_DH);
            wmma::mma_sync(frag_dp, frag_do, frag_vt, frag_dp);
        }

        wmma::store_matrix_sync(&smem.sS[warp][0][0], frag_s, 16, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.sdP[warp][0][0], frag_dp, 16, wmma::mem_row_major);
        __syncwarp();

        /* 2) Compute causal-masked dS = p * (dP - D) * scale into sdS[32][32] */
        #pragma unroll
        for (int idx = lane; idx < 256; idx += 32) {
            const int r_loc = idx >> 4;
            const int c_loc = idx & 15;
            const int qr = warp_m * 16 + r_loc;
            const int kr = warp_n * 16 + c_loc;
            const int g_q = q0 + qr;
            const int g_k = k0 + kr;
            float ds = 0.0f;
            if (g_q < T && g_k < T && g_k <= g_q) {
                const float s_val = smem.sS[warp][r_loc][c_loc] * scale;
                const float p = expf(s_val - smem.sLSE[qr]);
                ds = p * (smem.sdP[warp][r_loc][c_loc] - smem.sD[qr]) * scale;
            }
            smem.sdS[qr][kr] = __float2bfloat16_rn(ds);
        }
        __syncthreads();

        /* 3) dQ += dS @ K  (warp owns Q rows warp_m*16..+15, D cols warp_n*HALF_D..+HALF_D-1) */
        const int d_base = warp_n * HALF_D;
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_ds;
            wmma::load_matrix_sync(frag_ds, &smem.sdS[warp_m * 16][kt * 16], BC);
            #pragma unroll
            for (int dt = 0; dt < NT_HALF_D; ++dt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_k;
                wmma::load_matrix_sync(frag_k, &smem.sK[kt * 16][d_base + dt * 16], STRIDE_DH);
                wmma::mma_sync(frag_dq[dt], frag_ds, frag_k, frag_dq[dt]);
            }
        }
        __syncthreads();
    }

    /* Epilogue: store dQ[B, H, T, DH] */
    const int q_warp0 = q0 + warp_m * 16;
    if (q_warp0 < T) {
        const int d_base = warp_n * HALF_D;
        float* sTmp = &smem.sS[warp][0][0];
        #pragma unroll
        for (int dt = 0; dt < NT_HALF_D; ++dt) {
            wmma::store_matrix_sync(sTmp, frag_dq[dt], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4;
                const int c = idx & 15;
                const int g_q = q_warp0 + r;
                if (g_q < T) {
                    const size_t off = (((size_t)b * H + h) * T + g_q) * DH + d_base + dt * 16 + c;
                    dQ[off] = __float2bfloat16_rn(sTmp[idx]);
                }
            }
            __syncwarp();
        }
    }
}

/* ===========================================================================
 * Backward Pass 2: Tensor-Core WMMA dK & dV Kernel (Zero Atomics across GQA!)
 *
 * Block tile: BK=32 K/V rows, BQ=32 Q rows, 4 warps arranged as 2x2:
 *   warp_m = warp >> 1  (0..1 -> Q rows in S/dP; K rows [0..15] or [16..31] in dK/dV)
 *   warp_n = warp & 1   (0..1 -> K cols in S/dP; DH half [0..DH/2-1] or [DH/2..DH-1] in dK/dV)
 *
 * Tensor-Core ops per Q-tile:
 *   S  = Q @ K^T    (WMMA)
 *   dP = dO @ V^T   (WMMA)
 *   dV += P^T @ dO  (WMMA)
 *   dK += dS^T @ Q  (WMMA)
 *
 * Shared memory budget (strictly <= 48 KB):
 *   Dh=64 : 30,976 B (30.25 KB)
 *   Dh=128: 47,360 B (46.25 KB)
 * =========================================================================== */
template <int DH>
__global__ void __launch_bounds__(128) k_flash_attn_wmma_bwd_dkdv(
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
    constexpr int WARPS = 4;
    constexpr int BQ = 32;
    constexpr int BK = 32;
    constexpr int STRIDE_DH = DH + 8;
    constexpr int HALF_D = DH / 2;
    constexpr int NT_HALF_D = HALF_D / 16; /* 2 for Dh=64, 4 for Dh=128 */
    constexpr int NT_D = DH / 16;

    struct __align__(16) SmemBwdDKDV {
        __nv_bfloat16 sK[BK][STRIDE_DH];
        __nv_bfloat16 sV[BK][STRIDE_DH];
        __nv_bfloat16 sQ[BQ][STRIDE_DH];
        __nv_bfloat16 sdO[BQ][STRIDE_DH];
        float sS[WARPS][16][16];    /* reused as [16][16] dK/dV epilogue buffer */
        float sdP[WARPS][16][16];
        __nv_bfloat16 sP[BQ][BK];
        __nv_bfloat16 sdS[BQ][BK];
        float sD[BQ];
        float sLSE[BQ];
    };
    __shared__ SmemBwdDKDV smem;
    static_assert(sizeof(SmemBwdDKDV) <= 49152, "Backward dK/dV shared memory must be <= 48 KB");

    const int k_tile = blockIdx.x;
    const int hkv = blockIdx.y;
    const int b = blockIdx.z;
    const int gqa_ratio = H / Hkv;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_m = warp >> 1;
    const int warp_n = warp & 1;
    const int k0 = k_tile * BK;

    const __nv_bfloat16* k_head = K + ((size_t)b * Hkv + hkv) * (size_t)T * DH;
    const __nv_bfloat16* v_head = V + ((size_t)b * Hkv + hkv) * (size_t)T * DH;

    /* Load K and V [32, DH] once per block */
    load_tile_bf16<BK, DH, STRIDE_DH>(&smem.sK[0][0], k_head, (size_t)DH, k0, T);
    load_tile_bf16<BK, DH, STRIDE_DH>(&smem.sV[0][0], v_head, (size_t)DH, k0, T);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dk[NT_HALF_D];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dv[NT_HALF_D];
    #pragma unroll
    for (int dt = 0; dt < NT_HALF_D; ++dt) {
        wmma::fill_fragment(frag_dk[dt], 0.0f);
        wmma::fill_fragment(frag_dv[dt], 0.0f);
    }

    const float scale = rsqrtf((float)DH);
    constexpr int ELEMS = DH / 32;

    __syncthreads();

    for (int gh = 0; gh < gqa_ratio; ++gh) {
        const int h = hkv * gqa_ratio + gh;
        const __nv_bfloat16* q_head = Q + ((size_t)b * H + h) * (size_t)T * DH;
        const __nv_bfloat16* o_head = O_bthd + ((size_t)b * T * H + h) * DH;
        const __nv_bfloat16* do_head = dO_bthd + ((size_t)b * T * H + h) * DH;
        const float* lse_head = lse_buf + ((size_t)b * H + h) * T;

        for (int q0 = k0; q0 < T; q0 += BQ) {
            load_tile_bf16<BQ, DH, STRIDE_DH>(&smem.sQ[0][0], q_head, (size_t)DH, q0, T);
            load_tile_bf16<BQ, DH, STRIDE_DH>(&smem.sdO[0][0], do_head, (size_t)H * DH, q0, T);

            for (int qr = warp; qr < BQ; qr += WARPS) {
                const int g_q = q0 + qr;
                float d_val = 0.0f;
                if (g_q < T) {
                    const __nv_bfloat16* o_row = o_head + (size_t)g_q * H * DH;
                    const __nv_bfloat16* do_row = do_head + (size_t)g_q * H * DH;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        const int d = lane + e * 32;
                        d_val += __bfloat162float(do_row[d]) * __bfloat162float(o_row[d]);
                    }
                    d_val = warp_reduce_sum(d_val);
                    if (lane == 0) {
                        smem.sD[qr] = d_val;
                        smem.sLSE[qr] = lse_head[g_q];
                    }
                } else if (lane == 0) {
                    smem.sD[qr] = 0.0f;
                    smem.sLSE[qr] = 0.0f;
                }
            }
            __syncthreads();

            /* 1) Each warp (warp_m, warp_n) computes its [16, 16] S and dP tiles */
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_s;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> frag_dp;
            wmma::fill_fragment(frag_s, 0.0f);
            wmma::fill_fragment(frag_dp, 0.0f);

            #pragma unroll
            for (int kt = 0; kt < NT_D; ++kt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_kt;
                wmma::load_matrix_sync(frag_q, &smem.sQ[warp_m * 16][kt * 16], STRIDE_DH);
                wmma::load_matrix_sync(frag_kt, &smem.sK[warp_n * 16][kt * 16], STRIDE_DH);
                wmma::mma_sync(frag_s, frag_q, frag_kt, frag_s);

                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_do;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_vt;
                wmma::load_matrix_sync(frag_do, &smem.sdO[warp_m * 16][kt * 16], STRIDE_DH);
                wmma::load_matrix_sync(frag_vt, &smem.sV[warp_n * 16][kt * 16], STRIDE_DH);
                wmma::mma_sync(frag_dp, frag_do, frag_vt, frag_dp);
            }

            wmma::store_matrix_sync(&smem.sS[warp][0][0], frag_s, 16, wmma::mem_row_major);
            wmma::store_matrix_sync(&smem.sdP[warp][0][0], frag_dp, 16, wmma::mem_row_major);
            __syncwarp();

            /* 2) Causal-masked P and dS into sP[32][32] and sdS[32][32] */
            #pragma unroll
            for (int idx = lane; idx < 256; idx += 32) {
                const int r_loc = idx >> 4;
                const int c_loc = idx & 15;
                const int qr = warp_m * 16 + r_loc;
                const int kr = warp_n * 16 + c_loc;
                const int g_q = q0 + qr;
                const int g_k = k0 + kr;
                float p = 0.0f;
                float ds = 0.0f;
                if (g_q < T && g_k < T && g_k <= g_q) {
                    const float s_val = smem.sS[warp][r_loc][c_loc] * scale;
                    p = expf(s_val - smem.sLSE[qr]);
                    ds = p * (smem.sdP[warp][r_loc][c_loc] - smem.sD[qr]) * scale;
                }
                smem.sP[qr][kr] = __float2bfloat16_rn(p);
                smem.sdS[qr][kr] = __float2bfloat16_rn(ds);
            }
            __syncthreads();

            /* 3) dV += P^T @ dO, dK += dS^T @ Q
             *    warp owns K rows warp_m*16..+15, D cols warp_n*HALF_D..+HALF_D-1 */
            const int d_base = warp_n * HALF_D;
            #pragma unroll
            for (int qt = 0; qt < 2; ++qt) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_pt;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_dst;
                wmma::load_matrix_sync(frag_pt, &smem.sP[qt * 16][warp_m * 16], BK);
                wmma::load_matrix_sync(frag_dst, &smem.sdS[qt * 16][warp_m * 16], BK);
                #pragma unroll
                for (int dt = 0; dt < NT_HALF_D; ++dt) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_do;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q;
                    wmma::load_matrix_sync(frag_do, &smem.sdO[qt * 16][d_base + dt * 16], STRIDE_DH);
                    wmma::load_matrix_sync(frag_q, &smem.sQ[qt * 16][d_base + dt * 16], STRIDE_DH);
                    wmma::mma_sync(frag_dv[dt], frag_pt, frag_do, frag_dv[dt]);
                    wmma::mma_sync(frag_dk[dt], frag_dst, frag_q, frag_dk[dt]);
                }
            }
            __syncthreads();
        }
    }

    /* Epilogue: store dK[B, Hkv, T, DH] and dV[B, Hkv, T, DH] */
    const int k_warp0 = k0 + warp_m * 16;
    if (k_warp0 < T) {
        const int d_base = warp_n * HALF_D;
        float* sTmp = &smem.sS[warp][0][0];
        #pragma unroll
        for (int dt = 0; dt < NT_HALF_D; ++dt) {
            wmma::store_matrix_sync(sTmp, frag_dk[dt], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4;
                const int c = idx & 15;
                const int g_k = k_warp0 + r;
                if (g_k < T) {
                    const size_t off = (((size_t)b * Hkv + hkv) * T + g_k) * DH + d_base + dt * 16 + c;
                    dK[off] = __float2bfloat16_rn(sTmp[idx]);
                }
            }
            __syncwarp();

            wmma::store_matrix_sync(sTmp, frag_dv[dt], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4;
                const int c = idx & 15;
                const int g_k = k_warp0 + r;
                if (g_k < T) {
                    const size_t off = (((size_t)b * Hkv + hkv) * T + g_k) * DH + d_base + dt * 16 + c;
                    dV[off] = __float2bfloat16_rn(sTmp[idx]);
                }
            }
            __syncwarp();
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
    dim3 grid((T + 63) / 64, H, B);
    if (Dh == 64) {
        k_flash_attn_wmma_fwd<64><<<grid, 128, 0, s>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (__nv_bfloat16*)O_bthd, lse, T, H, Hkv
        );
    } else {
        k_flash_attn_wmma_fwd<128><<<grid, 128, 0, s>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (__nv_bfloat16*)O_bthd, lse, T, H, Hkv
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[OSAI-WMMA-ATTN] fwd launch failed: %s\n", cudaGetErrorString(err));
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
    if (!Q || !K || !V || !O_bthd || !lse || !dO_bthd || !dQ || !dK || !dV) return -1;
    if (B <= 0 || T <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if (Dh != 64 && Dh != 128) return -1;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    dim3 grid_q((T + 31) / 32, H, B);
    dim3 grid_k((T + 31) / 32, Hkv, B);
    if (Dh == 64) {
        k_flash_attn_wmma_bwd_dq<64><<<grid_q, 128, 0, s>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
            (__nv_bfloat16*)dQ, T, H, Hkv
        );
        k_flash_attn_wmma_bwd_dkdv<64><<<grid_k, 128, 0, s>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
            (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
        );
    } else {
        k_flash_attn_wmma_bwd_dq<128><<<grid_q, 128, 0, s>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
            (__nv_bfloat16*)dQ, T, H, Hkv
        );
        k_flash_attn_wmma_bwd_dkdv<128><<<grid_k, 128, 0, s>>>(
            (const __nv_bfloat16*)Q, (const __nv_bfloat16*)K, (const __nv_bfloat16*)V,
            (const __nv_bfloat16*)O_bthd, lse, (const __nv_bfloat16*)dO_bthd,
            (__nv_bfloat16*)dK, (__nv_bfloat16*)dV, T, H, Hkv
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[OSAI-WMMA-ATTN] bwd launch failed: %s\n", cudaGetErrorString(err));
        return (int)err;
    }
    return 0;
}
