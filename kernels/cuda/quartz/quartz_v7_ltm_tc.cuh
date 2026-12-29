#ifndef QUARTZ_V7_LTM_TC_CUH
#define QUARTZ_V7_LTM_TC_CUH

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>
#include <cstring>

namespace qv7_ltm {

constexpr int kBM = 64;
constexpr int kThreads = 128; /* 4 warps, each warp owns 16 tokens */

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ bool better_pair(float va, int ia, float vb, int ib) {
    return (va > vb) || (va == vb && ia < ib);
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

/* XOR swizzle for 32-BF16 (64 B) row stride: c8_swz = c8 ^ ((r >> 1) & 3) */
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

/* Pure-register descending Top-CW insert & pop (compile-time indices, no early return -> 0 stack, 0 spills!). */
template <int CW>
__device__ __forceinline__ void topk_insert_desc(float (&tv)[CW], int (&ti)[CW], float val, int idx) {
    if (better_pair(val, idx, tv[CW - 1], ti[CW - 1])) {
        tv[CW - 1] = val;
        ti[CW - 1] = idx;
        #pragma unroll
        for (int i = CW - 1; i > 0; --i) {
            const float pv = tv[i - 1];
            const int pi = ti[i - 1];
            const float cv = tv[i];
            const int ci = ti[i];
            const bool sw = better_pair(cv, ci, pv, pi);
            tv[i - 1] = sw ? cv : pv;
            ti[i - 1] = sw ? ci : pi;
            tv[i] = sw ? pv : cv;
            ti[i] = sw ? pi : ci;
        }
    }
}

template <int CW>
__device__ __forceinline__ void topk_pop_front(float (&tv)[CW], int (&ti)[CW]) {
    #pragma unroll
    for (int i = 0; i < CW - 1; ++i) {
        tv[i] = tv[i + 1];
        ti[i] = ti[i + 1];
    }
    tv[CW - 1] = -FLT_MAX;
    ti[CW - 1] = 0x7fffffff;
}

/* O(1) lazy-reject unsorted Top-CW insert (rejects ~90% of keys with 1 compare,
 * zero compare-swap chain on miss!) + end-of-sweep exact descending sort. */
template <int CW>
__device__ __forceinline__ void topk_lazy_update(
    float (&tv)[CW], int (&ti)[CW],
    float& min_v, int& min_i, int& min_p,
    float val, int idx
) {
    if (!better_pair(val, idx, min_v, min_i)) return;
    #pragma unroll
    for (int i = 0; i < CW; ++i) {
        if (i == min_p) {
            tv[i] = val;
            ti[i] = idx;
        }
    }
    float nmv = tv[0];
    int nmi = ti[0];
    int nmp = 0;
    #pragma unroll
    for (int i = 1; i < CW; ++i) {
        if (better_pair(nmv, nmi, tv[i], ti[i])) {
            nmv = tv[i];
            nmi = ti[i];
            nmp = i;
        }
    }
    min_v = nmv;
    min_i = nmi;
    min_p = nmp;
}

template <int CW>
__device__ __forceinline__ void topk_sort_desc(float (&tv)[CW], int (&ti)[CW]) {
    #pragma unroll
    for (int i = 0; i < CW; ++i) {
        #pragma unroll
        for (int j = i + 1; j < CW; ++j) {
            if (better_pair(tv[j], ti[j], tv[i], ti[i])) {
                const float sv = tv[i]; tv[i] = tv[j]; tv[j] = sv;
                const int si = ti[i]; ti[i] = ti[j]; ti[j] = si;
            }
        }
    }
}

/* 4-lane butterfly argmax + pop across lanes sharing the same row (tid = lane & 3). */
template <int CW>
__device__ __forceinline__ void quad_merge_pop(float (&tv)[CW], int (&ti)[CW], float& out_v, int& out_i) {
    float bv = tv[0];
    int bi = ti[0];
    float ov = __shfl_xor_sync(0xffffffffu, bv, 1);
    int oi = __shfl_xor_sync(0xffffffffu, bi, 1);
    if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    ov = __shfl_xor_sync(0xffffffffu, bv, 2);
    oi = __shfl_xor_sync(0xffffffffu, bi, 2);
    if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    if (ti[0] == bi && bi != 0x7fffffff) {
        topk_pop_front<CW>(tv, ti);
    }
    out_v = bv;
    out_i = bi;
}

/* Helper: total dynamic SMEM bytes required by k_ltm_sparse_fwd_tc<DP_PANELS, CW_CAP>. */
template <int DP_PANELS, int CW_CAP>
__host__ __device__ __forceinline__ size_t ltm_tc_smem_bytes(int G_pad) {
    const size_t k_pair = static_cast<size_t>(2 * DP_PANELS) * static_cast<size_t>(G_pad) * 32u * sizeof(__nv_bfloat16);
    const size_t sel_pair = static_cast<size_t>(kBM) * static_cast<size_t>(CW_CAP) * 2u * sizeof(float);
    const size_t kv_region = (k_pair > sel_pair) ? k_pair : sel_pair;
    const size_t q_bytes = static_cast<size_t>(kBM) * 32u * 2u * sizeof(__nv_bfloat16);
    const size_t top_bytes = static_cast<size_t>(kBM) * static_cast<size_t>(CW_CAP) * 4u * sizeof(float);
    const size_t scratch = (q_bytes > top_bytes) ? q_bytes : top_bytes;
    return kv_region + scratch;
}

/* BF16-SMEM Tensor-Core Product-Key LTM Forward (mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32):
 *   - Supports DP_PANELS == 1 (d_pk_h = 32) and DP_PANELS == 2 (d_pk_h = 64).
 *   - Keeps K1, K2 in BF16 swz32 SMEM -> 2x smaller than FP32 (G=192, DP=32: 24 KB total!).
 *   - Maintains exact running Top-cand_w in pure registers (NO [BM, 2*G] score buffer in SMEM!).
 *   - Works up to G=256 (CW_CAP=8) and G=208 (CW_CAP=16) in <= 46 KB dynamic SMEM!
 *   - Exact deterministic better_pair tie-breaking + exact FP32 softmax + coalesced uint4 V gather!
 *
 * Dynamic SMEM layout (byte offsets):
 *   s_k1:    DP_PANELS * G_pad * 32 * sizeof(bf16)
 *   s_k2:    DP_PANELS * G_pad * 32 * sizeof(bf16)
 *   scratch: max(kBM * 32 * 2 * sizeof(bf16), kBM * 4 * CW_CAP * sizeof(float))
 *     - Phase A: s_q1[64, 32] + s_q2[64, 32] (8,192 B, loaded one DP_PANEL at a time into regs!)
 *     - Phase B: top1_val/idx[64, CW_CAP] + top2_val/idx[64, CW_CAP]
 *                (8,192 B for CW_CAP=8, 16,384 B for CW_CAP=16)
 *     - Phase C: sel_slot[64, CW_CAP] + sel_w[64, CW_CAP] written over dead s_k1!
 *
 * Note: For CW_CAP=16, we process one row per thread (r0 then r1) to keep register count low
 *       and guarantee 0 spills / 0 stack frame on sm_120a!
 */
template <int DP_PANELS, int CW_CAP>
__global__ void __launch_bounds__(kThreads) k_ltm_sparse_fwd_tc(
    int BT, int H_lt, int G, int G_pad, int d_v_lt, int top_m, int cand_w,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k1,
    const __nv_bfloat16* __restrict__ k2,
    const __nv_bfloat16* __restrict__ v_mem,
    __nv_bfloat16* __restrict__ out_r,
    int32_t* __restrict__ top_slot,
    uint16_t* __restrict__ top_i,
    uint16_t* __restrict__ top_j,
    float* __restrict__ top_w
) {
    extern __shared__ uint8_t smem_raw[];
    const size_t panel_elems = static_cast<size_t>(G_pad) * 32u;
    const size_t k_pair_bytes = static_cast<size_t>(2 * DP_PANELS) * panel_elems * sizeof(__nv_bfloat16);
    const size_t sel_pair_bytes = static_cast<size_t>(kBM) * static_cast<size_t>(CW_CAP) * 2u * sizeof(float);
    const size_t kv_region_bytes = (k_pair_bytes > sel_pair_bytes) ? k_pair_bytes : sel_pair_bytes;
    __nv_bfloat16* s_k1 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* s_k2 = s_k1 + static_cast<size_t>(DP_PANELS) * panel_elems;
    uint8_t* scratch = smem_raw + kv_region_bytes;

    __nv_bfloat16* s_q1 = reinterpret_cast<__nv_bfloat16*>(scratch);
    __nv_bfloat16* s_q2 = s_q1 + kBM * 32;

    const int tid_blk = threadIdx.x;
    const int warp = tid_blk >> 5;
    const int lane = tid_blk & 31;
    const int gid = lane >> 2; /* 0..7 */
    const int tid = lane & 3;  /* 0..3 */

    const int bt0 = blockIdx.x * kBM;
    const int h = blockIdx.y;
    const int d_pk_h = DP_PANELS * 32;
    const int d_k_head = 2 * d_pk_h;
    const int d_k_tot = H_lt * d_k_head;
    const int d_v_tot = H_lt * d_v_lt;
    const float inv_sqrt_dpk = rsqrtf(static_cast<float>(d_pk_h));
    const int bt_valid = (bt0 < BT) ? min(kBM, BT - bt0) : 0;

    const __nv_bfloat16* k1_h = k1 + static_cast<size_t>(h) * G * d_pk_h;
    const __nv_bfloat16* k2_h = k2 + static_cast<size_t>(h) * G * d_pk_h;
    const __nv_bfloat16* q_h_base = q + static_cast<size_t>(bt0) * d_k_tot + h * d_k_head;

    /* 1. Async-load K1, K2 panels into BF16 swz32 SMEM (zero-padded rows [G, G_pad)). */
    #pragma unroll
    for (int p = 0; p < DP_PANELS; ++p) {
        const int vec_per_panel = G_pad * 4;
        for (int idx = tid_blk; idx < vec_per_panel; idx += kThreads) {
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int c8_swz = c8 ^ ((r >> 1) & 3);
            const int valid = (r < G);
            __nv_bfloat16* dst1 = s_k1 + static_cast<size_t>(p) * panel_elems + r * 32 + (c8_swz << 3);
            __nv_bfloat16* dst2 = s_k2 + static_cast<size_t>(p) * panel_elems + r * 32 + (c8_swz << 3);
            const void* src1 = valid
                ? static_cast<const void*>(k1_h + static_cast<size_t>(r) * d_pk_h + p * 32 + (c8 << 3))
                : static_cast<const void*>(k1_h);
            const void* src2 = valid
                ? static_cast<const void*>(k2_h + static_cast<size_t>(r) * d_pk_h + p * 32 + (c8 << 3))
                : static_cast<const void*>(k2_h);
            cp_async_16b_zero(dst1, src1, valid);
            cp_async_16b_zero(dst2, src2, valid);
        }
    }

    /* 2. Load Q1, Q2 panels into registers via s_q1, s_q2 (ldmatrix swz32). */
    uint32_t a1_reg[DP_PANELS * 2][4];
    uint32_t a2_reg[DP_PANELS * 2][4];
    #pragma unroll
    for (int p = 0; p < DP_PANELS; ++p) {
        const int q_vec = kBM * 4;
        for (int idx = tid_blk; idx < q_vec; idx += kThreads) {
            const int r = idx >> 2;
            const int c8 = idx & 3;
            const int c8_swz = c8 ^ ((r >> 1) & 3);
            const int valid = (r < bt_valid);
            const void* sq1 = valid
                ? static_cast<const void*>(q_h_base + static_cast<size_t>(r) * d_k_tot + p * 32 + (c8 << 3))
                : static_cast<const void*>(q);
            const void* sq2 = valid
                ? static_cast<const void*>(q_h_base + static_cast<size_t>(r) * d_k_tot + d_pk_h + p * 32 + (c8 << 3))
                : static_cast<const void*>(q);
            cp_async_16b_zero(s_q1 + r * 32 + (c8_swz << 3), sq1, valid);
            cp_async_16b_zero(s_q2 + r * 32 + (c8_swz << 3), sq2, valid);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
        ldmatrix_a_16x16_swz32(a1_reg[p * 2 + 0], s_q1, warp * 16, 0);
        ldmatrix_a_16x16_swz32(a1_reg[p * 2 + 1], s_q1, warp * 16, 2);
        ldmatrix_a_16x16_swz32(a2_reg[p * 2 + 0], s_q2, warp * 16, 0);
        ldmatrix_a_16x16_swz32(a2_reg[p * 2 + 1], s_q2, warp * 16, 2);
        __syncthreads();
    }

    /* Scratch phase B: top1/top2 values & indices per token. */
    float* top1_val = reinterpret_cast<float*>(scratch);
    int32_t* top1_idx = reinterpret_cast<int32_t*>(top1_val + kBM * CW_CAP);
    float* top2_val = reinterpret_cast<float*>(top1_idx + kBM * CW_CAP);
    int32_t* top2_idx = reinterpret_cast<int32_t*>(top2_val + kBM * CW_CAP);

    const int wr0 = warp * 16 + gid;
    const int wr1 = wr0 + 8;

    /* 3. Sweep G in tiles of 16 via Tensor Cores + pure-register Top-cand_w! */
    if constexpr (CW_CAP == 8) {
        auto sweep_half_cw8 = [&](const uint32_t (&a_r)[DP_PANELS * 2][4],
                                  const __nv_bfloat16* s_k,
                                  float* out_tv, int32_t* out_ti) {
            float tv0[8], tv1[8];
            int ti0[8], ti1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tv0[i] = -FLT_MAX; ti0[i] = 0x7fffffff;
                tv1[i] = -FLT_MAX; ti1[i] = 0x7fffffff;
            }
            for (int g0 = 0; g0 < G; g0 += 16) {
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int p = 0; p < DP_PANELS; ++p) {
                    const __nv_bfloat16* skp = s_k + static_cast<size_t>(p) * panel_elems;
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_nt_16x16_swz32(b0, b1, skp, g0, 0);
                    mma_m16n8k16_bf16(d0, a_r[p * 2 + 0], b0);
                    mma_m16n8k16_bf16(d1, a_r[p * 2 + 0], b1);
                    ldmatrix_b_nt_16x16_swz32(b0, b1, skp, g0, 2);
                    mma_m16n8k16_bf16(d0, a_r[p * 2 + 1], b0);
                    mma_m16n8k16_bf16(d1, a_r[p * 2 + 1], b1);
                }
                const int c0 = g0 + tid * 2;
                const int c1 = c0 + 1;
                const int c2 = g0 + 8 + tid * 2;
                const int c3 = c2 + 1;
                if (c0 < G) {
                    topk_insert_desc<8>(tv0, ti0, d0[0], c0);
                    topk_insert_desc<8>(tv1, ti1, d0[2], c0);
                }
                if (c1 < G) {
                    topk_insert_desc<8>(tv0, ti0, d0[1], c1);
                    topk_insert_desc<8>(tv1, ti1, d0[3], c1);
                }
                if (c2 < G) {
                    topk_insert_desc<8>(tv0, ti0, d1[0], c2);
                    topk_insert_desc<8>(tv1, ti1, d1[2], c2);
                }
                if (c3 < G) {
                    topk_insert_desc<8>(tv0, ti0, d1[1], c3);
                    topk_insert_desc<8>(tv1, ti1, d1[3], c3);
                }
            }
            for (int c = 0; c < cand_w; ++c) {
                float wv0, wv1;
                int wi0, wi1;
                quad_merge_pop<8>(tv0, ti0, wv0, wi0);
                quad_merge_pop<8>(tv1, ti1, wv1, wi1);
                if (tid == 0) {
                    out_tv[wr0 * 8 + c] = wv0 * inv_sqrt_dpk;
                    out_ti[wr0 * 8 + c] = wi0;
                    out_tv[wr1 * 8 + c] = wv1 * inv_sqrt_dpk;
                    out_ti[wr1 * 8 + c] = wi1;
                }
            }
        };
        sweep_half_cw8(a1_reg, s_k1, top1_val, top1_idx);
        sweep_half_cw8(a2_reg, s_k2, top2_val, top2_idx);
    } else {
        /* CW_CAP == 16: process row-half 0 then row-half 1 to keep register count well below spill threshold! */
        auto sweep_half_cw16 = [&](const uint32_t (&a_r)[DP_PANELS * 2][4],
                                   const __nv_bfloat16* s_k,
                                   float* out_tv, int32_t* out_ti) {
            #pragma unroll 1
            for (int rh = 0; rh < 2; ++rh) {
                float tv[16];
                int ti[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) { tv[i] = -FLT_MAX; ti[i] = 0x7fffffff; }
                for (int g0 = 0; g0 < G; g0 += 16) {
                    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int p = 0; p < DP_PANELS; ++p) {
                        const __nv_bfloat16* skp = s_k + static_cast<size_t>(p) * panel_elems;
                        uint32_t b0[2], b1[2];
                        ldmatrix_b_nt_16x16_swz32(b0, b1, skp, g0, 0);
                        mma_m16n8k16_bf16(d0, a_r[p * 2 + 0], b0);
                        mma_m16n8k16_bf16(d1, a_r[p * 2 + 0], b1);
                        ldmatrix_b_nt_16x16_swz32(b0, b1, skp, g0, 2);
                        mma_m16n8k16_bf16(d0, a_r[p * 2 + 1], b0);
                        mma_m16n8k16_bf16(d1, a_r[p * 2 + 1], b1);
                    }
                    const int c0 = g0 + tid * 2;
                    const int c1 = c0 + 1;
                    const int c2 = g0 + 8 + tid * 2;
                    const int c3 = c2 + 1;
                    const float v0 = (rh == 0) ? d0[0] : d0[2];
                    const float v1 = (rh == 0) ? d0[1] : d0[3];
                    const float v2 = (rh == 0) ? d1[0] : d1[2];
                    const float v3 = (rh == 0) ? d1[1] : d1[3];
                    if (c0 < G) topk_insert_desc<16>(tv, ti, v0 * inv_sqrt_dpk, c0);
                    if (c1 < G) topk_insert_desc<16>(tv, ti, v1 * inv_sqrt_dpk, c1);
                    if (c2 < G) topk_insert_desc<16>(tv, ti, v2 * inv_sqrt_dpk, c2);
                    if (c3 < G) topk_insert_desc<16>(tv, ti, v3 * inv_sqrt_dpk, c3);
                }
                const int wr = (rh == 0) ? wr0 : wr1;
                for (int c = 0; c < cand_w; ++c) {
                    float wv; int wi;
                    quad_merge_pop<16>(tv, ti, wv, wi);
                    if (tid == 0) {
                        out_tv[wr * 16 + c] = wv;
                        out_ti[wr * 16 + c] = wi;
                    }
                }
            }
        };
        sweep_half_cw16(a1_reg, s_k1, top1_val, top1_idx);
        sweep_half_cw16(a2_reg, s_k2, top2_val, top2_idx);
    }

    __syncthreads(); /* s_k1 is now dead! Reuse s_k1 for sel_slot + sel_w! */

    int32_t* sel_slot = reinterpret_cast<int32_t*>(s_k1);
    float* sel_w = reinterpret_cast<float*>(sel_slot + kBM * CW_CAP);
    const int n_pairs = cand_w * cand_w;

    /* 4. Exact Top-top_m over cand_w x cand_w product pairs + FP32 softmax. */
    #pragma unroll 1
    for (int rh = 0; rh < 2; ++rh) {
        const int wr = (rh == 0) ? wr0 : wr1;
        const int g_bt = bt0 + wr;
        const float* t1v = top1_val + wr * CW_CAP;
        const int32_t* t1i = top1_idx + wr * CW_CAP;
        const float* t2v = top2_val + wr * CW_CAP;
        const int32_t* t2i = top2_idx + wr * CW_CAP;

        float tv[CW_CAP];
        int ti[CW_CAP];
        #pragma unroll
        for (int i = 0; i < CW_CAP; ++i) { tv[i] = -FLT_MAX; ti[i] = 0x7fffffff; }
        for (int p = tid; p < n_pairs; p += 4) {
            const int ca = p / cand_w;
            const int cb = p - ca * cand_w;
            const float sc = t1v[ca] + t2v[cb];
            const int sl = t1i[ca] * G + t2i[cb];
            topk_insert_desc<CW_CAP>(tv, ti, sc, sl);
        }

        const size_t meta_base = (static_cast<size_t>(g_bt) * H_lt + h) * top_m;
        float max_s = -FLT_MAX;
        for (int a = 0; a < top_m; ++a) {
            float wv; int wi;
            quad_merge_pop<CW_CAP>(tv, ti, wv, wi);
            if (tid == 0) {
                if (wv > max_s) max_s = wv;
                if (wr < bt_valid) {
                    top_slot[meta_base + a] = static_cast<int32_t>(wi);
                    top_i[meta_base + a] = static_cast<uint16_t>(wi / G);
                    top_j[meta_base + a] = static_cast<uint16_t>(wi % G);
                }
                sel_slot[wr * CW_CAP + a] = wi;
                sel_w[wr * CW_CAP + a] = wv;
            }
        }
        __syncwarp();
        if (tid == 0) {
            float sum_ex = 0.0f;
            for (int a = 0; a < top_m; ++a) {
                float ex = expf(sel_w[wr * CW_CAP + a] - max_s);
                sel_w[wr * CW_CAP + a] = ex;
                sum_ex += ex;
            }
            const float inv_ex = 1.0f / sum_ex;
            for (int a = 0; a < top_m; ++a) {
                float wt = sel_w[wr * CW_CAP + a] * inv_ex;
                sel_w[wr * CW_CAP + a] = wt;
                if (wr < bt_valid) top_w[meta_base + a] = wt;
            }
        }
        __syncwarp();
    }

    /* 5. Vectorized uint4 V_mem gather (100% coalesced 128B/64B cache lines!). */
    const int64_t slots_per_h = static_cast<int64_t>(G) * static_cast<int64_t>(G);
    const __nv_bfloat16* v_h = v_mem + static_cast<size_t>(h) * static_cast<size_t>(slots_per_h) * d_v_lt;

    const int n8 = d_v_lt >> 3;
    if (n8 == 8) {
        /* Exact hot path for EXP-0121: d_v_lt == 64 -> 8 lanes x uint4 = 128B transaction! */
        const int tok_g = lane >> 3; /* 0..3 */
        const int col8 = lane & 7;   /* 0..7 */
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int wr = warp * 16 + it * 4 + tok_g;
            if (wr >= bt_valid) continue;
            const int g_bt = bt0 + wr;
            const int32_t* sl_row = sel_slot + wr * CW_CAP;
            const float* sw_row = sel_w + wr * CW_CAP;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int a = 0; a < top_m; ++a) {
                const float wt = sw_row[a];
                const uint4* vp = reinterpret_cast<const uint4*>(v_h + static_cast<size_t>(sl_row[a]) * 64);
                uint4 raw = __ldg(vp + col8);
                __nv_bfloat162 b0, b1, b2, b3;
                std::memcpy(&b0, &raw.x, 4);
                std::memcpy(&b1, &raw.y, 4);
                std::memcpy(&b2, &raw.z, 4);
                std::memcpy(&b3, &raw.w, 4);
                float2 f0 = __bfloat1622float2(b0);
                float2 f1 = __bfloat1622float2(b1);
                float2 f2 = __bfloat1622float2(b2);
                float2 f3 = __bfloat1622float2(b3);
                acc[0] = fmaf(wt, f0.x, acc[0]); acc[1] = fmaf(wt, f0.y, acc[1]);
                acc[2] = fmaf(wt, f1.x, acc[2]); acc[3] = fmaf(wt, f1.y, acc[3]);
                acc[4] = fmaf(wt, f2.x, acc[4]); acc[5] = fmaf(wt, f2.y, acc[5]);
                acc[6] = fmaf(wt, f3.x, acc[6]); acc[7] = fmaf(wt, f3.y, acc[7]);
            }
            uint4 out;
            out.x = pack_bf16x2(acc[0], acc[1]);
            out.y = pack_bf16x2(acc[2], acc[3]);
            out.z = pack_bf16x2(acc[4], acc[5]);
            out.w = pack_bf16x2(acc[6], acc[7]);
            *reinterpret_cast<uint4*>(out_r + static_cast<size_t>(g_bt) * d_v_tot + h * 64 + (col8 << 3)) = out;
        }
    } else if (n8 == 4) {
        /* Exact hot path for EXP-0118: d_v_lt == 32 -> 4 lanes x uint4 = 64B transaction! */
        const int tok_g = lane >> 2; /* 0..7 */
        const int col8 = lane & 3;   /* 0..3 */
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int wr = warp * 16 + it * 8 + tok_g;
            if (wr >= bt_valid) continue;
            const int g_bt = bt0 + wr;
            const int32_t* sl_row = sel_slot + wr * CW_CAP;
            const float* sw_row = sel_w + wr * CW_CAP;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int a = 0; a < top_m; ++a) {
                const float wt = sw_row[a];
                const uint4* vp = reinterpret_cast<const uint4*>(v_h + static_cast<size_t>(sl_row[a]) * 32);
                uint4 raw = __ldg(vp + col8);
                __nv_bfloat162 b0, b1, b2, b3;
                std::memcpy(&b0, &raw.x, 4);
                std::memcpy(&b1, &raw.y, 4);
                std::memcpy(&b2, &raw.z, 4);
                std::memcpy(&b3, &raw.w, 4);
                float2 f0 = __bfloat1622float2(b0);
                float2 f1 = __bfloat1622float2(b1);
                float2 f2 = __bfloat1622float2(b2);
                float2 f3 = __bfloat1622float2(b3);
                acc[0] = fmaf(wt, f0.x, acc[0]); acc[1] = fmaf(wt, f0.y, acc[1]);
                acc[2] = fmaf(wt, f1.x, acc[2]); acc[3] = fmaf(wt, f1.y, acc[3]);
                acc[4] = fmaf(wt, f2.x, acc[4]); acc[5] = fmaf(wt, f2.y, acc[5]);
                acc[6] = fmaf(wt, f3.x, acc[6]); acc[7] = fmaf(wt, f3.y, acc[7]);
            }
            uint4 out;
            out.x = pack_bf16x2(acc[0], acc[1]);
            out.y = pack_bf16x2(acc[2], acc[3]);
            out.z = pack_bf16x2(acc[4], acc[5]);
            out.w = pack_bf16x2(acc[6], acc[7]);
            *reinterpret_cast<uint4*>(out_r + static_cast<size_t>(g_bt) * d_v_tot + h * 32 + (col8 << 3)) = out;
        }
    } else {
        for (int r = 0; r < 16; ++r) {
            const int wr = warp * 16 + r;
            if (wr >= bt_valid) break;
            const int g_bt = bt0 + wr;
            const int32_t* sl_row = sel_slot + wr * CW_CAP;
            const float* sw_row = sel_w + wr * CW_CAP;
            __nv_bfloat16* out_row = out_r + static_cast<size_t>(g_bt) * d_v_tot + h * d_v_lt;
            for (int d = lane; d < d_v_lt; d += 32) {
                float acc = 0.0f;
                for (int a = 0; a < top_m; ++a) {
                    acc = fmaf(sw_row[a], __bfloat162float(v_h[static_cast<size_t>(sl_row[a]) * d_v_lt + d]), acc);
                }
                out_row[d] = __float2bfloat16_rn(acc);
            }
        }
    }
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

/* Partitioned & relaxed LTM backward (cuts dk1/dk2 atomic collisions P_KEYx,
 * and optionally dv atomic collisions P_VALx for small G <= 64!).
 * Vectorizes dv atomics via red.relaxed.gpu.global.add.v2.f32!
 */
template <int DV, int P_KEY_MASK, int P_VAL_MASK>
__global__ void __launch_bounds__(256) k_ltm_sparse_bwd_part_dp32(
    int BT, int H_lt, int G, int top_m,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k1,
    const __nv_bfloat16* __restrict__ k2,
    const __nv_bfloat16* __restrict__ v_mem,
    const int32_t* __restrict__ top_slot,
    const uint16_t* __restrict__ top_i,
    const uint16_t* __restrict__ top_j,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ d_out_r,
    __nv_bfloat16* __restrict__ d_q,
    float* __restrict__ d_k1_parts,
    float* __restrict__ d_k2_parts,
    float* __restrict__ d_v_parts,
    int32_t* __restrict__ row_touched
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int bt = static_cast<int>(blockIdx.x) * 8 + warp;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= H_lt || bt >= BT) return;

    const int d_k_tot = H_lt * 64;
    const int d_v_tot = H_lt * DV;
    constexpr float inv_sqrt_dpk = 0.17677669529663689f; /* rsqrtf(32.0f) */
    const int64_t slots_per_h = static_cast<int64_t>(G) * static_cast<int64_t>(G);
    const size_t k_elems = static_cast<size_t>(H_lt) * static_cast<size_t>(G) * 32u;
    const size_t v_elems = static_cast<size_t>(H_lt) * static_cast<size_t>(slots_per_h) * static_cast<size_t>(DV);

    const int pk = (P_KEY_MASK > 0) ? (static_cast<int>(blockIdx.x) & P_KEY_MASK) : 0;
    const int pv = (P_VAL_MASK > 0) ? (static_cast<int>(blockIdx.x) & P_VAL_MASK) : 0;

    const size_t meta_base = (static_cast<size_t>(bt) * H_lt + h) * top_m;
    const __nv_bfloat16* q_row = q + static_cast<size_t>(bt) * d_k_tot + h * 64;
    __nv_bfloat16* dq_row = d_q + static_cast<size_t>(bt) * d_k_tot + h * 64;
    const __nv_bfloat16* dr_row = d_out_r + static_cast<size_t>(bt) * d_v_tot + h * DV;
    const __nv_bfloat16* k1_h = k1 + static_cast<size_t>(h) * G * 32;
    const __nv_bfloat16* k2_h = k2 + static_cast<size_t>(h) * G * 32;
    float* dk1_h = d_k1_parts + static_cast<size_t>(pk) * k_elems + static_cast<size_t>(h) * G * 32;
    float* dk2_h = d_k2_parts + static_cast<size_t>(pk) * k_elems + static_cast<size_t>(h) * G * 32;
    const __nv_bfloat16* v_h = v_mem + static_cast<size_t>(h) * static_cast<size_t>(slots_per_h) * DV;
    float* dv_h = d_v_parts + static_cast<size_t>(pv) * v_elems + static_cast<size_t>(h) * static_cast<size_t>(slots_per_h) * DV;
    int32_t* touched_h = row_touched ? (row_touched + static_cast<size_t>(h) * static_cast<size_t>(slots_per_h)) : nullptr;

    int my_sl = 0, my_ii = 0, my_jj = 0;
    float my_wa = 0.0f;
    if (lane < top_m) {
        my_sl = __ldg(top_slot + meta_base + lane);
        my_ii = static_cast<int>(__ldg(top_i + meta_base + lane));
        my_jj = static_cast<int>(__ldg(top_j + meta_base + lane));
        my_wa = __ldg(top_w + meta_base + lane);
    }

    constexpr int HALF_DV = DV >> 1;
    const bool dv_active = (lane < HALF_DV);
    float2 dr2 = make_float2(0.0f, 0.0f);
    if (dv_active) {
        dr2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dr_row + lane * 2));
    }

    float dw_cache = 0.0f;
    float dot_wdw = 0.0f;
    for (int a = 0; a < top_m; ++a) {
        const int sl = __shfl_sync(0xffffffffu, my_sl, a);
        const float wa = __shfl_sync(0xffffffffu, my_wa, a);
        float p = 0.0f;
        if (dv_active) {
            const float2 vf = __bfloat1622float2(
                __ldg(reinterpret_cast<const __nv_bfloat162*>(v_h + static_cast<size_t>(sl) * DV + lane * 2)));
            p = fmaf(dr2.x, vf.x, dr2.y * vf.y);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
        if (lane == a) dw_cache = p;
        dot_wdw = fmaf(wa, p, dot_wdw);
    }

    const float q1 = __bfloat162float(q_row[lane]);
    const float q2 = __bfloat162float(q_row[32 + lane]);
    float dq1 = 0.0f, dq2 = 0.0f;

    for (int a = 0; a < top_m; ++a) {
        const int sl = __shfl_sync(0xffffffffu, my_sl, a);
        const int ii = __shfl_sync(0xffffffffu, my_ii, a);
        const int jj = __shfl_sync(0xffffffffu, my_jj, a);
        const float wa = __shfl_sync(0xffffffffu, my_wa, a);
        const float dw_a = __shfl_sync(0xffffffffu, dw_cache, a);
        const float scaled = wa * (dw_a - dot_wdw) * inv_sqrt_dpk;

        bool wrote_nz = false;
        if (dv_active) {
            const float gx = wa * dr2.x;
            const float gy = wa * dr2.y;
            if (gx != 0.0f || gy != 0.0f) {
                red_global_add_f32x2(dv_h + static_cast<size_t>(sl) * DV + lane * 2, gx, gy);
                wrote_nz = true;
            }
        }
        if (touched_h && __any_sync(0xffffffffu, wrote_nz) && lane == 0) {
            if (__ldcg(&touched_h[sl]) == 0) atomicOr(&touched_h[sl], 1);
        }

        const __nv_bfloat16* k1_r = k1_h + static_cast<size_t>(ii) * 32;
        const __nv_bfloat16* k2_r = k2_h + static_cast<size_t>(jj) * 32;
        dq1 = fmaf(scaled, __bfloat162float(__ldg(k1_r + lane)), dq1);
        dq2 = fmaf(scaled, __bfloat162float(__ldg(k2_r + lane)), dq2);
        if (scaled != 0.0f) {
            red_global_add_f32(dk1_h + static_cast<size_t>(ii) * 32 + lane, scaled * q1);
            red_global_add_f32(dk2_h + static_cast<size_t>(jj) * 32 + lane, scaled * q2);
        }
    }

    dq_row[lane] = __float2bfloat16_rn(dq1);
    dq_row[32 + lane] = __float2bfloat16_rn(dq2);
}

/* Vectorized float4 partition reducer: dst[i] += sum_{p=0..n_parts-1} parts[p, i]. */
__global__ void __launch_bounds__(256) k_ltm_reduce_parts_f32(
    const float* __restrict__ parts,
    float* __restrict__ dst,
    size_t slice_elems,
    int n_parts
) {
    const size_t n4 = slice_elems >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n4) {
        const float4* s4 = reinterpret_cast<const float4*>(parts);
        float4* d4 = reinterpret_cast<float4*>(dst);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            const float4 v = s4[static_cast<size_t>(p) * n4 + idx];
            a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        }
        const float4 prev = d4[idx];
        d4[idx] = make_float4(prev.x + a0, prev.y + a1, prev.z + a2, prev.w + a3);
    } else if (idx >= n4 && (n4 << 2) + (idx - n4) < slice_elems) {
        const size_t i = (n4 << 2) + (idx - n4);
        float acc = 0.0f;
        for (int p = 0; p < n_parts; ++p) acc += parts[static_cast<size_t>(p) * slice_elems + i];
        dst[i] += acc;
    }
}

/* SMEM-coalesced Zipfian-immune LTM backward (d_pk_h=32, DV in {32, 64}).
 * On real TinyStories, ~99.8% of tokens hit ~211 hot slots (up to 16,344-way collisions!).
 * Coalescing TOK_PER_CTA tokens inside a 32-bucket direct-mapped SMEM cache slashes
 * global dv/dk/touched_h atomic traffic by ~64x-128x with ZERO extra VRAM and 100% exact FP32 math!
 * Racecheck-safe: all s_tag_* accesses before __syncthreads() use atomicCAS on lane 0,
 * all s_dv/s_dk* writes use atomicAdd, and flush reads strictly follow __syncthreads().
 */
template <int DV, int TOK_PER_CTA, int P_KEY_MASK, int P_VAL_MASK, int K_BUCKETS_V = 64, int K_BUCKETS_K = 64, bool DIRECT_KEY = false>
__global__ void __launch_bounds__(256) k_ltm_sparse_bwd_coalesced_dp32(
    int BT, int H_lt, int G, int top_m,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k1,
    const __nv_bfloat16* __restrict__ k2,
    const __nv_bfloat16* __restrict__ v_mem,
    const int32_t* __restrict__ top_slot,
    const uint16_t* __restrict__ top_i,
    const uint16_t* __restrict__ top_j,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ d_out_r,
    __nv_bfloat16* __restrict__ d_q,
    float* __restrict__ d_k1_parts,
    float* __restrict__ d_k2_parts,
    float* __restrict__ d_v_parts,
    int32_t* __restrict__ row_touched
) {
    __shared__ int32_t s_tag_v[K_BUCKETS_V];
    __shared__ int32_t s_tag_k1[DIRECT_KEY ? 1 : K_BUCKETS_K];
    __shared__ int32_t s_tag_k2[DIRECT_KEY ? 1 : K_BUCKETS_K];
    __shared__ float s_dv[K_BUCKETS_V][DV];
    __shared__ float s_dk1[K_BUCKETS_K][32];
    __shared__ float s_dk2[K_BUCKETS_K][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int h = static_cast<int>(blockIdx.y);
    if (h >= H_lt) return;

    if (tid < K_BUCKETS_V) s_tag_v[tid] = -1;
    if constexpr (!DIRECT_KEY) {
        if (tid < K_BUCKETS_K) {
            s_tag_k1[tid] = -1;
            s_tag_k2[tid] = -1;
        }
    }
    for (int i = tid; i < (K_BUCKETS_V * DV) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_dv[0][0])[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int i = tid; i < (K_BUCKETS_K * 32) / 4; i += 256) {
        reinterpret_cast<float4*>(&s_dk1[0][0])[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(&s_dk2[0][0])[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();

    const int bt_base = static_cast<int>(blockIdx.x) * TOK_PER_CTA;
    const int bt_end = min(BT, bt_base + TOK_PER_CTA);
    const int d_k_tot = H_lt * 64;
    const int d_v_tot = H_lt * DV;
    constexpr float inv_sqrt_dpk = 0.17677669529663689f;
    const int64_t slots_per_h = static_cast<int64_t>(G) * static_cast<int64_t>(G);
    const size_t k_elems = static_cast<size_t>(H_lt) * static_cast<size_t>(G) * 32u;
    const size_t v_elems = static_cast<size_t>(H_lt) * static_cast<size_t>(slots_per_h) * static_cast<size_t>(DV);
    const int pk = (P_KEY_MASK > 0) ? (static_cast<int>(blockIdx.x) & P_KEY_MASK) : 0;
    const int pv = (P_VAL_MASK > 0) ? (static_cast<int>(blockIdx.x) & P_VAL_MASK) : 0;

    const __nv_bfloat16* k1_h = k1 + static_cast<size_t>(h) * G * 32;
    const __nv_bfloat16* k2_h = k2 + static_cast<size_t>(h) * G * 32;
    float* dk1_h = d_k1_parts + static_cast<size_t>(pk) * k_elems + static_cast<size_t>(h) * G * 32;
    float* dk2_h = d_k2_parts + static_cast<size_t>(pk) * k_elems + static_cast<size_t>(h) * G * 32;
    const __nv_bfloat16* v_h = v_mem + static_cast<size_t>(h) * static_cast<size_t>(slots_per_h) * DV;
    float* dv_h = d_v_parts + static_cast<size_t>(pv) * v_elems + static_cast<size_t>(h) * static_cast<size_t>(slots_per_h) * DV;
    int32_t* touched_h = row_touched ? (row_touched + static_cast<size_t>(h) * static_cast<size_t>(slots_per_h)) : nullptr;

    constexpr int HALF_DV = DV >> 1;
    const bool dv_active = (lane < HALF_DV);

    for (int bt = bt_base + warp; bt < bt_end; bt += 8) {
        const size_t meta_base = (static_cast<size_t>(bt) * H_lt + h) * top_m;
        const __nv_bfloat16* q_row = q + static_cast<size_t>(bt) * d_k_tot + h * 64;
        __nv_bfloat16* dq_row = d_q + static_cast<size_t>(bt) * d_k_tot + h * 64;
        const __nv_bfloat16* dr_row = d_out_r + static_cast<size_t>(bt) * d_v_tot + h * DV;

        int my_sl = 0, my_ii = 0, my_jj = 0;
        float my_wa = 0.0f;
        if (lane < top_m) {
            my_sl = __ldg(top_slot + meta_base + lane);
            my_ii = static_cast<int>(__ldg(top_i + meta_base + lane));
            my_jj = static_cast<int>(__ldg(top_j + meta_base + lane));
            my_wa = __ldg(top_w + meta_base + lane);
        }

        float2 dr2 = make_float2(0.0f, 0.0f);
        if (dv_active) {
            dr2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dr_row + lane * 2));
        }

        float dw_cache = 0.0f;
        float dot_wdw = 0.0f;
        for (int a = 0; a < top_m; ++a) {
            const int sl = __shfl_sync(0xffffffffu, my_sl, a);
            const float wa = __shfl_sync(0xffffffffu, my_wa, a);
            float p = 0.0f;
            if (dv_active) {
                const float2 vf = __bfloat1622float2(
                    __ldg(reinterpret_cast<const __nv_bfloat162*>(v_h + static_cast<size_t>(sl) * DV + lane * 2)));
                p = fmaf(dr2.x, vf.x, dr2.y * vf.y);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
            if (lane == a) dw_cache = p;
            dot_wdw = fmaf(wa, p, dot_wdw);
        }

        const float q1 = __bfloat162float(__ldg(q_row + lane));
        const float q2 = __bfloat162float(__ldg(q_row + 32 + lane));
        float dq1 = 0.0f, dq2 = 0.0f;

        for (int a = 0; a < top_m; ++a) {
            const int sl = __shfl_sync(0xffffffffu, my_sl, a);
            const int ii = __shfl_sync(0xffffffffu, my_ii, a);
            const int jj = __shfl_sync(0xffffffffu, my_jj, a);
            const float wa = __shfl_sync(0xffffffffu, my_wa, a);
            const float dw_a = __shfl_sync(0xffffffffu, dw_cache, a);
            const float scaled = wa * (dw_a - dot_wdw) * inv_sqrt_dpk;

            if (wa != 0.0f) {
                const float gx = dv_active ? (wa * dr2.x) : 0.0f;
                const float gy = dv_active ? (wa * dr2.y) : 0.0f;
                const bool any_nz = __any_sync(0xffffffffu, dv_active && (gx != 0.0f || gy != 0.0f));
                if (any_nz) {
                    const int bv = (sl ^ (sl >> 6)) & (K_BUCKETS_V - 1);
                    int old_v = 0;
                    if (lane == 0) old_v = atomicCAS(&s_tag_v[bv], -1, sl);
                    old_v = __shfl_sync(0xffffffffu, old_v, 0);
                    if (old_v == -1 || old_v == sl) {
                        if (dv_active && (gx != 0.0f || gy != 0.0f)) {
                            atomicAdd(&s_dv[bv][lane * 2 + 0], gx);
                            atomicAdd(&s_dv[bv][lane * 2 + 1], gy);
                        }
                    } else {
                        if (dv_active && (gx != 0.0f || gy != 0.0f)) {
                            red_global_add_f32x2(dv_h + static_cast<size_t>(sl) * DV + lane * 2, gx, gy);
                        }
                        if (touched_h && lane == 0 && __ldcg(&touched_h[sl]) == 0) {
                            atomicOr(&touched_h[sl], 1);
                        }
                    }
                }
            }

            const __nv_bfloat16* k1_r = k1_h + static_cast<size_t>(ii) * 32;
            const __nv_bfloat16* k2_r = k2_h + static_cast<size_t>(jj) * 32;
            dq1 = fmaf(scaled, __bfloat162float(__ldg(k1_r + lane)), dq1);
            dq2 = fmaf(scaled, __bfloat162float(__ldg(k2_r + lane)), dq2);

            if (scaled != 0.0f) {
                const float g1 = scaled * q1;
                const float g2 = scaled * q2;
                if constexpr (DIRECT_KEY) {
                    atomicAdd(&s_dk1[ii][lane], g1);
                    atomicAdd(&s_dk2[jj][lane], g2);
                } else {
                    const int b1 = ii & (K_BUCKETS_K - 1);
                    const int b2 = jj & (K_BUCKETS_K - 1);
                    int old1 = 0, old2 = 0;
                    if (lane == 0) {
                        old1 = atomicCAS(&s_tag_k1[b1], -1, ii);
                        old2 = atomicCAS(&s_tag_k2[b2], -1, jj);
                    }
                    old1 = __shfl_sync(0xffffffffu, old1, 0);
                    old2 = __shfl_sync(0xffffffffu, old2, 0);
                    if (old1 == -1 || old1 == ii) atomicAdd(&s_dk1[b1][lane], g1);
                    else red_global_add_f32(dk1_h + static_cast<size_t>(ii) * 32 + lane, g1);
                    if (old2 == -1 || old2 == jj) atomicAdd(&s_dk2[b2][lane], g2);
                    else red_global_add_f32(dk2_h + static_cast<size_t>(jj) * 32 + lane, g2);
                }
            }
        }

        dq_row[lane] = __float2bfloat16_rn(dq1);
        dq_row[32 + lane] = __float2bfloat16_rn(dq2);
    }

    __syncthreads();

    for (int b = warp; b < K_BUCKETS_V; b += 8) {
        const int sl = s_tag_v[b];
        if (sl >= 0) {
            if (dv_active) {
                const float v0 = s_dv[b][lane * 2 + 0];
                const float v1 = s_dv[b][lane * 2 + 1];
                if (v0 != 0.0f || v1 != 0.0f) {
                    red_global_add_f32x2(dv_h + static_cast<size_t>(sl) * DV + lane * 2, v0, v1);
                }
            }
            if (touched_h && lane == 0 && __ldcg(&touched_h[sl]) == 0) {
                atomicOr(&touched_h[sl], 1);
            }
        }
    }
    for (int b = warp; b < K_BUCKETS_K; b += 8) {
        if constexpr (DIRECT_KEY) {
            if (b < G) {
                const float g1 = s_dk1[b][lane];
                if (g1 != 0.0f) red_global_add_f32(dk1_h + static_cast<size_t>(b) * 32 + lane, g1);
                const float g2 = s_dk2[b][lane];
                if (g2 != 0.0f) red_global_add_f32(dk2_h + static_cast<size_t>(b) * 32 + lane, g2);
            }
        } else {
            const int ii = s_tag_k1[b];
            if (ii >= 0) {
                const float g1 = s_dk1[b][lane];
                if (g1 != 0.0f) red_global_add_f32(dk1_h + static_cast<size_t>(ii) * 32 + lane, g1);
            }
            const int jj = s_tag_k2[b];
            if (jj >= 0) {
                const float g2 = s_dk2[b][lane];
                if (g2 != 0.0f) red_global_add_f32(dk2_h + static_cast<size_t>(jj) * 32 + lane, g2);
            }
        }
    }
}

} /* namespace qv7_ltm */

#endif /* QUARTZ_V7_LTM_TC_CUH */
