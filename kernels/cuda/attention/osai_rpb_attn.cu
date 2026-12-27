#include "osai_rpb_attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>

namespace {

/* ===========================================================================
 * Constants & Low-Level PTX Helpers (sm_90a Hopper / sm_120a Blackwell)
 *
 *   - ZERO std::mutex / std::lock_guard
 *   - ZERO host syncs / ZERO runtime cudaMalloc / ZERO cudaFuncSetAttribute
 *   - All static shared memory strictly <= 48 KB (49152 bytes)
 * =========================================================================== */

constexpr float kLog2e         = 1.44269504088896340736f;
constexpr float kLn2           = 0.69314718055994530942f;
constexpr float kAttnScale128  = 0.08838834764831844055f; /* 1 / sqrt(128) */
constexpr float kAttnScaleLog2 = 0.12751745238378355686f; /* (1 / sqrt(128)) * log2(e) */
constexpr float kInvSqrt5      = 0.44721359549995793928f;
constexpr float kOneThird      = 0.33333333333333333333f;

static inline int check_launch() {
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

static inline cudaStream_t as_stream(void* ctx_stream) {
    return static_cast<cudaStream_t>(ctx_stream);
}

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

__device__ __forceinline__ float fast_sigmoidf(float x) {
    if (x >= 0.0f) {
        const float z = fast_exp2f(-x * kLog2e);
        return 1.0f / (1.0f + z);
    }
    const float z = fast_exp2f(x * kLog2e);
    return z / (1.0f + z);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    /* PTX cvt.rn.bf16x2.f32 d, a, b packs a -> bits[31:16], b -> bits[15:0]. */
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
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
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1])
    );
}

__device__ __forceinline__ void red_global_add_f32(float* addr, float val) {
    asm volatile(
        "red.relaxed.gpu.global.add.f32 [%0], %1;\n"
        :: "l"(addr), "f"(val) : "memory"
    );
}

__device__ __forceinline__ void red_global_add_f32x2(float* addr, float v0, float v1) {
    asm volatile(
        "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
        :: "l"(addr), "f"(v0), "f"(v1) : "memory"
    );
}

__device__ __forceinline__ void red_global_add_f32x4(float* addr, float v0, float v1, float v2, float v3) {
    asm volatile(
        "red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
        :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory"
    );
}

/* CUDA-Graph-safe vectorized FP32 scratch zeroer (no host syncs). */
__global__ void __launch_bounds__(256) k_zero_drp_f32(float* __restrict__ dst, size_t n_elems) {
    const size_t n_vec4 = n_elems >> 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        for (size_t i = tid; i < n_vec4; i += stride) {
            dst4[i] = z;
        }
        const size_t tail = (n_vec4 << 2) + tid;
        if (tail < n_elems) {
            dst[tail] = 0.0f;
        }
    } else {
        for (size_t i = tid; i < n_elems; i += stride) {
            dst[i] = 0.0f;
        }
    }
}

/* Reduce [n_parts, slice_elems] FP32 scratch partitions (+=) into dst[slice_elems]. */
__global__ void __launch_bounds__(256) k_reduce_drp_parts_f32(
    const float* __restrict__ scratch,
    float* __restrict__ dst,
    size_t slice_elems,
    int n_parts
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool vec_ok = ((slice_elems & 3u) == 0u) &&
                        (((reinterpret_cast<uintptr_t>(scratch) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (vec_ok) {
        const size_t n_vec4 = slice_elems >> 2;
        if (idx >= n_vec4) return;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(scratch);
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int p = 0;
        for (; p + 4 <= n_parts; p += 4) {
            const float4 v0 = s4[static_cast<size_t>(p + 0) * n_vec4 + idx];
            const float4 v1 = s4[static_cast<size_t>(p + 1) * n_vec4 + idx];
            const float4 v2 = s4[static_cast<size_t>(p + 2) * n_vec4 + idx];
            const float4 v3 = s4[static_cast<size_t>(p + 3) * n_vec4 + idx];
            a0 += (v0.x + v1.x) + (v2.x + v3.x);
            a1 += (v0.y + v1.y) + (v2.y + v3.y);
            a2 += (v0.z + v1.z) + (v2.z + v3.z);
            a3 += (v0.w + v1.w) + (v2.w + v3.w);
        }
        for (; p < n_parts; ++p) {
            const float4 v = s4[static_cast<size_t>(p) * n_vec4 + idx];
            a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        }
        const float4 prev = d4[idx];
        d4[idx] = make_float4(prev.x + a0, prev.y + a1, prev.z + a2, prev.w + a3);
    } else {
        if (idx >= slice_elems) return;
        float acc = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            acc += scratch[static_cast<size_t>(p) * slice_elems + idx];
        }
        dst[idx] += acc;
    }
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

template <int STRIDE>
__device__ __forceinline__ void ldmatrix_a_16x16_noswz(
    uint32_t (&a)[4],
    const __nv_bfloat16* smem_base,
    int row0,
    int col0_8
) {
    const int lane = threadIdx.x & 31;
    const int r = row0 + (lane & 15);
    const int c8 = col0_8 + (lane >> 4);
    const uint32_t addr = smem_u32addr(smem_base + r * STRIDE + (c8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr)
    );
}

/* Loads row-major [16, 16] at (row0, col0_8*8) transposed as A operand [M=col, K=row]. */
template <int STRIDE>
__device__ __forceinline__ void ldmatrix_a_trans_16x16_noswz(
    uint32_t (&a)[4],
    const __nv_bfloat16* smem_base,
    int row0,
    int col0_8
) {
    const int lane = threadIdx.x & 31;
    const int r = row0 + (lane & 7) + ((lane >> 4) << 3);
    const int c8 = col0_8 + ((lane >> 3) & 1);
    const uint32_t addr = smem_u32addr(smem_base + r * STRIDE + (c8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr)
    );
}

template <int STRIDE>
__device__ __forceinline__ void ldmatrix_b_nt_16x16_noswz(
    uint32_t (&b0)[2],
    uint32_t (&b1)[2],
    const __nv_bfloat16* smem_base,
    int n_row0,
    int k_col0_8
) {
    const int lane = threadIdx.x & 31;
    const int n = n_row0 + (lane & 7) + ((lane >> 4) << 3);
    const int k8 = k_col0_8 + ((lane >> 3) & 1);
    const uint32_t addr = smem_u32addr(smem_base + n * STRIDE + (k8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
}

template <int STRIDE>
__device__ __forceinline__ void ldmatrix_b_trans_16x16_noswz(
    uint32_t (&b0)[2],
    uint32_t (&b1)[2],
    const __nv_bfloat16* smem_base,
    int k_row0,
    int n_col0_8
) {
    const int lane = threadIdx.x & 31;
    const int k = k_row0 + (lane & 15);
    const int n8 = n_col0_8 + (lane >> 4);
    const uint32_t addr = smem_u32addr(smem_base + k * STRIDE + (n8 << 3));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(b0[0]), "=r"(b0[1]), "=r"(b1[0]), "=r"(b1[1])
        : "r"(addr)
    );
}

/* Load r[b, row0..row0+ROWS-1, h, 0..15] into unswizzled smem [ROWS][16]. */
template <int ROWS, int THREADS, bool FULL_TILE, bool ALIGNED>
__device__ __forceinline__ void load_r_tile_noswz(
    __nv_bfloat16* __restrict__ smem_r,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int T
) {
    if constexpr (ALIGNED) {
        constexpr int TOTAL_VEC = ROWS * 2; /* 2 x 16B per 16-BF16 row */
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += THREADS) {
            const int r = idx >> 1;
            const int c8 = idx & 1;
            if constexpr (FULL_TILE) {
                cp_async_16b(smem_r + r * 16 + (c8 << 3),
                             src_base + static_cast<size_t>(row0 + r) * row_stride + (c8 << 3));
            } else {
                const int g_r = row0 + r;
                const int valid = (g_r < T) ? 1 : 0;
                const void* gptr = valid
                    ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + (c8 << 3))
                    : static_cast<const void*>(src_base);
                cp_async_16b_zero(smem_r + r * 16 + (c8 << 3), gptr, valid);
            }
        }
    } else {
        constexpr int TOTAL_ELEM = ROWS * 16;
        const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
        #pragma unroll 1
        for (int idx = threadIdx.x; idx < TOTAL_ELEM; idx += THREADS) {
            const int r = idx >> 4;
            const int c = idx & 15;
            const int g_r = row0 + r;
            smem_r[idx] = (FULL_TILE || (g_r < T))
                ? src_base[static_cast<size_t>(g_r) * row_stride + c]
                : zero;
        }
    }
}

/* Cooperatively load rel_proj[0..15, clamp(d_base + s, 0, max_rel)] into sP[16][P_COLS].
 * Assumes blockDim.x == 128 (4 warps x 32 lanes). Zero integer division, coalesced L1 hits. */
template <int P_COLS, int VALID_COLS>
__device__ __forceinline__ void load_rel_proj_tile(
    __nv_bfloat16* __restrict__ sP,
    const __nv_bfloat16* __restrict__ rel_proj,
    int rel_extent,
    int d_base
) {
    static_assert(P_COLS % 16 == 0, "P_COLS must be multiple of 16");
    static_assert(VALID_COLS <= P_COLS && (VALID_COLS % 16 == 0), "VALID_COLS must fit in P_COLS");
    constexpr int STEPS = (VALID_COLS + 31) / 32;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int max_rel = rel_extent - 1;
    const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);

    if (d_base >= 0 && d_base + VALID_COLS - 1 < max_rel) {
        #pragma unroll
        for (int st = 0; st < STEPS; ++st) {
            const int s = lane + st * 32;
            if (st < STEPS - 1 || (VALID_COLS % 32 == 0) || s < VALID_COLS) {
                const int src_d = d_base + s;
                #pragma unroll
                for (int cg = 0; cg < 4; ++cg) {
                    const int c = warp + cg * 4;
                    sP[c * P_COLS + s] = __ldg(rel_proj + static_cast<size_t>(c) * rel_extent + src_d);
                }
            }
        }
    } else {
        #pragma unroll
        for (int st = 0; st < STEPS; ++st) {
            const int s = lane + st * 32;
            if (st < STEPS - 1 || (VALID_COLS % 32 == 0) || s < VALID_COLS) {
                const int d_val = d_base + s;
                const bool ok = (d_val >= 0);
                const int src_d = ok ? ((d_val < max_rel) ? d_val : max_rel) : 0;
                #pragma unroll
                for (int cg = 0; cg < 4; ++cg) {
                    const int c = warp + cg * 4;
                    sP[c * P_COLS + s] = ok
                        ? __ldg(rel_proj + static_cast<size_t>(c) * rel_extent + src_d)
                        : zero;
                }
            }
        }
    }
    if constexpr (VALID_COLS < P_COLS) {
        #pragma unroll
        for (int s = VALID_COLS + lane; s < P_COLS; s += 32) {
            #pragma unroll
            for (int cg = 0; cg < 4; ++cg) {
                const int c = warp + cg * 4;
                sP[c * P_COLS + s] = zero;
            }
        }
    }
}

/* Compute warp-local R[16, 16] @ sP[16, N_WARP] into sBias[16][BIAS_STRIDE] FP32.
 * N_WARP must be 32 (bwd_dkdv), 48 (fwd / bwd_dq), or 80 (Hopper WGMMA fwd). */
template <int P_COLS, int N_WARP, int BIAS_STRIDE>
__device__ __forceinline__ void compute_warp_rpb_bias(
    float* __restrict__ sBias_warp,
    const uint32_t (&r_reg)[4],
    const __nv_bfloat16* __restrict__ sP_warp
) {
    static_assert(N_WARP == 32 || N_WARP == 48 || N_WARP == 80, "N_WARP must be 32, 48, or 80");
    static_assert(BIAS_STRIDE >= N_WARP, "BIAS_STRIDE must fit N_WARP");
    constexpr int NT16 = N_WARP / 16;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    #pragma unroll
    for (int n16 = 0; n16 < NT16; ++n16) {
        uint32_t pb0[2], pb1[2];
        float rb0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float rb1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ldmatrix_b_trans_16x16_noswz<P_COLS>(pb0, pb1, sP_warp, 0, n16 * 2);
        mma_m16n8k16_bf16(rb0, r_reg, pb0);
        mma_m16n8k16_bf16(rb1, r_reg, pb1);
        const int col0 = n16 * 16 + tid * 2;
        const int col1 = col0 + 8;
        if constexpr ((BIAS_STRIDE & 1) == 0) {
            *reinterpret_cast<float2*>(sBias_warp + gid * BIAS_STRIDE + col0) = make_float2(rb0[0], rb0[1]);
            *reinterpret_cast<float2*>(sBias_warp + (gid + 8) * BIAS_STRIDE + col0) = make_float2(rb0[2], rb0[3]);
            *reinterpret_cast<float2*>(sBias_warp + gid * BIAS_STRIDE + col1) = make_float2(rb1[0], rb1[1]);
            *reinterpret_cast<float2*>(sBias_warp + (gid + 8) * BIAS_STRIDE + col1) = make_float2(rb1[2], rb1[3]);
        } else {
            sBias_warp[gid * BIAS_STRIDE + col0] = rb0[0];
            sBias_warp[gid * BIAS_STRIDE + col0 + 1] = rb0[1];
            sBias_warp[(gid + 8) * BIAS_STRIDE + col0] = rb0[2];
            sBias_warp[(gid + 8) * BIAS_STRIDE + col0 + 1] = rb0[3];
            sBias_warp[gid * BIAS_STRIDE + col1] = rb1[0];
            sBias_warp[gid * BIAS_STRIDE + col1 + 1] = rb1[1];
            sBias_warp[(gid + 8) * BIAS_STRIDE + col1] = rb1[2];
            sBias_warp[(gid + 8) * BIAS_STRIDE + col1 + 1] = rb1[3];
        }
    }
    __syncwarp();
}

template <int ROWS, int DH, int THREADS, bool FULL_TILE, bool ALIGNED>
__device__ __forceinline__ void load_tile_swz(
    __nv_bfloat16* __restrict__ smem_tile,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int T
) {
    if constexpr (ALIGNED) {
        constexpr int VEC_PER_ROW = DH / 8;
        constexpr int TOTAL_VEC = ROWS * VEC_PER_ROW;
        if constexpr (FULL_TILE) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += THREADS) {
                const int r = idx / VEC_PER_ROW;
                const int c8 = idx & (VEC_PER_ROW - 1);
                const int c8_swz = c8 ^ (r & 7);
                const void* gptr = src_base + static_cast<size_t>(row0 + r) * row_stride + (c8 << 3);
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
                    ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + (c8 << 3))
                    : static_cast<const void*>(src_base);
                cp_async_16b_zero(smem_tile + r * DH + (c8_swz << 3), gptr, valid);
            }
        }
    } else {
        constexpr int TOTAL_ELEM = ROWS * DH;
        const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);
        #pragma unroll 1
        for (int idx = threadIdx.x; idx < TOTAL_ELEM; idx += THREADS) {
            const int r = idx / DH;
            const int c = idx & (DH - 1);
            const int c8_swz = (c >> 3) ^ (r & 7);
            const int g_r = row0 + r;
            smem_tile[r * DH + (c8_swz << 3) + (c & 7)] =
                (FULL_TILE || (g_r < T)) ? src_base[static_cast<size_t>(g_r) * row_stride + c] : zero;
        }
    }
}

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
                cp_async_16b(dst, src_base + static_cast<size_t>(row0 + r) * row_stride + (c8 << 3));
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
                    ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + (c8 << 3))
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
            *dst = (FULL_TILE || (g_r < T)) ? src_base[static_cast<size_t>(g_r) * row_stride + c] : zero;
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

__device__ __forceinline__ float load_rel_log2(
    const __nv_bfloat16* rel_row,
    int dist,
    int max_rel
) {
    const int bucket = (dist < max_rel) ? dist : max_rel;
    return __bfloat162float(__ldg(rel_row + bucket)) * kLog2e;
}

template <int ROWS, int DH, int THREADS, bool ALIGNED>
__device__ __forceinline__ void compute_sD_sLSE_sGate(
    float* __restrict__ sD,
    float* __restrict__ sLSE,
    float* __restrict__ sGate,
    const __nv_bfloat16* __restrict__ sdO_swz,
    const __nv_bfloat16* __restrict__ o_head,
    const __nv_bfloat16* __restrict__ do_head,
    const float* __restrict__ lse_head,
    const __nv_bfloat16* __restrict__ sink_head,
    size_t o_row_stride,
    size_t sink_row_stride,
    int q0,
    int T
) {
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
                    o_head + static_cast<size_t>(g_q) * o_row_stride + (lane_in_row << 3)));
                acc = dot8_bf16_int4(ov, dv);
            } else {
                acc = row_dot_unaligned(
                    o_head + static_cast<size_t>(g_q) * o_row_stride,
                    do_head + static_cast<size_t>(g_q) * o_row_stride,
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
        if (g_q < T) {
            const float lse_nat = __ldg(lse_head + g_q);
            const float sk = __bfloat162float(__ldg(sink_head + static_cast<size_t>(g_q) * sink_row_stride));
            sLSE[threadIdx.x] = lse_nat * kLog2e;
            sGate[threadIdx.x] = fast_sigmoidf(lse_nat - sk);
        } else {
            sLSE[threadIdx.x] = 0.0f;
            sGate[threadIdx.x] = 0.0f;
        }
    }
}

/* ===========================================================================
 * 1a. Forward Kernel: Inline PTX mma.sync.m16n8k16 Flash-RPB-Sink (Dh=128)
 *
 *   - Zero-copy [B, T, H, 128] Q/O and [B, T, Hkv, 128] K/V
 *   - 4 warps (128 threads), BR=64 query rows (16 Q-rows/warp), BC=32
 *   - 32 KB static smem (sK[2][32][128] + sV[2][32][128]), sQ aliases sK[0]
 *   - Supports both full causal (window_size <= 0) and SWA (window_size > 0)
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_rpb_attn_fwd_128(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sink,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ lse_out,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
) {
    constexpr int DH = 128;
    constexpr int THREADS = 128;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int NT_D = 8;
    constexpr int NT_D8 = 16;
    constexpr int NT_C8 = 4;
    constexpr int NT_C16 = 2;

    struct __align__(16) SmemFwd {
        __nv_bfloat16 sK[2][BC][DH];
        __nv_bfloat16 sV[2][BC][DH];
    };
    __shared__ SmemFwd smem;
    static_assert(sizeof(SmemFwd) <= 49152, "RPB fwd static smem must be <= 48 KB");
    static_assert(sizeof(smem.sK) >= static_cast<size_t>(BR) * DH * sizeof(__nv_bfloat16),
                  "sK[2] must hold prologue sQ[BR][DH]");

    const int h = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(gridDim.y - 1u - blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;
    const int g_q0 = q_warp0 + gid;
    const int g_q1 = g_q0 + 8;

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t rel_stride = static_cast<size_t>(H) * static_cast<size_t>(rel_extent);

    const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;

    __nv_bfloat16* sQ_alias = &smem.sK[0][0][0];
    if (q0 + BR <= T) {
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sQ_alias, q_head, q_stride, q0, T);
    } else {
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sQ_alias, q_head, q_stride, q0, T);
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

    const float scale_log2 = rsqrtf(static_cast<float>(DH)) * kLog2e;
    const int max_rel = rel_extent - 1;
    const int k_min = (window_size > 0 && q0 >= window_size) ? (q0 - window_size + 1) : 0;
    const int k_start = (k_min / BC) * BC;
    const int max_k = min(T, q0 + BR);
    const int num_k_tiles = (max_k > k_start) ? ((max_k - k_start + BC - 1) / BC) : 0;

    if (num_k_tiles > 0) {
        if (k_start + BC <= T) {
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[0][0][0], k_head, kv_stride, k_start, T);
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[0][0][0], v_head, kv_stride, k_start, T);
        } else {
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[0][0][0], k_head, kv_stride, k_start, T);
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[0][0][0], v_head, kv_stride, k_start, T);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    const bool warp_has_q = (q_warp0 < T);
    const bool q0_ok = (g_q0 < T);
    const bool q1_ok = (g_q1 < T);
    const int warp_k_min = (window_size > 0 && q_warp0 >= window_size) ? (q_warp0 - window_size + 1) : 0;
    const int warp_k_max = min(T - 1, q_warp0 + 15);
    const __nv_bfloat16* rel_row0 = rel_logits + (static_cast<size_t>(b) * T + (q0_ok ? g_q0 : 0)) * rel_stride + static_cast<size_t>(h) * rel_extent;
    const __nv_bfloat16* rel_row1 = rel_logits + (static_cast<size_t>(b) * T + (q1_ok ? g_q1 : 0)) * rel_stride + static_cast<size_t>(h) * rel_extent;

    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int cur = kt_idx & 1;
        const int nxt = cur ^ 1;
        const int k0 = k_start + kt_idx * BC;

        if (kt_idx + 1 < num_k_tiles) {
            const int k_nxt = k0 + BC;
            if (k_nxt + BC <= T) {
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[nxt][0][0], k_head, kv_stride, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[nxt][0][0], v_head, kv_stride, k_nxt, T);
            } else {
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[nxt][0][0], k_head, kv_stride, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[nxt][0][0], v_head, kv_stride, k_nxt, T);
            }
            cp_async_commit();
        }

        if (warp_has_q && k0 <= warp_k_max && (k0 + BC) > warp_k_min) {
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

            const bool full_tile = (q_warp0 + 15 < T) &&
                                   (k0 + BC <= q_warp0 + 1) &&
                                   (window_size <= 0 || (q_warp0 + 15 - k0) < window_size);
            float tile_max0 = -1e30f;
            float tile_max1 = -1e30f;

            if (full_tile) {
                const bool clamp0 = ((g_q0 - (k0 + BC - 1)) >= max_rel);
                const bool clamp1 = ((g_q1 - (k0 + BC - 1)) >= max_rel);
                const float r0_last = clamp0 ? (__bfloat162float(__ldg(rel_row0 + max_rel)) * kLog2e) : 0.0f;
                const float r1_last = clamp1 ? (__bfloat162float(__ldg(rel_row1 + max_rel)) * kLog2e) : 0.0f;
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int gk0 = k0 + n8 * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const float r00 = clamp0 ? r0_last : load_rel_log2(rel_row0, g_q0 - gk0, max_rel);
                    const float r01 = clamp0 ? r0_last : load_rel_log2(rel_row0, g_q0 - gk1, max_rel);
                    const float r10 = clamp1 ? r1_last : load_rel_log2(rel_row1, g_q1 - gk0, max_rel);
                    const float r11 = clamp1 ? r1_last : load_rel_log2(rel_row1, g_q1 - gk1, max_rel);
                    s_acc[n8][0] = fmaf(s_acc[n8][0], scale_log2, r00);
                    s_acc[n8][1] = fmaf(s_acc[n8][1], scale_log2, r01);
                    s_acc[n8][2] = fmaf(s_acc[n8][2], scale_log2, r10);
                    s_acc[n8][3] = fmaf(s_acc[n8][3], scale_log2, r11);
                    tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[n8][0], s_acc[n8][1]));
                    tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[n8][2], s_acc[n8][3]));
                }
            } else {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int gk0 = k0 + n8 * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    const int d00 = g_q0 - gk0;
                    const int d01 = g_q0 - gk1;
                    const int d10 = g_q1 - gk0;
                    const int d11 = g_q1 - gk1;
                    const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
                    const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
                    const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
                    const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
                    s_acc[n8][0] = v00 ? fmaf(s_acc[n8][0], scale_log2, load_rel_log2(rel_row0, d00, max_rel)) : -1e30f;
                    s_acc[n8][1] = v01 ? fmaf(s_acc[n8][1], scale_log2, load_rel_log2(rel_row0, d01, max_rel)) : -1e30f;
                    s_acc[n8][2] = v10 ? fmaf(s_acc[n8][2], scale_log2, load_rel_log2(rel_row1, d10, max_rel)) : -1e30f;
                    s_acc[n8][3] = v11 ? fmaf(s_acc[n8][3], scale_log2, load_rel_log2(rel_row1, d11, max_rel)) : -1e30f;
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
                const float alpha0 = (m_r0 > -1e29f) ? fast_exp2f(m_r0 - m_new0) : 0.0f;
                const float alpha1 = (m_r1 > -1e29f) ? fast_exp2f(m_r1 - m_new1) : 0.0f;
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

            float tile_sum0 = 0.0f;
            float tile_sum1 = 0.0f;

            if (full_tile) {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    s_acc[n8][0] = fast_exp2f(s_acc[n8][0] - m_r0);
                    s_acc[n8][1] = fast_exp2f(s_acc[n8][1] - m_r0);
                    s_acc[n8][2] = fast_exp2f(s_acc[n8][2] - m_r1);
                    s_acc[n8][3] = fast_exp2f(s_acc[n8][3] - m_r1);
                    tile_sum0 += s_acc[n8][0] + s_acc[n8][1];
                    tile_sum1 += s_acc[n8][2] + s_acc[n8][3];
                }
            } else {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int gk0 = k0 + n8 * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    const int d00 = g_q0 - gk0;
                    const int d01 = g_q0 - gk1;
                    const int d10 = g_q1 - gk0;
                    const int d11 = g_q1 - gk1;
                    const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
                    const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
                    const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
                    const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
                    s_acc[n8][0] = v00 ? fast_exp2f(s_acc[n8][0] - m_r0) : 0.0f;
                    s_acc[n8][1] = v01 ? fast_exp2f(s_acc[n8][1] - m_r0) : 0.0f;
                    s_acc[n8][2] = v10 ? fast_exp2f(s_acc[n8][2] - m_r1) : 0.0f;
                    s_acc[n8][3] = v11 ? fast_exp2f(s_acc[n8][3] - m_r1) : 0.0f;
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
        const size_t lse_base = (static_cast<size_t>(b) * H + h) * T;
        const size_t sink_base = static_cast<size_t>(b) * T * H + h;
        const float l0 = fmaxf(l_r0, 1e-30f);
        const float l1 = fmaxf(l_r1, 1e-30f);

        if (q0_ok) {
            const float lse0 = (m_r0 + __log2f(l0)) * kLn2;
            const float sk0 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q0) * H));
            const float gate0 = fast_sigmoidf(lse0 - sk0);
            const float scale0 = gate0 / l0;
            __nv_bfloat16* row_ptr = O + (static_cast<size_t>(b) * T + g_q0) * q_stride + h * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    o_acc[d8][0] * scale0, o_acc[d8][1] * scale0);
            }
            if (tid == 0) lse_out[lse_base + g_q0] = lse0;
        }
        if (q1_ok) {
            const float lse1 = (m_r1 + __log2f(l1)) * kLn2;
            const float sk1 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q1) * H));
            const float gate1 = fast_sigmoidf(lse1 - sk1);
            const float scale1 = gate1 / l1;
            __nv_bfloat16* row_ptr = O + (static_cast<size_t>(b) * T + g_q1) * q_stride + h * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    o_acc[d8][2] * scale1, o_acc[d8][3] * scale1);
            }
            if (tid == 0) lse_out[lse_base + g_q1] = lse1;
        }
    }
}

/* ===========================================================================
 * 1b. Backward Pass 1: PTX mma.sync.m16n8k16 dQ + d_rel_logits + d_sink
 *     (ZERO atomics! ZERO cudaMemsetAsync! Double-buffered sK/sV, reg-resident
 *      Q/dO, coalesced per-warp rel/d_rel staging -> 36 KB static smem!)
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_rpb_attn_bwd_dq_128(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ O,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ d_rel_logits,
    __nv_bfloat16* __restrict__ d_sink,
    float* __restrict__ D_out,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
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
        __nv_bfloat16 sK[2][BC][DH];   /* 16384 B (aliases prologue sQ[BR][DH]) */
        __nv_bfloat16 sV[2][BC][DH];   /* 16384 B (aliases prologue sdO[BR][DH]) */
        __nv_bfloat16 sRel[4][16][BC]; /*  4096 B (per-warp coalesced rel / d_rel) */
    };
    __shared__ SmemBwdDQ128 smem;
    static_assert(sizeof(SmemBwdDQ128) <= 49152, "RPB bwd_dq static smem must be <= 48 KB");
    static_assert(sizeof(smem.sK) >= static_cast<size_t>(BR) * DH * sizeof(__nv_bfloat16),
                  "sK[2] must hold prologue sQ[BR][DH]");
    static_assert(sizeof(smem.sV) >= static_cast<size_t>(BR) * DH * sizeof(__nv_bfloat16),
                  "sV[2] must hold prologue sdO[BR][DH]");

    const int h = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(gridDim.y - 1u - blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;
    const int g_q0 = q_warp0 + gid;
    const int g_q1 = g_q0 + 8;
    const bool warp_has_q = (q_warp0 < T);
    const bool q0_ok = (g_q0 < T);
    const bool q1_ok = (g_q1 < T);

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t rel_stride = static_cast<size_t>(H) * static_cast<size_t>(rel_extent);

    const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* o_head = O + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* do_head = dO + (static_cast<size_t>(b) * T * H + h) * DH;
    const float* lse_head = lse_buf + (static_cast<size_t>(b) * H + h) * T;
    const size_t sink_base = static_cast<size_t>(b) * T * H + h;

    __nv_bfloat16* sQ_alias = &smem.sK[0][0][0];
    __nv_bfloat16* sdO_alias = &smem.sV[0][0][0];
    if (q0 + BR <= T) {
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sQ_alias, q_head, q_stride, q0, T);
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sdO_alias, do_head, q_stride, q0, T);
    } else {
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sQ_alias, q_head, q_stride, q0, T);
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sdO_alias, do_head, q_stride, q0, T);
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
    if (q0_ok) {
        if constexpr (ALIGNED) {
            const int r = warp * 16 + gid;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c8 = tid + e * 4;
                const int c8_swz = c8 ^ (r & 7);
                const int4 dv = *reinterpret_cast<const int4*>(sdO_alias + r * DH + (c8_swz << 3));
                const int4 ov = __ldg(reinterpret_cast<const int4*>(
                    o_head + static_cast<size_t>(g_q0) * q_stride + (c8 << 3)));
                d_r0 += dot8_bf16_int4(ov, dv);
            }
        } else {
            d_r0 = row_dot_unaligned(
                o_head + static_cast<size_t>(g_q0) * q_stride,
                do_head + static_cast<size_t>(g_q0) * q_stride, DH, tid, 4);
        }
    }
    if (q1_ok) {
        if constexpr (ALIGNED) {
            const int r = warp * 16 + gid + 8;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c8 = tid + e * 4;
                const int c8_swz = c8 ^ (r & 7);
                const int4 dv = *reinterpret_cast<const int4*>(sdO_alias + r * DH + (c8_swz << 3));
                const int4 ov = __ldg(reinterpret_cast<const int4*>(
                    o_head + static_cast<size_t>(g_q1) * q_stride + (c8 << 3)));
                d_r1 += dot8_bf16_int4(ov, dv);
            }
        } else {
            d_r1 = row_dot_unaligned(
                o_head + static_cast<size_t>(g_q1) * q_stride,
                do_head + static_cast<size_t>(g_q1) * q_stride, DH, tid, 4);
        }
    }
    d_r0 = reduce_sum_quad(d_r0);
    d_r1 = reduce_sum_quad(d_r1);
    __syncthreads();

    float lse_r0 = 0.0f;
    float lse_r1 = 0.0f;
    float gate_r0 = 0.0f;
    float gate_r1 = 0.0f;
    if (q0_ok) {
        const float l0_nat = __ldg(lse_head + g_q0);
        const float sk0 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q0) * H));
        lse_r0 = l0_nat * kLog2e;
        gate_r0 = fast_sigmoidf(l0_nat - sk0);
        if (tid == 0) {
            d_sink[sink_base + static_cast<size_t>(g_q0) * H] = __float2bfloat16_rn(-d_r0 * (1.0f - gate_r0));
            if (D_out != nullptr) D_out[(static_cast<size_t>(b) * H + h) * T + g_q0] = d_r0;
        }
    }
    if (q1_ok) {
        const float l1_nat = __ldg(lse_head + g_q1);
        const float sk1 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q1) * H));
        lse_r1 = l1_nat * kLog2e;
        gate_r1 = fast_sigmoidf(l1_nat - sk1);
        if (tid == 0) {
            d_sink[sink_base + static_cast<size_t>(g_q1) * H] = __float2bfloat16_rn(-d_r1 * (1.0f - gate_r1));
            if (D_out != nullptr) D_out[(static_cast<size_t>(b) * H + h) * T + g_q1] = d_r1;
        }
    }

    float dq_acc[NT_D8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_D8; ++d8) {
        dq_acc[d8][0] = 0.0f; dq_acc[d8][1] = 0.0f;
        dq_acc[d8][2] = 0.0f; dq_acc[d8][3] = 0.0f;
    }
    float d_rel_last_r0 = 0.0f;
    float d_rel_last_r1 = 0.0f;

    const float scale = rsqrtf(static_cast<float>(DH));
    const float scale_log2 = scale * kLog2e;
    const int max_rel = rel_extent - 1;
    const int k_min = (window_size > 0 && q0 >= window_size) ? (q0 - window_size + 1) : 0;
    const int k_start = (k_min / BC) * BC;
    const int max_k = min(T, q0 + BR);
    const int num_k_tiles = (max_k > k_start) ? ((max_k - k_start + BC - 1) / BC) : 0;
    const int warp_k_min = (window_size > 0 && q_warp0 >= window_size) ? (q_warp0 - window_size + 1) : 0;
    const int warp_k_max = min(T - 1, q_warp0 + 15);

    const __nv_bfloat16* rel_head = rel_logits + static_cast<size_t>(b) * T * rel_stride + static_cast<size_t>(h) * rel_extent;
    __nv_bfloat16* drel_head = d_rel_logits + static_cast<size_t>(b) * T * rel_stride + static_cast<size_t>(h) * rel_extent;
    const __nv_bfloat16* rel_row0 = rel_head + static_cast<size_t>(q0_ok ? g_q0 : 0) * rel_stride;
    const __nv_bfloat16* rel_row1 = rel_head + static_cast<size_t>(q1_ok ? g_q1 : 0) * rel_stride;
    __nv_bfloat16* sRel_w = &smem.sRel[warp][0][0];

    if (num_k_tiles > 0) {
        if (k_start + BC <= T) {
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[0][0][0], k_head, kv_stride, k_start, T);
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[0][0][0], v_head, kv_stride, k_start, T);
        } else {
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[0][0][0], k_head, kv_stride, k_start, T);
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[0][0][0], v_head, kv_stride, k_start, T);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int cur = kt_idx & 1;
        const int nxt = cur ^ 1;
        const int k0 = k_start + kt_idx * BC;

        if (kt_idx + 1 < num_k_tiles) {
            const int k_nxt = k0 + BC;
            if (k_nxt + BC <= T) {
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[nxt][0][0], k_head, kv_stride, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[nxt][0][0], v_head, kv_stride, k_nxt, T);
            } else {
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[nxt][0][0], k_head, kv_stride, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[nxt][0][0], v_head, kv_stride, k_nxt, T);
            }
            cp_async_commit();
        }

        const bool warp_active = warp_has_q && (k0 <= warp_k_max) && ((k0 + BC) > warp_k_min);
        if (warp_active) {
            const __nv_bfloat16* sK_cur = &smem.sK[cur][0][0];
            const __nv_bfloat16* sV_cur = &smem.sV[cur][0][0];
            const bool full_tile = (q_warp0 + 15 < T) &&
                                   (k0 + BC <= q_warp0 + 1) &&
                                   (window_size <= 0 || (q_warp0 + 15 - k0) < window_size);
            const bool warp_all_clamp = (q_warp0 - (k0 + BC - 1)) >= max_rel;
            const bool warp_no_clamp = ((q_warp0 + 15 - k0) < max_rel);

            /* Cooperatively load coalesced rel_logits[g_q, d_base..d_base+31] per warp. */
            if (!warp_all_clamp) {
                if (full_tile && warp_no_clamp) {
                    #pragma unroll
                    for (int ql = 0; ql < 16; ++ql) {
                        const int gq = q_warp0 + ql;
                        const int d = gq - (k0 + BC - 1) + lane;
                        sRel_w[ql * BC + lane] = __ldg(rel_head + static_cast<size_t>(gq) * rel_stride + d);
                    }
                } else {
                    #pragma unroll
                    for (int ql = 0; ql < 16; ++ql) {
                        const int gq = q_warp0 + ql;
                        const int d = gq - (k0 + BC - 1) + lane;
                        const bool ok = (gq < T) && (d >= 0) && (window_size <= 0 || d < window_size);
                        const int src_d = (d < max_rel) ? d : max_rel;
                        sRel_w[ql * BC + lane] = ok
                            ? __ldg(rel_head + static_cast<size_t>(gq) * rel_stride + src_d)
                            : __float2bfloat16_rn(0.0f);
                    }
                }
                __syncwarp();
            }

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

            if (full_tile) {
                const bool all_clamp0 = warp_all_clamp || ((g_q0 - (k0 + BC - 1)) >= max_rel);
                const bool all_clamp1 = warp_all_clamp || ((g_q1 - (k0 + BC - 1)) >= max_rel);
                const float r0_last = all_clamp0 ? (__bfloat162float(__ldg(rel_row0 + max_rel)) * kLog2e) : 0.0f;
                const float r1_last = all_clamp1 ? (__bfloat162float(__ldg(rel_row1 + max_rel)) * kLog2e) : 0.0f;
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int kl0 = n8 * 8 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const int sl0 = BC - 1 - kl0;
                    const int sl1 = BC - 1 - kl1;
                    const float r00 = all_clamp0 ? r0_last : (__bfloat162float(sRel_w[gid * BC + sl0]) * kLog2e);
                    const float r01 = all_clamp0 ? r0_last : (__bfloat162float(sRel_w[gid * BC + sl1]) * kLog2e);
                    const float r10 = all_clamp1 ? r1_last : (__bfloat162float(sRel_w[(gid + 8) * BC + sl0]) * kLog2e);
                    const float r11 = all_clamp1 ? r1_last : (__bfloat162float(sRel_w[(gid + 8) * BC + sl1]) * kLog2e);
                    const float ds00 = (fast_exp2f(fmaf(s_acc[n8][0], scale_log2, r00 - lse_r0)) * gate_r0) * (dp_acc[n8][0] - d_r0);
                    const float ds01 = (fast_exp2f(fmaf(s_acc[n8][1], scale_log2, r01 - lse_r0)) * gate_r0) * (dp_acc[n8][1] - d_r0);
                    const float ds10 = (fast_exp2f(fmaf(s_acc[n8][2], scale_log2, r10 - lse_r1)) * gate_r1) * (dp_acc[n8][2] - d_r1);
                    const float ds11 = (fast_exp2f(fmaf(s_acc[n8][3], scale_log2, r11 - lse_r1)) * gate_r1) * (dp_acc[n8][3] - d_r1);
                    s_acc[n8][0] = ds00;
                    s_acc[n8][1] = ds01;
                    s_acc[n8][2] = ds10;
                    s_acc[n8][3] = ds11;
                    if (all_clamp0) {
                        d_rel_last_r0 += ds00 + ds01;
                    } else if (g_q0 - (k0 + kl0) >= max_rel) {
                        d_rel_last_r0 += ds00;
                    }
                    if (!all_clamp0 && (g_q0 - (k0 + kl1) >= max_rel)) {
                        d_rel_last_r0 += ds01;
                    }
                    if (all_clamp1) {
                        d_rel_last_r1 += ds10 + ds11;
                    } else if (g_q1 - (k0 + kl0) >= max_rel) {
                        d_rel_last_r1 += ds10;
                    }
                    if (!all_clamp1 && (g_q1 - (k0 + kl1) >= max_rel)) {
                        d_rel_last_r1 += ds11;
                    }
                }
            } else {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int kl0 = n8 * 8 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const int gk0 = k0 + kl0;
                    const int gk1 = k0 + kl1;
                    const int sl0 = BC - 1 - kl0;
                    const int sl1 = BC - 1 - kl1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    const int d00 = g_q0 - gk0;
                    const int d01 = g_q0 - gk1;
                    const int d10 = g_q1 - gk0;
                    const int d11 = g_q1 - gk1;
                    const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
                    const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
                    const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
                    const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
                    if (v00) {
                        const float r00 = warp_all_clamp
                            ? (__bfloat162float(__ldg(rel_row0 + max_rel)) * kLog2e)
                            : (__bfloat162float(sRel_w[gid * BC + sl0]) * kLog2e);
                        const float ds = (fast_exp2f(fmaf(s_acc[n8][0], scale_log2, r00 - lse_r0)) * gate_r0) * (dp_acc[n8][0] - d_r0);
                        s_acc[n8][0] = ds;
                        if (d00 >= max_rel) d_rel_last_r0 += ds;
                    } else {
                        s_acc[n8][0] = 0.0f;
                    }
                    if (v01) {
                        const float r01 = warp_all_clamp
                            ? (__bfloat162float(__ldg(rel_row0 + max_rel)) * kLog2e)
                            : (__bfloat162float(sRel_w[gid * BC + sl1]) * kLog2e);
                        const float ds = (fast_exp2f(fmaf(s_acc[n8][1], scale_log2, r01 - lse_r0)) * gate_r0) * (dp_acc[n8][1] - d_r0);
                        s_acc[n8][1] = ds;
                        if (d01 >= max_rel) d_rel_last_r0 += ds;
                    } else {
                        s_acc[n8][1] = 0.0f;
                    }
                    if (v10) {
                        const float r10 = warp_all_clamp
                            ? (__bfloat162float(__ldg(rel_row1 + max_rel)) * kLog2e)
                            : (__bfloat162float(sRel_w[(gid + 8) * BC + sl0]) * kLog2e);
                        const float ds = (fast_exp2f(fmaf(s_acc[n8][2], scale_log2, r10 - lse_r1)) * gate_r1) * (dp_acc[n8][2] - d_r1);
                        s_acc[n8][2] = ds;
                        if (d10 >= max_rel) d_rel_last_r1 += ds;
                    } else {
                        s_acc[n8][2] = 0.0f;
                    }
                    if (v11) {
                        const float r11 = warp_all_clamp
                            ? (__bfloat162float(__ldg(rel_row1 + max_rel)) * kLog2e)
                            : (__bfloat162float(sRel_w[(gid + 8) * BC + sl1]) * kLog2e);
                        const float ds = (fast_exp2f(fmaf(s_acc[n8][3], scale_log2, r11 - lse_r1)) * gate_r1) * (dp_acc[n8][3] - d_r1);
                        s_acc[n8][3] = ds;
                        if (d11 >= max_rel) d_rel_last_r1 += ds;
                    } else {
                        s_acc[n8][3] = 0.0f;
                    }
                }
            }

            uint32_t a_ds[NT_C16][4];
            pack_f32_16x16_to_a(a_ds[0], s_acc[0], s_acc[1]);
            pack_f32_16x16_to_a(a_ds[1], s_acc[2], s_acc[3]);

            /* Coalesced per-warp staging & flush of d_rel_logits (zero atomics, zero extra CTA barriers!). */
            if (!warp_all_clamp) {
                __syncwarp();
                uint16_t* sRel_u16 = reinterpret_cast<uint16_t*>(sRel_w);
                #pragma unroll
                for (int n16 = 0; n16 < NT_C16; ++n16) {
                    const int kl0 = n16 * 16 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const int kl2 = kl0 + 8;
                    const int kl3 = kl2 + 1;
                    sRel_u16[gid * BC + (BC - 1 - kl0)] = static_cast<uint16_t>(a_ds[n16][0] & 0xffffu);
                    sRel_u16[gid * BC + (BC - 1 - kl1)] = static_cast<uint16_t>(a_ds[n16][0] >> 16);
                    sRel_u16[(gid + 8) * BC + (BC - 1 - kl0)] = static_cast<uint16_t>(a_ds[n16][1] & 0xffffu);
                    sRel_u16[(gid + 8) * BC + (BC - 1 - kl1)] = static_cast<uint16_t>(a_ds[n16][1] >> 16);
                    sRel_u16[gid * BC + (BC - 1 - kl2)] = static_cast<uint16_t>(a_ds[n16][2] & 0xffffu);
                    sRel_u16[gid * BC + (BC - 1 - kl3)] = static_cast<uint16_t>(a_ds[n16][2] >> 16);
                    sRel_u16[(gid + 8) * BC + (BC - 1 - kl2)] = static_cast<uint16_t>(a_ds[n16][3] & 0xffffu);
                    sRel_u16[(gid + 8) * BC + (BC - 1 - kl3)] = static_cast<uint16_t>(a_ds[n16][3] >> 16);
                }
                __syncwarp();
                const int gk_lane = k0 + BC - 1 - lane;
                if (full_tile && warp_no_clamp) {
                    #pragma unroll
                    for (int ql = 0; ql < 16; ++ql) {
                        const int gq = q_warp0 + ql;
                        const int d = gq - gk_lane;
                        drel_head[static_cast<size_t>(gq) * rel_stride + d] = sRel_w[ql * BC + lane];
                    }
                } else {
                    const bool gk_ok = (gk_lane < T);
                    #pragma unroll
                    for (int ql = 0; ql < 16; ++ql) {
                        const int gq = q_warp0 + ql;
                        const int d = gq - gk_lane;
                        if (gq < T && gk_ok && d >= 0 && d < max_rel && (window_size <= 0 || d < window_size)) {
                            drel_head[static_cast<size_t>(gq) * rel_stride + d] = sRel_w[ql * BC + lane];
                        }
                    }
                }
            }

            #pragma unroll
            for (int n16 = 0; n16 < NT_C16; ++n16) {
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(b0, b1, sK_cur, n16 * 16, dt * 2);
                    mma_m16n8k16_bf16(dq_acc[dt * 2 + 0], a_ds[n16], b0);
                    mma_m16n8k16_bf16(dq_acc[dt * 2 + 1], a_ds[n16], b1);
                }
            }
        }

        if (kt_idx + 1 < num_k_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (warp_has_q) {
        d_rel_last_r0 = reduce_sum_quad(d_rel_last_r0);
        d_rel_last_r1 = reduce_sum_quad(d_rel_last_r1);
        const __nv_bfloat16 zero_bf16 = __float2bfloat16_rn(0.0f);

        if (q0_ok) {
            __nv_bfloat16* drel_row0 = drel_head + static_cast<size_t>(g_q0) * rel_stride;
            __nv_bfloat16* row_ptr = dQ + (static_cast<size_t>(b) * T + g_q0) * q_stride + h * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    dq_acc[d8][0] * scale, dq_acc[d8][1] * scale);
            }
            const int max_valid_d0 = (window_size > 0 && window_size - 1 < g_q0) ? (window_size - 1) : g_q0;
            if (max_valid_d0 >= max_rel) {
                if (tid == 0) drel_row0[max_rel] = __float2bfloat16_rn(d_rel_last_r0);
            } else {
                for (int d = max_valid_d0 + 1 + tid; d < rel_extent; d += 4) {
                    drel_row0[d] = zero_bf16;
                }
            }
        }
        if (q1_ok) {
            __nv_bfloat16* drel_row1 = drel_head + static_cast<size_t>(g_q1) * rel_stride;
            __nv_bfloat16* row_ptr = dQ + (static_cast<size_t>(b) * T + g_q1) * q_stride + h * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    dq_acc[d8][2] * scale, dq_acc[d8][3] * scale);
            }
            const int max_valid_d1 = (window_size > 0 && window_size - 1 < g_q1) ? (window_size - 1) : g_q1;
            if (max_valid_d1 >= max_rel) {
                if (tid == 0) drel_row1[max_rel] = __float2bfloat16_rn(d_rel_last_r1);
            } else {
                for (int d = max_valid_d1 + 1 + tid; d < rel_extent; d += 4) {
                    drel_row1[d] = zero_bf16;
                }
            }
        }
    }
}

/* Helper to compute a_p[idx], a_ds[idx] pair for 2 K rows x 2 Q cols in dkdv. */
__device__ __forceinline__ void dkdv_pack_pair_masked(
    uint32_t& a_p_out,
    uint32_t& a_ds_out,
    float s0, float s1,
    float dp0, float dp1,
    const __nv_bfloat16* rel_q0, const __nv_bfloat16* rel_q1,
    float l0, float l1,
    float g0, float g1,
    float d0, float d1,
    int gq0, int gq1, int gk,
    bool k_ok, bool q0_ok, bool q1_ok,
    int T, int max_rel, int window_size,
    float scale_log2
) {
    (void)T;
    float pg0 = 0.0f;
    float ds0 = 0.0f;
    const int dist0 = gq0 - gk;
    if (k_ok && q0_ok && dist0 >= 0 && (window_size <= 0 || dist0 < window_size)) {
        const float r0 = load_rel_log2(rel_q0, dist0, max_rel);
        pg0 = fast_exp2f(fmaf(s0, scale_log2, r0 - l0)) * g0;
        ds0 = pg0 * (dp0 - d0);
    }
    float pg1 = 0.0f;
    float ds1 = 0.0f;
    const int dist1 = gq1 - gk;
    if (k_ok && q1_ok && dist1 >= 0 && (window_size <= 0 || dist1 < window_size)) {
        const float r1 = load_rel_log2(rel_q1, dist1, max_rel);
        pg1 = fast_exp2f(fmaf(s1, scale_log2, r1 - l1)) * g1;
        ds1 = pg1 * (dp1 - d1);
    }
    a_p_out = pack_bf16x2(pg0, pg1);
    a_ds_out = pack_bf16x2(ds0, ds1);
}

/* ===========================================================================
 * 1c. Backward Pass 2 (FAST, scratch_D_f32 != NULL): PTX dK & dV (Dh=128)
 *
 *   - 4 warps x 16 K-rows x FULL 128 D (BK=64, BQ=32)
 *   - ZERO global atomics, ZERO cudaMemsetAsync, full FP32 cross-GQA accum!
 *   - Half-register K/V (d=0..63 in regs, d=64..127 in swizzled smem)
 *   - Double-buffered sQ[2][32][128], sdO[2][32][128] -> EXACT 48 KB static smem!
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_rpb_attn_bwd_dkdv_128_fast(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sink,
    const float* __restrict__ D_buf,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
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
    static_assert(sizeof(SmemBwdDKDV128Fast) <= 49152, "RPB bwd_dkdv_fast static smem must be <= 48 KB");
    static_assert(sizeof(smem.sQ[0]) >= static_cast<size_t>(BK) * HALF * sizeof(__nv_bfloat16),
                  "sQ[0] must hold prologue sK_lo[BK][64]");
    static_assert(sizeof(smem.sdO[0]) >= static_cast<size_t>(BK) * HALF * sizeof(__nv_bfloat16),
                  "sdO[0] must hold prologue sV_lo[BK][64]");

    const int gqa_ratio = H / Hkv;
    const int hkv = static_cast<int>(blockIdx.x);
    const int h_base = hkv * gqa_ratio;
    const int k_tile = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int k0 = k_tile * BK;
    const int k_warp0 = k0 + warp * 16;

    __nv_bfloat16* sK_lo_alias = &smem.sQ[0][0][0];
    __nv_bfloat16* sV_lo_alias = &smem.sdO[0][0][0];
    {
        const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
        const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
        const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
        if (k0 + BK <= T) {
            load_tile_128_split_swz<BK, THREADS, true, ALIGNED>(sK_lo_alias, &smem.sK_hi[0][0], k_head, kv_stride, k0, T);
            load_tile_128_split_swz<BK, THREADS, true, ALIGNED>(sV_lo_alias, &smem.sV_hi[0][0], v_head, kv_stride, k0, T);
        } else {
            load_tile_128_split_swz<BK, THREADS, false, ALIGNED>(sK_lo_alias, &smem.sK_hi[0][0], k_head, kv_stride, k0, T);
            load_tile_128_split_swz<BK, THREADS, false, ALIGNED>(sV_lo_alias, &smem.sV_hi[0][0], v_head, kv_stride, k0, T);
        }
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

    const int64_t q_max_64 = (window_size > 0)
        ? (static_cast<int64_t>(k0) + BK + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T);
    const int q_max = (q_max_64 < static_cast<int64_t>(T)) ? static_cast<int>(q_max_64) : T;
    const int num_q_tiles = (q_max > k0) ? ((q_max - k0 + BQ - 1) / BQ) : 0;
    const int total_iters = gqa_ratio * num_q_tiles;

    int pf_gh = 0;
    int pf_q0 = k0;
    auto issue_prefetch = [&](int stage) {
        const size_t q_stride = static_cast<size_t>(H) * DH;
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
        const __nv_bfloat16* do_head = dO + (static_cast<size_t>(b) * T * H + h) * DH;
        if (pf_q0 + BQ <= T) {
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sQ[stage][0][0], q_head, q_stride, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sdO[stage][0][0], do_head, q_stride, pf_q0, T);
        } else {
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sQ[stage][0][0], q_head, q_stride, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sdO[stage][0][0], do_head, q_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= q_max) {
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
        const int64_t w_qmax_64 = (window_size > 0)
            ? (static_cast<int64_t>(k_warp0) + 15 + static_cast<int64_t>(window_size) - 1)
            : static_cast<int64_t>(T - 1);
        const int warp_q_max = (w_qmax_64 < static_cast<int64_t>(T - 1)) ? static_cast<int>(w_qmax_64) : (T - 1);
        if (k_warp0 < T && q0 + BQ > k_warp0 && q0 <= warp_q_max) {
            const __nv_bfloat16* sQ_cur = &smem.sQ[cur][0][0];
            const __nv_bfloat16* sdO_cur = &smem.sdO[cur][0][0];
            const bool full_tile = (k_warp0 + 15 < T) &&
                                   (q0 >= k_warp0 + 15) &&
                                   (q0 + BQ <= T) &&
                                   (window_size <= 0 || (q0 + BQ - 1 - k_warp0) < window_size);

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
                    const int g_k0 = k_warp0 + gid;
                    const int g_k1 = g_k0 + 8;
                    const int h = h_base + cur_gh;
                    const int max_rel = rel_extent - 1;
                    const size_t rel_stride = static_cast<size_t>(H) * static_cast<size_t>(rel_extent);
                    const int gq0 = q0 + qr + tid * 2;
                    const int gq1 = gq0 + 1;
                    const int gq2 = gq0 + 8;
                    const int gq3 = gq2 + 1;
                    const float* lse_head = lse_buf + (static_cast<size_t>(b) * H + h) * T;
                    const float* d_head = D_buf + (static_cast<size_t>(b) * H + h) * T;
                    const __nv_bfloat16* sink_head = sink + static_cast<size_t>(b) * T * H + h;
                    const __nv_bfloat16* rel_head = rel_logits + static_cast<size_t>(b) * T * rel_stride + static_cast<size_t>(h) * rel_extent;
                    if (full_tile) {
                        {
                            const float l0_nat = __ldg(lse_head + gq0);
                            const float l1_nat = __ldg(lse_head + gq1);
                            const float g0 = fast_sigmoidf(l0_nat - __bfloat162float(__ldg(sink_head + static_cast<size_t>(gq0) * H)));
                            const float g1 = fast_sigmoidf(l1_nat - __bfloat162float(__ldg(sink_head + static_cast<size_t>(gq1) * H)));
                            const float l0 = l0_nat * kLog2e;
                            const float l1 = l1_nat * kLog2e;
                            const float d0 = __ldg(d_head + gq0);
                            const float d1 = __ldg(d_head + gq1);
                            const __nv_bfloat16* rq0 = rel_head + static_cast<size_t>(gq0) * rel_stride;
                            const __nv_bfloat16* rq1 = rel_head + static_cast<size_t>(gq1) * rel_stride;
                            const float pg00 = fast_exp2f(fmaf(s_t[0][0], kAttnScaleLog2, load_rel_log2(rq0, gq0 - g_k0, max_rel) - l0)) * g0;
                            const float pg01 = fast_exp2f(fmaf(s_t[0][1], kAttnScaleLog2, load_rel_log2(rq1, gq1 - g_k0, max_rel) - l1)) * g1;
                            a_p[0] = pack_bf16x2(pg00, pg01);
                            a_ds[0] = pack_bf16x2(pg00 * (dp_t[0][0] - d0), pg01 * (dp_t[0][1] - d1));
                            const float pg02 = fast_exp2f(fmaf(s_t[0][2], kAttnScaleLog2, load_rel_log2(rq0, gq0 - g_k1, max_rel) - l0)) * g0;
                            const float pg03 = fast_exp2f(fmaf(s_t[0][3], kAttnScaleLog2, load_rel_log2(rq1, gq1 - g_k1, max_rel) - l1)) * g1;
                            a_p[1] = pack_bf16x2(pg02, pg03);
                            a_ds[1] = pack_bf16x2(pg02 * (dp_t[0][2] - d0), pg03 * (dp_t[0][3] - d1));
                        }
                        {
                            const float l2_nat = __ldg(lse_head + gq2);
                            const float l3_nat = __ldg(lse_head + gq3);
                            const float g2 = fast_sigmoidf(l2_nat - __bfloat162float(__ldg(sink_head + static_cast<size_t>(gq2) * H)));
                            const float g3 = fast_sigmoidf(l3_nat - __bfloat162float(__ldg(sink_head + static_cast<size_t>(gq3) * H)));
                            const float l2 = l2_nat * kLog2e;
                            const float l3 = l3_nat * kLog2e;
                            const float d2 = __ldg(d_head + gq2);
                            const float d3 = __ldg(d_head + gq3);
                            const __nv_bfloat16* rq2 = rel_head + static_cast<size_t>(gq2) * rel_stride;
                            const __nv_bfloat16* rq3 = rel_head + static_cast<size_t>(gq3) * rel_stride;
                            const float pg10 = fast_exp2f(fmaf(s_t[1][0], kAttnScaleLog2, load_rel_log2(rq2, gq2 - g_k0, max_rel) - l2)) * g2;
                            const float pg11 = fast_exp2f(fmaf(s_t[1][1], kAttnScaleLog2, load_rel_log2(rq3, gq3 - g_k0, max_rel) - l3)) * g3;
                            a_p[2] = pack_bf16x2(pg10, pg11);
                            a_ds[2] = pack_bf16x2(pg10 * (dp_t[1][0] - d2), pg11 * (dp_t[1][1] - d3));
                            const float pg12 = fast_exp2f(fmaf(s_t[1][2], kAttnScaleLog2, load_rel_log2(rq2, gq2 - g_k1, max_rel) - l2)) * g2;
                            const float pg13 = fast_exp2f(fmaf(s_t[1][3], kAttnScaleLog2, load_rel_log2(rq3, gq3 - g_k1, max_rel) - l3)) * g3;
                            a_p[3] = pack_bf16x2(pg12, pg13);
                            a_ds[3] = pack_bf16x2(pg12 * (dp_t[1][2] - d2), pg13 * (dp_t[1][3] - d3));
                        }
                    } else {
                        const bool k0_ok = (g_k0 < T);
                        const bool k1_ok = (g_k1 < T);
                        {
                            const bool q0_ok = (gq0 < T), q1_ok = (gq1 < T);
                            const float l0_nat = q0_ok ? __ldg(lse_head + gq0) : 0.0f;
                            const float l1_nat = q1_ok ? __ldg(lse_head + gq1) : 0.0f;
                            const float g0 = q0_ok ? fast_sigmoidf(l0_nat - __bfloat162float(__ldg(sink_head + static_cast<size_t>(gq0) * H))) : 0.0f;
                            const float g1 = q1_ok ? fast_sigmoidf(l1_nat - __bfloat162float(__ldg(sink_head + static_cast<size_t>(gq1) * H))) : 0.0f;
                            const float l0 = l0_nat * kLog2e;
                            const float l1 = l1_nat * kLog2e;
                            const float d0 = q0_ok ? __ldg(d_head + gq0) : 0.0f;
                            const float d1 = q1_ok ? __ldg(d_head + gq1) : 0.0f;
                            const __nv_bfloat16* rq0 = rel_head + static_cast<size_t>(q0_ok ? gq0 : 0) * rel_stride;
                            const __nv_bfloat16* rq1 = rel_head + static_cast<size_t>(q1_ok ? gq1 : 0) * rel_stride;
                            dkdv_pack_pair_masked(a_p[0], a_ds[0], s_t[0][0], s_t[0][1], dp_t[0][0], dp_t[0][1],
                                rq0, rq1, l0, l1, g0, g1, d0, d1, gq0, gq1, g_k0, k0_ok, q0_ok, q1_ok,
                                T, max_rel, window_size, kAttnScaleLog2);
                            dkdv_pack_pair_masked(a_p[1], a_ds[1], s_t[0][2], s_t[0][3], dp_t[0][2], dp_t[0][3],
                                rq0, rq1, l0, l1, g0, g1, d0, d1, gq0, gq1, g_k1, k1_ok, q0_ok, q1_ok,
                                T, max_rel, window_size, kAttnScaleLog2);
                        }
                        {
                            const bool q2_ok = (gq2 < T), q3_ok = (gq3 < T);
                            const float l2_nat = q2_ok ? __ldg(lse_head + gq2) : 0.0f;
                            const float l3_nat = q3_ok ? __ldg(lse_head + gq3) : 0.0f;
                            const float g2 = q2_ok ? fast_sigmoidf(l2_nat - __bfloat162float(__ldg(sink_head + static_cast<size_t>(gq2) * H))) : 0.0f;
                            const float g3 = q3_ok ? fast_sigmoidf(l3_nat - __bfloat162float(__ldg(sink_head + static_cast<size_t>(gq3) * H))) : 0.0f;
                            const float l2 = l2_nat * kLog2e;
                            const float l3 = l3_nat * kLog2e;
                            const float d2 = q2_ok ? __ldg(d_head + gq2) : 0.0f;
                            const float d3 = q3_ok ? __ldg(d_head + gq3) : 0.0f;
                            const __nv_bfloat16* rq2 = rel_head + static_cast<size_t>(q2_ok ? gq2 : 0) * rel_stride;
                            const __nv_bfloat16* rq3 = rel_head + static_cast<size_t>(q3_ok ? gq3 : 0) * rel_stride;
                            dkdv_pack_pair_masked(a_p[2], a_ds[2], s_t[1][0], s_t[1][1], dp_t[1][0], dp_t[1][1],
                                rq2, rq3, l2, l3, g2, g3, d2, d3, gq2, gq3, g_k0, k0_ok, q2_ok, q3_ok,
                                T, max_rel, window_size, kAttnScaleLog2);
                            dkdv_pack_pair_masked(a_p[3], a_ds[3], s_t[1][2], s_t[1][3], dp_t[1][2], dp_t[1][3],
                                rq2, rq3, l2, l3, g2, g3, d2, d3, gq2, gq3, g_k1, k1_ok, q2_ok, q3_ok,
                                T, max_rel, window_size, kAttnScaleLog2);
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
        if (cur_q0 >= q_max) {
            cur_q0 = k0;
            ++cur_gh;
        }
    }

    if (k_warp0 < T) {
        const int g_k0 = k_warp0 + gid;
        const int g_k1 = g_k0 + 8;
        const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                    dk_acc[d8][0] * kAttnScale128, dk_acc[d8][1] * kAttnScale128);
                store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                    dv_acc[d8][0], dv_acc[d8][1]);
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                    dk_acc[d8][2] * kAttnScale128, dk_acc[d8][3] * kAttnScale128);
                store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                    dv_acc[d8][2], dv_acc[d8][3]);
            }
        }
    }
}

/* ===========================================================================
 * 1d. Backward Pass 2 (FALLBACK, scratch_D_f32 == NULL): PTX dK & dV (Dh=128)
 *
 *   - 2x2 warp split (BK=32, BQ=32), zero atomics, zero global scratchpad!
 *   - Computes sD, sLSE, sGate on the fly in shared memory (40.5 KB <= 48 KB).
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_rpb_attn_bwd_dkdv_128(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ rel_logits,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ O,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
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
        float sGate[2][BQ];
    };
    __shared__ SmemBwdDKDV128 smem;
    static_assert(sizeof(SmemBwdDKDV128) <= 49152, "RPB bwd_dkdv static smem must be <= 48 KB");

    const int gqa_ratio = H / Hkv;
    const int hkv = static_cast<int>(blockIdx.x);
    const int h_base = hkv * gqa_ratio;
    const int k_tile = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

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

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t rel_stride = static_cast<size_t>(H) * static_cast<size_t>(rel_extent);

    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;

    __nv_bfloat16* sK_alias = &smem.sQ[0][0][0];
    __nv_bfloat16* sV_alias = &smem.sdO[0][0][0];
    if (k0 + BK <= T) {
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(sK_alias, k_head, kv_stride, k0, T);
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(sV_alias, v_head, kv_stride, k0, T);
    } else {
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(sK_alias, k_head, kv_stride, k0, T);
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(sV_alias, v_head, kv_stride, k0, T);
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

    const float scale = rsqrtf(static_cast<float>(DH));
    const float scale_log2 = scale * kLog2e;
    const int max_rel = rel_extent - 1;
    const int64_t q_max_64 = (window_size > 0)
        ? (static_cast<int64_t>(k0) + BK + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T);
    const int q_max = (q_max_64 < static_cast<int64_t>(T)) ? static_cast<int>(q_max_64) : T;
    const int num_q_tiles = (q_max > k0) ? ((q_max - k0 + BQ - 1) / BQ) : 0;
    const int total_iters = gqa_ratio * num_q_tiles;
    const bool warp_has_k = (k_warp0 < T);
    const bool warp_full_k = (k_warp0 + 15 < T);
    const int64_t w_qmax_64 = (window_size > 0)
        ? (static_cast<int64_t>(k_warp0) + 15 + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T - 1);
    const int warp_q_max = (w_qmax_64 < static_cast<int64_t>(T - 1)) ? static_cast<int>(w_qmax_64) : (T - 1);

    int pf_gh = 0;
    int pf_q0 = k0;
    auto issue_prefetch = [&](int stage) {
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
        const __nv_bfloat16* do_head = dO + (static_cast<size_t>(b) * T * H + h) * DH;
        if (pf_q0 + BQ <= T) {
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sQ[stage][0][0], q_head, q_stride, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sdO[stage][0][0], do_head, q_stride, pf_q0, T);
        } else {
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sQ[stage][0][0], q_head, q_stride, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sdO[stage][0][0], do_head, q_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= q_max) {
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
        compute_sD_sLSE_sGate<BQ, DH, THREADS, ALIGNED>(
            &smem.sD[0][0], &smem.sLSE[0][0], &smem.sGate[0][0],
            &smem.sdO[0][0][0],
            O + (static_cast<size_t>(b) * T * H + h0) * DH,
            dO + (static_cast<size_t>(b) * T * H + h0) * DH,
            lse_buf + (static_cast<size_t>(b) * H + h0) * T,
            sink + static_cast<size_t>(b) * T * H + h0,
            q_stride, static_cast<size_t>(H), cur_q0, T
        );
        __syncthreads();
    }

    for (int iter = 0; iter < total_iters; ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        const int q0 = cur_q0;

        int nxt_gh = cur_gh;
        int nxt_q0 = cur_q0 + BQ;
        if (nxt_q0 >= q_max) {
            nxt_q0 = k0;
            ++nxt_gh;
        }

        const int h = h_base + cur_gh;
        const __nv_bfloat16* rel_head = rel_logits + static_cast<size_t>(b) * T * rel_stride + static_cast<size_t>(h) * rel_extent;
        const __nv_bfloat16* sQ_cur = &smem.sQ[cur][0][0];
        const __nv_bfloat16* sdO_cur = &smem.sdO[cur][0][0];
        const bool full_tile = warp_full_k && (q0 >= k_warp0 + 15) && (q0 + BQ <= T) &&
                               (window_size <= 0 || (q0 + BQ - 1 - k_warp0) < window_size);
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

            if (warp_has_k && q0 + BQ > k_warp0 && q0 <= warp_q_max) {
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
                const int gq0 = q_sub_g + tid * 2;
                const int gq1 = gq0 + 1;
                const int gq2 = gq0 + 8;
                const int gq3 = gq2 + 1;

                uint32_t a_p[4];
                uint32_t a_ds[4];
                if (full_tile) {
                    const float l0 = smem.sLSE[cur][qc0], l1 = smem.sLSE[cur][qc1];
                    const float g0 = smem.sGate[cur][qc0], g1 = smem.sGate[cur][qc1];
                    const float d0 = smem.sD[cur][qc0], d1 = smem.sD[cur][qc1];
                    const __nv_bfloat16* rq0 = rel_head + static_cast<size_t>(gq0) * rel_stride;
                    const __nv_bfloat16* rq1 = rel_head + static_cast<size_t>(gq1) * rel_stride;
                    const float pg00 = fast_exp2f(fmaf(s_t[0][0], scale_log2, load_rel_log2(rq0, gq0 - g_k0, max_rel) - l0)) * g0;
                    const float pg01 = fast_exp2f(fmaf(s_t[0][1], scale_log2, load_rel_log2(rq1, gq1 - g_k0, max_rel) - l1)) * g1;
                    const float pg02 = fast_exp2f(fmaf(s_t[0][2], scale_log2, load_rel_log2(rq0, gq0 - g_k1, max_rel) - l0)) * g0;
                    const float pg03 = fast_exp2f(fmaf(s_t[0][3], scale_log2, load_rel_log2(rq1, gq1 - g_k1, max_rel) - l1)) * g1;
                    a_p[0] = pack_bf16x2(pg00, pg01);
                    a_p[1] = pack_bf16x2(pg02, pg03);
                    a_ds[0] = pack_bf16x2(pg00 * (dp_t[0][0] - d0), pg01 * (dp_t[0][1] - d1));
                    a_ds[1] = pack_bf16x2(pg02 * (dp_t[0][2] - d0), pg03 * (dp_t[0][3] - d1));

                    const float l2 = smem.sLSE[cur][qc2], l3 = smem.sLSE[cur][qc3];
                    const float g2 = smem.sGate[cur][qc2], g3 = smem.sGate[cur][qc3];
                    const float d2 = smem.sD[cur][qc2], d3 = smem.sD[cur][qc3];
                    const __nv_bfloat16* rq2 = rel_head + static_cast<size_t>(gq2) * rel_stride;
                    const __nv_bfloat16* rq3 = rel_head + static_cast<size_t>(gq3) * rel_stride;
                    const float pg10 = fast_exp2f(fmaf(s_t[1][0], scale_log2, load_rel_log2(rq2, gq2 - g_k0, max_rel) - l2)) * g2;
                    const float pg11 = fast_exp2f(fmaf(s_t[1][1], scale_log2, load_rel_log2(rq3, gq3 - g_k0, max_rel) - l3)) * g3;
                    const float pg12 = fast_exp2f(fmaf(s_t[1][2], scale_log2, load_rel_log2(rq2, gq2 - g_k1, max_rel) - l2)) * g2;
                    const float pg13 = fast_exp2f(fmaf(s_t[1][3], scale_log2, load_rel_log2(rq3, gq3 - g_k1, max_rel) - l3)) * g3;
                    a_p[2] = pack_bf16x2(pg10, pg11);
                    a_p[3] = pack_bf16x2(pg12, pg13);
                    a_ds[2] = pack_bf16x2(pg10 * (dp_t[1][0] - d2), pg11 * (dp_t[1][1] - d3));
                    a_ds[3] = pack_bf16x2(pg12 * (dp_t[1][2] - d2), pg13 * (dp_t[1][3] - d3));
                } else {
                    const bool q0_ok = (gq0 < T), q1_ok = (gq1 < T);
                    const bool q2_ok = (gq2 < T), q3_ok = (gq3 < T);
                    const __nv_bfloat16* rq0 = rel_head + static_cast<size_t>(q0_ok ? gq0 : 0) * rel_stride;
                    const __nv_bfloat16* rq1 = rel_head + static_cast<size_t>(q1_ok ? gq1 : 0) * rel_stride;
                    const __nv_bfloat16* rq2 = rel_head + static_cast<size_t>(q2_ok ? gq2 : 0) * rel_stride;
                    const __nv_bfloat16* rq3 = rel_head + static_cast<size_t>(q3_ok ? gq3 : 0) * rel_stride;
                    dkdv_pack_pair_masked(a_p[0], a_ds[0], s_t[0][0], s_t[0][1], dp_t[0][0], dp_t[0][1],
                        rq0, rq1, smem.sLSE[cur][qc0], smem.sLSE[cur][qc1],
                        smem.sGate[cur][qc0], smem.sGate[cur][qc1],
                        smem.sD[cur][qc0], smem.sD[cur][qc1],
                        gq0, gq1, g_k0, k0_ok, q0_ok, q1_ok, T, max_rel, window_size, scale_log2);
                    dkdv_pack_pair_masked(a_p[1], a_ds[1], s_t[0][2], s_t[0][3], dp_t[0][2], dp_t[0][3],
                        rq0, rq1, smem.sLSE[cur][qc0], smem.sLSE[cur][qc1],
                        smem.sGate[cur][qc0], smem.sGate[cur][qc1],
                        smem.sD[cur][qc0], smem.sD[cur][qc1],
                        gq0, gq1, g_k1, k1_ok, q0_ok, q1_ok, T, max_rel, window_size, scale_log2);
                    dkdv_pack_pair_masked(a_p[2], a_ds[2], s_t[1][0], s_t[1][1], dp_t[1][0], dp_t[1][1],
                        rq2, rq3, smem.sLSE[cur][qc2], smem.sLSE[cur][qc3],
                        smem.sGate[cur][qc2], smem.sGate[cur][qc3],
                        smem.sD[cur][qc2], smem.sD[cur][qc3],
                        gq2, gq3, g_k0, k0_ok, q2_ok, q3_ok, T, max_rel, window_size, scale_log2);
                    dkdv_pack_pair_masked(a_p[3], a_ds[3], s_t[1][2], s_t[1][3], dp_t[1][2], dp_t[1][3],
                        rq2, rq3, smem.sLSE[cur][qc2], smem.sLSE[cur][qc3],
                        smem.sGate[cur][qc2], smem.sGate[cur][qc3],
                        smem.sD[cur][qc2], smem.sD[cur][qc3],
                        gq2, gq3, g_k1, k1_ok, q2_ok, q3_ok, T, max_rel, window_size, scale_log2);
                }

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
            compute_sD_sLSE_sGate<BQ, DH, THREADS, ALIGNED>(
                &smem.sD[nxt][0], &smem.sLSE[nxt][0], &smem.sGate[nxt][0],
                &smem.sdO[nxt][0][0],
                O + (static_cast<size_t>(b) * T * H + h_nxt) * DH,
                dO + (static_cast<size_t>(b) * T * H + h_nxt) * DH,
                lse_buf + (static_cast<size_t>(b) * H + h_nxt) * T,
                sink + static_cast<size_t>(b) * T * H + h_nxt,
                q_stride, static_cast<size_t>(H), nxt_q0, T
            );
            __syncthreads();
            cur_gh = nxt_gh;
            cur_q0 = nxt_q0;
        }
    }

    if (warp_has_k) {
        const int d_base = warp_d * HALF_D;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH + d_base;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH + d_base;
            #pragma unroll
            for (int d8 = 0; d8 < NT_HD8; ++d8) {
                store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                    dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                    dv_acc[d8][0], dv_acc[d8][1]);
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH + d_base;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH + d_base;
            #pragma unroll
            for (int d8 = 0; d8 < NT_HD8; ++d8) {
                store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                    dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                    dv_acc[d8][2], dv_acc[d8][3]);
            }
        }
    }
}

/* ===========================================================================
 * 1e. Zero-HBM Fused r @ rel_proj Forward: Inline PTX mma.sync.m16n8k16 (Dh=128, d_rel=16)
 *
 *   - sK[2][32][128] (16 KB) + sV[2][32][128] (16 KB) + sP[16][128] (4 KB)
 *     + sBias[4][16][48] FP32 (12 KB) = EXACT 49152 B (48 KB)!
 *   - Exact FP32 dot16 via mma.sync.m16n8k16(r_reg, sP_warp).
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_rpb_attn_fwd_128_fused_rel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ lse_out,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
) {
    constexpr int DH = 128;
    constexpr int THREADS = 128;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int NT_D = 8;
    constexpr int NT_D8 = 16;
    constexpr int NT_C8 = 4;
    constexpr int NT_C16 = 2;
    constexpr int P_COLS = 96;
    constexpr int P_VALID = 96;
    constexpr int BIAS_STRIDE = 48;

    struct __align__(16) SmemFwdFused {
        __nv_bfloat16 sK[2][BC][DH];      /* 16384 B (aliases prologue sQ[64][128]) */
        __nv_bfloat16 sV[2][BC][DH];      /* 16384 B */
        __nv_bfloat16 sP[16][P_COLS];     /*  3072 B */
        float sBias[4][16][BIAS_STRIDE];  /* 12288 B (aliases prologue sR[64][16]) */
    };
    __shared__ SmemFwdFused smem;
    static_assert(sizeof(SmemFwdFused) <= 49152, "RPB fwd_fused_rel static smem must be <= 48 KB");
    static_assert(sizeof(smem.sK) >= static_cast<size_t>(BR) * DH * sizeof(__nv_bfloat16),
                  "sK[2] must hold prologue sQ[BR][DH]");
    static_assert(sizeof(smem.sBias) >= static_cast<size_t>(BR) * 16 * sizeof(__nv_bfloat16),
                  "sBias must hold prologue sR[BR][16]");

    const int h = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(gridDim.y - 1u - blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;
    const int g_q0 = q_warp0 + gid;
    const int g_q1 = g_q0 + 8;

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t r_stride = static_cast<size_t>(H) * 16;

    const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* r_head = r_in + (static_cast<size_t>(b) * T * H + h) * 16;

    __nv_bfloat16* sQ_alias = &smem.sK[0][0][0];
    __nv_bfloat16* sR_alias = reinterpret_cast<__nv_bfloat16*>(&smem.sBias[0][0][0]);
    if (q0 + BR <= T) {
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sQ_alias, q_head, q_stride, q0, T);
        load_r_tile_noswz<BR, THREADS, true, ALIGNED>(sR_alias, r_head, r_stride, q0, T);
    } else {
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sQ_alias, q_head, q_stride, q0, T);
        load_r_tile_noswz<BR, THREADS, false, ALIGNED>(sR_alias, r_head, r_stride, q0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t q_reg[NT_D][4];
    #pragma unroll
    for (int kt = 0; kt < NT_D; ++kt) {
        ldmatrix_a_16x16_swz<DH>(q_reg[kt], sQ_alias, warp * 16, kt * 2);
    }
    uint32_t r_reg[4];
    ldmatrix_a_16x16_noswz<16>(r_reg, sR_alias, warp * 16, 0);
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

    const float scale_log2 = rsqrtf(static_cast<float>(DH)) * kLog2e;
    const int k_min = (window_size > 0 && q0 >= window_size) ? (q0 - window_size + 1) : 0;
    const int k_start = (k_min / BC) * BC;
    const int max_k = min(T, q0 + BR);
    const int num_k_tiles = (max_k > k_start) ? ((max_k - k_start + BC - 1) / BC) : 0;

    if (num_k_tiles > 0) {
        if (k_start + BC <= T) {
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[0][0][0], k_head, kv_stride, k_start, T);
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[0][0][0], v_head, kv_stride, k_start, T);
        } else {
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[0][0][0], k_head, kv_stride, k_start, T);
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[0][0][0], v_head, kv_stride, k_start, T);
        }
        cp_async_commit();
        load_rel_proj_tile<P_COLS, P_VALID>(&smem.sP[0][0], rel_proj, rel_extent, q0 - (k_start + BC - 1));
        cp_async_wait<0>();
        __syncthreads();
    }

    const bool warp_has_q = (q_warp0 < T);
    const bool q0_ok = (g_q0 < T);
    const bool q1_ok = (g_q1 < T);
    const int warp_k_min = (window_size > 0 && q_warp0 >= window_size) ? (q_warp0 - window_size + 1) : 0;
    const int warp_k_max = min(T - 1, q_warp0 + 15);
    const int ql0 = gid;
    const int ql1 = gid + 8;

    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int cur = kt_idx & 1;
        const int nxt = cur ^ 1;
        const int k0 = k_start + kt_idx * BC;
        const bool has_nxt = (kt_idx + 1 < num_k_tiles);

        if (has_nxt) {
            const int k_nxt = k0 + BC;
            if (k_nxt + BC <= T) {
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[nxt][0][0], k_head, kv_stride, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[nxt][0][0], v_head, kv_stride, k_nxt, T);
            } else {
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[nxt][0][0], k_head, kv_stride, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[nxt][0][0], v_head, kv_stride, k_nxt, T);
            }
            cp_async_commit();
        }

        const bool warp_active = warp_has_q && (k0 <= warp_k_max) && ((k0 + BC) > warp_k_min);
        if (warp_active) {
            compute_warp_rpb_bias<P_COLS, 48, BIAS_STRIDE>(
                &smem.sBias[warp][0][0], r_reg, &smem.sP[0][warp * 16]);
        }
        if (has_nxt) {
            __syncthreads();
            load_rel_proj_tile<P_COLS, P_VALID>(&smem.sP[0][0], rel_proj, rel_extent, q0 - (k0 + 2 * BC - 1));
        }

        if (warp_active) {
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

            const bool full_tile = (q_warp0 + 15 < T) &&
                                   (k0 + BC <= q_warp0 + 1) &&
                                   (window_size <= 0 || (q_warp0 + 15 - k0) < window_size);
            float tile_max0 = -1e30f;
            float tile_max1 = -1e30f;

            if (full_tile) {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int kl0 = n8 * 8 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const float r00 = smem.sBias[warp][ql0][31 + ql0 - kl0] * kLog2e;
                    const float r01 = smem.sBias[warp][ql0][31 + ql0 - kl1] * kLog2e;
                    const float r10 = smem.sBias[warp][ql1][31 + ql1 - kl0] * kLog2e;
                    const float r11 = smem.sBias[warp][ql1][31 + ql1 - kl1] * kLog2e;
                    s_acc[n8][0] = fmaf(s_acc[n8][0], scale_log2, r00);
                    s_acc[n8][1] = fmaf(s_acc[n8][1], scale_log2, r01);
                    s_acc[n8][2] = fmaf(s_acc[n8][2], scale_log2, r10);
                    s_acc[n8][3] = fmaf(s_acc[n8][3], scale_log2, r11);
                    tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[n8][0], s_acc[n8][1]));
                    tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[n8][2], s_acc[n8][3]));
                }
            } else {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int kl0 = n8 * 8 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const int gk0 = k0 + kl0;
                    const int gk1 = k0 + kl1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    const int d00 = g_q0 - gk0;
                    const int d01 = g_q0 - gk1;
                    const int d10 = g_q1 - gk0;
                    const int d11 = g_q1 - gk1;
                    const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
                    const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
                    const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
                    const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
                    s_acc[n8][0] = v00 ? fmaf(s_acc[n8][0], scale_log2, smem.sBias[warp][ql0][31 + ql0 - kl0] * kLog2e) : -1e30f;
                    s_acc[n8][1] = v01 ? fmaf(s_acc[n8][1], scale_log2, smem.sBias[warp][ql0][31 + ql0 - kl1] * kLog2e) : -1e30f;
                    s_acc[n8][2] = v10 ? fmaf(s_acc[n8][2], scale_log2, smem.sBias[warp][ql1][31 + ql1 - kl0] * kLog2e) : -1e30f;
                    s_acc[n8][3] = v11 ? fmaf(s_acc[n8][3], scale_log2, smem.sBias[warp][ql1][31 + ql1 - kl1] * kLog2e) : -1e30f;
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
                const float alpha0 = (m_r0 > -1e29f) ? fast_exp2f(m_r0 - m_new0) : 0.0f;
                const float alpha1 = (m_r1 > -1e29f) ? fast_exp2f(m_r1 - m_new1) : 0.0f;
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

            float tile_sum0 = 0.0f;
            float tile_sum1 = 0.0f;

            if (full_tile) {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    s_acc[n8][0] = fast_exp2f(s_acc[n8][0] - m_r0);
                    s_acc[n8][1] = fast_exp2f(s_acc[n8][1] - m_r0);
                    s_acc[n8][2] = fast_exp2f(s_acc[n8][2] - m_r1);
                    s_acc[n8][3] = fast_exp2f(s_acc[n8][3] - m_r1);
                    tile_sum0 += s_acc[n8][0] + s_acc[n8][1];
                    tile_sum1 += s_acc[n8][2] + s_acc[n8][3];
                }
            } else {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int gk0 = k0 + n8 * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    const int d00 = g_q0 - gk0;
                    const int d01 = g_q0 - gk1;
                    const int d10 = g_q1 - gk0;
                    const int d11 = g_q1 - gk1;
                    const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
                    const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
                    const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
                    const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
                    s_acc[n8][0] = v00 ? fast_exp2f(s_acc[n8][0] - m_r0) : 0.0f;
                    s_acc[n8][1] = v01 ? fast_exp2f(s_acc[n8][1] - m_r0) : 0.0f;
                    s_acc[n8][2] = v10 ? fast_exp2f(s_acc[n8][2] - m_r1) : 0.0f;
                    s_acc[n8][3] = v11 ? fast_exp2f(s_acc[n8][3] - m_r1) : 0.0f;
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

        if (has_nxt) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (warp_has_q) {
        const size_t lse_base = (static_cast<size_t>(b) * H + h) * T;
        const size_t sink_base = static_cast<size_t>(b) * T * H + h;
        const float l0 = fmaxf(l_r0, 1e-30f);
        const float l1 = fmaxf(l_r1, 1e-30f);

        if (q0_ok) {
            const float lse0 = (m_r0 + __log2f(l0)) * kLn2;
            const float sk0 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q0) * H));
            const float gate0 = fast_sigmoidf(lse0 - sk0);
            const float scale0 = gate0 / l0;
            __nv_bfloat16* row_ptr = O + (static_cast<size_t>(b) * T + g_q0) * q_stride + h * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    o_acc[d8][0] * scale0, o_acc[d8][1] * scale0);
            }
            if (tid == 0) lse_out[lse_base + g_q0] = lse0;
        }
        if (q1_ok) {
            const float lse1 = (m_r1 + __log2f(l1)) * kLn2;
            const float sk1 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q1) * H));
            const float gate1 = fast_sigmoidf(lse1 - sk1);
            const float scale1 = gate1 / l1;
            __nv_bfloat16* row_ptr = O + (static_cast<size_t>(b) * T + g_q1) * q_stride + h * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    o_acc[d8][2] * scale1, o_acc[d8][3] * scale1);
            }
            if (tid == 0) lse_out[lse_base + g_q1] = lse1;
        }
    }
}

/* ===========================================================================
 * 1f. Zero-HBM Fused r @ rel_proj Backward Pass 1:
 *     dQ + d_r (zero atomics!) + d_rel_proj_f32 (partitioned REDG.F32x2!) + d_sink
 *
 *   - ALL 6 matmuls execute on Tensor Cores via mma.sync.m16n8k16:
 *       rb = R @ P, S = Q @ K^T, dP = dO @ V^T, dQ += dS @ K,
 *       d_r += dS_diag @ P^T, d_rel_proj += R^T @ dS_diag.
 *   - Per-warp WarpWork[4] eliminates the mid-loop CTA barrier between
 *     sBias reads and sdS writes (3 -> 2 CTA barriers per K-tile).
 *   - Even-aligned distance base d_base = q0 - (k0 + BC) with diagonal offset
 *     32 + ql - kl (cols 1..47) makes every (d0, d0+1) pair 8B aligned for
 *     native single-instruction red.relaxed.gpu.global.add.v2.f32!
 *   - Partitioned d_rel_proj scratch (n_drp_parts > 1) spreads 132-SM CTAs
 *     across independent [part, 16, rel_extent] L2 slices.
 *   - Overlaps next-tile load_rel_proj_tile with run_drp_n16 emission.
 *   - Static smem: 16K(sK[2]) + 16K(sV[2]) + 3K(sP) + 12K(work[4]) + 64B = 48192 B <= 48 KB!
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_rpb_attn_bwd_dq_128_fused_rel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ O,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ d_r_out,
    float* __restrict__ d_rel_proj_f32,
    __nv_bfloat16* __restrict__ d_sink,
    float* __restrict__ D_out,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size,
    int n_drp_parts
) {
    constexpr int DH = 128;
    constexpr int THREADS = 128;
    constexpr int BR = 64;
    constexpr int BC = 32;
    constexpr int NT_D = 8;
    constexpr int NT_D8 = 16;
    constexpr int NT_C8 = 4;
    constexpr int NT_C16 = 2;
    constexpr int P_COLS = 96;
    constexpr int P_VALID = 96;
    constexpr int BIAS_STRIDE = 48;

    union __align__(16) WarpWork {
        float sBias[16][BIAS_STRIDE];         /* 3072 B */
        __nv_bfloat16 sdS[16][48];            /* 1536 B */
    };
    struct __align__(16) SmemBwdDQFused {
        __nv_bfloat16 sK[2][BC][DH];          /* 16384 B (aliases prologue sQ[64][128]) */
        __nv_bfloat16 sV[2][BC][DH];          /* 16384 B (aliases prologue sdO[64][128]) */
        __nv_bfloat16 sP[16][P_COLS];         /*  3072 B */
        WarpWork work[4];                     /* 12288 B (aliases prologue sR[64][16]) */
        float sdRP_tail[16];                  /*    64 B */
    };
    __shared__ SmemBwdDQFused smem;
    static_assert(sizeof(SmemBwdDQFused) <= 49152, "RPB bwd_dq_fused_rel static smem must be <= 48 KB");
    static_assert(sizeof(smem.sK) >= static_cast<size_t>(BR) * DH * sizeof(__nv_bfloat16),
                  "sK[2] must hold prologue sQ[BR][DH]");
    static_assert(sizeof(smem.sV) >= static_cast<size_t>(BR) * DH * sizeof(__nv_bfloat16),
                  "sV[2] must hold prologue sdO[BR][DH]");
    static_assert(sizeof(smem.work) >= static_cast<size_t>(BR) * 16 * sizeof(__nv_bfloat16),
                  "work must hold prologue sR[BR][16]");

    const int h = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(gridDim.y - 1u - blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;
    const int g_q0 = q_warp0 + gid;
    const int g_q1 = g_q0 + 8;
    const bool warp_has_q = (q_warp0 < T);
    const bool q0_ok = (g_q0 < T);
    const bool q1_ok = (g_q1 < T);
    const int ql0 = gid;
    const int ql1 = gid + 8;

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t r_stride = static_cast<size_t>(H) * 16;

    const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* o_head = O + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* do_head = dO + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* r_head = r_in + (static_cast<size_t>(b) * T * H + h) * 16;
    const float* lse_head = lse_buf + (static_cast<size_t>(b) * H + h) * T;
    const size_t sink_base = static_cast<size_t>(b) * T * H + h;

    __nv_bfloat16* sQ_alias = &smem.sK[0][0][0];
    __nv_bfloat16* sdO_alias = &smem.sV[0][0][0];
    __nv_bfloat16* sR_alias = reinterpret_cast<__nv_bfloat16*>(&smem.work[0]);
    if (q0 + BR <= T) {
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sQ_alias, q_head, q_stride, q0, T);
        load_tile_swz<BR, DH, THREADS, true, ALIGNED>(sdO_alias, do_head, q_stride, q0, T);
        load_r_tile_noswz<BR, THREADS, true, ALIGNED>(sR_alias, r_head, r_stride, q0, T);
    } else {
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sQ_alias, q_head, q_stride, q0, T);
        load_tile_swz<BR, DH, THREADS, false, ALIGNED>(sdO_alias, do_head, q_stride, q0, T);
        load_r_tile_noswz<BR, THREADS, false, ALIGNED>(sR_alias, r_head, r_stride, q0, T);
    }
    if (threadIdx.x < 16) smem.sdRP_tail[threadIdx.x] = 0.0f;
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
    uint32_t r_reg[4];
    uint32_t rt_reg[4];
    ldmatrix_a_16x16_noswz<16>(r_reg, sR_alias, warp * 16, 0);
    ldmatrix_a_trans_16x16_noswz<16>(rt_reg, sR_alias, warp * 16, 0);

    float d_r0 = 0.0f;
    float d_r1 = 0.0f;
    if (q0_ok) {
        if constexpr (ALIGNED) {
            const int r = warp * 16 + gid;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c8 = tid + e * 4;
                const int c8_swz = c8 ^ (r & 7);
                const int4 dv = *reinterpret_cast<const int4*>(sdO_alias + r * DH + (c8_swz << 3));
                const int4 ov = __ldg(reinterpret_cast<const int4*>(
                    o_head + static_cast<size_t>(g_q0) * q_stride + (c8 << 3)));
                d_r0 += dot8_bf16_int4(ov, dv);
            }
        } else {
            d_r0 = row_dot_unaligned(
                o_head + static_cast<size_t>(g_q0) * q_stride,
                do_head + static_cast<size_t>(g_q0) * q_stride, DH, tid, 4);
        }
    }
    if (q1_ok) {
        if constexpr (ALIGNED) {
            const int r = warp * 16 + gid + 8;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int c8 = tid + e * 4;
                const int c8_swz = c8 ^ (r & 7);
                const int4 dv = *reinterpret_cast<const int4*>(sdO_alias + r * DH + (c8_swz << 3));
                const int4 ov = __ldg(reinterpret_cast<const int4*>(
                    o_head + static_cast<size_t>(g_q1) * q_stride + (c8 << 3)));
                d_r1 += dot8_bf16_int4(ov, dv);
            }
        } else {
            d_r1 = row_dot_unaligned(
                o_head + static_cast<size_t>(g_q1) * q_stride,
                do_head + static_cast<size_t>(g_q1) * q_stride, DH, tid, 4);
        }
    }
    d_r0 = reduce_sum_quad(d_r0);
    d_r1 = reduce_sum_quad(d_r1);
    __syncthreads();

    float lse_r0 = 0.0f;
    float lse_r1 = 0.0f;
    float gate_r0 = 0.0f;
    float gate_r1 = 0.0f;
    if (q0_ok) {
        const float l0_nat = __ldg(lse_head + g_q0);
        const float sk0 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q0) * H));
        lse_r0 = l0_nat * kLog2e;
        gate_r0 = fast_sigmoidf(l0_nat - sk0);
        if (tid == 0) {
            d_sink[sink_base + static_cast<size_t>(g_q0) * H] = __float2bfloat16_rn(-d_r0 * (1.0f - gate_r0));
            if (D_out != nullptr) D_out[(static_cast<size_t>(b) * H + h) * T + g_q0] = d_r0;
        }
    }
    if (q1_ok) {
        const float l1_nat = __ldg(lse_head + g_q1);
        const float sk1 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q1) * H));
        lse_r1 = l1_nat * kLog2e;
        gate_r1 = fast_sigmoidf(l1_nat - sk1);
        if (tid == 0) {
            d_sink[sink_base + static_cast<size_t>(g_q1) * H] = __float2bfloat16_rn(-d_r1 * (1.0f - gate_r1));
            if (D_out != nullptr) D_out[(static_cast<size_t>(b) * H + h) * T + g_q1] = d_r1;
        }
    }

    float dq_acc[NT_D8][4];
    #pragma unroll
    for (int d8 = 0; d8 < NT_D8; ++d8) {
        dq_acc[d8][0] = 0.0f; dq_acc[d8][1] = 0.0f;
        dq_acc[d8][2] = 0.0f; dq_acc[d8][3] = 0.0f;
    }
    float dr_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    const float scale = rsqrtf(static_cast<float>(DH));
    const float scale_log2 = scale * kLog2e;
    const int max_rel = rel_extent - 1;
    const int k_min = (window_size > 0 && q0 >= window_size) ? (q0 - window_size + 1) : 0;
    const int k_start = (k_min / BC) * BC;
    const int max_k = min(T, q0 + BR);
    const int num_k_tiles = (max_k > k_start) ? ((max_k - k_start + BC - 1) / BC) : 0;
    const int warp_k_min = (window_size > 0 && q_warp0 >= window_size) ? (q_warp0 - window_size + 1) : 0;
    const int warp_k_max = min(T - 1, q_warp0 + 15);
    const bool want_drp = (d_rel_proj_f32 != nullptr);

    float* drp_base = nullptr;
    if (want_drp) {
        if (n_drp_parts > 1) {
            const uint32_t cta_id = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
            const uint32_t np = static_cast<uint32_t>(n_drp_parts);
            const uint32_t part = ((np & (np - 1u)) == 0u) ? (cta_id & (np - 1u)) : (cta_id % np);
            drp_base = d_rel_proj_f32 + static_cast<size_t>(part) * static_cast<size_t>(16) * static_cast<size_t>(rel_extent);
        } else {
            drp_base = d_rel_proj_f32;
        }
    }
    const bool use_drp_v2 = want_drp &&
                            ((rel_extent & 1) == 0) &&
                            ((reinterpret_cast<uintptr_t>(drp_base) & 7u) == 0u);
    const unsigned max_d_direct = static_cast<unsigned>(
        (window_size > 0 && window_size < max_rel) ? window_size : max_rel);

    if (num_k_tiles > 0) {
        if (k_start + BC <= T) {
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[0][0][0], k_head, kv_stride, k_start, T);
            load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[0][0][0], v_head, kv_stride, k_start, T);
        } else {
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[0][0][0], k_head, kv_stride, k_start, T);
            load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[0][0][0], v_head, kv_stride, k_start, T);
        }
        cp_async_commit();
        /* Even-aligned distance base: d_base = q0 - (k_start + BC) is a multiple of 32. */
        load_rel_proj_tile<P_COLS, P_VALID>(&smem.sP[0][0], rel_proj, rel_extent, q0 - (k_start + BC));
        cp_async_wait<0>();
        __syncthreads();
    }

    const int4 zero_i4 = make_int4(0, 0, 0, 0);
    float* sBias_w = &smem.work[warp].sBias[0][0];
    __nv_bfloat16* sdS_w = &smem.work[warp].sdS[0][0];
    const __nv_bfloat16* sP_w = &smem.sP[0][warp * 16];
    float* drp_row0 = want_drp ? (drp_base + static_cast<size_t>(gid) * rel_extent) : nullptr;
    float* drp_row1 = want_drp ? (drp_row0 + static_cast<size_t>(8) * rel_extent) : nullptr;

    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int cur = kt_idx & 1;
        const int nxt = cur ^ 1;
        const int k0 = k_start + kt_idx * BC;
        const int d_base = q0 - (k0 + BC); /* Always a multiple of 32! */
        const bool has_nxt = (kt_idx + 1 < num_k_tiles);

        if (has_nxt) {
            const int k_nxt = k0 + BC;
            if (k_nxt + BC <= T) {
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sK[nxt][0][0], k_head, kv_stride, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, true, ALIGNED>(&smem.sV[nxt][0][0], v_head, kv_stride, k_nxt, T);
            } else {
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sK[nxt][0][0], k_head, kv_stride, k_nxt, T);
                load_tile_swz<BC, DH, THREADS, false, ALIGNED>(&smem.sV[nxt][0][0], v_head, kv_stride, k_nxt, T);
            }
            cp_async_commit();
        }

        const bool warp_active = warp_has_q && (k0 <= warp_k_max) && ((k0 + BC) > warp_k_min);
        if (warp_active) {
            compute_warp_rpb_bias<P_COLS, 48, BIAS_STRIDE>(sBias_w, r_reg, sP_w);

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

            const bool full_tile = (q_warp0 + 15 < T) &&
                                   (k0 + BC <= q_warp0 + 1) &&
                                   (window_size <= 0 || (q_warp0 + 15 - k0) < window_size);
            if (full_tile) {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int kl0 = n8 * 8 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const float r00 = smem.work[warp].sBias[ql0][32 + ql0 - kl0] * kLog2e;
                    const float r01 = smem.work[warp].sBias[ql0][32 + ql0 - kl1] * kLog2e;
                    const float r10 = smem.work[warp].sBias[ql1][32 + ql1 - kl0] * kLog2e;
                    const float r11 = smem.work[warp].sBias[ql1][32 + ql1 - kl1] * kLog2e;
                    s_acc[n8][0] = (fast_exp2f(fmaf(s_acc[n8][0], scale_log2, r00 - lse_r0)) * gate_r0) * (dp_acc[n8][0] - d_r0);
                    s_acc[n8][1] = (fast_exp2f(fmaf(s_acc[n8][1], scale_log2, r01 - lse_r0)) * gate_r0) * (dp_acc[n8][1] - d_r0);
                    s_acc[n8][2] = (fast_exp2f(fmaf(s_acc[n8][2], scale_log2, r10 - lse_r1)) * gate_r1) * (dp_acc[n8][2] - d_r1);
                    s_acc[n8][3] = (fast_exp2f(fmaf(s_acc[n8][3], scale_log2, r11 - lse_r1)) * gate_r1) * (dp_acc[n8][3] - d_r1);
                }
            } else {
                #pragma unroll
                for (int n8 = 0; n8 < NT_C8; ++n8) {
                    const int kl0 = n8 * 8 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const int gk0 = k0 + kl0;
                    const int gk1 = k0 + kl1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    const int d00 = g_q0 - gk0;
                    const int d01 = g_q0 - gk1;
                    const int d10 = g_q1 - gk0;
                    const int d11 = g_q1 - gk1;
                    const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
                    const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
                    const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
                    const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
                    s_acc[n8][0] = v00
                        ? (fast_exp2f(fmaf(s_acc[n8][0], scale_log2, smem.work[warp].sBias[ql0][32 + ql0 - kl0] * kLog2e - lse_r0)) * gate_r0) * (dp_acc[n8][0] - d_r0)
                        : 0.0f;
                    s_acc[n8][1] = v01
                        ? (fast_exp2f(fmaf(s_acc[n8][1], scale_log2, smem.work[warp].sBias[ql0][32 + ql0 - kl1] * kLog2e - lse_r0)) * gate_r0) * (dp_acc[n8][1] - d_r0)
                        : 0.0f;
                    s_acc[n8][2] = v10
                        ? (fast_exp2f(fmaf(s_acc[n8][2], scale_log2, smem.work[warp].sBias[ql1][32 + ql1 - kl0] * kLog2e - lse_r1)) * gate_r1) * (dp_acc[n8][2] - d_r1)
                        : 0.0f;
                    s_acc[n8][3] = v11
                        ? (fast_exp2f(fmaf(s_acc[n8][3], scale_log2, smem.work[warp].sBias[ql1][32 + ql1 - kl1] * kLog2e - lse_r1)) * gate_r1) * (dp_acc[n8][3] - d_r1)
                        : 0.0f;
                }
            }

            uint32_t a_ds[NT_C16][4];
            pack_f32_16x16_to_a(a_ds[0], s_acc[0], s_acc[1]);
            pack_f32_16x16_to_a(a_ds[1], s_acc[2], s_acc[3]);

            #pragma unroll
            for (int n16 = 0; n16 < NT_C16; ++n16) {
                #pragma unroll
                for (int dt = 0; dt < NT_D; ++dt) {
                    uint32_t b0[2], b1[2];
                    ldmatrix_b_trans_16x16_swz<DH>(b0, b1, sK_cur, n16 * 16, dt * 2);
                    mma_m16n8k16_bf16(dq_acc[dt * 2 + 0], a_ds[n16], b0);
                    mma_m16n8k16_bf16(dq_acc[dt * 2 + 1], a_ds[n16], b1);
                }
            }

            /* Warp-private WarpWork[warp]: zero CTA barrier needed before aliasing sdS! */
            __syncwarp();
            int4* sdS_i4 = reinterpret_cast<int4*>(sdS_w);
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                sdS_i4[lane + i * 32] = zero_i4;
            }
            __syncwarp();

            uint16_t* sdS_u16 = reinterpret_cast<uint16_t*>(sdS_w);
            #pragma unroll
            for (int n16 = 0; n16 < NT_C16; ++n16) {
                const int kl0 = n16 * 16 + tid * 2;
                const int kl1 = kl0 + 1;
                const int kl2 = kl0 + 8;
                const int kl3 = kl2 + 1;
                sdS_u16[ql0 * 48 + (32 + ql0 - kl0)] = static_cast<uint16_t>(a_ds[n16][0] & 0xffffu);
                sdS_u16[ql0 * 48 + (32 + ql0 - kl1)] = static_cast<uint16_t>(a_ds[n16][0] >> 16);
                sdS_u16[ql1 * 48 + (32 + ql1 - kl0)] = static_cast<uint16_t>(a_ds[n16][1] & 0xffffu);
                sdS_u16[ql1 * 48 + (32 + ql1 - kl1)] = static_cast<uint16_t>(a_ds[n16][1] >> 16);
                sdS_u16[ql0 * 48 + (32 + ql0 - kl2)] = static_cast<uint16_t>(a_ds[n16][2] & 0xffffu);
                sdS_u16[ql0 * 48 + (32 + ql0 - kl3)] = static_cast<uint16_t>(a_ds[n16][2] >> 16);
                sdS_u16[ql1 * 48 + (32 + ql1 - kl2)] = static_cast<uint16_t>(a_ds[n16][3] & 0xffffu);
                sdS_u16[ql1 * 48 + (32 + ql1 - kl3)] = static_cast<uint16_t>(a_ds[n16][3] >> 16);
            }
            __syncwarp();

            /* d_r[16, 16] += sdS_diag[16, 48] @ sP_warp[16, 48]^T (LAST read of sP!) */
            #pragma unroll
            for (int k16 = 0; k16 < 3; ++k16) {
                uint32_t a_dr[4], pb0[2], pb1[2];
                ldmatrix_a_16x16_noswz<48>(a_dr, sdS_w, 0, k16 * 2);
                ldmatrix_b_nt_16x16_noswz<P_COLS>(pb0, pb1, sP_w, 0, k16 * 2);
                mma_m16n8k16_bf16(dr_acc[0], a_dr, pb0);
                mma_m16n8k16_bf16(dr_acc[1], a_dr, pb1);
            }
        }

        /* Overlap next-tile sP load with run_drp_n16 REDG emission (run_drp_n16 does not read sP). */
        if (has_nxt) {
            __syncthreads();
            load_rel_proj_tile<P_COLS, P_VALID>(&smem.sP[0][0], rel_proj, rel_extent, d_base - BC);
        }

        if (warp_active && want_drp) {
            /* d_rel_proj_tile[16, 48] = R_w^T[16, 16] @ sdS_diag[16, 48] (Tensor Core!)
             * Even-aligned d_base allows native single-instruction REDG.E.ADD.F32x2
             * for all interior pairs (2x fewer global L2 atomic instructions). */
            const int c0 = gid;
            const int c1 = gid + 8;
            const int d_warp_base = d_base + warp * 16;
            const bool interior_v2 = use_drp_v2 &&
                                     (d_warp_base >= 0) &&
                                     (d_warp_base + 47 < static_cast<int>(max_d_direct));

            auto emit_drp = [&](float* row_ptr, int c, int d_val, float v) {
                if (v != 0.0f) {
                    if (static_cast<unsigned>(d_val) < max_d_direct) {
                        red_global_add_f32(row_ptr + d_val, v);
                    } else if (d_val >= max_rel && (window_size <= 0 || d_val < window_size)) {
                        atomicAdd(&smem.sdRP_tail[c], v);
                    }
                }
            };
            auto run_drp_n16 = [&](int n16) {
                uint32_t dsb0[2], dsb1[2];
                float drp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float drp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                ldmatrix_b_trans_16x16_noswz<48>(dsb0, dsb1, sdS_w, 0, n16 * 2);
                mma_m16n8k16_bf16(drp0, rt_reg, dsb0);
                mma_m16n8k16_bf16(drp1, rt_reg, dsb1);

                const int d0 = d_warp_base + n16 * 16 + tid * 2;
                const int d1 = d0 + 8;
                if (interior_v2) {
                    if (drp0[0] != 0.0f || drp0[1] != 0.0f) red_global_add_f32x2(drp_row0 + d0, drp0[0], drp0[1]);
                    if (drp0[2] != 0.0f || drp0[3] != 0.0f) red_global_add_f32x2(drp_row1 + d0, drp0[2], drp0[3]);
                    if (drp1[0] != 0.0f || drp1[1] != 0.0f) red_global_add_f32x2(drp_row0 + d1, drp1[0], drp1[1]);
                    if (drp1[2] != 0.0f || drp1[3] != 0.0f) red_global_add_f32x2(drp_row1 + d1, drp1[2], drp1[3]);
                } else {
                    emit_drp(drp_row0, c0, d0, drp0[0]);
                    emit_drp(drp_row0, c0, d0 + 1, drp0[1]);
                    emit_drp(drp_row1, c1, d0, drp0[2]);
                    emit_drp(drp_row1, c1, d0 + 1, drp0[3]);
                    emit_drp(drp_row0, c0, d1, drp1[0]);
                    emit_drp(drp_row0, c0, d1 + 1, drp1[1]);
                    emit_drp(drp_row1, c1, d1, drp1[2]);
                    emit_drp(drp_row1, c1, d1 + 1, drp1[3]);
                }
            };
            if constexpr (ALIGNED) {
                #pragma unroll
                for (int n16 = 0; n16 < 3; ++n16) run_drp_n16(n16);
            } else {
                #pragma unroll 1
                for (int n16 = 0; n16 < 3; ++n16) run_drp_n16(n16);
            }
        }

        if (has_nxt) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (want_drp) {
        __syncthreads();
        if (threadIdx.x < 16) {
            const float tv = smem.sdRP_tail[threadIdx.x];
            if (tv != 0.0f) {
                red_global_add_f32(drp_base + static_cast<size_t>(threadIdx.x) * rel_extent + max_rel, tv);
            }
        }
    }

    if (warp_has_q) {
        if (q0_ok) {
            __nv_bfloat16* row_ptr = dQ + (static_cast<size_t>(b) * T + g_q0) * q_stride + h * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    dq_acc[d8][0] * scale, dq_acc[d8][1] * scale);
            }
            __nv_bfloat16* dr_ptr = d_r_out + (static_cast<size_t>(b) * T + g_q0) * r_stride + h * 16;
            store_bf16_pair<ALIGNED>(dr_ptr + tid * 2, dr_acc[0][0], dr_acc[0][1]);
            store_bf16_pair<ALIGNED>(dr_ptr + 8 + tid * 2, dr_acc[1][0], dr_acc[1][1]);
        }
        if (q1_ok) {
            __nv_bfloat16* row_ptr = dQ + (static_cast<size_t>(b) * T + g_q1) * q_stride + h * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(row_ptr + d8 * 8 + tid * 2,
                    dq_acc[d8][2] * scale, dq_acc[d8][3] * scale);
            }
            __nv_bfloat16* dr_ptr = d_r_out + (static_cast<size_t>(b) * T + g_q1) * r_stride + h * 16;
            store_bf16_pair<ALIGNED>(dr_ptr + tid * 2, dr_acc[0][2], dr_acc[0][3]);
            store_bf16_pair<ALIGNED>(dr_ptr + 8 + tid * 2, dr_acc[1][2], dr_acc[1][3]);
        }
    }
}

/* ===========================================================================
 * 1g. Zero-HBM Fused r @ rel_proj Backward Pass 2 (FAST, scratch_D_f32 != NULL):
 *     BK=64, BQ=16, half-register K/V, double-buffered sQ/sdO/sR/sP +
 *     preloaded sLSE/sGate/sD (1 CTA barrier per iter, 32x fewer sigmoids),
 *     bank-conflict-free sBias[4][16][35] -> 48256 B <= 48 KB!
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_rpb_attn_bwd_dkdv_128_fast_fused_rel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const float* __restrict__ D_buf,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
) {
    constexpr int DH = 128;
    constexpr int HALF = 64;
    constexpr int THREADS = 128;
    constexpr int BK = 64;
    constexpr int BQ = 16;
    constexpr int NT_HD = 4;
    constexpr int NT_D = 8;
    constexpr int NT_D8 = 16;
    constexpr int P_COLS = 80;
    constexpr int P_VALID = 80;
    constexpr int BIAS_STRIDE = 35;

    struct __align__(16) SmemBwdDKDVFused {
        __nv_bfloat16 sK_hi[BK][HALF];     /* 8192 B */
        __nv_bfloat16 sV_hi[BK][HALF];     /* 8192 B */
        __nv_bfloat16 sQ[2][BQ][DH];       /* 8192 B (aliases prologue sK_lo[64][64]) */
        __nv_bfloat16 sdO[2][BQ][DH];      /* 8192 B (aliases prologue sV_lo[64][64]) */
        __nv_bfloat16 sR[2][BQ][16];       /* 1024 B */
        __nv_bfloat16 sP[2][16][P_COLS];   /* 5120 B (double-buffered -> 1 barrier/iter!) */
        float sBias[4][16][BIAS_STRIDE];   /* 8960 B */
        float sLSE[2][BQ];                 /*  128 B */
        float sGate[2][BQ];                /*  128 B */
        float sD[2][BQ];                   /*  128 B */
    };
    __shared__ SmemBwdDKDVFused smem;
    static_assert(sizeof(SmemBwdDKDVFused) <= 49152, "RPB bwd_dkdv_fast_fused_rel static smem must be <= 48 KB");
    static_assert(sizeof(smem.sQ) >= static_cast<size_t>(BK) * HALF * sizeof(__nv_bfloat16),
                  "sQ[2] must hold prologue sK_lo[BK][64]");
    static_assert(sizeof(smem.sdO) >= static_cast<size_t>(BK) * HALF * sizeof(__nv_bfloat16),
                  "sdO[2] must hold prologue sV_lo[BK][64]");

    const int gqa_ratio = H / Hkv;
    const int hkv = static_cast<int>(blockIdx.x);
    const int h_base = hkv * gqa_ratio;
    const int k_tile = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int k0 = k_tile * BK;
    const int k_warp0 = k0 + warp * 16;

    __nv_bfloat16* sK_lo_alias = &smem.sQ[0][0][0];
    __nv_bfloat16* sV_lo_alias = &smem.sdO[0][0][0];
    {
        const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
        const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
        const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
        if (k0 + BK <= T) {
            load_tile_128_split_swz<BK, THREADS, true, ALIGNED>(sK_lo_alias, &smem.sK_hi[0][0], k_head, kv_stride, k0, T);
            load_tile_128_split_swz<BK, THREADS, true, ALIGNED>(sV_lo_alias, &smem.sV_hi[0][0], v_head, kv_stride, k0, T);
        } else {
            load_tile_128_split_swz<BK, THREADS, false, ALIGNED>(sK_lo_alias, &smem.sK_hi[0][0], k_head, kv_stride, k0, T);
            load_tile_128_split_swz<BK, THREADS, false, ALIGNED>(sV_lo_alias, &smem.sV_hi[0][0], v_head, kv_stride, k0, T);
        }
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

    const int64_t q_max_64 = (window_size > 0)
        ? (static_cast<int64_t>(k0) + BK + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T);
    const int q_max = (q_max_64 < static_cast<int64_t>(T)) ? static_cast<int>(q_max_64) : T;
    const int num_q_tiles = (q_max > k0) ? ((q_max - k0 + BQ - 1) / BQ) : 0;
    const int total_iters = gqa_ratio * num_q_tiles;

    int pf_gh = 0;
    int pf_q0 = k0;
    auto preload_q_scalars = [&](int stage, int h_id, int q0_val) {
        if (threadIdx.x < BQ) {
            const int gq = q0_val + static_cast<int>(threadIdx.x);
            if (gq < T) {
                const float l_nat = __ldg(lse_buf + (static_cast<size_t>(b) * H + h_id) * T + gq);
                const float sk = __bfloat162float(__ldg(sink + (static_cast<size_t>(b) * T + gq) * H + h_id));
                smem.sLSE[stage][threadIdx.x] = l_nat * kLog2e;
                smem.sGate[stage][threadIdx.x] = fast_sigmoidf(l_nat - sk);
                smem.sD[stage][threadIdx.x] = __ldg(D_buf + (static_cast<size_t>(b) * H + h_id) * T + gq);
            } else {
                smem.sLSE[stage][threadIdx.x] = 0.0f;
                smem.sGate[stage][threadIdx.x] = 0.0f;
                smem.sD[stage][threadIdx.x] = 0.0f;
            }
        }
    };
    auto issue_prefetch = [&](int stage) {
        const size_t q_stride = static_cast<size_t>(H) * DH;
        const size_t r_stride = static_cast<size_t>(H) * 16;
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
        const __nv_bfloat16* do_head = dO + (static_cast<size_t>(b) * T * H + h) * DH;
        const __nv_bfloat16* r_head = r_in + (static_cast<size_t>(b) * T * H + h) * 16;
        if (pf_q0 + BQ <= T) {
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sQ[stage][0][0], q_head, q_stride, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sdO[stage][0][0], do_head, q_stride, pf_q0, T);
            load_r_tile_noswz<BQ, THREADS, true, ALIGNED>(&smem.sR[stage][0][0], r_head, r_stride, pf_q0, T);
        } else {
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sQ[stage][0][0], q_head, q_stride, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sdO[stage][0][0], do_head, q_stride, pf_q0, T);
            load_r_tile_noswz<BQ, THREADS, false, ALIGNED>(&smem.sR[stage][0][0], r_head, r_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= q_max) {
            pf_q0 = k0;
            ++pf_gh;
        }
    };

    if (total_iters > 0) {
        issue_prefetch(0);
        load_rel_proj_tile<P_COLS, P_VALID>(&smem.sP[0][0][0], rel_proj, rel_extent, k0 - (k0 + BK - 1));
        preload_q_scalars(0, h_base, k0);
        cp_async_wait<0>();
        __syncthreads();
    }

    const int64_t w_qmax_64 = (window_size > 0)
        ? (static_cast<int64_t>(k_warp0) + 15 + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T - 1);
    const int warp_q_max = (w_qmax_64 < static_cast<int64_t>(T - 1)) ? static_cast<int>(w_qmax_64) : (T - 1);
    const int kr0 = gid;
    const int kr1 = gid + 8;

    int cur_q0 = k0;
    for (int iter = 0; iter < total_iters; ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (iter + 1 < total_iters);
        const int nxt_q0_val = pf_q0;
        const int nxt_h_val = h_base + pf_gh;

        if (has_nxt) {
            issue_prefetch(nxt);
        }

        const int q0 = cur_q0;
        const bool warp_active = (k_warp0 < T && q0 + BQ > k_warp0 && q0 <= warp_q_max);
        if (warp_active) {
            uint32_t r_reg[4];
            ldmatrix_a_16x16_noswz<16>(r_reg, &smem.sR[cur][0][0], 0, 0);
            compute_warp_rpb_bias<P_COLS, 32, BIAS_STRIDE>(&smem.sBias[warp][0][0], r_reg, &smem.sP[cur][0][(3 - warp) * 16]);
        }
        /* Double-buffered sP/sLSE/sGate/sD: zero mid-loop barrier, fully overlapped with MMAs! */
        if (has_nxt) {
            load_rel_proj_tile<P_COLS, P_VALID>(&smem.sP[nxt][0][0], rel_proj, rel_extent, nxt_q0_val - (k0 + BK - 1));
            preload_q_scalars(nxt, nxt_h_val, nxt_q0_val);
        }

        if (warp_active) {
            const __nv_bfloat16* sQ_cur = &smem.sQ[cur][0][0];
            const __nv_bfloat16* sdO_cur = &smem.sdO[cur][0][0];
            const bool full_tile = (k_warp0 + 15 < T) &&
                                   (q0 >= k_warp0 + 15) &&
                                   (q0 + BQ <= T) &&
                                   (window_size <= 0 || (q0 + BQ - 1 - k_warp0) < window_size);

            float s_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float dp_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

            #pragma unroll
            for (int kt = 0; kt < NT_HD; ++kt) {
                uint32_t qb0[2], qb1[2];
                ldmatrix_b_nt_16x16_swz<DH>(qb0, qb1, sQ_cur, 0, kt * 2);
                mma_m16n8k16_bf16(s_t[0], k_lo[kt], qb0);
                mma_m16n8k16_bf16(s_t[1], k_lo[kt], qb1);
            }
            #pragma unroll
            for (int kt = 0; kt < NT_HD; ++kt) {
                uint32_t ka[4], qb0[2], qb1[2];
                ldmatrix_a_16x16_swz<HALF>(ka, &smem.sK_hi[0][0], warp * 16, kt * 2);
                ldmatrix_b_nt_16x16_swz<DH>(qb0, qb1, sQ_cur, 0, 8 + kt * 2);
                mma_m16n8k16_bf16(s_t[0], ka, qb0);
                mma_m16n8k16_bf16(s_t[1], ka, qb1);
            }
            #pragma unroll
            for (int kt = 0; kt < NT_HD; ++kt) {
                uint32_t dob0[2], dob1[2];
                ldmatrix_b_nt_16x16_swz<DH>(dob0, dob1, sdO_cur, 0, kt * 2);
                mma_m16n8k16_bf16(dp_t[0], v_lo[kt], dob0);
                mma_m16n8k16_bf16(dp_t[1], v_lo[kt], dob1);
            }
            #pragma unroll
            for (int kt = 0; kt < NT_HD; ++kt) {
                uint32_t va[4], dob0[2], dob1[2];
                ldmatrix_a_16x16_swz<HALF>(va, &smem.sV_hi[0][0], warp * 16, kt * 2);
                ldmatrix_b_nt_16x16_swz<DH>(dob0, dob1, sdO_cur, 0, 8 + kt * 2);
                mma_m16n8k16_bf16(dp_t[0], va, dob0);
                mma_m16n8k16_bf16(dp_t[1], va, dob1);
            }

            uint32_t a_p[4];
            uint32_t a_ds[4];
            {
                const int qr0 = tid * 2;
                const int qr1 = qr0 + 1;
                const int qr2 = qr0 + 8;
                const int qr3 = qr2 + 1;
                const float l0 = smem.sLSE[cur][qr0], l1 = smem.sLSE[cur][qr1];
                const float g0 = smem.sGate[cur][qr0], g1 = smem.sGate[cur][qr1];
                const float d0 = smem.sD[cur][qr0], d1 = smem.sD[cur][qr1];
                const float l2 = smem.sLSE[cur][qr2], l3 = smem.sLSE[cur][qr3];
                const float g2 = smem.sGate[cur][qr2], g3 = smem.sGate[cur][qr3];
                const float d2 = smem.sD[cur][qr2], d3 = smem.sD[cur][qr3];

                if (full_tile) {
                    const float rb00 = smem.sBias[warp][qr0][15 + qr0 - kr0] * kLog2e;
                    const float rb01 = smem.sBias[warp][qr1][15 + qr1 - kr0] * kLog2e;
                    const float pg00 = fast_exp2f(fmaf(s_t[0][0], kAttnScaleLog2, rb00 - l0)) * g0;
                    const float pg01 = fast_exp2f(fmaf(s_t[0][1], kAttnScaleLog2, rb01 - l1)) * g1;
                    a_p[0] = pack_bf16x2(pg00, pg01);
                    a_ds[0] = pack_bf16x2(pg00 * (dp_t[0][0] - d0), pg01 * (dp_t[0][1] - d1));
                    const float rb02 = smem.sBias[warp][qr0][15 + qr0 - kr1] * kLog2e;
                    const float rb03 = smem.sBias[warp][qr1][15 + qr1 - kr1] * kLog2e;
                    const float pg02 = fast_exp2f(fmaf(s_t[0][2], kAttnScaleLog2, rb02 - l0)) * g0;
                    const float pg03 = fast_exp2f(fmaf(s_t[0][3], kAttnScaleLog2, rb03 - l1)) * g1;
                    a_p[1] = pack_bf16x2(pg02, pg03);
                    a_ds[1] = pack_bf16x2(pg02 * (dp_t[0][2] - d0), pg03 * (dp_t[0][3] - d1));

                    const float rb10 = smem.sBias[warp][qr2][15 + qr2 - kr0] * kLog2e;
                    const float rb11 = smem.sBias[warp][qr3][15 + qr3 - kr0] * kLog2e;
                    const float pg10 = fast_exp2f(fmaf(s_t[1][0], kAttnScaleLog2, rb10 - l2)) * g2;
                    const float pg11 = fast_exp2f(fmaf(s_t[1][1], kAttnScaleLog2, rb11 - l3)) * g3;
                    a_p[2] = pack_bf16x2(pg10, pg11);
                    a_ds[2] = pack_bf16x2(pg10 * (dp_t[1][0] - d2), pg11 * (dp_t[1][1] - d3));
                    const float rb12 = smem.sBias[warp][qr2][15 + qr2 - kr1] * kLog2e;
                    const float rb13 = smem.sBias[warp][qr3][15 + qr3 - kr1] * kLog2e;
                    const float pg12 = fast_exp2f(fmaf(s_t[1][2], kAttnScaleLog2, rb12 - l2)) * g2;
                    const float pg13 = fast_exp2f(fmaf(s_t[1][3], kAttnScaleLog2, rb13 - l3)) * g3;
                    a_p[3] = pack_bf16x2(pg12, pg13);
                    a_ds[3] = pack_bf16x2(pg12 * (dp_t[1][2] - d2), pg13 * (dp_t[1][3] - d3));
                } else {
                    const int g_k0 = k_warp0 + kr0;
                    const int g_k1 = k_warp0 + kr1;
                    const int gq0 = q0 + qr0, gq1 = q0 + qr1, gq2 = q0 + qr2, gq3 = q0 + qr3;
                    const bool k0_ok = (g_k0 < T), k1_ok = (g_k1 < T);
                    const bool q0_ok = (gq0 < T), q1_ok = (gq1 < T), q2_ok = (gq2 < T), q3_ok = (gq3 < T);
                    auto pack_pair = [&](uint32_t& ap_o, uint32_t& ads_o,
                                         float s0, float s1, float dp0, float dp1,
                                         int qa, int qb, int ka, int gqa, int gqb, int gka,
                                         bool ka_ok, bool qa_ok, bool qb_ok,
                                         float la, float lb, float ga, float gb, float da, float db) {
                        float pg0 = 0.0f, ds0 = 0.0f;
                        const int dist0 = gqa - gka;
                        if (ka_ok && qa_ok && dist0 >= 0 && (window_size <= 0 || dist0 < window_size)) {
                            const float r0 = smem.sBias[warp][qa][15 + qa - ka] * kLog2e;
                            pg0 = fast_exp2f(fmaf(s0, kAttnScaleLog2, r0 - la)) * ga;
                            ds0 = pg0 * (dp0 - da);
                        }
                        float pg1 = 0.0f, ds1 = 0.0f;
                        const int dist1 = gqb - gka;
                        if (ka_ok && qb_ok && dist1 >= 0 && (window_size <= 0 || dist1 < window_size)) {
                            const float r1 = smem.sBias[warp][qb][15 + qb - ka] * kLog2e;
                            pg1 = fast_exp2f(fmaf(s1, kAttnScaleLog2, r1 - lb)) * gb;
                            ds1 = pg1 * (dp1 - db);
                        }
                        ap_o = pack_bf16x2(pg0, pg1);
                        ads_o = pack_bf16x2(ds0, ds1);
                    };
                    pack_pair(a_p[0], a_ds[0], s_t[0][0], s_t[0][1], dp_t[0][0], dp_t[0][1],
                              qr0, qr1, kr0, gq0, gq1, g_k0, k0_ok, q0_ok, q1_ok, l0, l1, g0, g1, d0, d1);
                    pack_pair(a_p[1], a_ds[1], s_t[0][2], s_t[0][3], dp_t[0][2], dp_t[0][3],
                              qr0, qr1, kr1, gq0, gq1, g_k1, k1_ok, q0_ok, q1_ok, l0, l1, g0, g1, d0, d1);
                    pack_pair(a_p[2], a_ds[2], s_t[1][0], s_t[1][1], dp_t[1][0], dp_t[1][1],
                              qr2, qr3, kr0, gq2, gq3, g_k0, k0_ok, q2_ok, q3_ok, l2, l3, g2, g3, d2, d3);
                    pack_pair(a_p[3], a_ds[3], s_t[1][2], s_t[1][3], dp_t[1][2], dp_t[1][3],
                              qr2, qr3, kr1, gq2, gq3, g_k1, k1_ok, q2_ok, q3_ok, l2, l3, g2, g3, d2, d3);
                }
            }

            #pragma unroll
            for (int dt = 0; dt < NT_D; ++dt) {
                uint32_t dob0[2], dob1[2];
                ldmatrix_b_trans_16x16_swz<DH>(dob0, dob1, sdO_cur, 0, dt * 2);
                mma_m16n8k16_bf16(dv_acc[dt * 2 + 0], a_p, dob0);
                mma_m16n8k16_bf16(dv_acc[dt * 2 + 1], a_p, dob1);
            }
            #pragma unroll
            for (int dt = 0; dt < NT_D; ++dt) {
                uint32_t qb0[2], qb1[2];
                ldmatrix_b_trans_16x16_swz<DH>(qb0, qb1, sQ_cur, 0, dt * 2);
                mma_m16n8k16_bf16(dk_acc[dt * 2 + 0], a_ds, qb0);
                mma_m16n8k16_bf16(dk_acc[dt * 2 + 1], a_ds, qb1);
            }
        }

        if (has_nxt) {
            cp_async_wait<0>();
            __syncthreads();
        }
        cur_q0 = nxt_q0_val;
    }

    if (k_warp0 < T) {
        const int g_k0 = k_warp0 + kr0;
        const int g_k1 = k_warp0 + kr1;
        const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                    dk_acc[d8][0] * kAttnScale128, dk_acc[d8][1] * kAttnScale128);
                store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                    dv_acc[d8][0], dv_acc[d8][1]);
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH;
            #pragma unroll
            for (int d8 = 0; d8 < NT_D8; ++d8) {
                store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                    dk_acc[d8][2] * kAttnScale128, dk_acc[d8][3] * kAttnScale128);
                store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                    dv_acc[d8][2], dv_acc[d8][3]);
            }
        }
    }
}

/* ===========================================================================
 * 1h. Zero-HBM Fused r @ rel_proj Backward Pass 2 (FALLBACK, scratch_D_f32 == NULL):
 *     BK=32, BQ=16, 2x2 warp split, computes sD/sLSE/sGate on the fly (~32 KB <= 48 KB)
 * =========================================================================== */
template <bool ALIGNED>
__global__ void __launch_bounds__(128, ALIGNED ? 2 : 1) k_rpb_attn_bwd_dkdv_128_fallback_fused_rel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ O,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
) {
    constexpr int DH = 128;
    constexpr int HALF_D = 64;
    constexpr int THREADS = 128;
    constexpr int BK = 32;
    constexpr int BQ = 16;
    constexpr int NT_HD = HALF_D / 16;
    constexpr int NT_HD8 = HALF_D / 8;
    constexpr int P_COLS = 64;
    constexpr int P_VALID = 48;
    constexpr int BIAS_STRIDE = 35;

    struct __align__(16) SmemBwdDKDVFusedFB {
        __nv_bfloat16 sQ[2][BQ][DH];      /* 8192 B (aliases prologue sK[32][128]) */
        __nv_bfloat16 sdO[2][BQ][DH];     /* 8192 B (aliases prologue sV[32][128]) */
        __nv_bfloat16 sR[2][BQ][16];      /* 1024 B */
        __nv_bfloat16 sP[16][P_COLS];     /* 2048 B */
        float sPart[2][2][2][16][16];     /* 8192 B */
        float sBias[2][16][BIAS_STRIDE];  /* 4480 B */
        float sD[2][BQ];                  /*  128 B */
        float sLSE[2][BQ];                /*  128 B */
        float sGate[2][BQ];               /*  128 B */
    };
    __shared__ SmemBwdDKDVFusedFB smem;
    static_assert(sizeof(SmemBwdDKDVFusedFB) <= 49152, "RPB bwd_dkdv_fb_fused static smem must be <= 48 KB");
    static_assert(sizeof(smem.sQ) >= static_cast<size_t>(BK) * DH * sizeof(__nv_bfloat16),
                  "sQ[2] must hold prologue sK[BK][DH]");
    static_assert(sizeof(smem.sdO) >= static_cast<size_t>(BK) * DH * sizeof(__nv_bfloat16),
                  "sdO[2] must hold prologue sV[BK][DH]");

    const int gqa_ratio = H / Hkv;
    const int hkv = static_cast<int>(blockIdx.x);
    const int h_base = hkv * gqa_ratio;
    const int k_tile = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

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

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t r_stride = static_cast<size_t>(H) * 16;

    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;

    __nv_bfloat16* sK_alias = &smem.sQ[0][0][0];
    __nv_bfloat16* sV_alias = &smem.sdO[0][0][0];
    if (k0 + BK <= T) {
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(sK_alias, k_head, kv_stride, k0, T);
        load_tile_swz<BK, DH, THREADS, true, ALIGNED>(sV_alias, v_head, kv_stride, k0, T);
    } else {
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(sK_alias, k_head, kv_stride, k0, T);
        load_tile_swz<BK, DH, THREADS, false, ALIGNED>(sV_alias, v_head, kv_stride, k0, T);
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

    const float scale = rsqrtf(static_cast<float>(DH));
    const float scale_log2 = scale * kLog2e;
    const int64_t q_max_64 = (window_size > 0)
        ? (static_cast<int64_t>(k0) + BK + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T);
    const int q_max = (q_max_64 < static_cast<int64_t>(T)) ? static_cast<int>(q_max_64) : T;
    const int num_q_tiles = (q_max > k0) ? ((q_max - k0 + BQ - 1) / BQ) : 0;
    const int total_iters = gqa_ratio * num_q_tiles;
    const bool warp_has_k = (k_warp0 < T);
    const bool warp_full_k = (k_warp0 + 15 < T);
    const int64_t w_qmax_64 = (window_size > 0)
        ? (static_cast<int64_t>(k_warp0) + 15 + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T - 1);
    const int warp_q_max = (w_qmax_64 < static_cast<int64_t>(T - 1)) ? static_cast<int>(w_qmax_64) : (T - 1);

    int pf_gh = 0;
    int pf_q0 = k0;
    auto issue_prefetch = [&](int stage) {
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
        const __nv_bfloat16* do_head = dO + (static_cast<size_t>(b) * T * H + h) * DH;
        const __nv_bfloat16* r_head = r_in + (static_cast<size_t>(b) * T * H + h) * 16;
        if (pf_q0 + BQ <= T) {
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sQ[stage][0][0], q_head, q_stride, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, true, ALIGNED>(&smem.sdO[stage][0][0], do_head, q_stride, pf_q0, T);
            load_r_tile_noswz<BQ, THREADS, true, ALIGNED>(&smem.sR[stage][0][0], r_head, r_stride, pf_q0, T);
        } else {
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sQ[stage][0][0], q_head, q_stride, pf_q0, T);
            load_tile_swz<BQ, DH, THREADS, false, ALIGNED>(&smem.sdO[stage][0][0], do_head, q_stride, pf_q0, T);
            load_r_tile_noswz<BQ, THREADS, false, ALIGNED>(&smem.sR[stage][0][0], r_head, r_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= q_max) {
            pf_q0 = k0;
            ++pf_gh;
        }
    };

    int cur_gh = 0;
    int cur_q0 = k0;
    if (total_iters > 0) {
        issue_prefetch(0);
        load_rel_proj_tile<P_COLS, P_VALID>(&smem.sP[0][0], rel_proj, rel_extent, k0 - (k0 + BK - 1));
        cp_async_wait<0>();
        __syncthreads();
        if (total_iters > 1) {
            issue_prefetch(1);
        }
        const int h0 = h_base + cur_gh;
        compute_sD_sLSE_sGate<BQ, DH, THREADS, ALIGNED>(
            &smem.sD[0][0], &smem.sLSE[0][0], &smem.sGate[0][0],
            &smem.sdO[0][0][0],
            O + (static_cast<size_t>(b) * T * H + h0) * DH,
            dO + (static_cast<size_t>(b) * T * H + h0) * DH,
            lse_buf + (static_cast<size_t>(b) * H + h0) * T,
            sink + static_cast<size_t>(b) * T * H + h0,
            q_stride, static_cast<size_t>(H), cur_q0, T
        );
        __syncthreads();
    }

    const __nv_bfloat16* sP_w = &smem.sP[0][(1 - warp_k) * 16];
    const int kr0 = gid;
    const int kr1 = gid + 8;

    for (int iter = 0; iter < total_iters; ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        const int q0 = cur_q0;

        int nxt_gh = cur_gh;
        int nxt_q0 = cur_q0 + BQ;
        if (nxt_q0 >= q_max) {
            nxt_q0 = k0;
            ++nxt_gh;
        }

        const __nv_bfloat16* sQ_cur = &smem.sQ[cur][0][0];
        const __nv_bfloat16* sdO_cur = &smem.sdO[cur][0][0];
        const bool warp_active = warp_has_k && (q0 + BQ > k_warp0) && (q0 <= warp_q_max);
        const bool full_tile = warp_full_k && (q0 >= k_warp0 + 15) && (q0 + BQ <= T) &&
                               (window_size <= 0 || (q0 + BQ - 1 - k_warp0) < window_size);
        const bool k0_ok = (g_k0 < T);
        const bool k1_ok = (g_k1 < T);

        if (warp_active && warp_d == 0) {
            uint32_t r_reg[4];
            ldmatrix_a_16x16_noswz<16>(r_reg, &smem.sR[cur][0][0], 0, 0);
            compute_warp_rpb_bias<P_COLS, 32, BIAS_STRIDE>(&smem.sBias[warp_k][0][0], r_reg, sP_w);
        }

        float s_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float dp_t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        #pragma unroll
        for (int kt = 0; kt < NT_HD; ++kt) {
            uint32_t qb0[2], qb1[2], dob0[2], dob1[2];
            ldmatrix_b_nt_16x16_swz<DH>(qb0, qb1, sQ_cur, 0, d0_8 + kt * 2);
            mma_m16n8k16_bf16(s_t[0], k_reg[kt], qb0);
            mma_m16n8k16_bf16(s_t[1], k_reg[kt], qb1);

            ldmatrix_b_nt_16x16_swz<DH>(dob0, dob1, sdO_cur, 0, d0_8 + kt * 2);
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

        if (warp_active) {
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

            const int qr0 = tid * 2;
            const int qr1 = qr0 + 1;
            const int qr2 = qr0 + 8;
            const int qr3 = qr2 + 1;
            const int gq0 = q0 + qr0;
            const int gq1 = q0 + qr1;
            const int gq2 = q0 + qr2;
            const int gq3 = q0 + qr3;

            uint32_t a_p[4];
            uint32_t a_ds[4];
            if (full_tile) {
                const float l0 = smem.sLSE[cur][qr0], l1 = smem.sLSE[cur][qr1];
                const float g0 = smem.sGate[cur][qr0], g1 = smem.sGate[cur][qr1];
                const float d0 = smem.sD[cur][qr0], d1 = smem.sD[cur][qr1];
                const float pg00 = fast_exp2f(fmaf(s_t[0][0], scale_log2, smem.sBias[warp_k][qr0][15 + qr0 - kr0] * kLog2e - l0)) * g0;
                const float pg01 = fast_exp2f(fmaf(s_t[0][1], scale_log2, smem.sBias[warp_k][qr1][15 + qr1 - kr0] * kLog2e - l1)) * g1;
                const float pg02 = fast_exp2f(fmaf(s_t[0][2], scale_log2, smem.sBias[warp_k][qr0][15 + qr0 - kr1] * kLog2e - l0)) * g0;
                const float pg03 = fast_exp2f(fmaf(s_t[0][3], scale_log2, smem.sBias[warp_k][qr1][15 + qr1 - kr1] * kLog2e - l1)) * g1;
                a_p[0] = pack_bf16x2(pg00, pg01);
                a_p[1] = pack_bf16x2(pg02, pg03);
                a_ds[0] = pack_bf16x2(pg00 * (dp_t[0][0] - d0), pg01 * (dp_t[0][1] - d1));
                a_ds[1] = pack_bf16x2(pg02 * (dp_t[0][2] - d0), pg03 * (dp_t[0][3] - d1));

                const float l2 = smem.sLSE[cur][qr2], l3 = smem.sLSE[cur][qr3];
                const float g2 = smem.sGate[cur][qr2], g3 = smem.sGate[cur][qr3];
                const float d2 = smem.sD[cur][qr2], d3 = smem.sD[cur][qr3];
                const float pg10 = fast_exp2f(fmaf(s_t[1][0], scale_log2, smem.sBias[warp_k][qr2][15 + qr2 - kr0] * kLog2e - l2)) * g2;
                const float pg11 = fast_exp2f(fmaf(s_t[1][1], scale_log2, smem.sBias[warp_k][qr3][15 + qr3 - kr0] * kLog2e - l3)) * g3;
                const float pg12 = fast_exp2f(fmaf(s_t[1][2], scale_log2, smem.sBias[warp_k][qr2][15 + qr2 - kr1] * kLog2e - l2)) * g2;
                const float pg13 = fast_exp2f(fmaf(s_t[1][3], scale_log2, smem.sBias[warp_k][qr3][15 + qr3 - kr1] * kLog2e - l3)) * g3;
                a_p[2] = pack_bf16x2(pg10, pg11);
                a_p[3] = pack_bf16x2(pg12, pg13);
                a_ds[2] = pack_bf16x2(pg10 * (dp_t[1][0] - d2), pg11 * (dp_t[1][1] - d3));
                a_ds[3] = pack_bf16x2(pg12 * (dp_t[1][2] - d2), pg13 * (dp_t[1][3] - d3));
            } else {
                auto pack_pair = [&](uint32_t& ap_o, uint32_t& ads_o,
                                     float s0, float s1, float dp0, float dp1,
                                     int qa, int qb, int ka, int gqa, int gqb, int gka, bool ka_ok) {
                    const bool qa_ok = (gqa < T), qb_ok = (gqb < T);
                    float pg0 = 0.0f, ds0 = 0.0f;
                    const int d0 = gqa - gka;
                    if (ka_ok && qa_ok && d0 >= 0 && (window_size <= 0 || d0 < window_size)) {
                        const float r0 = smem.sBias[warp_k][qa][15 + qa - ka] * kLog2e;
                        pg0 = fast_exp2f(fmaf(s0, scale_log2, r0 - smem.sLSE[cur][qa])) * smem.sGate[cur][qa];
                        ds0 = pg0 * (dp0 - smem.sD[cur][qa]);
                    }
                    float pg1 = 0.0f, ds1 = 0.0f;
                    const int d1 = gqb - gka;
                    if (ka_ok && qb_ok && d1 >= 0 && (window_size <= 0 || d1 < window_size)) {
                        const float r1 = smem.sBias[warp_k][qb][15 + qb - ka] * kLog2e;
                        pg1 = fast_exp2f(fmaf(s1, scale_log2, r1 - smem.sLSE[cur][qb])) * smem.sGate[cur][qb];
                        ds1 = pg1 * (dp1 - smem.sD[cur][qb]);
                    }
                    ap_o = pack_bf16x2(pg0, pg1);
                    ads_o = pack_bf16x2(ds0, ds1);
                };
                pack_pair(a_p[0], a_ds[0], s_t[0][0], s_t[0][1], dp_t[0][0], dp_t[0][1], qr0, qr1, kr0, gq0, gq1, g_k0, k0_ok);
                pack_pair(a_p[1], a_ds[1], s_t[0][2], s_t[0][3], dp_t[0][2], dp_t[0][3], qr0, qr1, kr1, gq0, gq1, g_k1, k1_ok);
                pack_pair(a_p[2], a_ds[2], s_t[1][0], s_t[1][1], dp_t[1][0], dp_t[1][1], qr2, qr3, kr0, gq2, gq3, g_k0, k0_ok);
                pack_pair(a_p[3], a_ds[3], s_t[1][2], s_t[1][3], dp_t[1][2], dp_t[1][3], qr2, qr3, kr1, gq2, gq3, g_k1, k1_ok);
            }

            #pragma unroll
            for (int dt = 0; dt < NT_HD; ++dt) {
                uint32_t dob0[2], dob1[2], qb0[2], qb1[2];
                ldmatrix_b_trans_16x16_swz<DH>(dob0, dob1, sdO_cur, 0, d0_8 + dt * 2);
                mma_m16n8k16_bf16(dv_acc[dt * 2 + 0], a_p, dob0);
                mma_m16n8k16_bf16(dv_acc[dt * 2 + 1], a_p, dob1);

                ldmatrix_b_trans_16x16_swz<DH>(qb0, qb1, sQ_cur, 0, d0_8 + dt * 2);
                mma_m16n8k16_bf16(dk_acc[dt * 2 + 0], a_ds, qb0);
                mma_m16n8k16_bf16(dk_acc[dt * 2 + 1], a_ds, qb1);
            }
        }

        __syncthreads();

        if (iter + 1 < total_iters) {
            load_rel_proj_tile<P_COLS, P_VALID>(&smem.sP[0][0], rel_proj, rel_extent, nxt_q0 - (k0 + BK - 1));
            cp_async_wait<0>();
            __syncthreads();
            if (iter + 2 < total_iters) {
                issue_prefetch(cur);
            }
            const int h_nxt = h_base + nxt_gh;
            compute_sD_sLSE_sGate<BQ, DH, THREADS, ALIGNED>(
                &smem.sD[nxt][0], &smem.sLSE[nxt][0], &smem.sGate[nxt][0],
                &smem.sdO[nxt][0][0],
                O + (static_cast<size_t>(b) * T * H + h_nxt) * DH,
                dO + (static_cast<size_t>(b) * T * H + h_nxt) * DH,
                lse_buf + (static_cast<size_t>(b) * H + h_nxt) * T,
                sink + static_cast<size_t>(b) * T * H + h_nxt,
                q_stride, static_cast<size_t>(H), nxt_q0, T
            );
            __syncthreads();
            cur_gh = nxt_gh;
            cur_q0 = nxt_q0;
        }
    }

    if (warp_has_k) {
        const int d_base = warp_d * HALF_D;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH + d_base;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH + d_base;
            #pragma unroll
            for (int d8 = 0; d8 < NT_HD8; ++d8) {
                store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                    dk_acc[d8][0] * scale, dk_acc[d8][1] * scale);
                store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                    dv_acc[d8][0], dv_acc[d8][1]);
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH + d_base;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH + d_base;
            #pragma unroll
            for (int d8 = 0; d8 < NT_HD8; ++d8) {
                store_bf16_pair<ALIGNED>(dk_row + d8 * 8 + tid * 2,
                    dk_acc[d8][2] * scale, dk_acc[d8][3] * scale);
                store_bf16_pair<ALIGNED>(dv_row + d8 * 8 + tid * 2,
                    dv_acc[d8][2], dv_acc[d8][3]);
            }
        }
    }
}

/* ===========================================================================
 * 1i. Native Hopper (sm_90a) Warp-Group WGMMA Flash-RPB-Sink (Dh=128, d_rel=16)
 *
 *   - ZERO std::mutex / ZERO host syncs / ZERO runtime cudaMalloc
 *   - Lock-free std::atomic<int> g_rpb_wgmma_init[8][64] caches one-time
 *     cudaFuncSetAttribute(MaxDynamicSharedMemorySize) before graph capture
 *   - Self-transpose [64, 64] BF16 SWIZZLE_128B panels (LBO=1, SBO=64, type=1)
 *     serve BOTH K-major (TRANS_B=0) AND MN-major (TRANS_B=1) WGMMA directly!
 *   - Register-resident A operand (wgmma RS) matches mma.sync D layout 100%,
 *     eliminating smem round-trips for P, dS, P_T, and dS_T.
 *   - Dynamic smem:
 *       fwd:           BR=128, BC=64, 256T (2 WGs, 1 CTA/SM): 186,368 B (182 KB)
 *       bwd_dq:        BR= 64, BC=64, 128T (1 WG,  2 CTAs/SM): 114,688 B (112 KB)
 *       bwd_dkdv_fast: BK= 64, BQ=64, 128T (1 WG,  2 CTAs/SM): 114,688 B (112 KB)
 * =========================================================================== */

constexpr int kRpbMaxDevCache = 64;
constexpr int kRpbWgmmaInitSlots = 8;

/* Forward: sQ(32K) + sK[3](48K) + sV[3](48K) + sP[2][16][192](12K) + sBias[8][16][84](42K) */
constexpr int kFwdWgmmaSmemBytes    = 186368; /* 182.0 KB <= 227 KB opt-in */
/* Backward dQ: sQ(16K) + sdO(16K) + sK[2](32K) + sV[2](32K) + sP[16][128](4K) + work[4](12K) */
constexpr int kBwdDqWgmmaSmemBytes  = 114688; /* 112.0 KB exact (2 CTAs/SM on H200) */
/* Backward dK/dV fast: sK(16K) + sV(16K) + sQ[2](32K) + sdO[2](32K) + sR(2K) + sP(4K)
 *                      + sBias[4][16][34](8,704B) + sLSE/sGate/sD[2][64](1,536B) */
constexpr int kBwdDkdvWgmmaSmemBytes = 114688; /* 112.0 KB exact (2 CTAs/SM on H200) */

static_assert(kFwdWgmmaSmemBytes <= 232448,
              "Hopper WGMMA fwd dynamic smem must fit H200 opt-in limit");
static_assert(kBwdDqWgmmaSmemBytes <= 114688,
              "Hopper WGMMA bwd_dq dynamic smem must fit 2 CTAs/SM on H200 (228 KB)");
static_assert(kBwdDkdvWgmmaSmemBytes <= 114688,
              "Hopper WGMMA bwd_dkdv dynamic smem must fit 2 CTAs/SM on H200 (228 KB)");

std::atomic<int> g_rpb_sm90_cap[kRpbMaxDevCache];
std::atomic<int> g_rpb_wgmma_init[kRpbWgmmaInitSlots][kRpbMaxDevCache];

static inline bool device_is_sm90() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    if (dev >= 0 && dev < kRpbMaxDevCache) {
        int cached = g_rpb_sm90_cap[dev].load(std::memory_order_relaxed);
        if (cached != 0) return cached > 0;
    }
    int major = 0, minor = 0;
    bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
              (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
              (major == 9 && minor == 0);
    if (dev >= 0 && dev < kRpbMaxDevCache) {
        g_rpb_sm90_cap[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    return ok;
}

template <int SLOT, int SMEM_BYTES, typename KernelFn>
static inline bool ensure_wgmma_smem_attr(KernelFn fn) {
    static_assert(SLOT >= 0 && SLOT < kRpbWgmmaInitSlots, "SLOT out of range");
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kRpbMaxDevCache) {
        return false;
    }
    int cached = g_rpb_wgmma_init[SLOT][dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached > 0;

    int max_optin = 0;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        max_optin < SMEM_BYTES) {
        (void)cudaGetLastError();
        g_rpb_wgmma_init[SLOT][dev].store(-1, std::memory_order_relaxed);
        return false;
    }
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess || attr.numRegs < 64) {
        /* Reject empty non-sm_90a stubs if compiled without the 'a' suffix. */
        (void)cudaGetLastError();
        g_rpb_wgmma_init[SLOT][dev].store(-1, std::memory_order_relaxed);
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
    g_rpb_wgmma_init[SLOT][dev].store(1, std::memory_order_relaxed);
    return true;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define OSAI_IS_SM90A 1
#else
#define OSAI_IS_SM90A 0
#endif

#if OSAI_IS_SM90A
constexpr int kFwdWgmmaSmemQOff        = 0;
constexpr int kFwdWgmmaSmemKOff        = 32768;
constexpr int kFwdWgmmaSmemVOff        = 81920;
constexpr int kFwdWgmmaSmemPOff        = 131072;
constexpr int kFwdWgmmaSmemBiasOff     = 143360;
constexpr int kFwdWgmmaBiasStride      = 84;
static_assert(kFwdWgmmaSmemBiasOff + 8 * 16 * kFwdWgmmaBiasStride * 4 == kFwdWgmmaSmemBytes, "fwd smem layout mismatch");
static_assert(8 * 16 * kFwdWgmmaBiasStride * 4 >= 128 * 16 * 2, "fwd sBias must accommodate sR[128][16]");

constexpr int kBwdDqWgmmaSmemQOff      = 0;
constexpr int kBwdDqWgmmaSmemDOOff     = 16384;
constexpr int kBwdDqWgmmaSmemKOff      = 32768;
constexpr int kBwdDqWgmmaSmemVOff      = 65536;
constexpr int kBwdDqWgmmaSmemPOff      = 98304;
constexpr int kBwdDqWgmmaSmemWorkOff   = 102400;
constexpr int kBwdDqWgmmaBiasStride    = 48;
constexpr int kBwdDqWgmmaWorkBytes     = 16 * kBwdDqWgmmaBiasStride * 4;
static_assert(kBwdDqWgmmaSmemWorkOff + 4 * kBwdDqWgmmaWorkBytes == kBwdDqWgmmaSmemBytes, "bwd_dq smem layout mismatch");
static_assert(4 * kBwdDqWgmmaWorkBytes >= 64 * 16 * 2, "bwd_dq work[4] must accommodate sR[64][16]");

constexpr int kBwdDkdvWgmmaSmemKOff    = 0;
constexpr int kBwdDkdvWgmmaSmemVOff    = 16384;
constexpr int kBwdDkdvWgmmaSmemQOff    = 32768;
constexpr int kBwdDkdvWgmmaSmemDOOff   = 65536;
constexpr int kBwdDkdvWgmmaSmemROff    = 98304;
constexpr int kBwdDkdvWgmmaSmemPOff    = 100352;
constexpr int kBwdDkdvWgmmaSmemBiasOff = 104448;
constexpr int kBwdDkdvWgmmaBiasStride  = 34;
constexpr int kBwdDkdvWgmmaSmemLseOff  = kBwdDkdvWgmmaSmemBiasOff + 4 * 16 * kBwdDkdvWgmmaBiasStride * 4;
constexpr int kBwdDkdvWgmmaSmemGateOff = kBwdDkdvWgmmaSmemLseOff + 2 * 64 * 4;
constexpr int kBwdDkdvWgmmaSmemDOff    = kBwdDkdvWgmmaSmemGateOff + 2 * 64 * 4;
static_assert(kBwdDkdvWgmmaSmemDOff + 2 * 64 * 4 == kBwdDkdvWgmmaSmemBytes, "bwd_dkdv smem layout mismatch");

__device__ __forceinline__ void cp_async_16b_l2(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t saddr = smem_u32addr(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :: "r"(saddr), "l"(gmem_ptr)
    );
}

__device__ __forceinline__ void cp_async_16b_zero_l2(void* smem_ptr, const void* gmem_ptr, int valid) {
    const uint32_t saddr = smem_u32addr(smem_ptr);
    const int src_size = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(saddr), "l"(gmem_ptr), "r"(src_size)
    );
}

__device__ __forceinline__ void st_cs_bf16x2(__nv_bfloat16* dst, float v0, float v1) {
    const uint32_t packed = pack_bf16x2(v0, v1);
    asm volatile("st.global.cs.b32 [%0], %1;\n" :: "l"(dst), "r"(packed) : "memory");
}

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
__device__ __forceinline__ void wgmma_m64n64k16_bf16_ss_init(
    float (&d)[32],
    uint64_t desc_a,
    uint64_t desc_b
) {
    /* scale-d = 0 (D = A * B): zero MOV/CS2R init and immune to nvcc reordering. */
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
        : "=f"(d[0]),  "=f"(d[1]),  "=f"(d[2]),  "=f"(d[3]),
          "=f"(d[4]),  "=f"(d[5]),  "=f"(d[6]),  "=f"(d[7]),
          "=f"(d[8]),  "=f"(d[9]),  "=f"(d[10]), "=f"(d[11]),
          "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
          "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]),
          "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
          "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]),
          "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(0), "n"(TRANS_A), "n"(TRANS_B)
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

/* RS (Register A, Shared B) m64n64k16 BF16 WGMMA.
 * Register Operand A layout matches mma.sync.m16n8k16 / WGMMA D layout 100%!
 * Only TRANS_B is specified in RS mode (A is always K-major in registers). */
template <int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_bf16_rs(
    float (&d)[32],
    const uint32_t (&a)[4],
    uint64_t desc_b
) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{"
        "%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        "%8,  %9,  %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, p, 1, 1, %38;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(desc_b), "n"(1), "n"(TRANS_B)
        : "memory"
    );
}

/* Async [64, 128] BF16 loader split into two adjacent [64, 64] (8192 B)
 * SWIZZLE_128B single-atom panels with L2::128B cache hint.
 * Self-transpose compatible for BOTH K-major (TRANS_B=0) and MN-major (TRANS_B=1). */
template <int THREADS, bool FULL_TILE>
__device__ __forceinline__ void load_64x128_split_sw128_l2(
    __nv_bfloat16* __restrict__ smem_lo,
    __nv_bfloat16* __restrict__ smem_hi,
    const __nv_bfloat16* __restrict__ src_base,
    size_t row_stride,
    int row0,
    int T
) {
    constexpr int TOTAL_VEC = 64 * 16;
    #pragma unroll
    for (int idx = threadIdx.x; idx < TOTAL_VEC; idx += THREADS) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int is_hi = c8 >> 3;
        const int c8_swz = (c8 & 7) ^ (r & 7);
        __nv_bfloat16* dst = (is_hi ? smem_hi : smem_lo) + r * 64 + (c8_swz << 3);
        if constexpr (FULL_TILE) {
            cp_async_16b_l2(dst, src_base + static_cast<size_t>(row0 + r) * row_stride + (c8 << 3));
        } else {
            const int g_r = row0 + r;
            const int valid = (g_r < T) ? 1 : 0;
            const void* gptr = valid
                ? static_cast<const void*>(src_base + static_cast<size_t>(g_r) * row_stride + (c8 << 3))
                : static_cast<const void*>(src_base);
            cp_async_16b_zero_l2(dst, gptr, valid);
        }
    }
}

/* Parameterized cooperative loader for rel_proj[0..15, clamp(d_base + s, 0, max_rel)].
 * Supports THREADS == 128 (4 warps) or THREADS == 256 (8 warps). */
template <int P_COLS, int VALID_COLS, int THREADS>
__device__ __forceinline__ void load_rel_proj_tile_wgmma(
    __nv_bfloat16* __restrict__ sP,
    const __nv_bfloat16* __restrict__ rel_proj,
    int rel_extent,
    int d_base
) {
    static_assert(THREADS == 128 || THREADS == 256, "THREADS must be 128 or 256");
    static_assert((VALID_COLS % 32) == 0 && VALID_COLS <= P_COLS, "VALID_COLS must be multiple of 32 <= P_COLS");
    constexpr int NUM_WARPS = THREADS / 32;
    constexpr int C_GROUPS = 16 / NUM_WARPS;
    constexpr int STEPS = VALID_COLS / 32;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int max_rel = rel_extent - 1;
    const __nv_bfloat16 zero = __float2bfloat16_rn(0.0f);

    if (d_base >= 0 && d_base + VALID_COLS - 1 < max_rel) {
        #pragma unroll
        for (int st = 0; st < STEPS; ++st) {
            const int s = lane + st * 32;
            const int src_d = d_base + s;
            #pragma unroll
            for (int cg = 0; cg < C_GROUPS; ++cg) {
                const int c = warp + cg * NUM_WARPS;
                sP[c * P_COLS + s] = __ldg(rel_proj + static_cast<size_t>(c) * rel_extent + src_d);
            }
        }
    } else {
        #pragma unroll
        for (int st = 0; st < STEPS; ++st) {
            const int s = lane + st * 32;
            const int d_val = d_base + s;
            const bool ok = (d_val >= 0);
            const int src_d = ok ? ((d_val < max_rel) ? d_val : max_rel) : 0;
            #pragma unroll
            for (int cg = 0; cg < C_GROUPS; ++cg) {
                const int c = warp + cg * NUM_WARPS;
                sP[c * P_COLS + s] = ok
                    ? __ldg(rel_proj + static_cast<size_t>(c) * rel_extent + src_d)
                    : zero;
            }
        }
    }
}

/* Compile-time CS sub-tile (0: kl=0..31, 1: kl=32..63) processor for bwd_dq WGMMA.
 * Keeps s_acc[32] and dp_acc[32] strictly register-indexed with zero local spills. */
template <int CS>
__device__ __forceinline__ void bwd_dq_wgmma_process_subtile(
    uint32_t (&a_ds_out)[2][4],
    float (&dr_acc)[2][4],
    float& drp_tail_r0,
    float& drp_tail_r1,
    const float (&s_acc)[32],
    const float (&dp_acc)[32],
    const uint32_t (&r_reg)[4],
    const uint32_t (&rt_reg)[4],
    float* __restrict__ sBias_w,
    __nv_bfloat16* __restrict__ sdS_w,
    const __nv_bfloat16* __restrict__ sP_w,
    float* __restrict__ drp_row0,
    float* __restrict__ drp_row1,
    float lse_r0, float lse_r1,
    float gate_r0, float gate_r1,
    float d_r0, float d_r1,
    int q_warp0, int g_q0, int g_q1,
    bool q0_ok, bool q1_ok,
    int k0, int d_base, int warp, int gid, int tid,
    int T, int max_rel, int window_size, unsigned max_d_direct,
    bool warp_active, bool want_drp, bool use_drp_v2, bool emit_drp_now
) {
    if (!warp_active) {
        #pragma unroll
        for (int n16 = 0; n16 < 2; ++n16) {
            a_ds_out[n16][0] = 0u; a_ds_out[n16][1] = 0u;
            a_ds_out[n16][2] = 0u; a_ds_out[n16][3] = 0u;
        }
        return;
    }

    if constexpr (CS == 1) {
        compute_warp_rpb_bias<128, 48, kBwdDqWgmmaBiasStride>(sBias_w, r_reg, sP_w);
    }

    const int ql0 = gid;
    const int ql1 = gid + 8;
    const int k_sub_off = CS * 32;
    const bool full_tile = (q_warp0 + 15 < T) &&
                           (k0 + k_sub_off + 32 <= q_warp0 + 1) &&
                           (window_size <= 0 || (q_warp0 + 15 - (k0 + k_sub_off)) < window_size);

    float ds_sub[4][4];
    if (full_tile) {
        #pragma unroll
        for (int sn = 0; sn < 4; ++sn) {
            const int idx = CS * 4 + sn;
            const int kl0 = sn * 8 + tid * 2;
            const int kl1 = kl0 + 1;
            const float r00 = sBias_w[ql0 * kBwdDqWgmmaBiasStride + (32 + ql0 - kl0)] * kLog2e;
            const float r01 = sBias_w[ql0 * kBwdDqWgmmaBiasStride + (32 + ql0 - kl1)] * kLog2e;
            const float r10 = sBias_w[ql1 * kBwdDqWgmmaBiasStride + (32 + ql1 - kl0)] * kLog2e;
            const float r11 = sBias_w[ql1 * kBwdDqWgmmaBiasStride + (32 + ql1 - kl1)] * kLog2e;
            ds_sub[sn][0] = (fast_exp2f(fmaf(s_acc[idx * 4 + 0], kAttnScaleLog2, r00 - lse_r0)) * gate_r0) * (dp_acc[idx * 4 + 0] - d_r0);
            ds_sub[sn][1] = (fast_exp2f(fmaf(s_acc[idx * 4 + 1], kAttnScaleLog2, r01 - lse_r0)) * gate_r0) * (dp_acc[idx * 4 + 1] - d_r0);
            ds_sub[sn][2] = (fast_exp2f(fmaf(s_acc[idx * 4 + 2], kAttnScaleLog2, r10 - lse_r1)) * gate_r1) * (dp_acc[idx * 4 + 2] - d_r1);
            ds_sub[sn][3] = (fast_exp2f(fmaf(s_acc[idx * 4 + 3], kAttnScaleLog2, r11 - lse_r1)) * gate_r1) * (dp_acc[idx * 4 + 3] - d_r1);
        }
    } else {
        #pragma unroll
        for (int sn = 0; sn < 4; ++sn) {
            const int idx = CS * 4 + sn;
            const int kl0 = sn * 8 + tid * 2;
            const int kl1 = kl0 + 1;
            const int gk0 = k0 + k_sub_off + kl0;
            const int gk1 = k0 + k_sub_off + kl1;
            const bool k0_ok = (gk0 < T);
            const bool k1_ok = (gk1 < T);
            const int d00 = g_q0 - gk0;
            const int d01 = g_q0 - gk1;
            const int d10 = g_q1 - gk0;
            const int d11 = g_q1 - gk1;
            const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
            const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
            const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
            const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
            ds_sub[sn][0] = v00
                ? (fast_exp2f(fmaf(s_acc[idx * 4 + 0], kAttnScaleLog2, sBias_w[ql0 * kBwdDqWgmmaBiasStride + (32 + ql0 - kl0)] * kLog2e - lse_r0)) * gate_r0) * (dp_acc[idx * 4 + 0] - d_r0)
                : 0.0f;
            ds_sub[sn][1] = v01
                ? (fast_exp2f(fmaf(s_acc[idx * 4 + 1], kAttnScaleLog2, sBias_w[ql0 * kBwdDqWgmmaBiasStride + (32 + ql0 - kl1)] * kLog2e - lse_r0)) * gate_r0) * (dp_acc[idx * 4 + 1] - d_r0)
                : 0.0f;
            ds_sub[sn][2] = v10
                ? (fast_exp2f(fmaf(s_acc[idx * 4 + 2], kAttnScaleLog2, sBias_w[ql1 * kBwdDqWgmmaBiasStride + (32 + ql1 - kl0)] * kLog2e - lse_r1)) * gate_r1) * (dp_acc[idx * 4 + 2] - d_r1)
                : 0.0f;
            ds_sub[sn][3] = v11
                ? (fast_exp2f(fmaf(s_acc[idx * 4 + 3], kAttnScaleLog2, sBias_w[ql1 * kBwdDqWgmmaBiasStride + (32 + ql1 - kl1)] * kLog2e - lse_r1)) * gate_r1) * (dp_acc[idx * 4 + 3] - d_r1)
                : 0.0f;
        }
    }

    pack_f32_16x16_to_a(a_ds_out[0], ds_sub[0], ds_sub[1]);
    pack_f32_16x16_to_a(a_ds_out[1], ds_sub[2], ds_sub[3]);

    __syncwarp();
    const int lane = threadIdx.x & 31;
    const int4 zero_i4 = make_int4(0, 0, 0, 0);
    int4* sdS_i4 = reinterpret_cast<int4*>(sdS_w);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        sdS_i4[lane + i * 32] = zero_i4;
    }
    __syncwarp();

    uint16_t* sdS_u16 = reinterpret_cast<uint16_t*>(sdS_w);
    #pragma unroll
    for (int n16 = 0; n16 < 2; ++n16) {
        const int kl0 = n16 * 16 + tid * 2;
        const int kl1 = kl0 + 1;
        const int kl2 = kl0 + 8;
        const int kl3 = kl2 + 1;
        sdS_u16[ql0 * 48 + (32 + ql0 - kl0)] = static_cast<uint16_t>(a_ds_out[n16][0] & 0xffffu);
        sdS_u16[ql0 * 48 + (32 + ql0 - kl1)] = static_cast<uint16_t>(a_ds_out[n16][0] >> 16);
        sdS_u16[ql1 * 48 + (32 + ql1 - kl0)] = static_cast<uint16_t>(a_ds_out[n16][1] & 0xffffu);
        sdS_u16[ql1 * 48 + (32 + ql1 - kl1)] = static_cast<uint16_t>(a_ds_out[n16][1] >> 16);
        sdS_u16[ql0 * 48 + (32 + ql0 - kl2)] = static_cast<uint16_t>(a_ds_out[n16][2] & 0xffffu);
        sdS_u16[ql0 * 48 + (32 + ql0 - kl3)] = static_cast<uint16_t>(a_ds_out[n16][2] >> 16);
        sdS_u16[ql1 * 48 + (32 + ql1 - kl2)] = static_cast<uint16_t>(a_ds_out[n16][3] & 0xffffu);
        sdS_u16[ql1 * 48 + (32 + ql1 - kl3)] = static_cast<uint16_t>(a_ds_out[n16][3] >> 16);
    }
    __syncwarp();

    /* d_r[16, 16] += sdS_diag[16, 48] @ sP_w[16, 48]^T */
    #pragma unroll
    for (int k16 = 0; k16 < 3; ++k16) {
        uint32_t a_dr[4], pb0[2], pb1[2];
        ldmatrix_a_16x16_noswz<48>(a_dr, sdS_w, 0, k16 * 2);
        ldmatrix_b_nt_16x16_noswz<128>(pb0, pb1, sP_w, 0, k16 * 2);
        mma_m16n8k16_bf16(dr_acc[0], a_dr, pb0);
        mma_m16n8k16_bf16(dr_acc[1], a_dr, pb1);
    }

    if (emit_drp_now && want_drp) {
        const int d_warp_base = d_base + (1 - CS) * 32 + warp * 16;
        const bool interior_v2 = use_drp_v2 &&
                                 (d_warp_base >= 0) &&
                                 (d_warp_base + 47 < static_cast<int>(max_d_direct));
        auto emit_drp = [&](float* row_ptr, float& tail_acc, int d_val, float v) {
            if (v != 0.0f) {
                if (static_cast<unsigned>(d_val) < max_d_direct) {
                    red_global_add_f32(row_ptr + d_val, v);
                } else if (d_val >= max_rel && (window_size <= 0 || d_val < window_size)) {
                    tail_acc += v;
                }
            }
        };
        #pragma unroll
        for (int n16 = 0; n16 < 3; ++n16) {
            uint32_t dsb0[2], dsb1[2];
            float drp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float drp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ldmatrix_b_trans_16x16_noswz<48>(dsb0, dsb1, sdS_w, 0, n16 * 2);
            mma_m16n8k16_bf16(drp0, rt_reg, dsb0);
            mma_m16n8k16_bf16(drp1, rt_reg, dsb1);

            const int d0 = d_warp_base + n16 * 16 + tid * 2;
            const int d1 = d0 + 8;
            if (interior_v2) {
                if (drp0[0] != 0.0f || drp0[1] != 0.0f) red_global_add_f32x2(drp_row0 + d0, drp0[0], drp0[1]);
                if (drp0[2] != 0.0f || drp0[3] != 0.0f) red_global_add_f32x2(drp_row1 + d0, drp0[2], drp0[3]);
                if (drp1[0] != 0.0f || drp1[1] != 0.0f) red_global_add_f32x2(drp_row0 + d1, drp1[0], drp1[1]);
                if (drp1[2] != 0.0f || drp1[3] != 0.0f) red_global_add_f32x2(drp_row1 + d1, drp1[2], drp1[3]);
            } else {
                emit_drp(drp_row0, drp_tail_r0, d0,     drp0[0]);
                emit_drp(drp_row0, drp_tail_r0, d0 + 1, drp0[1]);
                emit_drp(drp_row1, drp_tail_r1, d0,     drp0[2]);
                emit_drp(drp_row1, drp_tail_r1, d0 + 1, drp0[3]);
                emit_drp(drp_row0, drp_tail_r0, d1,     drp1[0]);
                emit_drp(drp_row0, drp_tail_r0, d1 + 1, drp1[1]);
                emit_drp(drp_row1, drp_tail_r1, d1,     drp1[2]);
                emit_drp(drp_row1, drp_tail_r1, d1 + 1, drp1[3]);
            }
        }
    }
}

template <int QS>
__device__ __forceinline__ void bwd_dkdv_wgmma_pack_qs(
    uint32_t (&a_p_out)[4],
    uint32_t (&a_ds_out)[4],
    const float (&s_t)[32],
    const float (&dp_t)[32],
    const __nv_bfloat16* __restrict__ sR,
    const __nv_bfloat16* __restrict__ sP_base,
    float* __restrict__ sBias_w,
    const float* __restrict__ sLSE_cur,
    const float* __restrict__ sGate_cur,
    const float* __restrict__ sD_cur,
    int k_warp0, int q0, int warp, int gid, int tid,
    int T, int window_size, bool warp_active
) {
    if (!warp_active) {
        a_p_out[0] = 0u; a_p_out[1] = 0u; a_p_out[2] = 0u; a_p_out[3] = 0u;
        a_ds_out[0] = 0u; a_ds_out[1] = 0u; a_ds_out[2] = 0u; a_ds_out[3] = 0u;
        return;
    }

    uint32_t r_reg[4];
    ldmatrix_a_16x16_noswz<16>(r_reg, sR, QS * 16, 0);
    compute_warp_rpb_bias<128, 32, kBwdDkdvWgmmaBiasStride>(
        sBias_w, r_reg, sP_base + (3 - warp) * 16 + QS * 16);

    const int kr0 = gid;
    const int kr1 = gid + 8;
    const int qr0 = tid * 2;
    const int qr1 = qr0 + 1;
    const int qr2 = qr0 + 8;
    const int qr3 = qr2 + 1;
    const int qc0 = QS * 16 + qr0;
    const int qc1 = QS * 16 + qr1;
    const int qc2 = QS * 16 + qr2;
    const int qc3 = QS * 16 + qr3;

    const float l0 = sLSE_cur[qc0], l1 = sLSE_cur[qc1];
    const float g0 = sGate_cur[qc0], g1 = sGate_cur[qc1];
    const float d0 = sD_cur[qc0], d1 = sD_cur[qc1];
    const float l2 = sLSE_cur[qc2], l3 = sLSE_cur[qc3];
    const float g2 = sGate_cur[qc2], g3 = sGate_cur[qc3];
    const float d2 = sD_cur[qc2], d3 = sD_cur[qc3];

    constexpr int NG0 = QS * 2;
    constexpr int NG1 = QS * 2 + 1;
    const int q_sub0 = q0 + QS * 16;
    const bool full_sub = (k_warp0 + 15 < T) &&
                          (q_sub0 >= k_warp0 + 15) &&
                          (q_sub0 + 16 <= T) &&
                          (window_size <= 0 || (q_sub0 + 15 - k_warp0) < window_size);

    if (full_sub) {
        const float rb00 = sBias_w[qr0 * kBwdDkdvWgmmaBiasStride + (16 + qr0 - kr0)] * kLog2e;
        const float rb01 = sBias_w[qr1 * kBwdDkdvWgmmaBiasStride + (16 + qr1 - kr0)] * kLog2e;
        const float pg00 = fast_exp2f(fmaf(s_t[NG0 * 4 + 0], kAttnScaleLog2, rb00 - l0)) * g0;
        const float pg01 = fast_exp2f(fmaf(s_t[NG0 * 4 + 1], kAttnScaleLog2, rb01 - l1)) * g1;
        a_p_out[0] = pack_bf16x2(pg00, pg01);
        a_ds_out[0] = pack_bf16x2(pg00 * (dp_t[NG0 * 4 + 0] - d0), pg01 * (dp_t[NG0 * 4 + 1] - d1));

        const float rb02 = sBias_w[qr0 * kBwdDkdvWgmmaBiasStride + (16 + qr0 - kr1)] * kLog2e;
        const float rb03 = sBias_w[qr1 * kBwdDkdvWgmmaBiasStride + (16 + qr1 - kr1)] * kLog2e;
        const float pg02 = fast_exp2f(fmaf(s_t[NG0 * 4 + 2], kAttnScaleLog2, rb02 - l0)) * g0;
        const float pg03 = fast_exp2f(fmaf(s_t[NG0 * 4 + 3], kAttnScaleLog2, rb03 - l1)) * g1;
        a_p_out[1] = pack_bf16x2(pg02, pg03);
        a_ds_out[1] = pack_bf16x2(pg02 * (dp_t[NG0 * 4 + 2] - d0), pg03 * (dp_t[NG0 * 4 + 3] - d1));

        const float rb10 = sBias_w[qr2 * kBwdDkdvWgmmaBiasStride + (16 + qr2 - kr0)] * kLog2e;
        const float rb11 = sBias_w[qr3 * kBwdDkdvWgmmaBiasStride + (16 + qr3 - kr0)] * kLog2e;
        const float pg10 = fast_exp2f(fmaf(s_t[NG1 * 4 + 0], kAttnScaleLog2, rb10 - l2)) * g2;
        const float pg11 = fast_exp2f(fmaf(s_t[NG1 * 4 + 1], kAttnScaleLog2, rb11 - l3)) * g3;
        a_p_out[2] = pack_bf16x2(pg10, pg11);
        a_ds_out[2] = pack_bf16x2(pg10 * (dp_t[NG1 * 4 + 0] - d2), pg11 * (dp_t[NG1 * 4 + 1] - d3));

        const float rb12 = sBias_w[qr2 * kBwdDkdvWgmmaBiasStride + (16 + qr2 - kr1)] * kLog2e;
        const float rb13 = sBias_w[qr3 * kBwdDkdvWgmmaBiasStride + (16 + qr3 - kr1)] * kLog2e;
        const float pg12 = fast_exp2f(fmaf(s_t[NG1 * 4 + 2], kAttnScaleLog2, rb12 - l2)) * g2;
        const float pg13 = fast_exp2f(fmaf(s_t[NG1 * 4 + 3], kAttnScaleLog2, rb13 - l3)) * g3;
        a_p_out[3] = pack_bf16x2(pg12, pg13);
        a_ds_out[3] = pack_bf16x2(pg12 * (dp_t[NG1 * 4 + 2] - d2), pg13 * (dp_t[NG1 * 4 + 3] - d3));
    } else {
        const int g_k0 = k_warp0 + kr0;
        const int g_k1 = k_warp0 + kr1;
        const int gq0 = q0 + qc0, gq1 = q0 + qc1, gq2 = q0 + qc2, gq3 = q0 + qc3;
        const bool k0_ok = (g_k0 < T), k1_ok = (g_k1 < T);
        const bool q0_ok = (gq0 < T), q1_ok = (gq1 < T), q2_ok = (gq2 < T), q3_ok = (gq3 < T);
        auto pack_pair = [&](uint32_t& ap_o, uint32_t& ads_o,
                             float s0, float s1, float dp0, float dp1,
                             int qa, int qb, int ka, int gqa, int gqb, int gka,
                             bool ka_ok, bool qa_ok, bool qb_ok,
                             float la, float lb, float ga, float gb, float da, float db) {
            float pg0 = 0.0f, ds0 = 0.0f;
            const int dist0 = gqa - gka;
            if (ka_ok && qa_ok && dist0 >= 0 && (window_size <= 0 || dist0 < window_size)) {
                const float r0 = sBias_w[qa * kBwdDkdvWgmmaBiasStride + (16 + qa - ka)] * kLog2e;
                pg0 = fast_exp2f(fmaf(s0, kAttnScaleLog2, r0 - la)) * ga;
                ds0 = pg0 * (dp0 - da);
            }
            float pg1 = 0.0f, ds1 = 0.0f;
            const int dist1 = gqb - gka;
            if (ka_ok && qb_ok && dist1 >= 0 && (window_size <= 0 || dist1 < window_size)) {
                const float r1 = sBias_w[qb * kBwdDkdvWgmmaBiasStride + (16 + qb - ka)] * kLog2e;
                pg1 = fast_exp2f(fmaf(s1, kAttnScaleLog2, r1 - lb)) * gb;
                ds1 = pg1 * (dp1 - db);
            }
            ap_o = pack_bf16x2(pg0, pg1);
            ads_o = pack_bf16x2(ds0, ds1);
        };
        pack_pair(a_p_out[0], a_ds_out[0], s_t[NG0 * 4 + 0], s_t[NG0 * 4 + 1], dp_t[NG0 * 4 + 0], dp_t[NG0 * 4 + 1],
                  qr0, qr1, kr0, gq0, gq1, g_k0, k0_ok, q0_ok, q1_ok, l0, l1, g0, g1, d0, d1);
        pack_pair(a_p_out[1], a_ds_out[1], s_t[NG0 * 4 + 2], s_t[NG0 * 4 + 3], dp_t[NG0 * 4 + 2], dp_t[NG0 * 4 + 3],
                  qr0, qr1, kr1, gq0, gq1, g_k1, k1_ok, q0_ok, q1_ok, l0, l1, g0, g1, d0, d1);
        pack_pair(a_p_out[2], a_ds_out[2], s_t[NG1 * 4 + 0], s_t[NG1 * 4 + 1], dp_t[NG1 * 4 + 0], dp_t[NG1 * 4 + 1],
                  qr2, qr3, kr0, gq2, gq3, g_k0, k0_ok, q2_ok, q3_ok, l2, l3, g2, g3, d2, d3);
        pack_pair(a_p_out[3], a_ds_out[3], s_t[NG1 * 4 + 2], s_t[NG1 * 4 + 3], dp_t[NG1 * 4 + 2], dp_t[NG1 * 4 + 3],
                  qr2, qr3, kr1, gq2, gq3, g_k1, k1_ok, q2_ok, q3_ok, l2, l3, g2, g3, d2, d3);
    }
}
#endif /* OSAI_IS_SM90A */

/* ---- Hopper Kernel 1: Forward Fused-Rel WGMMA (BR=128, BC=64, 2 WGs, 1 CTA/SM) ---- */
__global__ void __launch_bounds__(256, 1) k_rpb_attn_fwd_128_wgmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ lse_out,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
) {
#if OSAI_IS_SM90A
    constexpr int DH = 128;
    constexpr int THREADS = 256;
    constexpr int BR = 128;
    constexpr int BC = 64;
    constexpr int P_COLS = 192;
    constexpr int STAGES = 3;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kFwdWgmmaSmemQOff);
    __nv_bfloat16* sK_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kFwdWgmmaSmemKOff);
    __nv_bfloat16* sV_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kFwdWgmmaSmemVOff);
    __nv_bfloat16* sP_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kFwdWgmmaSmemPOff);
    float*         sBias_base = reinterpret_cast<float*>(smem_raw + kFwdWgmmaSmemBiasOff);
    __nv_bfloat16* sR_alias   = reinterpret_cast<__nv_bfloat16*>(smem_raw + kFwdWgmmaSmemBiasOff);

    const int h = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(gridDim.y - 1u - blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int hkv = h / (H / Hkv);

    const int wg = threadIdx.x >> 7;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_wg0 = q0 + wg * 64;
    const int q_warp0 = q0 + warp * 16;
    const int g_q0 = q_warp0 + gid;
    const int g_q1 = g_q0 + 8;

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t r_stride = static_cast<size_t>(H) * 16;

    const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* r_head = r_in + (static_cast<size_t>(b) * T * H + h) * 16;

    /* Prologue: load sQ (two [64, 128] split SWIZZLE_128B blocks) and sR[128][16]. */
    if (q0 + 64 <= T) {
        load_64x128_split_sw128_l2<THREADS, true>(sQ_base, sQ_base + 4096, q_head, q_stride, q0, T);
    } else {
        load_64x128_split_sw128_l2<THREADS, false>(sQ_base, sQ_base + 4096, q_head, q_stride, q0, T);
    }
    if (q0 + 128 <= T) {
        load_64x128_split_sw128_l2<THREADS, true>(sQ_base + 8192, sQ_base + 12288, q_head, q_stride, q0 + 64, T);
        load_r_tile_noswz<BR, THREADS, true, true>(sR_alias, r_head, r_stride, q0, T);
    } else {
        load_64x128_split_sw128_l2<THREADS, false>(sQ_base + 8192, sQ_base + 12288, q_head, q_stride, q0 + 64, T);
        load_r_tile_noswz<BR, THREADS, false, true>(sR_alias, r_head, r_stride, q0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t r_reg[4];
    ldmatrix_a_16x16_noswz<16>(r_reg, sR_alias, warp * 16, 0);

    float o_acc[2][32];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) o_acc[p][i] = 0.0f;
    }
    float m_r0 = -1e30f;
    float m_r1 = -1e30f;
    float l_r0 = 0.0f;
    float l_r1 = 0.0f;

    const int k_min = (window_size > 0 && q0 >= window_size) ? (q0 - window_size + 1) : 0;
    const int k_start = (k_min / BC) * BC;
    const int max_k = min(T, q0 + BR);
    const int num_k_tiles = (max_k > k_start) ? ((max_k - k_start + BC - 1) / BC) : 0;

    auto issue_kv = [&](int kt, int stage) {
        const int k_pos = k_start + kt * BC;
        __nv_bfloat16* sK_dst = sK_base + stage * 8192;
        __nv_bfloat16* sV_dst = sV_base + stage * 8192;
        if (k_pos + BC <= T) {
            load_64x128_split_sw128_l2<THREADS, true>(sK_dst, sK_dst + 4096, k_head, kv_stride, k_pos, T);
            load_64x128_split_sw128_l2<THREADS, true>(sV_dst, sV_dst + 4096, v_head, kv_stride, k_pos, T);
        } else {
            load_64x128_split_sw128_l2<THREADS, false>(sK_dst, sK_dst + 4096, k_head, kv_stride, k_pos, T);
            load_64x128_split_sw128_l2<THREADS, false>(sV_dst, sV_dst + 4096, v_head, kv_stride, k_pos, T);
        }
    };

    if (num_k_tiles > 0) {
        issue_kv(0, 0);
        cp_async_commit();
        load_rel_proj_tile_wgmma<P_COLS, P_COLS, THREADS>(sP_base, rel_proj, rel_extent, q0 - (k_start + BC));
        if (num_k_tiles > 1) {
            issue_kv(1, 1);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
    }

    const uint64_t desc_q0 = wgmma_make_desc_sw128(sQ_base + wg * 8192);
    const uint64_t desc_q1 = desc_q0 + 512ull;

    const bool wg_has_q = (q_wg0 < T);
    const int wg_k_min = (window_size > 0 && q_wg0 >= window_size) ? (q_wg0 - window_size + 1) : 0;
    const int wg_k_max = min(T - 1, q_wg0 + 63);

    const bool warp_has_q = (q_warp0 < T);
    const bool q0_ok = (g_q0 < T);
    const bool q1_ok = (g_q1 < T);
    const int warp_k_min = (window_size > 0 && q_warp0 >= window_size) ? (q_warp0 - window_size + 1) : 0;
    const int warp_k_max = min(T - 1, q_warp0 + 15);
    const int ql0 = gid;
    const int ql1 = gid + 8;
    float* sBias_w = sBias_base + warp * 16 * kFwdWgmmaBiasStride;

    int cur_s = 0;
    int pf_s = 2;
    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int cur_p = kt_idx & 1;
        const int nxt_p = cur_p ^ 1;
        const int k0 = k_start + kt_idx * BC;
        const int d_base = q0 - (k0 + BC);
        const bool warp_active = warp_has_q && (k0 <= warp_k_max) && ((k0 + BC) > warp_k_min);
        const bool wg_active = wg_has_q && (k0 <= wg_k_max) && ((k0 + BC) > wg_k_min);

        float s_acc[32];
        const uint64_t desc_k0 = wgmma_make_desc_sw128(sK_base + cur_s * 8192);
        const uint64_t desc_k1 = desc_k0 + 512ull;
        /* Keep Q@K^T WGMMA uniform across the warp-group so ptxas pipelines all 8 HGMMAs. */
        wgmma_fence();
        wgmma_m64n64k16_bf16_ss_init<0, 0>(s_acc, desc_q0 + 0ull, desc_k0 + 0ull);
        #pragma unroll
        for (int ks = 1; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(s_acc, desc_q0 + ks * 2ull, desc_k0 + ks * 2ull);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(s_acc, desc_q1 + ks * 2ull, desc_k1 + ks * 2ull);
        }
        wgmma_commit_group();

        if (kt_idx + 2 < num_k_tiles) {
            issue_kv(kt_idx + 2, pf_s);
        }
        cp_async_commit();

        if (kt_idx + 1 < num_k_tiles) {
            load_rel_proj_tile_wgmma<P_COLS, P_COLS, THREADS>(
                sP_base + nxt_p * 16 * P_COLS, rel_proj, rel_extent, d_base - BC);
        }

        wgmma_wait_group<0>();

        uint32_t a_p[4][4];
        if (wg_active && warp_active) {
            compute_warp_rpb_bias<P_COLS, 80, kFwdWgmmaBiasStride>(
                sBias_w, r_reg, sP_base + cur_p * 16 * P_COLS + warp * 16);

            const bool full_tile = (q_warp0 + 15 < T) &&
                                   (k0 + BC <= q_warp0 + 1) &&
                                   (window_size <= 0 || (q_warp0 + 15 - k0) < window_size);
            float tile_max0 = -1e30f;
            float tile_max1 = -1e30f;

            if (full_tile) {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    const int kl0 = ng * 8 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const float r00 = sBias_w[ql0 * kFwdWgmmaBiasStride + (64 + ql0 - kl0)] * kLog2e;
                    const float r01 = sBias_w[ql0 * kFwdWgmmaBiasStride + (64 + ql0 - kl1)] * kLog2e;
                    const float r10 = sBias_w[ql1 * kFwdWgmmaBiasStride + (64 + ql1 - kl0)] * kLog2e;
                    const float r11 = sBias_w[ql1 * kFwdWgmmaBiasStride + (64 + ql1 - kl1)] * kLog2e;
                    s_acc[ng * 4 + 0] = fmaf(s_acc[ng * 4 + 0], kAttnScaleLog2, r00);
                    s_acc[ng * 4 + 1] = fmaf(s_acc[ng * 4 + 1], kAttnScaleLog2, r01);
                    s_acc[ng * 4 + 2] = fmaf(s_acc[ng * 4 + 2], kAttnScaleLog2, r10);
                    s_acc[ng * 4 + 3] = fmaf(s_acc[ng * 4 + 3], kAttnScaleLog2, r11);
                    tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[ng * 4 + 0], s_acc[ng * 4 + 1]));
                    tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[ng * 4 + 2], s_acc[ng * 4 + 3]));
                }
            } else {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    const int kl0 = ng * 8 + tid * 2;
                    const int kl1 = kl0 + 1;
                    const int gk0 = k0 + kl0;
                    const int gk1 = k0 + kl1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    const int d00 = g_q0 - gk0;
                    const int d01 = g_q0 - gk1;
                    const int d10 = g_q1 - gk0;
                    const int d11 = g_q1 - gk1;
                    const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
                    const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
                    const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
                    const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
                    s_acc[ng * 4 + 0] = v00 ? fmaf(s_acc[ng * 4 + 0], kAttnScaleLog2, sBias_w[ql0 * kFwdWgmmaBiasStride + (64 + ql0 - kl0)] * kLog2e) : -1e30f;
                    s_acc[ng * 4 + 1] = v01 ? fmaf(s_acc[ng * 4 + 1], kAttnScaleLog2, sBias_w[ql0 * kFwdWgmmaBiasStride + (64 + ql0 - kl1)] * kLog2e) : -1e30f;
                    s_acc[ng * 4 + 2] = v10 ? fmaf(s_acc[ng * 4 + 2], kAttnScaleLog2, sBias_w[ql1 * kFwdWgmmaBiasStride + (64 + ql1 - kl0)] * kLog2e) : -1e30f;
                    s_acc[ng * 4 + 3] = v11 ? fmaf(s_acc[ng * 4 + 3], kAttnScaleLog2, sBias_w[ql1 * kFwdWgmmaBiasStride + (64 + ql1 - kl1)] * kLog2e) : -1e30f;
                    tile_max0 = fmaxf(tile_max0, fmaxf(s_acc[ng * 4 + 0], s_acc[ng * 4 + 1]));
                    tile_max1 = fmaxf(tile_max1, fmaxf(s_acc[ng * 4 + 2], s_acc[ng * 4 + 3]));
                }
            }

            tile_max0 = reduce_max_quad(tile_max0);
            tile_max1 = reduce_max_quad(tile_max1);

            const float m_new0 = (tile_max0 > -1e29f) ? fmaxf(m_r0, tile_max0) : m_r0;
            const float m_new1 = (tile_max1 > -1e29f) ? fmaxf(m_r1, tile_max1) : m_r1;
            const bool need_rescale = (m_new0 > m_r0) || (m_new1 > m_r1);
            if (__any_sync(0xffffffffu, need_rescale)) {
                const float alpha0 = (m_r0 > -1e29f) ? fast_exp2f(m_r0 - m_new0) : 0.0f;
                const float alpha1 = (m_r1 > -1e29f) ? fast_exp2f(m_r1 - m_new1) : 0.0f;
                l_r0 *= alpha0;
                l_r1 *= alpha1;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    #pragma unroll
                    for (int d8 = 0; d8 < 8; ++d8) {
                        o_acc[p][d8 * 4 + 0] *= alpha0;
                        o_acc[p][d8 * 4 + 1] *= alpha0;
                        o_acc[p][d8 * 4 + 2] *= alpha1;
                        o_acc[p][d8 * 4 + 3] *= alpha1;
                    }
                }
            }
            m_r0 = m_new0;
            m_r1 = m_new1;

            float tile_sum0 = 0.0f;
            float tile_sum1 = 0.0f;
            if (full_tile) {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    s_acc[ng * 4 + 0] = fast_exp2f(s_acc[ng * 4 + 0] - m_r0);
                    s_acc[ng * 4 + 1] = fast_exp2f(s_acc[ng * 4 + 1] - m_r0);
                    s_acc[ng * 4 + 2] = fast_exp2f(s_acc[ng * 4 + 2] - m_r1);
                    s_acc[ng * 4 + 3] = fast_exp2f(s_acc[ng * 4 + 3] - m_r1);
                    tile_sum0 += s_acc[ng * 4 + 0] + s_acc[ng * 4 + 1];
                    tile_sum1 += s_acc[ng * 4 + 2] + s_acc[ng * 4 + 3];
                }
            } else {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    const int gk0 = k0 + ng * 8 + tid * 2;
                    const int gk1 = gk0 + 1;
                    const bool k0_ok = (gk0 < T);
                    const bool k1_ok = (gk1 < T);
                    const int d00 = g_q0 - gk0;
                    const int d01 = g_q0 - gk1;
                    const int d10 = g_q1 - gk0;
                    const int d11 = g_q1 - gk1;
                    const bool v00 = q0_ok && k0_ok && d00 >= 0 && (window_size <= 0 || d00 < window_size);
                    const bool v01 = q0_ok && k1_ok && d01 >= 0 && (window_size <= 0 || d01 < window_size);
                    const bool v10 = q1_ok && k0_ok && d10 >= 0 && (window_size <= 0 || d10 < window_size);
                    const bool v11 = q1_ok && k1_ok && d11 >= 0 && (window_size <= 0 || d11 < window_size);
                    s_acc[ng * 4 + 0] = v00 ? fast_exp2f(s_acc[ng * 4 + 0] - m_r0) : 0.0f;
                    s_acc[ng * 4 + 1] = v01 ? fast_exp2f(s_acc[ng * 4 + 1] - m_r0) : 0.0f;
                    s_acc[ng * 4 + 2] = v10 ? fast_exp2f(s_acc[ng * 4 + 2] - m_r1) : 0.0f;
                    s_acc[ng * 4 + 3] = v11 ? fast_exp2f(s_acc[ng * 4 + 3] - m_r1) : 0.0f;
                    tile_sum0 += s_acc[ng * 4 + 0] + s_acc[ng * 4 + 1];
                    tile_sum1 += s_acc[ng * 4 + 2] + s_acc[ng * 4 + 3];
                }
            }
            l_r0 += reduce_sum_quad(tile_sum0);
            l_r1 += reduce_sum_quad(tile_sum1);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ng0 = ks * 2;
                const int ng1 = ks * 2 + 1;
                a_p[ks][0] = pack_bf16x2(s_acc[ng0 * 4 + 0], s_acc[ng0 * 4 + 1]);
                a_p[ks][1] = pack_bf16x2(s_acc[ng0 * 4 + 2], s_acc[ng0 * 4 + 3]);
                a_p[ks][2] = pack_bf16x2(s_acc[ng1 * 4 + 0], s_acc[ng1 * 4 + 1]);
                a_p[ks][3] = pack_bf16x2(s_acc[ng1 * 4 + 2], s_acc[ng1 * 4 + 3]);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                a_p[ks][0] = 0u; a_p[ks][1] = 0u; a_p[ks][2] = 0u; a_p[ks][3] = 0u;
            }
        }

        const uint64_t desc_v0 = wgmma_make_desc_sw128(sV_base + cur_s * 8192);
        const uint64_t desc_v1 = desc_v0 + 512ull;
        wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint64_t step_k = ks * 128ull; /* 16 K-rows * 128 B = 2048 B >> 4 */
            wgmma_m64n64k16_bf16_rs<1>(o_acc[0], a_p[ks], desc_v0 + step_k);
            wgmma_m64n64k16_bf16_rs<1>(o_acc[1], a_p[ks], desc_v1 + step_k);
        }
        wgmma_commit_group();

        cp_async_wait<1>();
        wgmma_wait_group<0>();
        __syncthreads();

        if (++cur_s == STAGES) cur_s = 0;
        if (++pf_s == STAGES) pf_s = 0;
    }

    if (num_k_tiles > 0) {
        cp_async_wait<0>();
    }

    if (warp_has_q) {
        const size_t lse_base = (static_cast<size_t>(b) * H + h) * T;
        const size_t sink_base = static_cast<size_t>(b) * T * H + h;
        const float l0 = fmaxf(l_r0, 1e-30f);
        const float l1 = fmaxf(l_r1, 1e-30f);

        if (q0_ok) {
            const float lse0 = (m_r0 + __log2f(l0)) * kLn2;
            const float sk0 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q0) * H));
            const float gate0 = fast_sigmoidf(lse0 - sk0);
            const float scale0 = gate0 / l0;
            __nv_bfloat16* row_ptr = O + (static_cast<size_t>(b) * T + g_q0) * q_stride + h * DH;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    st_cs_bf16x2(row_ptr + p * 64 + ng * 8 + tid * 2,
                                 o_acc[p][ng * 4 + 0] * scale0,
                                 o_acc[p][ng * 4 + 1] * scale0);
                }
            }
            if (tid == 0) lse_out[lse_base + g_q0] = lse0;
        }
        if (q1_ok) {
            const float lse1 = (m_r1 + __log2f(l1)) * kLn2;
            const float sk1 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q1) * H));
            const float gate1 = fast_sigmoidf(lse1 - sk1);
            const float scale1 = gate1 / l1;
            __nv_bfloat16* row_ptr = O + (static_cast<size_t>(b) * T + g_q1) * q_stride + h * DH;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    st_cs_bf16x2(row_ptr + p * 64 + ng * 8 + tid * 2,
                                 o_acc[p][ng * 4 + 2] * scale1,
                                 o_acc[p][ng * 4 + 3] * scale1);
                }
            }
            if (tid == 0) lse_out[lse_base + g_q1] = lse1;
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)r_in; (void)rel_proj; (void)sink;
    (void)O; (void)lse_out; (void)T; (void)H; (void)Hkv; (void)rel_extent; (void)window_size;
#endif
}

/* ---- Hopper Kernel 2: Backward dQ Fused-Rel WGMMA (BR=64, BC=64, 1 WG, 2 CTAs/SM) ---- */
__global__ void __launch_bounds__(128, 2) k_rpb_attn_bwd_dq_128_wgmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const __nv_bfloat16* __restrict__ O,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ d_r_out,
    float* __restrict__ d_rel_proj_f32,
    __nv_bfloat16* __restrict__ d_sink,
    float* __restrict__ D_out,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size,
    int n_drp_parts
) {
#if OSAI_IS_SM90A
    constexpr int DH = 128;
    constexpr int THREADS = 128;
    constexpr int BR = 64;
    constexpr int BC = 64;
    constexpr int P_COLS = 128;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ_base   = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDqWgmmaSmemQOff);
    __nv_bfloat16* sdO_base  = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDqWgmmaSmemDOOff);
    __nv_bfloat16* sK_base   = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDqWgmmaSmemKOff);
    __nv_bfloat16* sV_base   = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDqWgmmaSmemVOff);
    __nv_bfloat16* sP_base   = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDqWgmmaSmemPOff);
    uint8_t*       work_base = smem_raw + kBwdDqWgmmaSmemWorkOff;
    __nv_bfloat16* sR_alias  = reinterpret_cast<__nv_bfloat16*>(work_base);

    const int h = static_cast<int>(blockIdx.x);
    const int q_tile = static_cast<int>(gridDim.y - 1u - blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int q0 = q_tile * BR;
    const int q_warp0 = q0 + warp * 16;
    const int g_q0 = q_warp0 + gid;
    const int g_q1 = g_q0 + 8;
    const bool warp_has_q = (q_warp0 < T);
    const bool q0_ok = (g_q0 < T);
    const bool q1_ok = (g_q1 < T);

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t r_stride = static_cast<size_t>(H) * 16;

    const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* o_head = O + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* do_head = dO + (static_cast<size_t>(b) * T * H + h) * DH;
    const __nv_bfloat16* r_head = r_in + (static_cast<size_t>(b) * T * H + h) * 16;
    const float* lse_head = lse_buf + (static_cast<size_t>(b) * H + h) * T;
    const size_t sink_base = static_cast<size_t>(b) * T * H + h;

    if (q0 + BR <= T) {
        load_64x128_split_sw128_l2<THREADS, true>(sQ_base, sQ_base + 4096, q_head, q_stride, q0, T);
        load_64x128_split_sw128_l2<THREADS, true>(sdO_base, sdO_base + 4096, do_head, q_stride, q0, T);
        load_r_tile_noswz<BR, THREADS, true, true>(sR_alias, r_head, r_stride, q0, T);
    } else {
        load_64x128_split_sw128_l2<THREADS, false>(sQ_base, sQ_base + 4096, q_head, q_stride, q0, T);
        load_64x128_split_sw128_l2<THREADS, false>(sdO_base, sdO_base + 4096, do_head, q_stride, q0, T);
        load_r_tile_noswz<BR, THREADS, false, true>(sR_alias, r_head, r_stride, q0, T);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t r_reg[4];
    uint32_t rt_reg[4];
    ldmatrix_a_16x16_noswz<16>(r_reg, sR_alias, warp * 16, 0);
    ldmatrix_a_trans_16x16_noswz<16>(rt_reg, sR_alias, warp * 16, 0);

    float d_r0 = 0.0f;
    float d_r1 = 0.0f;
    if (q0_ok) {
        const int r = warp * 16 + gid;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c8 = tid + e * 4;
            const int is_hi = c8 >> 3;
            const int c8_swz = (c8 & 7) ^ (r & 7);
            const int4 dv = *reinterpret_cast<const int4*>(sdO_base + is_hi * 4096 + r * 64 + (c8_swz << 3));
            const int4 ov = __ldg(reinterpret_cast<const int4*>(
                o_head + static_cast<size_t>(g_q0) * q_stride + (c8 << 3)));
            d_r0 += dot8_bf16_int4(ov, dv);
        }
    }
    if (q1_ok) {
        const int r = warp * 16 + gid + 8;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int c8 = tid + e * 4;
            const int is_hi = c8 >> 3;
            const int c8_swz = (c8 & 7) ^ (r & 7);
            const int4 dv = *reinterpret_cast<const int4*>(sdO_base + is_hi * 4096 + r * 64 + (c8_swz << 3));
            const int4 ov = __ldg(reinterpret_cast<const int4*>(
                o_head + static_cast<size_t>(g_q1) * q_stride + (c8 << 3)));
            d_r1 += dot8_bf16_int4(ov, dv);
        }
    }
    d_r0 = reduce_sum_quad(d_r0);
    d_r1 = reduce_sum_quad(d_r1);

    float lse_r0 = 0.0f;
    float lse_r1 = 0.0f;
    float gate_r0 = 0.0f;
    float gate_r1 = 0.0f;
    if (q0_ok) {
        const float l0_nat = __ldg(lse_head + g_q0);
        const float sk0 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q0) * H));
        lse_r0 = l0_nat * kLog2e;
        gate_r0 = fast_sigmoidf(l0_nat - sk0);
        if (tid == 0) {
            d_sink[sink_base + static_cast<size_t>(g_q0) * H] = __float2bfloat16_rn(-d_r0 * (1.0f - gate_r0));
            if (D_out != nullptr) D_out[(static_cast<size_t>(b) * H + h) * T + g_q0] = d_r0;
        }
    }
    if (q1_ok) {
        const float l1_nat = __ldg(lse_head + g_q1);
        const float sk1 = __bfloat162float(__ldg(sink + sink_base + static_cast<size_t>(g_q1) * H));
        lse_r1 = l1_nat * kLog2e;
        gate_r1 = fast_sigmoidf(l1_nat - sk1);
        if (tid == 0) {
            d_sink[sink_base + static_cast<size_t>(g_q1) * H] = __float2bfloat16_rn(-d_r1 * (1.0f - gate_r1));
            if (D_out != nullptr) D_out[(static_cast<size_t>(b) * H + h) * T + g_q1] = d_r1;
        }
    }

    float dq_acc[2][32];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) dq_acc[p][i] = 0.0f;
    }
    float dr_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float drp_tail_r0 = 0.0f;
    float drp_tail_r1 = 0.0f;

    const int max_rel = rel_extent - 1;
    const int k_min = (window_size > 0 && q0 >= window_size) ? (q0 - window_size + 1) : 0;
    const int k_start = (k_min / BC) * BC;
    const int max_k = min(T, q0 + BR);
    const int num_k_tiles = (max_k > k_start) ? ((max_k - k_start + BC - 1) / BC) : 0;
    const int warp_k_min = (window_size > 0 && q_warp0 >= window_size) ? (q_warp0 - window_size + 1) : 0;
    const int warp_k_max = min(T - 1, q_warp0 + 15);
    const bool want_drp = (d_rel_proj_f32 != nullptr);

    float* drp_base = nullptr;
    if (want_drp) {
        if (n_drp_parts > 1) {
            const uint32_t cta_id = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
            const uint32_t np = static_cast<uint32_t>(n_drp_parts);
            const uint32_t part = ((np & (np - 1u)) == 0u) ? (cta_id & (np - 1u)) : (cta_id % np);
            drp_base = d_rel_proj_f32 + static_cast<size_t>(part) * static_cast<size_t>(16) * static_cast<size_t>(rel_extent);
        } else {
            drp_base = d_rel_proj_f32;
        }
    }
    const bool use_drp_v2 = want_drp &&
                            ((rel_extent & 1) == 0) &&
                            ((reinterpret_cast<uintptr_t>(drp_base) & 7u) == 0u);
    const unsigned max_d_direct = static_cast<unsigned>(
        (window_size > 0 && window_size < max_rel) ? window_size : max_rel);

    auto issue_kv = [&](int k_pos, int stage) {
        __nv_bfloat16* sK_dst = sK_base + stage * 8192;
        __nv_bfloat16* sV_dst = sV_base + stage * 8192;
        if (k_pos + BC <= T) {
            load_64x128_split_sw128_l2<THREADS, true>(sK_dst, sK_dst + 4096, k_head, kv_stride, k_pos, T);
            load_64x128_split_sw128_l2<THREADS, true>(sV_dst, sV_dst + 4096, v_head, kv_stride, k_pos, T);
        } else {
            load_64x128_split_sw128_l2<THREADS, false>(sK_dst, sK_dst + 4096, k_head, kv_stride, k_pos, T);
            load_64x128_split_sw128_l2<THREADS, false>(sV_dst, sV_dst + 4096, v_head, kv_stride, k_pos, T);
        }
    };

    if (num_k_tiles > 0) {
        issue_kv(k_start, 0);
        cp_async_commit();
        /* Even-aligned distance base: d_base = q0 - (k_start + 64) is a multiple of 64. */
        load_rel_proj_tile_wgmma<P_COLS, P_COLS, THREADS>(sP_base, rel_proj, rel_extent, q0 - (k_start + BC));
        cp_async_wait<0>();
        __syncthreads();
    }

    const uint64_t desc_q0  = wgmma_make_desc_sw128(sQ_base);
    const uint64_t desc_q1  = desc_q0 + 512ull;
    const uint64_t desc_do0 = wgmma_make_desc_sw128(sdO_base);
    const uint64_t desc_do1 = desc_do0 + 512ull;

    float* sBias_w = reinterpret_cast<float*>(work_base + warp * kBwdDqWgmmaWorkBytes);
    __nv_bfloat16* sdS_w = reinterpret_cast<__nv_bfloat16*>(work_base + warp * kBwdDqWgmmaWorkBytes);
    const __nv_bfloat16* sP_cs0 = sP_base + 32 + warp * 16;
    const __nv_bfloat16* sP_cs1 = sP_base + warp * 16;
    float* drp_row0 = want_drp ? (drp_base + static_cast<size_t>(gid) * rel_extent) : nullptr;
    float* drp_row1 = want_drp ? (drp_row0 + static_cast<size_t>(8) * rel_extent) : nullptr;

    for (int kt_idx = 0; kt_idx < num_k_tiles; ++kt_idx) {
        const int cur = kt_idx & 1;
        const int nxt = cur ^ 1;
        const int k0 = k_start + kt_idx * BC;
        const int d_base = q0 - (k0 + BC);
        const bool has_nxt = (kt_idx + 1 < num_k_tiles);

        const uint64_t desc_k0 = wgmma_make_desc_sw128(sK_base + cur * 8192);
        const uint64_t desc_k1 = desc_k0 + 512ull;
        const uint64_t desc_v0 = wgmma_make_desc_sw128(sV_base + cur * 8192);
        const uint64_t desc_v1 = desc_v0 + 512ull;

        float s_acc[32];
        float dp_acc[32];
        wgmma_fence();
        wgmma_m64n64k16_bf16_ss_init<0, 0>(s_acc, desc_q0 + 0ull, desc_k0 + 0ull);
        #pragma unroll
        for (int ks = 1; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(s_acc, desc_q0 + ks * 2ull, desc_k0 + ks * 2ull);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(s_acc, desc_q1 + ks * 2ull, desc_k1 + ks * 2ull);
        }
        wgmma_m64n64k16_bf16_ss_init<0, 0>(dp_acc, desc_do0 + 0ull, desc_v0 + 0ull);
        #pragma unroll
        for (int ks = 1; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(dp_acc, desc_do0 + ks * 2ull, desc_v0 + ks * 2ull);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(dp_acc, desc_do1 + ks * 2ull, desc_v1 + ks * 2ull);
        }
        wgmma_commit_group();

        if (has_nxt) {
            issue_kv(k0 + BC, nxt);
            cp_async_commit();
        }

        wgmma_wait_group<0>();

        const bool warp_active = warp_has_q && (k0 <= warp_k_max) && ((k0 + BC) > warp_k_min);
        if (warp_active) {
            compute_warp_rpb_bias<P_COLS, 48, kBwdDqWgmmaBiasStride>(sBias_w, r_reg, sP_cs0);
        }

        uint32_t a_ds0[2][4];
        uint32_t a_ds1[2][4];
        bwd_dq_wgmma_process_subtile<0>(
            a_ds0, dr_acc, drp_tail_r0, drp_tail_r1,
            s_acc, dp_acc, r_reg, rt_reg,
            sBias_w, sdS_w, sP_cs0, drp_row0, drp_row1,
            lse_r0, lse_r1, gate_r0, gate_r1, d_r0, d_r1,
            q_warp0, g_q0, g_q1, q0_ok, q1_ok,
            k0, d_base, warp, gid, tid,
            T, max_rel, window_size, max_d_direct,
            warp_active, want_drp, use_drp_v2, /*emit_drp_now=*/true
        );
        bwd_dq_wgmma_process_subtile<1>(
            a_ds1, dr_acc, drp_tail_r0, drp_tail_r1,
            s_acc, dp_acc, r_reg, rt_reg,
            sBias_w, sdS_w, sP_cs1, drp_row0, drp_row1,
            lse_r0, lse_r1, gate_r0, gate_r1, d_r0, d_r1,
            q_warp0, g_q0, g_q1, q0_ok, q1_ok,
            k0, d_base, warp, gid, tid,
            T, max_rel, window_size, max_d_direct,
            warp_active, want_drp, use_drp_v2, /*emit_drp_now=*/false
        );

        /* dQ += dS @ K via Hopper RS WGMMA reusing self-transpose SWIZZLE_128B sK (TRANS_B=1). */
        wgmma_fence();
        wgmma_m64n64k16_bf16_rs<1>(dq_acc[0], a_ds0[0], desc_k0 + 0ull);
        wgmma_m64n64k16_bf16_rs<1>(dq_acc[1], a_ds0[0], desc_k1 + 0ull);
        wgmma_m64n64k16_bf16_rs<1>(dq_acc[0], a_ds0[1], desc_k0 + 128ull);
        wgmma_m64n64k16_bf16_rs<1>(dq_acc[1], a_ds0[1], desc_k1 + 128ull);
        wgmma_m64n64k16_bf16_rs<1>(dq_acc[0], a_ds1[0], desc_k0 + 256ull);
        wgmma_m64n64k16_bf16_rs<1>(dq_acc[1], a_ds1[0], desc_k1 + 256ull);
        wgmma_m64n64k16_bf16_rs<1>(dq_acc[0], a_ds1[1], desc_k0 + 384ull);
        wgmma_m64n64k16_bf16_rs<1>(dq_acc[1], a_ds1[1], desc_k1 + 384ull);
        wgmma_commit_group();

        /* Overlap next-tile sP load and cs=1 REDG.E.ADD.F32x2 emission with dQ WGMMA. */
        auto emit_cs1_drp = [&]() {
            if (warp_active && want_drp) {
                const int d_warp_base = d_base + warp * 16;
                const bool interior_v2 = use_drp_v2 &&
                                         (d_warp_base >= 0) &&
                                         (d_warp_base + 47 < static_cast<int>(max_d_direct));
                auto emit_drp = [&](float* row_ptr, float& tail_acc, int d_val, float v) {
                    if (v != 0.0f) {
                        if (static_cast<unsigned>(d_val) < max_d_direct) {
                            red_global_add_f32(row_ptr + d_val, v);
                        } else if (d_val >= max_rel && (window_size <= 0 || d_val < window_size)) {
                            tail_acc += v;
                        }
                    }
                };
                #pragma unroll
                for (int n16 = 0; n16 < 3; ++n16) {
                    uint32_t dsb0[2], dsb1[2];
                    float drp0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float drp1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    ldmatrix_b_trans_16x16_noswz<48>(dsb0, dsb1, sdS_w, 0, n16 * 2);
                    mma_m16n8k16_bf16(drp0, rt_reg, dsb0);
                    mma_m16n8k16_bf16(drp1, rt_reg, dsb1);

                    const int d0 = d_warp_base + n16 * 16 + tid * 2;
                    const int d1 = d0 + 8;
                    if (interior_v2) {
                        if (drp0[0] != 0.0f || drp0[1] != 0.0f) red_global_add_f32x2(drp_row0 + d0, drp0[0], drp0[1]);
                        if (drp0[2] != 0.0f || drp0[3] != 0.0f) red_global_add_f32x2(drp_row1 + d0, drp0[2], drp0[3]);
                        if (drp1[0] != 0.0f || drp1[1] != 0.0f) red_global_add_f32x2(drp_row0 + d1, drp1[0], drp1[1]);
                        if (drp1[2] != 0.0f || drp1[3] != 0.0f) red_global_add_f32x2(drp_row1 + d1, drp1[2], drp1[3]);
                    } else {
                        emit_drp(drp_row0, drp_tail_r0, d0,     drp0[0]);
                        emit_drp(drp_row0, drp_tail_r0, d0 + 1, drp0[1]);
                        emit_drp(drp_row1, drp_tail_r1, d0,     drp0[2]);
                        emit_drp(drp_row1, drp_tail_r1, d0 + 1, drp0[3]);
                        emit_drp(drp_row0, drp_tail_r0, d1,     drp1[0]);
                        emit_drp(drp_row0, drp_tail_r0, d1 + 1, drp1[1]);
                        emit_drp(drp_row1, drp_tail_r1, d1,     drp1[2]);
                        emit_drp(drp_row1, drp_tail_r1, d1 + 1, drp1[3]);
                    }
                }
            }
        };
        if (has_nxt) {
            __syncthreads();
            load_rel_proj_tile_wgmma<P_COLS, P_COLS, THREADS>(sP_base, rel_proj, rel_extent, d_base - BC);
            emit_cs1_drp();
            wgmma_wait_group<0>();
            cp_async_wait<0>();
            __syncthreads();
        } else {
            emit_cs1_drp();
            wgmma_wait_group<0>();
        }
    }

    if (want_drp) {
        drp_tail_r0 = reduce_sum_quad(drp_tail_r0);
        drp_tail_r1 = reduce_sum_quad(drp_tail_r1);
        if (tid == 0) {
            if (drp_tail_r0 != 0.0f) red_global_add_f32(drp_row0 + max_rel, drp_tail_r0);
            if (drp_tail_r1 != 0.0f) red_global_add_f32(drp_row1 + max_rel, drp_tail_r1);
        }
    }

    if (warp_has_q) {
        if (q0_ok) {
            __nv_bfloat16* row_ptr = dQ + (static_cast<size_t>(b) * T + g_q0) * q_stride + h * DH;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    st_cs_bf16x2(row_ptr + p * 64 + ng * 8 + tid * 2,
                                 dq_acc[p][ng * 4 + 0] * kAttnScale128,
                                 dq_acc[p][ng * 4 + 1] * kAttnScale128);
                }
            }
            __nv_bfloat16* dr_ptr = d_r_out + (static_cast<size_t>(b) * T + g_q0) * r_stride + h * 16;
            store_bf16_pair<true>(dr_ptr + tid * 2, dr_acc[0][0], dr_acc[0][1]);
            store_bf16_pair<true>(dr_ptr + 8 + tid * 2, dr_acc[1][0], dr_acc[1][1]);
        }
        if (q1_ok) {
            __nv_bfloat16* row_ptr = dQ + (static_cast<size_t>(b) * T + g_q1) * q_stride + h * DH;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    st_cs_bf16x2(row_ptr + p * 64 + ng * 8 + tid * 2,
                                 dq_acc[p][ng * 4 + 2] * kAttnScale128,
                                 dq_acc[p][ng * 4 + 3] * kAttnScale128);
                }
            }
            __nv_bfloat16* dr_ptr = d_r_out + (static_cast<size_t>(b) * T + g_q1) * r_stride + h * 16;
            store_bf16_pair<true>(dr_ptr + tid * 2, dr_acc[0][2], dr_acc[0][3]);
            store_bf16_pair<true>(dr_ptr + 8 + tid * 2, dr_acc[1][2], dr_acc[1][3]);
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)r_in; (void)rel_proj; (void)sink; (void)O;
    (void)lse_buf; (void)dO; (void)dQ; (void)d_r_out; (void)d_rel_proj_f32;
    (void)d_sink; (void)D_out; (void)T; (void)H; (void)Hkv; (void)rel_extent;
    (void)window_size; (void)n_drp_parts;
#endif
}

/* ---- Hopper Kernel 3: Backward dK/dV Fast Fused-Rel WGMMA (BK=64, BQ=64, 1 WG, 2 CTAs/SM) ---- */
__global__ void __launch_bounds__(128, 2) k_rpb_attn_bwd_dkdv_128_fast_wgmma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ r_in,
    const __nv_bfloat16* __restrict__ rel_proj,
    const __nv_bfloat16* __restrict__ sink,
    const float* __restrict__ D_buf,
    const float* __restrict__ lse_buf,
    const __nv_bfloat16* __restrict__ dO,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int T,
    int H,
    int Hkv,
    int rel_extent,
    int window_size
) {
#if OSAI_IS_SM90A
    constexpr int DH = 128;
    constexpr int THREADS = 128;
    constexpr int BK = 64;
    constexpr int BQ = 64;
    constexpr int P_COLS = 128;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sK_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDkdvWgmmaSmemKOff);
    __nv_bfloat16* sV_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDkdvWgmmaSmemVOff);
    __nv_bfloat16* sQ_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDkdvWgmmaSmemQOff);
    __nv_bfloat16* sdO_base   = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDkdvWgmmaSmemDOOff);
    __nv_bfloat16* sR_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDkdvWgmmaSmemROff);
    __nv_bfloat16* sP_base    = reinterpret_cast<__nv_bfloat16*>(smem_raw + kBwdDkdvWgmmaSmemPOff);
    float*         sBias_base = reinterpret_cast<float*>(smem_raw + kBwdDkdvWgmmaSmemBiasOff);
    float*         sLSE_base  = reinterpret_cast<float*>(smem_raw + kBwdDkdvWgmmaSmemLseOff);
    float*         sGate_base = reinterpret_cast<float*>(smem_raw + kBwdDkdvWgmmaSmemGateOff);
    float*         sD_base    = reinterpret_cast<float*>(smem_raw + kBwdDkdvWgmmaSmemDOff);

    const int gqa_ratio = H / Hkv;
    const int hkv = static_cast<int>(blockIdx.x);
    const int h_base = hkv * gqa_ratio;
    const int k_tile = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;

    const int k0 = k_tile * BK;
    const int k_warp0 = k0 + warp * 16;

    const size_t q_stride = static_cast<size_t>(H) * DH;
    const size_t kv_stride = static_cast<size_t>(Hkv) * DH;
    const size_t r_stride = static_cast<size_t>(H) * 16;

    const __nv_bfloat16* k_head = K + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    const __nv_bfloat16* v_head = V + (static_cast<size_t>(b) * T * Hkv + hkv) * DH;
    if (k0 + BK <= T) {
        load_64x128_split_sw128_l2<THREADS, true>(sK_base, sK_base + 4096, k_head, kv_stride, k0, T);
        load_64x128_split_sw128_l2<THREADS, true>(sV_base, sV_base + 4096, v_head, kv_stride, k0, T);
    } else {
        load_64x128_split_sw128_l2<THREADS, false>(sK_base, sK_base + 4096, k_head, kv_stride, k0, T);
        load_64x128_split_sw128_l2<THREADS, false>(sV_base, sV_base + 4096, v_head, kv_stride, k0, T);
    }
    cp_async_commit();

    float dk_acc[2][32];
    float dv_acc[2][32];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            dk_acc[p][i] = 0.0f;
            dv_acc[p][i] = 0.0f;
        }
    }

    const int64_t q_max_64 = (window_size > 0)
        ? (static_cast<int64_t>(k0) + BK + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T);
    const int q_max = (q_max_64 < static_cast<int64_t>(T)) ? static_cast<int>(q_max_64) : T;
    const int num_q_tiles = (q_max > k0) ? ((q_max - k0 + BQ - 1) / BQ) : 0;
    const int total_iters = gqa_ratio * num_q_tiles;

    int pf_gh = 0;
    int pf_q0 = k0;
    auto preload_q_scalars = [&](int stage, int h_id, int q0_val) {
        if (threadIdx.x < BQ) {
            const int gq = q0_val + static_cast<int>(threadIdx.x);
            if (gq < T) {
                const float l_nat = __ldg(lse_buf + (static_cast<size_t>(b) * H + h_id) * T + gq);
                const float sk = __bfloat162float(__ldg(sink + (static_cast<size_t>(b) * T + gq) * H + h_id));
                sLSE_base[stage * BQ + threadIdx.x] = l_nat * kLog2e;
                sGate_base[stage * BQ + threadIdx.x] = fast_sigmoidf(l_nat - sk);
                sD_base[stage * BQ + threadIdx.x] = __ldg(D_buf + (static_cast<size_t>(b) * H + h_id) * T + gq);
            } else {
                sLSE_base[stage * BQ + threadIdx.x] = 0.0f;
                sGate_base[stage * BQ + threadIdx.x] = 0.0f;
                sD_base[stage * BQ + threadIdx.x] = 0.0f;
            }
        }
    };
    auto issue_prefetch = [&](int stage) {
        const int h = h_base + pf_gh;
        const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * T * H + h) * DH;
        const __nv_bfloat16* do_head = dO + (static_cast<size_t>(b) * T * H + h) * DH;
        __nv_bfloat16* sQ_dst = sQ_base + stage * 8192;
        __nv_bfloat16* sdO_dst = sdO_base + stage * 8192;
        if (pf_q0 + BQ <= T) {
            load_64x128_split_sw128_l2<THREADS, true>(sQ_dst, sQ_dst + 4096, q_head, q_stride, pf_q0, T);
            load_64x128_split_sw128_l2<THREADS, true>(sdO_dst, sdO_dst + 4096, do_head, q_stride, pf_q0, T);
        } else {
            load_64x128_split_sw128_l2<THREADS, false>(sQ_dst, sQ_dst + 4096, q_head, q_stride, pf_q0, T);
            load_64x128_split_sw128_l2<THREADS, false>(sdO_dst, sdO_dst + 4096, do_head, q_stride, pf_q0, T);
        }
        cp_async_commit();
        pf_q0 += BQ;
        if (pf_q0 >= q_max) {
            pf_q0 = k0;
            ++pf_gh;
        }
    };
    auto issue_r_load = [&](int h_id, int q0_val) {
        const __nv_bfloat16* r_head = r_in + (static_cast<size_t>(b) * T * H + h_id) * 16;
        if (q0_val + BQ <= T) {
            load_r_tile_noswz<BQ, THREADS, true, true>(sR_base, r_head, r_stride, q0_val, T);
        } else {
            load_r_tile_noswz<BQ, THREADS, false, true>(sR_base, r_head, r_stride, q0_val, T);
        }
        cp_async_commit();
    };

    if (total_iters > 0) {
        issue_prefetch(0);
        issue_r_load(h_base, k0);
        load_rel_proj_tile_wgmma<P_COLS, P_COLS, THREADS>(sP_base, rel_proj, rel_extent, k0 - (k0 + BK));
        preload_q_scalars(0, h_base, k0);
        cp_async_wait<0>();
        __syncthreads();
    } else {
        cp_async_wait<0>();
    }

    const uint64_t desc_k0 = wgmma_make_desc_sw128(sK_base);
    const uint64_t desc_k1 = desc_k0 + 512ull;
    const uint64_t desc_v0 = wgmma_make_desc_sw128(sV_base);
    const uint64_t desc_v1 = desc_v0 + 512ull;
    float* sBias_w = sBias_base + warp * 16 * kBwdDkdvWgmmaBiasStride;

    const int64_t w_qmax_64 = (window_size > 0)
        ? (static_cast<int64_t>(k_warp0) + 15 + static_cast<int64_t>(window_size) - 1)
        : static_cast<int64_t>(T - 1);
    const int warp_q_max = (w_qmax_64 < static_cast<int64_t>(T - 1)) ? static_cast<int>(w_qmax_64) : (T - 1);

    int cur_q0 = k0;
    for (int iter = 0; iter < total_iters; ++iter) {
        const int cur = iter & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (iter + 1 < total_iters);
        const int nxt_q0_val = pf_q0;
        const int nxt_h_val = h_base + pf_gh;

        const uint64_t desc_q0  = wgmma_make_desc_sw128(sQ_base + cur * 8192);
        const uint64_t desc_q1  = desc_q0 + 512ull;
        const uint64_t desc_do0 = wgmma_make_desc_sw128(sdO_base + cur * 8192);
        const uint64_t desc_do1 = desc_do0 + 512ull;

        float s_t[32];
        float dp_t[32];
        wgmma_fence();
        wgmma_m64n64k16_bf16_ss_init<0, 0>(s_t, desc_k0 + 0ull, desc_q0 + 0ull);
        #pragma unroll
        for (int ks = 1; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(s_t, desc_k0 + ks * 2ull, desc_q0 + ks * 2ull);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(s_t, desc_k1 + ks * 2ull, desc_q1 + ks * 2ull);
        }
        wgmma_m64n64k16_bf16_ss_init<0, 0>(dp_t, desc_v0 + 0ull, desc_do0 + 0ull);
        #pragma unroll
        for (int ks = 1; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(dp_t, desc_v0 + ks * 2ull, desc_do0 + ks * 2ull);
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            wgmma_m64n64k16_bf16_ss<0, 0>(dp_t, desc_v1 + ks * 2ull, desc_do1 + ks * 2ull);
        }
        wgmma_commit_group();

        if (has_nxt) {
            issue_prefetch(nxt);
            preload_q_scalars(nxt, nxt_h_val, nxt_q0_val);
        }

        wgmma_wait_group<0>();

        const int q0 = cur_q0;
        const bool warp_active = (k_warp0 < T && q0 + BQ > k_warp0 && q0 <= warp_q_max);
        const float* sLSE_cur  = sLSE_base + cur * BQ;
        const float* sGate_cur = sGate_base + cur * BQ;
        const float* sD_cur    = sD_base + cur * BQ;

        uint32_t a_p[4][4];
        uint32_t a_ds[4][4];
        bwd_dkdv_wgmma_pack_qs<0>(a_p[0], a_ds[0], s_t, dp_t, sR_base, sP_base, sBias_w,
                                  sLSE_cur, sGate_cur, sD_cur, k_warp0, q0, warp, gid, tid, T, window_size, warp_active);
        bwd_dkdv_wgmma_pack_qs<1>(a_p[1], a_ds[1], s_t, dp_t, sR_base, sP_base, sBias_w,
                                  sLSE_cur, sGate_cur, sD_cur, k_warp0, q0, warp, gid, tid, T, window_size, warp_active);
        bwd_dkdv_wgmma_pack_qs<2>(a_p[2], a_ds[2], s_t, dp_t, sR_base, sP_base, sBias_w,
                                  sLSE_cur, sGate_cur, sD_cur, k_warp0, q0, warp, gid, tid, T, window_size, warp_active);
        bwd_dkdv_wgmma_pack_qs<3>(a_p[3], a_ds[3], s_t, dp_t, sR_base, sP_base, sBias_w,
                                  sLSE_cur, sGate_cur, sD_cur, k_warp0, q0, warp, gid, tid, T, window_size, warp_active);

        /* dV += P_T @ dO and dK += dS_T @ Q via Hopper RS WGMMA (TRANS_B=1). */
        wgmma_fence();
        #pragma unroll
        for (int qs = 0; qs < 4; ++qs) {
            const uint64_t step_q = qs * 128ull; /* 16 Q-rows * 128 B = 2048 B >> 4 */
            wgmma_m64n64k16_bf16_rs<1>(dv_acc[0], a_p[qs],  desc_do0 + step_q);
            wgmma_m64n64k16_bf16_rs<1>(dv_acc[1], a_p[qs],  desc_do1 + step_q);
            wgmma_m64n64k16_bf16_rs<1>(dk_acc[0], a_ds[qs], desc_q0 + step_q);
            wgmma_m64n64k16_bf16_rs<1>(dk_acc[1], a_ds[qs], desc_q1 + step_q);
        }
        wgmma_commit_group();

        if (has_nxt) {
            /* All warps finished reading sR/sP; overlap next sR/sP reload with dV/dK WGMMA. */
            __syncthreads();
            load_rel_proj_tile_wgmma<P_COLS, P_COLS, THREADS>(sP_base, rel_proj, rel_extent, nxt_q0_val - (k0 + BK));
            issue_r_load(nxt_h_val, nxt_q0_val);
            wgmma_wait_group<0>();
            cp_async_wait<0>();
            __syncthreads();
        } else {
            wgmma_wait_group<0>();
        }
        cur_q0 = nxt_q0_val;
    }

    if (k_warp0 < T) {
        const int g_k0 = k_warp0 + gid;
        const int g_k1 = g_k0 + 8;
        if (g_k0 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k0) * kv_stride + hkv * DH;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    st_cs_bf16x2(dk_row + p * 64 + ng * 8 + tid * 2,
                                 dk_acc[p][ng * 4 + 0] * kAttnScale128,
                                 dk_acc[p][ng * 4 + 1] * kAttnScale128);
                    st_cs_bf16x2(dv_row + p * 64 + ng * 8 + tid * 2,
                                 dv_acc[p][ng * 4 + 0],
                                 dv_acc[p][ng * 4 + 1]);
                }
            }
        }
        if (g_k1 < T) {
            __nv_bfloat16* dk_row = dK + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH;
            __nv_bfloat16* dv_row = dV + (static_cast<size_t>(b) * T + g_k1) * kv_stride + hkv * DH;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                #pragma unroll
                for (int ng = 0; ng < 8; ++ng) {
                    st_cs_bf16x2(dk_row + p * 64 + ng * 8 + tid * 2,
                                 dk_acc[p][ng * 4 + 2] * kAttnScale128,
                                 dk_acc[p][ng * 4 + 3] * kAttnScale128);
                    st_cs_bf16x2(dv_row + p * 64 + ng * 8 + tid * 2,
                                 dv_acc[p][ng * 4 + 2],
                                 dv_acc[p][ng * 4 + 3]);
                }
            }
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)r_in; (void)rel_proj; (void)sink; (void)D_buf;
    (void)lse_buf; (void)dO; (void)dK; (void)dV; (void)T; (void)H; (void)Hkv;
    (void)rel_extent; (void)window_size;
#endif
}

/* ===========================================================================
 * 2. L2Clip + Optional Scale + Optional Full-Layer tau(pos)
 * =========================================================================== */

__device__ __forceinline__ float compute_tau(int pos, float log_alpha, float n_floor) {
    if (log_alpha <= 0.0f) return 1.0f;
    const float ratio = (static_cast<float>(pos) + 1.0f) / n_floor;
    if (ratio <= 1.0f) return 1.0f;
    return fmaf(log_alpha, logf(ratio), 1.0f);
}

/* Fast vectorized specialization for D == 128 (16 threads/row x 8 BF16 = 128)
 * and D == 16 (2 threads/row x 8 BF16 = 16). */
template <int D_FIXED, bool HAS_SCALE>
__global__ void __launch_bounds__(128) k_l2_clip_fwd_vec8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t total_rows,
    int T,
    int H,
    float thr,
    int pos_offset,
    float log_alpha,
    float n_floor
) {
    constexpr int TPR = D_FIXED / 8; /* threads per row: 16 for D=128, 2 for D=16 */
    constexpr int ROWS_PER_CTA = 128 / TPR;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA + (threadIdx.x / TPR);
    if (row >= total_rows) return;
    const int lane_r = threadIdx.x & (TPR - 1);
    const int t = static_cast<int>((row / H) % T);

    const int4 xv = *reinterpret_cast<const int4*>(x + row * D_FIXED + (lane_r << 3));
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);

    float y[8];
    float sum_sq = 0.0f;
    if constexpr (HAS_SCALE) {
        const int h = static_cast<int>(row % H);
        const int4 sv = __ldg(reinterpret_cast<const int4*>(scale + static_cast<int64_t>(h) * D_FIXED + (lane_r << 3)));
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xp[i]);
            const float2 sf = __bfloat1622float2(sp[i]);
            y[i * 2 + 0] = xf.x * sf.x;
            y[i * 2 + 1] = xf.y * sf.y;
            sum_sq = fmaf(y[i * 2 + 0], y[i * 2 + 0], sum_sq);
            sum_sq = fmaf(y[i * 2 + 1], y[i * 2 + 1], sum_sq);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xp[i]);
            y[i * 2 + 0] = xf.x;
            y[i * 2 + 1] = xf.y;
            sum_sq = fmaf(xf.x, xf.x, sum_sq);
            sum_sq = fmaf(xf.y, xf.y, sum_sq);
        }
    }

    #pragma unroll
    for (int off = TPR / 2; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }

    const float nrm = sqrtf(sum_sq);
    const float clip = (nrm > thr) ? (thr / nrm) : 1.0f;
    const float mult = clip * compute_tau(pos_offset + t, log_alpha, n_floor);

    int4 ov;
    uint32_t* op = reinterpret_cast<uint32_t*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        op[i] = pack_bf16x2(y[i * 2 + 0] * mult, y[i * 2 + 1] * mult);
    }
    *reinterpret_cast<int4*>(out + row * D_FIXED + (lane_r << 3)) = ov;
}

template <bool HAS_SCALE>
__global__ void __launch_bounds__(128) k_l2_clip_fwd_generic(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    __nv_bfloat16* __restrict__ out,
    int64_t total_rows,
    int T,
    int H,
    int D,
    float thr,
    int pos_offset,
    float log_alpha,
    float n_floor
) {
    constexpr int WARPS_PER_CTA = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp;
    if (row >= total_rows) return;
    const int t = static_cast<int>((row / H) % T);

    const __nv_bfloat16* x_row = x + row * D;
    __nv_bfloat16* o_row = out + row * D;

    float sum_sq = 0.0f;
    for (int d = lane; d < D; d += 32) {
        float y = __bfloat162float(x_row[d]);
        if constexpr (HAS_SCALE) {
            const int h = static_cast<int>(row % H);
            y *= __bfloat162float(__ldg(scale + static_cast<int64_t>(h) * D + d));
        }
        sum_sq = fmaf(y, y, sum_sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }

    const float nrm = sqrtf(sum_sq);
    const float clip = (nrm > thr) ? (thr / nrm) : 1.0f;
    const float mult = clip * compute_tau(pos_offset + t, log_alpha, n_floor);

    for (int d = lane; d < D; d += 32) {
        float y = __bfloat162float(x_row[d]);
        if constexpr (HAS_SCALE) {
            const int h = static_cast<int>(row % H);
            y *= __bfloat162float(__ldg(scale + static_cast<int64_t>(h) * D + d));
        }
        o_row[d] = __float2bfloat16_rn(y * mult);
    }
}

/* Vectorized backward for D == 128 or D == 16 when d_scale_f32 == nullptr (no atomics). */
template <int D_FIXED, bool HAS_SCALE>
__global__ void __launch_bounds__(128) k_l2_clip_bwd_vec8_noscalegrad(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ dx,
    int64_t total_rows,
    int T,
    int H,
    float thr,
    int pos_offset,
    float log_alpha,
    float n_floor
) {
    constexpr int TPR = D_FIXED / 8;
    constexpr int ROWS_PER_CTA = 128 / TPR;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * ROWS_PER_CTA + (threadIdx.x / TPR);
    if (row >= total_rows) return;
    const int lane_r = threadIdx.x & (TPR - 1);
    const int t = static_cast<int>((row / H) % T);

    const int4 xv = *reinterpret_cast<const int4*>(x + row * D_FIXED + (lane_r << 3));
    const int4 dv = *reinterpret_cast<const int4*>(d_out + row * D_FIXED + (lane_r << 3));
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);

    float y[8];
    float g[8];
    float sum_sq = 0.0f;
    float dot_dy = 0.0f;
    if constexpr (HAS_SCALE) {
        const int h = static_cast<int>(row % H);
        const int4 sv = __ldg(reinterpret_cast<const int4*>(scale + static_cast<int64_t>(h) * D_FIXED + (lane_r << 3)));
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xp[i]);
            const float2 sf = __bfloat1622float2(sp[i]);
            const float2 df = __bfloat1622float2(dp[i]);
            y[i * 2 + 0] = xf.x * sf.x; y[i * 2 + 1] = xf.y * sf.y;
            g[i * 2 + 0] = df.x; g[i * 2 + 1] = df.y;
            sum_sq = fmaf(y[i * 2 + 0], y[i * 2 + 0], sum_sq);
            sum_sq = fmaf(y[i * 2 + 1], y[i * 2 + 1], sum_sq);
            dot_dy = fmaf(df.x, y[i * 2 + 0], dot_dy);
            dot_dy = fmaf(df.y, y[i * 2 + 1], dot_dy);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 xf = __bfloat1622float2(xp[i]);
            const float2 df = __bfloat1622float2(dp[i]);
            y[i * 2 + 0] = xf.x; y[i * 2 + 1] = xf.y;
            g[i * 2 + 0] = df.x; g[i * 2 + 1] = df.y;
            sum_sq = fmaf(xf.x, xf.x, sum_sq);
            sum_sq = fmaf(xf.y, xf.y, sum_sq);
            dot_dy = fmaf(df.x, xf.x, dot_dy);
            dot_dy = fmaf(df.y, xf.y, dot_dy);
        }
    }

    #pragma unroll
    for (int off = TPR / 2; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        dot_dy += __shfl_xor_sync(0xffffffffu, dot_dy, off);
    }

    const float nrm = sqrtf(sum_sq);
    const bool clipped = (nrm > thr);
    const float clip = clipped ? (thr / nrm) : 1.0f;
    const float mult = clip * compute_tau(pos_offset + t, log_alpha, n_floor);
    const float proj = clipped ? (dot_dy / sum_sq) : 0.0f;

    int4 dxv;
    uint32_t* dxp = reinterpret_cast<uint32_t*>(&dxv);
    if constexpr (HAS_SCALE) {
        const int h = static_cast<int>(row % H);
        const int4 sv = __ldg(reinterpret_cast<const int4*>(scale + static_cast<int64_t>(h) * D_FIXED + (lane_r << 3)));
        const __nv_bfloat162* sp_out = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 sf = __bfloat1622float2(sp_out[i]);
            const float gy0 = mult * fmaf(-proj, y[i * 2 + 0], g[i * 2 + 0]) * sf.x;
            const float gy1 = mult * fmaf(-proj, y[i * 2 + 1], g[i * 2 + 1]) * sf.y;
            dxp[i] = pack_bf16x2(gy0, gy1);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float gy0 = mult * fmaf(-proj, y[i * 2 + 0], g[i * 2 + 0]);
            const float gy1 = mult * fmaf(-proj, y[i * 2 + 1], g[i * 2 + 1]);
            dxp[i] = pack_bf16x2(gy0, gy1);
        }
    }
    *reinterpret_cast<int4*>(dx + row * D_FIXED + (lane_r << 3)) = dxv;
}

/* Split-BT persistent block-reduced backward for D == 128 or D == 16 with d_scale_f32 != NULL.
 * - HAS_TAU template eliminates 64-bit integer modulo when log_alpha <= 0.
 * - Pre-unpacks scale into float2 registers and converts x/d_out once per row.
 * - Contiguous [bt_begin, bt_end) chunk per split improves DRAM stream locality.
 * - Emits REDG.E.ADD.F32x4 (4x fewer atomic instructions) once per CTA at exit. */
template <int D_FIXED, bool HAS_TAU>
__global__ void __launch_bounds__(128) k_l2_clip_bwd_vec8_dscale(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ d_scale_f32,
    int B,
    int T,
    int H,
    float thr,
    int pos_offset,
    float log_alpha,
    float n_floor
) {
    constexpr int TPR = D_FIXED / 8;         /* 16 for D=128, 2 for D=16 */
    constexpr int ROWS_PER_CTA = 128 / TPR;  /* 8 for D=128, 64 for D=16 */

    __shared__ float smem_ds[ROWS_PER_CTA][D_FIXED];

    const int h = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);
    const int sub_row = threadIdx.x / TPR;
    const int lane_r = threadIdx.x & (TPR - 1);

    const int4 sv = __ldg(reinterpret_cast<const int4*>(scale + static_cast<int64_t>(h) * D_FIXED + (lane_r << 3)));
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float2 sf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sf[i] = __bfloat1622float2(sp[i]);
    }

    float ds_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t bt_total = static_cast<int64_t>(B) * T;
    const int64_t chunk = (bt_total + num_splits - 1) / num_splits;
    const int64_t bt_begin = static_cast<int64_t>(split) * chunk;
    const int64_t bt_end = min(bt_total, bt_begin + chunk);
    int64_t bt = bt_begin + sub_row;
    int t = 0;
    if constexpr (HAS_TAU) {
        if (bt < bt_end) t = static_cast<int>(bt % T);
    }

    for (; bt < bt_end; bt += ROWS_PER_CTA) {
        const int64_t row = bt * H + h;
        const int4 xv = *reinterpret_cast<const int4*>(x + row * D_FIXED + (lane_r << 3));
        const int4 dv = *reinterpret_cast<const int4*>(d_out + row * D_FIXED + (lane_r << 3));
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);

        float2 xf[4], df[4];
        float sum_sq = 0.0f;
        float dot_dy = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xf[i] = __bfloat1622float2(xp[i]);
            df[i] = __bfloat1622float2(dp[i]);
            const float y0 = xf[i].x * sf[i].x;
            const float y1 = xf[i].y * sf[i].y;
            sum_sq = fmaf(y0, y0, sum_sq);
            sum_sq = fmaf(y1, y1, sum_sq);
            dot_dy = fmaf(df[i].x, y0, dot_dy);
            dot_dy = fmaf(df[i].y, y1, dot_dy);
        }

        const uint32_t row_mask = (TPR == 16)
            ? ((sub_row & 1) ? 0xffff0000u : 0x0000ffffu)
            : (0x3u << (threadIdx.x & 30));
        #pragma unroll
        for (int off = TPR / 2; off > 0; off >>= 1) {
            sum_sq += __shfl_xor_sync(row_mask, sum_sq, off);
            dot_dy += __shfl_xor_sync(row_mask, dot_dy, off);
        }

        const float nrm = sqrtf(sum_sq);
        const bool clipped = (nrm > thr);
        const float clip = clipped ? (thr / nrm) : 1.0f;
        const float mult = HAS_TAU ? (clip * compute_tau(pos_offset + t, log_alpha, n_floor)) : clip;
        const float proj = clipped ? (dot_dy / sum_sq) : 0.0f;

        int4 dxv;
        uint32_t* dxp = reinterpret_cast<uint32_t*>(&dxv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y0 = xf[i].x * sf[i].x;
            const float y1 = xf[i].y * sf[i].y;
            const float gy0 = mult * fmaf(-proj, y0, df[i].x);
            const float gy1 = mult * fmaf(-proj, y1, df[i].y);
            ds_acc[i * 2 + 0] = fmaf(gy0, xf[i].x, ds_acc[i * 2 + 0]);
            ds_acc[i * 2 + 1] = fmaf(gy1, xf[i].y, ds_acc[i * 2 + 1]);
            dxp[i] = pack_bf16x2(gy0 * sf[i].x, gy1 * sf[i].y);
        }
        *reinterpret_cast<int4*>(dx + row * D_FIXED + (lane_r << 3)) = dxv;

        if constexpr (HAS_TAU) {
            t += ROWS_PER_CTA;
            while (t >= T) t -= T;
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        smem_ds[sub_row][(lane_r << 3) + k] = ds_acc[k];
    }
    __syncthreads();

    float* ds_row = d_scale_f32 + static_cast<int64_t>(h) * D_FIXED;
    if ((reinterpret_cast<uintptr_t>(ds_row) & 15u) == 0u) {
        if (threadIdx.x < (D_FIXED / 4)) {
            const int d0 = static_cast<int>(threadIdx.x) << 2;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_CTA; ++r) {
                t0 += smem_ds[r][d0 + 0];
                t1 += smem_ds[r][d0 + 1];
                t2 += smem_ds[r][d0 + 2];
                t3 += smem_ds[r][d0 + 3];
            }
            red_global_add_f32x4(ds_row + d0, t0, t1, t2, t3);
        }
    } else if (threadIdx.x < D_FIXED) {
        float total = 0.0f;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) {
            total += smem_ds[r][threadIdx.x];
        }
        red_global_add_f32(ds_row + threadIdx.x, total);
    }
}

/* Coalesced head-grouped backward for D == 16 with d_scale_f32 != NULL.
 * Processes H_GRP=8 contiguous heads per step (16 threads x 16B = 256 B =
 * 2 full 128B cache lines per bt row, zero wasted DRAM sectors!), emitting
 * ONE REDG.E.ADD.F32x4 per 4 floats of (h, d) at CTA exit. */
template <bool HAS_TAU>
__global__ void __launch_bounds__(128) k_l2_clip_bwd_d16_coalesced_dscale(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ d_scale_f32,
    int B,
    int T,
    int H,
    float thr,
    int pos_offset,
    float log_alpha,
    float n_floor
) {
    constexpr int D_FIXED = 16;
    constexpr int H_GRP = 8;
    constexpr int ROWS_PER_CTA = 8; /* 8 bt x 8 heads x 2 threads = 128 threads */

    __shared__ float smem_ds[ROWS_PER_CTA][H_GRP][D_FIXED]; /* 4096 B */

    const int h0 = static_cast<int>(blockIdx.x) * H_GRP;
    const int split = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);

    const int sub_bt = threadIdx.x >> 4;
    const int h_local = (threadIdx.x >> 1) & (H_GRP - 1);
    const int lane_r = threadIdx.x & 1;
    const int h = h0 + h_local;
    const bool h_ok = (h < H);

    float2 sf[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    if (h_ok) {
        const int4 sv = __ldg(reinterpret_cast<const int4*>(scale + static_cast<int64_t>(h) * D_FIXED + (lane_r << 3)));
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) sf[i] = __bfloat1622float2(sp[i]);
    }

    float ds_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int64_t bt_total = static_cast<int64_t>(B) * T;
    const int64_t chunk = (bt_total + num_splits - 1) / num_splits;
    const int64_t bt_begin = static_cast<int64_t>(split) * chunk;
    const int64_t bt_end = min(bt_total, bt_begin + chunk);
    int64_t bt = bt_begin + sub_bt;
    int t = 0;
    if constexpr (HAS_TAU) {
        if (bt < bt_end) t = static_cast<int>(bt % T);
    }

    for (; bt < bt_end; bt += ROWS_PER_CTA) {
        float2 xf[4], df[4];
        float sum_sq = 0.0f;
        float dot_dy = 0.0f;
        const int64_t row = bt * H + h;
        if (h_ok) {
            const int4 xv = *reinterpret_cast<const int4*>(x + row * D_FIXED + (lane_r << 3));
            const int4 dv = *reinterpret_cast<const int4*>(d_out + row * D_FIXED + (lane_r << 3));
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                xf[i] = __bfloat1622float2(xp[i]);
                df[i] = __bfloat1622float2(dp[i]);
                const float y0 = xf[i].x * sf[i].x;
                const float y1 = xf[i].y * sf[i].y;
                sum_sq = fmaf(y0, y0, sum_sq);
                sum_sq = fmaf(y1, y1, sum_sq);
                dot_dy = fmaf(df[i].x, y0, dot_dy);
                dot_dy = fmaf(df[i].y, y1, dot_dy);
            }
        }
        const uint32_t pair_mask = 0x3u << (threadIdx.x & 30);
        sum_sq += __shfl_xor_sync(pair_mask, sum_sq, 1);
        dot_dy += __shfl_xor_sync(pair_mask, dot_dy, 1);

        if (h_ok) {
            const float nrm = sqrtf(sum_sq);
            const bool clipped = (nrm > thr);
            const float clip = clipped ? (thr / nrm) : 1.0f;
            const float mult = HAS_TAU ? (clip * compute_tau(pos_offset + t, log_alpha, n_floor)) : clip;
            const float proj = clipped ? (dot_dy / sum_sq) : 0.0f;

            int4 dxv;
            uint32_t* dxp = reinterpret_cast<uint32_t*>(&dxv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y0 = xf[i].x * sf[i].x;
                const float y1 = xf[i].y * sf[i].y;
                const float gy0 = mult * fmaf(-proj, y0, df[i].x);
                const float gy1 = mult * fmaf(-proj, y1, df[i].y);
                ds_acc[i * 2 + 0] = fmaf(gy0, xf[i].x, ds_acc[i * 2 + 0]);
                ds_acc[i * 2 + 1] = fmaf(gy1, xf[i].y, ds_acc[i * 2 + 1]);
                dxp[i] = pack_bf16x2(gy0 * sf[i].x, gy1 * sf[i].y);
            }
            *reinterpret_cast<int4*>(dx + row * D_FIXED + (lane_r << 3)) = dxv;
        }
        if constexpr (HAS_TAU) {
            t += ROWS_PER_CTA;
            while (t >= T) t -= T;
        }
    }

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        smem_ds[sub_bt][h_local][(lane_r << 3) + k] = ds_acc[k];
    }
    __syncthreads();

    if ((reinterpret_cast<uintptr_t>(d_scale_f32) & 15u) == 0u) {
        if (threadIdx.x < (H_GRP * D_FIXED / 4)) {
            const int hl = static_cast<int>(threadIdx.x) >> 2;
            const int d0 = (static_cast<int>(threadIdx.x) & 3) << 2;
            const int hg = h0 + hl;
            if (hg < H) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                #pragma unroll
                for (int r = 0; r < ROWS_PER_CTA; ++r) {
                    t0 += smem_ds[r][hl][d0 + 0];
                    t1 += smem_ds[r][hl][d0 + 1];
                    t2 += smem_ds[r][hl][d0 + 2];
                    t3 += smem_ds[r][hl][d0 + 3];
                }
                red_global_add_f32x4(d_scale_f32 + static_cast<int64_t>(hg) * D_FIXED + d0, t0, t1, t2, t3);
            }
        }
    } else {
        const int hl = static_cast<int>(threadIdx.x) >> 4;
        const int d = static_cast<int>(threadIdx.x) & 15;
        const int hg = h0 + hl;
        if (hg < H) {
            float total = 0.0f;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_CTA; ++r) {
                total += smem_ds[r][hl][d];
            }
            red_global_add_f32(d_scale_f32 + static_cast<int64_t>(hg) * D_FIXED + d, total);
        }
    }
}

template <bool HAS_SCALE>
__global__ void __launch_bounds__(128) k_l2_clip_bwd_generic(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ d_scale_f32,
    int64_t total_rows,
    int T,
    int H,
    int D,
    float thr,
    int pos_offset,
    float log_alpha,
    float n_floor
) {
    constexpr int WARPS_PER_CTA = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_CTA + warp;
    if (row >= total_rows) return;
    const int h = static_cast<int>(row % H);
    const int t = static_cast<int>((row / H) % T);

    const __nv_bfloat16* x_row = x + row * D;
    const __nv_bfloat16* s_row = HAS_SCALE ? (scale + static_cast<int64_t>(h) * D) : nullptr;
    const __nv_bfloat16* do_row = d_out + row * D;
    __nv_bfloat16* dx_row = dx + row * D;

    float sum_sq = 0.0f;
    float dot_dy = 0.0f;
    for (int d = lane; d < D; d += 32) {
        float y = __bfloat162float(x_row[d]);
        if constexpr (HAS_SCALE) y *= __bfloat162float(__ldg(s_row + d));
        const float g = __bfloat162float(do_row[d]);
        sum_sq = fmaf(y, y, sum_sq);
        dot_dy = fmaf(g, y, dot_dy);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
        dot_dy += __shfl_xor_sync(0xffffffffu, dot_dy, off);
    }

    const float nrm = sqrtf(sum_sq);
    const bool clipped = (nrm > thr);
    const float clip = clipped ? (thr / nrm) : 1.0f;
    const float mult = clip * compute_tau(pos_offset + t, log_alpha, n_floor);
    const float proj = clipped ? (dot_dy / sum_sq) : 0.0f;

    for (int d = lane; d < D; d += 32) {
        const float xv = __bfloat162float(x_row[d]);
        const float sv = HAS_SCALE ? __bfloat162float(__ldg(s_row + d)) : 1.0f;
        const float y = xv * sv;
        const float g = __bfloat162float(do_row[d]);
        const float gy = mult * fmaf(-proj, y, g);
        dx_row[d] = __float2bfloat16_rn(gy * sv);
        if constexpr (HAS_SCALE) {
            if (d_scale_f32 != nullptr) {
                atomicAdd(d_scale_f32 + static_cast<int64_t>(h) * D + d, gy * xv);
            }
        }
    }
}

/* ===========================================================================
 * 3a. Inkling-2 Static 4-Tap Causal Depthwise ShortConv
 *     w_f32[C, 4]: w[c, 3] = lag 0, w[c, 2] = lag 1, w[c, 1] = lag 2, w[c, 0] = lag 3
 * =========================================================================== */

template <int T_TILE>
__global__ void __launch_bounds__(128) k_inkling_sconv_static_fwd(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int B,
    int T,
    int C
) {
    const int c = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * T_TILE;
    const int b = static_cast<int>(blockIdx.z);
    if (c >= C || b >= B || t0 >= T) return;

    const float4 wf = __ldg(reinterpret_cast<const float4*>(w + static_cast<size_t>(c) * 4));
    const float w0_res = 1.0f + wf.w; /* lag 0 + residual */
    const float w1 = wf.z;            /* lag 1 */
    const float w2 = wf.y;            /* lag 2 */
    const float w3 = wf.x;            /* lag 3 */

    const size_t base = static_cast<size_t>(b) * T * C + c;
    const __nv_bfloat16* x_ptr = x + base;
    __nv_bfloat16* y_ptr = y + base;

    float xp1 = (t0 >= 1) ? __bfloat162float(x_ptr[static_cast<size_t>(t0 - 1) * C]) : 0.0f;
    float xp2 = (t0 >= 2) ? __bfloat162float(x_ptr[static_cast<size_t>(t0 - 2) * C]) : 0.0f;
    float xp3 = (t0 >= 3) ? __bfloat162float(x_ptr[static_cast<size_t>(t0 - 3) * C]) : 0.0f;

    const int t_end = min(T, t0 + T_TILE);
    for (int t = t0; t < t_end; ++t) {
        const float xc = __bfloat162float(x_ptr[static_cast<size_t>(t) * C]);
        float acc = xc * w0_res;
        acc = fmaf(xp1, w1, acc);
        acc = fmaf(xp2, w2, acc);
        acc = fmaf(xp3, w3, acc);
        y_ptr[static_cast<size_t>(t) * C] = __float2bfloat16_rn(acc * kInvSqrt5);
        xp3 = xp2;
        xp2 = xp1;
        xp1 = xc;
    }
}

/* Persistent register-accumulated backward (scalar channel path for odd C or dw==NULL).
 * Accumulates dw0..dw3 across ALL assigned (b, t_tile) chunks in registers and
 * emits ONE single REDG.E.ADD.F32x4 per channel at CTA exit (16x-32x fewer atomics!). */
__global__ void __launch_bounds__(128) k_inkling_sconv_static_bwd_persist(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    int B,
    int T,
    int C,
    int t_chunk,
    int n_t_tiles
) {
    const int c = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
    if (c >= C) return;

    const float4 wf = __ldg(reinterpret_cast<const float4*>(w + static_cast<size_t>(c) * 4));
    const float w0_res = 1.0f + wf.w;
    const float w1 = wf.z;
    const float w2 = wf.y;
    const float w3 = wf.x;

    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    const int total_tiles = B * n_t_tiles;
    const int split = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);

    for (int bt = split; bt < total_tiles; bt += num_splits) {
        const int b = bt / n_t_tiles;
        const int t0 = (bt - b * n_t_tiles) * t_chunk;
        const int t_end = min(T, t0 + t_chunk);
        const size_t base = static_cast<size_t>(b) * T * C + c;
        const __nv_bfloat16* x_ptr = x + base;
        const __nv_bfloat16* dy_ptr = dy + base;
        __nv_bfloat16* dx_ptr = dx + base;

        float xp1 = (t0 >= 1) ? __bfloat162float(x_ptr[static_cast<size_t>(t0 - 1) * C]) : 0.0f;
        float xp2 = (t0 >= 2) ? __bfloat162float(x_ptr[static_cast<size_t>(t0 - 2) * C]) : 0.0f;
        float xp3 = (t0 >= 3) ? __bfloat162float(x_ptr[static_cast<size_t>(t0 - 3) * C]) : 0.0f;

        float dy0 = __bfloat162float(dy_ptr[static_cast<size_t>(t0) * C]) * kInvSqrt5;
        float dy1 = (t0 + 1 < T) ? (__bfloat162float(dy_ptr[static_cast<size_t>(t0 + 1) * C]) * kInvSqrt5) : 0.0f;
        float dy2 = (t0 + 2 < T) ? (__bfloat162float(dy_ptr[static_cast<size_t>(t0 + 2) * C]) * kInvSqrt5) : 0.0f;

        for (int t = t0; t < t_end; ++t) {
            const float xc = __bfloat162float(x_ptr[static_cast<size_t>(t) * C]);
            const float dy3 = (t + 3 < T) ? (__bfloat162float(dy_ptr[static_cast<size_t>(t + 3) * C]) * kInvSqrt5) : 0.0f;

            float g = dy0 * w0_res;
            g = fmaf(dy1, w1, g);
            g = fmaf(dy2, w2, g);
            g = fmaf(dy3, w3, g);
            dx_ptr[static_cast<size_t>(t) * C] = __float2bfloat16_rn(g);

            dw0 = fmaf(dy0, xc, dw0);
            dw1 = fmaf(dy0, xp1, dw1);
            dw2 = fmaf(dy0, xp2, dw2);
            dw3 = fmaf(dy0, xp3, dw3);

            xp3 = xp2; xp2 = xp1; xp1 = xc;
            dy0 = dy1; dy1 = dy2; dy2 = dy3;
        }
    }

    if (dw_f32 != nullptr) {
        float* dw_c = dw_f32 + static_cast<size_t>(c) * 4;
        if ((reinterpret_cast<uintptr_t>(dw_c) & 15u) == 0u) {
            red_global_add_f32x4(dw_c, dw3, dw2, dw1, dw0);
        } else {
            red_global_add_f32(dw_c + 3, dw0);
            red_global_add_f32(dw_c + 2, dw1);
            red_global_add_f32(dw_c + 1, dw2);
            red_global_add_f32(dw_c + 0, dw3);
        }
    }
}

/* Vectorized bf16x2 persistent backward (C even, 4B-aligned x/dy/dx, 16B-aligned dw_f32).
 * 32 lanes x 4 B = exact 128 B cache-line coalesced reads/writes per warp,
 * emitting ONE REDG.E.ADD.F32x4 per channel at CTA exit. */
__global__ void __launch_bounds__(128) k_inkling_sconv_static_bwd_vec2_persist(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    int B,
    int T,
    int C,
    int t_chunk,
    int n_t_tiles
) {
    const int c2 = static_cast<int>(blockIdx.x) * 128 + threadIdx.x;
    const int c_half = C >> 1;
    if (c2 >= c_half) return;
    const int c0 = c2 << 1;

    const float4 wf0 = __ldg(reinterpret_cast<const float4*>(w + static_cast<size_t>(c0) * 4));
    const float4 wf1 = __ldg(reinterpret_cast<const float4*>(w + static_cast<size_t>(c0 + 1) * 4));
    const float w0r_a = 1.0f + wf0.w, w1_a = wf0.z, w2_a = wf0.y, w3_a = wf0.x;
    const float w0r_b = 1.0f + wf1.w, w1_b = wf1.z, w2_b = wf1.y, w3_b = wf1.x;

    float dw0_a = 0.0f, dw1_a = 0.0f, dw2_a = 0.0f, dw3_a = 0.0f;
    float dw0_b = 0.0f, dw1_b = 0.0f, dw2_b = 0.0f, dw3_b = 0.0f;

    const int total_tiles = B * n_t_tiles;
    const int split = static_cast<int>(blockIdx.y);
    const int num_splits = static_cast<int>(gridDim.y);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
    const __nv_bfloat162* dy2 = reinterpret_cast<const __nv_bfloat162*>(dy);
    uint32_t* dx2 = reinterpret_cast<uint32_t*>(dx);
    const size_t stride2 = static_cast<size_t>(c_half);

    for (int bt = split; bt < total_tiles; bt += num_splits) {
        const int b = bt / n_t_tiles;
        const int t0 = (bt - b * n_t_tiles) * t_chunk;
        const int t_end = min(T, t0 + t_chunk);
        const size_t base2 = static_cast<size_t>(b) * T * stride2 + c2;
        const __nv_bfloat162* xp_col = x2 + base2;
        const __nv_bfloat162* dyp_col = dy2 + base2;
        uint32_t* dxp_col = dx2 + base2;

        float2 xp1 = (t0 >= 1) ? __bfloat1622float2(xp_col[static_cast<size_t>(t0 - 1) * stride2]) : make_float2(0.0f, 0.0f);
        float2 xp2 = (t0 >= 2) ? __bfloat1622float2(xp_col[static_cast<size_t>(t0 - 2) * stride2]) : make_float2(0.0f, 0.0f);
        float2 xp3 = (t0 >= 3) ? __bfloat1622float2(xp_col[static_cast<size_t>(t0 - 3) * stride2]) : make_float2(0.0f, 0.0f);

        float2 dy0 = __bfloat1622float2(dyp_col[static_cast<size_t>(t0) * stride2]);
        dy0.x *= kInvSqrt5; dy0.y *= kInvSqrt5;
        float2 dy1 = (t0 + 1 < T) ? __bfloat1622float2(dyp_col[static_cast<size_t>(t0 + 1) * stride2]) : make_float2(0.0f, 0.0f);
        dy1.x *= kInvSqrt5; dy1.y *= kInvSqrt5;
        float2 dy2_v = (t0 + 2 < T) ? __bfloat1622float2(dyp_col[static_cast<size_t>(t0 + 2) * stride2]) : make_float2(0.0f, 0.0f);
        dy2_v.x *= kInvSqrt5; dy2_v.y *= kInvSqrt5;

        for (int t = t0; t < t_end; ++t) {
            const float2 xc = __bfloat1622float2(xp_col[static_cast<size_t>(t) * stride2]);
            float2 dy3 = (t + 3 < T) ? __bfloat1622float2(dyp_col[static_cast<size_t>(t + 3) * stride2]) : make_float2(0.0f, 0.0f);
            dy3.x *= kInvSqrt5; dy3.y *= kInvSqrt5;

            const float ga = fmaf(dy3.x, w3_a, fmaf(dy2_v.x, w2_a, fmaf(dy1.x, w1_a, dy0.x * w0r_a)));
            const float gb = fmaf(dy3.y, w3_b, fmaf(dy2_v.y, w2_b, fmaf(dy1.y, w1_b, dy0.y * w0r_b)));
            dxp_col[static_cast<size_t>(t) * stride2] = pack_bf16x2(ga, gb);

            dw0_a = fmaf(dy0.x, xc.x, dw0_a);   dw0_b = fmaf(dy0.y, xc.y, dw0_b);
            dw1_a = fmaf(dy0.x, xp1.x, dw1_a);  dw1_b = fmaf(dy0.y, xp1.y, dw1_b);
            dw2_a = fmaf(dy0.x, xp2.x, dw2_a);  dw2_b = fmaf(dy0.y, xp2.y, dw2_b);
            dw3_a = fmaf(dy0.x, xp3.x, dw3_a);  dw3_b = fmaf(dy0.y, xp3.y, dw3_b);

            xp3 = xp2; xp2 = xp1; xp1 = xc;
            dy0 = dy1; dy1 = dy2_v; dy2_v = dy3;
        }
    }

    if (dw_f32 != nullptr) {
        float* dw_c0 = dw_f32 + static_cast<size_t>(c0) * 4;
        red_global_add_f32x4(dw_c0,     dw3_a, dw2_a, dw1_a, dw0_a);
        red_global_add_f32x4(dw_c0 + 4, dw3_b, dw2_b, dw1_b, dw0_b);
    }
}

/* ===========================================================================
 * 3b. Inkling-2 Dynamic 4-Tap Causal ShortConv (Full layers 5, 11, 17, 23)
 *     static_w_bf16[4, C]: row lag=0..3
 *     dw_dyn_bf16[B, T, Hkv, 4]: lag 0..3
 * =========================================================================== */

template <int T_TILE>
__global__ void __launch_bounds__(128) k_inkling_sconv_dyn_fwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dw_dyn,
    __nv_bfloat16* __restrict__ y,
    int B,
    int T,
    int Hkv,
    int Dh
) {
    const int h = static_cast<int>(blockIdx.x);
    const int t0 = static_cast<int>(blockIdx.y) * T_TILE;
    const int b = static_cast<int>(blockIdx.z);
    if (h >= Hkv || t0 >= T || b >= B) return;

    const int C = Hkv * Dh;
    const size_t x_stride = static_cast<size_t>(C);
    const size_t x_base = (static_cast<size_t>(b) * T * Hkv + h) * Dh;
    const size_t dw_base = (static_cast<size_t>(b) * T * Hkv + h) * 4;
    const size_t dw_stride = static_cast<size_t>(Hkv) * 4;
    const int t_end = min(T, t0 + T_TILE);

    for (int d = threadIdx.x; d < Dh; d += 128) {
        const int c = h * Dh + d;
        const float sw0 = __bfloat162float(__ldg(static_w + 0 * static_cast<size_t>(C) + c));
        const float sw1 = __bfloat162float(__ldg(static_w + 1 * static_cast<size_t>(C) + c));
        const float sw2 = __bfloat162float(__ldg(static_w + 2 * static_cast<size_t>(C) + c));
        const float sw3 = __bfloat162float(__ldg(static_w + 3 * static_cast<size_t>(C) + c));

        const __nv_bfloat16* x_col = x + x_base + d;
        __nv_bfloat16* y_col = y + x_base + d;

        float xp1 = (t0 >= 1) ? __bfloat162float(x_col[static_cast<size_t>(t0 - 1) * x_stride]) : 0.0f;
        float xp2 = (t0 >= 2) ? __bfloat162float(x_col[static_cast<size_t>(t0 - 2) * x_stride]) : 0.0f;
        float xp3 = (t0 >= 3) ? __bfloat162float(x_col[static_cast<size_t>(t0 - 3) * x_stride]) : 0.0f;

        for (int t = t0; t < t_end; ++t) {
            const __nv_bfloat16* dw_t = dw_dyn + dw_base + static_cast<size_t>(t) * dw_stride;
            const float dw0 = __bfloat162float(__ldg(dw_t + 0));
            const float dw1 = __bfloat162float(__ldg(dw_t + 1));
            const float dw2 = __bfloat162float(__ldg(dw_t + 2));
            const float dw3 = __bfloat162float(__ldg(dw_t + 3));

            const float xc = __bfloat162float(x_col[static_cast<size_t>(t) * x_stride]);
            float acc = xc * (1.0f + sw0 + dw0);
            acc = fmaf(xp1, sw1 + dw1, acc);
            acc = fmaf(xp2, sw2 + dw2, acc);
            acc = fmaf(xp3, sw3 + dw3, acc);
            y_col[static_cast<size_t>(t) * x_stride] = __float2bfloat16_rn(acc * kOneThird);
            xp3 = xp2;
            xp2 = xp1;
            xp1 = xc;
        }
    }
}

/* Exact backward for Dynamic 4-Tap ShortConv.
 * Specialized fast path for Dh == 128 (zero d-loop, warp+CTA reduction for d_dw_dyn),
 * plus clean generic loop for arbitrary Dh >= 1. */
template <int T_TILE, bool DH_EQ_128>
__global__ void __launch_bounds__(128) k_inkling_sconv_dyn_bwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ static_w,
    const __nv_bfloat16* __restrict__ dw_dyn,
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ d_static_w_f32,
    __nv_bfloat16* __restrict__ d_dw_dyn,
    int B,
    int T,
    int Hkv,
    int Dh
) {
    __shared__ float s_red[4][4]; /* [warp 0..3][lag 0..3] */

    const int h = static_cast<int>(blockIdx.x);
    const int t0 = static_cast<int>(blockIdx.y) * T_TILE;
    const int b = static_cast<int>(blockIdx.z);
    if (h >= Hkv || t0 >= T || b >= B) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int C = Hkv * Dh;
    const size_t x_stride = static_cast<size_t>(C);
    const size_t x_base = (static_cast<size_t>(b) * T * Hkv + h) * Dh;
    const size_t dw_base = (static_cast<size_t>(b) * T * Hkv + h) * 4;
    const size_t dw_stride = static_cast<size_t>(Hkv) * 4;
    const int t_end = min(T, t0 + T_TILE);

    auto load_dw_tap = [&](int t_idx, int lag) -> float {
        if (t_idx >= T) return 0.0f;
        return __bfloat162float(__ldg(dw_dyn + dw_base + static_cast<size_t>(t_idx) * dw_stride + lag));
    };

    if constexpr (DH_EQ_128) {
        const int d = threadIdx.x;
        const int c = h * 128 + d;
        const float sw0 = __bfloat162float(__ldg(static_w + 0 * static_cast<size_t>(C) + c));
        const float sw1 = __bfloat162float(__ldg(static_w + 1 * static_cast<size_t>(C) + c));
        const float sw2 = __bfloat162float(__ldg(static_w + 2 * static_cast<size_t>(C) + c));
        const float sw3 = __bfloat162float(__ldg(static_w + 3 * static_cast<size_t>(C) + c));

        const __nv_bfloat16* x_col = x + x_base + d;
        const __nv_bfloat16* dy_col = dy + x_base + d;
        __nv_bfloat16* dx_col = dx + x_base + d;

        float xp1 = (t0 >= 1) ? __bfloat162float(x_col[static_cast<size_t>(t0 - 1) * x_stride]) : 0.0f;
        float xp2 = (t0 >= 2) ? __bfloat162float(x_col[static_cast<size_t>(t0 - 2) * x_stride]) : 0.0f;
        float xp3 = (t0 >= 3) ? __bfloat162float(x_col[static_cast<size_t>(t0 - 3) * x_stride]) : 0.0f;

        float dy0 = __bfloat162float(dy_col[static_cast<size_t>(t0) * x_stride]) * kOneThird;
        float dy1 = (t0 + 1 < T) ? (__bfloat162float(dy_col[static_cast<size_t>(t0 + 1) * x_stride]) * kOneThird) : 0.0f;
        float dy2 = (t0 + 2 < T) ? (__bfloat162float(dy_col[static_cast<size_t>(t0 + 2) * x_stride]) * kOneThird) : 0.0f;

        float dw_0_0 = load_dw_tap(t0, 0);
        float dw_1_1 = load_dw_tap(t0 + 1, 1);
        float dw_2_2 = load_dw_tap(t0 + 2, 2);

        float dsw0 = 0.0f, dsw1 = 0.0f, dsw2 = 0.0f, dsw3 = 0.0f;

        for (int t = t0; t < t_end; ++t) {
            const float xc = __bfloat162float(x_col[static_cast<size_t>(t) * x_stride]);
            const float dy3 = (t + 3 < T) ? (__bfloat162float(dy_col[static_cast<size_t>(t + 3) * x_stride]) * kOneThird) : 0.0f;
            const float dw_3_3 = load_dw_tap(t + 3, 3);

            float g = dy0 * (1.0f + sw0 + dw_0_0);
            g = fmaf(dy1, sw1 + dw_1_1, g);
            g = fmaf(dy2, sw2 + dw_2_2, g);
            g = fmaf(dy3, sw3 + dw_3_3, g);
            dx_col[static_cast<size_t>(t) * x_stride] = __float2bfloat16_rn(g);

            const float p0 = dy0 * xc;
            const float p1 = dy0 * xp1;
            const float p2 = dy0 * xp2;
            const float p3 = dy0 * xp3;
            dsw0 += p0;
            dsw1 += p1;
            dsw2 += p2;
            dsw3 += p3;

            if (d_dw_dyn != nullptr) {
                float r0 = p0, r1 = p1, r2 = p2, r3 = p3;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    r0 += __shfl_xor_sync(0xffffffffu, r0, off);
                    r1 += __shfl_xor_sync(0xffffffffu, r1, off);
                    r2 += __shfl_xor_sync(0xffffffffu, r2, off);
                    r3 += __shfl_xor_sync(0xffffffffu, r3, off);
                }
                if (lane == 0) {
                    s_red[warp][0] = r0;
                    s_red[warp][1] = r1;
                    s_red[warp][2] = r2;
                    s_red[warp][3] = r3;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    const float t0_sum = s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0];
                    const float t1_sum = s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1];
                    const float t2_sum = s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2];
                    const float t3_sum = s_red[0][3] + s_red[1][3] + s_red[2][3] + s_red[3][3];
                    __nv_bfloat16* out_dw = d_dw_dyn + dw_base + static_cast<size_t>(t) * dw_stride;
                    out_dw[0] = __float2bfloat16_rn(t0_sum);
                    out_dw[1] = __float2bfloat16_rn(t1_sum);
                    out_dw[2] = __float2bfloat16_rn(t2_sum);
                    out_dw[3] = __float2bfloat16_rn(t3_sum);
                }
                __syncthreads();
            }

            xp3 = xp2; xp2 = xp1; xp1 = xc;
            dy0 = dy1; dy1 = dy2; dy2 = dy3;
            dw_0_0 = load_dw_tap(t + 1, 0);
            dw_1_1 = load_dw_tap(t + 2, 1);
            dw_2_2 = load_dw_tap(t + 3, 2);
        }

        if (d_static_w_f32 != nullptr) {
            atomicAdd(d_static_w_f32 + 0 * static_cast<size_t>(C) + c, dsw0);
            atomicAdd(d_static_w_f32 + 1 * static_cast<size_t>(C) + c, dsw1);
            atomicAdd(d_static_w_f32 + 2 * static_cast<size_t>(C) + c, dsw2);
            atomicAdd(d_static_w_f32 + 3 * static_cast<size_t>(C) + c, dsw3);
        }
    } else {
        for (int t = t0; t < t_end; ++t) {
            const float dw_0_0 = load_dw_tap(t, 0);
            const float dw_1_1 = load_dw_tap(t + 1, 1);
            const float dw_2_2 = load_dw_tap(t + 2, 2);
            const float dw_3_3 = load_dw_tap(t + 3, 3);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

            for (int d = threadIdx.x; d < Dh; d += 128) {
                const int c = h * Dh + d;
                const float sw0 = __bfloat162float(__ldg(static_w + 0 * static_cast<size_t>(C) + c));
                const float sw1 = __bfloat162float(__ldg(static_w + 1 * static_cast<size_t>(C) + c));
                const float sw2 = __bfloat162float(__ldg(static_w + 2 * static_cast<size_t>(C) + c));
                const float sw3 = __bfloat162float(__ldg(static_w + 3 * static_cast<size_t>(C) + c));

                const __nv_bfloat16* x_col = x + x_base + d;
                const __nv_bfloat16* dy_col = dy + x_base + d;
                const float xc  = __bfloat162float(x_col[static_cast<size_t>(t) * x_stride]);
                const float xp1 = (t >= 1) ? __bfloat162float(x_col[static_cast<size_t>(t - 1) * x_stride]) : 0.0f;
                const float xp2 = (t >= 2) ? __bfloat162float(x_col[static_cast<size_t>(t - 2) * x_stride]) : 0.0f;
                const float xp3 = (t >= 3) ? __bfloat162float(x_col[static_cast<size_t>(t - 3) * x_stride]) : 0.0f;

                const float dy0 = __bfloat162float(dy_col[static_cast<size_t>(t) * x_stride]) * kOneThird;
                const float dy1 = (t + 1 < T) ? (__bfloat162float(dy_col[static_cast<size_t>(t + 1) * x_stride]) * kOneThird) : 0.0f;
                const float dy2 = (t + 2 < T) ? (__bfloat162float(dy_col[static_cast<size_t>(t + 2) * x_stride]) * kOneThird) : 0.0f;
                const float dy3 = (t + 3 < T) ? (__bfloat162float(dy_col[static_cast<size_t>(t + 3) * x_stride]) * kOneThird) : 0.0f;

                float g = dy0 * (1.0f + sw0 + dw_0_0);
                g = fmaf(dy1, sw1 + dw_1_1, g);
                g = fmaf(dy2, sw2 + dw_2_2, g);
                g = fmaf(dy3, sw3 + dw_3_3, g);
                dx[x_base + static_cast<size_t>(t) * x_stride + d] = __float2bfloat16_rn(g);

                const float w0 = dy0 * xc;
                const float w1 = dy0 * xp1;
                const float w2 = dy0 * xp2;
                const float w3 = dy0 * xp3;
                p0 += w0; p1 += w1; p2 += w2; p3 += w3;

                if (d_static_w_f32 != nullptr) {
                    atomicAdd(d_static_w_f32 + 0 * static_cast<size_t>(C) + c, w0);
                    atomicAdd(d_static_w_f32 + 1 * static_cast<size_t>(C) + c, w1);
                    atomicAdd(d_static_w_f32 + 2 * static_cast<size_t>(C) + c, w2);
                    atomicAdd(d_static_w_f32 + 3 * static_cast<size_t>(C) + c, w3);
                }
            }

            if (d_dw_dyn != nullptr) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    p0 += __shfl_xor_sync(0xffffffffu, p0, off);
                    p1 += __shfl_xor_sync(0xffffffffu, p1, off);
                    p2 += __shfl_xor_sync(0xffffffffu, p2, off);
                    p3 += __shfl_xor_sync(0xffffffffu, p3, off);
                }
                if (lane == 0) {
                    s_red[warp][0] = p0;
                    s_red[warp][1] = p1;
                    s_red[warp][2] = p2;
                    s_red[warp][3] = p3;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    __nv_bfloat16* out_dw = d_dw_dyn + dw_base + static_cast<size_t>(t) * dw_stride;
                    out_dw[0] = __float2bfloat16_rn(s_red[0][0] + s_red[1][0] + s_red[2][0] + s_red[3][0]);
                    out_dw[1] = __float2bfloat16_rn(s_red[0][1] + s_red[1][1] + s_red[2][1] + s_red[3][1]);
                    out_dw[2] = __float2bfloat16_rn(s_red[0][2] + s_red[1][2] + s_red[2][2] + s_red[3][2]);
                    out_dw[3] = __float2bfloat16_rn(s_red[0][3] + s_red[1][3] + s_red[2][3] + s_red[3][3]);
                }
                __syncthreads();
            }
        }
    }
}

} /* namespace */

/* ===========================================================================
 * Public C ABI Entrypoints
 * =========================================================================== */

extern "C" int osai_rpb_attn_fwd(
    void* ctx_stream,
    const void* Q_bf16,
    const void* K_bf16,
    const void* V_bf16,
    const void* rel_logits_bf16,
    const void* sink_bf16,
    void* O_bf16,
    float* lse_f32,
    int B,
    int T,
    int H,
    int Hkv,
    int Dh,
    int rel_extent,
    int window_size
) {
    if (!Q_bf16 || !K_bf16 || !V_bf16 || !rel_logits_bf16 || !sink_bf16 || !O_bf16 || !lse_f32) {
        return -1;
    }
    if (B <= 0 || T <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if (Dh != 128 || rel_extent <= 0) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(B));
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(Q_bf16) |
                               reinterpret_cast<uintptr_t>(K_bf16) |
                               reinterpret_cast<uintptr_t>(V_bf16) |
                               reinterpret_cast<uintptr_t>(O_bf16);
    if ((ptr_bits & 15u) == 0u) {
        k_rpb_attn_fwd_128<true><<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_bf16),
            static_cast<const __nv_bfloat16*>(K_bf16),
            static_cast<const __nv_bfloat16*>(V_bf16),
            static_cast<const __nv_bfloat16*>(rel_logits_bf16),
            static_cast<const __nv_bfloat16*>(sink_bf16),
            static_cast<__nv_bfloat16*>(O_bf16),
            lse_f32, T, H, Hkv, rel_extent, window_size
        );
    } else {
        k_rpb_attn_fwd_128<false><<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_bf16),
            static_cast<const __nv_bfloat16*>(K_bf16),
            static_cast<const __nv_bfloat16*>(V_bf16),
            static_cast<const __nv_bfloat16*>(rel_logits_bf16),
            static_cast<const __nv_bfloat16*>(sink_bf16),
            static_cast<__nv_bfloat16*>(O_bf16),
            lse_f32, T, H, Hkv, rel_extent, window_size
        );
    }
    return check_launch();
}

extern "C" int osai_rpb_attn_bwd(
    void* ctx_stream,
    const void* Q_bf16,
    const void* K_bf16,
    const void* V_bf16,
    const void* rel_logits_bf16,
    const void* sink_bf16,
    const void* O_bf16,
    const float* lse_f32,
    const void* dO_bf16,
    void* dQ_bf16,
    void* dK_bf16,
    void* dV_bf16,
    void* d_rel_logits_bf16,
    void* d_sink_bf16,
    float* scratch_D_f32,
    int B,
    int T,
    int H,
    int Hkv,
    int Dh,
    int rel_extent,
    int window_size
) {
    if (!Q_bf16 || !K_bf16 || !V_bf16 || !rel_logits_bf16 || !sink_bf16 ||
        !O_bf16 || !lse_f32 || !dO_bf16 ||
        !dQ_bf16 || !dK_bf16 || !dV_bf16 || !d_rel_logits_bf16 || !d_sink_bf16) {
        return -1;
    }
    if (B <= 0 || T <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if (Dh != 128 || rel_extent <= 0) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const dim3 grid_q(static_cast<unsigned>(H), static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(B));
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(Q_bf16) |
                               reinterpret_cast<uintptr_t>(K_bf16) |
                               reinterpret_cast<uintptr_t>(V_bf16) |
                               reinterpret_cast<uintptr_t>(O_bf16) |
                               reinterpret_cast<uintptr_t>(dO_bf16) |
                               reinterpret_cast<uintptr_t>(dQ_bf16) |
                               reinterpret_cast<uintptr_t>(dK_bf16) |
                               reinterpret_cast<uintptr_t>(dV_bf16);
    const bool aligned16 = ((ptr_bits & 15u) == 0u);

    if (aligned16) {
        k_rpb_attn_bwd_dq_128<true><<<grid_q, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_bf16),
            static_cast<const __nv_bfloat16*>(K_bf16),
            static_cast<const __nv_bfloat16*>(V_bf16),
            static_cast<const __nv_bfloat16*>(rel_logits_bf16),
            static_cast<const __nv_bfloat16*>(sink_bf16),
            static_cast<const __nv_bfloat16*>(O_bf16),
            lse_f32,
            static_cast<const __nv_bfloat16*>(dO_bf16),
            static_cast<__nv_bfloat16*>(dQ_bf16),
            static_cast<__nv_bfloat16*>(d_rel_logits_bf16),
            static_cast<__nv_bfloat16*>(d_sink_bf16),
            scratch_D_f32, T, H, Hkv, rel_extent, window_size
        );
        if (scratch_D_f32 != nullptr) {
            const dim3 grid_k(static_cast<unsigned>(Hkv), static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(B));
            k_rpb_attn_bwd_dkdv_128_fast<true><<<grid_k, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(rel_logits_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                scratch_D_f32, lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dK_bf16),
                static_cast<__nv_bfloat16*>(dV_bf16),
                T, H, Hkv, rel_extent, window_size
            );
        } else {
            const dim3 grid_k(static_cast<unsigned>(Hkv), static_cast<unsigned>((T + 31) / 32), static_cast<unsigned>(B));
            k_rpb_attn_bwd_dkdv_128<true><<<grid_k, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(rel_logits_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                static_cast<const __nv_bfloat16*>(O_bf16),
                lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dK_bf16),
                static_cast<__nv_bfloat16*>(dV_bf16),
                T, H, Hkv, rel_extent, window_size
            );
        }
    } else {
        k_rpb_attn_bwd_dq_128<false><<<grid_q, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_bf16),
            static_cast<const __nv_bfloat16*>(K_bf16),
            static_cast<const __nv_bfloat16*>(V_bf16),
            static_cast<const __nv_bfloat16*>(rel_logits_bf16),
            static_cast<const __nv_bfloat16*>(sink_bf16),
            static_cast<const __nv_bfloat16*>(O_bf16),
            lse_f32,
            static_cast<const __nv_bfloat16*>(dO_bf16),
            static_cast<__nv_bfloat16*>(dQ_bf16),
            static_cast<__nv_bfloat16*>(d_rel_logits_bf16),
            static_cast<__nv_bfloat16*>(d_sink_bf16),
            scratch_D_f32, T, H, Hkv, rel_extent, window_size
        );
        if (scratch_D_f32 != nullptr) {
            const dim3 grid_k(static_cast<unsigned>(Hkv), static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(B));
            k_rpb_attn_bwd_dkdv_128_fast<false><<<grid_k, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(rel_logits_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                scratch_D_f32, lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dK_bf16),
                static_cast<__nv_bfloat16*>(dV_bf16),
                T, H, Hkv, rel_extent, window_size
            );
        } else {
            const dim3 grid_k(static_cast<unsigned>(Hkv), static_cast<unsigned>((T + 31) / 32), static_cast<unsigned>(B));
            k_rpb_attn_bwd_dkdv_128<false><<<grid_k, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(rel_logits_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                static_cast<const __nv_bfloat16*>(O_bf16),
                lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dK_bf16),
                static_cast<__nv_bfloat16*>(dV_bf16),
                T, H, Hkv, rel_extent, window_size
            );
        }
    }
    return check_launch();
}

extern "C" int osai_rpb_attn_fwd_fused_rel(
    void* ctx_stream,
    const void* Q_bf16,
    const void* K_bf16,
    const void* V_bf16,
    const void* r_bf16,
    const void* rel_proj_bf16,
    const void* sink_bf16,
    void* O_bf16,
    float* lse_f32,
    int B,
    int T,
    int H,
    int Hkv,
    int Dh,
    int d_rel,
    int rel_extent,
    int window_size
) {
    if (!Q_bf16 || !K_bf16 || !V_bf16 || !r_bf16 || !rel_proj_bf16 || !sink_bf16 || !O_bf16 || !lse_f32) {
        return -1;
    }
    if (B <= 0 || T <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if (Dh != 128 || d_rel != 16 || rel_extent <= 0) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(B));
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(Q_bf16) |
                               reinterpret_cast<uintptr_t>(K_bf16) |
                               reinterpret_cast<uintptr_t>(V_bf16) |
                               reinterpret_cast<uintptr_t>(r_bf16) |
                               reinterpret_cast<uintptr_t>(O_bf16);
    if ((ptr_bits & 15u) == 0u) {
        if (device_is_sm90() && ensure_wgmma_smem_attr<0, kFwdWgmmaSmemBytes>(k_rpb_attn_fwd_128_wgmma)) {
            const dim3 grid_wg(static_cast<unsigned>(H), static_cast<unsigned>((T + 127) / 128), static_cast<unsigned>(B));
            k_rpb_attn_fwd_128_wgmma<<<grid_wg, 256, kFwdWgmmaSmemBytes, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(r_bf16),
                static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                static_cast<__nv_bfloat16*>(O_bf16),
                lse_f32, T, H, Hkv, rel_extent, window_size
            );
        } else {
            k_rpb_attn_fwd_128_fused_rel<true><<<grid, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(r_bf16),
                static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                static_cast<__nv_bfloat16*>(O_bf16),
                lse_f32, T, H, Hkv, rel_extent, window_size
            );
        }
    } else {
        k_rpb_attn_fwd_128_fused_rel<false><<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_bf16),
            static_cast<const __nv_bfloat16*>(K_bf16),
            static_cast<const __nv_bfloat16*>(V_bf16),
            static_cast<const __nv_bfloat16*>(r_bf16),
            static_cast<const __nv_bfloat16*>(rel_proj_bf16),
            static_cast<const __nv_bfloat16*>(sink_bf16),
            static_cast<__nv_bfloat16*>(O_bf16),
            lse_f32, T, H, Hkv, rel_extent, window_size
        );
    }
    return check_launch();
}

extern "C" size_t osai_rpb_drp_scratch_bytes(int d_rel, int rel_extent, int n_parts) {
    if (d_rel <= 0 || rel_extent <= 0 || n_parts <= 0) return 0;
    const size_t sd = static_cast<size_t>(d_rel);
    const size_t se = static_cast<size_t>(rel_extent);
    const size_t sn = static_cast<size_t>(n_parts);
    const size_t max_sz = static_cast<size_t>(-1);
    if (sd > max_sz / se) return 0;
    const size_t slice = sd * se;
    if (slice > max_sz / sn) return 0;
    const size_t elems = slice * sn;
    if (elems > (max_sz - 255u) / sizeof(float)) return 0;
    const size_t raw_bytes = elems * sizeof(float);
    return (raw_bytes + 255u) & ~static_cast<size_t>(255u);
}

extern "C" int osai_rpb_attn_bwd_fused_rel_ex(
    void* ctx_stream,
    const void* Q_bf16,
    const void* K_bf16,
    const void* V_bf16,
    const void* r_bf16,
    const void* rel_proj_bf16,
    const void* sink_bf16,
    const void* O_bf16,
    const float* lse_f32,
    const void* dO_bf16,
    void* dQ_bf16,
    void* dK_bf16,
    void* dV_bf16,
    void* d_r_bf16,
    float* d_rel_proj_f32,
    float* d_rel_proj_scratch_f32,
    int n_drp_parts,
    void* d_sink_bf16,
    float* scratch_D_f32,
    int B,
    int T,
    int H,
    int Hkv,
    int Dh,
    int d_rel,
    int rel_extent,
    int window_size
) {
    if (!Q_bf16 || !K_bf16 || !V_bf16 || !r_bf16 || !rel_proj_bf16 || !sink_bf16 ||
        !O_bf16 || !lse_f32 || !dO_bf16 ||
        !dQ_bf16 || !dK_bf16 || !dV_bf16 || !d_r_bf16 || !d_sink_bf16) {
        return -1;
    }
    if (B <= 0 || T <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if (Dh != 128 || d_rel != 16 || rel_extent <= 0) return -1;

    const bool use_part_drp = (d_rel_proj_f32 != nullptr) &&
                              (d_rel_proj_scratch_f32 != nullptr) &&
                              (n_drp_parts > 1);
    const size_t slice_elems = static_cast<size_t>(d_rel) * static_cast<size_t>(rel_extent);
    const size_t total_scr_elems = use_part_drp ? (slice_elems * static_cast<size_t>(n_drp_parts)) : 0u;
    if (use_part_drp && osai_rpb_drp_scratch_bytes(d_rel, rel_extent, n_drp_parts) == 0u) {
        return -1;
    }

    const cudaStream_t s = as_stream(ctx_stream);
    if (use_part_drp) {
        const size_t n_vec4 = (total_scr_elems + 3u) >> 2;
        const size_t raw_blocks = (n_vec4 + 255u) / 256u;
        const unsigned z_blocks = static_cast<unsigned>(raw_blocks < 4096u ? raw_blocks : 4096u);
        k_zero_drp_f32<<<z_blocks > 0u ? z_blocks : 1u, 256, 0, s>>>(d_rel_proj_scratch_f32, total_scr_elems);
    }

    float* drp_target = use_part_drp ? d_rel_proj_scratch_f32 : d_rel_proj_f32;
    const int drp_parts_arg = use_part_drp ? n_drp_parts : (d_rel_proj_f32 ? 1 : 0);

    const dim3 grid_q(static_cast<unsigned>(H), static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(B));
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(Q_bf16) |
                               reinterpret_cast<uintptr_t>(K_bf16) |
                               reinterpret_cast<uintptr_t>(V_bf16) |
                               reinterpret_cast<uintptr_t>(r_bf16) |
                               reinterpret_cast<uintptr_t>(O_bf16) |
                               reinterpret_cast<uintptr_t>(dO_bf16) |
                               reinterpret_cast<uintptr_t>(dQ_bf16) |
                               reinterpret_cast<uintptr_t>(dK_bf16) |
                               reinterpret_cast<uintptr_t>(dV_bf16) |
                               reinterpret_cast<uintptr_t>(d_r_bf16);
    const bool aligned16 = ((ptr_bits & 15u) == 0u);

    if (aligned16) {
        const bool try_sm90 = (scratch_D_f32 != nullptr) && device_is_sm90();
        if (try_sm90 && ensure_wgmma_smem_attr<1, kBwdDqWgmmaSmemBytes>(k_rpb_attn_bwd_dq_128_wgmma)) {
            k_rpb_attn_bwd_dq_128_wgmma<<<grid_q, 128, kBwdDqWgmmaSmemBytes, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(r_bf16),
                static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                static_cast<const __nv_bfloat16*>(O_bf16),
                lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dQ_bf16),
                static_cast<__nv_bfloat16*>(d_r_bf16),
                drp_target,
                static_cast<__nv_bfloat16*>(d_sink_bf16),
                scratch_D_f32, T, H, Hkv, rel_extent, window_size, drp_parts_arg
            );
        } else {
            k_rpb_attn_bwd_dq_128_fused_rel<true><<<grid_q, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(r_bf16),
                static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                static_cast<const __nv_bfloat16*>(O_bf16),
                lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dQ_bf16),
                static_cast<__nv_bfloat16*>(d_r_bf16),
                drp_target,
                static_cast<__nv_bfloat16*>(d_sink_bf16),
                scratch_D_f32, T, H, Hkv, rel_extent, window_size, drp_parts_arg
            );
        }
        if (scratch_D_f32 != nullptr) {
            const dim3 grid_k(static_cast<unsigned>(Hkv), static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(B));
            if (try_sm90 && ensure_wgmma_smem_attr<2, kBwdDkdvWgmmaSmemBytes>(k_rpb_attn_bwd_dkdv_128_fast_wgmma)) {
                k_rpb_attn_bwd_dkdv_128_fast_wgmma<<<grid_k, 128, kBwdDkdvWgmmaSmemBytes, s>>>(
                    static_cast<const __nv_bfloat16*>(Q_bf16),
                    static_cast<const __nv_bfloat16*>(K_bf16),
                    static_cast<const __nv_bfloat16*>(V_bf16),
                    static_cast<const __nv_bfloat16*>(r_bf16),
                    static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                    static_cast<const __nv_bfloat16*>(sink_bf16),
                    scratch_D_f32, lse_f32,
                    static_cast<const __nv_bfloat16*>(dO_bf16),
                    static_cast<__nv_bfloat16*>(dK_bf16),
                    static_cast<__nv_bfloat16*>(dV_bf16),
                    T, H, Hkv, rel_extent, window_size
                );
            } else {
                k_rpb_attn_bwd_dkdv_128_fast_fused_rel<true><<<grid_k, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(Q_bf16),
                    static_cast<const __nv_bfloat16*>(K_bf16),
                    static_cast<const __nv_bfloat16*>(V_bf16),
                    static_cast<const __nv_bfloat16*>(r_bf16),
                    static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                    static_cast<const __nv_bfloat16*>(sink_bf16),
                    scratch_D_f32, lse_f32,
                    static_cast<const __nv_bfloat16*>(dO_bf16),
                    static_cast<__nv_bfloat16*>(dK_bf16),
                    static_cast<__nv_bfloat16*>(dV_bf16),
                    T, H, Hkv, rel_extent, window_size
                );
            }
        } else {
            const dim3 grid_k(static_cast<unsigned>(Hkv), static_cast<unsigned>((T + 31) / 32), static_cast<unsigned>(B));
            k_rpb_attn_bwd_dkdv_128_fallback_fused_rel<true><<<grid_k, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(r_bf16),
                static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                static_cast<const __nv_bfloat16*>(O_bf16),
                lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dK_bf16),
                static_cast<__nv_bfloat16*>(dV_bf16),
                T, H, Hkv, rel_extent, window_size
            );
        }
    } else {
        k_rpb_attn_bwd_dq_128_fused_rel<false><<<grid_q, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_bf16),
            static_cast<const __nv_bfloat16*>(K_bf16),
            static_cast<const __nv_bfloat16*>(V_bf16),
            static_cast<const __nv_bfloat16*>(r_bf16),
            static_cast<const __nv_bfloat16*>(rel_proj_bf16),
            static_cast<const __nv_bfloat16*>(sink_bf16),
            static_cast<const __nv_bfloat16*>(O_bf16),
            lse_f32,
            static_cast<const __nv_bfloat16*>(dO_bf16),
            static_cast<__nv_bfloat16*>(dQ_bf16),
            static_cast<__nv_bfloat16*>(d_r_bf16),
            drp_target,
            static_cast<__nv_bfloat16*>(d_sink_bf16),
            scratch_D_f32, T, H, Hkv, rel_extent, window_size, drp_parts_arg
        );
        if (scratch_D_f32 != nullptr) {
            const dim3 grid_k(static_cast<unsigned>(Hkv), static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(B));
            k_rpb_attn_bwd_dkdv_128_fast_fused_rel<false><<<grid_k, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(r_bf16),
                static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                scratch_D_f32, lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dK_bf16),
                static_cast<__nv_bfloat16*>(dV_bf16),
                T, H, Hkv, rel_extent, window_size
            );
        } else {
            const dim3 grid_k(static_cast<unsigned>(Hkv), static_cast<unsigned>((T + 31) / 32), static_cast<unsigned>(B));
            k_rpb_attn_bwd_dkdv_128_fallback_fused_rel<false><<<grid_k, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(Q_bf16),
                static_cast<const __nv_bfloat16*>(K_bf16),
                static_cast<const __nv_bfloat16*>(V_bf16),
                static_cast<const __nv_bfloat16*>(r_bf16),
                static_cast<const __nv_bfloat16*>(rel_proj_bf16),
                static_cast<const __nv_bfloat16*>(sink_bf16),
                static_cast<const __nv_bfloat16*>(O_bf16),
                lse_f32,
                static_cast<const __nv_bfloat16*>(dO_bf16),
                static_cast<__nv_bfloat16*>(dK_bf16),
                static_cast<__nv_bfloat16*>(dV_bf16),
                T, H, Hkv, rel_extent, window_size
            );
        }
    }

    if (use_part_drp) {
        const bool vec_ok = ((slice_elems & 3u) == 0u) &&
                            (((reinterpret_cast<uintptr_t>(d_rel_proj_scratch_f32) |
                               reinterpret_cast<uintptr_t>(d_rel_proj_f32)) & 15u) == 0u);
        const size_t work = vec_ok ? (slice_elems >> 2) : slice_elems;
        const unsigned r_blocks = static_cast<unsigned>((work + 255u) / 256u);
        k_reduce_drp_parts_f32<<<r_blocks > 0u ? r_blocks : 1u, 256, 0, s>>>(
            d_rel_proj_scratch_f32, d_rel_proj_f32, slice_elems, n_drp_parts);
    }
    return check_launch();
}

extern "C" int osai_rpb_attn_bwd_fused_rel(
    void* ctx_stream,
    const void* Q_bf16,
    const void* K_bf16,
    const void* V_bf16,
    const void* r_bf16,
    const void* rel_proj_bf16,
    const void* sink_bf16,
    const void* O_bf16,
    const float* lse_f32,
    const void* dO_bf16,
    void* dQ_bf16,
    void* dK_bf16,
    void* dV_bf16,
    void* d_r_bf16,
    float* d_rel_proj_f32,
    void* d_sink_bf16,
    float* scratch_D_f32,
    int B,
    int T,
    int H,
    int Hkv,
    int Dh,
    int d_rel,
    int rel_extent,
    int window_size
) {
    return osai_rpb_attn_bwd_fused_rel_ex(
        ctx_stream, Q_bf16, K_bf16, V_bf16, r_bf16, rel_proj_bf16, sink_bf16,
        O_bf16, lse_f32, dO_bf16, dQ_bf16, dK_bf16, dV_bf16, d_r_bf16,
        d_rel_proj_f32, nullptr, 0, d_sink_bf16, scratch_D_f32,
        B, T, H, Hkv, Dh, d_rel, rel_extent, window_size
    );
}

extern "C" int osai_l2_clip_fwd(
    void* ctx_stream,
    const void* x_bf16,
    const void* scale_bf16,
    void* out_bf16,
    int B,
    int T,
    int H,
    int D,
    float thr,
    int pos_offset,
    float log_alpha,
    float n_floor
) {
    if (!x_bf16 || !out_bf16) return -1;
    if (B <= 0 || T <= 0 || H <= 0 || D <= 0) return -1;
    if (!(thr > 0.0f) || !std::isfinite(thr) || !std::isfinite(log_alpha)) return -1;
    if (log_alpha > 0.0f && (!(n_floor > 0.0f) || !std::isfinite(n_floor) || pos_offset < 0)) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const int64_t total_rows = static_cast<int64_t>(B) * T * H;
    const bool has_scale = (scale_bf16 != nullptr);
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(x_bf16) |
                                 reinterpret_cast<uintptr_t>(out_bf16) |
                                 (has_scale ? reinterpret_cast<uintptr_t>(scale_bf16) : 0u);
    const bool aligned16 = ((align_bits & 15u) == 0u);

    if (aligned16 && D == 128) {
        const unsigned blocks = static_cast<unsigned>((total_rows + 7) / 8);
        if (has_scale) {
            k_l2_clip_fwd_vec8<128, true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<__nv_bfloat16*>(out_bf16),
                total_rows, T, H, thr, pos_offset, log_alpha, n_floor);
        } else {
            k_l2_clip_fwd_vec8<128, false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<__nv_bfloat16*>(out_bf16),
                total_rows, T, H, thr, pos_offset, log_alpha, n_floor);
        }
    } else if (aligned16 && D == 16) {
        const unsigned blocks = static_cast<unsigned>((total_rows + 63) / 64);
        if (has_scale) {
            k_l2_clip_fwd_vec8<16, true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<__nv_bfloat16*>(out_bf16),
                total_rows, T, H, thr, pos_offset, log_alpha, n_floor);
        } else {
            k_l2_clip_fwd_vec8<16, false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<__nv_bfloat16*>(out_bf16),
                total_rows, T, H, thr, pos_offset, log_alpha, n_floor);
        }
    } else {
        const unsigned blocks = static_cast<unsigned>((total_rows + 3) / 4);
        if (has_scale) {
            k_l2_clip_fwd_generic<true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<__nv_bfloat16*>(out_bf16),
                total_rows, T, H, D, thr, pos_offset, log_alpha, n_floor);
        } else {
            k_l2_clip_fwd_generic<false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<__nv_bfloat16*>(out_bf16),
                total_rows, T, H, D, thr, pos_offset, log_alpha, n_floor);
        }
    }
    return check_launch();
}

extern "C" int osai_l2_clip_bwd(
    void* ctx_stream,
    const void* x_bf16,
    const void* scale_bf16,
    const void* d_out_bf16,
    void* dx_bf16,
    float* d_scale_f32,
    int B,
    int T,
    int H,
    int D,
    float thr,
    int pos_offset,
    float log_alpha,
    float n_floor
) {
    if (!x_bf16 || !d_out_bf16 || !dx_bf16) return -1;
    if (B <= 0 || T <= 0 || H <= 0 || D <= 0) return -1;
    if (!(thr > 0.0f) || !std::isfinite(thr) || !std::isfinite(log_alpha)) return -1;
    if (log_alpha > 0.0f && (!(n_floor > 0.0f) || !std::isfinite(n_floor) || pos_offset < 0)) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const int64_t total_rows = static_cast<int64_t>(B) * T * H;
    const int64_t bt_total = static_cast<int64_t>(B) * T;
    const bool has_scale = (scale_bf16 != nullptr);
    const bool want_dscale = has_scale && (d_scale_f32 != nullptr);
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(x_bf16) |
                                 reinterpret_cast<uintptr_t>(d_out_bf16) |
                                 reinterpret_cast<uintptr_t>(dx_bf16) |
                                 (has_scale ? reinterpret_cast<uintptr_t>(scale_bf16) : 0u);
    const bool aligned16 = ((align_bits & 15u) == 0u);

    const bool has_tau = (log_alpha > 0.0f);
    if (aligned16 && D == 128) {
        if (want_dscale) {
            const int64_t max_splits = (bt_total + 127) / 128;
            const unsigned splits = static_cast<unsigned>(max_splits < 32 ? max_splits : 32);
            const dim3 grid(static_cast<unsigned>(H), splits > 0u ? splits : 1u);
            if (has_tau) {
                k_l2_clip_bwd_vec8_dscale<128, true><<<grid, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(x_bf16),
                    static_cast<const __nv_bfloat16*>(scale_bf16),
                    static_cast<const __nv_bfloat16*>(d_out_bf16),
                    static_cast<__nv_bfloat16*>(dx_bf16),
                    d_scale_f32, B, T, H, thr, pos_offset, log_alpha, n_floor);
            } else {
                k_l2_clip_bwd_vec8_dscale<128, false><<<grid, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(x_bf16),
                    static_cast<const __nv_bfloat16*>(scale_bf16),
                    static_cast<const __nv_bfloat16*>(d_out_bf16),
                    static_cast<__nv_bfloat16*>(dx_bf16),
                    d_scale_f32, B, T, H, thr, pos_offset, log_alpha, n_floor);
            }
        } else if (has_scale) {
            const unsigned blocks = static_cast<unsigned>((total_rows + 7) / 8);
            k_l2_clip_bwd_vec8_noscalegrad<128, true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(dx_bf16),
                total_rows, T, H, thr, pos_offset, log_alpha, n_floor);
        } else {
            const unsigned blocks = static_cast<unsigned>((total_rows + 7) / 8);
            k_l2_clip_bwd_vec8_noscalegrad<128, false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(dx_bf16),
                total_rows, T, H, thr, pos_offset, log_alpha, n_floor);
        }
    } else if (aligned16 && D == 16) {
        if (want_dscale) {
            const unsigned h_groups = static_cast<unsigned>((H + 7) / 8);
            const int64_t max_splits = (bt_total + 127) / 128;
            const unsigned splits = static_cast<unsigned>(max_splits < 128 ? max_splits : 128);
            const dim3 grid(h_groups, splits > 0u ? splits : 1u);
            if (has_tau) {
                k_l2_clip_bwd_d16_coalesced_dscale<true><<<grid, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(x_bf16),
                    static_cast<const __nv_bfloat16*>(scale_bf16),
                    static_cast<const __nv_bfloat16*>(d_out_bf16),
                    static_cast<__nv_bfloat16*>(dx_bf16),
                    d_scale_f32, B, T, H, thr, pos_offset, log_alpha, n_floor);
            } else {
                k_l2_clip_bwd_d16_coalesced_dscale<false><<<grid, 128, 0, s>>>(
                    static_cast<const __nv_bfloat16*>(x_bf16),
                    static_cast<const __nv_bfloat16*>(scale_bf16),
                    static_cast<const __nv_bfloat16*>(d_out_bf16),
                    static_cast<__nv_bfloat16*>(dx_bf16),
                    d_scale_f32, B, T, H, thr, pos_offset, log_alpha, n_floor);
            }
        } else if (has_scale) {
            const unsigned blocks = static_cast<unsigned>((total_rows + 63) / 64);
            k_l2_clip_bwd_vec8_noscalegrad<16, true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(dx_bf16),
                total_rows, T, H, thr, pos_offset, log_alpha, n_floor);
        } else {
            const unsigned blocks = static_cast<unsigned>((total_rows + 63) / 64);
            k_l2_clip_bwd_vec8_noscalegrad<16, false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(dx_bf16),
                total_rows, T, H, thr, pos_offset, log_alpha, n_floor);
        }
    } else {
        const unsigned blocks = static_cast<unsigned>((total_rows + 3) / 4);
        if (has_scale) {
            k_l2_clip_bwd_generic<true><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16),
                static_cast<const __nv_bfloat16*>(scale_bf16),
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(dx_bf16),
                d_scale_f32, total_rows, T, H, D, thr, pos_offset, log_alpha, n_floor);
        } else {
            k_l2_clip_bwd_generic<false><<<blocks, 128, 0, s>>>(
                static_cast<const __nv_bfloat16*>(x_bf16), nullptr,
                static_cast<const __nv_bfloat16*>(d_out_bf16),
                static_cast<__nv_bfloat16*>(dx_bf16),
                nullptr, total_rows, T, H, D, thr, pos_offset, log_alpha, n_floor);
        }
    }
    return check_launch();
}

extern "C" int osai_inkling_sconv_static_fwd(
    void* ctx_stream,
    const void* x_bf16,
    const float* w_f32,
    void* y_bf16,
    int B,
    int T,
    int C
) {
    if (!x_bf16 || !w_f32 || !y_bf16 || x_bf16 == y_bf16) return -1;
    if (B <= 0 || T <= 0 || C <= 0) return -1;

    constexpr int T_TILE = 64;
    const cudaStream_t s = as_stream(ctx_stream);
    const dim3 grid(
        static_cast<unsigned>((C + 127) / 128),
        static_cast<unsigned>((T + T_TILE - 1) / T_TILE),
        static_cast<unsigned>(B)
    );
    k_inkling_sconv_static_fwd<T_TILE><<<grid, 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        w_f32,
        static_cast<__nv_bfloat16*>(y_bf16),
        B, T, C
    );
    return check_launch();
}

extern "C" int osai_inkling_sconv_static_bwd(
    void* ctx_stream,
    const void* x_bf16,
    const float* w_f32,
    const void* dy_bf16,
    void* dx_bf16,
    float* dw_f32,
    int B,
    int T,
    int C
) {
    if (!x_bf16 || !w_f32 || !dy_bf16 || !dx_bf16) return -1;
    if (dx_bf16 == x_bf16 || dx_bf16 == dy_bf16) return -1;
    if (B <= 0 || T <= 0 || C <= 0) return -1;

    const cudaStream_t s = as_stream(ctx_stream);
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(x_bf16) |
                                 reinterpret_cast<uintptr_t>(dy_bf16) |
                                 reinterpret_cast<uintptr_t>(dx_bf16);
    const bool vec2_ok = ((C & 1) == 0) &&
                         ((align_bits & 3u) == 0u) &&
                         (dw_f32 == nullptr || (reinterpret_cast<uintptr_t>(dw_f32) & 15u) == 0u);
    const unsigned grid_x = vec2_ok ? static_cast<unsigned>(((C >> 1) + 127) / 128)
                                    : static_cast<unsigned>((C + 127) / 128);
    /* Persistent chunking: target ~288 CTAs across H200's 132 SMs so dw_f32 sees
     * only 16-32 REDG.E.ADD.F32x4 per channel (down from 256x4 = 1024 atomics!). */
    int t_chunk = T;
    if (grid_x * static_cast<unsigned>(B) < 256u && T > 256) {
        t_chunk = (grid_x * static_cast<unsigned>(B) * 2u >= 256u) ? ((T + 1) / 2) : 256;
    }
    const int n_t_tiles = (T + t_chunk - 1) / t_chunk;
    const int total_tiles = B * n_t_tiles;
    int max_splits = (dw_f32 != nullptr) ? 32 : 128;
    if (grid_x > 0u) {
        const int target_splits = static_cast<int>((384u + grid_x - 1u) / grid_x);
        if (dw_f32 != nullptr && target_splits > max_splits) max_splits = target_splits;
        if (dw_f32 != nullptr && max_splits > 64) max_splits = 64;
    }
    const int splits = (total_tiles < max_splits) ? total_tiles : max_splits;
    const dim3 grid(grid_x, static_cast<unsigned>(splits > 0 ? splits : 1));
    if (vec2_ok) {
        k_inkling_sconv_static_bwd_vec2_persist<<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            w_f32,
            static_cast<const __nv_bfloat16*>(dy_bf16),
            static_cast<__nv_bfloat16*>(dx_bf16),
            dw_f32,
            B, T, C, t_chunk, n_t_tiles
        );
    } else {
        k_inkling_sconv_static_bwd_persist<<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            w_f32,
            static_cast<const __nv_bfloat16*>(dy_bf16),
            static_cast<__nv_bfloat16*>(dx_bf16),
            dw_f32,
            B, T, C, t_chunk, n_t_tiles
        );
    }
    return check_launch();
}

extern "C" int osai_inkling_sconv_dyn_fwd(
    void* ctx_stream,
    const void* x_bf16,
    const void* static_w_bf16,
    const void* dw_dyn_bf16,
    void* y_bf16,
    int B,
    int T,
    int Hkv,
    int Dh
) {
    if (!x_bf16 || !static_w_bf16 || !dw_dyn_bf16 || !y_bf16 || x_bf16 == y_bf16) return -1;
    if (B <= 0 || T <= 0 || Hkv <= 0 || Dh <= 0) return -1;

    constexpr int T_TILE = 32;
    const cudaStream_t s = as_stream(ctx_stream);
    const dim3 grid(
        static_cast<unsigned>(Hkv),
        static_cast<unsigned>((T + T_TILE - 1) / T_TILE),
        static_cast<unsigned>(B)
    );
    k_inkling_sconv_dyn_fwd<T_TILE><<<grid, 128, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<const __nv_bfloat16*>(static_w_bf16),
        static_cast<const __nv_bfloat16*>(dw_dyn_bf16),
        static_cast<__nv_bfloat16*>(y_bf16),
        B, T, Hkv, Dh
    );
    return check_launch();
}

extern "C" int osai_inkling_sconv_dyn_bwd(
    void* ctx_stream,
    const void* x_bf16,
    const void* static_w_bf16,
    const void* dw_dyn_bf16,
    const void* dy_bf16,
    void* dx_bf16,
    float* d_static_w_f32,
    void* d_dw_dyn_bf16,
    int B,
    int T,
    int Hkv,
    int Dh
) {
    if (!x_bf16 || !static_w_bf16 || !dw_dyn_bf16 || !dy_bf16 || !dx_bf16) return -1;
    if (dx_bf16 == x_bf16 || dx_bf16 == dy_bf16) return -1;
    if (B <= 0 || T <= 0 || Hkv <= 0 || Dh <= 0) return -1;

    constexpr int T_TILE = 32;
    const cudaStream_t s = as_stream(ctx_stream);
    const dim3 grid(
        static_cast<unsigned>(Hkv),
        static_cast<unsigned>((T + T_TILE - 1) / T_TILE),
        static_cast<unsigned>(B)
    );
    if (Dh == 128) {
        k_inkling_sconv_dyn_bwd<T_TILE, true><<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(static_w_bf16),
            static_cast<const __nv_bfloat16*>(dw_dyn_bf16),
            static_cast<const __nv_bfloat16*>(dy_bf16),
            static_cast<__nv_bfloat16*>(dx_bf16),
            d_static_w_f32,
            static_cast<__nv_bfloat16*>(d_dw_dyn_bf16),
            B, T, Hkv, Dh
        );
    } else {
        k_inkling_sconv_dyn_bwd<T_TILE, false><<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(x_bf16),
            static_cast<const __nv_bfloat16*>(static_w_bf16),
            static_cast<const __nv_bfloat16*>(dw_dyn_bf16),
            static_cast<const __nv_bfloat16*>(dy_bf16),
            static_cast<__nv_bfloat16*>(dx_bf16),
            d_static_w_f32,
            static_cast<__nv_bfloat16*>(d_dw_dyn_bf16),
            B, T, Hkv, Dh
        );
    }
    return check_launch();
}
