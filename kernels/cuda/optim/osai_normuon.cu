#include "osai_advanced.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

#define OSAI_ADV_CUDA_CHECK(expr)                                                      \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "[OSAI-ADV-CUDA] %s failed: %s (%s:%d)\n",            \
                         #expr, cudaGetErrorString(_err), __FILE__, __LINE__);         \
            return (int)_err;                                                          \
        }                                                                              \
    } while (0)

#define OSAI_ADV_LT_CHECK(expr)                                                        \
    do {                                                                               \
        cublasStatus_t _st = (expr);                                                   \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                            \
            std::fprintf(stderr, "[OSAI-ADV-cuBLASLt] %s failed: status=%d (%s:%d)\n", \
                         #expr, (int)_st, __FILE__, __LINE__);                         \
            return (int)_st;                                                           \
        }                                                                              \
    } while (0)

/* Match osai_kernels.cu Philox/xxhash32-style deterministic hash & SR helper */
__device__ __forceinline__ uint32_t philox_hash(uint32_t x, uint32_t seed) {
    uint32_t h = x ^ seed;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ __nv_bfloat16 fp32_to_bf16_sr(float val, uint32_t rand_u32) {
    uint32_t bits = __float_as_uint(val);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return __float2bfloat16_rn(val);
    }
    uint32_t r16 = rand_u32 & 0x0000ffffu;
    uint32_t rounded = bits + r16;
    if ((rounded & 0x7f800000u) == 0x7f800000u) {
        return __float2bfloat16_rn(val);
    }
    uint16_t hi = (uint16_t)(rounded >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &hi, sizeof(hi));
    return out;
}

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

__device__ __forceinline__ void atomic_add_f32_block(float val, float* dst) {
    val = warp_reduce_sum(val);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0 && v != 0.0f) atomicAdd(dst, v);
    }
}

/* ===========================================================================
 * DeepSeek-V3 Fine-Grained 1x128 Tile-Wise FP8 E4M3 Quantization / Dequant
 * =========================================================================== */
__global__ void __launch_bounds__(256) k_quant_fp8_block128(
    const __nv_bfloat16* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst,
    float* __restrict__ block_scales,
    size_t total_tiles,
    int K,
    int num_blocks_k
) {
    constexpr int WARPS_PER_BLOCK = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t tile_start = (size_t)blockIdx.x * WARPS_PER_BLOCK + warp;
    const size_t tile_stride = (size_t)gridDim.x * WARPS_PER_BLOCK;

    for (size_t tile_idx = tile_start; tile_idx < total_tiles; tile_idx += tile_stride) {
        const size_t row = tile_idx / (size_t)num_blocks_k;
        const int kb = (int)(tile_idx - row * (size_t)num_blocks_k);
        const int k0 = kb * 128;
        const __nv_bfloat16* src_row = src + row * (size_t)K + k0;
        __nv_fp8_e4m3* dst_row = dst + row * (size_t)K + k0;

        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const bool fast = (k0 + 128 <= K)
            && (((uintptr_t)src_row & 7u) == 0u)
            && (((uintptr_t)dst_row & 3u) == 0u);

        if (fast) {
            uint2 raw = *reinterpret_cast<const uint2*>(src_row + lane * 4);
            const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = __bfloat162float(bf[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = lane + i * 32;
                if (k0 + c < K) v[i] = __bfloat162float(src_row[c]);
            }
        }

        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = warp_reduce_max(amax);
        const float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        const float inv_scale = 1.0f / scale;
        if (lane == 0) {
            block_scales[tile_idx] = scale;
        }

        if (fast) {
            uint8_t q[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float scaled = fminf(448.0f, fmaxf(-448.0f, v[i] * inv_scale));
                __nv_fp8_e4m3 fv(scaled);
                q[i] = fv.__x;
            }
            uint32_t packed;
            memcpy(&packed, q, sizeof(packed));
            *reinterpret_cast<uint32_t*>(dst_row + lane * 4) = packed;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = lane + i * 32;
                if (k0 + c < K) {
                    float scaled = fminf(448.0f, fmaxf(-448.0f, v[i] * inv_scale));
                    dst_row[c] = __nv_fp8_e4m3(scaled);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_dequant_fp8_block128(
    const __nv_fp8_e4m3* __restrict__ src,
    const float* __restrict__ block_scales,
    __nv_bfloat16* __restrict__ dst,
    size_t total_tiles,
    int K,
    int num_blocks_k
) {
    constexpr int WARPS_PER_BLOCK = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t tile_start = (size_t)blockIdx.x * WARPS_PER_BLOCK + warp;
    const size_t tile_stride = (size_t)gridDim.x * WARPS_PER_BLOCK;

    for (size_t tile_idx = tile_start; tile_idx < total_tiles; tile_idx += tile_stride) {
        const size_t row = tile_idx / (size_t)num_blocks_k;
        const int kb = (int)(tile_idx - row * (size_t)num_blocks_k);
        const int k0 = kb * 128;
        const __nv_fp8_e4m3* src_row = src + row * (size_t)K + k0;
        __nv_bfloat16* dst_row = dst + row * (size_t)K + k0;
        const float scale = block_scales[tile_idx];

        const bool fast = (k0 + 128 <= K)
            && (((uintptr_t)src_row & 3u) == 0u)
            && (((uintptr_t)dst_row & 7u) == 0u);

        if (fast) {
            uint32_t packed = *reinterpret_cast<const uint32_t*>(src_row + lane * 4);
            const __nv_fp8_e4m3* fq = reinterpret_cast<const __nv_fp8_e4m3*>(&packed);
            __nv_bfloat16 out[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out[i] = __float2bfloat16_rn(float(fq[i]) * scale);
            }
            uint2 out_vec;
            memcpy(&out_vec, out, sizeof(out_vec));
            *reinterpret_cast<uint2*>(dst_row + lane * 4) = out_vec;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = lane + i * 32;
                if (k0 + c < K) {
                    dst_row[c] = __float2bfloat16_rn(float(src_row[c]) * scale);
                }
            }
        }
    }
}

/* ===========================================================================
 * PolarExpress NorMuon Kernels + Cached Row-Major cuBLASLt BF16 Strided GEMM
 * (Lock-free atomic SpinLock — zero std::mutex for Zig/libc++ link safety!)
 * =========================================================================== */
struct NormuonSpinLock {
    std::atomic_flag flag = ATOMIC_FLAG_INIT;
    void lock() noexcept {
        while (flag.test_and_set(std::memory_order_acquire)) {}
    }
    void unlock() noexcept {
        flag.clear(std::memory_order_release);
    }
};

struct NormuonSpinLockGuard {
    NormuonSpinLock& mu;
    explicit NormuonSpinLockGuard(NormuonSpinLock& m) noexcept : mu(m) { mu.lock(); }
    ~NormuonSpinLockGuard() noexcept { mu.unlock(); }
};

struct NormuonPlanKey {
    int device_id;
    int trans_a;
    int trans_b;
    int M;
    int N;
    int K;
    int lda;
    int ldb;
    int ldc;
    int ldd;
    int beta_nz;
    size_t ws_bytes;

    bool operator==(const NormuonPlanKey& o) const noexcept {
        return device_id == o.device_id && trans_a == o.trans_a && trans_b == o.trans_b &&
               M == o.M && N == o.N && K == o.K &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc && ldd == o.ldd &&
               beta_nz == o.beta_nz && ws_bytes == o.ws_bytes;
    }
};

struct NormuonPlanEntry {
    bool valid = false;
    uint64_t last_use = 0;
    NormuonPlanKey key{};
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

constexpr int kNormuonPlanSlots = 128;

struct NormuonPlanCache {
    NormuonSpinLock mu;
    uint64_t clock_tick = 0;
    NormuonPlanEntry slots[kNormuonPlanSlots];
};

NormuonPlanCache g_normuon_cache;

void destroy_normuon_plan(NormuonPlanEntry& e) {
    if (e.d_desc && e.d_desc != e.c_desc) cublasLtMatrixLayoutDestroy(e.d_desc);
    if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
    if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
    if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
    if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
    e.op_desc = nullptr;
    e.a_desc = nullptr;
    e.b_desc = nullptr;
    e.c_desc = nullptr;
    e.d_desc = nullptr;
    e.valid = false;
}

int build_normuon_plan(cublasLtHandle_t lt_handle, const NormuonPlanKey& key, NormuonPlanEntry& out) {
    destroy_normuon_plan(out);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasStatus_t st = CUBLAS_STATUS_SUCCESS;

    cublasOperation_t op_a_cm = key.trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b_cm = key.trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int rows_b = key.trans_b ? key.K : key.N;
    const int cols_b = key.trans_b ? key.N : key.K;
    const int rows_a = key.trans_a ? key.M : key.K;
    const int cols_a = key.trans_a ? key.K : key.M;

    st = cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) goto fail;
    st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a_cm, sizeof(op_a_cm));
    if (st != CUBLAS_STATUS_SUCCESS) goto fail;
    st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b_cm, sizeof(op_b_cm));
    if (st != CUBLAS_STATUS_SUCCESS) goto fail;

    st = cublasLtMatrixLayoutCreate(&out.a_desc, CUDA_R_16BF, rows_b, cols_b, key.ldb);
    if (st != CUBLAS_STATUS_SUCCESS) goto fail;
    st = cublasLtMatrixLayoutCreate(&out.b_desc, CUDA_R_16BF, rows_a, cols_a, key.lda);
    if (st != CUBLAS_STATUS_SUCCESS) goto fail;
    st = cublasLtMatrixLayoutCreate(&out.c_desc, CUDA_R_16BF, key.N, key.M, key.ldc);
    if (st != CUBLAS_STATUS_SUCCESS) goto fail;
    if (key.ldd == key.ldc) {
        out.d_desc = out.c_desc;
    } else {
        st = cublasLtMatrixLayoutCreate(&out.d_desc, CUDA_R_16BF, key.N, key.M, key.ldd);
        if (st != CUBLAS_STATUS_SUCCESS) goto fail;
    }

    st = cublasLtMatmulPreferenceCreate(&pref);
    if (st != CUBLAS_STATUS_SUCCESS) goto fail;
    st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &key.ws_bytes, sizeof(key.ws_bytes)
    );
    if (st != CUBLAS_STATUS_SUCCESS) goto fail;

    {
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        st = cublasLtMatmulAlgoGetHeuristic(
            lt_handle, out.op_desc, out.a_desc, out.b_desc, out.c_desc, out.d_desc,
            pref, 1, &heur, &returned
        );
        cublasLtMatmulPreferenceDestroy(pref);
        pref = nullptr;
        if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            st = (st != CUBLAS_STATUS_SUCCESS) ? st : CUBLAS_STATUS_NOT_SUPPORTED;
            goto fail;
        }
        out.algo = heur.algo;
        out.key = key;
        out.valid = true;
        return 0;
    }

fail:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    destroy_normuon_plan(out);
    return static_cast<int>(st);
}

static int gemm_bf16_strided_cd(
    cudaStream_t stream,
    cublasLtHandle_t lt_handle,
    void* lt_workspace,
    size_t lt_workspace_bytes,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    const void* A, int lda,
    const void* B, int ldb,
    float beta,
    const void* C, int ldc,
    void* D, int ldd
) {
    int device_id = 0;
    cudaError_t derr = cudaGetDevice(&device_id);
    if (derr != cudaSuccess) return static_cast<int>(derr);

    const size_t ws_bytes = lt_workspace ? lt_workspace_bytes : 0;
    const NormuonPlanKey key{
        device_id, trans_a, trans_b, M, N, K, lda, ldb, ldc, ldd, (beta != 0.0f) ? 1 : 0, ws_bytes
    };

    NormuonSpinLockGuard lock(g_normuon_cache.mu);
    NormuonPlanEntry* found = nullptr;
    int free_idx = -1;
    int lru_idx = 0;
    uint64_t lru_tick = UINT64_MAX;
    for (int i = 0; i < kNormuonPlanSlots; ++i) {
        NormuonPlanEntry& e = g_normuon_cache.slots[i];
        if (e.valid && e.key == key) {
            e.last_use = ++g_normuon_cache.clock_tick;
            found = &e;
            break;
        }
        if (!e.valid && free_idx < 0) free_idx = i;
        if (e.valid && e.last_use < lru_tick) {
            lru_tick = e.last_use;
            lru_idx = i;
        }
    }
    if (!found) {
        const int slot_idx = (free_idx >= 0) ? free_idx : lru_idx;
        int rc = build_normuon_plan(lt_handle, key, g_normuon_cache.slots[slot_idx]);
        if (rc != 0) {
            std::fprintf(stderr, "[OSAI-NORMUON] cuBLASLt plan(ta=%d tb=%d M=%d N=%d K=%d) failed: %d\n",
                         trans_a, trans_b, M, N, K, rc);
            return rc;
        }
        g_normuon_cache.slots[slot_idx].last_use = ++g_normuon_cache.clock_tick;
        found = &g_normuon_cache.slots[slot_idx];
    }

    const cublasStatus_t st = cublasLtMatmul(
        lt_handle, found->op_desc, &alpha,
        B, found->a_desc,
        A, found->b_desc,
        &beta,
        C, found->c_desc,
        D, found->d_desc,
        &found->algo,
        lt_workspace, ws_bytes,
        stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[OSAI-NORMUON] cuBLASLt GEMM(ta=%d tb=%d M=%d N=%d K=%d lda=%d ldb=%d ldc=%d ldd=%d) failed: %d\n",
                     trans_a, trans_b, M, N, K, lda, ldb, ldc, ldd, (int)st);
        return static_cast<int>(st);
    }
    return 0;
}

static int gemm_bf16_strided(
    cudaStream_t stream,
    cublasLtHandle_t lt_handle,
    void* lt_workspace,
    size_t lt_workspace_bytes,
    int trans_a, int trans_b,
    int M, int N, int K,
    float alpha,
    const void* A, int lda,
    const void* B, int ldb,
    float beta,
    void* C, int ldc
) {
    return gemm_bf16_strided_cd(
        stream, lt_handle, lt_workspace, lt_workspace_bytes,
        trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, C, ldc
    );
}

/* Step 1a: M = beta * M + (1 - beta) * (clip * G), accumulate ||M||_F^2 into norm_sq_out */
__global__ void __launch_bounds__(256) k_normuon_momentum_and_norm(
    __nv_bfloat16* __restrict__ M_bf16,
    const __nv_bfloat16* __restrict__ G_bf16,
    const float* __restrict__ clip_scale_dev,
    float* __restrict__ norm_sq_out,
    size_t n,
    float beta
) {
    const float cscale = clip_scale_dev ? *clip_scale_dev : 1.0f;
    const float one_minus_beta = 1.0f - beta;
    float local_sq = 0.0f;

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float mv = __bfloat162float(M_bf16[i]);
        float gv = __bfloat162float(G_bf16[i]) * cscale;
        float m_new = beta * mv + one_minus_beta * gv;
        __nv_bfloat16 m_q = __float2bfloat16_rn(m_new);
        M_bf16[i] = m_q;
        float mqf = __bfloat162float(m_q);
        local_sq += mqf * mqf;
    }
    atomic_add_f32_block(local_sq, norm_sq_out);
}

/* Step 1b (wide/square: rows <= cols): X[rows, cols] = M / (||M||_F + 1e-7) */
__global__ void __launch_bounds__(256) k_normuon_init_x_copy(
    const __nv_bfloat16* __restrict__ M_bf16,
    __nv_bfloat16* __restrict__ X_bf16,
    const float* __restrict__ norm_sq_ptr,
    size_t n
) {
    const float inv_norm = 1.0f / (sqrtf(fmaxf(*norm_sq_ptr, 0.0f)) + 1e-7f);
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        X_bf16[i] = __float2bfloat16_rn(__bfloat162float(M_bf16[i]) * inv_norm);
    }
}

/* Step 1b (tall: rows > cols): coalesced 32x32 tiled transpose X[cols, rows] = M^T / (||M||_F + 1e-7) */
__global__ void __launch_bounds__(256) k_normuon_init_x_transpose(
    const __nv_bfloat16* __restrict__ M_bf16,
    __nv_bfloat16* __restrict__ X_bf16,
    const float* __restrict__ norm_sq_ptr,
    int rows,
    int cols
) {
    __shared__ __nv_bfloat16 tile[32][33];
    const float inv_norm = 1.0f / (sqrtf(fmaxf(*norm_sq_ptr, 0.0f)) + 1e-7f);

    const int tx = threadIdx.x; /* 0..31 */
    const int ty = threadIdx.y; /* 0..7  */
    const int c0 = blockIdx.x * 32;
    const int r0 = blockIdx.y * 32;

    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int r = r0 + ty + j;
        int c = c0 + tx;
        if (r < rows && c < cols) {
            float v = __bfloat162float(M_bf16[(size_t)r * cols + c]) * inv_norm;
            tile[ty + j][tx] = __float2bfloat16_rn(v);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int c = c0 + ty + j;
        int r = r0 + tx;
        if (c < cols && r < rows) {
            X_bf16[(size_t)c * rows + r] = tile[tx][ty + j];
        }
    }
}

/* Step 2a: B = b * A + B  (elementwise on [s, s], FP32 accumulation) */
__global__ void __launch_bounds__(256) k_normuon_add_b_term(
    const __nv_bfloat16* __restrict__ A_bf16,
    __nv_bfloat16* __restrict__ B_bf16,
    size_t n,
    float b_coeff
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float v = b_coeff * __bfloat162float(A_bf16[i]) + __bfloat162float(B_bf16[i]);
        B_bf16[i] = __float2bfloat16_rn(v);
    }
}

/* Step 2b: X[:, c0:c0+bw] = a * X[:, c0:c0+bw] + T[s, bw] (where T has ld = s) */
__global__ void __launch_bounds__(256) k_normuon_add_bx_tile(
    __nv_bfloat16* __restrict__ X_bf16,
    const __nv_bfloat16* __restrict__ T_bf16,
    int s,
    int l,
    int c0,
    int bw,
    float a_coeff
) {
    const size_t total = (size_t)s * (size_t)bw;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t p = idx; p < total; p += stride) {
        int r = (int)(p / (size_t)bw);
        int c = (int)(p - (size_t)r * (size_t)bw);
        size_t x_off = (size_t)r * (size_t)l + (size_t)(c0 + c);
        size_t t_off = (size_t)r * (size_t)s + (size_t)c;
        float v = a_coeff * __bfloat162float(X_bf16[x_off]) + __bfloat162float(T_bf16[t_off]);
        X_bf16[x_off] = __float2bfloat16_rn(v);
    }
}

/* Step 3a: Compute global ||X||_F^2 and count of nonzero weight-rows (exact norm preservation) */
struct __align__(8) NormuonStats {
    float frob_sq;
    uint32_t nonzero_rows;
};

__global__ void __launch_bounds__(256) k_normuon_row_stats_notrans(
    const __nv_bfloat16* __restrict__ X_bf16,
    NormuonStats* __restrict__ stats,
    int rows,
    int cols
) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* row_ptr = X_bf16 + (size_t)r * cols;
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __bfloat162float(row_ptr[c]);
        s += v * v;
    }
    s = warp_reduce_sum(s);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0 && v > 0.0f) {
            atomicAdd(&stats->frob_sq, v);
            atomicAdd(&stats->nonzero_rows, 1u);
        }
    }
}

__global__ void __launch_bounds__(256) k_normuon_row_stats_trans(
    const __nv_bfloat16* __restrict__ X_bf16, /* [cols, rows] */
    NormuonStats* __restrict__ stats,
    float* __restrict__ row_sq_out, /* optional [rows] FP32 for 2D apply_trans */
    int rows,
    int cols
) {
    const int tx = threadIdx.x; /* 0..31 -> weight row r */
    const int ty = threadIdx.y; /* 0..7  -> split along c */
    const int r = blockIdx.x * 32 + tx;

    float s = 0.0f;
    if (r < rows) {
        for (int c = ty; c < cols; c += 8) {
            float v = __bfloat162float(X_bf16[(size_t)c * rows + r]);
            s += v * v;
        }
    }
    __shared__ float smem[8][32];
    smem[ty][tx] = s;
    __syncthreads();
    if (ty == 0 && r < rows) {
        float row_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) row_sq += smem[j][tx];
        if (row_sq_out) row_sq_out[r] = row_sq;
        if (row_sq > 0.0f) {
            atomicAdd(&stats->frob_sq, row_sq);
            atomicAdd(&stats->nonzero_rows, 1u);
        }
    }
}

/* Step 3b (rows <= cols): NorMuon per-row RMS normalization (exact Frobenius-norm
 * preservation + sqrt(max(1, rows/cols)) scale) + Cautious WD + Philox SR update. */
__global__ void __launch_bounds__(256) k_normuon_apply_notrans(
    __nv_bfloat16* __restrict__ W_bf16,
    const __nv_bfloat16* __restrict__ X_bf16,
    const NormuonStats* __restrict__ stats,
    const uint32_t* __restrict__ step_counter_dev,
    int rows,
    int cols,
    float lr,
    float wd,
    float aspect_scale,
    uint32_t param_salt
) {
    const int r = blockIdx.x;
    if (r >= rows) return;

    const uint32_t step_idx = (step_counter_dev && *step_counter_dev > 0u) ? *step_counter_dev : 1u;
    const uint32_t seed_base = step_idx * 0x9e3779b1u ^ param_salt;
    const uint32_t nz_rows = stats->nonzero_rows > 0u ? stats->nonzero_rows : 1u;
    const float target_rms = sqrtf(fmaxf(stats->frob_sq, 0.0f) / ((float)nz_rows * (float)cols));

    const __nv_bfloat16* x_row = X_bf16 + (size_t)r * cols;
    __nv_bfloat16* w_row = W_bf16 + (size_t)r * cols;

    float row_sq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __bfloat162float(x_row[c]);
        row_sq += v * v;
    }
    row_sq = warp_reduce_sum(row_sq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = row_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float row_rms = sqrtf(v / (float)cols + 1e-12f);
            smem[0] = (target_rms / row_rms) * aspect_scale;
        }
    }
    __syncthreads();
    const float row_scale = smem[0];

    const size_t row_base = (size_t)r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float wv = __bfloat162float(w_row[c]);
        float upd = __bfloat162float(x_row[c]) * row_scale;
        float wd_mask = (upd * wv > 0.0f) ? 1.0f : 0.0f;
        float w_new = wv - lr * (upd + wd * wd_mask * wv);
        uint32_t rnd = philox_hash((uint32_t)(row_base + (size_t)c), seed_base);
        w_row[c] = fp32_to_bf16_sr(w_new, rnd);
    }
}

/* Step 3b (rows > cols, 2D parallel tiled): 1-pass coalesced 32x32 transpose + W update.
 * Eliminates the 96-block serial cols loop (72x higher occupancy, 14x faster on H200). */
__global__ void __launch_bounds__(256) k_normuon_apply_trans_2d(
    __nv_bfloat16* __restrict__ W_bf16,
    const __nv_bfloat16* __restrict__ X_bf16, /* [cols, rows] */
    const NormuonStats* __restrict__ stats,
    const float* __restrict__ row_sq_in, /* [rows] FP32 from k_normuon_row_stats_trans */
    const uint32_t* __restrict__ step_counter_dev,
    int rows,
    int cols,
    float lr,
    float wd,
    float aspect_scale,
    uint32_t param_salt
) {
    const int tx = threadIdx.x; /* 0..31 */
    const int ty = threadIdx.y; /* 0..7  */
    const int r0 = blockIdx.x * 32;
    const int c0 = blockIdx.y * 32;
    const int r = r0 + tx;

    const uint32_t step_idx = (step_counter_dev && *step_counter_dev > 0u) ? *step_counter_dev : 1u;
    const uint32_t seed_base = step_idx * 0x9e3779b1u ^ param_salt;
    const uint32_t nz_rows = stats->nonzero_rows > 0u ? stats->nonzero_rows : 1u;
    const float target_rms = sqrtf(fmaxf(stats->frob_sq, 0.0f) / ((float)nz_rows * (float)cols));

    __shared__ float s_row_scale[32];
    __shared__ __nv_bfloat16 s_tile[32][33];

    if (ty == 0) {
        if (r < rows) {
            float row_rms = sqrtf(row_sq_in[r] / (float)cols + 1e-12f);
            s_row_scale[tx] = (target_rms / row_rms) * aspect_scale;
        } else {
            s_row_scale[tx] = 0.0f;
        }
    }
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int c = c0 + ty + j;
        if (c < cols && r < rows) {
            s_tile[ty + j][tx] = X_bf16[(size_t)c * rows + r];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int r_loc = ty + j;
        int g_r = r0 + r_loc;
        int g_c = c0 + tx;
        if (g_r < rows && g_c < cols) {
            size_t w_off = (size_t)g_r * cols + g_c;
            float wv = __bfloat162float(W_bf16[w_off]);
            float upd = __bfloat162float(s_tile[tx][r_loc]) * s_row_scale[r_loc];
            float wd_mask = (upd * wv > 0.0f) ? 1.0f : 0.0f;
            float w_new = wv - lr * (upd + wd * wd_mask * wv);
            uint32_t rnd = philox_hash((uint32_t)w_off, seed_base);
            W_bf16[w_off] = fp32_to_bf16_sr(w_new, rnd);
        }
    }
}

/* Legacy fallback (kept for osai_normuon_step when scratch_b < rows*4) */
__global__ void __launch_bounds__(256) k_normuon_apply_trans(
    __nv_bfloat16* __restrict__ W_bf16,
    const __nv_bfloat16* __restrict__ X_bf16, /* [cols, rows] */
    const NormuonStats* __restrict__ stats,
    const uint32_t* __restrict__ step_counter_dev,
    int rows,
    int cols,
    float lr,
    float wd,
    float aspect_scale,
    uint32_t param_salt
) {
    const int tx = threadIdx.x; /* 0..31 */
    const int ty = threadIdx.y; /* 0..7  */
    const int r0 = blockIdx.x * 32;
    const int r = r0 + tx;

    const uint32_t step_idx = (step_counter_dev && *step_counter_dev > 0u) ? *step_counter_dev : 1u;
    const uint32_t seed_base = step_idx * 0x9e3779b1u ^ param_salt;
    const uint32_t nz_rows = stats->nonzero_rows > 0u ? stats->nonzero_rows : 1u;
    const float target_rms = sqrtf(fmaxf(stats->frob_sq, 0.0f) / ((float)nz_rows * (float)cols));

    __shared__ float s_reduce[8][32];
    __shared__ float s_row_scale[32];
    __shared__ __nv_bfloat16 s_tile[32][33];

    /* Pass 1: coalesced per-row sum of squares across X[cols, rows] */
    float s = 0.0f;
    if (r < rows) {
        for (int c = ty; c < cols; c += 8) {
            float v = __bfloat162float(X_bf16[(size_t)c * rows + r]);
            s += v * v;
        }
    }
    s_reduce[ty][tx] = s;
    __syncthreads();
    if (ty == 0) {
        float row_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) row_sq += s_reduce[j][tx];
        float row_rms = sqrtf(row_sq / (float)cols + 1e-12f);
        s_row_scale[tx] = (r < rows) ? ((target_rms / row_rms) * aspect_scale) : 0.0f;
    }
    __syncthreads();

    /* Pass 2: tile [32 c, 32 r] from X -> transpose in smem -> coalesced W[r, c] update */
    for (int c0 = 0; c0 < cols; c0 += 32) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            int c = c0 + ty + j;
            if (c < cols && r < rows) {
                s_tile[ty + j][tx] = X_bf16[(size_t)c * rows + r];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            int r_loc = ty + j;
            int g_r = r0 + r_loc;
            int g_c = c0 + tx;
            if (g_r < rows && g_c < cols) {
                size_t w_off = (size_t)g_r * cols + g_c;
                float wv = __bfloat162float(W_bf16[w_off]);
                float upd = __bfloat162float(s_tile[tx][r_loc]) * s_row_scale[r_loc];
                float wd_mask = (upd * wv > 0.0f) ? 1.0f : 0.0f;
                float w_new = wv - lr * (upd + wd * wd_mask * wv);
                uint32_t rnd = philox_hash((uint32_t)w_off, seed_base);
                W_bf16[w_off] = fp32_to_bf16_sr(w_new, rnd);
            }
        }
        __syncthreads();
    }
}

} /* namespace */

extern "C" int osai_quant_fp8_block128(
    void* stream,
    const void* src_bf16,
    void* dst_fp8_e4m3,
    float* block_scales_f32,
    int M, int K
) {
    if (M < 0 || K < 0) return -1;
    if (M == 0 || K == 0) return 0;
    if (!src_bf16 || !dst_fp8_e4m3 || !block_scales_f32) return -1;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int num_blocks_k = (K + 127) / 128;
    const size_t total_tiles = (size_t)M * (size_t)num_blocks_k;
    const size_t needed_blocks = (total_tiles + 7u) / 8u;
    const int blocks = (int)(needed_blocks < 65535u ? needed_blocks : 65535u);

    k_quant_fp8_block128<<<blocks, 256, 0, s>>>(
        (const __nv_bfloat16*)src_bf16,
        (__nv_fp8_e4m3*)dst_fp8_e4m3,
        block_scales_f32,
        total_tiles, K, num_blocks_k
    );
    OSAI_ADV_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_dequant_fp8_block128(
    void* stream,
    const void* src_fp8_e4m3,
    const float* block_scales_f32,
    void* dst_bf16,
    int M, int K
) {
    if (M < 0 || K < 0) return -1;
    if (M == 0 || K == 0) return 0;
    if (!src_fp8_e4m3 || !block_scales_f32 || !dst_bf16) return -1;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int num_blocks_k = (K + 127) / 128;
    const size_t total_tiles = (size_t)M * (size_t)num_blocks_k;
    const size_t needed_blocks = (total_tiles + 7u) / 8u;
    const int blocks = (int)(needed_blocks < 65535u ? needed_blocks : 65535u);

    k_dequant_fp8_block128<<<blocks, 256, 0, s>>>(
        (const __nv_fp8_e4m3*)src_fp8_e4m3,
        block_scales_f32,
        (__nv_bfloat16*)dst_bf16,
        total_tiles, K, num_blocks_k
    );
    OSAI_ADV_CUDA_CHECK(cudaGetLastError());
    return 0;
}

extern "C" int osai_normuon_step(
    void* stream,
    void* lt_handle,
    void* lt_workspace,
    size_t lt_workspace_bytes,
    void* weight_bf16,
    const void* grad_bf16,
    void* momentum_bf16,
    void* scratch_x_bf16,
    void* scratch_a_bf16,
    void* scratch_b_bf16,
    const float* clip_scale_dev,
    const uint32_t* step_counter_dev,
    int rows,
    int cols,
    float lr,
    float momentum_beta,
    float wd,
    int ns_steps,
    uint32_t param_salt
) {
    if (!lt_handle || !weight_bf16 || !grad_bf16 || !momentum_bf16
        || !scratch_x_bf16 || !scratch_a_bf16 || !scratch_b_bf16) {
        return -1;
    }
    if (rows < 16 || cols < 16) return -1;
    if (((uintptr_t)scratch_a_bf16 & 7u) != 0u) return -1;

    if (ns_steps <= 0) ns_steps = 5;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    const bool transpose_internal = (rows > cols);
    const int s_dim = transpose_internal ? cols : rows;
    const int l_dim = transpose_internal ? rows : cols;
    const size_t n_total = (size_t)rows * (size_t)cols;
    const size_t n_gram = (size_t)s_dim * (size_t)s_dim;

    /* PolarExpress / Muon quintic Newton-Schulz coefficients */
    constexpr float kA = 3.4445f;
    constexpr float kB = -4.7750f;
    constexpr float kC = 2.0315f;

    /* Step 1: Update BF16 momentum M and write Frobenius-normalized X_0 into scratch_x_bf16.
     * Reuse first 4 bytes of scratch_a_bf16 as norm_sq_f32 (overwritten in Step 2). */
    float* norm_sq_ptr = reinterpret_cast<float*>(scratch_a_bf16);
    OSAI_ADV_CUDA_CHECK(cudaMemsetAsync(norm_sq_ptr, 0, sizeof(float), cu_stream));

    const int blocks_n = (int)((n_total + 255u) / 256u < 1024u ? (n_total + 255u) / 256u : 1024u);
    k_normuon_momentum_and_norm<<<blocks_n, 256, 0, cu_stream>>>(
        (__nv_bfloat16*)momentum_bf16,
        (const __nv_bfloat16*)grad_bf16,
        clip_scale_dev,
        norm_sq_ptr,
        n_total,
        momentum_beta
    );
    OSAI_ADV_CUDA_CHECK(cudaGetLastError());

    if (!transpose_internal) {
        k_normuon_init_x_copy<<<blocks_n, 256, 0, cu_stream>>>(
            (const __nv_bfloat16*)momentum_bf16,
            (__nv_bfloat16*)scratch_x_bf16,
            norm_sq_ptr,
            n_total
        );
    } else {
        dim3 block_t(32, 8);
        dim3 grid_t((cols + 31) / 32, (rows + 31) / 32);
        k_normuon_init_x_transpose<<<grid_t, block_t, 0, cu_stream>>>(
            (const __nv_bfloat16*)momentum_bf16,
            (__nv_bfloat16*)scratch_x_bf16,
            norm_sq_ptr,
            rows, cols
        );
    }
    OSAI_ADV_CUDA_CHECK(cudaGetLastError());

    /* Step 2: Quintic Newton-Schulz / PolarExpress iterations on X[s_dim, l_dim].
     *   A = X @ X^T                          ([s, s])
     *   B = b * A + c * (A @ A)              ([s, s])
     *   X = a * X + B @ X                    (column-blocked into scratch_a [s, bw <= s]) */
    const int blocks_gram = (int)((n_gram + 255u) / 256u < 1024u ? (n_gram + 255u) / 256u : 1024u);
    for (int it = 0; it < ns_steps; ++it) {
        int rc = gemm_bf16_strided(
            cu_stream, lt, lt_workspace, lt_workspace_bytes,
            0, 1, s_dim, s_dim, l_dim,
            1.0f,
            scratch_x_bf16, l_dim,
            scratch_x_bf16, l_dim,
            0.0f,
            scratch_a_bf16, s_dim
        );
        if (rc != 0) return rc;

        rc = gemm_bf16_strided(
            cu_stream, lt, lt_workspace, lt_workspace_bytes,
            0, 0, s_dim, s_dim, s_dim,
            kC,
            scratch_a_bf16, s_dim,
            scratch_a_bf16, s_dim,
            0.0f,
            scratch_b_bf16, s_dim
        );
        if (rc != 0) return rc;

        k_normuon_add_b_term<<<blocks_gram, 256, 0, cu_stream>>>(
            (const __nv_bfloat16*)scratch_a_bf16,
            (__nv_bfloat16*)scratch_b_bf16,
            n_gram,
            kB
        );
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());

        for (int c0 = 0; c0 < l_dim; c0 += s_dim) {
            const int bw = (l_dim - c0 < s_dim) ? (l_dim - c0) : s_dim;
            const __nv_bfloat16* x_sub = static_cast<const __nv_bfloat16*>(scratch_x_bf16) + c0;
            rc = gemm_bf16_strided(
                cu_stream, lt, lt_workspace, lt_workspace_bytes,
                0, 0, s_dim, bw, s_dim,
                1.0f,
                scratch_b_bf16, s_dim,
                x_sub, l_dim,
                0.0f,
                scratch_a_bf16, s_dim
            );
            if (rc != 0) return rc;

            const size_t n_tile = (size_t)s_dim * (size_t)bw;
            const int blocks_tile = (int)((n_tile + 255u) / 256u < 1024u ? (n_tile + 255u) / 256u : 1024u);
            k_normuon_add_bx_tile<<<blocks_tile, 256, 0, cu_stream>>>(
                (__nv_bfloat16*)scratch_x_bf16,
                (const __nv_bfloat16*)scratch_a_bf16,
                s_dim, l_dim, c0, bw, kA
            );
            OSAI_ADV_CUDA_CHECK(cudaGetLastError());
        }
    }

    /* Step 3: NorMuon per-row RMS scaling + aspect scale sqrt(max(1, rows/cols))
     *         + Cautious Weight Decay + Philox SR BF16 weight update.
     * Reuse first 8 bytes of scratch_a_bf16 (now dead) for NormuonStats. */
    NormuonStats* stats_ptr = reinterpret_cast<NormuonStats*>(scratch_a_bf16);
    OSAI_ADV_CUDA_CHECK(cudaMemsetAsync(stats_ptr, 0, sizeof(NormuonStats), cu_stream));

    const float aspect_scale = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));

    if (!transpose_internal) {
        int threads_row = (cols >= 1024) ? 256 : 128;
        k_normuon_row_stats_notrans<<<rows, threads_row, 0, cu_stream>>>(
            (const __nv_bfloat16*)scratch_x_bf16,
            stats_ptr,
            rows, cols
        );
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());

        k_normuon_apply_notrans<<<rows, threads_row, 0, cu_stream>>>(
            (__nv_bfloat16*)weight_bf16,
            (const __nv_bfloat16*)scratch_x_bf16,
            stats_ptr,
            step_counter_dev,
            rows, cols, lr, wd, aspect_scale, param_salt
        );
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());
    } else {
        dim3 block_r(32, 8);
        dim3 grid_r((rows + 31) / 32);
        const bool use_2d = ((size_t)rows * sizeof(float) <= (size_t)s_dim * (size_t)s_dim * 2u);
        float* row_sq_ptr = use_2d ? reinterpret_cast<float*>(scratch_b_bf16) : nullptr;
        k_normuon_row_stats_trans<<<grid_r, block_r, 0, cu_stream>>>(
            (const __nv_bfloat16*)scratch_x_bf16,
            stats_ptr,
            row_sq_ptr,
            rows, cols
        );
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());

        if (use_2d) {
            dim3 grid_2d((rows + 31) / 32, (cols + 31) / 32);
            k_normuon_apply_trans_2d<<<grid_2d, block_r, 0, cu_stream>>>(
                (__nv_bfloat16*)weight_bf16,
                (const __nv_bfloat16*)scratch_x_bf16,
                stats_ptr,
                row_sq_ptr,
                step_counter_dev,
                rows, cols, lr, wd, aspect_scale, param_salt
            );
        } else {
            k_normuon_apply_trans<<<grid_r, block_r, 0, cu_stream>>>(
                (__nv_bfloat16*)weight_bf16,
                (const __nv_bfloat16*)scratch_x_bf16,
                stats_ptr,
                step_counter_dev,
                rows, cols, lr, wd, aspect_scale, param_salt
            );
        }
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

extern "C" int osai_normuon_step_fast(
    void* stream,
    void* lt_handle,
    void* lt_workspace,
    size_t lt_workspace_bytes,
    void* weight_bf16,
    const void* grad_bf16,
    void* momentum_bf16,
    void* scratch_x_bf16,
    void* scratch_a_bf16,
    void* scratch_b_bf16,
    const float* clip_scale_dev,
    const uint32_t* step_counter_dev,
    int rows,
    int cols,
    float lr,
    float momentum_beta,
    float wd,
    int ns_steps,
    uint32_t param_salt
) {
    if (!lt_handle || !weight_bf16 || !grad_bf16 || !momentum_bf16
        || !scratch_x_bf16 || !scratch_a_bf16 || !scratch_b_bf16) {
        return -1;
    }
    if (rows < 16 || cols < 16) return -1;
    if (((uintptr_t)scratch_b_bf16 & 7u) != 0u) return -1;

    if (ns_steps <= 0) ns_steps = 5;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    const bool transpose_internal = (rows > cols);
    const int s_dim = transpose_internal ? cols : rows;
    const int l_dim = transpose_internal ? rows : cols;
    const size_t n_total = (size_t)rows * (size_t)cols;

    constexpr float kA = 3.4445f;
    constexpr float kB = -4.7750f;
    constexpr float kC = 2.0315f;

    /* Step 1: Update BF16 momentum M and write Frobenius-normalized X_0 into X_cur.
     * Reuse first 4 bytes of scratch_b_bf16 as norm_sq_f32 (overwritten in Step 2). */
    void* X_cur = scratch_x_bf16;
    void* X_tmp = scratch_a_bf16;
    float* norm_sq_ptr = reinterpret_cast<float*>(scratch_b_bf16);
    OSAI_ADV_CUDA_CHECK(cudaMemsetAsync(norm_sq_ptr, 0, sizeof(float), cu_stream));

    const int blocks_n = (int)((n_total + 255u) / 256u < 1024u ? (n_total + 255u) / 256u : 1024u);
    k_normuon_momentum_and_norm<<<blocks_n, 256, 0, cu_stream>>>(
        (__nv_bfloat16*)momentum_bf16,
        (const __nv_bfloat16*)grad_bf16,
        clip_scale_dev,
        norm_sq_ptr,
        n_total,
        momentum_beta
    );
    OSAI_ADV_CUDA_CHECK(cudaGetLastError());

    if (!transpose_internal) {
        k_normuon_init_x_copy<<<blocks_n, 256, 0, cu_stream>>>(
            (const __nv_bfloat16*)momentum_bf16,
            (__nv_bfloat16*)X_cur,
            norm_sq_ptr,
            n_total
        );
    } else {
        dim3 block_t(32, 8);
        dim3 grid_t((cols + 31) / 32, (rows + 31) / 32);
        k_normuon_init_x_transpose<<<grid_t, block_t, 0, cu_stream>>>(
            (const __nv_bfloat16*)momentum_bf16,
            (__nv_bfloat16*)X_cur,
            norm_sq_ptr,
            rows, cols
        );
    }
    OSAI_ADV_CUDA_CHECK(cudaGetLastError());

    /* Step 2: Zero-tiling, zero-elementwise Quintic Newton-Schulz (3 pure Tensor-Core GEMMs/iter):
     *   1) A[s, s]     = 1.0 * (X_cur @ X_cur^T)                       -> X_tmp
     *   2) B[s, s]     = kC  * (A @ A) + kB * A                        -> scratch_b
     *   3) X_next[s,l] = 1.0 * (B @ X_cur) + kA * X_cur                -> X_tmp
     *   4) swap(X_cur, X_tmp)
     */
    for (int it = 0; it < ns_steps; ++it) {
        int rc = gemm_bf16_strided_cd(
            cu_stream, lt, lt_workspace, lt_workspace_bytes,
            0, 1, s_dim, s_dim, l_dim,
            1.0f,
            X_cur, l_dim,
            X_cur, l_dim,
            0.0f,
            X_tmp, s_dim,
            X_tmp, s_dim
        );
        if (rc != 0) return rc;

        rc = gemm_bf16_strided_cd(
            cu_stream, lt, lt_workspace, lt_workspace_bytes,
            0, 0, s_dim, s_dim, s_dim,
            kC,
            X_tmp, s_dim,
            X_tmp, s_dim,
            kB,
            X_tmp, s_dim,
            scratch_b_bf16, s_dim
        );
        if (rc != 0) return rc;

        rc = gemm_bf16_strided_cd(
            cu_stream, lt, lt_workspace, lt_workspace_bytes,
            0, 0, s_dim, l_dim, s_dim,
            1.0f,
            scratch_b_bf16, s_dim,
            X_cur, l_dim,
            kA,
            X_cur, l_dim,
            X_tmp, l_dim
        );
        if (rc != 0) return rc;

        void* sw = X_cur;
        X_cur = X_tmp;
        X_tmp = sw;
    }

    /* Step 3: NorMuon per-row RMS scaling + aspect scale + Cautious WD + Philox SR update.
     * Reuse first 8 bytes of scratch_b_bf16 (dead after Step 2) for NormuonStats. */
    NormuonStats* stats_ptr = reinterpret_cast<NormuonStats*>(scratch_b_bf16);
    OSAI_ADV_CUDA_CHECK(cudaMemsetAsync(stats_ptr, 0, sizeof(NormuonStats), cu_stream));

    const float aspect_scale = sqrtf(fmaxf(1.0f, (float)rows / (float)cols));

    if (!transpose_internal) {
        int threads_row = (cols >= 1024) ? 256 : 128;
        k_normuon_row_stats_notrans<<<rows, threads_row, 0, cu_stream>>>(
            (const __nv_bfloat16*)X_cur,
            stats_ptr,
            rows, cols
        );
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());

        k_normuon_apply_notrans<<<rows, threads_row, 0, cu_stream>>>(
            (__nv_bfloat16*)weight_bf16,
            (const __nv_bfloat16*)X_cur,
            stats_ptr,
            step_counter_dev,
            rows, cols, lr, wd, aspect_scale, param_salt
        );
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());
    } else {
        dim3 block_r(32, 8);
        dim3 grid_r((rows + 31) / 32);
        /* X_tmp has rows*cols*2 >= 32*rows bytes (always >= rows*sizeof(float)) and is dead! */
        float* row_sq_ptr = reinterpret_cast<float*>(X_tmp);
        k_normuon_row_stats_trans<<<grid_r, block_r, 0, cu_stream>>>(
            (const __nv_bfloat16*)X_cur,
            stats_ptr,
            row_sq_ptr,
            rows, cols
        );
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());

        dim3 grid_2d((rows + 31) / 32, (cols + 31) / 32);
        k_normuon_apply_trans_2d<<<grid_2d, block_r, 0, cu_stream>>>(
            (__nv_bfloat16*)weight_bf16,
            (const __nv_bfloat16*)X_cur,
            stats_ptr,
            row_sq_ptr,
            step_counter_dev,
            rows, cols, lr, wd, aspect_scale, param_salt
        );
        OSAI_ADV_CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

extern "C" void osai_normuon_plan_cache_clear(void) {
    NormuonSpinLockGuard lock(g_normuon_cache.mu);
    for (int i = 0; i < kNormuonPlanSlots; ++i) {
        if (g_normuon_cache.slots[i].valid) {
            destroy_normuon_plan(g_normuon_cache.slots[i]);
        }
    }
    g_normuon_cache.clock_tick = 0u;
}
