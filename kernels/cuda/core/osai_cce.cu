#include "osai_cce.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

/* ---------------------------------------------------------------------------
 * Constants & Low-Level Helpers
 * --------------------------------------------------------------------------- */
constexpr float kLog2e               = 1.4426950408889634f;
constexpr float kNeg2Log2e           = -2.8853900817779268f;
constexpr float kLn2                 = 0.6931471805599453f;
constexpr int   kMaxPersistentBlocks = 264; /* 2 CTAs/SM on H200 (132 SMs) */
constexpr int   kPlanCacheSlots      = 128;

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u);
}

struct __align__(16) BF16x8 {
    __nv_bfloat162 p[4];
};

static_assert(sizeof(BF16x8) == 16, "BF16x8 must be 16 bytes");

__device__ __forceinline__ BF16x8 load_bf16x8(const __nv_bfloat16* ptr) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    BF16x8 out;
    std::memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ void store_bf16x8_cs(__nv_bfloat16* ptr, const BF16x8& val) {
    uint4 raw;
    std::memcpy(&raw, &val, sizeof(raw));
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w)
        : "memory"
    );
}

__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_tanh_prescaled(float x_times_neg2log2e, float sign_src) {
    float e = fast_exp2(-fabsf(x_times_neg2log2e));
    float t = (1.0f - e) / (1.0f + e);
    return copysignf(t, sign_src);
}

__device__ __forceinline__ float fast_tanh_and_deriv_prescaled(
    float x_times_neg2log2e, float sign_src, float& deriv_out
) {
    float e = fast_exp2(-fabsf(x_times_neg2log2e));
    float inv_1pe = 1.0f / (1.0f + e);
    float t = (1.0f - e) * inv_1pe;
    deriv_out = (4.0f * e) * (inv_1pe * inv_1pe);
    return copysignf(t, sign_src);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_online_exp2(float& m_log2, float& s) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m_log2, offset);
        float os = __shfl_xor_sync(0xffffffffu, s, offset);
        float nm = fmaxf(m_log2, om);
        s = s * fast_exp2(m_log2 - nm) + os * fast_exp2(om - nm);
        m_log2 = nm;
    }
}

__host__ __forceinline__ int resolve_chunk_tokens(int BT, int V, int chunk_tokens) {
    if (BT <= 0) return 0;
    int c = chunk_tokens;
    if (c <= 0) {
        c = (V <= 65536) ? 2048 : 1024;
    }
    if (c < 1) c = 1;
    if (c > BT) c = BT;
    return c;
}

__host__ __forceinline__ bool checked_scratch_bytes(int chunk_len, int V, size_t* out_bytes) {
    if (chunk_len <= 0 || V <= 0) {
        if (out_bytes) *out_bytes = 0u;
        return false;
    }
    const size_t c = static_cast<size_t>(chunk_len);
    const size_t v = static_cast<size_t>(V);
    constexpr size_t kMaxElems = static_cast<size_t>(-1) / sizeof(uint16_t);
    if (c > kMaxElems / v) {
        if (out_bytes) *out_bytes = 0u;
        return false;
    }
    if (out_bytes) *out_bytes = c * v * sizeof(uint16_t);
    return true;
}

__host__ __forceinline__ int launch_check() {
    cudaError_t err = cudaGetLastError();
    return static_cast<int>(err);
}

/* ---------------------------------------------------------------------------
 * Chunked Online-Softmax CE + Optional Softcap Kernels
 *
 *   - WRITE_DLOGITS = true:  2-pass persistent kernel overwriting logits_chunk
 *                            in-place with dLogits_chunk scaled by inv_bt.
 *   - WRITE_DLOGITS = false: 1-pass read-only eval loss kernel (zero Pass 2
 *                            reads or writes!).
 *   - inv_bt = 1.0f / (float)total_BT (NOT 1.0f / chunk_len) so chunk loss and
 *     gradients sum identically to the monolithic [BT, V] formulation.
 * --------------------------------------------------------------------------- */
template <bool USE_SOFTCAP, bool WRITE_DLOGITS>
__global__ void k_cce_chunk_fwd_bwd_vec8(
    __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    float* __restrict__ loss_accum,
    int chunk_len,
    int V8,
    float inv_sc_neg2log2e,
    float sc_log2e,
    float inv_bt,
    float log2_inv_bt
) {
    const int V = V8 << 3;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_m[32];
    __shared__ float s_s[32];
    [[maybe_unused]] __shared__ float s_tgt_x;
    [[maybe_unused]] __shared__ int   s_tgt_found;

    float cta_thread_loss = 0.0f;

    for (int row = blockIdx.x; row < chunk_len; row += gridDim.x) {
        __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(V);
        const uint32_t tgt = targets[row];
        const int tgt_vec  = (tgt < static_cast<uint32_t>(V)) ? static_cast<int>(tgt >> 3) : -1;
        const int tgt_lane = static_cast<int>(tgt & 7u);

        if constexpr (!WRITE_DLOGITS) {
            if (threadIdx.x == 0) {
                s_tgt_found = 0;
            }
            __syncthreads();
        }

        /* Pass 1: vectorized online (max_log2, sum_exp2) with 1 rescale per 8 elements */
        float m_local = -1e30f;
        float s_local = 0.0f;
        for (int v8 = threadIdx.x; v8 < V8; v8 += blockDim.x) {
            const BF16x8 raw8 = load_bf16x8(row_ptr + (static_cast<size_t>(v8) << 3));
            float x[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 rf = __bfloat1622float2(raw8.p[k]);
                if constexpr (USE_SOFTCAP) {
                    x[2 * k]     = sc_log2e * fast_tanh_prescaled(rf.x * inv_sc_neg2log2e, rf.x);
                    x[2 * k + 1] = sc_log2e * fast_tanh_prescaled(rf.y * inv_sc_neg2log2e, rf.y);
                } else {
                    x[2 * k]     = rf.x * kLog2e;
                    x[2 * k + 1] = rf.y * kLog2e;
                }
            }
            if constexpr (!WRITE_DLOGITS) {
                if (v8 == tgt_vec) {
                    float tx = x[0];
                    #pragma unroll
                    for (int i = 1; i < 8; ++i) {
                        if (i == tgt_lane) tx = x[i];
                    }
                    s_tgt_x = tx;
                    s_tgt_found = 1;
                }
            }
            const float m_vec = fmaxf(
                fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])),
                fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]))
            );
            const float m_new = fmaxf(m_local, m_vec);
            s_local *= fast_exp2(m_local - m_new);
            m_local = m_new;
            float sum_vec = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum_vec += fast_exp2(x[i] - m_local);
            }
            s_local += sum_vec;
        }

        warp_reduce_online_exp2(m_local, s_local);
        if (lane == 0) {
            s_m[warp] = m_local;
            s_s[warp] = s_local;
        }
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < nwarps) ? s_m[lane] : -1e30f;
            float bs = (lane < nwarps) ? s_s[lane] : 0.0f;
            warp_reduce_online_exp2(bm, bs);
            if (lane == 0) {
                s_s[0] = bm + log2f(fmaxf(bs, 1e-12f)); /* lse_log2 */
            }
        }
        __syncthreads();

        const float lse_log2 = s_s[0];
        if constexpr (!WRITE_DLOGITS) {
            if (threadIdx.x == 0 && s_tgt_found != 0) {
                cta_thread_loss += (lse_log2 - s_tgt_x) * (kLn2 * inv_bt);
            }
        } else {
            const float p_shift = log2_inv_bt - lse_log2; /* exp2(x_log2 + p_shift) = p * inv_bt */

            /* Pass 2: streaming overwrite logits_chunk with dLogits_chunk + accumulate loss */
            for (int v8 = threadIdx.x; v8 < V8; v8 += blockDim.x) {
                const size_t off = static_cast<size_t>(v8) << 3;
                const BF16x8 raw8 = load_bf16x8(row_ptr + off);
                const bool has_tgt = (v8 == tgt_vec);
                BF16x8 out8;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 rf = __bfloat1622float2(raw8.p[k]);
                    float x0, x1, dcap0, dcap1;
                    if constexpr (USE_SOFTCAP) {
                        x0 = sc_log2e * fast_tanh_and_deriv_prescaled(rf.x * inv_sc_neg2log2e, rf.x, dcap0);
                        x1 = sc_log2e * fast_tanh_and_deriv_prescaled(rf.y * inv_sc_neg2log2e, rf.y, dcap1);
                    } else {
                        x0 = rf.x * kLog2e;
                        x1 = rf.y * kLog2e;
                        dcap0 = 1.0f;
                        dcap1 = 1.0f;
                    }
                    float p0 = fast_exp2(x0 + p_shift);
                    float p1 = fast_exp2(x1 + p_shift);
                    if (has_tgt) {
                        if (2 * k == tgt_lane) {
                            cta_thread_loss += (lse_log2 - x0) * (kLn2 * inv_bt);
                            p0 -= inv_bt;
                        } else if (2 * k + 1 == tgt_lane) {
                            cta_thread_loss += (lse_log2 - x1) * (kLn2 * inv_bt);
                            p1 -= inv_bt;
                        }
                    }
                    out8.p[k] = __float22bfloat162_rn(make_float2(p0 * dcap0, p1 * dcap1));
                }
                store_bf16x8_cs(row_ptr + off, out8);
            }
        }
        __syncthreads();
    }

    cta_thread_loss = warp_reduce_sum(cta_thread_loss);
    if (lane == 0) s_s[warp] = cta_thread_loss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_s[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(loss_accum, v);
    }
}

template <bool USE_SOFTCAP, bool WRITE_DLOGITS>
__global__ void k_cce_chunk_fwd_bwd_scalar(
    __nv_bfloat16* __restrict__ logits,
    const uint32_t* __restrict__ targets,
    float* __restrict__ loss_accum,
    int chunk_len,
    int V,
    float inv_sc_neg2log2e,
    float sc_log2e,
    float inv_bt,
    float log2_inv_bt
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    __shared__ float s_m[32];
    __shared__ float s_s[32];
    [[maybe_unused]] __shared__ float s_tgt_x;
    [[maybe_unused]] __shared__ int   s_tgt_found;

    float cta_thread_loss = 0.0f;

    for (int row = blockIdx.x; row < chunk_len; row += gridDim.x) {
        __nv_bfloat16* row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(V);
        const uint32_t tgt = targets[row];

        if constexpr (!WRITE_DLOGITS) {
            if (threadIdx.x == 0) {
                s_tgt_found = 0;
            }
            __syncthreads();
        }

        float m_local = -1e30f;
        float s_local = 0.0f;
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            const float raw = __bfloat162float(row_ptr[v]);
            float x;
            if constexpr (USE_SOFTCAP) {
                x = sc_log2e * fast_tanh_prescaled(raw * inv_sc_neg2log2e, raw);
            } else {
                x = raw * kLog2e;
            }
            if constexpr (!WRITE_DLOGITS) {
                if (static_cast<uint32_t>(v) == tgt) {
                    s_tgt_x = x;
                    s_tgt_found = 1;
                }
            }
            const float m_new = fmaxf(m_local, x);
            s_local = s_local * fast_exp2(m_local - m_new) + fast_exp2(x - m_new);
            m_local = m_new;
        }

        warp_reduce_online_exp2(m_local, s_local);
        if (lane == 0) {
            s_m[warp] = m_local;
            s_s[warp] = s_local;
        }
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < nwarps) ? s_m[lane] : -1e30f;
            float bs = (lane < nwarps) ? s_s[lane] : 0.0f;
            warp_reduce_online_exp2(bm, bs);
            if (lane == 0) {
                s_s[0] = bm + log2f(fmaxf(bs, 1e-12f));
            }
        }
        __syncthreads();

        const float lse_log2 = s_s[0];
        if constexpr (!WRITE_DLOGITS) {
            if (threadIdx.x == 0 && s_tgt_found != 0) {
                cta_thread_loss += (lse_log2 - s_tgt_x) * (kLn2 * inv_bt);
            }
        } else {
            const float p_shift = log2_inv_bt - lse_log2;

            for (int v = threadIdx.x; v < V; v += blockDim.x) {
                const float raw = __bfloat162float(row_ptr[v]);
                float x, dcap;
                if constexpr (USE_SOFTCAP) {
                    x = sc_log2e * fast_tanh_and_deriv_prescaled(raw * inv_sc_neg2log2e, raw, dcap);
                } else {
                    x = raw * kLog2e;
                    dcap = 1.0f;
                }
                float p = fast_exp2(x + p_shift);
                if (static_cast<uint32_t>(v) == tgt) {
                    cta_thread_loss += (lse_log2 - x) * (kLn2 * inv_bt);
                    p -= inv_bt;
                }
                row_ptr[v] = __float2bfloat16_rn(p * dcap);
            }
        }
        __syncthreads();
    }

    cta_thread_loss = warp_reduce_sum(cta_thread_loss);
    if (lane == 0) s_s[warp] = cta_thread_loss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? s_s[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) atomicAdd(loss_accum, v);
    }
}

/* ---------------------------------------------------------------------------
 * Fixed-Slot 128-Entry LRU cuBLASLt BF16 Plan Cache
 * Guarded by lock-free std::atomic_flag SpinLock (ZERO std::mutex!).
 * --------------------------------------------------------------------------- */
struct CcePlanKey {
    int device_id;
    int m_lt;
    int n_lt;
    int k_lt;
    int beta_nz;
    int ta_cm;
    int tb_cm;
    int align16;
    size_t ws_bytes;

    bool operator==(const CcePlanKey& o) const {
        return device_id == o.device_id &&
               m_lt == o.m_lt &&
               n_lt == o.n_lt &&
               k_lt == o.k_lt &&
               beta_nz == o.beta_nz &&
               ta_cm == o.ta_cm &&
               tb_cm == o.tb_cm &&
               align16 == o.align16 &&
               ws_bytes == o.ws_bytes;
    }
};

struct CcePlanEntry {
    int valid;
    uint64_t last_use;
    CcePlanKey key;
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

struct CcePlanCache {
    SpinLock mu;
    uint64_t clock_tick;
    CcePlanEntry slots[kPlanCacheSlots];
};

CcePlanCache g_plan_cache{};

void destroy_plan_entry(CcePlanEntry& e) {
    if (!e.valid) return;
    if (e.c_desc) cublasLtMatrixLayoutDestroy(e.c_desc);
    if (e.b_desc) cublasLtMatrixLayoutDestroy(e.b_desc);
    if (e.a_desc) cublasLtMatrixLayoutDestroy(e.a_desc);
    if (e.op_desc) cublasLtMatmulDescDestroy(e.op_desc);
    std::memset(&e, 0, sizeof(e));
}

int build_plan_entry(cublasLtHandle_t lt_handle, const CcePlanKey& key, CcePlanEntry& out) {
    std::memset(&out, 0, sizeof(out));
    out.key = key;
    out.valid = 1;

    cublasStatus_t st = cublasLtMatmulDescCreate(&out.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (st != CUBLAS_STATUS_SUCCESS) {
        out.op_desc = nullptr;
        out.valid = 0;
        return static_cast<int>(st);
    }

    const cublasOperation_t op_a = key.ta_cm ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_b = key.tb_cm ? CUBLAS_OP_T : CUBLAS_OP_N;
    st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a));
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatmulDescSetAttribute(out.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b));
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return static_cast<int>(st);
    }

    const int64_t rows_a = key.ta_cm ? static_cast<int64_t>(key.k_lt) : static_cast<int64_t>(key.m_lt);
    const int64_t cols_a = key.ta_cm ? static_cast<int64_t>(key.m_lt) : static_cast<int64_t>(key.k_lt);
    const int64_t rows_b = key.tb_cm ? static_cast<int64_t>(key.n_lt) : static_cast<int64_t>(key.k_lt);
    const int64_t cols_b = key.tb_cm ? static_cast<int64_t>(key.k_lt) : static_cast<int64_t>(key.n_lt);

    st = cublasLtMatrixLayoutCreate(&out.a_desc, CUDA_R_16BF, rows_a, cols_a, rows_a);
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(&out.b_desc, CUDA_R_16BF, rows_b, cols_b, rows_b);
    }
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = cublasLtMatrixLayoutCreate(
            &out.c_desc, CUDA_R_16BF,
            static_cast<int64_t>(key.m_lt),
            static_cast<int64_t>(key.n_lt),
            static_cast<int64_t>(key.m_lt)
        );
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return static_cast<int>(st);
    }

    cublasLtMatmulPreference_t pref = nullptr;
    st = cublasLtMatmulPreferenceCreate(&pref);
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_entry(out);
        return static_cast<int>(st);
    }
    st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &key.ws_bytes, sizeof(key.ws_bytes)
    );
    if (st == CUBLAS_STATUS_SUCCESS && !key.align16) {
        const uint32_t min_align = 2u;
        st = cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &min_align, sizeof(min_align)
        );
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &min_align, sizeof(min_align)
            );
        }
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &min_align, sizeof(min_align)
            );
        }
        if (st == CUBLAS_STATUS_SUCCESS) {
            st = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &min_align, sizeof(min_align)
            );
        }
    }
    if (st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        destroy_plan_entry(out);
        return static_cast<int>(st);
    }

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    st = cublasLtMatmulAlgoGetHeuristic(
        lt_handle, out.op_desc, out.a_desc, out.b_desc, out.c_desc, out.c_desc,
        pref, 1, &heur, &returned
    );
    cublasLtMatmulPreferenceDestroy(pref);

    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        out.algo = heur.algo;
        out.has_algo = 1;
        return 0;
    }

    destroy_plan_entry(out);
    return static_cast<int>((st != CUBLAS_STATUS_SUCCESS) ? st : CUBLAS_STATUS_NOT_SUPPORTED);
}

CcePlanEntry* lookup_or_create_plan(
    cublasLtHandle_t lt_handle,
    CcePlanCache& cache,
    const CcePlanKey& key,
    int* out_err
) {
    int free_idx = -1;
    int lru_idx = 0;
    uint64_t lru_tick = UINT64_MAX;
    for (int i = 0; i < kPlanCacheSlots; ++i) {
        CcePlanEntry& e = cache.slots[i];
        if (e.valid && e.key == key) {
            e.last_use = ++cache.clock_tick;
            if (out_err) *out_err = 0;
            return &e;
        }
        if (!e.valid && free_idx < 0) {
            free_idx = i;
        }
        if (e.valid && e.last_use < lru_tick) {
            lru_tick = e.last_use;
            lru_idx = i;
        }
    }

    const int slot_idx = (free_idx >= 0) ? free_idx : lru_idx;
    if (cache.slots[slot_idx].valid) {
        destroy_plan_entry(cache.slots[slot_idx]);
    }

    const int rc = build_plan_entry(lt_handle, key, cache.slots[slot_idx]);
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
    cudaError_t derr = cudaGetDevice(&device_id);
    if (derr != cudaSuccess) {
        return static_cast<int>(derr);
    }

    const size_t eff_ws_bytes = ws ? ws_bytes : 0u;
    const int align16 = (is_aligned16(a_lt) && is_aligned16(b_lt) && is_aligned16(c_lt)) ? 1 : 0;

    const CcePlanKey key{
        device_id, m_lt, n_lt, k_lt, (beta != 0.0f) ? 1 : 0, ta_cm, tb_cm, align16, eff_ws_bytes
    };

    SpinLockGuard lock(g_plan_cache.mu);
    int rc = 0;
    CcePlanEntry* e = lookup_or_create_plan(lt_handle, g_plan_cache, key, &rc);
    if (!e) {
        return (rc != 0) ? rc : static_cast<int>(CUBLAS_STATUS_NOT_SUPPORTED);
    }

    const cublasStatus_t st = cublasLtMatmul(
        lt_handle, e->op_desc, &alpha,
        a_lt, e->a_desc,
        b_lt, e->b_desc,
        &beta,
        c_lt, e->c_desc,
        c_lt, e->c_desc,
        e->has_algo ? &e->algo : nullptr,
        ws, eff_ws_bytes, stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[OSAI-CCE] BF16 GEMM failed st=%d m=%d n=%d k=%d ta=%d tb=%d\n",
                     static_cast<int>(st), m_lt, n_lt, k_lt, ta_cm, tb_cm);
    }
    return static_cast<int>(st);
}

int launch_cce_ce_kernel(
    cudaStream_t stream,
    __nv_bfloat16* logits_chunk,
    const uint32_t* targets_chunk,
    float* loss_out_f32,
    int c_len,
    int V,
    bool use_sc,
    bool write_dlogits,
    float inv_sc_neg2log2e,
    float sc_log2e,
    float inv_bt,
    float log2_inv_bt
) {
    const int grid = (c_len < kMaxPersistentBlocks) ? c_len : kMaxPersistentBlocks;
    const int threads = (V >= 16384) ? 512 : 256;
    const bool vec_ok = ((V & 7) == 0) && is_aligned16(logits_chunk);

    if (vec_ok) {
        const int V8 = V >> 3;
        if (write_dlogits) {
            if (use_sc) {
                k_cce_chunk_fwd_bwd_vec8<true, true><<<grid, threads, 0, stream>>>(
                    logits_chunk, targets_chunk, loss_out_f32, c_len, V8,
                    inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
                );
            } else {
                k_cce_chunk_fwd_bwd_vec8<false, true><<<grid, threads, 0, stream>>>(
                    logits_chunk, targets_chunk, loss_out_f32, c_len, V8,
                    inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
                );
            }
        } else {
            if (use_sc) {
                k_cce_chunk_fwd_bwd_vec8<true, false><<<grid, threads, 0, stream>>>(
                    logits_chunk, targets_chunk, loss_out_f32, c_len, V8,
                    inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
                );
            } else {
                k_cce_chunk_fwd_bwd_vec8<false, false><<<grid, threads, 0, stream>>>(
                    logits_chunk, targets_chunk, loss_out_f32, c_len, V8,
                    inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
                );
            }
        }
    } else {
        if (write_dlogits) {
            if (use_sc) {
                k_cce_chunk_fwd_bwd_scalar<true, true><<<grid, threads, 0, stream>>>(
                    logits_chunk, targets_chunk, loss_out_f32, c_len, V,
                    inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
                );
            } else {
                k_cce_chunk_fwd_bwd_scalar<false, true><<<grid, threads, 0, stream>>>(
                    logits_chunk, targets_chunk, loss_out_f32, c_len, V,
                    inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
                );
            }
        } else {
            if (use_sc) {
                k_cce_chunk_fwd_bwd_scalar<true, false><<<grid, threads, 0, stream>>>(
                    logits_chunk, targets_chunk, loss_out_f32, c_len, V,
                    inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
                );
            } else {
                k_cce_chunk_fwd_bwd_scalar<false, false><<<grid, threads, 0, stream>>>(
                    logits_chunk, targets_chunk, loss_out_f32, c_len, V,
                    inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
                );
            }
        }
    }
    return launch_check();
}

} /* anonymous namespace */

/* ===========================================================================
 * Public C-ABI Entry Points
 * =========================================================================== */

extern "C" size_t osai_cce_scratch_bytes(int BT, int V, int chunk_tokens) {
    if (BT <= 0 || V <= 0) return 0u;
    const int c = resolve_chunk_tokens(BT, V, chunk_tokens);
    size_t bytes = 0u;
    if (!checked_scratch_bytes(c, V, &bytes)) return 0u;
    return bytes;
}

extern "C" int osai_cce_fwd_bwd(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    const void* H_bf16,
    const void* W_head_bf16,
    const uint32_t* targets,
    float* loss_out_f32,
    void* dH_bf16,
    void* dW_head_bf16,
    void* scratch_logits_bf16,
    size_t scratch_bytes,
    int BT, int D, int V,
    float softcap,
    int chunk_tokens
) {
    if (BT < 0 || D <= 0 || V <= 0) return -1;
    if (BT == 0) return 0;
    if (!lt_handle || !H_bf16 || !W_head_bf16 || !targets || !loss_out_f32 || !scratch_logits_bf16) {
        return -2;
    }

    const int C = resolve_chunk_tokens(BT, V, chunk_tokens);
    size_t req_bytes = 0u;
    if (!checked_scratch_bytes(C, V, &req_bytes) || scratch_bytes < req_bytes) {
        return -3;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(ctx_stream);
    cublasLtHandle_t lt = static_cast<cublasLtHandle_t>(lt_handle);

    const __nv_bfloat16* p_H  = static_cast<const __nv_bfloat16*>(H_bf16);
    __nv_bfloat16* p_dH       = static_cast<__nv_bfloat16*>(dH_bf16);
    __nv_bfloat16* p_logits   = static_cast<__nv_bfloat16*>(scratch_logits_bf16);

    const bool need_dh      = (dH_bf16 != nullptr);
    const bool need_dw      = (dW_head_bf16 != nullptr);
    const bool write_dlogit = (need_dh || need_dw);

    const cudaError_t merr = cudaMemsetAsync(loss_out_f32, 0, sizeof(float), stream);
    if (merr != cudaSuccess) {
        return static_cast<int>(merr);
    }

    const float inv_bt = 1.0f / static_cast<float>(BT);
    const float log2_inv_bt = std::log2f(inv_bt);
    const bool use_sc = (softcap > 0.0f);
    const float inv_sc_neg2log2e = use_sc ? (kNeg2Log2e / softcap) : 0.0f;
    const float sc_log2e = use_sc ? (softcap * kLog2e) : 0.0f;

    const size_t d_sz = static_cast<size_t>(D);

    for (int c0 = 0; c0 < BT; c0 += C) {
        const int rem = BT - c0;
        const int c_len = (rem < C) ? rem : C;
        const size_t tok_off = static_cast<size_t>(c0) * d_sz;
        const __nv_bfloat16* H_chunk = p_H + tok_off;
        const uint32_t* targets_chunk = targets + static_cast<size_t>(c0);

        /* 1. logits_chunk[c_len, V] = H_chunk[c_len, D] @ W_head[V, D]^T
         *    col-major: logits_cm[V, c_len] = W_cm^T[V, D] @ H_cm[D, c_len] (TN)
         */
        int rc = run_cached_bf16_gemm(
            stream, lt, ws, ws_bytes,
            V, c_len, D,
            1, 0,
            W_head_bf16, H_chunk,
            1.0f, 0.0f, p_logits
        );
        if (rc != 0) return rc;

        /* 2. Fused online-softmax CE (+ optional softcap), scaled by 1 / total_BT.
         *    Eval-only mode skips Pass 2 and never writes dLogits_chunk.
         */
        rc = launch_cce_ce_kernel(
            stream, p_logits, targets_chunk, loss_out_f32,
            c_len, V, use_sc, write_dlogit,
            inv_sc_neg2log2e, sc_log2e, inv_bt, log2_inv_bt
        );
        if (rc != 0) return rc;

        /* 3. dW_head[V, D] = dLogits_chunk[c_len, V]^T @ H_chunk[c_len, D] + beta * dW_head
         *    col-major: dW_cm[D, V] = H_cm[D, c_len] @ dLogits_cm^T[c_len, V] (NT)
         *    Runs BEFORE dH so H_chunk stays hot in L2 from step 1 and dH_bf16 == H_bf16 is safe.
         */
        if (need_dw) {
            const float beta = (c0 == 0) ? 0.0f : 1.0f;
            rc = run_cached_bf16_gemm(
                stream, lt, ws, ws_bytes,
                D, V, c_len,
                0, 1,
                H_chunk, p_logits,
                1.0f, beta, dW_head_bf16
            );
            if (rc != 0) return rc;
        }

        /* 4. dH_chunk[c_len, D] = dLogits_chunk[c_len, V] @ W_head[V, D]
         *    col-major: dH_cm[D, c_len] = W_cm[D, V] @ dLogits_cm[V, c_len] (NN)
         */
        if (need_dh) {
            __nv_bfloat16* dH_chunk = p_dH + tok_off;
            rc = run_cached_bf16_gemm(
                stream, lt, ws, ws_bytes,
                D, c_len, V,
                0, 0,
                W_head_bf16, p_logits,
                1.0f, 0.0f, dH_chunk
            );
            if (rc != 0) return rc;
        }
    }

    return 0;
}

extern "C" void osai_cce_plan_cache_clear(void) {
    SpinLockGuard lock(g_plan_cache.mu);
    for (int i = 0; i < kPlanCacheSlots; ++i) {
        if (g_plan_cache.slots[i].valid) {
            destroy_plan_entry(g_plan_cache.slots[i]);
        }
    }
    g_plan_cache.clock_tick = 0u;
}
