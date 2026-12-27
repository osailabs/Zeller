#include "osai_arch.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ===========================================================================
 * Constants, Lock-Free Device Caches & Low-Level Helpers
 * =========================================================================== */

constexpr int   kMaxS        = 16;
constexpr int   kMaxQ        = 4;
constexpr int   kMaxDevCache = 64;
constexpr int   kMaxWarps    = 16; /* 512 / 32 */
constexpr int   kDefaultSmem = 49152;
constexpr float kNegLog2e    = -1.4426950408889634f;
constexpr float kLog2e       =  1.4426950408889634f;
constexpr float kOneThird    =  1.0f / 3.0f;
constexpr float kTwoThirds   =  2.0f / 3.0f;

std::atomic<int> g_dev_sm_count[kMaxDevCache];
std::atomic<int> g_dev_optin_smem[kMaxDevCache];

/* Track configured dynamic smem per kernel specialization per device (avoid repeated driver calls). */
constexpr int kMaxSmemSlots = 32;
std::atomic<int> g_func_smem_cfg[kMaxDevCache][kMaxSmemSlots];

static inline int get_cur_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    return dev;
}

static inline int get_sm_count(int dev) {
    if (dev >= 0 && dev < kMaxDevCache) {
        int cached = g_dev_sm_count[dev].load(std::memory_order_relaxed);
        if (cached > 0) return cached;
        int sm = 0;
        if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
            g_dev_sm_count[dev].store(sm, std::memory_order_relaxed);
            return sm;
        }
        return 48;
    }
    int sm = 0;
    if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sm > 0) {
        return sm;
    }
    return 48;
}

static inline int get_optin_smem(int dev) {
    if (dev >= 0 && dev < kMaxDevCache) {
        int cached = g_dev_optin_smem[dev].load(std::memory_order_relaxed);
        if (cached > 0) return cached;
        int max_s = 0;
        if (cudaDeviceGetAttribute(&max_s, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && max_s > 0) {
            g_dev_optin_smem[dev].store(max_s, std::memory_order_relaxed);
            return max_s;
        }
        return kDefaultSmem;
    }
    int max_s = 0;
    if (cudaDeviceGetAttribute(&max_s, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && max_s > 0) {
        return max_s;
    }
    return kDefaultSmem;
}

template <typename KernelFn>
static inline int ensure_dynamic_smem(int dev, int slot, KernelFn fn, int smem_bytes) {
    if (smem_bytes <= kDefaultSmem) return 0;
    if (dev >= 0 && dev < kMaxDevCache && slot >= 0 && slot < kMaxSmemSlots) {
        int cur = g_func_smem_cfg[dev][slot].load(std::memory_order_relaxed);
        if (smem_bytes <= cur) return 0;
        cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (err != cudaSuccess) return static_cast<int>(err);
        g_func_smem_cfg[dev][slot].store(smem_bytes, std::memory_order_relaxed);
        return 0;
    }
    cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

static inline cudaStream_t as_stream(void* ctx_stream) {
    return static_cast<cudaStream_t>(ctx_stream);
}

static inline int check_launch() {
    cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

static inline bool mul_overflow_size(size_t a, size_t b, size_t& out) {
    if (b != 0u && a > (SIZE_MAX / b)) return true;
    out = a * b;
    return false;
}

struct __align__(16) BF16x8 {
    __nv_bfloat162 p[4];
};

static_assert(sizeof(BF16x8) == 16, "BF16x8 must be 16 bytes");

__device__ __forceinline__ BF16x8 zero_bf16x8() {
    BF16x8 z;
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    std::memcpy(&z, &raw, sizeof(raw));
    return z;
}

__device__ __forceinline__ BF16x8 load_bf16x8(const __nv_bfloat16* ptr) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    BF16x8 out;
    std::memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const BF16x8& val) {
    uint4 raw;
    std::memcpy(&raw, &val, sizeof(raw));
    *reinterpret_cast<uint4*>(ptr) = raw;
}

__device__ __forceinline__ void unpack_bf16x8(const BF16x8& v, float out[8]) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(v.p[k]);
        out[2 * k]     = f.x;
        out[2 * k + 1] = f.y;
    }
}

__device__ __forceinline__ BF16x8 pack_bf16x8(const float in[8]) {
    BF16x8 out;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out.p[k] = __float22bfloat162_rn(make_float2(in[2 * k], in[2 * k + 1]));
    }
    return out;
}

__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_exp2(kNegLog2e * x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ void cp_async_16b(uint4* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(smem_addr), "l"(gmem_src)
        : "memory"
    );
#else
    *smem_dst = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit_and_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

/* Exact unsigned division for n in [0, 2^31 - 1], d in [1, 2^30] */
struct FastDivU32 {
    uint32_t d;
    uint32_t magic; /* 0 => power-of-two shift path */
    uint32_t shift;
};

static inline FastDivU32 make_fast_div_u32(uint32_t d) {
    FastDivU32 fd;
    fd.d = d;
    if (d <= 1u) {
        fd.magic = 0u;
        fd.shift = 0u;
        return fd;
    }
    uint32_t l = 0u;
    uint32_t tmp = d - 1u;
    while (tmp > 0u) {
        ++l;
        tmp >>= 1;
    }
    if ((d & (d - 1u)) == 0u) {
        fd.magic = 0u;
        fd.shift = l;
        return fd;
    }
    uint64_t m = ((1ULL << (31u + l)) + static_cast<uint64_t>(d) - 1ULL) / static_cast<uint64_t>(d);
    fd.magic = static_cast<uint32_t>(m);
    fd.shift = l - 1u;
    return fd;
}

__device__ __forceinline__ void fast_divmod_u32(uint32_t n, FastDivU32 fd, uint32_t& q, uint32_t& r) {
    if (fd.magic != 0u) {
        q = __umulhi(n, fd.magic) >> fd.shift;
        r = n - q * fd.d;
    } else {
        q = n >> fd.shift;
        r = n & (fd.d - 1u);
    }
}

/* Deterministic Inkling-2-Grafted multi-order hashes (zero cross-sequence leakage) */
template <bool POW2_BUCKETS>
__device__ __forceinline__ void compute_engram_hashes(
    const uint32_t* __restrict__ tok_ids,
    size_t row,
    int t,
    uint32_t n_buckets,
    uint32_t& h_bi,
    uint32_t& h_tri,
    uint32_t& h_skip
) {
    uint64_t x0 = static_cast<uint64_t>(tok_ids[row]);
    uint64_t x1 = (t >= 1) ? static_cast<uint64_t>(tok_ids[row - 1u]) : 0ULL;
    uint64_t x2 = (t >= 2) ? static_cast<uint64_t>(tok_ids[row - 2u]) : 0ULL;
    uint64_t raw_bi   = (x0 * 1000003ULL)    ^ (x1 * 9176ULL + 17ULL);
    uint64_t raw_tri  = (x0 * 1000003ULL)    ^ (x1 * 9176ULL) ^ (x2 * 1315423911ULL + 31ULL);
    uint64_t raw_skip = (x0 * 2654435761ULL) ^ (x2 * 2246822519ULL + 53ULL);
    if constexpr (POW2_BUCKETS) {
        uint64_t mask = static_cast<uint64_t>(n_buckets - 1u);
        h_bi   = static_cast<uint32_t>(raw_bi & mask);
        h_tri  = static_cast<uint32_t>(raw_tri & mask);
        h_skip = static_cast<uint32_t>(raw_skip & mask);
    } else {
        uint64_t nb = static_cast<uint64_t>(n_buckets);
        h_bi   = static_cast<uint32_t>(raw_bi % nb);
        h_tri  = static_cast<uint32_t>(raw_tri % nb);
        h_skip = static_cast<uint32_t>(raw_skip % nb);
    }
}

/* ===========================================================================
 * 1. Zero-Concat Fused Block Attention Residuals (BlockAttnRes / MultiQuery-BAR)
 * =========================================================================== */

/* Fast 1-pass-over-V kernel: caches V[0..S-1, t, :] in dynamic shared memory.
 * Requires D % 8 == 0, D8 <= BLOCK_THREADS, and smem fits in device opt-in limit.
 * Zero concat, single HBM read of V per token, zero spills.
 */
template <int BLOCK_THREADS, int Q_VAL>
__global__ void k_bar_fwd_vpt1(
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_norm,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ alpha_out,
    float* __restrict__ rstd_out,
    int S,
    int BT,
    int D8,
    float scale,
    float eps
) {
    extern __shared__ uint4 smem_raw[];
    /* Layout: v_smem[S * D8] uint4, then smem_ss[S], smem_rz[Q_VAL * S], smem_alpha[Q_VAL * S] */
    uint4* v_smem     = smem_raw;
    float* smem_ss    = reinterpret_cast<float*>(v_smem + static_cast<size_t>(S) * D8);
    float* smem_rz    = smem_ss + S;
    float* smem_alpha = smem_rz + Q_VAL * S;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool active = (tid < D8);
    const int col = tid << 3;
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t stride_s = static_cast<size_t>(BT) * D;
    const float inv_D = 1.0f / static_cast<float>(D);

    BF16x8 wn8_reg = zero_bf16x8();
    BF16x8 wq8_reg[Q_VAL];
    #pragma unroll
    for (int q = 0; q < Q_VAL; ++q) wq8_reg[q] = zero_bf16x8();
    if (active) {
        if (w_norm != nullptr) wn8_reg = load_bf16x8(w_norm + col);
        #pragma unroll
        for (int q = 0; q < Q_VAL; ++q) {
            wq8_reg[q] = load_bf16x8(w_q + static_cast<size_t>(q) * D + col);
        }
    }
    const bool has_wn = (w_norm != nullptr);

    const int n_acc = S + Q_VAL * S;
    for (int i = tid; i < n_acc; i += BLOCK_THREADS) {
        smem_ss[i] = 0.0f;
    }
    __syncthreads();

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t t_off = static_cast<size_t>(t) * D + static_cast<size_t>(col);

        /* Pipeline ALL S global->shared 16B loads in flight simultaneously via cp.async */
        if (active) {
            for (int s = 0; s < S; ++s) {
                cp_async_16b(&v_smem[static_cast<size_t>(s) * D8 + tid],
                             V + static_cast<size_t>(s) * stride_s + t_off);
            }
        }
        cp_async_commit_and_wait();

        /* Pass 1: read v_smem (zero HBM wait!), use register-cached w_norm & w_q */
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
            float rz[Q_VAL];
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) rz[q] = 0.0f;

            if (active) {
                uint4 raw_v = v_smem[static_cast<size_t>(s) * D8 + tid];
                BF16x8 v8;
                std::memcpy(&v8, &raw_v, sizeof(raw_v));

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 vf  = __bfloat1622float2(v8.p[k]);
                    float2 wnf = has_wn ? __bfloat1622float2(wn8_reg.p[k]) : make_float2(1.0f, 1.0f);
                    ss = fmaf(vf.x, vf.x, ss);
                    ss = fmaf(vf.y, vf.y, ss);
                    float v0 = vf.x * wnf.x;
                    float v1 = vf.y * wnf.y;
                    #pragma unroll
                    for (int q = 0; q < Q_VAL; ++q) {
                        float2 wqf = __bfloat1622float2(wq8_reg[q].p[k]);
                        rz[q] = fmaf(wqf.x, v0, rz[q]);
                        rz[q] = fmaf(wqf.y, v1, rz[q]);
                    }
                }
            }

            ss = warp_reduce_sum(ss);
            if (lane == 0) atomicAdd(&smem_ss[s], ss);
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                rz[q] = warp_reduce_sum(rz[q]);
                if (lane == 0) atomicAdd(&smem_rz[q * S + s], rz[q]);
            }
        }
        __syncthreads();

        /* Softmax in warp-per-query (lane < S <= 16, zero extra barriers) */
        if (warp < Q_VAL) {
            const bool valid_s = (lane < S);
            float rs = 0.0f;
            float z_log2 = -FLT_MAX;
            if (valid_s) {
                rs = rsqrtf(fmaf(smem_ss[lane], inv_D, eps));
                if (warp == 0 && rstd_out != nullptr) {
                    rstd_out[static_cast<size_t>(lane) * BT + t] = rs;
                }
                z_log2 = (scale * rs * smem_rz[warp * S + lane]) * kLog2e;
            }
            float m_log2 = warp_reduce_max(z_log2);
            float e = valid_s ? fast_exp2(z_log2 - m_log2) : 0.0f;
            float sum_e = warp_reduce_sum(e);
            if (valid_s) {
                float a = e / sum_e;
                smem_alpha[warp * S + lane] = a;
                if (alpha_out != nullptr) {
                    alpha_out[(static_cast<size_t>(warp) * BT + t) * S + lane] = a;
                }
            }
        }
        __syncthreads();

        /* Zero accumulators for next token while Pass 2 reads only v_smem & smem_alpha */
        for (int i = tid; i < n_acc; i += BLOCK_THREADS) {
            smem_ss[i] = 0.0f;
        }

        if (active) {
            float acc_out[Q_VAL][8];
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc_out[q][i] = 0.0f;
            }
            for (int s = 0; s < S; ++s) {
                uint4 raw_v = v_smem[static_cast<size_t>(s) * D8 + tid];
                BF16x8 v8;
                std::memcpy(&v8, &raw_v, sizeof(raw_v));
                float vf[8];
                unpack_bf16x8(v8, vf);
                #pragma unroll
                for (int q = 0; q < Q_VAL; ++q) {
                    float a = smem_alpha[q * S + s];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc_out[q][i] = fmaf(a, vf[i], acc_out[q][i]);
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                store_bf16x8(out + static_cast<size_t>(q) * stride_s + t_off, pack_bf16x8(acc_out[q]));
            }
        }
        __syncthreads();
    }
}

/* Vectorized 2-pass fallback for large D or huge S * D that exceeds opt-in smem */
template <int Q_VAL>
__global__ void k_bar_fwd_vec8_2pass(
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_norm,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ alpha_out,
    float* __restrict__ rstd_out,
    int S,
    int BT,
    int D8,
    float scale,
    float eps
) {
    __shared__ float smem_ss[kMaxS];
    __shared__ float smem_rz[kMaxQ * kMaxS];
    __shared__ float smem_alpha[kMaxQ * kMaxS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t stride_s = static_cast<size_t>(BT) * D;
    const float inv_D = 1.0f / static_cast<float>(D);

    const int n_acc = S + Q_VAL * S;
    for (int i = tid; i < S; i += blockDim.x) smem_ss[i] = 0.0f;
    for (int i = tid; i < Q_VAL * S; i += blockDim.x) smem_rz[i] = 0.0f;
    __syncthreads();
    (void)n_acc;

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t t_base = static_cast<size_t>(t) * D;

        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
            float rz[Q_VAL];
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) rz[q] = 0.0f;
            const __nv_bfloat16* vs = V + static_cast<size_t>(s) * stride_s + t_base;
            for (int col8 = tid; col8 < D8; col8 += blockDim.x) {
                int col = col8 << 3;
                float vf[8];
                unpack_bf16x8(load_bf16x8(vs + col), vf);
                if (w_norm != nullptr) {
                    float wnf[8];
                    unpack_bf16x8(load_bf16x8(w_norm + col), wnf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        ss = fmaf(vf[i], vf[i], ss);
                        vf[i] *= wnf[i];
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) ss = fmaf(vf[i], vf[i], ss);
                }
                #pragma unroll
                for (int q = 0; q < Q_VAL; ++q) {
                    float wqf[8];
                    unpack_bf16x8(load_bf16x8(w_q + static_cast<size_t>(q) * D + col), wqf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) rz[q] = fmaf(wqf[i], vf[i], rz[q]);
                }
            }
            ss = warp_reduce_sum(ss);
            if (lane == 0) atomicAdd(&smem_ss[s], ss);
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                rz[q] = warp_reduce_sum(rz[q]);
                if (lane == 0) atomicAdd(&smem_rz[q * S + s], rz[q]);
            }
        }
        __syncthreads();

        if (warp < Q_VAL) {
            const bool valid_s = (lane < S);
            float z_log2 = -FLT_MAX;
            if (valid_s) {
                float rs = rsqrtf(fmaf(smem_ss[lane], inv_D, eps));
                if (warp == 0 && rstd_out != nullptr) {
                    rstd_out[static_cast<size_t>(lane) * BT + t] = rs;
                }
                z_log2 = (scale * rs * smem_rz[warp * S + lane]) * kLog2e;
            }
            float m_log2 = warp_reduce_max(z_log2);
            float e = valid_s ? fast_exp2(z_log2 - m_log2) : 0.0f;
            float sum_e = warp_reduce_sum(e);
            if (valid_s) {
                float a = e / sum_e;
                smem_alpha[warp * S + lane] = a;
                if (alpha_out != nullptr) {
                    alpha_out[(static_cast<size_t>(warp) * BT + t) * S + lane] = a;
                }
            }
        }
        __syncthreads();

        for (int i = tid; i < S; i += blockDim.x) smem_ss[i] = 0.0f;
        for (int i = tid; i < Q_VAL * S; i += blockDim.x) smem_rz[i] = 0.0f;

        for (int col8 = tid; col8 < D8; col8 += blockDim.x) {
            int col = col8 << 3;
            float acc_out[Q_VAL][8];
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc_out[q][i] = 0.0f;
            }
            for (int s = 0; s < S; ++s) {
                float vf[8];
                unpack_bf16x8(load_bf16x8(V + static_cast<size_t>(s) * stride_s + t_base + col), vf);
                #pragma unroll
                for (int q = 0; q < Q_VAL; ++q) {
                    float a = smem_alpha[q * S + s];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc_out[q][i] = fmaf(a, vf[i], acc_out[q][i]);
                }
            }
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                store_bf16x8(out + static_cast<size_t>(q) * stride_s + t_base + col, pack_bf16x8(acc_out[q]));
            }
        }
        __syncthreads();
    }
}

/* Exact scalar fallback for odd D or unaligned pointers */
__global__ void k_bar_fwd_scalar(
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_norm,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ alpha_out,
    float* __restrict__ rstd_out,
    int S,
    int Q,
    int BT,
    int D,
    float scale,
    float eps
) {
    __shared__ float smem_ss[kMaxS];
    __shared__ float smem_rz[kMaxQ * kMaxS];
    __shared__ float smem_alpha[kMaxQ * kMaxS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t stride_s = static_cast<size_t>(BT) * static_cast<size_t>(D);
    const float inv_D = 1.0f / static_cast<float>(D);

    for (int i = tid; i < S; i += blockDim.x) smem_ss[i] = 0.0f;
    for (int i = tid; i < Q * S; i += blockDim.x) smem_rz[i] = 0.0f;
    __syncthreads();

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t t_base = static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
            float rz0 = 0.0f, rz1 = 0.0f, rz2 = 0.0f, rz3 = 0.0f;
            const __nv_bfloat16* vs = V + static_cast<size_t>(s) * stride_s + t_base;
            for (int d = tid; d < D; d += blockDim.x) {
                float vf = __bfloat162float(vs[d]);
                ss = fmaf(vf, vf, ss);
                float wn = (w_norm != nullptr) ? __bfloat162float(w_norm[d]) : 1.0f;
                float vwn = vf * wn;
                rz0 = fmaf(__bfloat162float(w_q[d]), vwn, rz0);
                if (Q > 1) rz1 = fmaf(__bfloat162float(w_q[static_cast<size_t>(D) + d]), vwn, rz1);
                if (Q > 2) rz2 = fmaf(__bfloat162float(w_q[static_cast<size_t>(2) * D + d]), vwn, rz2);
                if (Q > 3) rz3 = fmaf(__bfloat162float(w_q[static_cast<size_t>(3) * D + d]), vwn, rz3);
            }
            ss = warp_reduce_sum(ss);
            if (lane == 0) atomicAdd(&smem_ss[s], ss);
            rz0 = warp_reduce_sum(rz0);
            if (lane == 0) atomicAdd(&smem_rz[0 * S + s], rz0);
            if (Q > 1) { rz1 = warp_reduce_sum(rz1); if (lane == 0) atomicAdd(&smem_rz[1 * S + s], rz1); }
            if (Q > 2) { rz2 = warp_reduce_sum(rz2); if (lane == 0) atomicAdd(&smem_rz[2 * S + s], rz2); }
            if (Q > 3) { rz3 = warp_reduce_sum(rz3); if (lane == 0) atomicAdd(&smem_rz[3 * S + s], rz3); }
        }
        __syncthreads();

        if (warp < Q) {
            const bool valid_s = (lane < S);
            float z_log2 = -FLT_MAX;
            if (valid_s) {
                float rs = rsqrtf(fmaf(smem_ss[lane], inv_D, eps));
                if (warp == 0 && rstd_out != nullptr) {
                    rstd_out[static_cast<size_t>(lane) * BT + t] = rs;
                }
                z_log2 = (scale * rs * smem_rz[warp * S + lane]) * kLog2e;
            }
            float m_log2 = warp_reduce_max(z_log2);
            float e = valid_s ? fast_exp2(z_log2 - m_log2) : 0.0f;
            float sum_e = warp_reduce_sum(e);
            if (valid_s) {
                float a = e / sum_e;
                smem_alpha[warp * S + lane] = a;
                if (alpha_out != nullptr) {
                    alpha_out[(static_cast<size_t>(warp) * BT + t) * S + lane] = a;
                }
            }
        }
        __syncthreads();

        for (int i = tid; i < S; i += blockDim.x) smem_ss[i] = 0.0f;
        for (int i = tid; i < Q * S; i += blockDim.x) smem_rz[i] = 0.0f;

        for (int d = tid; d < D; d += blockDim.x) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int s = 0; s < S; ++s) {
                float vf = __bfloat162float(V[static_cast<size_t>(s) * stride_s + t_base + d]);
                a0 = fmaf(smem_alpha[0 * S + s], vf, a0);
                if (Q > 1) a1 = fmaf(smem_alpha[1 * S + s], vf, a1);
                if (Q > 2) a2 = fmaf(smem_alpha[2 * S + s], vf, a2);
                if (Q > 3) a3 = fmaf(smem_alpha[3 * S + s], vf, a3);
            }
            out[t_base + d] = __float2bfloat16_rn(a0);
            if (Q > 1) out[stride_s + t_base + d] = __float2bfloat16_rn(a1);
            if (Q > 2) out[static_cast<size_t>(2) * stride_s + t_base + d] = __float2bfloat16_rn(a2);
            if (Q > 3) out[static_cast<size_t>(3) * stride_s + t_base + d] = __float2bfloat16_rn(a3);
        }
        __syncthreads();
    }
}

/* Fast persistent 1-pass-over-V backward kernel:
 *   - Caches V[0..S-1, t, :] in dynamic smem (single HBM read of V per token).
 *   - Keeps dw_q_reg[Q_VAL][8] and dw_norm_reg[8] strictly in registers across rows,
 *     issuing exactly ONE coalesced atomicAdd per element per CTA at exit!
 */
template <int BLOCK_THREADS, int Q_VAL>
__global__ void k_bar_bwd_vpt1(
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_norm,
    const float* __restrict__ alpha_in,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dOut,
    __nv_bfloat16* __restrict__ dV,
    float* __restrict__ dw_q_f32,
    float* __restrict__ dw_norm_f32,
    int S,
    int BT,
    int D8,
    float scale,
    float eps,
    int accum_dv
) {
    extern __shared__ uint4 smem_raw[];
    /* Layout: v_smem[S*D8] uint4, then:
     *   smem_ss[S], smem_da[Q*S], smem_rz[Q*S], smem_gamma[S],
     *   smem_rstd[S], smem_alpha[Q*S], smem_c[Q*S]
     */
    uint4* v_smem     = smem_raw;
    float* smem_ss    = reinterpret_cast<float*>(v_smem + static_cast<size_t>(S) * D8);
    float* smem_da    = smem_ss + S;
    float* smem_rz    = smem_da + Q_VAL * S;
    float* smem_gamma = smem_rz + Q_VAL * S;
    float* smem_rstd  = smem_gamma + S;
    float* smem_alpha = smem_rstd + S;
    float* smem_c     = smem_alpha + Q_VAL * S;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool active = (tid < D8);
    const int col = tid << 3;
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t stride_s = static_cast<size_t>(BT) * D;
    const float inv_D = 1.0f / static_cast<float>(D);
    const bool has_wn = (w_norm != nullptr);
    const bool write_dwn = (has_wn && dw_norm_f32 != nullptr);

    BF16x8 wn8_reg = zero_bf16x8();
    float dw_norm_reg[8];
    float dw_q_reg[Q_VAL][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) dw_norm_reg[i] = 0.0f;
    #pragma unroll
    for (int q = 0; q < Q_VAL; ++q) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) dw_q_reg[q][i] = 0.0f;
    }
    if (active && has_wn) {
        wn8_reg = load_bf16x8(w_norm + col);
    }

    const int n_sdr = S + 2 * Q_VAL * S;
    for (int i = tid; i < n_sdr; i += BLOCK_THREADS) smem_ss[i] = 0.0f;
    if (tid < S) smem_gamma[tid] = 0.0f;
    __syncthreads();

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t t_off = static_cast<size_t>(t) * D + static_cast<size_t>(col);

        /* Pipeline ALL S global->shared 16B loads in flight simultaneously via cp.async */
        if (active) {
            for (int s = 0; s < S; ++s) {
                cp_async_16b(&v_smem[static_cast<size_t>(s) * D8 + tid],
                             V + static_cast<size_t>(s) * stride_s + t_off);
            }
        }
        cp_async_commit_and_wait();

        /* Pass 1: read v_smem (zero HBM wait!), accumulate ss, da, rz */
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
            float da[Q_VAL];
            float rz[Q_VAL];
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                da[q] = 0.0f;
                rz[q] = 0.0f;
            }
            if (active) {
                uint4 raw_v = v_smem[static_cast<size_t>(s) * D8 + tid];
                BF16x8 v8;
                std::memcpy(&v8, &raw_v, sizeof(raw_v));

                if (rstd_in == nullptr) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 vf = __bfloat1622float2(v8.p[k]);
                        ss = fmaf(vf.x, vf.x, ss);
                        ss = fmaf(vf.y, vf.y, ss);
                    }
                }
                #pragma unroll
                for (int q = 0; q < Q_VAL; ++q) {
                    BF16x8 g8 = load_bf16x8(dOut + static_cast<size_t>(q) * stride_s + t_off);
                    BF16x8 wq8 = load_bf16x8(w_q + static_cast<size_t>(q) * D + col);
                    float acc_da = 0.0f;
                    float acc_rz = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 vf  = __bfloat1622float2(v8.p[k]);
                        float2 gf  = __bfloat1622float2(g8.p[k]);
                        float2 wqf = __bfloat1622float2(wq8.p[k]);
                        float2 wnf = has_wn ? __bfloat1622float2(wn8_reg.p[k]) : make_float2(1.0f, 1.0f);
                        acc_da = fmaf(gf.x, vf.x, acc_da);
                        acc_da = fmaf(gf.y, vf.y, acc_da);
                        acc_rz = fmaf(wqf.x * wnf.x, vf.x, acc_rz);
                        acc_rz = fmaf(wqf.y * wnf.y, vf.y, acc_rz);
                    }
                    da[q] = acc_da;
                    rz[q] = acc_rz;
                }
            }
            if (rstd_in == nullptr) {
                ss = warp_reduce_sum(ss);
                if (lane == 0) atomicAdd(&smem_ss[s], ss);
            }
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                da[q] = warp_reduce_sum(da[q]);
                rz[q] = warp_reduce_sum(rz[q]);
                if (lane == 0) {
                    atomicAdd(&smem_da[q * S + s], da[q]);
                    atomicAdd(&smem_rz[q * S + s], rz[q]);
                }
            }
        }
        __syncthreads(); /* Barrier A */

        /* Small warp-per-query reduction over S <= 16 */
        if (warp < Q_VAL) {
            const bool valid_s = (lane < S);
            float rs = 0.0f;
            float z_qs = 0.0f;
            if (valid_s) {
                rs = (rstd_in != nullptr)
                    ? rstd_in[static_cast<size_t>(lane) * BT + t]
                    : rsqrtf(fmaf(smem_ss[lane], inv_D, eps));
                if (warp == 0) smem_rstd[lane] = rs;
                z_qs = scale * rs * smem_rz[warp * S + lane];
            }

            float a_qs = 0.0f;
            if (alpha_in != nullptr) {
                if (valid_s) {
                    a_qs = alpha_in[(static_cast<size_t>(warp) * BT + t) * S + lane];
                }
            } else {
                float z_log2 = valid_s ? (z_qs * kLog2e) : -FLT_MAX;
                float m_log2 = warp_reduce_max(z_log2);
                float e = valid_s ? fast_exp2(z_log2 - m_log2) : 0.0f;
                float sum_e = warp_reduce_sum(e);
                a_qs = valid_s ? (e / sum_e) : 0.0f;
            }

            float da_qs = valid_s ? smem_da[warp * S + lane] : 0.0f;
            float mu_q = warp_reduce_sum(a_qs * da_qs);
            if (valid_s) {
                float dz_qs = a_qs * (da_qs - mu_q);
                smem_alpha[warp * S + lane] = a_qs;
                smem_c[warp * S + lane] = scale * dz_qs;
                atomicAdd(&smem_gamma[lane], (dz_qs * z_qs) * inv_D);
            }
        }
        __syncthreads(); /* Barrier B */

        /* Safe to clear ss, da, rz now; gamma stays live through Pass 2 */
        for (int i = tid; i < n_sdr; i += BLOCK_THREADS) smem_ss[i] = 0.0f;

        /* Pass 2: compute dV, dw_q_reg, dw_norm_reg purely from v_smem & L1 (low register pressure) */
        if (active) {
            for (int s = 0; s < S; ++s) {
                uint4 raw_v = v_smem[static_cast<size_t>(s) * D8 + tid];
                BF16x8 v8;
                std::memcpy(&v8, &raw_v, sizeof(raw_v));
                float rs = smem_rstd[s];
                float gs = smem_gamma[s];

                float dv_dir[8];
                float dk[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dv_dir[i] = 0.0f;
                    dk[i]     = 0.0f;
                }
                #pragma unroll
                for (int q = 0; q < Q_VAL; ++q) {
                    float a = smem_alpha[q * S + s];
                    float c = smem_c[q * S + s];
                    BF16x8 g8  = load_bf16x8(dOut + static_cast<size_t>(q) * stride_s + t_off);
                    BF16x8 wq8 = load_bf16x8(w_q + static_cast<size_t>(q) * D + col);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int i0 = 2 * k;
                        int i1 = 2 * k + 1;
                        float2 vf  = __bfloat1622float2(v8.p[k]);
                        float2 gf  = __bfloat1622float2(g8.p[k]);
                        float2 wqf = __bfloat1622float2(wq8.p[k]);
                        float2 wnf = has_wn ? __bfloat1622float2(wn8_reg.p[k]) : make_float2(1.0f, 1.0f);
                        float vh0 = vf.x * rs;
                        float vh1 = vf.y * rs;
                        dv_dir[i0]      = fmaf(a, gf.x, dv_dir[i0]);
                        dv_dir[i1]      = fmaf(a, gf.y, dv_dir[i1]);
                        dk[i0]          = fmaf(c, wqf.x, dk[i0]);
                        dk[i1]          = fmaf(c, wqf.y, dk[i1]);
                        dw_q_reg[q][i0] = fmaf(c, vh0 * wnf.x, dw_q_reg[q][i0]);
                        dw_q_reg[q][i1] = fmaf(c, vh1 * wnf.y, dw_q_reg[q][i1]);
                    }
                }

                __nv_bfloat16* dv_ptr = dV + static_cast<size_t>(s) * stride_s + t_off;
                BF16x8 prev8 = accum_dv ? load_bf16x8(dv_ptr) : zero_bf16x8();
                BF16x8 out8;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int i0 = 2 * k;
                    int i1 = 2 * k + 1;
                    float2 vf  = __bfloat1622float2(v8.p[k]);
                    float2 wnf = has_wn ? __bfloat1622float2(wn8_reg.p[k]) : make_float2(1.0f, 1.0f);
                    float vh0 = vf.x * rs;
                    float vh1 = vf.y * rs;
                    if (write_dwn) {
                        dw_norm_reg[i0] = fmaf(dk[i0], vh0, dw_norm_reg[i0]);
                        dw_norm_reg[i1] = fmaf(dk[i1], vh1, dw_norm_reg[i1]);
                    }
                    float dv0 = dv_dir[i0] + rs * fmaf(-vh0, gs, dk[i0] * wnf.x);
                    float dv1 = dv_dir[i1] + rs * fmaf(-vh1, gs, dk[i1] * wnf.y);
                    if (accum_dv) {
                        float2 pf = __bfloat1622float2(prev8.p[k]);
                        dv0 += pf.x;
                        dv1 += pf.y;
                    }
                    out8.p[k] = __float22bfloat162_rn(make_float2(dv0, dv1));
                }
                store_bf16x8(dv_ptr, out8);
            }
        }
        __syncthreads(); /* Barrier C: all threads done reading v_smem & gamma */
        if (tid < S) smem_gamma[tid] = 0.0f;
    }

    /* Exactly ONE coalesced atomicAdd per element per CTA */
    if (active) {
        #pragma unroll
        for (int q = 0; q < Q_VAL; ++q) {
            float* dwq_ptr = dw_q_f32 + static_cast<size_t>(q) * D + col;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                atomicAdd(&dwq_ptr[i], dw_q_reg[q][i]);
            }
        }
        if (write_dwn) {
            float* dwn_ptr = dw_norm_f32 + col;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                atomicAdd(&dwn_ptr[i], dw_norm_reg[i]);
            }
        }
    }
}

/* Vectorized 2-pass backward fallback when S * D exceeds opt-in shared memory */
template <int Q_VAL>
__global__ void k_bar_bwd_vec8_2pass(
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_norm,
    const float* __restrict__ alpha_in,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dOut,
    __nv_bfloat16* __restrict__ dV,
    float* __restrict__ dw_q_f32,
    float* __restrict__ dw_norm_f32,
    int S,
    int BT,
    int D8,
    float scale,
    float eps,
    int accum_dv
) {
    __shared__ float smem_ss[kMaxS];
    __shared__ float smem_da[kMaxQ * kMaxS];
    __shared__ float smem_rz[kMaxQ * kMaxS];
    __shared__ float smem_gamma[kMaxS];
    __shared__ float smem_rstd[kMaxS];
    __shared__ float smem_alpha[kMaxQ * kMaxS];
    __shared__ float smem_c[kMaxQ * kMaxS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t D = static_cast<size_t>(D8) << 3;
    const size_t stride_s = static_cast<size_t>(BT) * D;
    const float inv_D = 1.0f / static_cast<float>(D);
    const bool has_wn = (w_norm != nullptr);
    const bool write_dwn = (has_wn && dw_norm_f32 != nullptr);

    for (int i = tid; i < S; i += blockDim.x) { smem_ss[i] = 0.0f; smem_gamma[i] = 0.0f; }
    for (int i = tid; i < Q_VAL * S; i += blockDim.x) { smem_da[i] = 0.0f; smem_rz[i] = 0.0f; }
    __syncthreads();

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t t_base = static_cast<size_t>(t) * D;
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
            float da[Q_VAL];
            float rz[Q_VAL];
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) { da[q] = 0.0f; rz[q] = 0.0f; }
            const __nv_bfloat16* vs = V + static_cast<size_t>(s) * stride_s + t_base;
            for (int col8 = tid; col8 < D8; col8 += blockDim.x) {
                int col = col8 << 3;
                float vf[8];
                unpack_bf16x8(load_bf16x8(vs + col), vf);
                float wn_f[8];
                if (has_wn) {
                    unpack_bf16x8(load_bf16x8(w_norm + col), wn_f);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) wn_f[i] = 1.0f;
                }
                if (rstd_in == nullptr) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) ss = fmaf(vf[i], vf[i], ss);
                }
                #pragma unroll
                for (int q = 0; q < Q_VAL; ++q) {
                    float gf[8], wqf[8];
                    unpack_bf16x8(load_bf16x8(dOut + static_cast<size_t>(q) * stride_s + t_base + col), gf);
                    unpack_bf16x8(load_bf16x8(w_q + static_cast<size_t>(q) * D + col), wqf);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        da[q] = fmaf(gf[i], vf[i], da[q]);
                        rz[q] = fmaf(wqf[i] * wn_f[i], vf[i], rz[q]);
                    }
                }
            }
            if (rstd_in == nullptr) {
                ss = warp_reduce_sum(ss);
                if (lane == 0) atomicAdd(&smem_ss[s], ss);
            }
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                da[q] = warp_reduce_sum(da[q]);
                rz[q] = warp_reduce_sum(rz[q]);
                if (lane == 0) {
                    atomicAdd(&smem_da[q * S + s], da[q]);
                    atomicAdd(&smem_rz[q * S + s], rz[q]);
                }
            }
        }
        __syncthreads();

        if (warp < Q_VAL) {
            const bool valid_s = (lane < S);
            float rs = 0.0f;
            float z_qs = 0.0f;
            if (valid_s) {
                rs = (rstd_in != nullptr)
                    ? rstd_in[static_cast<size_t>(lane) * BT + t]
                    : rsqrtf(fmaf(smem_ss[lane], inv_D, eps));
                if (warp == 0) smem_rstd[lane] = rs;
                z_qs = scale * rs * smem_rz[warp * S + lane];
            }
            float a_qs = 0.0f;
            if (alpha_in != nullptr) {
                if (valid_s) a_qs = alpha_in[(static_cast<size_t>(warp) * BT + t) * S + lane];
            } else {
                float z_log2 = valid_s ? (z_qs * kLog2e) : -FLT_MAX;
                float m_log2 = warp_reduce_max(z_log2);
                float e = valid_s ? fast_exp2(z_log2 - m_log2) : 0.0f;
                float sum_e = warp_reduce_sum(e);
                a_qs = valid_s ? (e / sum_e) : 0.0f;
            }
            float da_qs = valid_s ? smem_da[warp * S + lane] : 0.0f;
            float mu_q = warp_reduce_sum(a_qs * da_qs);
            if (valid_s) {
                float dz_qs = a_qs * (da_qs - mu_q);
                smem_alpha[warp * S + lane] = a_qs;
                smem_c[warp * S + lane] = scale * dz_qs;
                atomicAdd(&smem_gamma[lane], (dz_qs * z_qs) * inv_D);
            }
        }
        __syncthreads();

        for (int i = tid; i < S; i += blockDim.x) smem_ss[i] = 0.0f;
        for (int i = tid; i < Q_VAL * S; i += blockDim.x) { smem_da[i] = 0.0f; smem_rz[i] = 0.0f; }

        for (int col8 = tid; col8 < D8; col8 += blockDim.x) {
            int col = col8 << 3;
            float wn_f[8];
            if (has_wn) {
                unpack_bf16x8(load_bf16x8(w_norm + col), wn_f);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) wn_f[i] = 1.0f;
            }
            float dw_q_acc[Q_VAL][8];
            float dw_n_acc[8];
            float gf_buf[Q_VAL][8];
            float wq_buf[Q_VAL][8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) dw_n_acc[i] = 0.0f;
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                unpack_bf16x8(load_bf16x8(dOut + static_cast<size_t>(q) * stride_s + t_base + col), gf_buf[q]);
                unpack_bf16x8(load_bf16x8(w_q + static_cast<size_t>(q) * D + col), wq_buf[q]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) dw_q_acc[q][i] = 0.0f;
            }
            for (int s = 0; s < S; ++s) {
                float vf[8];
                unpack_bf16x8(load_bf16x8(V + static_cast<size_t>(s) * stride_s + t_base + col), vf);
                float rs = smem_rstd[s];
                float gs = smem_gamma[s];
                float dv_dir[8], dk[8], dv_out[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) { dv_dir[i] = 0.0f; dk[i] = 0.0f; }
                #pragma unroll
                for (int q = 0; q < Q_VAL; ++q) {
                    float a = smem_alpha[q * S + s];
                    float c = smem_c[q * S + s];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        float vhat = vf[i] * rs;
                        dv_dir[i]      = fmaf(a, gf_buf[q][i], dv_dir[i]);
                        dk[i]          = fmaf(c, wq_buf[q][i], dk[i]);
                        dw_q_acc[q][i] = fmaf(c, vhat * wn_f[i], dw_q_acc[q][i]);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float vhat = vf[i] * rs;
                    if (write_dwn) dw_n_acc[i] = fmaf(dk[i], vhat, dw_n_acc[i]);
                    dv_out[i] = dv_dir[i] + rs * fmaf(-vhat, gs, dk[i] * wn_f[i]);
                }
                __nv_bfloat16* dv_ptr = dV + static_cast<size_t>(s) * stride_s + t_base + col;
                if (accum_dv) {
                    float prev[8];
                    unpack_bf16x8(load_bf16x8(dv_ptr), prev);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dv_out[i] += prev[i];
                }
                store_bf16x8(dv_ptr, pack_bf16x8(dv_out));
            }
            #pragma unroll
            for (int q = 0; q < Q_VAL; ++q) {
                float* dwq_ptr = dw_q_f32 + static_cast<size_t>(q) * D + col;
                #pragma unroll
                for (int i = 0; i < 8; ++i) atomicAdd(&dwq_ptr[i], dw_q_acc[q][i]);
            }
            if (write_dwn) {
                float* dwn_ptr = dw_norm_f32 + col;
                #pragma unroll
                for (int i = 0; i < 8; ++i) atomicAdd(&dwn_ptr[i], dw_n_acc[i]);
            }
        }
        __syncthreads();
        if (tid < S) smem_gamma[tid] = 0.0f;
    }
}

/* Exact scalar backward fallback for odd D or unaligned pointers */
__global__ void k_bar_bwd_scalar(
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_norm,
    const float* __restrict__ alpha_in,
    const float* __restrict__ rstd_in,
    const __nv_bfloat16* __restrict__ dOut,
    __nv_bfloat16* __restrict__ dV,
    float* __restrict__ dw_q_f32,
    float* __restrict__ dw_norm_f32,
    int S,
    int Q,
    int BT,
    int D,
    float scale,
    float eps,
    int accum_dv
) {
    __shared__ float smem_ss[kMaxS];
    __shared__ float smem_da[kMaxQ * kMaxS];
    __shared__ float smem_rz[kMaxQ * kMaxS];
    __shared__ float smem_gamma[kMaxS];
    __shared__ float smem_rstd[kMaxS];
    __shared__ float smem_alpha[kMaxQ * kMaxS];
    __shared__ float smem_c[kMaxQ * kMaxS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t stride_s = static_cast<size_t>(BT) * static_cast<size_t>(D);
    const float inv_D = 1.0f / static_cast<float>(D);
    const bool has_wn = (w_norm != nullptr);
    const bool write_dwn = (has_wn && dw_norm_f32 != nullptr);

    for (int i = tid; i < S; i += blockDim.x) { smem_ss[i] = 0.0f; smem_gamma[i] = 0.0f; }
    for (int i = tid; i < Q * S; i += blockDim.x) { smem_da[i] = 0.0f; smem_rz[i] = 0.0f; }
    __syncthreads();

    for (int t = blockIdx.x; t < BT; t += gridDim.x) {
        const size_t t_base = static_cast<size_t>(t) * static_cast<size_t>(D);
        for (int s = 0; s < S; ++s) {
            float ss = 0.0f;
            float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
            float rz0 = 0.0f, rz1 = 0.0f, rz2 = 0.0f, rz3 = 0.0f;
            const __nv_bfloat16* vs = V + static_cast<size_t>(s) * stride_s + t_base;
            for (int d = tid; d < D; d += blockDim.x) {
                float vf = __bfloat162float(vs[d]);
                float wn = has_wn ? __bfloat162float(w_norm[d]) : 1.0f;
                float vwn = vf * wn;
                if (rstd_in == nullptr) ss = fmaf(vf, vf, ss);
                da0 = fmaf(__bfloat162float(dOut[t_base + d]), vf, da0);
                rz0 = fmaf(__bfloat162float(w_q[d]), vwn, rz0);
                if (Q > 1) {
                    da1 = fmaf(__bfloat162float(dOut[stride_s + t_base + d]), vf, da1);
                    rz1 = fmaf(__bfloat162float(w_q[static_cast<size_t>(D) + d]), vwn, rz1);
                }
                if (Q > 2) {
                    da2 = fmaf(__bfloat162float(dOut[static_cast<size_t>(2) * stride_s + t_base + d]), vf, da2);
                    rz2 = fmaf(__bfloat162float(w_q[static_cast<size_t>(2) * D + d]), vwn, rz2);
                }
                if (Q > 3) {
                    da3 = fmaf(__bfloat162float(dOut[static_cast<size_t>(3) * stride_s + t_base + d]), vf, da3);
                    rz3 = fmaf(__bfloat162float(w_q[static_cast<size_t>(3) * D + d]), vwn, rz3);
                }
            }
            if (rstd_in == nullptr) {
                ss = warp_reduce_sum(ss);
                if (lane == 0) atomicAdd(&smem_ss[s], ss);
            }
            da0 = warp_reduce_sum(da0); rz0 = warp_reduce_sum(rz0);
            if (lane == 0) { atomicAdd(&smem_da[0 * S + s], da0); atomicAdd(&smem_rz[0 * S + s], rz0); }
            if (Q > 1) {
                da1 = warp_reduce_sum(da1); rz1 = warp_reduce_sum(rz1);
                if (lane == 0) { atomicAdd(&smem_da[1 * S + s], da1); atomicAdd(&smem_rz[1 * S + s], rz1); }
            }
            if (Q > 2) {
                da2 = warp_reduce_sum(da2); rz2 = warp_reduce_sum(rz2);
                if (lane == 0) { atomicAdd(&smem_da[2 * S + s], da2); atomicAdd(&smem_rz[2 * S + s], rz2); }
            }
            if (Q > 3) {
                da3 = warp_reduce_sum(da3); rz3 = warp_reduce_sum(rz3);
                if (lane == 0) { atomicAdd(&smem_da[3 * S + s], da3); atomicAdd(&smem_rz[3 * S + s], rz3); }
            }
        }
        __syncthreads();

        if (warp < Q) {
            const bool valid_s = (lane < S);
            float rs = 0.0f;
            float z_qs = 0.0f;
            if (valid_s) {
                rs = (rstd_in != nullptr)
                    ? rstd_in[static_cast<size_t>(lane) * BT + t]
                    : rsqrtf(fmaf(smem_ss[lane], inv_D, eps));
                if (warp == 0) smem_rstd[lane] = rs;
                z_qs = scale * rs * smem_rz[warp * S + lane];
            }
            float a_qs = 0.0f;
            if (alpha_in != nullptr) {
                if (valid_s) a_qs = alpha_in[(static_cast<size_t>(warp) * BT + t) * S + lane];
            } else {
                float z_log2 = valid_s ? (z_qs * kLog2e) : -FLT_MAX;
                float m_log2 = warp_reduce_max(z_log2);
                float e = valid_s ? fast_exp2(z_log2 - m_log2) : 0.0f;
                float sum_e = warp_reduce_sum(e);
                a_qs = valid_s ? (e / sum_e) : 0.0f;
            }
            float da_qs = valid_s ? smem_da[warp * S + lane] : 0.0f;
            float mu_q = warp_reduce_sum(a_qs * da_qs);
            if (valid_s) {
                float dz_qs = a_qs * (da_qs - mu_q);
                smem_alpha[warp * S + lane] = a_qs;
                smem_c[warp * S + lane] = scale * dz_qs;
                atomicAdd(&smem_gamma[lane], (dz_qs * z_qs) * inv_D);
            }
        }
        __syncthreads();

        for (int i = tid; i < S; i += blockDim.x) smem_ss[i] = 0.0f;
        for (int i = tid; i < Q * S; i += blockDim.x) { smem_da[i] = 0.0f; smem_rz[i] = 0.0f; }

        for (int d = tid; d < D; d += blockDim.x) {
            float wn = has_wn ? __bfloat162float(w_norm[d]) : 1.0f;
            float dw_n = 0.0f;
            float dwq0 = 0.0f, dwq1 = 0.0f, dwq2 = 0.0f, dwq3 = 0.0f;
            for (int s = 0; s < S; ++s) {
                float vf = __bfloat162float(V[static_cast<size_t>(s) * stride_s + t_base + d]);
                float rs = smem_rstd[s];
                float gs = smem_gamma[s];
                float vhat = vf * rs;
                float k_f = vhat * wn;
                float dv_dir = 0.0f;
                float dk = 0.0f;
                {
                    float c0 = smem_c[0 * S + s];
                    dv_dir = fmaf(smem_alpha[0 * S + s], __bfloat162float(dOut[t_base + d]), dv_dir);
                    dk     = fmaf(c0, __bfloat162float(w_q[d]), dk);
                    dwq0   = fmaf(c0, k_f, dwq0);
                }
                if (Q > 1) {
                    float c1 = smem_c[1 * S + s];
                    dv_dir = fmaf(smem_alpha[1 * S + s], __bfloat162float(dOut[stride_s + t_base + d]), dv_dir);
                    dk     = fmaf(c1, __bfloat162float(w_q[static_cast<size_t>(D) + d]), dk);
                    dwq1   = fmaf(c1, k_f, dwq1);
                }
                if (Q > 2) {
                    float c2 = smem_c[2 * S + s];
                    dv_dir = fmaf(smem_alpha[2 * S + s], __bfloat162float(dOut[static_cast<size_t>(2) * stride_s + t_base + d]), dv_dir);
                    dk     = fmaf(c2, __bfloat162float(w_q[static_cast<size_t>(2) * D + d]), dk);
                    dwq2   = fmaf(c2, k_f, dwq2);
                }
                if (Q > 3) {
                    float c3 = smem_c[3 * S + s];
                    dv_dir = fmaf(smem_alpha[3 * S + s], __bfloat162float(dOut[static_cast<size_t>(3) * stride_s + t_base + d]), dv_dir);
                    dk     = fmaf(c3, __bfloat162float(w_q[static_cast<size_t>(3) * D + d]), dk);
                    dwq3   = fmaf(c3, k_f, dwq3);
                }
                if (write_dwn) dw_n = fmaf(dk, vhat, dw_n);
                float dv_val = dv_dir + rs * fmaf(-vhat, gs, dk * wn);
                __nv_bfloat16* dv_ptr = dV + static_cast<size_t>(s) * stride_s + t_base + d;
                if (accum_dv) dv_val += __bfloat162float(*dv_ptr);
                *dv_ptr = __float2bfloat16_rn(dv_val);
            }
            atomicAdd(&dw_q_f32[d], dwq0);
            if (Q > 1) atomicAdd(&dw_q_f32[static_cast<size_t>(D) + d], dwq1);
            if (Q > 2) atomicAdd(&dw_q_f32[static_cast<size_t>(2) * D + d], dwq2);
            if (Q > 3) atomicAdd(&dw_q_f32[static_cast<size_t>(3) * D + d], dwq3);
            if (write_dwn) atomicAdd(&dw_norm_f32[d], dw_n);
        }
        __syncthreads();
        if (tid < S) smem_gamma[tid] = 0.0f;
    }
}

/* ===========================================================================
 * 2. Zero-Padding Fused 4-Tap Causal Depthwise ShortConv4
 * =========================================================================== */

/* Vectorized uint4 (8 x BF16) register-buffered forward along T.
 * Each thread owns 8 contiguous channels; loads X from HBM ONCE per T tile.
 */
template <int BLOCK_C>
__global__ void k_shortconv4_fwd_vec8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int B,
    int T,
    int C8,
    int t_tile,
    int n_t_tiles,
    float inv_scale,
    int add_residual
) {
    const int c8 = blockIdx.x * BLOCK_C + threadIdx.x;
    if (c8 >= C8) return;
    const int bt_idx = blockIdx.y;
    const int b = bt_idx / n_t_tiles;
    if (b >= B) return;
    const int t_blk = bt_idx - b * n_t_tiles;
    const int t_start = t_blk * t_tile;
    const int t_end = (t_start + t_tile < T) ? (t_start + t_tile) : T;

    const int c0 = c8 << 3;
    const size_t C = static_cast<size_t>(C8) << 3;
    const size_t b_off = static_cast<size_t>(b) * static_cast<size_t>(T) * C + static_cast<size_t>(c0);

    /* Load W[c0..c0+7, 0..3] (8 channels x 4 lags = 32 BF16 = 4 uint4 loads) */
    float w0[8], w1[8], w2[8], w3[8];
    const __nv_bfloat16* w_ptr = W + static_cast<size_t>(c0) * 4u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float wf[8];
        unpack_bf16x8(load_bf16x8(w_ptr + p * 8), wf);
        int ch0 = p * 2;
        int ch1 = p * 2 + 1;
        w0[ch0] = (wf[0] + (add_residual ? 1.0f : 0.0f)) * inv_scale;
        w1[ch0] = wf[1] * inv_scale;
        w2[ch0] = wf[2] * inv_scale;
        w3[ch0] = wf[3] * inv_scale;
        w0[ch1] = (wf[4] + (add_residual ? 1.0f : 0.0f)) * inv_scale;
        w1[ch1] = wf[5] * inv_scale;
        w2[ch1] = wf[6] * inv_scale;
        w3[ch1] = wf[7] * inv_scale;
    }

    float bf[8];
    if (bias != nullptr) {
        unpack_bf16x8(load_bf16x8(bias + c0), bf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) bf[i] *= inv_scale;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) bf[i] = 0.0f;
    }

    /* Register halo buffers: x_p1 = X[t-1], x_p2 = X[t-2], x_p3 = X[t-3] */
    BF16x8 x_p1 = (t_start >= 1) ? load_bf16x8(X + b_off + static_cast<size_t>(t_start - 1) * C) : zero_bf16x8();
    BF16x8 x_p2 = (t_start >= 2) ? load_bf16x8(X + b_off + static_cast<size_t>(t_start - 2) * C) : zero_bf16x8();
    BF16x8 x_p3 = (t_start >= 3) ? load_bf16x8(X + b_off + static_cast<size_t>(t_start - 3) * C) : zero_bf16x8();

    for (int t = t_start; t < t_end; ++t) {
        size_t off = b_off + static_cast<size_t>(t) * C;
        BF16x8 x_cur = load_bf16x8(X + off);
        float f0[8], f1[8], f2[8], f3[8], yf[8];
        unpack_bf16x8(x_cur, f0);
        unpack_bf16x8(x_p1,  f1);
        unpack_bf16x8(x_p2,  f2);
        unpack_bf16x8(x_p3,  f3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float acc = fmaf(w0[i], f0[i], bf[i]);
            acc = fmaf(w1[i], f1[i], acc);
            acc = fmaf(w2[i], f2[i], acc);
            acc = fmaf(w3[i], f3[i], acc);
            yf[i] = acc;
        }
        store_bf16x8(Y + off, pack_bf16x8(yf));
        x_p3 = x_p2;
        x_p2 = x_p1;
        x_p1 = x_cur;
    }
}

/* Exact scalar fallback for ShortConv4 forward (odd C or unaligned pointers) */
__global__ void k_shortconv4_fwd_scalar(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Y,
    int B,
    int T,
    int C,
    int t_tile,
    int n_t_tiles,
    float inv_scale,
    int add_residual
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int bt_idx = blockIdx.y;
    const int b = bt_idx / n_t_tiles;
    if (b >= B) return;
    const int t_start = (bt_idx - b * n_t_tiles) * t_tile;
    const int t_end = (t_start + t_tile < T) ? (t_start + t_tile) : T;

    const size_t Cs = static_cast<size_t>(C);
    const size_t b_off = static_cast<size_t>(b) * static_cast<size_t>(T) * Cs + static_cast<size_t>(c);
    const __nv_bfloat16* wp = W + static_cast<size_t>(c) * 4u;
    const float w0 = (__bfloat162float(wp[0]) + (add_residual ? 1.0f : 0.0f)) * inv_scale;
    const float w1 = __bfloat162float(wp[1]) * inv_scale;
    const float w2 = __bfloat162float(wp[2]) * inv_scale;
    const float w3 = __bfloat162float(wp[3]) * inv_scale;
    const float bval = (bias != nullptr) ? (__bfloat162float(bias[c]) * inv_scale) : 0.0f;

    float x_p1 = (t_start >= 1) ? __bfloat162float(X[b_off + static_cast<size_t>(t_start - 1) * Cs]) : 0.0f;
    float x_p2 = (t_start >= 2) ? __bfloat162float(X[b_off + static_cast<size_t>(t_start - 2) * Cs]) : 0.0f;
    float x_p3 = (t_start >= 3) ? __bfloat162float(X[b_off + static_cast<size_t>(t_start - 3) * Cs]) : 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        size_t off = b_off + static_cast<size_t>(t) * Cs;
        float x0 = __bfloat162float(X[off]);
        float y = fmaf(w3, x_p3, fmaf(w2, x_p2, fmaf(w1, x_p1, fmaf(w0, x0, bval))));
        Y[off] = __float2bfloat16_rn(y);
        x_p3 = x_p2;
        x_p2 = x_p1;
        x_p1 = x0;
    }
}

/* Single-pass register-buffered backward along T for ShortConv4.
 * Reads X and dY ONCE from HBM per T tile, writes dX directly, accumulates
 * dW[c, 0..3] and optional dbias[c] in registers, 1 atomicAdd per channel/tile.
 */
template <int BLOCK_C>
__global__ void k_shortconv4_bwd_vec8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ dY,
    __nv_bfloat16* __restrict__ dX,
    float* __restrict__ dW_f32,
    float* __restrict__ dbias_f32,
    int B,
    int T,
    int C8,
    int t_tile,
    int n_t_tiles,
    float inv_scale,
    int add_residual
) {
    const int c8 = blockIdx.x * BLOCK_C + threadIdx.x;
    if (c8 >= C8) return;
    const int bt_idx = blockIdx.y;
    const int b = bt_idx / n_t_tiles;
    if (b >= B) return;
    const int t_start = (bt_idx - b * n_t_tiles) * t_tile;
    const int t_end = (t_start + t_tile < T) ? (t_start + t_tile) : T;

    const int c0 = c8 << 3;
    const size_t C = static_cast<size_t>(C8) << 3;
    const size_t b_off = static_cast<size_t>(b) * static_cast<size_t>(T) * C + static_cast<size_t>(c0);

    /* Keep W packed in 4 BF16x8 registers (saves 16 regs vs unpacked FP32) */
    const __nv_bfloat16* w_ptr = W + static_cast<size_t>(c0) * 4u;
    BF16x8 w_raw0 = load_bf16x8(w_ptr + 0);
    BF16x8 w_raw1 = load_bf16x8(w_ptr + 8);
    BF16x8 w_raw2 = load_bf16x8(w_ptr + 16);
    BF16x8 w_raw3 = load_bf16x8(w_ptr + 24);

    float dw0[8], dw1[8], dw2[8], dw3[8], db[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dw0[i] = 0.0f;
        dw1[i] = 0.0f;
        dw2[i] = 0.0f;
        dw3[i] = 0.0f;
        db[i]  = 0.0f;
    }

    BF16x8 x_p1 = (t_start >= 1) ? load_bf16x8(X + b_off + static_cast<size_t>(t_start - 1) * C) : zero_bf16x8();
    BF16x8 x_p2 = (t_start >= 2) ? load_bf16x8(X + b_off + static_cast<size_t>(t_start - 2) * C) : zero_bf16x8();
    BF16x8 x_p3 = (t_start >= 3) ? load_bf16x8(X + b_off + static_cast<size_t>(t_start - 3) * C) : zero_bf16x8();

    BF16x8 g_p1 = zero_bf16x8();
    BF16x8 g_p2 = zero_bf16x8();
    BF16x8 g_p3 = zero_bf16x8();

    const int t_loop_end = t_end + 3;
    const bool has_db = (dbias_f32 != nullptr);

    for (int t = t_start; t < t_loop_end; ++t) {
        BF16x8 g_cur = (t < T) ? load_bf16x8(dY + b_off + static_cast<size_t>(t) * C) : zero_bf16x8();

        if (t < t_end) {
            BF16x8 x_cur = load_bf16x8(X + b_off + static_cast<size_t>(t) * C);
            float gf[8], x0f[8], x1f[8], x2f[8], x3f[8];
            unpack_bf16x8(g_cur, gf);
            unpack_bf16x8(x_cur, x0f);
            unpack_bf16x8(x_p1,  x1f);
            unpack_bf16x8(x_p2,  x2f);
            unpack_bf16x8(x_p3,  x3f);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (has_db) db[i] += gf[i];
                dw0[i] = fmaf(gf[i], x0f[i], dw0[i]);
                dw1[i] = fmaf(gf[i], x1f[i], dw1[i]);
                dw2[i] = fmaf(gf[i], x2f[i], dw2[i]);
                dw3[i] = fmaf(gf[i], x3f[i], dw3[i]);
            }
            x_p3 = x_p2;
            x_p2 = x_p1;
            x_p1 = x_cur;
        }

        const int u = t - 3;
        if (u >= t_start) {
            float gp3[8], gp2[8], gp1[8], gc[8], dxf[8];
            unpack_bf16x8(g_p3,  gp3);
            unpack_bf16x8(g_p2,  gp2);
            unpack_bf16x8(g_p1,  gp1);
            unpack_bf16x8(g_cur, gc);

            const BF16x8 wr[4] = {w_raw0, w_raw1, w_raw2, w_raw3};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float wf[8];
                unpack_bf16x8(wr[p], wf);
                int ch0 = p * 2;
                int ch1 = p * 2 + 1;
                float w00 = wf[0] + (add_residual ? 1.0f : 0.0f);
                float w10 = wf[4] + (add_residual ? 1.0f : 0.0f);
                float a0 = fmaf(w00, gp3[ch0], fmaf(wf[1], gp2[ch0], fmaf(wf[2], gp1[ch0], wf[3] * gc[ch0])));
                float a1 = fmaf(w10, gp3[ch1], fmaf(wf[5], gp2[ch1], fmaf(wf[6], gp1[ch1], wf[7] * gc[ch1])));
                dxf[ch0] = a0 * inv_scale;
                dxf[ch1] = a1 * inv_scale;
            }
            store_bf16x8(dX + b_off + static_cast<size_t>(u) * C, pack_bf16x8(dxf));
        }

        g_p3 = g_p2;
        g_p2 = g_p1;
        g_p1 = g_cur;
    }

    float* dw_ptr = dW_f32 + static_cast<size_t>(c0) * 4u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        atomicAdd(&dw_ptr[i * 4 + 0], dw0[i] * inv_scale);
        atomicAdd(&dw_ptr[i * 4 + 1], dw1[i] * inv_scale);
        atomicAdd(&dw_ptr[i * 4 + 2], dw2[i] * inv_scale);
        atomicAdd(&dw_ptr[i * 4 + 3], dw3[i] * inv_scale);
    }
    if (has_db) {
        float* db_ptr = dbias_f32 + c0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            atomicAdd(&db_ptr[i], db[i] * inv_scale);
        }
    }
}

/* Exact scalar fallback for ShortConv4 backward (odd C or unaligned pointers) */
__global__ void k_shortconv4_bwd_scalar(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ dY,
    __nv_bfloat16* __restrict__ dX,
    float* __restrict__ dW_f32,
    float* __restrict__ dbias_f32,
    int B,
    int T,
    int C,
    int t_tile,
    int n_t_tiles,
    float inv_scale,
    int add_residual
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int bt_idx = blockIdx.y;
    const int b = bt_idx / n_t_tiles;
    if (b >= B) return;
    const int t_start = (bt_idx - b * n_t_tiles) * t_tile;
    const int t_end = (t_start + t_tile < T) ? (t_start + t_tile) : T;

    const size_t Cs = static_cast<size_t>(C);
    const size_t b_off = static_cast<size_t>(b) * static_cast<size_t>(T) * Cs + static_cast<size_t>(c);
    const __nv_bfloat16* wp = W + static_cast<size_t>(c) * 4u;
    const float w0 = (__bfloat162float(wp[0]) + (add_residual ? 1.0f : 0.0f)) * inv_scale;
    const float w1 = __bfloat162float(wp[1]) * inv_scale;
    const float w2 = __bfloat162float(wp[2]) * inv_scale;
    const float w3 = __bfloat162float(wp[3]) * inv_scale;

    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f, db = 0.0f;
    float x_p1 = (t_start >= 1) ? __bfloat162float(X[b_off + static_cast<size_t>(t_start - 1) * Cs]) : 0.0f;
    float x_p2 = (t_start >= 2) ? __bfloat162float(X[b_off + static_cast<size_t>(t_start - 2) * Cs]) : 0.0f;
    float x_p3 = (t_start >= 3) ? __bfloat162float(X[b_off + static_cast<size_t>(t_start - 3) * Cs]) : 0.0f;
    float g_p1 = 0.0f, g_p2 = 0.0f, g_p3 = 0.0f;

    const int t_loop_end = t_end + 3;
    const bool has_db = (dbias_f32 != nullptr);

    for (int t = t_start; t < t_loop_end; ++t) {
        float g_cur = (t < T) ? __bfloat162float(dY[b_off + static_cast<size_t>(t) * Cs]) : 0.0f;
        if (t < t_end) {
            float x0 = __bfloat162float(X[b_off + static_cast<size_t>(t) * Cs]);
            if (has_db) db += g_cur;
            dw0 = fmaf(g_cur, x0, dw0);
            dw1 = fmaf(g_cur, x_p1, dw1);
            dw2 = fmaf(g_cur, x_p2, dw2);
            dw3 = fmaf(g_cur, x_p3, dw3);
            x_p3 = x_p2;
            x_p2 = x_p1;
            x_p1 = x0;
        }
        int u = t - 3;
        if (u >= t_start) {
            float dx = fmaf(w3, g_cur, fmaf(w2, g_p1, fmaf(w1, g_p2, w0 * g_p3)));
            dX[b_off + static_cast<size_t>(u) * Cs] = __float2bfloat16_rn(dx);
        }
        g_p3 = g_p2;
        g_p2 = g_p1;
        g_p1 = g_cur;
    }

    float* dw_ptr = dW_f32 + static_cast<size_t>(c) * 4u;
    atomicAdd(&dw_ptr[0], dw0 * inv_scale);
    atomicAdd(&dw_ptr[1], dw1 * inv_scale);
    atomicAdd(&dw_ptr[2], dw2 * inv_scale);
    atomicAdd(&dw_ptr[3], dw3 * inv_scale);
    if (has_db) atomicAdd(&dbias_f32[c], db * inv_scale);
}

/* ===========================================================================
 * 3. Multi-Order Deterministic Hash Engram Injection + Context-Gated Residual
 * =========================================================================== */

/* 1-pass register-cached vectorized Engram Forward (D8 <= BLOCK_THREADS) */
template <int BLOCK_THREADS, bool POW2_BUCKETS>
__global__ void k_engram_fwd_vpt1(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ Table,
    const float* __restrict__ gate_scale_dev,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ gate_out,
    size_t BT_total,
    FastDivU32 T_div,
    uint32_t T_u32,
    int D8,
    uint32_t n_buckets,
    float alpha_scale,
    float eps,
    int use_fast_div
) {
    __shared__ float smem_h2[kMaxWarps];
    __shared__ float smem_e2[kMaxWarps];
    __shared__ float smem_he[kMaxWarps];
    __shared__ float smem_g;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int n_warps = BLOCK_THREADS >> 5;
    const bool active = (tid < D8);
    const int col = tid << 3;
    const size_t D = static_cast<size_t>(D8) << 3;
    const float inv_D = 1.0f / static_cast<float>(D);
    const float g_scale = (gate_scale_dev != nullptr) ? (*gate_scale_dev) : 1.0f;

    for (size_t row = blockIdx.x; row < BT_total; row += gridDim.x) {
        int t;
        if (use_fast_div) {
            uint32_t q, r;
            fast_divmod_u32(static_cast<uint32_t>(row), T_div, q, r);
            t = static_cast<int>(r);
        } else {
            t = static_cast<int>(row % static_cast<size_t>(T_u32));
        }
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes<POW2_BUCKETS>(tok_ids, row, t, n_buckets, h_bi, h_tri, h_skip);

        float hf[8], ef[8];
        float sh2 = 0.0f, se2 = 0.0f, she = 0.0f;
        if (active) {
            size_t row_off = row * D + static_cast<size_t>(col);
            unpack_bf16x8(load_bf16x8(H + row_off), hf);
            float t0[8], t1[8], t2[8];
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_bi)   * D + col), t0);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_tri)  * D + col), t1);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_skip) * D + col), t2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = (t0[i] + t1[i] + t2[i]) * kOneThird;
                ef[i] = e;
                sh2 = fmaf(hf[i], hf[i], sh2);
                se2 = fmaf(e, e, se2);
                she = fmaf(hf[i], e, she);
            }
        }

        sh2 = warp_reduce_sum(sh2);
        se2 = warp_reduce_sum(se2);
        she = warp_reduce_sum(she);
        if (lane == 0) {
            smem_h2[warp] = sh2;
            smem_e2[warp] = se2;
            smem_he[warp] = she;
        }
        __syncthreads();

        if (warp == 0) {
            float bh2 = (lane < n_warps) ? smem_h2[lane] : 0.0f;
            float be2 = (lane < n_warps) ? smem_e2[lane] : 0.0f;
            float bhe = (lane < n_warps) ? smem_he[lane] : 0.0f;
            bh2 = warp_reduce_sum(bh2);
            be2 = warp_reduce_sum(be2);
            bhe = warp_reduce_sum(bhe);
            if (lane == 0) {
                float rh = rsqrtf(fmaf(bh2, inv_D, eps));
                float re = rsqrtf(fmaf(be2, inv_D, eps));
                float p = (rh * re) * bhe;
                float g = fast_sigmoid(alpha_scale * p);
                smem_g = g;
                if (gate_out != nullptr) gate_out[row] = g;
            }
        }
        __syncthreads();

        if (active) {
            float coeff = g_scale * smem_g;
            float of[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                of[i] = fmaf(coeff, ef[i], hf[i]);
            }
            store_bf16x8(Out + row * D + static_cast<size_t>(col), pack_bf16x8(of));
        }
        __syncthreads();
    }
}

/* Vectorized 2-pass Engram Forward fallback for D > 4096 */
template <bool POW2_BUCKETS>
__global__ void k_engram_fwd_vec8_2pass(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ Table,
    const float* __restrict__ gate_scale_dev,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ gate_out,
    size_t BT_total,
    FastDivU32 T_div,
    uint32_t T_u32,
    int D8,
    uint32_t n_buckets,
    float alpha_scale,
    float eps,
    int use_fast_div
) {
    __shared__ float smem_h2[kMaxWarps];
    __shared__ float smem_e2[kMaxWarps];
    __shared__ float smem_he[kMaxWarps];
    __shared__ float smem_g;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const size_t D = static_cast<size_t>(D8) << 3;
    const float inv_D = 1.0f / static_cast<float>(D);
    const float g_scale = (gate_scale_dev != nullptr) ? (*gate_scale_dev) : 1.0f;

    for (size_t row = blockIdx.x; row < BT_total; row += gridDim.x) {
        int t;
        if (use_fast_div) {
            uint32_t q, r;
            fast_divmod_u32(static_cast<uint32_t>(row), T_div, q, r);
            t = static_cast<int>(r);
        } else {
            t = static_cast<int>(row % static_cast<size_t>(T_u32));
        }
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes<POW2_BUCKETS>(tok_ids, row, t, n_buckets, h_bi, h_tri, h_skip);

        float sh2 = 0.0f, se2 = 0.0f, she = 0.0f;
        for (int col8 = tid; col8 < D8; col8 += blockDim.x) {
            int col = col8 << 3;
            float hf[8], t0[8], t1[8], t2[8];
            unpack_bf16x8(load_bf16x8(H + row * D + col), hf);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_bi)   * D + col), t0);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_tri)  * D + col), t1);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_skip) * D + col), t2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = (t0[i] + t1[i] + t2[i]) * kOneThird;
                sh2 = fmaf(hf[i], hf[i], sh2);
                se2 = fmaf(e, e, se2);
                she = fmaf(hf[i], e, she);
            }
        }
        sh2 = warp_reduce_sum(sh2);
        se2 = warp_reduce_sum(se2);
        she = warp_reduce_sum(she);
        if (lane == 0) {
            smem_h2[warp] = sh2;
            smem_e2[warp] = se2;
            smem_he[warp] = she;
        }
        __syncthreads();
        if (warp == 0) {
            float bh2 = (lane < n_warps) ? smem_h2[lane] : 0.0f;
            float be2 = (lane < n_warps) ? smem_e2[lane] : 0.0f;
            float bhe = (lane < n_warps) ? smem_he[lane] : 0.0f;
            bh2 = warp_reduce_sum(bh2);
            be2 = warp_reduce_sum(be2);
            bhe = warp_reduce_sum(bhe);
            if (lane == 0) {
                float rh = rsqrtf(fmaf(bh2, inv_D, eps));
                float re = rsqrtf(fmaf(be2, inv_D, eps));
                float g = fast_sigmoid(alpha_scale * (rh * re) * bhe);
                smem_g = g;
                if (gate_out != nullptr) gate_out[row] = g;
            }
        }
        __syncthreads();
        float coeff = g_scale * smem_g;
        for (int col8 = tid; col8 < D8; col8 += blockDim.x) {
            int col = col8 << 3;
            float hf[8], t0[8], t1[8], t2[8], of[8];
            unpack_bf16x8(load_bf16x8(H + row * D + col), hf);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_bi)   * D + col), t0);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_tri)  * D + col), t1);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_skip) * D + col), t2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = (t0[i] + t1[i] + t2[i]) * kOneThird;
                of[i] = fmaf(coeff, e, hf[i]);
            }
            store_bf16x8(Out + row * D + col, pack_bf16x8(of));
        }
        __syncthreads();
    }
}

/* Exact scalar Engram Forward fallback (odd D or unaligned pointers) */
template <bool POW2_BUCKETS>
__global__ void k_engram_fwd_scalar(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ Table,
    const float* __restrict__ gate_scale_dev,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ gate_out,
    size_t BT_total,
    uint32_t T_u32,
    int D,
    uint32_t n_buckets,
    float alpha_scale,
    float eps
) {
    __shared__ float smem_h2[kMaxWarps];
    __shared__ float smem_e2[kMaxWarps];
    __shared__ float smem_he[kMaxWarps];
    __shared__ float smem_g;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const size_t Ds = static_cast<size_t>(D);
    const float inv_D = 1.0f / static_cast<float>(D);
    const float g_scale = (gate_scale_dev != nullptr) ? (*gate_scale_dev) : 1.0f;

    for (size_t row = blockIdx.x; row < BT_total; row += gridDim.x) {
        int t = static_cast<int>(row % static_cast<size_t>(T_u32));
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes<POW2_BUCKETS>(tok_ids, row, t, n_buckets, h_bi, h_tri, h_skip);

        float sh2 = 0.0f, se2 = 0.0f, she = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            float h = __bfloat162float(H[row * Ds + d]);
            float e = (__bfloat162float(Table[static_cast<size_t>(h_bi)   * Ds + d]) +
                       __bfloat162float(Table[static_cast<size_t>(h_tri)  * Ds + d]) +
                       __bfloat162float(Table[static_cast<size_t>(h_skip) * Ds + d])) * kOneThird;
            sh2 = fmaf(h, h, sh2);
            se2 = fmaf(e, e, se2);
            she = fmaf(h, e, she);
        }
        sh2 = warp_reduce_sum(sh2);
        se2 = warp_reduce_sum(se2);
        she = warp_reduce_sum(she);
        if (lane == 0) {
            smem_h2[warp] = sh2;
            smem_e2[warp] = se2;
            smem_he[warp] = she;
        }
        __syncthreads();
        if (warp == 0) {
            float bh2 = (lane < n_warps) ? smem_h2[lane] : 0.0f;
            float be2 = (lane < n_warps) ? smem_e2[lane] : 0.0f;
            float bhe = (lane < n_warps) ? smem_he[lane] : 0.0f;
            bh2 = warp_reduce_sum(bh2);
            be2 = warp_reduce_sum(be2);
            bhe = warp_reduce_sum(bhe);
            if (lane == 0) {
                float rh = rsqrtf(fmaf(bh2, inv_D, eps));
                float re = rsqrtf(fmaf(be2, inv_D, eps));
                float g = fast_sigmoid(alpha_scale * (rh * re) * bhe);
                smem_g = g;
                if (gate_out != nullptr) gate_out[row] = g;
            }
        }
        __syncthreads();
        float coeff = g_scale * smem_g;
        for (int d = tid; d < D; d += blockDim.x) {
            float h = __bfloat162float(H[row * Ds + d]);
            float e = (__bfloat162float(Table[static_cast<size_t>(h_bi)   * Ds + d]) +
                       __bfloat162float(Table[static_cast<size_t>(h_tri)  * Ds + d]) +
                       __bfloat162float(Table[static_cast<size_t>(h_skip) * Ds + d])) * kOneThird;
            Out[row * Ds + d] = __float2bfloat16_rn(fmaf(coeff, e, h));
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void atomic_add_dtable_vec8(
    float* __restrict__ dTable,
    size_t D,
    int col,
    uint32_t h_bi,
    uint32_t h_tri,
    uint32_t h_skip,
    const float de[8]
) {
    /* h_bi, h_tri, h_skip are uniform across the CTA (zero branch divergence). */
    if (h_bi == h_tri && h_bi == h_skip) {
        float* p0 = dTable + static_cast<size_t>(h_bi) * D + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) atomicAdd(&p0[i], de[i]);
    } else if (h_bi == h_tri) {
        float* p0 = dTable + static_cast<size_t>(h_bi) * D + col;
        float* p2 = dTable + static_cast<size_t>(h_skip) * D + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            atomicAdd(&p0[i], de[i] * kTwoThirds);
            atomicAdd(&p2[i], de[i] * kOneThird);
        }
    } else if (h_bi == h_skip) {
        float* p0 = dTable + static_cast<size_t>(h_bi) * D + col;
        float* p1 = dTable + static_cast<size_t>(h_tri) * D + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            atomicAdd(&p0[i], de[i] * kTwoThirds);
            atomicAdd(&p1[i], de[i] * kOneThird);
        }
    } else if (h_tri == h_skip) {
        float* p0 = dTable + static_cast<size_t>(h_bi) * D + col;
        float* p1 = dTable + static_cast<size_t>(h_tri) * D + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            atomicAdd(&p0[i], de[i] * kOneThird);
            atomicAdd(&p1[i], de[i] * kTwoThirds);
        }
    } else {
        float* p0 = dTable + static_cast<size_t>(h_bi) * D + col;
        float* p1 = dTable + static_cast<size_t>(h_tri) * D + col;
        float* p2 = dTable + static_cast<size_t>(h_skip) * D + col;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float c = de[i] * kOneThird;
            atomicAdd(&p0[i], c);
            atomicAdd(&p1[i], c);
            atomicAdd(&p2[i], c);
        }
    }
}

/* 1-pass register-cached vectorized Engram Backward (D8 <= BLOCK_THREADS) */
template <int BLOCK_THREADS, bool POW2_BUCKETS>
__global__ void k_engram_bwd_vpt1(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ Table,
    const float* __restrict__ gate_scale_dev,
    const float* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ dOut,
    __nv_bfloat16* __restrict__ dH,
    float* __restrict__ dTable_f32,
    float* __restrict__ d_gate_scale_f32,
    size_t BT_total,
    FastDivU32 T_div,
    uint32_t T_u32,
    int D8,
    uint32_t n_buckets,
    float alpha_scale,
    float eps,
    int use_fast_div
) {
    __shared__ float smem_h2[kMaxWarps];
    __shared__ float smem_e2[kMaxWarps];
    __shared__ float smem_he[kMaxWarps];
    __shared__ float smem_ue[kMaxWarps];
    /* Packed scalars: [0]=rh, [1]=re, [2]=p_over_D, [3]=coeff_e, [4]=dp_rh, [5]=dp_re */
    __shared__ float smem_sc[6];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr int n_warps = BLOCK_THREADS >> 5;
    const bool active = (tid < D8);
    const int col = tid << 3;
    const size_t D = static_cast<size_t>(D8) << 3;
    const float inv_D = 1.0f / static_cast<float>(D);
    const float g_scale = (gate_scale_dev != nullptr) ? (*gate_scale_dev) : 1.0f;
    float dgs_acc = 0.0f;

    for (size_t row = blockIdx.x; row < BT_total; row += gridDim.x) {
        int t;
        if (use_fast_div) {
            uint32_t q, r;
            fast_divmod_u32(static_cast<uint32_t>(row), T_div, q, r);
            t = static_cast<int>(r);
        } else {
            t = static_cast<int>(row % static_cast<size_t>(T_u32));
        }
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes<POW2_BUCKETS>(tok_ids, row, t, n_buckets, h_bi, h_tri, h_skip);

        BF16x8 h8_reg = zero_bf16x8();
        BF16x8 u8_reg = zero_bf16x8();
        float ef[8];
        float sh2 = 0.0f, se2 = 0.0f, she = 0.0f, sue = 0.0f;
        if (active) {
            size_t row_off = row * D + static_cast<size_t>(col);
            h8_reg = load_bf16x8(H + row_off);
            u8_reg = load_bf16x8(dOut + row_off);
            float hf[8], uf[8], t0[8], t1[8], t2[8];
            unpack_bf16x8(h8_reg, hf);
            unpack_bf16x8(u8_reg, uf);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_bi)   * D + col), t0);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_tri)  * D + col), t1);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_skip) * D + col), t2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = (t0[i] + t1[i] + t2[i]) * kOneThird;
                ef[i] = e;
                sh2 = fmaf(hf[i], hf[i], sh2);
                se2 = fmaf(e, e, se2);
                she = fmaf(hf[i], e, she);
                sue = fmaf(uf[i], e, sue);
            }
        }

        sh2 = warp_reduce_sum(sh2);
        se2 = warp_reduce_sum(se2);
        she = warp_reduce_sum(she);
        sue = warp_reduce_sum(sue);
        if (lane == 0) {
            smem_h2[warp] = sh2;
            smem_e2[warp] = se2;
            smem_he[warp] = she;
            smem_ue[warp] = sue;
        }
        __syncthreads();

        if (warp == 0) {
            float bh2 = (lane < n_warps) ? smem_h2[lane] : 0.0f;
            float be2 = (lane < n_warps) ? smem_e2[lane] : 0.0f;
            float bhe = (lane < n_warps) ? smem_he[lane] : 0.0f;
            float bue = (lane < n_warps) ? smem_ue[lane] : 0.0f;
            bh2 = warp_reduce_sum(bh2);
            be2 = warp_reduce_sum(be2);
            bhe = warp_reduce_sum(bhe);
            bue = warp_reduce_sum(bue);
            if (lane == 0) {
                float rh = rsqrtf(fmaf(bh2, inv_D, eps));
                float re = rsqrtf(fmaf(be2, inv_D, eps));
                float p = (rh * re) * bhe;
                float g = (gate_in != nullptr) ? gate_in[row] : fast_sigmoid(alpha_scale * p);
                dgs_acc = fmaf(g, bue, dgs_acc);
                float dg = g_scale * bue;
                float dz = dg * g * (1.0f - g);
                float dp = alpha_scale * dz;
                smem_sc[0] = rh;
                smem_sc[1] = re;
                smem_sc[2] = p * inv_D;
                smem_sc[3] = g_scale * g;
                smem_sc[4] = dp * rh;
                smem_sc[5] = dp * re;
            }
        }
        __syncthreads();

        if (active) {
            float rh       = smem_sc[0];
            float re       = smem_sc[1];
            float p_over_D = smem_sc[2];
            float coeff_e  = smem_sc[3];
            float dp_rh    = smem_sc[4];
            float dp_re    = smem_sc[5];

            float hf[8], uf[8], dhf[8], def[8];
            unpack_bf16x8(h8_reg, hf);
            unpack_bf16x8(u8_reg, uf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float hhat = hf[i] * rh;
                float ehat = ef[i] * re;
                dhf[i] = fmaf(dp_rh, fmaf(-p_over_D, hhat, ehat), uf[i]);
                def[i] = fmaf(dp_re, fmaf(-p_over_D, ehat, hhat), coeff_e * uf[i]);
            }
            store_bf16x8(dH + row * D + static_cast<size_t>(col), pack_bf16x8(dhf));
            atomic_add_dtable_vec8(dTable_f32, D, col, h_bi, h_tri, h_skip, def);
        }
        __syncthreads();
    }

    if (d_gate_scale_f32 != nullptr && tid == 0 && dgs_acc != 0.0f) {
        atomicAdd(d_gate_scale_f32, dgs_acc);
    }
}

/* Vectorized 2-pass Engram Backward fallback for D > 4096 */
template <bool POW2_BUCKETS>
__global__ void k_engram_bwd_vec8_2pass(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ Table,
    const float* __restrict__ gate_scale_dev,
    const float* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ dOut,
    __nv_bfloat16* __restrict__ dH,
    float* __restrict__ dTable_f32,
    float* __restrict__ d_gate_scale_f32,
    size_t BT_total,
    FastDivU32 T_div,
    uint32_t T_u32,
    int D8,
    uint32_t n_buckets,
    float alpha_scale,
    float eps,
    int use_fast_div
) {
    __shared__ float smem_h2[kMaxWarps];
    __shared__ float smem_e2[kMaxWarps];
    __shared__ float smem_he[kMaxWarps];
    __shared__ float smem_ue[kMaxWarps];
    __shared__ float smem_sc[6];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const size_t D = static_cast<size_t>(D8) << 3;
    const float inv_D = 1.0f / static_cast<float>(D);
    const float g_scale = (gate_scale_dev != nullptr) ? (*gate_scale_dev) : 1.0f;
    float dgs_acc = 0.0f;

    for (size_t row = blockIdx.x; row < BT_total; row += gridDim.x) {
        int t;
        if (use_fast_div) {
            uint32_t q, r;
            fast_divmod_u32(static_cast<uint32_t>(row), T_div, q, r);
            t = static_cast<int>(r);
        } else {
            t = static_cast<int>(row % static_cast<size_t>(T_u32));
        }
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes<POW2_BUCKETS>(tok_ids, row, t, n_buckets, h_bi, h_tri, h_skip);

        float sh2 = 0.0f, se2 = 0.0f, she = 0.0f, sue = 0.0f;
        for (int col8 = tid; col8 < D8; col8 += blockDim.x) {
            int col = col8 << 3;
            float hf[8], uf[8], t0[8], t1[8], t2[8];
            unpack_bf16x8(load_bf16x8(H + row * D + col), hf);
            unpack_bf16x8(load_bf16x8(dOut + row * D + col), uf);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_bi)   * D + col), t0);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_tri)  * D + col), t1);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_skip) * D + col), t2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = (t0[i] + t1[i] + t2[i]) * kOneThird;
                sh2 = fmaf(hf[i], hf[i], sh2);
                se2 = fmaf(e, e, se2);
                she = fmaf(hf[i], e, she);
                sue = fmaf(uf[i], e, sue);
            }
        }
        sh2 = warp_reduce_sum(sh2);
        se2 = warp_reduce_sum(se2);
        she = warp_reduce_sum(she);
        sue = warp_reduce_sum(sue);
        if (lane == 0) {
            smem_h2[warp] = sh2;
            smem_e2[warp] = se2;
            smem_he[warp] = she;
            smem_ue[warp] = sue;
        }
        __syncthreads();
        if (warp == 0) {
            float bh2 = (lane < n_warps) ? smem_h2[lane] : 0.0f;
            float be2 = (lane < n_warps) ? smem_e2[lane] : 0.0f;
            float bhe = (lane < n_warps) ? smem_he[lane] : 0.0f;
            float bue = (lane < n_warps) ? smem_ue[lane] : 0.0f;
            bh2 = warp_reduce_sum(bh2);
            be2 = warp_reduce_sum(be2);
            bhe = warp_reduce_sum(bhe);
            bue = warp_reduce_sum(bue);
            if (lane == 0) {
                float rh = rsqrtf(fmaf(bh2, inv_D, eps));
                float re = rsqrtf(fmaf(be2, inv_D, eps));
                float p = (rh * re) * bhe;
                float g = (gate_in != nullptr) ? gate_in[row] : fast_sigmoid(alpha_scale * p);
                dgs_acc = fmaf(g, bue, dgs_acc);
                float dp = alpha_scale * (g_scale * bue) * g * (1.0f - g);
                smem_sc[0] = rh;
                smem_sc[1] = re;
                smem_sc[2] = p * inv_D;
                smem_sc[3] = g_scale * g;
                smem_sc[4] = dp * rh;
                smem_sc[5] = dp * re;
            }
        }
        __syncthreads();
        float rh       = smem_sc[0];
        float re       = smem_sc[1];
        float p_over_D = smem_sc[2];
        float coeff_e  = smem_sc[3];
        float dp_rh    = smem_sc[4];
        float dp_re    = smem_sc[5];

        for (int col8 = tid; col8 < D8; col8 += blockDim.x) {
            int col = col8 << 3;
            float hf[8], uf[8], t0[8], t1[8], t2[8], dhf[8], def[8];
            unpack_bf16x8(load_bf16x8(H + row * D + col), hf);
            unpack_bf16x8(load_bf16x8(dOut + row * D + col), uf);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_bi)   * D + col), t0);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_tri)  * D + col), t1);
            unpack_bf16x8(load_bf16x8(Table + static_cast<size_t>(h_skip) * D + col), t2);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float e = (t0[i] + t1[i] + t2[i]) * kOneThird;
                float hhat = hf[i] * rh;
                float ehat = e * re;
                dhf[i] = fmaf(dp_rh, fmaf(-p_over_D, hhat, ehat), uf[i]);
                def[i] = fmaf(dp_re, fmaf(-p_over_D, ehat, hhat), coeff_e * uf[i]);
            }
            store_bf16x8(dH + row * D + col, pack_bf16x8(dhf));
            atomic_add_dtable_vec8(dTable_f32, D, col, h_bi, h_tri, h_skip, def);
        }
        __syncthreads();
    }

    if (d_gate_scale_f32 != nullptr && tid == 0 && dgs_acc != 0.0f) {
        atomicAdd(d_gate_scale_f32, dgs_acc);
    }
}

/* Exact scalar Engram Backward fallback (odd D or unaligned pointers) */
template <bool POW2_BUCKETS>
__global__ void k_engram_bwd_scalar(
    const uint32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ H,
    const __nv_bfloat16* __restrict__ Table,
    const float* __restrict__ gate_scale_dev,
    const float* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ dOut,
    __nv_bfloat16* __restrict__ dH,
    float* __restrict__ dTable_f32,
    float* __restrict__ d_gate_scale_f32,
    size_t BT_total,
    uint32_t T_u32,
    int D,
    uint32_t n_buckets,
    float alpha_scale,
    float eps
) {
    __shared__ float smem_h2[kMaxWarps];
    __shared__ float smem_e2[kMaxWarps];
    __shared__ float smem_he[kMaxWarps];
    __shared__ float smem_ue[kMaxWarps];
    __shared__ float smem_sc[6];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;
    const size_t Ds = static_cast<size_t>(D);
    const float inv_D = 1.0f / static_cast<float>(D);
    const float g_scale = (gate_scale_dev != nullptr) ? (*gate_scale_dev) : 1.0f;
    float dgs_acc = 0.0f;

    for (size_t row = blockIdx.x; row < BT_total; row += gridDim.x) {
        int t = static_cast<int>(row % static_cast<size_t>(T_u32));
        uint32_t h_bi, h_tri, h_skip;
        compute_engram_hashes<POW2_BUCKETS>(tok_ids, row, t, n_buckets, h_bi, h_tri, h_skip);

        float sh2 = 0.0f, se2 = 0.0f, she = 0.0f, sue = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            float h = __bfloat162float(H[row * Ds + d]);
            float u = __bfloat162float(dOut[row * Ds + d]);
            float e = (__bfloat162float(Table[static_cast<size_t>(h_bi)   * Ds + d]) +
                       __bfloat162float(Table[static_cast<size_t>(h_tri)  * Ds + d]) +
                       __bfloat162float(Table[static_cast<size_t>(h_skip) * Ds + d])) * kOneThird;
            sh2 = fmaf(h, h, sh2);
            se2 = fmaf(e, e, se2);
            she = fmaf(h, e, she);
            sue = fmaf(u, e, sue);
        }
        sh2 = warp_reduce_sum(sh2);
        se2 = warp_reduce_sum(se2);
        she = warp_reduce_sum(she);
        sue = warp_reduce_sum(sue);
        if (lane == 0) {
            smem_h2[warp] = sh2;
            smem_e2[warp] = se2;
            smem_he[warp] = she;
            smem_ue[warp] = sue;
        }
        __syncthreads();
        if (warp == 0) {
            float bh2 = (lane < n_warps) ? smem_h2[lane] : 0.0f;
            float be2 = (lane < n_warps) ? smem_e2[lane] : 0.0f;
            float bhe = (lane < n_warps) ? smem_he[lane] : 0.0f;
            float bue = (lane < n_warps) ? smem_ue[lane] : 0.0f;
            bh2 = warp_reduce_sum(bh2);
            be2 = warp_reduce_sum(be2);
            bhe = warp_reduce_sum(bhe);
            bue = warp_reduce_sum(bue);
            if (lane == 0) {
                float rh = rsqrtf(fmaf(bh2, inv_D, eps));
                float re = rsqrtf(fmaf(be2, inv_D, eps));
                float p = (rh * re) * bhe;
                float g = (gate_in != nullptr) ? gate_in[row] : fast_sigmoid(alpha_scale * p);
                dgs_acc = fmaf(g, bue, dgs_acc);
                float dp = alpha_scale * (g_scale * bue) * g * (1.0f - g);
                smem_sc[0] = rh;
                smem_sc[1] = re;
                smem_sc[2] = p * inv_D;
                smem_sc[3] = g_scale * g;
                smem_sc[4] = dp * rh;
                smem_sc[5] = dp * re;
            }
        }
        __syncthreads();
        float rh       = smem_sc[0];
        float re       = smem_sc[1];
        float p_over_D = smem_sc[2];
        float coeff_e  = smem_sc[3];
        float dp_rh    = smem_sc[4];
        float dp_re    = smem_sc[5];

        for (int d = tid; d < D; d += blockDim.x) {
            float h = __bfloat162float(H[row * Ds + d]);
            float u = __bfloat162float(dOut[row * Ds + d]);
            float e = (__bfloat162float(Table[static_cast<size_t>(h_bi)   * Ds + d]) +
                       __bfloat162float(Table[static_cast<size_t>(h_tri)  * Ds + d]) +
                       __bfloat162float(Table[static_cast<size_t>(h_skip) * Ds + d])) * kOneThird;
            float hhat = h * rh;
            float ehat = e * re;
            float dh = fmaf(dp_rh, fmaf(-p_over_D, hhat, ehat), u);
            float de = fmaf(dp_re, fmaf(-p_over_D, ehat, hhat), coeff_e * u);
            dH[row * Ds + d] = __float2bfloat16_rn(dh);
            float c = de * kOneThird;
            atomicAdd(&dTable_f32[static_cast<size_t>(h_bi)   * Ds + d], c);
            atomicAdd(&dTable_f32[static_cast<size_t>(h_tri)  * Ds + d], c);
            atomicAdd(&dTable_f32[static_cast<size_t>(h_skip) * Ds + d], c);
        }
        __syncthreads();
    }

    if (d_gate_scale_f32 != nullptr && tid == 0 && dgs_acc != 0.0f) {
        atomicAdd(d_gate_scale_f32, dgs_acc);
    }
}

/* ===========================================================================
 * Dispatch Helpers
 * =========================================================================== */

template <int Q_VAL>
static int launch_bar_fwd_q(
    cudaStream_t stream,
    const __nv_bfloat16* V,
    const __nv_bfloat16* w_q,
    const __nv_bfloat16* w_norm,
    __nv_bfloat16* out,
    float* alpha_f32,
    float* rstd_f32,
    int S,
    int BT,
    int D,
    float scale,
    float eps,
    int dev,
    int sms,
    int max_smem
) {
    /* Unique smem slots: [0..15] = fwd (4 block sizes x 4 Q values) */
    const int D8 = D >> 3;
    const int smem_bytes = S * D8 * static_cast<int>(sizeof(uint4)) +
                           (S + 2 * Q_VAL * S) * static_cast<int>(sizeof(float));
    /* Persistent grid matched to smem occupancy (keeps w_q/w_norm cached in registers across tokens) */
    const int fit_smem = (smem_bytes > 0) ? (max_smem / (smem_bytes + 1024)) : 4;
    const int ctas_per_sm = (fit_smem < 1) ? 1 : ((fit_smem > 4) ? 4 : fit_smem);
    const int max_grid = sms * ctas_per_sm;
    const int grid_p = (max_grid < BT) ? max_grid : BT;
    const int grid_2p = BT;

    if (D8 <= 128 && smem_bytes <= max_smem) {
        auto fn = k_bar_fwd_vpt1<128, Q_VAL>;
        int err = ensure_dynamic_smem(dev, 0 + (Q_VAL - 1), fn, smem_bytes);
        if (err != 0) return err;
        fn<<<grid_p, 128, smem_bytes, stream>>>(V, w_q, w_norm, out, alpha_f32, rstd_f32, S, BT, D8, scale, eps);
        return check_launch();
    }
    if (D8 == 288 && smem_bytes <= max_smem) {
        auto fn = k_bar_fwd_vpt1<288, Q_VAL>;
        int err = ensure_dynamic_smem(dev, 4 + (Q_VAL - 1), fn, smem_bytes);
        if (err != 0) return err;
        fn<<<grid_p, 288, smem_bytes, stream>>>(V, w_q, w_norm, out, alpha_f32, rstd_f32, S, BT, D8, scale, eps);
        return check_launch();
    }
    if (D8 <= 256 && smem_bytes <= max_smem) {
        auto fn = k_bar_fwd_vpt1<256, Q_VAL>;
        int err = ensure_dynamic_smem(dev, 8 + (Q_VAL - 1), fn, smem_bytes);
        if (err != 0) return err;
        fn<<<grid_p, 256, smem_bytes, stream>>>(V, w_q, w_norm, out, alpha_f32, rstd_f32, S, BT, D8, scale, eps);
        return check_launch();
    }
    if (D8 <= 512 && smem_bytes <= max_smem) {
        auto fn = k_bar_fwd_vpt1<512, Q_VAL>;
        int err = ensure_dynamic_smem(dev, 12 + (Q_VAL - 1), fn, smem_bytes);
        if (err != 0) return err;
        fn<<<grid_p, 512, smem_bytes, stream>>>(V, w_q, w_norm, out, alpha_f32, rstd_f32, S, BT, D8, scale, eps);
        return check_launch();
    }

    k_bar_fwd_vec8_2pass<Q_VAL><<<grid_2p, 256, 0, stream>>>(
        V, w_q, w_norm, out, alpha_f32, rstd_f32, S, BT, D8, scale, eps);
    return check_launch();
}

template <int Q_VAL>
static int launch_bar_bwd_q(
    cudaStream_t stream,
    const __nv_bfloat16* V,
    const __nv_bfloat16* w_q,
    const __nv_bfloat16* w_norm,
    const float* alpha_f32,
    const float* rstd_f32,
    const __nv_bfloat16* dOut,
    __nv_bfloat16* dV,
    float* dw_q_f32,
    float* dw_norm_f32,
    int S,
    int BT,
    int D,
    float scale,
    float eps,
    int accum_dv,
    int dev,
    int sms,
    int max_smem
) {
    /* Unique smem slots: [16..31] = bwd (4 block sizes x 4 Q values) */
    const int D8 = D >> 3;
    const int smem_bytes = S * D8 * static_cast<int>(sizeof(uint4)) +
                           (3 * S + 4 * Q_VAL * S) * static_cast<int>(sizeof(float));
    /* Persistent low-contention grid matched to smem occupancy (minimal atomicAdd + wave tail) */
    const int fit_smem = (smem_bytes > 0) ? (max_smem / (smem_bytes + 1024)) : 4;
    const int ctas_per_sm = (fit_smem < 1) ? 1 : ((fit_smem > 4) ? 4 : fit_smem);
    const int max_grid = sms * ctas_per_sm;
    const int grid_p = (max_grid < BT) ? max_grid : BT;

    if (D8 <= 128 && smem_bytes <= max_smem) {
        auto fn = k_bar_bwd_vpt1<128, Q_VAL>;
        int err = ensure_dynamic_smem(dev, 16 + (Q_VAL - 1), fn, smem_bytes);
        if (err != 0) return err;
        fn<<<grid_p, 128, smem_bytes, stream>>>(
            V, w_q, w_norm, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32,
            S, BT, D8, scale, eps, accum_dv);
        return check_launch();
    }
    if (D8 == 288 && smem_bytes <= max_smem) {
        auto fn = k_bar_bwd_vpt1<288, Q_VAL>;
        int err = ensure_dynamic_smem(dev, 20 + (Q_VAL - 1), fn, smem_bytes);
        if (err != 0) return err;
        fn<<<grid_p, 288, smem_bytes, stream>>>(
            V, w_q, w_norm, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32,
            S, BT, D8, scale, eps, accum_dv);
        return check_launch();
    }
    if (D8 <= 256 && smem_bytes <= max_smem) {
        auto fn = k_bar_bwd_vpt1<256, Q_VAL>;
        int err = ensure_dynamic_smem(dev, 24 + (Q_VAL - 1), fn, smem_bytes);
        if (err != 0) return err;
        fn<<<grid_p, 256, smem_bytes, stream>>>(
            V, w_q, w_norm, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32,
            S, BT, D8, scale, eps, accum_dv);
        return check_launch();
    }
    if (D8 <= 512 && smem_bytes <= max_smem) {
        auto fn = k_bar_bwd_vpt1<512, Q_VAL>;
        int err = ensure_dynamic_smem(dev, 28 + (Q_VAL - 1), fn, smem_bytes);
        if (err != 0) return err;
        fn<<<grid_p, 512, smem_bytes, stream>>>(
            V, w_q, w_norm, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32,
            S, BT, D8, scale, eps, accum_dv);
        return check_launch();
    }

    k_bar_bwd_vec8_2pass<Q_VAL><<<grid_p, 256, 0, stream>>>(
        V, w_q, w_norm, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32,
        S, BT, D8, scale, eps, accum_dv);
    return check_launch();
}

template <bool POW2_BUCKETS>
static int launch_engram_fwd(
    cudaStream_t stream,
    const uint32_t* tok_ids,
    const __nv_bfloat16* H,
    const __nv_bfloat16* Table,
    const float* gate_scale_dev,
    __nv_bfloat16* Out,
    float* gate_f32,
    size_t BT_total,
    int T,
    int D,
    uint32_t n_buckets,
    float alpha_scale,
    float eps,
    int sms
) {
    const bool vec_ok = ((D & 7) == 0) && is_aligned16(H) && is_aligned16(Table) && is_aligned16(Out);
    const int use_fast_div = (BT_total <= 0x7fffffffULL && static_cast<uint32_t>(T) <= (1u << 30)) ? 1 : 0;
    FastDivU32 T_div = use_fast_div ? make_fast_div_u32(static_cast<uint32_t>(T)) : FastDivU32{1u, 0u, 0u};
    const size_t max_grid = static_cast<size_t>(sms) * 8u;
    const unsigned int grid = static_cast<unsigned int>((BT_total < max_grid) ? BT_total : max_grid);

    if (vec_ok) {
        const int D8 = D >> 3;
        if (D8 <= 128) {
            k_engram_fwd_vpt1<128, POW2_BUCKETS><<<grid, 128, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, Out, gate_f32, BT_total, T_div,
                static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        } else if (D8 == 288) {
            k_engram_fwd_vpt1<288, POW2_BUCKETS><<<grid, 288, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, Out, gate_f32, BT_total, T_div,
                static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        } else if (D8 <= 256) {
            k_engram_fwd_vpt1<256, POW2_BUCKETS><<<grid, 256, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, Out, gate_f32, BT_total, T_div,
                static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        } else if (D8 <= 512) {
            k_engram_fwd_vpt1<512, POW2_BUCKETS><<<grid, 512, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, Out, gate_f32, BT_total, T_div,
                static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        } else {
            k_engram_fwd_vec8_2pass<POW2_BUCKETS><<<grid, 256, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, Out, gate_f32, BT_total, T_div,
                static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        }
    } else {
        k_engram_fwd_scalar<POW2_BUCKETS><<<grid, 256, 0, stream>>>(
            tok_ids, H, Table, gate_scale_dev, Out, gate_f32, BT_total,
            static_cast<uint32_t>(T), D, n_buckets, alpha_scale, eps);
    }
    return check_launch();
}

template <bool POW2_BUCKETS>
static int launch_engram_bwd(
    cudaStream_t stream,
    const uint32_t* tok_ids,
    const __nv_bfloat16* H,
    const __nv_bfloat16* Table,
    const float* gate_scale_dev,
    const float* gate_in,
    const __nv_bfloat16* dOut,
    __nv_bfloat16* dH,
    float* dTable_f32,
    float* d_gate_scale_f32,
    size_t BT_total,
    int T,
    int D,
    uint32_t n_buckets,
    float alpha_scale,
    float eps,
    int sms
) {
    const bool vec_ok = ((D & 7) == 0) && is_aligned16(H) && is_aligned16(Table) &&
                        is_aligned16(dOut) && is_aligned16(dH) && is_aligned16(dTable_f32);
    const int use_fast_div = (BT_total <= 0x7fffffffULL && static_cast<uint32_t>(T) <= (1u << 30)) ? 1 : 0;
    FastDivU32 T_div = use_fast_div ? make_fast_div_u32(static_cast<uint32_t>(T)) : FastDivU32{1u, 0u, 0u};
    const size_t max_grid = static_cast<size_t>(sms) * 8u;
    const unsigned int grid = static_cast<unsigned int>((BT_total < max_grid) ? BT_total : max_grid);

    if (vec_ok) {
        const int D8 = D >> 3;
        if (D8 <= 128) {
            k_engram_bwd_vpt1<128, POW2_BUCKETS><<<grid, 128, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, gate_in, dOut, dH, dTable_f32, d_gate_scale_f32,
                BT_total, T_div, static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        } else if (D8 == 288) {
            k_engram_bwd_vpt1<288, POW2_BUCKETS><<<grid, 288, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, gate_in, dOut, dH, dTable_f32, d_gate_scale_f32,
                BT_total, T_div, static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        } else if (D8 <= 256) {
            k_engram_bwd_vpt1<256, POW2_BUCKETS><<<grid, 256, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, gate_in, dOut, dH, dTable_f32, d_gate_scale_f32,
                BT_total, T_div, static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        } else if (D8 <= 512) {
            k_engram_bwd_vpt1<512, POW2_BUCKETS><<<grid, 512, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, gate_in, dOut, dH, dTable_f32, d_gate_scale_f32,
                BT_total, T_div, static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        } else {
            k_engram_bwd_vec8_2pass<POW2_BUCKETS><<<grid, 256, 0, stream>>>(
                tok_ids, H, Table, gate_scale_dev, gate_in, dOut, dH, dTable_f32, d_gate_scale_f32,
                BT_total, T_div, static_cast<uint32_t>(T), D8, n_buckets, alpha_scale, eps, use_fast_div);
        }
    } else {
        k_engram_bwd_scalar<POW2_BUCKETS><<<grid, 256, 0, stream>>>(
            tok_ids, H, Table, gate_scale_dev, gate_in, dOut, dH, dTable_f32, d_gate_scale_f32,
            BT_total, static_cast<uint32_t>(T), D, n_buckets, alpha_scale, eps);
    }
    return check_launch();
}

} /* anonymous namespace */

/* ===========================================================================
 * Public C ABI Entrypoints
 * =========================================================================== */

extern "C" int osai_block_attn_res_fwd(
    void* ctx_stream,
    const void* V_bf16,
    const void* w_q_bf16,
    const void* w_norm_bf16,
    void* out_bf16,
    float* alpha_f32,
    float* rstd_f32,
    int S,
    int Q,
    int BT,
    int D,
    float scale,
    float eps
) {
    if (!V_bf16 || !w_q_bf16 || !out_bf16) return -1;
    if (S < 1 || S > kMaxS || Q < 1 || Q > kMaxQ || BT < 1 || D < 1) return -2;
    if (!std::isfinite(scale) || !std::isfinite(eps) || eps < 0.0f) return -3;
    size_t tmp = 0;
    if (mul_overflow_size(static_cast<size_t>(BT), static_cast<size_t>(D), tmp) ||
        mul_overflow_size(tmp, static_cast<size_t>(S), tmp)) {
        return -4;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    const auto* V  = reinterpret_cast<const __nv_bfloat16*>(V_bf16);
    const auto* wq = reinterpret_cast<const __nv_bfloat16*>(w_q_bf16);
    const auto* wn = reinterpret_cast<const __nv_bfloat16*>(w_norm_bf16);
    auto* out      = reinterpret_cast<__nv_bfloat16*>(out_bf16);

    const bool vec_ok = ((D & 7) == 0) && is_aligned16(V) && is_aligned16(wq) &&
                        is_aligned16(out) && (wn == nullptr || is_aligned16(wn));
    if (!vec_ok) {
        k_bar_fwd_scalar<<<BT, 256, 0, stream>>>(
            V, wq, wn, out, alpha_f32, rstd_f32, S, Q, BT, D, scale, eps);
        return check_launch();
    }

    const int dev = get_cur_dev();
    const int sms = get_sm_count(dev);
    const int max_smem = get_optin_smem(dev);
    switch (Q) {
        case 1: return launch_bar_fwd_q<1>(stream, V, wq, wn, out, alpha_f32, rstd_f32, S, BT, D, scale, eps, dev, sms, max_smem);
        case 2: return launch_bar_fwd_q<2>(stream, V, wq, wn, out, alpha_f32, rstd_f32, S, BT, D, scale, eps, dev, sms, max_smem);
        case 3: return launch_bar_fwd_q<3>(stream, V, wq, wn, out, alpha_f32, rstd_f32, S, BT, D, scale, eps, dev, sms, max_smem);
        case 4: return launch_bar_fwd_q<4>(stream, V, wq, wn, out, alpha_f32, rstd_f32, S, BT, D, scale, eps, dev, sms, max_smem);
        default: return -2;
    }
}

extern "C" int osai_block_attn_res_bwd(
    void* ctx_stream,
    const void* V_bf16,
    const void* w_q_bf16,
    const void* w_norm_bf16,
    const float* alpha_f32,
    const float* rstd_f32,
    const void* dOut_bf16,
    void* dV_bf16,
    float* dw_q_f32,
    float* dw_norm_f32,
    int S,
    int Q,
    int BT,
    int D,
    float scale,
    float eps,
    int accum_dv
) {
    if (!V_bf16 || !w_q_bf16 || !dOut_bf16 || !dV_bf16 || !dw_q_f32) return -1;
    if (S < 1 || S > kMaxS || Q < 1 || Q > kMaxQ || BT < 1 || D < 1) return -2;
    if (!std::isfinite(scale) || !std::isfinite(eps) || eps < 0.0f) return -3;
    size_t tmp = 0;
    if (mul_overflow_size(static_cast<size_t>(BT), static_cast<size_t>(D), tmp) ||
        mul_overflow_size(tmp, static_cast<size_t>(S), tmp)) {
        return -4;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    const auto* V    = reinterpret_cast<const __nv_bfloat16*>(V_bf16);
    const auto* wq   = reinterpret_cast<const __nv_bfloat16*>(w_q_bf16);
    const auto* wn   = reinterpret_cast<const __nv_bfloat16*>(w_norm_bf16);
    const auto* dOut = reinterpret_cast<const __nv_bfloat16*>(dOut_bf16);
    auto* dV         = reinterpret_cast<__nv_bfloat16*>(dV_bf16);

    const int dev = get_cur_dev();
    const int sms = get_sm_count(dev);
    const int grid_p = (sms * 2 < BT) ? (sms * 2) : BT;

    const bool vec_ok = ((D & 7) == 0) && is_aligned16(V) && is_aligned16(wq) &&
                        is_aligned16(dOut) && is_aligned16(dV) &&
                        (wn == nullptr || is_aligned16(wn));
    if (!vec_ok) {
        k_bar_bwd_scalar<<<grid_p, 256, 0, stream>>>(
            V, wq, wn, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32,
            S, Q, BT, D, scale, eps, accum_dv);
        return check_launch();
    }

    const int max_smem = get_optin_smem(dev);
    switch (Q) {
        case 1: return launch_bar_bwd_q<1>(stream, V, wq, wn, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32, S, BT, D, scale, eps, accum_dv, dev, sms, max_smem);
        case 2: return launch_bar_bwd_q<2>(stream, V, wq, wn, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32, S, BT, D, scale, eps, accum_dv, dev, sms, max_smem);
        case 3: return launch_bar_bwd_q<3>(stream, V, wq, wn, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32, S, BT, D, scale, eps, accum_dv, dev, sms, max_smem);
        case 4: return launch_bar_bwd_q<4>(stream, V, wq, wn, alpha_f32, rstd_f32, dOut, dV, dw_q_f32, dw_norm_f32, S, BT, D, scale, eps, accum_dv, dev, sms, max_smem);
        default: return -2;
    }
}

extern "C" int osai_shortconv4_fwd(
    void* ctx_stream,
    const void* X_bf16,
    const void* W_bf16,
    const void* bias_bf16,
    void* Y_bf16,
    int B,
    int T,
    int C,
    float scale_div,
    int add_residual
) {
    if (!X_bf16 || !W_bf16 || !Y_bf16) return -1;
    if (B < 1 || T < 1 || C < 1) return -2;
    if (!std::isfinite(scale_div) || scale_div <= 0.0f) return -3;
    size_t tmp = 0;
    if (mul_overflow_size(static_cast<size_t>(B), static_cast<size_t>(T), tmp) ||
        mul_overflow_size(tmp, static_cast<size_t>(C), tmp)) {
        return -4;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    const auto* X    = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
    const auto* W    = reinterpret_cast<const __nv_bfloat16*>(W_bf16);
    const auto* bias = reinterpret_cast<const __nv_bfloat16*>(bias_bf16);
    auto* Y          = reinterpret_cast<__nv_bfloat16*>(Y_bf16);
    const float inv_scale = 1.0f / scale_div;

    const int dev = get_cur_dev();
    const int sms = get_sm_count(dev);
    const bool vec_ok = ((C & 7) == 0) && is_aligned16(X) && is_aligned16(W) &&
                        is_aligned16(Y) && (bias == nullptr || is_aligned16(bias));

    if (vec_ok) {
        constexpr int kBlockC = 64;
        const int C8 = C >> 3;
        const int grid_x = (C8 + kBlockC - 1) / kBlockC;
        int t_tile = 128;
        if (grid_x * B * ((T + 127) / 128) < sms * 2) t_tile = 64;
        if (grid_x * B * ((T + 63) / 64) < sms * 2) t_tile = 32;
        if (t_tile > T) t_tile = T;
        const int n_t_tiles = (T + t_tile - 1) / t_tile;
        const int grid_y = B * n_t_tiles;
        dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
        k_shortconv4_fwd_vec8<kBlockC><<<grid, kBlockC, 0, stream>>>(
            X, W, bias, Y, B, T, C8, t_tile, n_t_tiles, inv_scale, add_residual);
    } else {
        constexpr int kBlock = 128;
        const int grid_x = (C + kBlock - 1) / kBlock;
        int t_tile = 64;
        if (grid_x * B * ((T + 63) / 64) < sms * 2) t_tile = 32;
        if (t_tile > T) t_tile = T;
        const int n_t_tiles = (T + t_tile - 1) / t_tile;
        const int grid_y = B * n_t_tiles;
        dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
        k_shortconv4_fwd_scalar<<<grid, kBlock, 0, stream>>>(
            X, W, bias, Y, B, T, C, t_tile, n_t_tiles, inv_scale, add_residual);
    }
    return check_launch();
}

extern "C" int osai_shortconv4_bwd(
    void* ctx_stream,
    const void* X_bf16,
    const void* W_bf16,
    const void* dY_bf16,
    void* dX_bf16,
    float* dW_f32,
    float* dbias_f32,
    int B,
    int T,
    int C,
    float scale_div,
    int add_residual
) {
    if (!X_bf16 || !W_bf16 || !dY_bf16 || !dX_bf16 || !dW_f32) return -1;
    if (B < 1 || T < 1 || C < 1) return -2;
    if (!std::isfinite(scale_div) || scale_div <= 0.0f) return -3;
    size_t tmp = 0;
    if (mul_overflow_size(static_cast<size_t>(B), static_cast<size_t>(T), tmp) ||
        mul_overflow_size(tmp, static_cast<size_t>(C), tmp)) {
        return -4;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    const auto* X  = reinterpret_cast<const __nv_bfloat16*>(X_bf16);
    const auto* W  = reinterpret_cast<const __nv_bfloat16*>(W_bf16);
    const auto* dY = reinterpret_cast<const __nv_bfloat16*>(dY_bf16);
    auto* dX       = reinterpret_cast<__nv_bfloat16*>(dX_bf16);
    const float inv_scale = 1.0f / scale_div;

    const int dev = get_cur_dev();
    const int sms = get_sm_count(dev);
    const bool vec_ok = ((C & 7) == 0) && is_aligned16(X) && is_aligned16(W) &&
                        is_aligned16(dY) && is_aligned16(dX);

    if (vec_ok) {
        constexpr int kBlockC = 64;
        const int C8 = C >> 3;
        const int grid_x = (C8 + kBlockC - 1) / kBlockC;
        int t_tile = 128;
        if (grid_x * B * ((T + 127) / 128) < sms * 2) t_tile = 64;
        if (grid_x * B * ((T + 63) / 64) < sms * 2) t_tile = 32;
        if (t_tile > T) t_tile = T;
        const int n_t_tiles = (T + t_tile - 1) / t_tile;
        const int grid_y = B * n_t_tiles;
        dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
        k_shortconv4_bwd_vec8<kBlockC><<<grid, kBlockC, 0, stream>>>(
            X, W, dY, dX, dW_f32, dbias_f32, B, T, C8, t_tile, n_t_tiles, inv_scale, add_residual);
    } else {
        constexpr int kBlock = 128;
        const int grid_x = (C + kBlock - 1) / kBlock;
        int t_tile = 64;
        if (grid_x * B * ((T + 63) / 64) < sms * 2) t_tile = 32;
        if (t_tile > T) t_tile = T;
        const int n_t_tiles = (T + t_tile - 1) / t_tile;
        const int grid_y = B * n_t_tiles;
        dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
        k_shortconv4_bwd_scalar<<<grid, kBlock, 0, stream>>>(
            X, W, dY, dX, dW_f32, dbias_f32, B, T, C, t_tile, n_t_tiles, inv_scale, add_residual);
    }
    return check_launch();
}

extern "C" int osai_engram_gated_fwd(
    void* ctx_stream,
    const uint32_t* tok_ids,
    const void* H_bf16,
    const void* Table_bf16,
    const float* gate_scale_dev,
    void* Out_bf16,
    float* gate_f32,
    int B,
    int T,
    int D,
    uint32_t n_buckets,
    float alpha_scale,
    float eps
) {
    if (!tok_ids || !H_bf16 || !Table_bf16 || !Out_bf16) return -1;
    if (B < 1 || T < 1 || D < 1 || n_buckets == 0u) return -2;
    if (!std::isfinite(alpha_scale) || !std::isfinite(eps) || eps < 0.0f) return -3;
    size_t BT_total = 0, tmp = 0;
    if (mul_overflow_size(static_cast<size_t>(B), static_cast<size_t>(T), BT_total) ||
        mul_overflow_size(BT_total, static_cast<size_t>(D), tmp) ||
        mul_overflow_size(static_cast<size_t>(n_buckets), static_cast<size_t>(D), tmp)) {
        return -4;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    const auto* H     = reinterpret_cast<const __nv_bfloat16*>(H_bf16);
    const auto* Table = reinterpret_cast<const __nv_bfloat16*>(Table_bf16);
    auto* Out         = reinterpret_cast<__nv_bfloat16*>(Out_bf16);
    const int sms = get_sm_count(get_cur_dev());

    if ((n_buckets & (n_buckets - 1u)) == 0u) {
        return launch_engram_fwd<true>(
            stream, tok_ids, H, Table, gate_scale_dev, Out, gate_f32,
            BT_total, T, D, n_buckets, alpha_scale, eps, sms);
    }
    return launch_engram_fwd<false>(
        stream, tok_ids, H, Table, gate_scale_dev, Out, gate_f32,
        BT_total, T, D, n_buckets, alpha_scale, eps, sms);
}

extern "C" int osai_engram_gated_bwd(
    void* ctx_stream,
    const uint32_t* tok_ids,
    const void* H_bf16,
    const void* Table_bf16,
    const float* gate_scale_dev,
    const float* gate_f32,
    const void* dOut_bf16,
    void* dH_bf16,
    float* dTable_f32,
    float* d_gate_scale_f32,
    int B,
    int T,
    int D,
    uint32_t n_buckets,
    float alpha_scale,
    float eps
) {
    if (!tok_ids || !H_bf16 || !Table_bf16 || !dOut_bf16 || !dH_bf16 || !dTable_f32) return -1;
    if (B < 1 || T < 1 || D < 1 || n_buckets == 0u) return -2;
    if (!std::isfinite(alpha_scale) || !std::isfinite(eps) || eps < 0.0f) return -3;
    size_t BT_total = 0, tmp = 0;
    if (mul_overflow_size(static_cast<size_t>(B), static_cast<size_t>(T), BT_total) ||
        mul_overflow_size(BT_total, static_cast<size_t>(D), tmp) ||
        mul_overflow_size(static_cast<size_t>(n_buckets), static_cast<size_t>(D), tmp)) {
        return -4;
    }

    cudaStream_t stream = as_stream(ctx_stream);
    const auto* H     = reinterpret_cast<const __nv_bfloat16*>(H_bf16);
    const auto* Table = reinterpret_cast<const __nv_bfloat16*>(Table_bf16);
    const auto* dOut  = reinterpret_cast<const __nv_bfloat16*>(dOut_bf16);
    auto* dH          = reinterpret_cast<__nv_bfloat16*>(dH_bf16);
    const int sms = get_sm_count(get_cur_dev());

    if ((n_buckets & (n_buckets - 1u)) == 0u) {
        return launch_engram_bwd<true>(
            stream, tok_ids, H, Table, gate_scale_dev, gate_f32, dOut, dH, dTable_f32, d_gate_scale_f32,
            BT_total, T, D, n_buckets, alpha_scale, eps, sms);
    }
    return launch_engram_bwd<false>(
        stream, tok_ids, H, Table, gate_scale_dev, gate_f32, dOut, dH, dTable_f32, d_gate_scale_f32,
        BT_total, T, D, n_buckets, alpha_scale, eps, sms);
}
