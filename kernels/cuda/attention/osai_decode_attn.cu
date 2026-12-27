#include "osai_infer.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

/* ===========================================================================
 * Constants & Low-Level Helpers (Zero mutex, Zero malloc, Zero host sync)
 * Targets both Hopper (sm_90a) & Blackwell (sm_120a) with 0 spills.
 * =========================================================================== */

constexpr float kLog2e   = 1.44269504088896340736f;
constexpr float kLn2     = 0.69314718055994530942f;
constexpr float kInv2Pi  = 0.15915494309189533577f;
constexpr float k2PiHi   = 6.28318548202514648438f;
constexpr float k2PiLo   = -1.74845553146951718e-7f;
constexpr int   kMaxTopK = 64;

__host__ __device__ __forceinline__ bool is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

__host__ __forceinline__ size_t align_up_64(size_t n) {
    return (n + 63u) & ~static_cast<size_t>(63u);
}

__host__ __forceinline__ cudaStream_t as_stream(void* stream) {
    return static_cast<cudaStream_t>(stream);
}

__host__ __forceinline__ int check_launch() {
    const cudaError_t err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

struct __align__(16) BF16x8 {
    __nv_bfloat162 p[4];
};

static_assert(sizeof(BF16x8) == 16, "BF16x8 must be 16 bytes");

__device__ __forceinline__ BF16x8 load_bf16x8_ldg(const __nv_bfloat16* ptr) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    BF16x8 out;
    std::memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* ptr, const BF16x8& val) {
    uint4 raw;
    std::memcpy(&raw, &val, sizeof(raw));
    *reinterpret_cast<uint4*>(ptr) = raw;
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
#if defined(__CUDA_ARCH__)
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
#else
    y = exp2f(x);
#endif
    return y;
}

__device__ __forceinline__ float fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return tanhf(x);
#endif
}

__device__ __forceinline__ float apply_softcap(float x, float softcap, float inv_sc) {
    return (softcap > 0.0f) ? (softcap * fast_tanhf(x * inv_sc)) : x;
}

__device__ __forceinline__ void rope_sincos_fp32(int pos, int d, int dh, float log2_theta, float& s_out, float& c_out) {
    const float inv_dh = -2.0f / static_cast<float>(dh);
    const float inv_freq = exp2f(log2_theta * (static_cast<float>(d) * inv_dh));
    const float ang = static_cast<float>(pos) * inv_freq;
    const float q = rintf(ang * kInv2Pi);
    const float ang_r = fmaf(-q, k2PiLo, fmaf(-q, k2PiHi, ang));
    __sincosf(ang_r, &s_out, &c_out);
}

__device__ __forceinline__ void decode_bf16x8(const BF16x8& v, float (&f)[8]) {
    const float2 f0 = __bfloat1622float2(v.p[0]);
    const float2 f1 = __bfloat1622float2(v.p[1]);
    const float2 f2 = __bfloat1622float2(v.p[2]);
    const float2 f3 = __bfloat1622float2(v.p[3]);
    f[0] = f0.x; f[1] = f0.y;
    f[2] = f1.x; f[3] = f1.y;
    f[4] = f2.x; f[5] = f2.y;
    f[6] = f3.x; f[7] = f3.y;
}

__device__ __forceinline__ BF16x8 encode_bf16x8(const float (&f)[8]) {
    BF16x8 out;
    out.p[0] = __floats2bfloat162_rn(f[0], f[1]);
    out.p[1] = __floats2bfloat162_rn(f[2], f[3]);
    out.p[2] = __floats2bfloat162_rn(f[4], f[5]);
    out.p[3] = __floats2bfloat162_rn(f[6], f[7]);
    return out;
}

__device__ __forceinline__ void online_merge_exp2(float& m, float& s, float om, float os) {
    if (os <= 0.0f) return;
    if (s <= 0.0f) {
        m = om;
        s = os;
        return;
    }
    if (om > m) {
        s = fmaf(s, fast_exp2f(m - om), os);
        m = om;
    } else {
        s = fmaf(os, fast_exp2f(om - m), s);
    }
}

__device__ __forceinline__ void online_add_exp2(float& m, float& s, float x_log2) {
    if (s <= 0.0f) {
        m = x_log2;
        s = 1.0f;
    } else if (x_log2 > m) {
        s = fmaf(s, fast_exp2f(m - x_log2), 1.0f);
        m = x_log2;
    } else {
        s += fast_exp2f(x_log2 - m);
    }
}

__device__ __forceinline__ void warp_reduce_online_exp2(float& m, float& s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        online_merge_exp2(m, s, om, os);
    }
}

__device__ __forceinline__ void argmax_merge(float& bv, uint32_t& bi, float ov, uint32_t oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ __forceinline__ void warp_reduce_argmax(float& bv, uint32_t& bi) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        argmax_merge(bv, bi, ov, oi);
    }
}

__device__ __forceinline__ bool is_bf16_nan(uint16_t raw) {
    return (raw & 0x7fffu) > 0x7f80u;
}

__device__ __forceinline__ uint16_t bf16_to_ordered_u16(uint16_t raw) {
    if (is_bf16_nan(raw)) return 0u;
    if (raw == 0x8000u) raw = 0x0000u;
    return (raw & 0x8000u)
        ? static_cast<uint16_t>(~raw)
        : static_cast<uint16_t>(raw | 0x8000u);
}

/* Standard deterministic Philox-4x32-10 RNG */
__device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t lo0 = kM0 * c.x;
        const uint32_t hi0 = __umulhi(kM0, c.x);
        const uint32_t lo1 = kM1 * c.z;
        const uint32_t hi1 = __umulhi(kM1, c.z);
        c = make_uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k.x += kW0;
        k.y += kW1;
    }
    return c;
}

/* ===========================================================================
 * 1. Fused QKV Split + Half-Split RoPE + Contiguous KV-Cache Append
 * =========================================================================== */

template <bool VEC16>
__global__ void k_kv_cache_append_rope(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int H,
    int Hkv,
    int Dh,
    int max_seq,
    float log2_theta,
    int q_layout_bthd
) {
    __shared__ float s_cos[128];
    __shared__ float s_sin[128];

    const int bs = blockIdx.x;
    if (bs >= B * S_new) return;
    const int b = bs / S_new;
    const int s = bs - b * S_new;
    const int pos_start = (pos_dev != nullptr) ? __ldg(pos_dev + b) : pos_scalar;
    const int pos = pos_start + s;
    const int half = Dh >> 1;

    if (threadIdx.x < half) {
        float sv, cv;
        rope_sincos_fp32(pos, threadIdx.x, Dh, log2_theta, sv, cv);
        s_cos[threadIdx.x] = cv;
        s_sin[threadIdx.x] = sv;
    }
    __syncthreads();

    const int q_dim = H * Dh;
    const int kv_dim = Hkv * Dh;
    const int total_dim = q_dim + 2 * kv_dim;
    const __nv_bfloat16* row = qkv + static_cast<size_t>(bs) * total_dim;
    const bool kv_valid = (static_cast<unsigned>(pos) < static_cast<unsigned>(max_seq));

    if constexpr (VEC16) {
        const int half_vec = half >> 3; /* Dh is multiple of 16 -> half is multiple of 8 */
        const int total_q_vec = H * half_vec;
        const int total_k_vec = Hkv * half_vec;

        for (int idx = threadIdx.x; idx < total_q_vec; idx += blockDim.x) {
            const int h = idx / half_vec;
            const int dv = idx - h * half_vec;
            const int d0 = dv << 3;
            const __nv_bfloat16* src0 = row + h * Dh + d0;
            const BF16x8 v0 = load_bf16x8_ldg(src0);
            const BF16x8 v1 = load_bf16x8_ldg(src0 + half);
            float f0[8], f1[8], o0[8], o1[8];
            decode_bf16x8(v0, f0);
            decode_bf16x8(v1, f1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float c = s_cos[d0 + i];
                const float sn = s_sin[d0 + i];
                o0[i] = fmaf(f0[i], c, -f1[i] * sn);
                o1[i] = fmaf(f0[i], sn, f1[i] * c);
            }
            const size_t q_off = q_layout_bthd
                ? (((static_cast<size_t>(b) * S_new + s) * H + h) * Dh + d0)
                : (((static_cast<size_t>(b) * H + h) * S_new + s) * Dh + d0);
            store_bf16x8(Q_out + q_off, encode_bf16x8(o0));
            store_bf16x8(Q_out + q_off + half, encode_bf16x8(o1));
        }

        if (kv_valid) {
            for (int idx = threadIdx.x; idx < total_k_vec; idx += blockDim.x) {
                const int h = idx / half_vec;
                const int dv = idx - h * half_vec;
                const int d0 = dv << 3;
                const __nv_bfloat16* ksrc = row + q_dim + h * Dh + d0;
                const __nv_bfloat16* vsrc = row + q_dim + kv_dim + h * Dh + d0;
                const BF16x8 k0 = load_bf16x8_ldg(ksrc);
                const BF16x8 k1 = load_bf16x8_ldg(ksrc + half);
                float kf0[8], kf1[8], ko0[8], ko1[8];
                decode_bf16x8(k0, kf0);
                decode_bf16x8(k1, kf1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float c = s_cos[d0 + i];
                    const float sn = s_sin[d0 + i];
                    ko0[i] = fmaf(kf0[i], c, -kf1[i] * sn);
                    ko1[i] = fmaf(kf0[i], sn, kf1[i] * c);
                }
                const size_t kv_off = ((static_cast<size_t>(b) * Hkv + h) * max_seq + pos) * Dh + d0;
                store_bf16x8(K_cache + kv_off, encode_bf16x8(ko0));
                store_bf16x8(K_cache + kv_off + half, encode_bf16x8(ko1));
                store_bf16x8(V_cache + kv_off, load_bf16x8_ldg(vsrc));
                store_bf16x8(V_cache + kv_off + half, load_bf16x8_ldg(vsrc + half));
            }
        }
    } else {
        const int total_q_pairs = H * half;
        const int total_k_pairs = Hkv * half;

        for (int idx = threadIdx.x; idx < total_q_pairs; idx += blockDim.x) {
            const int h = idx / half;
            const int d = idx - h * half;
            const float c = s_cos[d];
            const float sn = s_sin[d];
            const float x0 = __bfloat162float(row[h * Dh + d]);
            const float x1 = __bfloat162float(row[h * Dh + d + half]);
            const size_t q_off = q_layout_bthd
                ? (((static_cast<size_t>(b) * S_new + s) * H + h) * Dh)
                : (((static_cast<size_t>(b) * H + h) * S_new + s) * Dh);
            Q_out[q_off + d] = __float2bfloat16_rn(fmaf(x0, c, -x1 * sn));
            Q_out[q_off + d + half] = __float2bfloat16_rn(fmaf(x0, sn, x1 * c));
        }

        if (kv_valid) {
            for (int idx = threadIdx.x; idx < total_k_pairs; idx += blockDim.x) {
                const int h = idx / half;
                const int d = idx - h * half;
                const float c = s_cos[d];
                const float sn = s_sin[d];
                const float k0 = __bfloat162float(row[q_dim + h * Dh + d]);
                const float k1 = __bfloat162float(row[q_dim + h * Dh + d + half]);
                const size_t kv_off = ((static_cast<size_t>(b) * Hkv + h) * max_seq + pos) * Dh;
                K_cache[kv_off + d] = __float2bfloat16_rn(fmaf(k0, c, -k1 * sn));
                K_cache[kv_off + d + half] = __float2bfloat16_rn(fmaf(k0, sn, k1 * c));
                V_cache[kv_off + d] = row[q_dim + kv_dim + h * Dh + d];
                V_cache[kv_off + d + half] = row[q_dim + kv_dim + h * Dh + d + half];
            }
        }
    }
}

/* ===========================================================================
 * 2. Split-K GQA-Grouped FlashDecoding Attention (Decode S_new=1)
 *
 *   Stage 1: Loads K/V ONCE per (b, hkv_group, split) with coalesced uint4
 *            loads (16 threads/row for Dh=128, 8 threads/row for Dh=64),
 *            reusing each K/V row across G_TILE in {1,2,3,4} sibling Q heads!
 *            Writes partial (O_part, m_part, l_part) in FP32 (log2 domain),
 *            or writes directly to O_bf16 when num_splits == 1.
 *   Stage 2: Combines exact online softmax across num_splits -> BF16 O_bf16.
 * =========================================================================== */

template <int DH, int G_TILE, int BLOCK_THREADS, bool ALIGNED, bool DIRECT_OUT>
__global__ void k_flash_decode_stage1(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ kv_lens_dev,
    int kv_len_scalar,
    __nv_bfloat16* __restrict__ O_direct,
    float* __restrict__ O_part,
    float* __restrict__ m_part,
    float* __restrict__ l_part,
    int H,
    int Hkv,
    int max_seq,
    int window_size,
    int num_splits,
    int groups_per_kv,
    float scale_log2
) {
    static_assert(DH == 64 || DH == 128, "DH must be 64 or 128");
    static_assert(G_TILE >= 1 && G_TILE <= 4, "G_TILE must be in [1, 4]");
    constexpr int LANE_GROUP = DH / 8;         /* 8 for Dh=64, 16 for Dh=128 */
    constexpr int NUM_GROUPS = BLOCK_THREADS / LANE_GROUP;

    struct __align__(16) SmemDecode {
        float o[NUM_GROUPS][DH];
        float m[NUM_GROUPS];
        float l[NUM_GROUPS];
        float w[NUM_GROUPS];
        float m_tot;
        float l_tot;
    };
    __shared__ SmemDecode smem;

    const int split_idx = blockIdx.x;
    const int q_grp_idx = blockIdx.y;
    const int b = blockIdx.z;

    const int hkv = q_grp_idx / groups_per_kv;
    const int sub_grp = q_grp_idx - hkv * groups_per_kv;
    const int gqa_ratio = H / Hkv;
    const int h_base = hkv * gqa_ratio + sub_grp * G_TILE;

    int kv_len = (kv_lens_dev != nullptr) ? __ldg(kv_lens_dev + b) : kv_len_scalar;
    if (kv_len > max_seq) kv_len = max_seq;
    if (kv_len < 0) kv_len = 0;

    const int k_start = (window_size > 0 && kv_len > window_size) ? (kv_len - window_size) : 0;
    const int valid_len = kv_len - k_start;
    const int chunk = (valid_len + num_splits - 1) / num_splits;
    const int split_beg = k_start + split_idx * chunk;
    const int split_end = (split_beg + chunk < kv_len) ? (split_beg + chunk) : kv_len;

    const int lane = threadIdx.x & 31;
    const int grp_id = threadIdx.x / LANE_GROUP;
    const int sub_lane = lane & (LANE_GROUP - 1);
    const int d_base = sub_lane * 8;
    const uint32_t grp_mask = ((LANE_GROUP == 16) ? 0x0000ffffu : 0x000000ffu)
        << ((lane / LANE_GROUP) * LANE_GROUP);

    if (split_beg >= split_end) {
        if constexpr (!DIRECT_OUT) {
            if (threadIdx.x < G_TILE) {
                const int h = h_base + threadIdx.x;
                const size_t ml_idx = (static_cast<size_t>(b) * H + h) * num_splits + split_idx;
                m_part[ml_idx] = -FLT_MAX;
                l_part[ml_idx] = 0.0f;
            }
        } else {
            for (int d = threadIdx.x; d < G_TILE * DH; d += BLOCK_THREADS) {
                const int g = d / DH;
                const int dd = d - g * DH;
                O_direct[(static_cast<size_t>(b) * H + h_base + g) * DH + dd] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    float q_reg[G_TILE][8];
    float o_acc[G_TILE][8];
    float m_run[G_TILE];
    float l_run[G_TILE];

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(b) * H + h_base + g) * DH + d_base;
        if constexpr (ALIGNED) {
            const BF16x8 qv = load_bf16x8_ldg(q_ptr);
            decode_bf16x8(qv, q_reg[g]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) q_reg[g][i] = __bfloat162float(__ldg(q_ptr + i));
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_reg[g][i] *= scale_log2;
            o_acc[g][i] = 0.0f;
        }
        m_run[g] = -FLT_MAX;
        l_run[g] = 0.0f;
    }

    const __nv_bfloat16* k_head = K_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_seq * DH + d_base;
    const __nv_bfloat16* v_head = V_cache + (static_cast<size_t>(b) * Hkv + hkv) * max_seq * DH + d_base;

    for (int k = split_beg + grp_id; k < split_end; k += NUM_GROUPS) {
        float kf[8], vf[8];
        const __nv_bfloat16* k_ptr = k_head + static_cast<size_t>(k) * DH;
        const __nv_bfloat16* v_ptr = v_head + static_cast<size_t>(k) * DH;
        if constexpr (ALIGNED) {
            const BF16x8 kv = load_bf16x8_ldg(k_ptr);
            const BF16x8 vv = load_bf16x8_ldg(v_ptr);
            decode_bf16x8(kv, kf);
            decode_bf16x8(vv, vf);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kf[i] = __bfloat162float(__ldg(k_ptr + i));
                vf[i] = __bfloat162float(__ldg(v_ptr + i));
            }
        }

        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
            float dot = fmaf(q_reg[g][0], kf[0], 0.0f);
            dot = fmaf(q_reg[g][1], kf[1], dot);
            dot = fmaf(q_reg[g][2], kf[2], dot);
            dot = fmaf(q_reg[g][3], kf[3], dot);
            dot = fmaf(q_reg[g][4], kf[4], dot);
            dot = fmaf(q_reg[g][5], kf[5], dot);
            dot = fmaf(q_reg[g][6], kf[6], dot);
            dot = fmaf(q_reg[g][7], kf[7], dot);

            #pragma unroll
            for (int off = LANE_GROUP / 2; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(grp_mask, dot, off);
            }

            if (l_run[g] == 0.0f) {
                m_run[g] = dot;
                l_run[g] = 1.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) o_acc[g][i] = vf[i];
            } else if (dot > m_run[g]) {
                const float alpha = fast_exp2f(m_run[g] - dot);
                m_run[g] = dot;
                l_run[g] = fmaf(l_run[g], alpha, 1.0f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o_acc[g][i] = fmaf(o_acc[g][i], alpha, vf[i]);
                }
            } else {
                const float p = fast_exp2f(dot - m_run[g]);
                l_run[g] += p;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o_acc[g][i] = fmaf(o_acc[g][i], 1.0f, p * vf[i]);
                }
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
        if (sub_lane == 0) {
            smem.m[grp_id] = m_run[g];
            smem.l[grp_id] = l_run[g];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem.o[grp_id][d_base + i] = o_acc[g][i];
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            float m_tot = -FLT_MAX;
            bool has_any = false;
            #pragma unroll
            for (int r = 0; r < NUM_GROUPS; ++r) {
                if (smem.l[r] > 0.0f) {
                    if (!has_any || smem.m[r] > m_tot) {
                        m_tot = smem.m[r];
                        has_any = true;
                    }
                }
            }
            float l_tot = 0.0f;
            #pragma unroll
            for (int r = 0; r < NUM_GROUPS; ++r) {
                if (smem.l[r] > 0.0f) {
                    const float wr = fast_exp2f(smem.m[r] - m_tot);
                    smem.w[r] = wr;
                    l_tot = fmaf(smem.l[r], wr, l_tot);
                } else {
                    smem.w[r] = 0.0f;
                }
            }
            smem.m_tot = has_any ? m_tot : -FLT_MAX;
            smem.l_tot = l_tot;
        }
        __syncthreads();

        const int h = h_base + g;
        if constexpr (DIRECT_OUT) {
            const float inv_l = (smem.l_tot > 0.0f) ? (1.0f / smem.l_tot) : 0.0f;
            if (threadIdx.x < DH) {
                float acc = 0.0f;
                #pragma unroll
                for (int r = 0; r < NUM_GROUPS; ++r) {
                    const float wr = smem.w[r];
                    if (wr != 0.0f) acc = fmaf(smem.o[r][threadIdx.x], wr, acc);
                }
                O_direct[(static_cast<size_t>(b) * H + h) * DH + threadIdx.x] =
                    __float2bfloat16_rn(acc * inv_l);
            }
        } else {
            const size_t ml_idx = (static_cast<size_t>(b) * H + h) * num_splits + split_idx;
            if (threadIdx.x == 0) {
                m_part[ml_idx] = smem.m_tot;
                l_part[ml_idx] = smem.l_tot;
            }
            if (threadIdx.x < DH) {
                float acc = 0.0f;
                #pragma unroll
                for (int r = 0; r < NUM_GROUPS; ++r) {
                    const float wr = smem.w[r];
                    if (wr != 0.0f) acc = fmaf(smem.o[r][threadIdx.x], wr, acc);
                }
                O_part[ml_idx * DH + threadIdx.x] = acc;
            }
        }
        if (g + 1 < G_TILE) {
            __syncthreads();
        }
    }
}

template <int DH>
__global__ void k_flash_decode_stage2(
    const float* __restrict__ O_part,
    const float* __restrict__ m_part,
    const float* __restrict__ l_part,
    __nv_bfloat16* __restrict__ O_out,
    int H,
    int num_splits
) {
    constexpr int kCacheSplits = 128;
    __shared__ float s_w[kCacheSplits];
    __shared__ float s_m_glob;
    __shared__ float s_inv_l;

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int bh = b * H + h;
    const int d = threadIdx.x;

    const float* m_row = m_part + static_cast<size_t>(bh) * num_splits;
    const float* l_row = l_part + static_cast<size_t>(bh) * num_splits;
    const float* o_base = O_part + static_cast<size_t>(bh) * num_splits * DH;

    if (threadIdx.x < 32) {
        float m_loc = -FLT_MAX;
        bool any_loc = false;
        for (int s = threadIdx.x; s < num_splits; s += 32) {
            const float ls = __ldg(l_row + s);
            if (ls > 0.0f) {
                const float ms = __ldg(m_row + s);
                if (!any_loc || ms > m_loc) {
                    m_loc = ms;
                    any_loc = true;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m_loc, off);
            const int oany = __shfl_xor_sync(0xffffffffu, any_loc ? 1 : 0, off);
            if (oany && (!any_loc || om > m_loc)) {
                m_loc = om;
                any_loc = true;
            }
        }
        const float m_glob = any_loc ? m_loc : -FLT_MAX;
        if (threadIdx.x == 0) s_m_glob = m_glob;

        float l_loc = 0.0f;
        for (int s = threadIdx.x; s < num_splits; s += 32) {
            const float ls = __ldg(l_row + s);
            float ws = 0.0f;
            if (ls > 0.0f && any_loc) {
                ws = fast_exp2f(__ldg(m_row + s) - m_glob);
                l_loc = fmaf(ls, ws, l_loc);
            }
            if (s < kCacheSplits) s_w[s] = ws;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_loc += __shfl_xor_sync(0xffffffffu, l_loc, off);
        }
        if (threadIdx.x == 0) {
            s_inv_l = (l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
        }
    }
    __syncthreads();

    if (d < DH) {
        const float m_glob = s_m_glob;
        const float inv_l = s_inv_l;
        float acc = 0.0f;
        const int lim_cached = (num_splits < kCacheSplits) ? num_splits : kCacheSplits;
        for (int s = 0; s < lim_cached; ++s) {
            const float ws = s_w[s];
            if (ws != 0.0f) {
                acc = fmaf(__ldg(o_base + static_cast<size_t>(s) * DH + d), ws, acc);
            }
        }
        for (int s = kCacheSplits; s < num_splits; ++s) {
            const float ls = __ldg(l_row + s);
            if (ls > 0.0f) {
                const float ws = fast_exp2f(__ldg(m_row + s) - m_glob);
                acc = fmaf(__ldg(o_base + static_cast<size_t>(s) * DH + d), ws, acc);
            }
        }
        O_out[static_cast<size_t>(bh) * DH + d] = __float2bfloat16_rn(acc * inv_l);
    }
}

template <int DH, int G_TILE>
static inline void launch_flash_decode_typed(
    cudaStream_t s,
    const __nv_bfloat16* Q,
    const __nv_bfloat16* K,
    const __nv_bfloat16* V,
    const int32_t* kv_lens_dev,
    int kv_len_scalar,
    __nv_bfloat16* O_bf16,
    float* O_part,
    float* m_part,
    float* l_part,
    int B,
    int H,
    int Hkv,
    int max_seq,
    int window_size,
    int num_splits,
    bool aligned,
    float scale_log2
) {
    const int groups_per_kv = (H / Hkv) / G_TILE;
    const dim3 grid(num_splits, Hkv * groups_per_kv, B);
    if (num_splits == 1) {
        if (aligned) {
            k_flash_decode_stage1<DH, G_TILE, 128, true, true><<<grid, 128, 0, s>>>(
                Q, K, V, kv_lens_dev, kv_len_scalar, O_bf16,
                nullptr, nullptr, nullptr, H, Hkv, max_seq, window_size, 1, groups_per_kv, scale_log2
            );
        } else {
            k_flash_decode_stage1<DH, G_TILE, 128, false, true><<<grid, 128, 0, s>>>(
                Q, K, V, kv_lens_dev, kv_len_scalar, O_bf16,
                nullptr, nullptr, nullptr, H, Hkv, max_seq, window_size, 1, groups_per_kv, scale_log2
            );
        }
    } else {
        if (aligned) {
            k_flash_decode_stage1<DH, G_TILE, 128, true, false><<<grid, 128, 0, s>>>(
                Q, K, V, kv_lens_dev, kv_len_scalar, nullptr,
                O_part, m_part, l_part, H, Hkv, max_seq, window_size, num_splits, groups_per_kv, scale_log2
            );
        } else {
            k_flash_decode_stage1<DH, G_TILE, 128, false, false><<<grid, 128, 0, s>>>(
                Q, K, V, kv_lens_dev, kv_len_scalar, nullptr,
                O_part, m_part, l_part, H, Hkv, max_seq, window_size, num_splits, groups_per_kv, scale_log2
            );
        }
        const dim3 grid2(H, B);
        k_flash_decode_stage2<DH><<<grid2, DH, 0, s>>>(O_part, m_part, l_part, O_bf16, H, num_splits);
    }
}

/* ===========================================================================
 * 3. Fused Softcap + Log-Softmax + Greedy / Exact Radix Top-K + Top-P + Philox
 *    Zero global scratch, zero dynamic malloc, zero spills!
 * =========================================================================== */

template <int BLOCK_THREADS>
__global__ void k_sample_greedy(
    const __nv_bfloat16* __restrict__ logits,
    uint32_t* __restrict__ out_tok,
    float* __restrict__ out_logp,
    int V,
    float softcap,
    float inv_sc,
    float inv_temp,
    int aligned16
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float s_val[NUM_WARPS];
    __shared__ uint32_t s_idx[NUM_WARPS];
    __shared__ float s_m[NUM_WARPS];
    __shared__ float s_s[NUM_WARPS];

    const int b = blockIdx.x;
    const __nv_bfloat16* row = logits + static_cast<size_t>(b) * V;
    const bool need_logp = (out_logp != nullptr);

    float best_val = -FLT_MAX;
    uint32_t best_idx = 0u;
    float m_loc = -FLT_MAX;
    float s_loc = 0.0f;

    if (aligned16) {
        const int n8 = V >> 3;
        for (int vi = threadIdx.x; vi < n8; vi += BLOCK_THREADS) {
            const BF16x8 vec = load_bf16x8_ldg(row + (vi << 3));
            float f[8];
            decode_bf16x8(vec, f);
            const uint32_t base_idx = static_cast<uint32_t>(vi << 3);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float cv = apply_softcap(f[e], softcap, inv_sc);
                argmax_merge(best_val, best_idx, cv, base_idx + e);
                if (need_logp) {
                    online_add_exp2(m_loc, s_loc, cv * inv_temp * kLog2e);
                }
            }
        }
        const int tail_start = n8 << 3;
        for (int i = tail_start + threadIdx.x; i < V; i += BLOCK_THREADS) {
            const float cv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc);
            argmax_merge(best_val, best_idx, cv, static_cast<uint32_t>(i));
            if (need_logp) {
                online_add_exp2(m_loc, s_loc, cv * inv_temp * kLog2e);
            }
        }
    } else {
        for (int i = threadIdx.x; i < V; i += BLOCK_THREADS) {
            const float cv = apply_softcap(__bfloat162float(__ldg(row + i)), softcap, inv_sc);
            argmax_merge(best_val, best_idx, cv, static_cast<uint32_t>(i));
            if (need_logp) {
                online_add_exp2(m_loc, s_loc, cv * inv_temp * kLog2e);
            }
        }
    }

    warp_reduce_argmax(best_val, best_idx);
    if (need_logp) warp_reduce_online_exp2(m_loc, s_loc);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
        if (need_logp) {
            s_m[warp] = m_loc;
            s_s[warp] = s_loc;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < NUM_WARPS) ? s_val[lane] : -FLT_MAX;
        uint32_t bi = (lane < NUM_WARPS) ? s_idx[lane] : UINT32_MAX;
        warp_reduce_argmax(bv, bi);
        if (need_logp) {
            float bm = (lane < NUM_WARPS) ? s_m[lane] : -FLT_MAX;
            float bs = (lane < NUM_WARPS) ? s_s[lane] : 0.0f;
            warp_reduce_online_exp2(bm, bs);
            if (lane == 0) {
                const float lse_nat = (bm + log2f(fmaxf(bs, 1e-38f))) * kLn2;
                out_logp[b] = bv * inv_temp - lse_nat;
            }
        }
        if (lane == 0) {
            out_tok[b] = bi;
        }
    }
}

template <int BLOCK_THREADS>
__global__ void k_sample_top_k_p_exact(
    const __nv_bfloat16* __restrict__ logits,
    uint32_t* __restrict__ out_tok,
    float* __restrict__ out_logp,
    int V,
    float softcap,
    float inv_sc,
    float inv_temp,
    int top_k,
    float top_p,
    uint64_t rng_seed,
    uint32_t step_idx,
    int aligned16
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    struct __align__(16) SmemSample {
        uint32_t whist[NUM_WARPS][256];
        uint32_t hist[256];
        uint32_t warp_tie[NUM_WARPS];
        float    m_warp[NUM_WARPS];
        float    s_warp[NUM_WARPS];
        float    cand_val[kMaxTopK];
        uint32_t cand_idx[kMaxTopK];
        float    cand_prob[kMaxTopK];
        uint32_t hi_star;
        uint32_t lo_star;
        uint32_t gt_hi;
        uint32_t gt_lo;
        uint32_t need_eq;
        uint32_t need_ties;
        uint32_t total_ties;
        uint32_t gt_cursor;
        uint32_t tie_rem;
        uint32_t tie_cursor;
        uint32_t tile_has_tie;
        float    lse_nat;
    };
    __shared__ SmemSample smem;

    const int b = blockIdx.x;
    const __nv_bfloat16* row = logits + static_cast<size_t>(b) * V;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool need_logp = (out_logp != nullptr);
    const int n8 = V >> 3;
    const int tail_start = n8 << 3;

    /* Zero per-warp MSB histogram */
    for (int i = tid; i < NUM_WARPS * 256; i += BLOCK_THREADS) {
        reinterpret_cast<uint32_t*>(smem.whist)[i] = 0u;
    }
    __syncthreads();

    /* Pass 1: Build MSB histogram of order-preserving BF16 + optional exact online softmax */
    float m_loc = -FLT_MAX;
    float s_loc = 0.0f;

    if (aligned16) {
        for (int vi = tid; vi < n8; vi += BLOCK_THREADS) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + (vi << 3)));
            uint16_t u[8];
            std::memcpy(u, &raw, sizeof(raw));
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t key = bf16_to_ordered_u16(u[e]);
                atomicAdd(&smem.whist[warp][key >> 8], 1u);
            }
            if (need_logp) {
                BF16x8 vec;
                std::memcpy(&vec, &raw, sizeof(raw));
                float f[8];
                decode_bf16x8(vec, f);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float sv = apply_softcap(f[e], softcap, inv_sc) * inv_temp;
                    online_add_exp2(m_loc, s_loc, sv * kLog2e);
                }
            }
        }
        for (int i = tail_start + tid; i < V; i += BLOCK_THREADS) {
            const __nv_bfloat16 bv = __ldg(row + i);
            const uint16_t u = __bfloat16_as_ushort(bv);
            const uint16_t key = bf16_to_ordered_u16(u);
            atomicAdd(&smem.whist[warp][key >> 8], 1u);
            if (need_logp) {
                const float sv = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                online_add_exp2(m_loc, s_loc, sv * kLog2e);
            }
        }
    } else {
        for (int i = tid; i < V; i += BLOCK_THREADS) {
            const __nv_bfloat16 bv = __ldg(row + i);
            const uint16_t u = __bfloat16_as_ushort(bv);
            const uint16_t key = bf16_to_ordered_u16(u);
            atomicAdd(&smem.whist[warp][key >> 8], 1u);
            if (need_logp) {
                const float sv = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                online_add_exp2(m_loc, s_loc, sv * kLog2e);
            }
        }
    }

    if (need_logp) {
        warp_reduce_online_exp2(m_loc, s_loc);
        if (lane == 0) {
            smem.m_warp[warp] = m_loc;
            smem.s_warp[warp] = s_loc;
        }
    }
    __syncthreads();

    /* Reduce MSB histogram across warps */
    if (tid < 256) {
        uint32_t sum = 0u;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            sum += smem.whist[w][tid];
        }
        smem.hist[tid] = sum;
    }
    if (need_logp && warp == 0) {
        float bm = (lane < NUM_WARPS) ? smem.m_warp[lane] : -FLT_MAX;
        float bs = (lane < NUM_WARPS) ? smem.s_warp[lane] : 0.0f;
        warp_reduce_online_exp2(bm, bs);
        if (lane == 0) {
            smem.lse_nat = (bm + log2f(fmaxf(bs, 1e-38f))) * kLn2;
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        uint32_t hi_s = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint32_t c = smem.hist[bin];
            if (cum + c >= static_cast<uint32_t>(top_k)) {
                hi_s = static_cast<uint32_t>(bin);
                break;
            }
            cum += c;
        }
        smem.hi_star = hi_s;
        smem.gt_hi = cum;
        smem.need_eq = static_cast<uint32_t>(top_k) - cum;
        smem.gt_cursor = 0u;
    }
    __syncthreads();

    /* Zero per-warp LSB histogram */
    for (int i = tid; i < NUM_WARPS * 256; i += BLOCK_THREADS) {
        reinterpret_cast<uint32_t*>(smem.whist)[i] = 0u;
    }
    __syncthreads();

    const uint32_t hi_star = smem.hi_star;
    const uint32_t gt_hi = smem.gt_hi;

    /* Pass 2: Build LSB histogram for (hi == hi_star) AND collect all (hi > hi_star) (< top_k!) */
    if (aligned16) {
        for (int vi = tid; vi < n8; vi += BLOCK_THREADS) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + (vi << 3)));
            uint16_t u[8];
            std::memcpy(u, &raw, sizeof(raw));
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t key = bf16_to_ordered_u16(u[e]);
                const uint32_t hi = static_cast<uint32_t>(key >> 8);
                if (hi > hi_star) {
                    const uint32_t slot = atomicAdd(&smem.gt_cursor, 1u);
                    const float fv = __bfloat162float(__ushort_as_bfloat16(u[e]));
                    smem.cand_val[slot] = apply_softcap(fv, softcap, inv_sc) * inv_temp;
                    smem.cand_idx[slot] = static_cast<uint32_t>((vi << 3) + e);
                } else if (hi == hi_star) {
                    atomicAdd(&smem.whist[warp][key & 0xffu], 1u);
                }
            }
        }
        for (int i = tail_start + tid; i < V; i += BLOCK_THREADS) {
            const __nv_bfloat16 bv = __ldg(row + i);
            const uint16_t u = __bfloat16_as_ushort(bv);
            const uint16_t key = bf16_to_ordered_u16(u);
            const uint32_t hi = static_cast<uint32_t>(key >> 8);
            if (hi > hi_star) {
                const uint32_t slot = atomicAdd(&smem.gt_cursor, 1u);
                smem.cand_val[slot] = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                smem.cand_idx[slot] = static_cast<uint32_t>(i);
            } else if (hi == hi_star) {
                atomicAdd(&smem.whist[warp][key & 0xffu], 1u);
            }
        }
    } else {
        for (int i = tid; i < V; i += BLOCK_THREADS) {
            const __nv_bfloat16 bv = __ldg(row + i);
            const uint16_t u = __bfloat16_as_ushort(bv);
            const uint16_t key = bf16_to_ordered_u16(u);
            const uint32_t hi = static_cast<uint32_t>(key >> 8);
            if (hi > hi_star) {
                const uint32_t slot = atomicAdd(&smem.gt_cursor, 1u);
                smem.cand_val[slot] = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                smem.cand_idx[slot] = static_cast<uint32_t>(i);
            } else if (hi == hi_star) {
                atomicAdd(&smem.whist[warp][key & 0xffu], 1u);
            }
        }
    }
    __syncthreads();

    if (tid < 256) {
        uint32_t sum = 0u;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            sum += smem.whist[w][tid];
        }
        smem.hist[tid] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cum = 0u;
        uint32_t lo_s = 0u;
        uint32_t tot_t = 0u;
        const uint32_t need_eq = smem.need_eq;
        for (int bin = 255; bin >= 0; --bin) {
            const uint32_t c = smem.hist[bin];
            if (cum + c >= need_eq) {
                lo_s = static_cast<uint32_t>(bin);
                tot_t = c;
                break;
            }
            cum += c;
        }
        smem.lo_star = lo_s;
        smem.gt_lo = cum;
        smem.need_ties = need_eq - cum;
        smem.total_ties = tot_t;
        smem.gt_cursor = gt_hi;
        smem.tie_cursor = gt_hi + cum;
        smem.tie_rem = need_eq - cum;
    }
    __syncthreads();

    const uint16_t key_star = static_cast<uint16_t>((hi_star << 8) | smem.lo_star);
    const bool collect_ties_fast = (smem.total_ties == smem.need_ties);
    const uint32_t tie_base_slot = gt_hi + smem.gt_lo;

    /* Pass 3a: Collect all (hi == hi_star && lo > lo_star) — and ties if exact count matches */
    if (smem.gt_lo > 0u || collect_ties_fast) {
        if (aligned16) {
            for (int vi = tid; vi < n8; vi += BLOCK_THREADS) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + (vi << 3)));
                uint16_t u[8];
                std::memcpy(u, &raw, sizeof(raw));
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint16_t key = bf16_to_ordered_u16(u[e]);
                    if ((key >> 8) == hi_star && key > key_star) {
                        const uint32_t slot = atomicAdd(&smem.gt_cursor, 1u);
                        const float fv = __bfloat162float(__ushort_as_bfloat16(u[e]));
                        smem.cand_val[slot] = apply_softcap(fv, softcap, inv_sc) * inv_temp;
                        smem.cand_idx[slot] = static_cast<uint32_t>((vi << 3) + e);
                    } else if (collect_ties_fast && key == key_star) {
                        const uint32_t slot = atomicAdd(&smem.tie_cursor, 1u);
                        const float fv = __bfloat162float(__ushort_as_bfloat16(u[e]));
                        smem.cand_val[slot] = apply_softcap(fv, softcap, inv_sc) * inv_temp;
                        smem.cand_idx[slot] = static_cast<uint32_t>((vi << 3) + e);
                    }
                }
            }
            for (int i = tail_start + tid; i < V; i += BLOCK_THREADS) {
                const __nv_bfloat16 bv = __ldg(row + i);
                const uint16_t key = bf16_to_ordered_u16(__bfloat16_as_ushort(bv));
                if ((key >> 8) == hi_star && key > key_star) {
                    const uint32_t slot = atomicAdd(&smem.gt_cursor, 1u);
                    smem.cand_val[slot] = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                    smem.cand_idx[slot] = static_cast<uint32_t>(i);
                } else if (collect_ties_fast && key == key_star) {
                    const uint32_t slot = atomicAdd(&smem.tie_cursor, 1u);
                    smem.cand_val[slot] = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                    smem.cand_idx[slot] = static_cast<uint32_t>(i);
                }
            }
        } else {
            for (int i = tid; i < V; i += BLOCK_THREADS) {
                const __nv_bfloat16 bv = __ldg(row + i);
                const uint16_t key = bf16_to_ordered_u16(__bfloat16_as_ushort(bv));
                if ((key >> 8) == hi_star && key > key_star) {
                    const uint32_t slot = atomicAdd(&smem.gt_cursor, 1u);
                    smem.cand_val[slot] = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                    smem.cand_idx[slot] = static_cast<uint32_t>(i);
                } else if (collect_ties_fast && key == key_star) {
                    const uint32_t slot = atomicAdd(&smem.tie_cursor, 1u);
                    smem.cand_val[slot] = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                    smem.cand_idx[slot] = static_cast<uint32_t>(i);
                }
            }
        }
        __syncthreads();
    }

    /* Pass 3b: Exact deterministic ascending-index tie collection when total_ties > need_ties */
    if (!collect_ties_fast) {
        if (aligned16) {
            for (int base = 0; base < n8; base += BLOCK_THREADS) {
                const uint32_t rem = smem.tie_rem;
                if (rem == 0u) break;
                if (tid == 0) smem.tile_has_tie = 0u;
                __syncthreads();

                const int vi = base + tid;
                uint16_t u[8];
                uint32_t match_mask = 0u;
                uint32_t local_cnt = 0u;
                if (vi < n8) {
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + (vi << 3)));
                    std::memcpy(u, &raw, sizeof(raw));
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (bf16_to_ordered_u16(u[e]) == key_star) {
                            match_mask |= (1u << e);
                            ++local_cnt;
                        }
                    }
                    if (local_cnt > 0u) atomicOr(&smem.tile_has_tie, 1u);
                }
                __syncthreads();

                if (smem.tile_has_tie == 0u) {
                    __syncthreads();
                    continue;
                }

                uint32_t wsum = local_cnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const uint32_t prev = __shfl_up_sync(0xffffffffu, wsum, off);
                    if (lane >= off) wsum += prev;
                }
                if (lane == 31) smem.warp_tie[warp] = wsum;
                __syncthreads();

                if (warp == 0) {
                    uint32_t wt = (lane < NUM_WARPS) ? smem.warp_tie[lane] : 0u;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const uint32_t prev = __shfl_up_sync(0xffffffffu, wt, off);
                        if (lane >= off) wt += prev;
                    }
                    if (lane < NUM_WARPS) smem.warp_tie[lane] = wt;
                }
                __syncthreads();

                const uint32_t warp_off = (warp > 0) ? smem.warp_tie[warp - 1] : 0u;
                const uint32_t thr_off = warp_off + wsum - local_cnt;
                const uint32_t tile_tot = smem.warp_tie[NUM_WARPS - 1];
                const uint32_t taken = (tile_tot < rem) ? tile_tot : rem;
                const uint32_t written_so_far = tie_base_slot + (smem.need_ties - rem);

                if (local_cnt > 0u && thr_off < rem) {
                    uint32_t k_off = thr_off;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if ((match_mask & (1u << e)) != 0u && k_off < rem) {
                            const float fv = __bfloat162float(__ushort_as_bfloat16(u[e]));
                            const uint32_t dst = written_so_far + k_off;
                            smem.cand_val[dst] = apply_softcap(fv, softcap, inv_sc) * inv_temp;
                            smem.cand_idx[dst] = static_cast<uint32_t>((vi << 3) + e);
                            ++k_off;
                        }
                    }
                }
                __syncthreads();
                if (tid == 0) smem.tie_rem = rem - taken;
                __syncthreads();
            }
            if (tid == 0 && smem.tie_rem > 0u) {
                uint32_t rem = smem.tie_rem;
                uint32_t dst = tie_base_slot + (smem.need_ties - rem);
                for (int i = tail_start; i < V && rem > 0u; ++i) {
                    const __nv_bfloat16 bv = __ldg(row + i);
                    if (bf16_to_ordered_u16(__bfloat16_as_ushort(bv)) == key_star) {
                        smem.cand_val[dst] = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                        smem.cand_idx[dst] = static_cast<uint32_t>(i);
                        ++dst;
                        --rem;
                    }
                }
            }
        } else if (tid == 0) {
            uint32_t rem = smem.tie_rem;
            uint32_t dst = tie_base_slot;
            for (int i = 0; i < V && rem > 0u; ++i) {
                const __nv_bfloat16 bv = __ldg(row + i);
                if (bf16_to_ordered_u16(__bfloat16_as_ushort(bv)) == key_star) {
                    smem.cand_val[dst] = apply_softcap(__bfloat162float(bv), softcap, inv_sc) * inv_temp;
                    smem.cand_idx[dst] = static_cast<uint32_t>(i);
                    ++dst;
                    --rem;
                }
            }
        }
        __syncthreads();
    }

    /* Pad unused slots [top_k .. 64) for branch-free 64-element parallel bitonic sort */
    if (tid < kMaxTopK && tid >= top_k) {
        smem.cand_val[tid] = -FLT_MAX;
        smem.cand_idx[tid] = UINT32_MAX;
    }
    __syncthreads();

    /* Block-synchronized 64-element bitonic sort: descending score, tie-break ascending idx */
    for (int k = 2; k <= kMaxTopK; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < kMaxTopK) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const float va = smem.cand_val[tid];
                    const uint32_t ia = smem.cand_idx[tid];
                    const float vb = smem.cand_val[ixj];
                    const uint32_t ib = smem.cand_idx[ixj];
                    const bool desc = ((tid & k) == 0);
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (desc ? (!a_better) : a_better) {
                        smem.cand_val[tid] = vb;
                        smem.cand_idx[tid] = ib;
                        smem.cand_val[ixj] = va;
                        smem.cand_idx[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    /* Softmax over Top-K + Top-P nucleus cutoff + deterministic Philox-4x32-10 draw */
    if (tid == 0) {
        const float m_k = smem.cand_val[0];
        float sum_k = 0.0f;
        for (int i = 0; i < top_k; ++i) {
            const float w = fast_exp2f((smem.cand_val[i] - m_k) * kLog2e);
            smem.cand_prob[i] = w;
            sum_k += w;
        }
        const float inv_sum_k = 1.0f / fmaxf(sum_k, 1e-38f);
        for (int i = 0; i < top_k; ++i) {
            smem.cand_prob[i] *= inv_sum_k;
        }

        const float tp = fminf(fmaxf(top_p, 0.0f), 1.0f);
        int cutoff = 1;
        float nuc_sum = smem.cand_prob[0];
        if (tp > 0.0f) {
            float cum = 0.0f;
            cutoff = top_k;
            for (int i = 0; i < top_k; ++i) {
                cum += smem.cand_prob[i];
                if (cum >= tp) {
                    cutoff = i + 1;
                    break;
                }
            }
            nuc_sum = cum;
        }

        const uint4 ctr = make_uint4(static_cast<uint32_t>(b), step_idx, 0x9e3779b9u, 0x243f6a88u);
        const uint2 key = make_uint2(static_cast<uint32_t>(rng_seed & 0xffffffffu),
                                     static_cast<uint32_t>(rng_seed >> 32));
        const uint4 rnd = philox4x32_10(ctr, key);
        const float u = static_cast<float>(rnd.x >> 8) * (1.0f / 16777216.0f);
        const float target = u * nuc_sum;

        float cdf = 0.0f;
        int chosen = cutoff - 1;
        for (int i = 0; i < cutoff; ++i) {
            cdf += smem.cand_prob[i];
            if (cdf > target) {
                chosen = i;
                break;
            }
        }

        out_tok[b] = smem.cand_idx[chosen];
        if (need_logp) {
            out_logp[b] = smem.cand_val[chosen] - smem.lse_nat;
        }
    }
}

/* ===========================================================================
 * 4. Increment per-sequence device position / kv_len counters by +1
 * =========================================================================== */

__global__ void k_infer_advance_pos(int32_t* __restrict__ pos_dev, int32_t* __restrict__ kv_len_dev, int B) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B) {
        if (pos_dev != nullptr) pos_dev[i] += 1;
        if (kv_len_dev != nullptr) kv_len_dev[i] += 1;
    }
}

/* ===========================================================================
 * 5. Prefill KV-Cache Gather (BF16) & Dequant Gather (FP8 E4M3FN -> BF16)
 *    Guarantees prefill attends to the EXACT same RoPE'd / quantized KV
 *    values that incremental FlashDecoding reads from the KV cache.
 * =========================================================================== */

template <bool VEC16>
__global__ void k_kv_cache_gather_bf16(
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    __nv_bfloat16* __restrict__ K_out,
    __nv_bfloat16* __restrict__ V_out,
    int B,
    int Hkv,
    int T,
    int max_seq,
    int Dh
) {
    const int bh = blockIdx.y;
    const int t = blockIdx.x;
    if (bh >= B * Hkv || t >= T) return;

    const size_t src_row = (static_cast<size_t>(bh) * max_seq + t) * Dh;
    const size_t dst_row = (static_cast<size_t>(bh) * T + t) * Dh;

    if constexpr (VEC16) {
        const int dh8 = Dh >> 3;
        for (int d8 = threadIdx.x; d8 < dh8; d8 += blockDim.x) {
            const int d = d8 << 3;
            store_bf16x8(K_out + dst_row + d, load_bf16x8_ldg(K_cache + src_row + d));
            store_bf16x8(V_out + dst_row + d, load_bf16x8_ldg(V_cache + src_row + d));
        }
    } else {
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            K_out[dst_row + d] = __ldg(K_cache + src_row + d);
            V_out[dst_row + d] = __ldg(V_cache + src_row + d);
        }
    }
}

__device__ __forceinline__ float2 dequant_fp8x2_to_float2(uint16_t raw_x2) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw_x2), __NV_E4M3
    );
    __half2 h2;
    std::memcpy(&h2, &hr, sizeof(h2));
    return __half22float2(h2);
}

__device__ __forceinline__ BF16x8 dequant_fp8x8_to_bf16x8(uint2 raw, float scale) {
    const float2 f0 = dequant_fp8x2_to_float2(static_cast<uint16_t>(raw.x & 0xffffu));
    const float2 f1 = dequant_fp8x2_to_float2(static_cast<uint16_t>(raw.x >> 16));
    const float2 f2 = dequant_fp8x2_to_float2(static_cast<uint16_t>(raw.y & 0xffffu));
    const float2 f3 = dequant_fp8x2_to_float2(static_cast<uint16_t>(raw.y >> 16));
    BF16x8 out;
    out.p[0] = __floats2bfloat162_rn(f0.x * scale, f0.y * scale);
    out.p[1] = __floats2bfloat162_rn(f1.x * scale, f1.y * scale);
    out.p[2] = __floats2bfloat162_rn(f2.x * scale, f2.y * scale);
    out.p[3] = __floats2bfloat162_rn(f3.x * scale, f3.y * scale);
    return out;
}

template <bool VEC8>
__global__ void k_kv_cache_dequant_fp8_to_bf16(
    const uint8_t* __restrict__ K_cache,
    const float* __restrict__ K_scales,
    const uint8_t* __restrict__ V_cache,
    const float* __restrict__ V_scales,
    __nv_bfloat16* __restrict__ K_out,
    __nv_bfloat16* __restrict__ V_out,
    int B,
    int Hkv,
    int T,
    int max_seq,
    int Dh
) {
    const int bh = blockIdx.y;
    const int t = blockIdx.x;
    if (bh >= B * Hkv || t >= T) return;

    const size_t scl_idx = static_cast<size_t>(bh) * max_seq + t;
    const float k_scl = __ldg(K_scales + scl_idx);
    const float v_scl = __ldg(V_scales + scl_idx);
    const size_t src_row = scl_idx * Dh;
    const size_t dst_row = (static_cast<size_t>(bh) * T + t) * Dh;

    if constexpr (VEC8) {
        const int dh8 = Dh >> 3;
        for (int d8 = threadIdx.x; d8 < dh8; d8 += blockDim.x) {
            const int d = d8 << 3;
            const uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(K_cache + src_row + d));
            const uint2 v_raw = __ldg(reinterpret_cast<const uint2*>(V_cache + src_row + d));
            store_bf16x8(K_out + dst_row + d, dequant_fp8x8_to_bf16x8(k_raw, k_scl));
            store_bf16x8(V_out + dst_row + d, dequant_fp8x8_to_bf16x8(v_raw, v_scl));
        }
    } else {
        for (int d = threadIdx.x; d < Dh; d += blockDim.x) {
            const __half_raw khr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(__ldg(K_cache + src_row + d)), __NV_E4M3);
            const __half_raw vhr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(__ldg(V_cache + src_row + d)), __NV_E4M3);
            __half kh, vh;
            std::memcpy(&kh, &khr, sizeof(kh));
            std::memcpy(&vh, &vhr, sizeof(vh));
            K_out[dst_row + d] = __float2bfloat16_rn(__half2float(kh) * k_scl);
            V_out[dst_row + d] = __float2bfloat16_rn(__half2float(vh) * v_scl);
        }
    }
}

/* Exact FP32-dequantized causal GQA FlashAttention over FP8 E4M3FN KV cache.
 * Matches k_flash_decode_fp8_stage1 numerically (FP32 K/V dequant, rsqrt(Dh)*log2(e),
 * ex2.approx.ftz.f32 online softmax) with zero BF16 K/V round-trip error. */
template <int DH>
__global__ void k_flash_attn_gqa_fp8_fwd(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const float* __restrict__ K_scales,
    const uint8_t* __restrict__ V_cache,
    const float* __restrict__ V_scales,
    __nv_bfloat16* __restrict__ O_bthd,
    float* __restrict__ lse_out,
    int B,
    int T,
    int max_seq,
    int H,
    int Hkv,
    int window_size
) {
    static_assert(DH == 64 || DH == 128, "DH must be 64 or 128");
    constexpr int BK = 32;
    constexpr int BQ = 4; /* 4 warps = 4 query rows per CTA */
    constexpr int ELEMS = DH / 32;

    const int q_tile = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh - b * H;
    const int hkv = h / (H / Hkv);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_pos = q_tile * BQ + warp;

    __shared__ uint8_t sK[BK][DH];
    __shared__ uint8_t sV[BK][DH];
    __shared__ float sKs[BK];
    __shared__ float sVs[BK];

    const size_t kv_head_base = (static_cast<size_t>(b) * Hkv + hkv) * max_seq;
    const __nv_bfloat16* q_head = Q + (static_cast<size_t>(b) * H + h) * T * DH;
    const uint8_t* k_head = K_cache + kv_head_base * DH;
    const uint8_t* v_head = V_cache + kv_head_base * DH;
    const float* ks_head = K_scales + kv_head_base;
    const float* vs_head = V_scales + kv_head_base;

    const float scale_log2 = rsqrtf(static_cast<float>(DH)) * kLog2e;
    float q_reg[ELEMS];
    float acc[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
        q_reg[e] = (q_pos < T)
            ? (__bfloat162float(__ldg(q_head + static_cast<size_t>(q_pos) * DH + lane + e * 32)) * scale_log2)
            : 0.0f;
        acc[e] = 0.0f;
    }
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    const int tile_q_min = q_tile * BQ;
    const int win_start = (window_size > 0 && tile_q_min >= window_size) ? (tile_q_min - window_size + 1) : 0;
    const int k_tile_start = (win_start / BK) * BK;
    const int max_k_tile = (T < (q_tile + 1) * BQ) ? T : (q_tile + 1) * BQ;

    for (int k0 = k_tile_start; k0 < max_k_tile; k0 += BK) {
        for (int idx = threadIdx.x; idx < BK * DH; idx += blockDim.x) {
            const int kr = idx / DH;
            const int kc = idx - kr * DH;
            const int g_k = k0 + kr;
            sK[kr][kc] = (g_k < T) ? __ldg(k_head + static_cast<size_t>(g_k) * DH + kc) : 0u;
            sV[kr][kc] = (g_k < T) ? __ldg(v_head + static_cast<size_t>(g_k) * DH + kc) : 0u;
        }
        if (threadIdx.x < BK) {
            const int g_k = k0 + threadIdx.x;
            sKs[threadIdx.x] = (g_k < T) ? __ldg(ks_head + g_k) : 0.0f;
            sVs[threadIdx.x] = (g_k < T) ? __ldg(vs_head + g_k) : 0.0f;
        }
        __syncthreads();

        if (q_pos < T) {
            const int q_win_lo = (window_size > 0 && q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
            const int kr_beg = (q_win_lo > k0) ? (q_win_lo - k0) : 0;
            const int kr_end = (BK < (q_pos - k0 + 1)) ? BK : (q_pos - k0 + 1);
            for (int kr = kr_beg; kr < kr_end; ++kr) {
                float dot = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    const __half_raw khr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sK[kr][lane + e * 32]), __NV_E4M3);
                    __half kh;
                    std::memcpy(&kh, &khr, sizeof(kh));
                    dot = fmaf(q_reg[e], __half2float(kh), dot);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, off);
                }
                dot *= sKs[kr];

                const float vs = sVs[kr];
                if (l_i == 0.0f) {
                    m_i = dot;
                    l_i = 1.0f;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        const __half_raw vhr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sV[kr][lane + e * 32]), __NV_E4M3);
                        __half vh;
                        std::memcpy(&vh, &vhr, sizeof(vh));
                        acc[e] = __half2float(vh) * vs;
                    }
                } else if (dot > m_i) {
                    const float alpha = fast_exp2f(m_i - dot);
                    m_i = dot;
                    l_i = fmaf(l_i, alpha, 1.0f);
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        const __half_raw vhr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sV[kr][lane + e * 32]), __NV_E4M3);
                        __half vh;
                        std::memcpy(&vh, &vhr, sizeof(vh));
                        acc[e] = fmaf(acc[e], alpha, __half2float(vh) * vs);
                    }
                } else {
                    const float p = fast_exp2f(dot - m_i);
                    l_i += p;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) {
                        const __half_raw vhr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(sV[kr][lane + e * 32]), __NV_E4M3);
                        __half vh;
                        std::memcpy(&vh, &vhr, sizeof(vh));
                        acc[e] = fmaf(p, __half2float(vh) * vs, acc[e]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (q_pos < T) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* out_row = O_bthd + (((static_cast<size_t>(b) * T + q_pos) * H + h) * DH);
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            out_row[lane + e * 32] = __float2bfloat16_rn(acc[e] * inv_l);
        }
        if (lse_out != nullptr && lane == 0) {
            lse_out[((static_cast<size_t>(b) * H + h) * T) + q_pos] = (m_i + log2f(fmaxf(l_i, 1e-38f))) * kLn2;
        }
    }
}

} // namespace

/* ===========================================================================
 * Public C-ABI Entrypoints
 * =========================================================================== */

extern "C" int osai_kv_cache_append_rope(
    void* stream,
    const void* qkv_bf16,
    void* Q_out_bf16,
    void* K_cache_bf16,
    void* V_cache_bf16,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int H,
    int Hkv,
    int Dh,
    int max_seq,
    float rope_theta,
    int q_layout_bthd
) {
    if (!qkv_bf16 || !Q_out_bf16 || !K_cache_bf16 || !V_cache_bf16) return -1;
    if (B <= 0 || S_new <= 0 || H <= 0 || Hkv <= 0 || max_seq <= 0) return -1;
    if (Dh <= 0 || (Dh & 1) != 0 || Dh > 256 || rope_theta <= 0.0f) return -1;

    const int blocks = B * S_new;
    const float log2_theta = log2f(rope_theta);
    const cudaStream_t s = as_stream(stream);
    const bool vec16 = ((Dh & 15) == 0) &&
                       is_aligned16(qkv_bf16) && is_aligned16(Q_out_bf16) &&
                       is_aligned16(K_cache_bf16) && is_aligned16(V_cache_bf16);

    if (vec16) {
        k_kv_cache_append_rope<true><<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(qkv_bf16),
            static_cast<__nv_bfloat16*>(Q_out_bf16),
            static_cast<__nv_bfloat16*>(K_cache_bf16),
            static_cast<__nv_bfloat16*>(V_cache_bf16),
            pos_dev, pos_scalar, B, S_new, H, Hkv, Dh, max_seq, log2_theta, q_layout_bthd
        );
    } else {
        k_kv_cache_append_rope<false><<<blocks, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(qkv_bf16),
            static_cast<__nv_bfloat16*>(Q_out_bf16),
            static_cast<__nv_bfloat16*>(K_cache_bf16),
            static_cast<__nv_bfloat16*>(V_cache_bf16),
            pos_dev, pos_scalar, B, S_new, H, Hkv, Dh, max_seq, log2_theta, q_layout_bthd
        );
    }
    return check_launch();
}

extern "C" size_t osai_flash_decode_scratch_bytes(int B, int H, int Dh, int num_splits) {
    if (B <= 0 || H <= 0 || (Dh != 64 && Dh != 128)) return 0u;
    const int splits = (num_splits <= 0) ? 1 : num_splits;
    const size_t bhs = static_cast<size_t>(B) * static_cast<size_t>(H) * static_cast<size_t>(splits);
    const size_t o_floats = align_up_64(bhs * static_cast<size_t>(Dh));
    const size_t ml_floats = align_up_64(bhs);
    const size_t total_bytes = (o_floats + 2u * ml_floats) * sizeof(float);
    return align_up_256(total_bytes);
}

extern "C" int osai_flash_decode_gqa(
    void* stream,
    const void* Q_bf16,
    const void* K_cache_bf16,
    const void* V_cache_bf16,
    const int32_t* kv_lens_dev,
    int kv_len_scalar,
    void* O_bf16,
    float* scratch_f32,
    size_t scratch_bytes,
    int B,
    int H,
    int Hkv,
    int Dh,
    int max_seq,
    int window_size,
    int num_splits
) {
    if (!Q_bf16 || !K_cache_bf16 || !V_cache_bf16 || !O_bf16) return -1;
    if (B <= 0 || H <= 0 || Hkv <= 0 || (H % Hkv) != 0 || max_seq <= 0) return -1;
    if (Dh != 64 && Dh != 128) return -1;

    const int splits = (num_splits <= 0) ? 1 : num_splits;
    const size_t needed = osai_flash_decode_scratch_bytes(B, H, Dh, splits);
    if (splits > 1 && (!scratch_f32 || scratch_bytes < needed)) return -2;

    float* o_part = nullptr;
    float* m_part = nullptr;
    float* l_part = nullptr;
    if (splits > 1) {
        const size_t bhs = static_cast<size_t>(B) * static_cast<size_t>(H) * static_cast<size_t>(splits);
        const size_t o_floats = align_up_64(bhs * static_cast<size_t>(Dh));
        const size_t ml_floats = align_up_64(bhs);
        o_part = scratch_f32;
        m_part = scratch_f32 + o_floats;
        l_part = m_part + ml_floats;
    }

    const cudaStream_t s = as_stream(stream);
    const bool aligned = is_aligned16(Q_bf16) && is_aligned16(K_cache_bf16) && is_aligned16(V_cache_bf16);
    const float scale_log2 = rsqrtf(static_cast<float>(Dh)) * kLog2e;
    const int gqa_ratio = H / Hkv;

    int g_tile = 1;
    if (splits == 1 && B * Hkv < 24) {
        g_tile = 1;
    } else if ((gqa_ratio % 4) == 0) {
        g_tile = 4;
    } else if ((gqa_ratio % 3) == 0) {
        g_tile = 3;
    } else if ((gqa_ratio % 2) == 0) {
        g_tile = 2;
    } else {
        g_tile = 1;
    }

    const auto* qp = static_cast<const __nv_bfloat16*>(Q_bf16);
    const auto* kp = static_cast<const __nv_bfloat16*>(K_cache_bf16);
    const auto* vp = static_cast<const __nv_bfloat16*>(V_cache_bf16);
    auto* op = static_cast<__nv_bfloat16*>(O_bf16);

    if (Dh == 64) {
        if (g_tile == 4) {
            launch_flash_decode_typed<64, 4>(s, qp, kp, vp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else if (g_tile == 3) {
            launch_flash_decode_typed<64, 3>(s, qp, kp, vp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else if (g_tile == 2) {
            launch_flash_decode_typed<64, 2>(s, qp, kp, vp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else {
            launch_flash_decode_typed<64, 1>(s, qp, kp, vp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        }
    } else {
        if (g_tile == 4) {
            launch_flash_decode_typed<128, 4>(s, qp, kp, vp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else if (g_tile == 3) {
            launch_flash_decode_typed<128, 3>(s, qp, kp, vp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else if (g_tile == 2) {
            launch_flash_decode_typed<128, 2>(s, qp, kp, vp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        } else {
            launch_flash_decode_typed<128, 1>(s, qp, kp, vp, kv_lens_dev, kv_len_scalar, op, o_part, m_part, l_part, B, H, Hkv, max_seq, window_size, splits, aligned, scale_log2);
        }
    }
    return check_launch();
}

extern "C" size_t osai_sample_scratch_bytes(int B, int V, int top_k) {
    if (B <= 0 || V <= 0) return 0u;
    int k = (top_k <= 0 || top_k > kMaxTopK) ? kMaxTopK : top_k;
    if (k > V) k = V;
    return align_up_256(static_cast<size_t>(B) * static_cast<size_t>(k) * 2u * sizeof(float));
}

extern "C" int osai_sample_top_p_k(
    void* stream,
    const void* logits_bf16,
    uint32_t* out_tok_u32,
    float* out_logp_f32,
    int B,
    int V,
    float softcap,
    float temperature,
    int top_k,
    float top_p,
    uint64_t rng_seed,
    uint32_t step_idx
) {
    if (!logits_bf16 || !out_tok_u32) return -1;
    if (B <= 0 || V <= 0) return -1;
    if (isnan(softcap) || isnan(temperature) || isnan(top_p)) return -1;

    const cudaStream_t s = as_stream(stream);
    const auto* lp = static_cast<const __nv_bfloat16*>(logits_bf16);
    const float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const int aligned16 = (is_aligned16(logits_bf16) && (B == 1 || ((V & 7) == 0))) ? 1 : 0;

    int k = (top_k <= 0 || top_k > kMaxTopK) ? kMaxTopK : top_k;
    if (k > V) k = V;

    if (temperature <= 0.0f || k == 1) {
        const float inv_temp = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
        if (V >= 16384) {
            k_sample_greedy<512><<<B, 512, 0, s>>>(
                lp, out_tok_u32, out_logp_f32, V, softcap, inv_sc, inv_temp, aligned16
            );
        } else {
            k_sample_greedy<256><<<B, 256, 0, s>>>(
                lp, out_tok_u32, out_logp_f32, V, softcap, inv_sc, inv_temp, aligned16
            );
        }
        return check_launch();
    }

    const float inv_temp = 1.0f / temperature;
    if (V >= 16384) {
        k_sample_top_k_p_exact<512><<<B, 512, 0, s>>>(
            lp, out_tok_u32, out_logp_f32, V, softcap, inv_sc, inv_temp,
            k, top_p, rng_seed, step_idx, aligned16
        );
    } else {
        k_sample_top_k_p_exact<256><<<B, 256, 0, s>>>(
            lp, out_tok_u32, out_logp_f32, V, softcap, inv_sc, inv_temp,
            k, top_p, rng_seed, step_idx, aligned16
        );
    }
    return check_launch();
}

extern "C" int osai_infer_advance_pos(void* stream, int32_t* pos_dev, int32_t* kv_len_dev, int B) {
    if (B <= 0) return -1;
    if (!pos_dev && !kv_len_dev) return 0;
    const int blocks = (B + 127) / 128;
    k_infer_advance_pos<<<blocks, 128, 0, as_stream(stream)>>>(pos_dev, kv_len_dev, B);
    return check_launch();
}

extern "C" int osai_kv_cache_gather_bf16(
    void* stream,
    const void* K_cache_bf16,
    const void* V_cache_bf16,
    void* K_out_bf16,
    void* V_out_bf16,
    int B,
    int Hkv,
    int T,
    int max_seq,
    int Dh
) {
    if (!K_cache_bf16 || !V_cache_bf16 || !K_out_bf16 || !V_out_bf16) return -1;
    if (B <= 0 || Hkv <= 0 || T <= 0 || max_seq < T || Dh <= 0) return -1;

    const dim3 grid(T, B * Hkv);
    const cudaStream_t s = as_stream(stream);
    const bool vec16 = ((Dh & 7) == 0) &&
                       is_aligned16(K_cache_bf16) && is_aligned16(V_cache_bf16) &&
                       is_aligned16(K_out_bf16) && is_aligned16(V_out_bf16);
    const int threads = (vec16 && Dh <= 256) ? ((Dh >> 3) < 32 ? 32 : (Dh >> 3)) : 128;
    if (vec16) {
        k_kv_cache_gather_bf16<true><<<grid, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(K_cache_bf16),
            static_cast<const __nv_bfloat16*>(V_cache_bf16),
            static_cast<__nv_bfloat16*>(K_out_bf16),
            static_cast<__nv_bfloat16*>(V_out_bf16),
            B, Hkv, T, max_seq, Dh
        );
    } else {
        k_kv_cache_gather_bf16<false><<<grid, threads, 0, s>>>(
            static_cast<const __nv_bfloat16*>(K_cache_bf16),
            static_cast<const __nv_bfloat16*>(V_cache_bf16),
            static_cast<__nv_bfloat16*>(K_out_bf16),
            static_cast<__nv_bfloat16*>(V_out_bf16),
            B, Hkv, T, max_seq, Dh
        );
    }
    return check_launch();
}

extern "C" int osai_kv_cache_dequant_fp8_to_bf16(
    void* stream,
    const void* K_cache_fp8,
    const float* K_scales_f32,
    const void* V_cache_fp8,
    const float* V_scales_f32,
    void* K_out_bf16,
    void* V_out_bf16,
    int B,
    int Hkv,
    int T,
    int max_seq,
    int Dh
) {
    if (!K_cache_fp8 || !K_scales_f32 || !V_cache_fp8 || !V_scales_f32 || !K_out_bf16 || !V_out_bf16) {
        return -1;
    }
    if (B <= 0 || Hkv <= 0 || T <= 0 || max_seq < T || Dh <= 0) return -1;

    const dim3 grid(T, B * Hkv);
    const cudaStream_t s = as_stream(stream);
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(K_cache_fp8) & 7u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(V_cache_fp8) & 7u) == 0u);
    const bool vec8 = ((Dh & 7) == 0) && aligned8 && is_aligned16(K_out_bf16) && is_aligned16(V_out_bf16);
    const int threads = (vec8 && Dh <= 256) ? ((Dh >> 3) < 32 ? 32 : (Dh >> 3)) : 128;
    if (vec8) {
        k_kv_cache_dequant_fp8_to_bf16<true><<<grid, threads, 0, s>>>(
            static_cast<const uint8_t*>(K_cache_fp8),
            K_scales_f32,
            static_cast<const uint8_t*>(V_cache_fp8),
            V_scales_f32,
            static_cast<__nv_bfloat16*>(K_out_bf16),
            static_cast<__nv_bfloat16*>(V_out_bf16),
            B, Hkv, T, max_seq, Dh
        );
    } else {
        k_kv_cache_dequant_fp8_to_bf16<false><<<grid, threads, 0, s>>>(
            static_cast<const uint8_t*>(K_cache_fp8),
            K_scales_f32,
            static_cast<const uint8_t*>(V_cache_fp8),
            V_scales_f32,
            static_cast<__nv_bfloat16*>(K_out_bf16),
            static_cast<__nv_bfloat16*>(V_out_bf16),
            B, Hkv, T, max_seq, Dh
        );
    }
    return check_launch();
}

extern "C" int osai_flash_attn_gqa_fp8_fwd(
    void* stream,
    const void* Q_bf16,
    const void* K_cache_fp8,
    const float* K_scales_f32,
    const void* V_cache_fp8,
    const float* V_scales_f32,
    void* O_bthd_bf16,
    float* lse_out,
    int B,
    int T,
    int max_seq,
    int H,
    int Hkv,
    int Dh,
    int window_size
) {
    if (!Q_bf16 || !K_cache_fp8 || !K_scales_f32 || !V_cache_fp8 || !V_scales_f32 || !O_bthd_bf16) {
        return -1;
    }
    if (B <= 0 || T <= 0 || max_seq < T || H <= 0 || Hkv <= 0 || (H % Hkv) != 0) return -1;
    if (Dh != 64 && Dh != 128) return -1;

    const dim3 grid((T + 3) / 4, B * H);
    const cudaStream_t s = as_stream(stream);
    if (Dh == 64) {
        k_flash_attn_gqa_fp8_fwd<64><<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_bf16),
            static_cast<const uint8_t*>(K_cache_fp8),
            K_scales_f32,
            static_cast<const uint8_t*>(V_cache_fp8),
            V_scales_f32,
            static_cast<__nv_bfloat16*>(O_bthd_bf16),
            lse_out, B, T, max_seq, H, Hkv, window_size
        );
    } else {
        k_flash_attn_gqa_fp8_fwd<128><<<grid, 128, 0, s>>>(
            static_cast<const __nv_bfloat16*>(Q_bf16),
            static_cast<const uint8_t*>(K_cache_fp8),
            K_scales_f32,
            static_cast<const uint8_t*>(V_cache_fp8),
            V_scales_f32,
            static_cast<__nv_bfloat16*>(O_bthd_bf16),
            lse_out, B, T, max_seq, H, Hkv, window_size
        );
    }
    return check_launch();
}
