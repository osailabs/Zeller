#ifndef QUARTZ_V7_SELBWD_CUH
#define QUARTZ_V7_SELBWD_CUH

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace qv7_selbwd {

constexpr int kHistBins = 256;
constexpr int kMaxTicks = 16;

/* SplitMix64 helper callable on host or device. */
__host__ __device__ __forceinline__ uint64_t splitmix64_hash(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ float u64_to_unit_f32(uint64_t x) {
    return (float)(x >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint32_t sb_pack_bf16x2(float lo, float hi) {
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

__device__ __forceinline__ float sb_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float sb_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void sb_red_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

/* Pre-allocated scratch workspace for selective backprop (zero runtime cudaMalloc!). */
struct SelWorkspace {
    bool allocated = false;
    int max_bt = 0;
    int max_b = 0;
    int max_t = 0;
    int k_max = 0;
    int d_z = 0;
    int d_k = 0;
    int d_v = 0;
    int d_lt = 0;
    int d_q_in_pad = 0;
    int d_inp_pad = 0;
    int d_sh_gu = 0;
    int d_exp = 0;
    int d_exp_gu = 0;
    int n_experts = 0;
    int top_k_exp = 0;
    int h_ep = 0;
    int h_lt = 0;
    int ltm_top_m = 0;
    int land_top_m = 0;
    int moe_cap = 0;

    /* Token scoring & selection */
    float* tok_score = nullptr;          /* [max_bt] */
    uint32_t* tok_hist = nullptr;        /* [256] */
    uint32_t* tok_thr_bin = nullptr;     /* [1] */
    uint32_t* tok_above_cnt = nullptr;   /* [1] */
    int32_t* tok_write_top = nullptr;    /* [1] */
    int32_t* tok_write_rem = nullptr;    /* [1] */
    int32_t* tok_write_alive = nullptr;  /* [1] */
    int32_t* rem_indices = nullptr;      /* [max_bt] */
    int32_t* sel_idx = nullptr;          /* [max_bt] compacted selected token indices */
    float* sel_w = nullptr;              /* [max_bt] HT weight aligned with sel_idx */
    uint8_t* tok_mask = nullptr;         /* [max_bt] 1 if selected else 0 */
    float* tok_w_full = nullptr;         /* [max_bt] HT weight indexed by original bt */
    int32_t* d_n_sel = nullptr;          /* [1] actual selected count */
    int32_t* d_n_sel_pad = nullptr;      /* [1] ceil_64(n_sel) */
    uint32_t* d_rng_step = nullptr;      /* [1] step counter on device (graph-safe!) */
    int32_t* d_alive_cnt_tk = nullptr;   /* [k_max] per-tick alive count */
    int32_t* d_fwd_alive_cnt = nullptr;  /* [k_max] per-tick fwd surviving count */
    uint8_t* fwd_alive_mask = nullptr;   /* [k_max * max_bt] */
    float* fwd_surv_run = nullptr;       /* [max_bt] running survival during fwd */
    uint8_t* pop_mask_tk = nullptr;      /* [k_max * max_bt] saved mask for parity inspection */
    float* pop_w_tk = nullptr;           /* [k_max * max_bt] */
    int32_t* pop_idx_tk = nullptr;       /* [k_max * max_bt] */
    int32_t* h_n_sel_pin = nullptr;      /* pinned [1] */
    int32_t* h_alive_pin = nullptr;      /* pinned [k_max] */
    int32_t* h_fwd_alive_pin = nullptr;  /* pinned [k_max] */
    uint64_t* d_sel_stats_u64 = nullptr; /* [64] device counters (graph-safe) */

    /* Compacted per-tick token buffers [max_bt, ...] */
    uint32_t* sel_targets = nullptr;
    __nv_bfloat16* sel_z_in = nullptr;
    __nv_bfloat16* sel_z_hat = nullptr;
    float* sel_inv_rms_z = nullptr;
    __nv_bfloat16* sel_q_in_pad = nullptr;
    __nv_bfloat16* sel_q_ep = nullptr;
    __nv_bfloat16* sel_r_ep = nullptr;
    float* sel_effort = nullptr;
    __nv_bfloat16* sel_q_lt = nullptr;
    int32_t* sel_ltm_slot = nullptr;
    uint16_t* sel_ltm_i = nullptr;
    uint16_t* sel_ltm_j = nullptr;
    float* sel_ltm_w = nullptr;
    __nv_bfloat16* sel_r_lt_raw = nullptr;
    __nv_bfloat16* sel_ep_proj = nullptr;
    __nv_bfloat16* sel_lt_proj = nullptr;
    __nv_bfloat16* sel_g_mem_pre = nullptr;
    __nv_bfloat16* sel_g_mem = nullptr;
    __nv_bfloat16* sel_z_mem = nullptr;
    __nv_bfloat16* sel_z_mem_hat = nullptr;
    float* sel_inv_rms_zmem = nullptr;
    __nv_bfloat16* sel_inp_pad = nullptr;
    __nv_bfloat16* sel_sh_gu_pre = nullptr;
    __nv_bfloat16* sel_cand_pre = nullptr;
    __nv_bfloat16* sel_gate_pre = nullptr;
    __nv_bfloat16* sel_cand = nullptr;
    __nv_bfloat16* sel_gate = nullptr;
    __nv_bfloat16* sel_dz = nullptr;
    __nv_bfloat16* sel_z_next = nullptr;
    float* sel_dz_norm = nullptr;
    float* sel_z_norm = nullptr;
    float* sel_settle = nullptr;
    float* sel_hazard = nullptr;
    float* sel_p_ce = nullptr;
    __nv_bfloat16* sel_z_out_hat = nullptr;
    float* sel_inv_rms_out = nullptr;
    float* sel_lse_out = nullptr;
    float* sel_ce_max_err = nullptr;
    float* sel_d_effort_loss = nullptr;
    float* sel_d_h = nullptr;
    __nv_bfloat16* sel_d_z_carry = nullptr;

    /* Compacted MoE buffers [moe_cap, ...] */
    int32_t* sel_moe_cnt = nullptr;
    int32_t* sel_moe_off = nullptr;
    int32_t* sel_moe_pad_off = nullptr;
    int32_t* sel_moe_write = nullptr;
    int32_t* sel_moe_perm_tok = nullptr;
    int32_t* sel_moe_top_idx = nullptr;
    int32_t* sel_moe_perm_slot = nullptr;
    float* sel_moe_top_sig = nullptr;
    float* sel_moe_top_w = nullptr;
    __nv_bfloat16* sel_moe_gu_pre = nullptr;
    __nv_bfloat16* sel_moe_out_perm = nullptr;
    uint8_t* sel_moe_h_fp8 = nullptr;
    float* sel_moe_s_h = nullptr;
    uint8_t* sel_moe_s_h_mx = nullptr;

    /* Bridge scratch */
    __nv_bfloat16* bridge_dz_tmp = nullptr; /* [max_bt, d_z] */
    __nv_bfloat16* bridge_dz_seed = nullptr;/* [max_bt, d_z] */
    __nv_bfloat16* ep_d_out_full = nullptr; /* [max_bt, d_v] zero-contention TC ep_bwd scatter buf */
    __nv_bfloat16* ep_d_q_full = nullptr;   /* [max_bt, d_k] zero-contention TC ep_bwd gather buf */
    float* d_ce_renorm_scale = nullptr;     /* [1] */
    float* d_ce_mass_sum = nullptr;         /* [1] */
    float* d_ep_stat_unused = nullptr;

    uint64_t vram_bytes = 0;

    template <typename T>
    int alloc_buf(T*& ptr, size_t count, cudaStream_t stream) {
        if (count == 0) { ptr = nullptr; return 0; }
        size_t bytes = ((count * sizeof(T)) + 255u) & ~255u;
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[Quartz-SelBwd] cudaMalloc(%zu B) failed: %s\n", bytes, cudaGetErrorString(e));
            return (int)e;
        }
        cudaMemsetAsync(p, 0, bytes, stream);
        ptr = static_cast<T*>(p);
        vram_bytes += (uint64_t)bytes;
        return 0;
    }

    void destroy() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(tok_score); f(tok_hist); f(tok_thr_bin); f(tok_above_cnt);
        f(tok_write_top); f(tok_write_rem); f(tok_write_alive);
        f(rem_indices); f(sel_idx); f(sel_w); f(tok_mask); f(tok_w_full);
        f(d_n_sel); f(d_n_sel_pad); f(d_rng_step); f(d_alive_cnt_tk); f(d_fwd_alive_cnt);
        f(fwd_alive_mask); f(fwd_surv_run);
        f(pop_mask_tk); f(pop_w_tk); f(pop_idx_tk);
        if (h_n_sel_pin) { cudaFreeHost(h_n_sel_pin); h_n_sel_pin = nullptr; }
        if (h_alive_pin) { cudaFreeHost(h_alive_pin); h_alive_pin = nullptr; }
        if (h_fwd_alive_pin) { cudaFreeHost(h_fwd_alive_pin); h_fwd_alive_pin = nullptr; }
        f(d_sel_stats_u64);

        f(sel_targets); f(sel_z_in); f(sel_z_hat); f(sel_inv_rms_z);
        f(sel_q_in_pad); f(sel_q_ep); f(sel_r_ep); f(sel_effort);
        f(sel_q_lt); f(sel_ltm_slot); f(sel_ltm_i); f(sel_ltm_j); f(sel_ltm_w);
        f(sel_r_lt_raw); f(sel_ep_proj); f(sel_lt_proj);
        f(sel_g_mem_pre); f(sel_g_mem); f(sel_z_mem); f(sel_z_mem_hat);
        f(sel_inv_rms_zmem); f(sel_inp_pad); f(sel_sh_gu_pre);
        f(sel_cand_pre); f(sel_gate_pre); f(sel_cand); f(sel_gate); f(sel_dz);
        f(sel_z_next); f(sel_dz_norm); f(sel_z_norm); f(sel_settle); f(sel_hazard);
        f(sel_p_ce); f(sel_z_out_hat); f(sel_inv_rms_out); f(sel_lse_out);
        f(sel_ce_max_err); f(sel_d_effort_loss); f(sel_d_h); f(sel_d_z_carry);

        f(sel_moe_cnt); f(sel_moe_off); f(sel_moe_pad_off); f(sel_moe_write);
        f(sel_moe_perm_tok); f(sel_moe_top_idx); f(sel_moe_perm_slot);
        f(sel_moe_top_sig); f(sel_moe_top_w);
        f(sel_moe_gu_pre); f(sel_moe_out_perm);
        f(sel_moe_h_fp8); f(sel_moe_s_h); f(sel_moe_s_h_mx);

        f(bridge_dz_tmp); f(bridge_dz_seed);
        f(ep_d_out_full); f(ep_d_q_full);
        f(d_ce_renorm_scale); f(d_ce_mass_sum);
        allocated = false;
        vram_bytes = 0;
    }
};

/* ============================================================================
 * 1. Utility Kernels (Scale, Bridge, Fire-Only, Pop-Survival Forward Mask)
 * ============================================================================ */

struct SelGradDesc {
    float* ptr;
    size_t n;
};

__global__ void __launch_bounds__(256) k_sb_scale_all_grads_f32(
    const SelGradDesc* __restrict__ descs, int n_descs, float scale
) {
    const int tid = threadIdx.x;
    for (int d = blockIdx.x; d < n_descs; d += gridDim.x) {
        float* ptr = descs[d].ptr;
        const size_t n = descs[d].n;
        if (!ptr || n == 0) continue;
        if ((((uintptr_t)ptr) & 15u) == 0u) {
            const size_t n4 = n >> 2;
            float4* p4 = reinterpret_cast<float4*>(ptr);
            for (size_t i = tid; i < n4; i += blockDim.x) {
                float4 v = p4[i];
                v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
                p4[i] = v;
            }
            const size_t tail = n4 << 2;
            for (size_t i = tail + tid; i < n; i += blockDim.x) ptr[i] *= scale;
        } else {
            for (size_t i = tid; i < n; i += blockDim.x) ptr[i] *= scale;
        }
    }
}

__global__ void __launch_bounds__(256) k_sb_scale_f32(float* __restrict__ ptr, size_t n, float scale) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n4 = n >> 2;
    if ((((uintptr_t)ptr) & 15u) == 0u) {
        if (tid < n4) {
            float4 v = reinterpret_cast<float4*>(ptr)[tid];
            v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
            reinterpret_cast<float4*>(ptr)[tid] = v;
        } else {
            const size_t i = (n4 << 2) + (tid - n4);
            if (tid >= n4 && i < n) ptr[i] *= scale;
        }
    } else if (tid < n) {
        ptr[tid] *= scale;
    }
}

__global__ void __launch_bounds__(256) k_sb_scale_slice_f32_mul(
    const float* __restrict__ src, float* __restrict__ dst, float scale, int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * scale;
}

__global__ void __launch_bounds__(256) k_sb_accum_scaled_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n,
    float scale
) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n8 = n >> 3;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        if (tid < n8) {
            uint4* dp = reinterpret_cast<uint4*>(dst) + tid;
            const uint4 d = *dp;
            const uint4 s = reinterpret_cast<const uint4*>(src)[tid];
            const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&d);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&s);
            uint4 out;
            uint32_t* op = reinterpret_cast<uint32_t*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 df = __bfloat1622float2(db[i]);
                const float2 sf = __bfloat1622float2(sb[i]);
                op[i] = sb_pack_bf16x2(fmaf(sf.x, scale, df.x), fmaf(sf.y, scale, df.y));
            }
            *dp = out;
        } else {
            const size_t i = (n8 << 3) + (tid - n8);
            if (tid >= n8 && i < n) {
                dst[i] = __float2bfloat16_rn(fmaf(__bfloat162float(src[i]), scale, __bfloat162float(dst[i])));
            }
        }
    } else if (tid < n) {
        dst[tid] = __float2bfloat16_rn(fmaf(__bfloat162float(src[tid]), scale, __bfloat162float(dst[tid])));
    }
}

/* Contractive fixed-point echo bridge:
 * dst[bt, d] += alpha * pow(1 - sigmoid(gate_pre[bt, d]), gap_pow) * src[bt, d]
 * When use_gate == 0: dst += alpha * src.
 */
__global__ void __launch_bounds__(256) k_sb_bridge_accum_d256(
    int BT, int gap_pow, int use_gate, float alpha,
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ gate_pre,
    __nv_bfloat16* __restrict__ dst
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const size_t off8 = (size_t)bt * 32u + lane;
    const uint4 sr = __ldg(reinterpret_cast<const uint4*>(src) + off8);
    uint4* dp = reinterpret_cast<uint4*>(dst) + off8;
    const uint4 dr = *dp;
    const uint4 gr = (use_gate && gate_pre) ? __ldg(reinterpret_cast<const uint4*>(gate_pre) + off8) : uint4{0u, 0u, 0u, 0u};
    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sr);
    const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dr);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gr);
    uint4 out;
    uint32_t* op = reinterpret_cast<uint32_t*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 sf = __bfloat1622float2(sb[i]);
        const float2 df = __bfloat1622float2(db[i]);
        float w0 = alpha;
        float w1 = alpha;
        if (use_gate && gate_pre) {
            const float2 gf = __bfloat1622float2(gb[i]);
            float om0 = 1.0f - sb_sigmoid_f32(gf.x);
            float om1 = 1.0f - sb_sigmoid_f32(gf.y);
            /* Clamp gently so deep bridge keeps healthy non-vanishing signal. */
            float d0 = 1.0f;
            float d1 = 1.0f;
            for (int p = 0; p < gap_pow; ++p) {
                d0 *= om0;
                d1 *= om1;
            }
            w0 = alpha * d0;
            w1 = alpha * d1;
        }
        op[i] = sb_pack_bf16x2(fmaf(sf.x, w0, df.x), fmaf(sf.y, w1, df.y));
    }
    *dp = out;
}

/* Pure RMSNorm backward into standalone buffer (d_z_bridge += rms_bwd(z_next, d_z_out_hat)). */
__global__ void __launch_bounds__(256) k_sb_rms_bwd_accum_d256(
    int BT,
    const __nv_bfloat16* __restrict__ z_next,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* __restrict__ d_z_out_hat,
    __nv_bfloat16* __restrict__ d_z_out_accum,
    float scale_mult
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT) return;
    const size_t off8 = (size_t)bt * 32u + lane;
    const float inv = __ldg(inv_rms + bt);
    const uint4 xnr = __ldg(reinterpret_cast<const uint4*>(z_next) + off8);
    const uint4 dyr = __ldg(reinterpret_cast<const uint4*>(d_z_out_hat) + off8);
    uint4* dp = reinterpret_cast<uint4*>(d_z_out_accum) + off8;
    const uint4 dr = *dp;
    const __nv_bfloat162* xnb = reinterpret_cast<const __nv_bfloat162*>(&xnr);
    const __nv_bfloat162* dyb = reinterpret_cast<const __nv_bfloat162*>(&dyr);
    const __nv_bfloat162* db = reinterpret_cast<const __nv_bfloat162*>(&dr);
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 xv = __bfloat1622float2(xnb[i]);
        const float2 dv = __bfloat1622float2(dyb[i]);
        dot = fmaf(dv.x, xv.x, fmaf(dv.y, xv.y, dot));
    }
    dot = sb_warp_sum(dot);
    const float coeff = (inv * inv * inv) * dot * (1.0f / 256.0f);
    uint4 out;
    uint32_t* op = reinterpret_cast<uint32_t*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 xv = __bfloat1622float2(xnb[i]);
        const float2 dv = __bfloat1622float2(dyb[i]);
        const float2 cv = __bfloat1622float2(db[i]);
        const float g0 = fmaf(scale_mult, fmaf(dv.x, inv, -xv.x * coeff), cv.x);
        const float g1 = fmaf(scale_mult, fmaf(dv.y, inv, -xv.y * coeff), cv.y);
        op[i] = sb_pack_bf16x2(g0, g1);
    }
    *dp = out;
}

/* Lightweight halting-gate-only backward for skipped ticks k >= halt_k0 && k < k_max-1.
 * Keeps W_pop, log_gamma, b_pop 100% accurately supervised even when body/OutHead is skipped!
 */
__global__ void __launch_bounds__(256) k_sb_fire_bwd_only_d256(
    int BT, int d_phase, int k, int k_ref_phase,
    const __nv_bfloat16* __restrict__ z_out_hat,
    const float* __restrict__ settle,
    const float* __restrict__ hazard,
    const float* __restrict__ d_hazard_scaled,
    const float* __restrict__ log_gamma,
    float* __restrict__ d_w_pop,
    float* __restrict__ d_log_gamma,
    float* __restrict__ d_b_pop
) {
    __shared__ float s_dwp[8][256];
    __shared__ float s_dlg[8];
    __shared__ float s_dbp[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float gamma = expf(*log_gamma);
    float dwp_acc[8] = {0,0,0,0,0,0,0,0};
    float dlg_acc = 0.0f;
    float dbp_acc = 0.0f;
    const int bt_stride = (int)gridDim.x * 8;
    for (int bt = (int)blockIdx.x * 8 + warp; bt < BT; bt += bt_stride) {
        const float dh = __ldg(d_hazard_scaled + bt);
        if (dh == 0.0f) continue;
        const float h = __ldg(hazard + bt);
        const float set_v = __ldg(settle + bt);
        const float d_pop_logit = dh * h * (1.0f - h);
        dlg_acc = fmaf(d_pop_logit * gamma, 1.0f - set_v, dlg_acc);
        dbp_acc += d_pop_logit;
        const uint4 zhr = __ldg(reinterpret_cast<const uint4*>(z_out_hat) + (size_t)bt * 32u + lane);
        const __nv_bfloat162* zhb = reinterpret_cast<const __nv_bfloat162*>(&zhr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 zh = __bfloat1622float2(zhb[i]);
            dwp_acc[i * 2 + 0] = fmaf(d_pop_logit, zh.x, dwp_acc[i * 2 + 0]);
            dwp_acc[i * 2 + 1] = fmaf(d_pop_logit, zh.y, dwp_acc[i * 2 + 1]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) s_dwp[warp][lane * 8 + j] = dwp_acc[j];
    if (lane == 0) { s_dlg[warp] = dlg_acc; s_dbp[warp] = dbp_acc; }
    __syncthreads();
    const float swp = s_dwp[0][tid] + s_dwp[1][tid] + s_dwp[2][tid] + s_dwp[3][tid] +
                      s_dwp[4][tid] + s_dwp[5][tid] + s_dwp[6][tid] + s_dwp[7][tid];
    if (swp != 0.0f) sb_red_add_f32(&d_w_pop[tid], swp);
    if (tid == 0) {
        float lg = 0.0f, bp = 0.0f;
        for (int w = 0; w < 8; ++w) { lg += s_dlg[w]; bp += s_dbp[w]; }
        if (lg != 0.0f) sb_red_add_f32(d_log_gamma, lg);
        if (bp != 0.0f) sb_red_add_f32(d_b_pop, bp);
        /* Phase components of w_pop (256 .. 256 + d_phase - 1) */
        const float ref = (k_ref_phase > 0) ? (float)k_ref_phase : 8.0f;
        float tau = (float)k / ref;
        if (tau > 2.0f) tau = 2.0f;
        constexpr float kPiL = 3.14159265358979323846f;
        for (int p = 0; p < d_phase; ++p) {
            float pv = 0.0f;
            if (d_phase == 2) pv = (p == 0) ? __sinf(kPiL * tau) : __cosf(kPiL * tau);
            else if (p == 0) pv = tau;
            else if (d_phase <= 4) {
                const float freq = 2.0f * kPiL * (float)(1u << ((p - 1) >> 1));
                pv = (((p - 1) & 1) == 0) ? __sinf(freq * tau) : __cosf(freq * tau);
            } else {
                const float freq = 0.5f * kPiL * (float)(((p - 1) >> 1) + 1);
                pv = (((p - 1) & 1) == 0) ? __sinf(freq * tau) : __cosf(freq * tau);
            }
            if (bp * pv != 0.0f) sb_red_add_f32(&d_w_pop[256 + p], bp * pv);
        }
    }
}

/* Compute exact running survival mask for forward pop pruning (k >= k_bind2). */
__global__ void __launch_bounds__(256) k_sb_update_fwd_survival(
    int BT, int k, int halt_k0, float pop_eps,
    const float* __restrict__ hazard_k,
    float* __restrict__ surv_run,
    uint8_t* __restrict__ alive_mask_k,
    int32_t* __restrict__ alive_cnt_k
) {
    __shared__ int s_cnt[8];
    const int tid = threadIdx.x;
    const int bt = blockIdx.x * blockDim.x + tid;
    int alive = 0;
    if (bt < BT) {
        float s = (k == halt_k0) ? 1.0f : surv_run[bt];
        alive = (s >= pop_eps) ? 1 : 0;
        alive_mask_k[bt] = (uint8_t)alive;
        const float hk = alive ? hazard_k[bt] : 1.0f;
        surv_run[bt] = s * (1.0f - hk);
    }
    int w = alive;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) w += __shfl_xor_sync(0xffffffffu, w, off);
    if ((tid & 31) == 0) s_cnt[tid >> 5] = w;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < 8; ++i) tot += s_cnt[i];
        if (tot > 0) atomicAdd(alive_cnt_k, tot);
    }
}

/* Reset step RNG + increment graph-safe device step counter. */
__global__ void __launch_bounds__(32) k_sb_bump_step(uint32_t* __restrict__ rng_step) {
    if (threadIdx.x == 0) *rng_step += 1u;
}

__global__ void __launch_bounds__(32) k_sb_set_f32(float* __restrict__ dst, float val) {
    if (threadIdx.x == 0) *dst = val;
}

__global__ void __launch_bounds__(32) k_sb_set_i32(int32_t* __restrict__ dst, int32_t val) {
    if (threadIdx.x == 0) *dst = val;
}

/* Compute CE renormalization multiplier so sum_{k active} p_ce[k,t] ~ 1.0. */
__global__ void __launch_bounds__(256) k_sb_compute_ce_renorm(
    int BT, int k_max, uint32_t active_oh_mask,
    const float* __restrict__ p_ce_all,
    const uint32_t* __restrict__ targets,
    float* __restrict__ out_sum_buf,
    float* __restrict__ out_scale
) {
    __shared__ float s_w[8];
    const int tid = threadIdx.x;
    const int bt = blockIdx.x * blockDim.x + tid;
    float local_sum = 0.0f;
    float local_tot = 0.0f;
    if (bt < BT && targets[bt] != 0xFFFFFFFFu) {
        for (int k = 0; k < k_max; ++k) {
            const float p = p_ce_all[(size_t)k * BT + bt];
            local_tot += p;
            if ((active_oh_mask >> k) & 1u) local_sum += p;
        }
    }
    local_sum = sb_warp_sum(local_sum);
    if ((tid & 31) == 0) s_w[tid >> 5] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float sm = 0.0f;
        for (int w = 0; w < 8; ++w) sm += s_w[w];
        atomicAdd(&out_sum_buf[0], sm);
    }
    __syncthreads();
    local_tot = sb_warp_sum(local_tot);
    if ((tid & 31) == 0) s_w[tid >> 5] = local_tot;
    __syncthreads();
    if (tid == 0) {
        float tm = 0.0f;
        for (int w = 0; w < 8; ++w) tm += s_w[w];
        atomicAdd(&out_sum_buf[1], tm);
    }
}

__global__ void __launch_bounds__(32) k_sb_finalize_ce_renorm(
    const float* __restrict__ sum_buf,
    float* __restrict__ out_scale
) {
    if (threadIdx.x == 0) {
        const float act = sum_buf[0];
        const float tot = sum_buf[1];
        float s = (act > 1e-6f && tot > 1e-6f) ? (tot / act) : 1.0f;
        if (s > 8.0f) s = 8.0f;
        if (s < 1.0f) s = 1.0f;
        *out_scale = s;
    }
}

__global__ void __launch_bounds__(256) k_sb_scale_pce_by_dev(
    int BT, float* __restrict__ dst, const float* __restrict__ src, const float* __restrict__ d_scale
) {
    const float s = *d_scale;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < BT) dst[i] = src[i] * s;
}

/* ============================================================================
 * 2. Deterministic Zero-Alloc Token Selection (S3: strat_ht / topk / uniform, S4: pop_mask)
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_sb_score_and_hist(
    int BT, int k_max, int halt_k0, uint32_t active_mask,
    int policy, uint64_t seed, const uint32_t* __restrict__ rng_step,
    const uint32_t* __restrict__ targets,
    const float* __restrict__ ce_all,
    const float* __restrict__ p_ce_all,
    const float* __restrict__ hazard_all,
    const float* __restrict__ surv_all,
    float* __restrict__ out_score,
    uint32_t* __restrict__ hist
) {
    __shared__ uint32_t s_hist[kHistBins];
    const int tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();

    const int bt = blockIdx.x * blockDim.x + tid;
    if (bt < BT) {
        float sc = 0.0f;
        if (targets[bt] != 0xFFFFFFFFu) {
            if (policy == 2) {
                /* Uniform random score in [0, 10) for unbiased uniform sampling. */
                uint64_t h = splitmix64_hash(seed ^ ((uint64_t)(*rng_step) * 0xD1B54A32D192ED03ULL) ^ (uint64_t)bt);
                sc = u64_to_unit_f32(h) * 10.0f;
            } else if (policy == 3) {
                /* HAZARD-weighted expected CE: score = sum_k p_ce[k]*h[k]*ce[k] / sum_k p_ce[k]*h[k],
                 * h = hazard mass = hazard_all[k], or (1 - survival[k]) when only survival is present,
                 * or 1.0 when neither is available (degrades to p-weighted CE). */
                float wsum = 0.0f;
                sc = 0.0f;
                for (int k = halt_k0; k < k_max; ++k) {
                    if ((active_mask >> k) & 1u) {
                        const size_t idx = (size_t)k * BT + bt;
                        const float p = p_ce_all[idx];
                        float h;
                        if (hazard_all) {
                            h = hazard_all[idx];
                        } else if (surv_all) {
                            h = 1.0f - surv_all[idx];
                        } else {
                            h = 1.0f; /* degrade to p-weighted CE */
                        }
                        h = fminf(fmaxf(h, 0.0f), 1.0f);
                        if (!isfinite(h)) h = 0.0f;
                        const float w = p * h;
                        sc += w * ce_all[idx];
                        wsum += w;
                    }
                }
                if (wsum > 1e-6f) sc = sc / wsum;
                else {
                    /* Degenerate survival mass: fall back to the strat-HT score so the policy
                     * degrades gracefully to the known-good unbiased ordering. */
                    float wsum2 = 0.0f;
                    sc = 0.0f;
                    for (int k = halt_k0; k < k_max; ++k) {
                        if ((active_mask >> k) & 1u) {
                            const size_t idx = (size_t)k * BT + bt;
                            sc += p_ce_all[idx] * ce_all[idx];
                            wsum2 += p_ce_all[idx];
                        }
                    }
                    if (wsum2 > 1e-6f) sc = sc / wsum2;
                    else {
                        sc = 0.0f;
                        for (int k = k_max - 1; k >= halt_k0; --k) {
                            if ((active_mask >> k) & 1u) {
                                sc = ce_all[(size_t)k * BT + bt];
                                break;
                            }
                        }
                    }
                }
                if (!isfinite(sc)) sc = 0.0f;
                uint64_t h = splitmix64_hash(seed ^ ((uint64_t)(*rng_step) * 0x94D049BB133111EBULL) ^ (uint64_t)bt);
                sc += u64_to_unit_f32(h) * 1e-3f;
                if (sc < 0.0f) sc = 0.0f;
                if (sc > 11.999f) sc = 11.999f;
            } else {
                float wsum = 0.0f;
                for (int k = halt_k0; k < k_max; ++k) {
                    if ((active_mask >> k) & 1u) {
                        const size_t idx = (size_t)k * BT + bt;
                        const float p = p_ce_all[idx];
                        sc += p * ce_all[idx];
                        wsum += p;
                    }
                }
                if (wsum > 1e-6f) sc = sc / wsum;
                else sc = ce_all[(size_t)(k_max - 1) * BT + bt];
                /* Tiny deterministic tie-breaker < 1e-3 */
                uint64_t h = splitmix64_hash(seed ^ ((uint64_t)(*rng_step) * 0x94D049BB133111EBULL) ^ (uint64_t)bt);
                sc += u64_to_unit_f32(h) * 1e-3f;
                if (sc < 0.0f) sc = 0.0f;
                if (sc > 11.999f) sc = 11.999f;
            }
        }
        out_score[bt] = sc;
        int bin = (int)(sc * (255.0f / 12.0f));
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();
    if (s_hist[tid] != 0u) atomicAdd(&hist[tid], s_hist[tid]);
}

__global__ void __launch_bounds__(32) k_sb_hist_find_thr(
    int target_top,
    const uint32_t* __restrict__ hist,
    uint32_t* __restrict__ out_thr_bin,
    uint32_t* __restrict__ out_above_cnt,
    int32_t* __restrict__ write_top,
    int32_t* __restrict__ write_rem
) {
    if (threadIdx.x != 0) return;
    uint32_t cum = 0u;
    uint32_t thr_bin = 0u;
    uint32_t above = 0u;
    for (int b = kHistBins - 1; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (cum + c > (uint32_t)target_top) {
            thr_bin = (uint32_t)b;
            above = cum;
            break;
        }
        cum += c;
        if (b == 0) {
            thr_bin = 0u;
            above = cum;
        }
    }
    *out_thr_bin = thr_bin;
    *out_above_cnt = above;
    *write_top = 0;
    *write_rem = 0;
}

/* Phase 1: unconditionally accept all strictly-above-threshold bins into sel_idx[0..above-1] */
__global__ void __launch_bounds__(256) k_sb_partition_above(
    int BT, int target_top, int policy, int BT_sel,
    const float* __restrict__ score,
    const uint32_t* __restrict__ thr_bin_ptr,
    int32_t* __restrict__ write_top,
    int32_t* __restrict__ sel_idx,
    float* __restrict__ sel_w,
    uint8_t* __restrict__ tok_mask,
    float* __restrict__ tok_w_full
) {
    const int bt = blockIdx.x * blockDim.x + threadIdx.x;
    if (bt >= BT) return;
    const uint32_t thr = *thr_bin_ptr;
    const float sc = score[bt];
    int bin = (int)(sc * (255.0f / 12.0f));
    if (bin < 0) bin = 0;
    if (bin > 255) bin = 255;

    if ((uint32_t)bin > thr) {
        const int slot = atomicAdd(write_top, 1);
        if (slot < target_top) {
            sel_idx[slot] = bt;
            const float w = (policy == 2) ? ((float)BT / (float)BT_sel) : 1.0f;
            sel_w[slot] = w;
            tok_mask[bt] = 1u;
            tok_w_full[bt] = w;
            return;
        }
    }
    tok_mask[bt] = 0u;
    tok_w_full[bt] = 0.0f;
}

/* Phase 2: fill remaining top slots from tie bin (bin == thr) and collect remainder into rem_idx */
__global__ void __launch_bounds__(256) k_sb_partition_eq_and_rem(
    int BT, int target_top, int policy, int BT_sel,
    const float* __restrict__ score,
    const uint32_t* __restrict__ thr_bin_ptr,
    int32_t* __restrict__ write_top,
    int32_t* __restrict__ write_rem,
    int32_t* __restrict__ sel_idx,
    float* __restrict__ sel_w,
    int32_t* __restrict__ rem_idx,
    uint8_t* __restrict__ tok_mask,
    float* __restrict__ tok_w_full
) {
    const int bt = blockIdx.x * blockDim.x + threadIdx.x;
    if (bt >= BT) return;
    if (tok_mask[bt]) return;
    const uint32_t thr = *thr_bin_ptr;
    const float sc = score[bt];
    int bin = (int)(sc * (255.0f / 12.0f));
    if (bin < 0) bin = 0;
    if (bin > 255) bin = 255;

    if ((uint32_t)bin == thr) {
        const int slot = atomicAdd(write_top, 1);
        if (slot < target_top) {
            sel_idx[slot] = bt;
            const float w = (policy == 2) ? ((float)BT / (float)BT_sel) : 1.0f;
            sel_w[slot] = w;
            tok_mask[bt] = 1u;
            tok_w_full[bt] = w;
            return;
        }
    }
    if ((policy == 0 || policy == 3) && rem_idx != nullptr) {
        const int rslot = atomicAdd(write_rem, 1);
        if (rslot < BT) rem_idx[rslot] = bt;
    }
}

/* Sample R = BT_sel - target_top uniformly from rem_idx[0..n_rem-1] with exact HT weight n_rem / R!
 * Uses coprime affine permutation mod n_rem so samples are strictly WITHOUT replacement and 100% uniform!
 */
__global__ void __launch_bounds__(256) k_sb_sample_rem_ht(
    int target_top, int BT_sel, int BT, uint64_t seed, const uint32_t* __restrict__ rng_step,
    const int32_t* __restrict__ write_rem,
    const int32_t* __restrict__ rem_idx,
    int32_t* __restrict__ sel_idx,
    float* __restrict__ sel_w,
    uint8_t* __restrict__ tok_mask,
    float* __restrict__ tok_w_full,
    int32_t* __restrict__ out_n_sel
) {
    const int R = BT_sel - target_top;
    const int n_rem = BT - target_top;
    (void)write_rem;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && out_n_sel) {
        if (n_rem <= 0 || R <= 0)
            *out_n_sel = (target_top > 0) ? target_top : 0;
        else
            *out_n_sel = BT_sel;
    }
    if (i >= R || R <= 0 || n_rem <= 0) return;

    /* Pick random starting offset and coprime step for exact without-replacement uniform sample. */
    const uint64_t s = splitmix64_hash(seed ^ ((uint64_t)(*rng_step) * 0x517CC1B727220A95ULL));
    uint32_t offset = (uint32_t)(s % (uint64_t)n_rem);
    /* Since n_rem might share factors with a fixed stride, pick odd stride coprime to n_rem (small deterministic search). */
    uint32_t stride = (uint32_t)((splitmix64_hash(s ^ 0x123456789ABCDEFULL) % (uint64_t)n_rem) | 1u);
    if (n_rem > 2) {
        for (int tries = 0; tries < 64; ++tries) {
            uint32_t a = stride, b = (uint32_t)n_rem;
            while (b != 0u) { uint32_t t = a % b; a = b; b = t; }
            if (a == 1u) break;
            stride = (stride + 2u) % (uint32_t)n_rem;
            if (stride == 0u) stride = 1u;
        }
    } else {
        stride = 1u;
    }
    const int pos = (int)(((uint64_t)offset + (uint64_t)i * (uint64_t)stride) % (uint64_t)n_rem);
    const int bt = rem_idx[pos];
    const float w_ht = (float)n_rem / (float)R;
    sel_idx[target_top + i] = bt;
    sel_w[target_top + i] = w_ht;
    tok_mask[bt] = 1u;
    tok_w_full[bt] = w_ht;
}

/* S4: Exact Pop-Survival Mask compaction for tick k (optionally capped to cap_bt). */
__global__ void __launch_bounds__(256) k_sb_compact_pop_alive(
    int BT, int k, int k_max, int cap_bt, float pop_eps, int mask_final,
    const float* __restrict__ survival_k,
    const float* __restrict__ p_ce_k,
    const uint32_t* __restrict__ targets,
    int32_t* __restrict__ write_alive,
    int32_t* __restrict__ sel_idx,
    float* __restrict__ sel_w,
    uint8_t* __restrict__ tok_mask,
    float* __restrict__ tok_w_full
) {
    const int bt = blockIdx.x * blockDim.x + threadIdx.x;
    if (bt >= BT) return;
    const bool valid_tgt = (targets[bt] != 0xFFFFFFFFu);
    const float surv = survival_k[bt];
    const float pce = p_ce_k[bt];
    bool alive = false;
    if (valid_tgt) {
        if (k + 1 < k_max) {
            alive = (surv >= pop_eps);
        } else {
            alive = mask_final ? (surv >= pop_eps) : (surv >= pop_eps || pce >= pop_eps);
        }
    }
    if (alive) {
        const int slot = atomicAdd(write_alive, 1);
        if (slot < cap_bt) {
            sel_idx[slot] = bt;
            sel_w[slot] = 1.0f;
            tok_mask[bt] = 1u;
            tok_w_full[bt] = 1.0f;
        } else {
            tok_mask[bt] = 0u;
            tok_w_full[bt] = 0.0f;
        }
    } else {
        tok_mask[bt] = 0u;
        tok_w_full[bt] = 0.0f;
    }
}

__global__ void __launch_bounds__(32) k_sb_finalize_pop_count(
    int cap_bt,
    const int32_t* __restrict__ write_alive,
    int32_t* __restrict__ out_n_sel,
    int32_t* __restrict__ out_n_sel_pad,
    int32_t* __restrict__ out_alive_tk,
    int32_t* __restrict__ sel_idx,
    float* __restrict__ sel_w
) {
    if (threadIdx.x != 0) return;
    int raw = *write_alive;
    if (raw < 0) raw = 0;
    if (raw > cap_bt) raw = cap_bt;
    const int pad = (raw + 63) & ~63;
    *out_n_sel = raw;
    *out_n_sel_pad = (pad <= cap_bt) ? pad : cap_bt;
    if (out_alive_tk) *out_alive_tk = raw;
    /* Zero pad weights so padded tail rows emit ZERO gradient! */
    const int end = (pad <= cap_bt) ? pad : cap_bt;
    for (int i = raw; i < end; ++i) {
        sel_idx[i] = 0;
        sel_w[i] = 0.0f;
    }
}

/* Record per-tick stats on device (graph-safe). */
__global__ void __launch_bounds__(32) k_sb_bump_alive_stat(
    const int32_t* __restrict__ d_n_sel,
    uint64_t* __restrict__ stat_sum,
    uint64_t* __restrict__ stat_den,
    int BT
) {
    if (threadIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(stat_sum), (unsigned long long)(*d_n_sel));
        atomicAdd(reinterpret_cast<unsigned long long*>(stat_den), (unsigned long long)BT);
    }
}

__global__ void __launch_bounds__(32) k_sb_bump_u64(uint64_t* __restrict__ stat, uint64_t inc) {
    if (threadIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(stat), (unsigned long long)inc);
    }
}

/* ============================================================================
 * 3. Gather / Scatter / Compacting Kernels (100% Graph-Safe via d_n_sel)
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_sb_gather_bf16_rows(
    int n_cap, const int32_t* __restrict__ d_n_sel, int D,
    const int32_t* __restrict__ sel_idx,
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    if (((D & 7) == 0) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const int n8 = D >> 3;
        const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
        const int lane = threadIdx.x & 31;
        if (row >= n_cap) return;
        const bool alive = (row < n_sel);
        const int src_row = alive ? sel_idx[row] : 0;
        for (int c = lane; c < n8; c += 32) {
            reinterpret_cast<uint4*>(dst + (size_t)row * D)[c] = alive
                ? __ldg(reinterpret_cast<const uint4*>(src + (size_t)src_row * D) + c)
                : uint4{0u, 0u, 0u, 0u};
        }
        return;
    }
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_cap * D;
    if (idx >= total) return;
    const int row = (int)(idx / (size_t)D);
    const int col = (int)(idx - (size_t)row * (size_t)D);
    dst[idx] = (row < n_sel) ? src[(size_t)sel_idx[row] * D + col] : __float2bfloat16_rn(0.0f);
}

__global__ void __launch_bounds__(256) k_sb_gather_bf16_rows_weighted(
    int n_cap, const int32_t* __restrict__ d_n_sel, int D,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ sel_w,
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_cap) return;
    const bool alive = (row < n_sel);
    const float w = alive ? sel_w[row] : 0.0f;
    const int src_row = alive ? sel_idx[row] : 0;
    if (((D & 7) == 0) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const int n8 = D >> 3;
        for (int c = lane; c < n8; c += 32) {
            if (!alive || w == 0.0f) {
                reinterpret_cast<uint4*>(dst + (size_t)row * D)[c] = uint4{0u, 0u, 0u, 0u};
            } else {
                const uint4 sr = __ldg(reinterpret_cast<const uint4*>(src + (size_t)src_row * D) + c);
                if (w == 1.0f) {
                    reinterpret_cast<uint4*>(dst + (size_t)row * D)[c] = sr;
                } else {
                    const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sr);
                    uint4 out;
                    uint32_t* op = reinterpret_cast<uint32_t*>(&out);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f = __bfloat1622float2(sb[i]);
                        op[i] = sb_pack_bf16x2(f.x * w, f.y * w);
                    }
                    reinterpret_cast<uint4*>(dst + (size_t)row * D)[c] = out;
                }
            }
        }
        return;
    }
    for (int c = lane; c < D; c += 32) {
        dst[(size_t)row * D + c] = alive
            ? __float2bfloat16_rn(__bfloat162float(src[(size_t)src_row * D + c]) * w)
            : __float2bfloat16_rn(0.0f);
    }
}

__global__ void __launch_bounds__(256) k_sb_gather_f32(
    int n_cap, const int32_t* __restrict__ d_n_sel, int D,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ sel_w, /* optional multiplier */
    const float* __restrict__ src,
    float* __restrict__ dst
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n_cap * D;
    if (idx >= total) return;
    const int row = (int)(idx / (size_t)D);
    const int col = (int)(idx - (size_t)row * (size_t)D);
    if (row < n_sel) {
        const float w = sel_w ? sel_w[row] : 1.0f;
        dst[idx] = src[(size_t)sel_idx[row] * D + col] * w;
    } else {
        dst[idx] = 0.0f;
    }
}

__global__ void __launch_bounds__(256) k_sb_gather_u32(
    int n_cap, const int32_t* __restrict__ d_n_sel,
    const int32_t* __restrict__ sel_idx,
    const uint32_t* __restrict__ src,
    uint32_t* __restrict__ dst
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cap) return;
    dst[i] = (i < n_sel) ? src[sel_idx[i]] : 0xFFFFFFFFu;
}

__global__ void __launch_bounds__(256) k_sb_gather_ltm_meta(
    int n_cap, const int32_t* __restrict__ d_n_sel, int hm,
    const int32_t* __restrict__ sel_idx,
    const int32_t* __restrict__ src_slot, int32_t* __restrict__ dst_slot,
    const uint16_t* __restrict__ src_i, uint16_t* __restrict__ dst_i,
    const uint16_t* __restrict__ src_j, uint16_t* __restrict__ dst_j,
    const float* __restrict__ src_w, float* __restrict__ dst_w
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_cap) return;
    const bool alive = (row < n_sel);
    const int srow = alive ? sel_idx[row] : 0;
    for (int m = lane; m < hm; m += 32) {
        const size_t di = (size_t)row * hm + m;
        if (alive) {
            const size_t si = (size_t)srow * hm + m;
            dst_slot[di] = src_slot[si];
            dst_i[di] = src_i[si];
            dst_j[di] = src_j[si];
            dst_w[di] = src_w[si];
        } else {
            dst_slot[di] = 0;
            dst_i[di] = 0;
            dst_j[di] = 0;
            dst_w[di] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(256) k_sb_scatter_bf16_rows(
    int n_cap, const int32_t* __restrict__ d_n_sel, int D,
    const int32_t* __restrict__ sel_idx,
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n_sel) return;
    const int dst_row = sel_idx[row];
    if (((D & 7) == 0) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const int n8 = D >> 3;
        for (int c = lane; c < n8; c += 32) {
            reinterpret_cast<uint4*>(dst + (size_t)dst_row * D)[c] =
                __ldg(reinterpret_cast<const uint4*>(src + (size_t)row * D) + c);
        }
        return;
    }
    for (int c = lane; c < D; c += 32) {
        dst[(size_t)dst_row * D + c] = src[(size_t)row * D + c];
    }
}

/* ============================================================================
 * 4. Compacted MoE Re-Packing for Selected Tokens (S3/S4/S5)
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_sb_moe_repack_count(
    int n_cap, const int32_t* __restrict__ d_n_sel, int K_exp,
    const int32_t* __restrict__ sel_idx,
    const int32_t* __restrict__ top_idx_full,
    int32_t* __restrict__ sel_cnt
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_sel) return;
    const int bt = sel_idx[row];
    for (int r = 0; r < K_exp; ++r) {
        const int e = top_idx_full[(size_t)bt * K_exp + r];
        if (e >= 0) atomicAdd(&sel_cnt[e], 1);
    }
}

__global__ void __launch_bounds__(32) k_sb_moe_repack_prefix(
    int E, const int32_t* __restrict__ cnt,
    int32_t* __restrict__ off, int32_t* __restrict__ pad_off, int32_t* __restrict__ write_pos
) {
    if (threadIdx.x != 0) return;
    int c0 = 0, p0 = 0;
    for (int e = 0; e < E; ++e) {
        off[e] = c0;
        pad_off[e] = p0;
        write_pos[e] = c0;
        const int ce = cnt[e];
        c0 += ce;
        p0 += (ce + 63) & ~63;
    }
    off[E] = c0;
    pad_off[E] = p0;
}

__global__ void __launch_bounds__(256) k_sb_moe_repack_scatter(
    int n_cap, const int32_t* __restrict__ d_n_sel, int K_exp,
    int d_exp_gu, int d_exp, int d_z, int has_h_fp8, int has_h_mx,
    const int32_t* __restrict__ sel_idx,
    const int32_t* __restrict__ top_idx_full,
    const int32_t* __restrict__ perm_slot_full,
    const float* __restrict__ top_sig_full,
    const float* __restrict__ top_w_full,
    const __nv_bfloat16* __restrict__ gu_perm_full,
    const __nv_bfloat16* __restrict__ out_perm_full,
    const uint8_t* __restrict__ h_fp8_full,
    const float* __restrict__ s_h_full,
    const uint8_t* __restrict__ s_h_mx_full,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ sel_perm_tok,
    int32_t* __restrict__ sel_top_idx,
    int32_t* __restrict__ sel_perm_slot,
    float* __restrict__ sel_top_sig,
    float* __restrict__ sel_top_w,
    __nv_bfloat16* __restrict__ sel_gu_perm,
    __nv_bfloat16* __restrict__ sel_out_perm,
    uint8_t* __restrict__ sel_h_fp8,
    float* __restrict__ sel_s_h,
    uint8_t* __restrict__ sel_s_h_mx
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int pair = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row = pair / K_exp;
    const int r = pair - row * K_exp;
    if (row >= n_cap) return;
    if (row >= n_sel) {
        if (lane == 0) {
            sel_top_idx[(size_t)row * K_exp + r] = -1;
            sel_perm_slot[(size_t)row * K_exp + r] = 0;
            sel_top_sig[(size_t)row * K_exp + r] = 0.0f;
            sel_top_w[(size_t)row * K_exp + r] = 0.0f;
        }
        return;
    }

    const int bt = sel_idx[row];
    const size_t src_p = (size_t)bt * K_exp + r;
    const size_t dst_p = (size_t)row * K_exp + r;
    int e = 0, old_slot = 0, new_slot = 0;
    if (lane == 0) {
        e = top_idx_full[src_p];
        old_slot = perm_slot_full[src_p];
        new_slot = atomicAdd(&write_pos[e], 1);
        sel_top_idx[dst_p] = e;
        sel_perm_slot[dst_p] = new_slot;
        sel_perm_tok[new_slot] = row;
        sel_top_sig[dst_p] = top_sig_full[src_p];
        sel_top_w[dst_p] = top_w_full[src_p];
        if (has_h_fp8 && s_h_full) sel_s_h[new_slot] = s_h_full[old_slot];
    }
    old_slot = __shfl_sync(0xffffffffu, old_slot, 0);
    new_slot = __shfl_sync(0xffffffffu, new_slot, 0);

    if (((d_exp_gu & 7) == 0) && ((((uintptr_t)gu_perm_full | (uintptr_t)sel_gu_perm) & 15u) == 0u)) {
        const int n8 = d_exp_gu >> 3;
        const uint4* sp = reinterpret_cast<const uint4*>(gu_perm_full + (size_t)old_slot * d_exp_gu);
        uint4* dp = reinterpret_cast<uint4*>(sel_gu_perm + (size_t)new_slot * d_exp_gu);
        for (int c = lane; c < n8; c += 32) dp[c] = __ldg(sp + c);
    } else {
        for (int c = lane; c < d_exp_gu; c += 32) {
            sel_gu_perm[(size_t)new_slot * d_exp_gu + c] = gu_perm_full[(size_t)old_slot * d_exp_gu + c];
        }
    }
    if (((d_z & 7) == 0) && ((((uintptr_t)out_perm_full | (uintptr_t)sel_out_perm) & 15u) == 0u)) {
        const int n8 = d_z >> 3;
        const uint4* sp = reinterpret_cast<const uint4*>(out_perm_full + (size_t)old_slot * d_z);
        uint4* dp = reinterpret_cast<uint4*>(sel_out_perm + (size_t)new_slot * d_z);
        for (int c = lane; c < n8; c += 32) dp[c] = __ldg(sp + c);
    } else {
        for (int c = lane; c < d_z; c += 32) {
            sel_out_perm[(size_t)new_slot * d_z + c] = out_perm_full[(size_t)old_slot * d_z + c];
        }
    }
    if (has_h_fp8 && h_fp8_full && sel_h_fp8) {
        if (((d_exp & 15) == 0) && ((((uintptr_t)h_fp8_full | (uintptr_t)sel_h_fp8) & 15u) == 0u)) {
            const int n16 = d_exp >> 4;
            const uint4* sp = reinterpret_cast<const uint4*>(h_fp8_full + (size_t)old_slot * d_exp);
            uint4* dp = reinterpret_cast<uint4*>(sel_h_fp8 + (size_t)new_slot * d_exp);
            for (int c = lane; c < n16; c += 32) dp[c] = __ldg(sp + c);
        } else {
            for (int c = lane; c < d_exp; c += 32) {
                sel_h_fp8[(size_t)new_slot * d_exp + c] = h_fp8_full[(size_t)old_slot * d_exp + c];
            }
        }
    }
    if (has_h_mx && s_h_mx_full && sel_s_h_mx) {
        const int kb = (d_exp + 31) >> 5;
        for (int c = lane; c < kb; c += 32) {
            sel_s_h_mx[(size_t)new_slot * kb + c] = s_h_mx_full[(size_t)old_slot * kb + c];
        }
    }
}

/* ============================================================================
 * 5. Exact Selected-Query Episodic Backward (d_k_h = d_v_h = 64, 1 warp/query-head!)
 * ZERO wasted FLOPs on dropped tokens! Direct math match to subquad_episodic_bwd.
 * ============================================================================ */
template <int EP_MODE>
__global__ void __launch_bounds__(256) k_sb_ep_bwd_sel_d64(
    int n_cap, const int32_t* __restrict__ d_n_sel,
    int B, int T, int H_ep, int W, int C, int n_chunks, int m_ep,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ sel_w, /* HT weight already baked into d_out_r_sel! */
    const __nv_bfloat16* __restrict__ q_full,
    const __nv_bfloat16* __restrict__ k_full,
    const __nv_bfloat16* __restrict__ v_full,
    const __nv_bfloat16* __restrict__ land_k,
    const __nv_bfloat16* __restrict__ land_v,
    const float* __restrict__ log_decay,
    const float* __restrict__ b_null,
    const __nv_bfloat16* __restrict__ out_r_full,
    const float* __restrict__ lse_or_z,
    const int32_t* __restrict__ top_land_idx,
    const __nv_bfloat16* __restrict__ d_out_r_sel,
    __nv_bfloat16* __restrict__ d_q_sel,
    float* __restrict__ d_k_f32,
    float* __restrict__ d_v_f32,
    float* __restrict__ d_land_k_f32,
    float* __restrict__ d_land_v_f32,
    float* __restrict__ d_log_decay,
    float* __restrict__ d_b_null
) {
    (void)sel_w;
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int h = blockIdx.y;
    if (h >= H_ep || row >= n_cap) return;
    if (row >= n_sel) {
        const size_t dq_off = ((size_t)row * H_ep + h) * 64u + lane * 2u;
        *reinterpret_cast<uint32_t*>(d_q_sel + dq_off) = 0u;
        return;
    }

    const int bt = sel_idx[row];
    const int b = bt / T;
    const int t = bt - b * T;
    if (b >= B) return;

    constexpr float inv_sqrt_dk = 0.125f;
    const size_t stride = (size_t)H_ep * 64u;
    const size_t base_bt = (size_t)bt * stride + h * 64u;
    const size_t base_bh = ((size_t)b * H_ep + h) * T + t;
    const size_t land_base_b = (size_t)b * n_chunks;

    const float2 q2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(q_full + base_bt + lane * 2));
    const float2 do2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(d_out_r_sel + ((size_t)row * H_ep + h) * 64u + lane * 2));
    const float2 o2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(out_r_full + base_bt + lane * 2));
    const float D = sb_warp_sum(fmaf(do2.x, o2.x, do2.y * o2.y));

    const float log_d = __ldg(log_decay + h);
    const float decay = expf(log_d);
    const float b_null_v = __ldg(b_null + h);
    const float stat = __ldg(lse_or_z + base_bh);
    const float inv_z = (EP_MODE == 1) ? (1.0f / stat) : 0.0f;

    float dq0 = 0.0f, dq1 = 0.0f;
    float d_decay_acc = 0.0f;
    float d_bnull_acc = 0.0f;

    /* 1. Exact local causal sliding window [max(0, t - W + 1) .. t]. */
    const int j_lo = (t - W + 1 > 0) ? (t - W + 1) : 0;
    const size_t b_off = (size_t)b * T * stride + h * 64u;
    for (int j = j_lo; j <= t; ++j) {
        const size_t kv_off = b_off + (size_t)j * stride + lane * 2u;
        const float2 k2 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(k_full + kv_off)));
        const float2 v2 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(v_full + kv_off)));
        const float dot_qk = sb_warp_sum(fmaf(q2.x, k2.x, q2.y * k2.y));
        const float dot_dov = sb_warp_sum(fmaf(do2.x, v2.x, do2.y * v2.y));
        const float dist = (float)(t - j);
        float w = 0.0f, ds = 0.0f;
        if constexpr (EP_MODE == 0) {
            const float s = dot_qk * inv_sqrt_dk - decay * dist;
            w = expf(s - stat);
            ds = w * (dot_dov - D);
        } else {
            const float rv = dot_qk * inv_sqrt_dk - decay * dist + b_null_v;
            if (rv > 0.0f) {
                w = (rv * rv) * inv_z;
                ds = (2.0f * rv * inv_z) * (dot_dov - D);
                d_bnull_acc += ds;
            }
        }
        const float ds_q = ds * inv_sqrt_dk;
        dq0 = fmaf(ds_q, k2.x, dq0);
        dq1 = fmaf(ds_q, k2.y, dq1);
        d_decay_acc = fmaf(ds, -dist, d_decay_acc);
        const float dk0 = ds_q * q2.x;
        const float dk1 = ds_q * q2.y;
        const float dv0 = w * do2.x;
        const float dv1 = w * do2.y;
        if (dk0 != 0.0f) sb_red_add_f32(d_k_f32 + kv_off + 0, dk0);
        if (dk1 != 0.0f) sb_red_add_f32(d_k_f32 + kv_off + 1, dk1);
        if (dv0 != 0.0f) sb_red_add_f32(d_v_f32 + kv_off + 0, dv0);
        if (dv1 != 0.0f) sb_red_add_f32(d_v_f32 + kv_off + 1, dv1);
    }

    /* 2. Sparse top-m_ep eligible landmarks. */
    const int half_c = C >> 1;
    if (m_ep > 0 && n_chunks > 0 && land_k && land_v && top_land_idx) {
        const size_t idx_base = base_bh * (size_t)m_ep;
        for (int m = 0; m < m_ep; ++m) {
            const int c_id = __ldg(top_land_idx + idx_base + m);
            if (c_id < 0 || c_id >= n_chunks) continue;
            const size_t l_off = (land_base_b + (size_t)c_id) * stride + h * 64u + lane * 2u;
            const float2 k2 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(land_k + l_off)));
            const float2 v2 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(land_v + l_off)));
            const float dot_qk = sb_warp_sum(fmaf(q2.x, k2.x, q2.y * k2.y));
            const float dot_dov = sb_warp_sum(fmaf(do2.x, v2.x, do2.y * v2.y));
            const float c_pos = (float)(c_id * C + half_c);
            const float dist = (float)t - c_pos;
            float w = 0.0f, ds = 0.0f;
            if constexpr (EP_MODE == 0) {
                const float s = dot_qk * inv_sqrt_dk - decay * dist;
                w = expf(s - stat);
                ds = w * (dot_dov - D);
            } else {
                const float rv = dot_qk * inv_sqrt_dk - decay * dist + b_null_v;
                if (rv > 0.0f) {
                    w = (rv * rv) * inv_z;
                    ds = (2.0f * rv * inv_z) * (dot_dov - D);
                    d_bnull_acc += ds;
                }
            }
            const float ds_q = ds * inv_sqrt_dk;
            dq0 = fmaf(ds_q, k2.x, dq0);
            dq1 = fmaf(ds_q, k2.y, dq1);
            d_decay_acc = fmaf(ds, -dist, d_decay_acc);
            if (d_land_k_f32) {
                const float dk0 = ds_q * q2.x;
                const float dk1 = ds_q * q2.y;
                if (dk0 != 0.0f) sb_red_add_f32(d_land_k_f32 + l_off + 0, dk0);
                if (dk1 != 0.0f) sb_red_add_f32(d_land_k_f32 + l_off + 1, dk1);
            }
            if (d_land_v_f32) {
                const float dv0 = w * do2.x;
                const float dv1 = w * do2.y;
                if (dv0 != 0.0f) sb_red_add_f32(d_land_v_f32 + l_off + 0, dv0);
                if (dv1 != 0.0f) sb_red_add_f32(d_land_v_f32 + l_off + 1, dv1);
            }
        }
    }

    /* 3. Null slot gradient (EP_MODE == 0 only; EP_MODE == 1 accumulated b_null bias grad above). */
    if (lane == 0) {
        if constexpr (EP_MODE == 0) {
            const float p_null = expf(b_null_v - stat);
            d_bnull_acc = -p_null * D;
        }
        const float d_log_d = d_decay_acc * decay;
        if (d_log_d != 0.0f) sb_red_add_f32(d_log_decay + h, d_log_d);
        if (d_bnull_acc != 0.0f) sb_red_add_f32(d_b_null + h, d_bnull_acc);
    }

    const size_t dq_off = ((size_t)row * H_ep + h) * 64u + lane * 2u;
    *reinterpret_cast<uint32_t*>(d_q_sel + dq_off) = sb_pack_bf16x2(dq0, dq1);
}

/* ============================================================================
 * 6. Selected-Query Masked OutHead / Gate Helper (for zeroing dead tail)
 * ============================================================================ */
__global__ void __launch_bounds__(256) k_sb_rope_half_sel(
    int n_cap, const int32_t* __restrict__ d_n_sel,
    int T, int H_ep, int d_h, int inverse,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ rope_inv_freq,
    __nv_bfloat16* __restrict__ x
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int half = d_h >> 1;
    const size_t total = (size_t)n_sel * H_ep * half;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int j = (int)(idx % (size_t)half);
    const size_t tmp = idx / (size_t)half;
    const int h = (int)(tmp % (size_t)H_ep);
    const int row = (int)(tmp / (size_t)H_ep);
    const int bt = sel_idx[row];
    const int pos = bt % T;
    const float theta = (float)pos * rope_inv_freq[j];
    const float cs = __cosf(theta);
    const float sn = inverse ? -__sinf(theta) : __sinf(theta);
    const size_t off0 = ((size_t)row * H_ep + h) * d_h + j;
    const size_t off1 = off0 + half;
    const float x0 = __bfloat162float(x[off0]);
    const float x1 = __bfloat162float(x[off1]);
    x[off0] = __float2bfloat16_rn(x0 * cs - x1 * sn);
    x[off1] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

/* Compute exact per-token forward mask for S4/S5 pop pruning without altering baseline path. */
__global__ void __launch_bounds__(256) k_sb_pack_d256_zero_dead(
    int BT, int D, const uint8_t* __restrict__ alive_mask, __nv_bfloat16* __restrict__ x
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT || alive_mask[bt]) return;
    const int n8 = D >> 3;
    for (int c = lane; c < n8; c += 32) {
        reinterpret_cast<uint4*>(x + (size_t)bt * D)[c] = uint4{0u, 0u, 0u, 0u};
    }
}

/* Copy alive_mask[bt] -> dst_f32[bt] = alive_mask[bt] ? src[bt] : 0.0f. */
__global__ void __launch_bounds__(256) k_sb_mask_pce_slice(
    int BT, const uint8_t* __restrict__ alive_mask,
    const float* __restrict__ src, float* __restrict__ dst
) {
    const int bt = blockIdx.x * blockDim.x + threadIdx.x;
    if (bt < BT) dst[bt] = alive_mask[bt] ? src[bt] : 0.0f;
}

/* Exact strictly-uniform without-replacement sampling (0 histogram bias!) */
__global__ void __launch_bounds__(256) k_sb_sample_uniform_direct(
    int BT, int BT_sel, uint64_t seed, const uint32_t* __restrict__ rng_step,
    int32_t* __restrict__ sel_idx,
    float* __restrict__ sel_w,
    uint8_t* __restrict__ tok_mask,
    float* __restrict__ tok_w_full,
    int32_t* __restrict__ out_n_sel
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && out_n_sel) *out_n_sel = BT_sel;
    if (i >= BT_sel || BT <= 0) return;
    const uint64_t s = splitmix64_hash(seed ^ ((uint64_t)(*rng_step) * 0xBF58476D1CE4E5B9ULL));
    const uint32_t offset = (uint32_t)(s % (uint64_t)BT);
    uint32_t stride = (uint32_t)((splitmix64_hash(s ^ 0xA5A5A5A55A5A5A5AULL) % (uint64_t)BT) | 1u);
    if (BT > 2) {
        for (int tries = 0; tries < 64; ++tries) {
            uint32_t a = stride, b = (uint32_t)BT;
            while (b != 0u) { uint32_t t = a % b; a = b; b = t; }
            if (a == 1u) break;
            stride = (stride + 2u) % (uint32_t)BT;
            if (stride == 0u) stride = 1u;
        }
    } else {
        stride = 1u;
    }
    const int bt = (int)(((uint64_t)offset + (uint64_t)i * (uint64_t)stride) % (uint64_t)BT);
    const float w_ht = (float)BT / (float)BT_sel;
    sel_idx[i] = bt;
    sel_w[i] = w_ht;
    tok_mask[bt] = 1u;
    tok_w_full[bt] = w_ht;
}

/* Snapshot per-tick mask/weights/indices for parity inspection. */
__global__ void __launch_bounds__(256) k_sb_save_sel_info(
    int BT, int k,
    const int32_t* __restrict__ d_n_sel,
    const uint8_t* __restrict__ tok_mask,
    const float* __restrict__ tok_w_full,
    const int32_t* __restrict__ sel_idx,
    uint8_t* __restrict__ pop_mask_tk,
    float* __restrict__ pop_w_tk,
    int32_t* __restrict__ pop_idx_tk,
    int32_t* __restrict__ alive_cnt_tk
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0 && alive_cnt_tk && d_n_sel) alive_cnt_tk[k] = *d_n_sel;
    if (i >= BT) return;
    const size_t off = (size_t)k * BT + i;
    if (pop_mask_tk && tok_mask) pop_mask_tk[off] = tok_mask[i];
    if (pop_w_tk && tok_w_full) pop_w_tk[off] = tok_w_full[i];
    if (pop_idx_tk && sel_idx) pop_idx_tk[off] = sel_idx[i];
}

/* Gather uint8 mask slice or scatter d_q_sel -> d_q_full is not needed since ep_bwd_sel writes d_q_sel directly. */
__global__ void __launch_bounds__(256) k_sb_zero_unselected_carry(
    int BT, int D, const uint8_t* __restrict__ tok_mask, __nv_bfloat16* __restrict__ d_z_carry
) {
    const int lane = threadIdx.x & 31;
    const int bt = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (bt >= BT || tok_mask[bt]) return;
    const int n8 = D >> 3;
    for (int c = lane; c < n8; c += 32) {
        reinterpret_cast<uint4*>(d_z_carry + (size_t)bt * D)[c] = uint4{0u, 0u, 0u, 0u};
    }
}

/* Check device alive count -> clamp zeroed pad tail for d_p_ce / d_d_h / d_effort. */
__global__ void __launch_bounds__(256) k_sb_gather_and_scale_ce_meta(
    int n_cap, const int32_t* __restrict__ d_n_sel,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ sel_w,
    float ce_scale,
    const float* __restrict__ p_ce_full,
    const float* __restrict__ d_h_full,
    const float* __restrict__ d_eff_full,
    float* __restrict__ sel_p_ce,
    float* __restrict__ sel_d_h,
    float* __restrict__ sel_d_eff
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cap) return;
    if (i < n_sel) {
        const int bt = sel_idx[i];
        const float w = sel_w[i];
        sel_p_ce[i] = p_ce_full[bt] * w * ce_scale;
        sel_d_h[i] = d_h_full[bt] * w;
        sel_d_eff[i] = d_eff_full[bt] * w;
    } else {
        sel_p_ce[i] = 0.0f;
        sel_d_h[i] = 0.0f;
        sel_d_eff[i] = 0.0f;
    }
}

/* Variant reading ce_scale from device pointer (for graph-safe ce_renorm). */
__global__ void __launch_bounds__(256) k_sb_gather_and_scale_ce_meta_dev(
    int n_cap, const int32_t* __restrict__ d_n_sel,
    const int32_t* __restrict__ sel_idx,
    const float* __restrict__ sel_w,
    const float* __restrict__ d_ce_scale,
    const float* __restrict__ p_ce_full,
    const float* __restrict__ d_h_full,
    const float* __restrict__ d_eff_full,
    float* __restrict__ sel_p_ce,
    float* __restrict__ sel_d_h,
    float* __restrict__ sel_d_eff
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const float ce_scale = d_ce_scale ? (*d_ce_scale) : 1.0f;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cap) return;
    if (i < n_sel) {
        const int bt = sel_idx[i];
        const float w = sel_w[i];
        sel_p_ce[i] = p_ce_full[bt] * w * ce_scale;
        sel_d_h[i] = d_h_full[bt] * w;
        sel_d_eff[i] = d_eff_full[bt] * w;
    } else {
        sel_p_ce[i] = 0.0f;
        sel_d_h[i] = 0.0f;
        sel_d_eff[i] = 0.0f;
    }
}

__global__ void __launch_bounds__(256) k_sb_zero_tail_bf16(
    int n_cap, const int32_t* __restrict__ d_n_sel, int D, __nv_bfloat16* __restrict__ dst
) {
    const int n_sel = d_n_sel ? *d_n_sel : n_cap;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row < n_sel || row >= n_cap) return;
    if (((D & 7) == 0) && ((((uintptr_t)dst) & 15u) == 0u)) {
        const int n8 = D >> 3;
        for (int c = lane; c < n8; c += 32) {
            reinterpret_cast<uint4*>(dst + (size_t)row * D)[c] = uint4{0u, 0u, 0u, 0u};
        }
    } else {
        for (int c = lane; c < D; c += 32) {
            dst[(size_t)row * D + c] = __float2bfloat16_rn(0.0f);
        }
    }
}

/* Also gather d_z_carry rows directly using sel_idx (and optionally zero/keep weight 1.0!). */
} /* namespace qv7_selbwd */

#endif /* QUARTZ_V7_SELBWD_CUH */
