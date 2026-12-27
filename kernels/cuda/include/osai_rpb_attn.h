#ifndef OSAI_RPB_ATTN_H
#define OSAI_RPB_ATTN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller Standalone CUDA/PTX Kernel Pack for Inkling-2-3.76B-Grafted
 *   - Inline PTX mma.sync.m16n8k16 Flash-RPB-Sink Attention (Fwd + Exact Bwd)
 *   - L2Clip + Optional Scale + Optional Full-Layer tau(pos) (Fwd + Exact Bwd)
 *   - Inkling-2 Static & Dynamic 4-Tap Causal ShortConv (Fwd + Exact Bwd)
 *
 * Targets: NVIDIA Hopper (sm_90a) & Blackwell (sm_120a).
 * Standalone C ABI:
 *   - `ctx_stream`: cudaStream_t cast to void* (NULL selects default stream 0).
 *   - ZERO std::mutex / std::lock_guard.
 *   - ZERO host syncs, ZERO runtime cudaMalloc (100% CUDA-Graph capturable).
 *   - Static shared memory strictly <= 48 KB per block on all kernels.
 *
 * All functions return 0 on success, non-zero (negative validation code or
 * cudaError_t) on error.
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * 1. Flash-RPB-Sink Causal / Sliding-Window GQA Attention (Dh == 128)
 *
 *   Zero-copy [B, T, H, Dh] BF16 layouts (matches linear Q/K/V/O with zero
 *   transpose):
 *     Q_bf16:          [B, T, H,   128]        BF16 (pre L2-clipped + tau-scaled)
 *     K_bf16, V_bf16:  [B, T, Hkv, 128]        BF16 (pre conv + clip / RMSNorm)
 *     rel_logits_bf16: [B, T, H,   rel_extent] BF16 (r @ rel_logits_proj.proj)
 *     sink_bf16:       [B, T, H]               BF16 (attn_sink_proj output)
 *     O_bf16:          [B, T, H,   128]        BF16
 *     lse_f32:         [B, H, T]               FP32 (natural-log LSE of un-sinked S)
 *
 *   Forward math for valid (q, k) with 0 <= k <= q and
 *   (window_size <= 0 || q - k < window_size):
 *     score(q, k) = dot(Q[b,q,h], K[b,k,hkv]) / sqrt(128)
 *                 + rel_logits[b, q, h, min(q - k, rel_extent - 1)]
 *     lse[b,h,q]  = logsumexp_k(score(q, k))
 *     p(q, k)     = exp(score(q, k) - lse[b,h,q])
 *     sink_gate   = sigmoid(lse[b,h,q] - sink[b,q,h])
 *     O[b,q,h,:]  = (sum_k p(q, k) * V[b,k,hkv,:]) * sink_gate
 *
 *   Constraints: B >= 1, T >= 1, H >= 1, Hkv >= 1, H % Hkv == 0,
 *                Dh == 128, rel_extent >= 1.
 * --------------------------------------------------------------------------- */
int osai_rpb_attn_fwd(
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
);

/* Exact backward for Flash-RPB-Sink Attention (zero atomics for dQ, dK, dV,
 * d_rel_logits, and d_sink; zero internal cudaMemsetAsync!).
 *
 *   Exact closed-form sink derivatives:
 *     g               = sigmoid(lse - sink)
 *     D               = dot(O, dO)
 *     d_sink          = -D * (1 - g)
 *     p_g             = p(q, k) * g
 *     dS              = p_g * (dot(dO, V[k]) - D)
 *     dV[k]          += p_g * dO[q]
 *     dQ[q]          += (dS / sqrt(128)) * K[k]
 *     dK[k]          += (dS / sqrt(128)) * Q[q]
 *     d_rel[q, min(q - k, rel_extent - 1)] += dS
 *
 *   Outputs (all overwritten cleanly, including zeroing unreachable buckets
 *   of d_rel_logits_bf16):
 *     dQ_bf16:           [B, T, H,   128]        BF16
 *     dK_bf16, dV_bf16:  [B, T, Hkv, 128]        BF16
 *     d_rel_logits_bf16: [B, T, H,   rel_extent] BF16
 *     d_sink_bf16:       [B, T, H]               BF16
 *     scratch_D_f32:     optional [B, H, T]      FP32 (NULL allowed; when
 *                        non-NULL, bwd_dq writes D and bwd_dkdv runs the fast
 *                        O_bf16-free BK=64 half-register K/V path).
 * --------------------------------------------------------------------------- */
int osai_rpb_attn_bwd(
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
);

/* Zero-HBM Fused r @ rel_proj Flash-RPB-Sink Attention (Dh == 128, d_rel == 16)
 *
 *   Eliminates the materialized [B, T, H, rel_extent] rel_logits and
 *   d_rel_logits buffers and the 3 surrounding GEMMs by computing
 *     rel_bias(b, q, h, k) = sum_{c=0..15} r[b, q, h, c] * rel_proj[c, min(q - k, rel_extent - 1)]
 *   and its exact gradients via inline PTX mma.sync.m16n8k16 in FP32 directly
 *   inside the Flash Attention forward and backward kernels.
 *
 *   Layouts:
 *     r_bf16:        [B, T, H, d_rel]      BF16 (d_rel == 16 required)
 *     rel_proj_bf16: [d_rel, rel_extent]   BF16 row-major
 *     d_r_bf16:      [B, T, H, d_rel]      BF16 (overwritten, zero atomics)
 *     d_rel_proj_f32:[d_rel, rel_extent]   FP32 (optional NULL; ACCUMULATED via
 *                    atomicAdd, NOT zeroed by kernel!)
 *
 *   Constraints: B >= 1, T >= 1, H >= 1, Hkv >= 1, H % Hkv == 0,
 *                Dh == 128, d_rel == 16, rel_extent >= 1.
 * --------------------------------------------------------------------------- */
int osai_rpb_attn_fwd_fused_rel(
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
);

int osai_rpb_attn_bwd_fused_rel(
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
);

/* Byte size required for partitioned d_rel_proj_scratch_f32
 * ([n_parts, d_rel, rel_extent] FP32, aligned up to 256 B).
 * Returns 0 on invalid arguments or size overflow. */
size_t osai_rpb_drp_scratch_bytes(int d_rel, int rel_extent, int n_parts);

/* Extended fused-rel backward with optional partitioned d_rel_proj scratch
 * buffer to eliminate L2 atomic serialization across high-SM GPUs.
 *   - When d_rel_proj_f32 != NULL && d_rel_proj_scratch_f32 != NULL &&
 *     n_drp_parts > 1: scratch is zeroed asynchronously on ctx_stream via a
 *     CUDA-Graph-safe device kernel, CTAs accumulate into independent
 *     [part, d_rel, rel_extent] slices, and a reduction kernel accumulates
 *     (+=, NOT zeroed) all slices into d_rel_proj_f32.
 *   - Otherwise delegates directly to d_rel_proj_f32 (or skips if NULL).
 *   - osai_rpb_attn_bwd_fused_rel delegates here with (NULL, 0).
 */
int osai_rpb_attn_bwd_fused_rel_ex(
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
);

/* ---------------------------------------------------------------------------
 * 2. L2Clip + Optional Per-Head Scale + Optional Full-Layer tau(pos)
 *
 *   For each (b, t, h) vector of length D:
 *     y    = (scale_bf16 != NULL) ? (x * scale[h, :]) : x
 *     nrm  = sqrt(sum(y^2))
 *     pos  = pos_offset + t
 *     tau  = (log_alpha > 0) ? (1 + log_alpha * log(max(1.0, (pos + 1.0) / n_floor))) : 1.0
 *     out  = y * (thr / max(nrm, thr)) * tau
 *
 *   Contiguous layouts:
 *     x_bf16:     [B, T, H, D] BF16
 *     scale_bf16: [H, D]       BF16 or NULL
 *     out_bf16:   [B, T, H, D] BF16 (in-place out_bf16 == x_bf16 is safe)
 *
 *   Constraints: B >= 1, T >= 1, H >= 1, D >= 1, thr > 0 (finite),
 *                log_alpha finite, n_floor > 0 (finite) when log_alpha > 0.
 * --------------------------------------------------------------------------- */
int osai_l2_clip_fwd(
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
);

/* Exact backward for L2Clip + optional scale + optional tau(pos).
 *   - dx_bf16 [B, T, H, D] is overwritten (in-place dx_bf16 == d_out_bf16 is safe).
 *   - d_scale_f32 [H, D] (if non-NULL and scale_bf16 != NULL) is accumulated
 *     via block-reduced atomicAdd (+=, NOT zeroed by kernel).
 */
int osai_l2_clip_bwd(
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
);

/* ---------------------------------------------------------------------------
 * 3a. Inkling-2 Static 4-Tap Causal Depthwise ShortConv
 *
 *   Weight layout: w_f32 [C, 4] FP32 where w[c, 3] = lag 0, w[c, 0] = lag 3.
 *   Forward (zero-padded for t - lag < 0 within each sequence b):
 *     y[b, t, c] = (x[b, t, c]
 *                   + w[c, 3] * x[b, t,     c]
 *                   + w[c, 2] * x[b, t - 1, c]
 *                   + w[c, 1] * x[b, t - 2, c]
 *                   + w[c, 0] * x[b, t - 3, c]) * rsqrt(5.0)
 *
 *   Constraints: B >= 1, T >= 1, C >= 1. y_bf16 must not alias x_bf16.
 * --------------------------------------------------------------------------- */
int osai_inkling_sconv_static_fwd(
    void* ctx_stream,
    const void* x_bf16,
    const float* w_f32,
    void* y_bf16,
    int B,
    int T,
    int C
);

/* Exact backward for Static 4-Tap Causal ShortConv.
 *   - dx_bf16 [B, T, C] is overwritten (must not alias x_bf16 or dy_bf16).
 *   - dw_f32 [C, 4] (if non-NULL) is accumulated via atomicAdd (+=, NOT zeroed).
 */
int osai_inkling_sconv_static_bwd(
    void* ctx_stream,
    const void* x_bf16,
    const float* w_f32,
    const void* dy_bf16,
    void* dx_bf16,
    float* dw_f32,
    int B,
    int T,
    int C
);

/* ---------------------------------------------------------------------------
 * 3b. Inkling-2 Dynamic 4-Tap Causal ShortConv (Full layers 5, 11, 17, 23)
 *
 *   Let C = Hkv * Dh.
 *   Layouts:
 *     x_bf16:        [B, T, Hkv, Dh] BF16
 *     static_w_bf16: [4, C]          BF16 (row 0 = lag 0, row 3 = lag 3)
 *     dw_dyn_bf16:   [B, T, Hkv, 4]  BF16 (lag 0..3)
 *     y_bf16:        [B, T, Hkv, Dh] BF16 (must not alias x_bf16)
 *
 *   Forward (zero-padded for t - lag < 0 within each sequence b):
 *     y[b, t, h, d] = (x[b, t, h, d]
 *                      + sum_{lag=0..3, t-lag>=0} x[b, t - lag, h, d]
 *                        * (static_w[lag, h*Dh + d] + dw_dyn[b, t, h, lag])) / 3.0
 *
 *   Constraints: B >= 1, T >= 1, Hkv >= 1, Dh >= 1.
 * --------------------------------------------------------------------------- */
int osai_inkling_sconv_dyn_fwd(
    void* ctx_stream,
    const void* x_bf16,
    const void* static_w_bf16,
    const void* dw_dyn_bf16,
    void* y_bf16,
    int B,
    int T,
    int Hkv,
    int Dh
);

/* Exact backward for Dynamic 4-Tap Causal ShortConv.
 *   - dx_bf16 [B, T, Hkv, Dh] is overwritten (must not alias x_bf16 or dy_bf16).
 *   - d_static_w_f32 [4, Hkv*Dh] (if non-NULL) is accumulated via atomicAdd
 *     (+=, NOT zeroed by kernel).
 *   - d_dw_dyn_bf16 [B, T, Hkv, 4] (if non-NULL) is overwritten (zero atomics).
 */
int osai_inkling_sconv_dyn_bwd(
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
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_RPB_ATTN_H */
