#ifndef OSAI_INKLING_INFER_H
#define OSAI_INKLING_INFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller v0.8 Track 1: Native Zero-Python CUDA/PTX Inference Decode Kernels
 * for Inkling-2-3.76B-Grafted (OSAI-Kernel-1)
 *
 * Targets: NVIDIA Hopper (sm_90a) & Blackwell (sm_120a).
 * Pure C ABI:
 *   - `ctx_stream`: cudaStream_t cast to void* (NULL selects default stream 0).
 *   - ZERO std::mutex / std::lock_guard / std::string / std::vector / std::chrono.
 *   - ZERO runtime cudaMalloc / cudaFree, ZERO host syncs (100% CUDA-Graph safe).
 *   - Static shared memory strictly <= 48 KB per block on all kernels.
 *
 * All functions return 0 on success, non-zero (negative validation code or
 * cudaError_t) on error (except osai_inkling_rpb_decode_scratch_bytes which
 * returns 0 on invalid arguments or overflow).
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * 1. Stateful Single-Token 4-Tap Static Depthwise ShortConv (S_new = 1)
 *
 *   Matches osai_inkling_sconv_static_fwd bit-for-bit:
 *     w_f32:     [C, 4] FP32 where w[c, 3] = lag 0, w[c, 2] = lag 1,
 *                                  w[c, 1] = lag 2, w[c, 0] = lag 3.
 *     hist_bf16: [B, 3, C] BF16 holding [x_{t-3}, x_{t-2}, x_{t-1}].
 *     x_bf16:    [B, C] BF16.
 *     y_bf16:    [B, C] BF16 (in-place y == x is safe).
 *
 *     y[b, c] = (x[b, c] * (1 + w[c, 3])
 *                + hist[b, 2, c] * w[c, 2]
 *                + hist[b, 1, c] * w[c, 1]
 *                + hist[b, 0, c] * w[c, 0]) * rsqrt(5.0)
 *   And shifts hist_bf16 in-place: [h1, h2, x].
 * --------------------------------------------------------------------------- */
int osai_inkling_sconv_static_step(
    void* ctx_stream,
    const void* x_bf16,
    const void* w_f32,
    void* hist_bf16,
    void* y_bf16,
    int B,
    int C
);

/* Extracts the final 3 tokens [T-3, T-2, T-1] (left zero-padded if T < 3)
 * from prefill tensor x_bf16 [B, T, C] into hist_bf16 [B, 3, C].
 * Works for both static and dynamic ShortConv state initialization. */
int osai_inkling_sconv_static_prefill_hist(
    void* ctx_stream,
    const void* x_bf16,
    void* hist_bf16,
    int B,
    int T,
    int C
);

/* ---------------------------------------------------------------------------
 * 2. Stateful Single-Token 4-Tap Dynamic Full-Layer ShortConv (S_new = 1)
 *
 *   Matches osai_inkling_sconv_dyn_fwd bit-for-bit:
 *     Let C = Hkv * Dh.
 *     x_bf16:        [B, C]       BF16
 *     static_w_bf16: [4, C]       BF16 (row 0 = lag 0, ..., row 3 = lag 3)
 *     dw_dyn_bf16:   [B, Hkv * 4] BF16 (lag 0..3)
 *     hist_bf16:     [B, 3, C]    BF16 holding [x_{t-3}, x_{t-2}, x_{t-1}]
 *     y_bf16:        [B, C]       BF16 (in-place y == x is safe)
 *
 *     y[b, h, d] = (x * (1 + sw[0] + dw[0])
 *                   + hist[2] * (sw[1] + dw[1])
 *                   + hist[1] * (sw[2] + dw[2])
 *                   + hist[0] * (sw[3] + dw[3])) / 3.0
 *   And shifts hist_bf16 in-place: [h1, h2, x].
 * --------------------------------------------------------------------------- */
int osai_inkling_sconv_dyn_step(
    void* ctx_stream,
    const void* x_bf16,
    const void* static_w_bf16,
    const void* dw_dyn_bf16,
    void* hist_bf16,
    void* y_bf16,
    int B,
    int Hkv,
    int Dh
);

/* ---------------------------------------------------------------------------
 * 3a. Single-Token L2Clip (+ Optional Per-Head Scale + Optional Full-Layer tau(pos))
 *
 *   Matches osai_l2_clip_fwd bit-for-bit for Q (H=24, Dh=128) and R (H=24, Dh=16)
 *   as well as generic shapes:
 *     x_bf16:     [B, H, Dh] BF16
 *     scale_bf16: [H, Dh]    BF16 or NULL
 *     y_bf16:     [B, H, Dh] BF16 (in-place y == x is safe)
 *     pos_dev:    [B] int32_t on device (if NULL, uses pos_scalar)
 *     tau(pos) = (use_log_tau != 0 && log_alpha > 0)
 *                ? (1.0f + log_alpha * logf(fmaxf(1.0f, (pos + 1.0f) / n_floor)))
 *                : 1.0f
 * --------------------------------------------------------------------------- */
int osai_inkling_l2clip_decode_step(
    void* ctx_stream,
    const void* x_bf16,
    const void* scale_bf16,
    void* y_bf16,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int H,
    int Dh,
    float clip_thr,
    int use_log_tau,
    float log_alpha,
    float n_floor
);

/* ---------------------------------------------------------------------------
 * 3b. Contiguous KV-Cache Append (Inkling-2 [B, S_new, Hkv, Dh] -> [B, Hkv, max_seq, Dh])
 *
 *   Appends K_in_bf16 / V_in_bf16 at positions [pos_start[b] .. pos_start[b] + S_new - 1],
 *   bounds-checked to [0, max_seq).
 * --------------------------------------------------------------------------- */
int osai_inkling_kv_append_step(
    void* ctx_stream,
    const void* K_in_bf16,
    const void* V_in_bf16,
    void* K_cache_bf16,
    void* V_cache_bf16,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int Hkv,
    int Dh,
    int max_seq
);

/* ---------------------------------------------------------------------------
 * 4. Split-K Zero-HBM Fused-RPB + Attention-Sink GQA FlashDecoding (S_new = 1)
 *
 *   Layouts:
 *     Q_bf16:        [B, H, Dh]           BF16
 *     K_cache_bf16:  [B, Hkv, max_seq, Dh] BF16
 *     V_cache_bf16:  [B, Hkv, max_seq, Dh] BF16
 *     R_bf16:        [B, H, d_rel]        BF16 (fast path: d_rel == 16)
 *     rel_proj_bf16: [d_rel, rel_extent]  BF16 row-major
 *     sink_bf16:     [B, H]               BF16
 *     kv_lens_dev:   [B] int32_t on device (if NULL, uses kv_len_scalar)
 *     O_bf16:        [B, H, Dh]           BF16
 *
 *   Exact math for query at q_pos = kv_len - 1 over valid k_pos in [k_start, kv_len - 1]
 *   with k_start = (window_size > 0 && kv_len > window_size) ? (kv_len - window_size) : 0:
 *     dist = q_pos - k_pos, bucket = min(dist, rel_extent - 1)
 *     score(k_pos) = dot(Q[b, h], K[b, hkv, k_pos]) * rsqrt(Dh) + dot(R[b, h], rel_proj[:, bucket])
 *     lse = logsumexp_k(score(k))
 *     O[b, h] = sigmoid(lse - sink[b, h]) * sum_k exp(score(k) - lse) * V[b, hkv, k]
 *
 *   Supports Dh in {64, 128}, H % Hkv == 0, d_rel >= 1 (fast tiled path for d_rel == 16).
 * --------------------------------------------------------------------------- */
size_t osai_inkling_rpb_decode_scratch_bytes(
    int B,
    int H,
    int Dh,
    int num_splits
);

int osai_inkling_rpb_decode_gqa(
    void* ctx_stream,
    const void* Q_bf16,
    const void* K_cache_bf16,
    const void* V_cache_bf16,
    const void* R_bf16,
    const void* rel_proj_bf16,
    const void* sink_bf16,
    const int32_t* kv_lens_dev,
    int kv_len_scalar,
    void* O_bf16,
    float* scratch_f32,
    size_t scratch_bytes,
    int B,
    int H,
    int Hkv,
    int Dh,
    int d_rel,
    int rel_extent,
    int max_seq,
    int window_size,
    int num_splits
);

/* ---------------------------------------------------------------------------
 * 5. Stateful Single-Token MultiScaleEngramBank Lookup (S_new = 1)
 *
 *   Matches osai_inkling_engram_gather_fwd bit-for-bit (uint64 wrap arithmetic):
 *     x0 = tok_ids_u32[b]
 *     x1 = prev2_ids_u32[b * 2 + 1]   (tok_{t-1}, 0 at t=0)
 *     x2 = prev2_ids_u32[b * 2 + 0]   (tok_{t-2}, 0 at t<2)
 *     mask = n_buckets - 1            (n_buckets must be power of 2)
 *     h_bi   = ((x0 * 1000003) ^ (x1 * 9176 + 17)) & mask
 *     h_tri  = ((x0 * 1000003) ^ (x1 * 9176) ^ (x2 * 1315423911 + 31)) & mask
 *     h_skip = ((x0 * 2654435761) ^ (x2 * 2246822519 + 53)) & mask
 *   Writes out_bf16 [B, 3 * d_head] and updates prev2_ids_u32[b] = [x1, x0] in-place.
 * --------------------------------------------------------------------------- */
int osai_inkling_engram_step(
    void* ctx_stream,
    const uint32_t* tok_ids_u32,
    uint32_t* prev2_ids_u32,
    const void* tab_bi_bf16,
    const void* tab_tri_bf16,
    const void* tab_skip_bf16,
    void* out_bf16,
    int B,
    int n_buckets,
    int d_head,
    int site_idx
);

/* Seeds prev2_ids_u32 [B, 2] from the last 2 tokens [T-2, T-1] of prompt_ids_u32 [B, T]
 * (left zero-padded when T < 2). */
int osai_inkling_engram_prefill_hist(
    void* ctx_stream,
    const uint32_t* prompt_ids_u32,
    uint32_t* prev2_ids_u32,
    int B,
    int T
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_INKLING_INFER_H */
