#ifndef OSAI_INFER_FAST_H
#define OSAI_INFER_FAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * OSAI Track 2 Fast Inference Kernels (Zero-Host-Sync, CUDA-Graph Safe)
 *   Targets: NVIDIA Hopper (sm_90a) & Blackwell (sm_120a)
 *   ABI: Pure C, void* stream (cudaStream_t, NULL = default stream), 0 = ok
 * =========================================================================== */

/* 1a. Fused QKV Split + Half-Split FP32 RoPE + Dynamic FP8 E4M3FN KV-Cache Append
 *     qkv_bf16:     [B, S_new, (H + 2*Hkv) * Dh] BF16
 *     Q_out_bf16:   [B, H, S_new, Dh] BF16 (or [B, S_new, H, Dh] when q_layout_bthd != 0)
 *     K_cache_fp8:  [B, Hkv, max_seq, Dh] uint8_t (FP8 E4M3FN, max 448.0f)
 *     K_scales_f32: [B, Hkv, max_seq] FP32 (scale = max(absmax / 448.0f, 1e-12f))
 *     V_cache_fp8:  [B, Hkv, max_seq, Dh] uint8_t (FP8 E4M3FN, max 448.0f)
 *     V_scales_f32: [B, Hkv, max_seq] FP32 (scale = max(absmax / 448.0f, 1e-12f))
 *     pos_dev:      [B] int32_t on device (if NULL, uses pos_scalar)
 *     Exact FP32 half-split RoPE matching osai_decode_attn.cu (Cody-Waite reduction).
 *     Bounds-checked 0 <= pos < max_seq (out-of-range positions skip KV writes). */
int osai_kv_cache_append_rope_fp8(
    void* stream,
    const void* qkv_bf16,
    void* Q_out_bf16,
    void* K_cache_fp8,
    float* K_scales_f32,
    void* V_cache_fp8,
    float* V_scales_f32,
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
);

/* 1b. Dynamic FP8 E4M3FN KV-Cache Quantize & Append for pre-rotated K/V inputs
 *     K_in_bf16:    [B, S_new, Hkv, Dh] BF16
 *     V_in_bf16:    [B, S_new, Hkv, Dh] BF16
 *     K_cache_fp8:  [B, Hkv, max_seq, Dh] uint8_t (FP8 E4M3FN)
 *     K_scales_f32: [B, Hkv, max_seq] FP32
 *     V_cache_fp8:  [B, Hkv, max_seq, Dh] uint8_t (FP8 E4M3FN)
 *     V_scales_f32: [B, Hkv, max_seq] FP32
 *     pos_dev:      [B] int32_t on device (if NULL, uses pos_scalar) */
int osai_kv_cache_quant_append_fp8(
    void* stream,
    const void* K_in_bf16,
    const void* V_in_bf16,
    void* K_cache_fp8,
    float* K_scales_f32,
    void* V_cache_fp8,
    float* V_scales_f32,
    const int32_t* pos_dev,
    int pos_scalar,
    int B,
    int S_new,
    int Hkv,
    int Dh,
    int max_seq
);

/* 2. Split-K GQA FlashDecoding Reading FP8 E4M3FN KV-Cache (Decode S_new=1)
 *    Q_bf16:       [B, H, Dh] BF16
 *    K_cache_fp8:  [B, Hkv, max_seq, Dh] uint8_t (FP8 E4M3FN)
 *    K_scales_f32: [B, Hkv, max_seq] FP32
 *    V_cache_fp8:  [B, Hkv, max_seq, Dh] uint8_t (FP8 E4M3FN)
 *    V_scales_f32: [B, Hkv, max_seq] FP32
 *    kv_lens_dev:  [B] int32_t on device (if NULL, uses kv_len_scalar)
 *    O_bf16:       [B, H, Dh] BF16
 *    scratch_f32:  temporary Split-K buffer sized by osai_flash_decode_fp8_scratch_bytes(...)
 *    Supports Dh in {64, 128}, arbitrary H % Hkv == 0, optional window_size > 0. */
size_t osai_flash_decode_fp8_scratch_bytes(int B, int H, int Dh, int num_splits);

int osai_flash_decode_gqa_fp8(
    void* stream,
    const void* Q_bf16,
    const void* K_cache_fp8,
    const float* K_scales_f32,
    const void* V_cache_fp8,
    const float* V_scales_f32,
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
);

/* 3a. Row-Wise FP8 E4M3FN Weight Quantization (one-shot at model load)
 *     W_bf16:       [N, K] BF16
 *     W_fp8:        [N, K] uint8_t (FP8 E4M3FN)
 *     W_scales_f32: [N] FP32 (scale[n] = max(absmax(W[n, :]) / 448.0f, 1e-12f)) */
int osai_quant_weight_fp8_rowwise(
    void* stream,
    const void* W_bf16,
    void* W_fp8,
    float* W_scales_f32,
    int N,
    int K
);

/* 3b. High-Bandwidth W8A16 FP8 Decode GEMV / Small-M GEMM
 *     Computes Y[M, N] = X[M, K] @ (W_fp8[N, K] * W_scales_f32[N])^T
 *     in FP32 accumulation -> BF16 output.
 *     Specialized fast paths for M in {1, 2, 4, 8} and tiled M > 8 when K % 16 == 0,
 *     with clean scalar fallback for arbitrary N and odd K. */
int osai_gemv_w8a16_fp8(
    void* stream,
    const void* X_bf16,
    const void* W_fp8,
    const float* W_scales_f32,
    void* Y_bf16,
    int M,
    int N,
    int K
);

/* 4. Zero-Host-Sync GPU Exact Speculative Decoding Verification & Rejection Sampler
 *    draft_toks_u32:     [B, K_draft] uint32_t (may be NULL iff K_draft == 0)
 *    draft_probs_f32:    [B, K_draft] float (NULL -> greedy exact token match)
 *    target_logits_bf16: [B, K_draft + 1, V] BF16
 *    out_accepted_u32:   [B, K_draft + 1] uint32_t (valid prefix [0, out_n_accepted[b]))
 *    out_n_accepted_i32: [B] int32_t in [1, K_draft + 1]
 *    softcap > 0 applies softcap * tanh(x / softcap).
 *    temperature <= 0 or draft_probs_f32 == NULL -> exact greedy verification.
 *    Otherwise exact Leviathan/Chen rejection sampling with deterministic Philox-4x32-10. */
int osai_spec_verify_reject(
    void* stream,
    const uint32_t* draft_toks_u32,
    const float* draft_probs_f32,
    const void* target_logits_bf16,
    uint32_t* out_accepted_u32,
    int32_t* out_n_accepted_i32,
    int B,
    int K_draft,
    int V,
    float softcap,
    float temperature,
    uint64_t rng_seed,
    uint32_t step_idx
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_INFER_FAST_H */
