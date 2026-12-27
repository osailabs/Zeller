#ifndef OSAI_INFER_H
#define OSAI_INFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Fused QKV Split + Half-Split RoPE + Contiguous KV-Cache Append (Prefill or Decode!)
 *    qkv_bf16: [B, S_new, (H + 2*Hkv) * Dh] BF16 (S_new=1 for decode, S_new=T for prefill)
 *    Q_out:    [B, H, S_new, Dh] BF16 (or [B, S_new, H, Dh] when q_layout_bthd != 0!)
 *    K_cache:  [B, Hkv, max_seq, Dh] BF16 (appends at positions [pos_start[b] .. pos_start[b]+S_new-1])
 *    V_cache:  [B, Hkv, max_seq, Dh] BF16
 *    pos_dev:  [B] int32_t on device (starting position per sequence; if NULL, uses pos_scalar)
 *    Uses exact FP32 half-split RoPE matching osai_kernels.cu! */
int osai_kv_cache_append_rope(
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
);

/* 2. Split-K FlashDecoding GQA Attention (Decode S_new=1, saturates 48-132 SMs even at B=1..32!)
 *    Q_bf16:      [B, H, Dh] BF16
 *    K_cache:     [B, Hkv, max_seq, Dh] BF16
 *    V_cache:     [B, Hkv, max_seq, Dh] BF16
 *    kv_lens_dev: [B] int32_t on device (total valid KV length >= 1 per sequence; if NULL, uses kv_len_scalar)
 *    O_bf16:      [B, H, Dh] BF16
 *    scratch_f32: temporary split-K partial buffer sized by osai_flash_decode_scratch_bytes(...)
 *    Supports Dh in {64, 128}, arbitrary GQA (H % Hkv == 0), optional sliding window (window_size > 0).
 *    Stage 1 splits KV range into `num_splits` partitions per (b, h), computing partial (O_part, m_part, l_part)
 *    in FP32 with vectorized uint4 loads; Stage 2 combines exact online softmax across splits -> BF16 O_bf16! */
size_t osai_flash_decode_scratch_bytes(int B, int H, int Dh, int num_splits);

int osai_flash_decode_gqa(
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
);

/* 3. Fused GPU Softcap + Log-Softmax + Greedy / Deterministic Philox Top-K / Top-P Sampler + Logprob
 *    logits_bf16:  [B, V] BF16
 *    out_tok_u32:  [B] uint32_t sampled token IDs on device
 *    out_logp_f32: [B] float exact log P(out_tok | logits, temp) (or unscaled log P when temp==0) — NULL allowed
 *    scratch_f32:  optional workspace for Top-K/Top-P (sized by osai_sample_scratch_bytes(B, V, top_k))
 *    temperature:  <= 0.0f -> exact greedy argmax (zero sampling overhead!)
 *    top_k:        <= 0 or > 64 -> clamped to 64 for fast register/smem Top-K + Top-P nucleus filtering
 *    top_p:        in (0, 1.0], cumulative probability cutoff over Top-K candidates
 *    softcap:      > 0 -> softcap * tanh(x / softcap) matching model1/Inkling-2!
 *    rng_seed + step_idx: deterministic Philox-4x32 RNG per (b, step_idx) for reproducible RLVR rollouts! */
size_t osai_sample_scratch_bytes(int B, int V, int top_k);

int osai_sample_top_p_k(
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
);

/* 4. Increment per-sequence device position/kv_len counters by +1 (for CUDA-Graphed decode loop!) */
int osai_infer_advance_pos(void* stream, int32_t* pos_dev, int32_t* kv_len_dev, int B);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_INFER_H */
