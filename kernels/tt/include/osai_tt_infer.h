#ifndef OSAI_TT_INFER_H
#define OSAI_TT_INFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OsaiTtInferCtx OsaiTtInferCtx;
typedef struct OsaiTtInferTensor OsaiTtInferTensor;
typedef struct OsaiTtInferPosTensor OsaiTtInferPosTensor;

/* Error codes (0 = success, negative = failure; zero C++ exceptions ever escape) */
enum OsaiTtInferStatus {
    OSAI_TT_INFER_OK              = 0,
    OSAI_TT_INFER_ERR_INVALID_ARG = -1,
    OSAI_TT_INFER_ERR_DEVICE      = -2,
    OSAI_TT_INFER_ERR_RUNTIME     = -3,
    OSAI_TT_INFER_ERR_OOM         = -4,
    OSAI_TT_INFER_ERR_UNSUPPORTED = -5,
    OSAI_TT_INFER_ERR_TRACE       = -6,
    OSAI_TT_INFER_ERR_UNKNOWN     = -99,
};

/* On-device tensor data types */
enum OsaiTtInferDType {
    OSAI_TT_INFER_BF16   = 0,
    OSAI_TT_INFER_BFP8_B = 1,
    OSAI_TT_INFER_BFP4_B = 2,
    OSAI_TT_INFER_F32    = 3,
    OSAI_TT_INFER_INT32  = 4,
    OSAI_TT_INFER_UINT32 = 5,
};

/* Tensix compute math fidelity */
enum OsaiTtInferMathFidelity {
    OSAI_TT_INFER_LOFI  = 0,
    OSAI_TT_INFER_HIFI2 = 1,
    OSAI_TT_INFER_HIFI3 = 2,
    OSAI_TT_INFER_HIFI4 = 3,
};

/* Default buffer sizes matching Blackhole p150a decode workloads */
#define OSAI_TT_INFER_DEFAULT_L1_SMALL_BYTES     (64u * 1024u)
#define OSAI_TT_INFER_DEFAULT_TRACE_REGION_BYTES (64u * 1024u * 1024u)

/* Lifecycle & Device Info */
OsaiTtInferCtx* osai_tt_infer_init(int device_id, size_t trace_region_bytes);
void osai_tt_infer_destroy(OsaiTtInferCtx* ctx);
int osai_tt_infer_sync(OsaiTtInferCtx* ctx);
int osai_tt_infer_device_info(
    OsaiTtInferCtx* ctx,
    char* name_buf,
    size_t name_cap,
    int* grid_x,
    int* grid_y,
    double* dram_gb,
    int* num_dram_channels
);
int osai_tt_infer_ai_clock_mhz(OsaiTtInferCtx* ctx, int* out_mhz);
int osai_tt_infer_set_dram_workers(OsaiTtInferCtx* ctx, int num_workers_per_bank);
int osai_tt_infer_set_dram_multicore_pipeline(OsaiTtInferCtx* ctx, int enable);
const char* osai_tt_infer_last_error(void);

/* Tensor & Weight Allocation / Upload / Download */
OsaiTtInferTensor* osai_tt_infer_upload_weight(
    OsaiTtInferCtx* ctx,
    const float* f32_data,
    uint32_t rows,
    uint32_t cols,
    int dtype,
    int dram_sharded
);
OsaiTtInferTensor* osai_tt_infer_upload_weight_bf16(
    OsaiTtInferCtx* ctx,
    const uint16_t* bf16_data,
    uint32_t rows,
    uint32_t cols,
    int dtype,
    int dram_sharded
);
/* Upload token embedding table [vocab, d_model] as ROW_MAJOR BF16 in DRAM for ttnn::embedding. */
OsaiTtInferTensor* osai_tt_infer_upload_embed_f32(
    OsaiTtInferCtx* ctx,
    const float* f32_data,
    uint32_t vocab,
    uint32_t d_model
);
OsaiTtInferTensor* osai_tt_infer_upload_embed_bf16(
    OsaiTtInferCtx* ctx,
    const uint16_t* bf16_data,
    uint32_t vocab,
    uint32_t d_model
);
OsaiTtInferTensor* osai_tt_infer_tensor_create_empty(
    OsaiTtInferCtx* ctx,
    const uint32_t* shape,
    uint32_t rank,
    int dtype
);
OsaiTtInferTensor* osai_tt_infer_tensor_create_from_f32(
    OsaiTtInferCtx* ctx,
    const float* f32_data,
    const uint32_t* shape,
    uint32_t rank,
    int dtype
);
OsaiTtInferTensor* osai_tt_infer_tensor_create_from_bf16(
    OsaiTtInferCtx* ctx,
    const uint16_t* bf16_data,
    const uint32_t* shape,
    uint32_t rank,
    int dtype
);
OsaiTtInferTensor* osai_tt_infer_tensor_create_u32_rm(
    OsaiTtInferCtx* ctx,
    const uint32_t* data,
    uint32_t rows,
    uint32_t cols
);
int osai_tt_infer_tensor_set_u32_rm(
    OsaiTtInferCtx* ctx,
    OsaiTtInferTensor* tensor,
    const uint32_t* data,
    size_t num_elems
);
int osai_tt_infer_tensor_download_f32(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* tensor,
    float* out_f32,
    size_t num_elems
);
int osai_tt_infer_tensor_download_bf16(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* tensor,
    uint16_t* out_bf16,
    size_t num_elems
);
int osai_tt_infer_tensor_download_u32(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* tensor,
    uint32_t* out_u32,
    size_t num_elems
);
int osai_tt_infer_tensor_shape(
    const OsaiTtInferTensor* tensor,
    uint32_t* out_shape,
    uint32_t max_rank,
    uint32_t* out_rank
);
int osai_tt_infer_tensor_dtype(const OsaiTtInferTensor* tensor);
int osai_tt_infer_tensor_is_dram_sharded(const OsaiTtInferTensor* tensor);
uint64_t osai_tt_infer_tensor_num_bytes(const OsaiTtInferTensor* tensor);
void osai_tt_infer_tensor_destroy(OsaiTtInferTensor* tensor);

/* Persistent On-Device Position Tensor (Trace-safe INT32 + UINT32 mirror) */
OsaiTtInferPosTensor* osai_tt_infer_pos_create(OsaiTtInferCtx* ctx, uint32_t batch_size, uint32_t init_pos);
int osai_tt_infer_set_pos_u32(OsaiTtInferCtx* ctx, OsaiTtInferPosTensor* pos_tensor, uint32_t pos_val);
void osai_tt_infer_pos_destroy(OsaiTtInferPosTensor* pos_tensor);

/* KV Cache Allocation: [max_batch_tile, n_kv_heads, max_seq_pad, head_dim] TILE DRAM interleaved */
OsaiTtInferTensor* osai_tt_infer_kv_cache_alloc(
    OsaiTtInferCtx* ctx,
    uint32_t max_batch_tile,
    uint32_t n_kv_heads,
    uint32_t max_seq,
    uint32_t head_dim,
    int dtype
);
int osai_tt_infer_kv_cache_zero(OsaiTtInferCtx* ctx, OsaiTtInferTensor* cache);

/* Precompute / cache RoPE tables on device for (max_seq, head_dim, rope_theta) */
int osai_tt_infer_rope_prepare(
    OsaiTtInferCtx* ctx,
    uint32_t max_seq,
    uint32_t head_dim,
    float rope_theta
);

/* Prefill Attention:
 *   q: [1, 1, seq_len, n_heads * head_dim]
 *   k, v: [1, 1, seq_len, n_kv_heads * head_dim]
 *   k_cache, v_cache: [1, n_kv_heads, max_seq_pad, head_dim] (populated at [0..seq_len-1])
 *   o_out: [1, 1, seq_len, n_heads * head_dim]
 */
int osai_tt_infer_prefill_attn(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* q,
    const OsaiTtInferTensor* k,
    const OsaiTtInferTensor* v,
    OsaiTtInferTensor* k_cache,
    OsaiTtInferTensor* v_cache,
    OsaiTtInferTensor* o_out,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    float rope_theta
);

/* Decode Attention (Metal-Trace capturable when pos_tensor != NULL):
 *   q_step: [1, 1, 1, n_heads * head_dim] (physical 1-tile height 32)
 *   k_step, v_step: [1, 1, 1, n_kv_heads * head_dim]
 *   k_cache, v_cache: [1, n_kv_heads, max_seq_pad, head_dim] (updated in-place)
 *   o_out: [1, 1, 1, n_heads * head_dim]
 *   pos_tensor: persistent on-device position handle (may be NULL to use pos_scalar)
 */
int osai_tt_infer_decode_attn(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* q_step,
    const OsaiTtInferTensor* k_step,
    const OsaiTtInferTensor* v_step,
    OsaiTtInferTensor* k_cache,
    OsaiTtInferTensor* v_cache,
    OsaiTtInferTensor* o_out,
    const OsaiTtInferPosTensor* pos_tensor,
    uint32_t pos_scalar,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float rope_theta
);

/* Core Decode & Prefill Transformer Ops */
/* Linear: out = x @ w_transposed (w is [K, N], optionally DRAM WIDTH_SHARDED). */
int osai_tt_infer_linear(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* x,
    const OsaiTtInferTensor* w_transposed,
    OsaiTtInferTensor* out,
    int math_fidelity
);
/* RMSNorm: out = rmsnorm(x, w, eps) (supports weight [1, 1, 1, D] or [D] TILE). */
int osai_tt_infer_rmsnorm(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* x,
    const OsaiTtInferTensor* w,
    OsaiTtInferTensor* out,
    float eps
);
/* Residual add: dst += src */
int osai_tt_infer_add_inplace(
    OsaiTtInferCtx* ctx,
    OsaiTtInferTensor* dst,
    const OsaiTtInferTensor* src
);
int osai_tt_infer_add(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* a,
    const OsaiTtInferTensor* b,
    OsaiTtInferTensor* out
);
/* SwiGLU / Model-1 SoftSwiGLU:
 *   use_softcap == 0: silu(gate) * up
 *   use_softcap != 0: (4 * tanh(gate/4)) * sigmoid(gate) * (25 * tanh(up/25))
 */
int osai_tt_infer_swiglu(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* gate,
    const OsaiTtInferTensor* up,
    OsaiTtInferTensor* out,
    int use_softcap
);
/* Logit softcap: cap > 0 => cap * tanh(x / cap), else copy */
int osai_tt_infer_softcap(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* x,
    OsaiTtInferTensor* out,
    float cap
);
/* Embedding lookup: embed_rm [V, D] ROW_MAJOR BF16, token_ids [1, T] UINT32 ROW_MAJOR -> out [1, 1, T, D] TILE BF16 */
int osai_tt_infer_embed_lookup(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* embed_rm,
    const OsaiTtInferTensor* token_ids_rm,
    OsaiTtInferTensor* out
);
/* Slice last row [seq_len - 1] from [1, 1, seq_len, D] -> [1, 1, 1, D] */
int osai_tt_infer_slice_last_row(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* x,
    uint32_t seq_len,
    uint32_t dim,
    OsaiTtInferTensor* out
);
/* On-device greedy argmax over last dim of logits [1, 1, 1, V]:
 *   out_tok_rm: optional preallocated [1, 1] UINT32 ROW_MAJOR tensor (for trace chaining!)
 *   out_host_u32: optional host uint32_t output (triggers sync+D2H when non-NULL)
 */
int osai_tt_infer_argmax_u32(
    OsaiTtInferCtx* ctx,
    const OsaiTtInferTensor* logits,
    OsaiTtInferTensor* out_tok_rm,
    uint32_t* out_host_u32
);

/* Metal Trace Capture & Replay for Whole-Step Decode */
int osai_tt_infer_trace_begin(OsaiTtInferCtx* ctx, uint32_t* out_trace_id);
int osai_tt_infer_trace_end(OsaiTtInferCtx* ctx, uint32_t trace_id);
int osai_tt_infer_trace_replay(OsaiTtInferCtx* ctx, uint32_t trace_id, int blocking);
int osai_tt_infer_trace_release(OsaiTtInferCtx* ctx, uint32_t trace_id);

/* Diagnostics: counts how many decode linears took DRAM-sharded vs fallback interleaved path */
void osai_tt_infer_reset_stats(OsaiTtInferCtx* ctx);
void osai_tt_infer_get_stats(
    const OsaiTtInferCtx* ctx,
    uint64_t* out_dram_sharded_calls,
    uint64_t* out_interleaved_calls
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_TT_INFER_H */
