#ifndef OSAI_INKLING_OPS_H
#define OSAI_INKLING_OPS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ===========================================================================
 * Zeller Standalone CUDA Kernel Pack for Inkling-2-3.76B-Grafted Core Blocks,
 * OSAI Grafts & Unified Goldilocks-Weighted Cut-Cross-Entropy
 * (Targets sm_90a Hopper & sm_120a Blackwell)
 *
 * Pure C ABI — zero coupling with OsaiCudaCtx / osai_kernels.h, zero Python,
 * zero std::mutex, zero host synchronization, zero runtime cudaMalloc
 * (100% CUDA-Graph safe after one eager warmup for cuBLASLt CCE plan cache).
 *
 *   - `ctx_stream`: cudaStream_t cast to void* (NULL selects default stream 0).
 *   - `lt_handle`:  cublasLtHandle_t cast to void* (CCE entry point only).
 *   - All functions return 0 on success, non-zero (negative validation code,
 *     cudaError_t, or cublasStatus_t) on error.
 * =========================================================================== */

/* ---------------------------------------------------------------------------
 * 1a. Unweighted RMSNorm Helpers
 *     y = x * rsqrt(mean(x^2, -1) + eps)
 * --------------------------------------------------------------------------- */
int osai_inkling_unweighted_rmsnorm_fwd(
    void* ctx_stream,
    const void* x_bf16,         /* [BT, D] BF16 */
    void* y_bf16,               /* [BT, D] BF16 (may alias x_bf16) */
    float* rstd_out_f32,        /* [BT] FP32 or NULL */
    int BT,
    int D,
    float eps                   /* e.g. 1e-6f */
);

int osai_inkling_unweighted_rmsnorm_bwd(
    void* ctx_stream,
    const void* x_bf16,         /* [BT, D] BF16 */
    const float* rstd_in_f32,   /* [BT] FP32 or NULL (recomputed if NULL) */
    const void* dy_bf16,        /* [BT, D] BF16 */
    void* dx_bf16,              /* [BT, D] BF16 (must NOT alias x_bf16) */
    int BT,
    int D,
    float eps,                  /* e.g. 1e-6f */
    int add_to_existing         /* 0 = overwrite dx, non-zero = dx += grad */
);

/* ---------------------------------------------------------------------------
 * 1b. Exact Inkling-2 BlockAttnRes / MessageAttnRes (SPEC.md Sec. 3.3)
 *     p_norm = rms_norm(partial, None, eps)
 *     K = [normed_blocks[0..S-1], p_norm]       (S + 1 vectors of dim D)
 *     scores[q, s] = dot(K[s], queries[q]) / sqrt(D)
 *     w = softmax(scores, dim=s)
 *     out[q, t, :] = sum_{s=0..S} w[q, t, s] * K[s, t, :]
 *
 *     S must be in [0, 15]; Q must be in [1, 4].
 *     When S == 0, normed_blocks / d_normed_blocks may be NULL.
 *     Optional weights buffer layout: [BT, Q, S + 1] FP32.
 * --------------------------------------------------------------------------- */
int osai_inkling_bar_fwd(
    void* ctx_stream,
    const void* normed_blocks_bf16, /* [S, BT, D] BF16, nullable iff S == 0 */
    const void* partial_bf16,       /* [BT, D] BF16 */
    const void* queries,            /* [Q, D] FP32 if queries_is_f32 else BF16 */
    void* out_bf16,                 /* [Q, BT, D] BF16 */
    float* weights_out_f32,         /* [BT, Q, S + 1] FP32 or NULL */
    int BT,
    int D,
    int S,                          /* 0..15 */
    int Q,                          /* 1..4 */
    int queries_is_f32,             /* 0 = BF16, non-zero = FP32 */
    float eps                       /* e.g. 1e-6f */
);

/* Exact backward for BlockAttnRes / MessageAttnRes:
 *   - Writes (add_to_existing == 0) or adds (add_to_existing != 0) into
 *     d_normed_blocks_bf16 [S, BT, D] and d_partial_bf16 [BT, D] (through the
 *     unweighted RMSNorm Jacobian).
 *   - Always ACCUMULATES (atomicAdd) into d_queries_f32 [Q, D] FP32.
 *   - Input/output buffers must NOT alias partial_bf16 or normed_blocks_bf16.
 *   - If weights_in_f32 is NULL, softmax weights are recomputed on the fly.
 */
int osai_inkling_bar_bwd(
    void* ctx_stream,
    const void* normed_blocks_bf16, /* [S, BT, D] BF16, nullable iff S == 0 */
    const void* partial_bf16,       /* [BT, D] BF16 */
    const void* queries,            /* [Q, D] FP32 if queries_is_f32 else BF16 */
    const float* weights_in_f32,    /* [BT, Q, S + 1] FP32 or NULL */
    const void* d_out_bf16,         /* [Q, BT, D] BF16 */
    void* d_normed_blocks_bf16,     /* [S, BT, D] BF16, nullable iff S == 0 */
    void* d_partial_bf16,           /* [BT, D] BF16 */
    float* d_queries_f32,           /* [Q, D] FP32 (accumulated, NOT zeroed) */
    int BT,
    int D,
    int S,                          /* 0..15 */
    int Q,                          /* 1..4 */
    int queries_is_f32,             /* 0 = BF16, non-zero = FP32 */
    float eps,                      /* e.g. 1e-6f */
    int add_to_existing             /* 0 = overwrite, non-zero = += for d_nb/d_partial */
);

/* ---------------------------------------------------------------------------
 * 2. Exact Inkling-2 MessageGate (SPEC.md Sec. 3.4)
 *    fg = tanh(fg_pre), mg = tanh(mg_pre)
 *    out = (1 - fg) * h + mg * msg
 *
 *    All tensors are [BT, D] BF16.
 *    Per-element aliasing (e.g. out == h) is safe in both fwd and bwd.
 * --------------------------------------------------------------------------- */
int osai_inkling_msggate_fwd(
    void* ctx_stream,
    const void* h_bf16,         /* [BT, D] BF16 */
    const void* msg_bf16,       /* [BT, D] BF16 */
    const void* fg_pre_bf16,    /* [BT, D] BF16 (gh @ forget_weight^T) */
    const void* mg_pre_bf16,    /* [BT, D] BF16 (gh @ gain_weight^T) */
    void* out_bf16,             /* [BT, D] BF16 */
    int BT,
    int D
);

int osai_inkling_msggate_bwd(
    void* ctx_stream,
    const void* h_bf16,         /* [BT, D] BF16 */
    const void* msg_bf16,       /* [BT, D] BF16 */
    const void* fg_pre_bf16,    /* [BT, D] BF16 */
    const void* mg_pre_bf16,    /* [BT, D] BF16 */
    const void* d_out_bf16,     /* [BT, D] BF16 */
    void* d_h_bf16,             /* [BT, D] BF16 */
    void* d_msg_bf16,           /* [BT, D] BF16 */
    void* d_fg_pre_bf16,        /* [BT, D] BF16 */
    void* d_mg_pre_bf16,        /* [BT, D] BF16 */
    int BT,
    int D
);

/* ---------------------------------------------------------------------------
 * 3a. Exact Inkling-2 Attention Gate (O_gate, SPEC.md Sec. 3.7)
 *     out = x * sigmoid(gate)
 * --------------------------------------------------------------------------- */
int osai_inkling_ogate_fwd(
    void* ctx_stream,
    const void* x_bf16,         /* [n] BF16 */
    const void* gate_bf16,      /* [n] BF16 */
    void* out_bf16,             /* [n] BF16 */
    size_t n
);

int osai_inkling_ogate_bwd(
    void* ctx_stream,
    const void* x_bf16,         /* [n] BF16 */
    const void* gate_bf16,      /* [n] BF16 */
    const void* d_out_bf16,     /* [n] BF16 */
    void* d_x_bf16,             /* [n] BF16 */
    void* d_gate_bf16,          /* [n] BF16 */
    size_t n
);

/* ---------------------------------------------------------------------------
 * 3b. Exact Inkling-2 Interleaved SITU (SPEC.md Sec. 2 line 88 & Sec. 3.8)
 *     gu layout: [N, 2*FF] BF16 INTERLEAVED (g = gu[n, 2*j], u = gu[n, 2*j+1])
 *     Matches w13[:, 0::2, :] (gate) and w13[:, 1::2, :] (up).
 *     act[n, j] = (cg * tanh(g / cg) * sigmoid(g)) * (cu * tanh(u / cu))
 *     Pass gate_softcap = 4.0f, up_softcap = 25.0f for Inkling-2.
 *     (Passing <= 0.0f disables softcap for that branch.)
 * --------------------------------------------------------------------------- */
int osai_inkling_situ_interleaved_fwd(
    void* ctx_stream,
    const void* gu_bf16,        /* [N, 2*FF] BF16 interleaved */
    void* out_bf16,             /* [N, FF] BF16 */
    int N,
    int FF,
    float gate_softcap,         /* 4.0f for Inkling-2 */
    float up_softcap            /* 25.0f for Inkling-2 */
);

int osai_inkling_situ_interleaved_bwd(
    void* ctx_stream,
    const void* gu_bf16,        /* [N, 2*FF] BF16 interleaved */
    const void* d_out_bf16,     /* [N, FF] BF16 */
    void* d_gu_bf16,            /* [N, 2*FF] BF16 interleaved (may alias gu_bf16) */
    int N,
    int FF,
    float gate_softcap,         /* 4.0f for Inkling-2 */
    float up_softcap            /* 25.0f for Inkling-2 */
);

/* ---------------------------------------------------------------------------
 * 3c. SharedSwiGLUHub (contiguous split, SPEC.md Sec. 2 line 92 & Sec. 3.8)
 *     gu layout: [N, 2*FF] BF16 contiguous (g = gu[n, j], u = gu[n, FF + j])
 *     act[n, j] = silu(g) * u
 * --------------------------------------------------------------------------- */
int osai_inkling_silu_mul_fwd(
    void* ctx_stream,
    const void* gu_bf16,        /* [N, 2*FF] BF16 contiguous split */
    void* out_bf16,             /* [N, FF] BF16 */
    int N,
    int FF
);

int osai_inkling_silu_mul_bwd(
    void* ctx_stream,
    const void* gu_bf16,        /* [N, 2*FF] BF16 contiguous split */
    const void* d_out_bf16,     /* [N, FF] BF16 */
    void* d_gu_bf16,            /* [N, 2*FF] BF16 contiguous split (may alias gu_bf16) */
    int N,
    int FF
);

/* ---------------------------------------------------------------------------
 * 4a. Exact Inkling-2 MultiScaleEngram Hash & Gather/Scatter (SPEC.md Sec. 3.9)
 *     With uint64 wrap arithmetic per sequence row b (x1=0 at t=0, x2=0 at t<2):
 *       h_bi   = ((x0 * 1000003) ^ (x1 * 9176 + 17)) & (buckets - 1)
 *       h_tri  = ((x0 * 1000003) ^ (x1 * 9176) ^ (x2 * 1315423911 + 31)) & (buckets - 1)
 *       h_skip = ((x0 * 2654435761) ^ (x2 * 2246822519 + 53)) & (buckets - 1)
 *     buckets must be a power of 2 (e.g. 65536).
 * --------------------------------------------------------------------------- */
int osai_inkling_engram_gather_fwd(
    void* ctx_stream,
    const uint32_t* tok_ids,    /* [B, T] uint32 */
    const void* tab_bi_bf16,    /* [buckets, d_head] BF16 */
    const void* tab_tri_bf16,   /* [buckets, d_head] BF16 */
    const void* tab_skip_bf16,  /* [buckets, d_head] BF16 */
    void* e_out_bf16,           /* [B*T, 3*d_head] BF16 */
    int B,
    int T,
    int buckets,                /* power of 2, e.g. 65536 */
    int d_head                  /* e.g. 32 */
);

/* Backward scatters d_e via atomicAdd into d_tab_{bi,tri,skip} (NOT zeroed). */
int osai_inkling_engram_gather_bwd(
    void* ctx_stream,
    const uint32_t* tok_ids,    /* [B, T] uint32 */
    const void* d_e_bf16,       /* [B*T, 3*d_head] BF16 */
    void* d_tab_bi,             /* [buckets, d_head] FP32 or BF16 (accumulated) */
    void* d_tab_tri,            /* [buckets, d_head] FP32 or BF16 (accumulated) */
    void* d_tab_skip,           /* [buckets, d_head] FP32 or BF16 (accumulated) */
    int B,
    int T,
    int buckets,                /* power of 2, e.g. 65536 */
    int d_head,                 /* e.g. 32 */
    int d_tab_is_f32            /* 0 = BF16 atomicAdd, non-zero = FP32 atomicAdd */
);

/* ---------------------------------------------------------------------------
 * 4b. Exact Inkling-2 Fused Engram Residual Inject
 *     out = h + (sigmoid(gate_lin + gate_bias) * proj_e) * res_scale
 * --------------------------------------------------------------------------- */
int osai_inkling_engram_inject_fwd(
    void* ctx_stream,
    const void* h_bf16,         /* [BT, D] BF16 */
    const void* gate_lin_bf16,  /* [BT, D] BF16 */
    const void* gate_bias,      /* [D] FP32 if gate_bias_is_f32 else BF16 (or NULL) */
    const void* proj_e_bf16,    /* [BT, D] BF16 */
    const float* res_scale_f32, /* [D] FP32 */
    void* out_bf16,             /* [BT, D] BF16 (may alias h_bf16) */
    int BT,
    int D,
    int gate_bias_is_f32        /* 0 = BF16, non-zero = FP32 */
);

/* Backward computes d_h (= d_out if non-NULL and != d_out), d_gate_lin,
 * d_proj_e, and accumulates (atomicAdd) d_gate_bias_f32 & d_res_scale_f32.
 */
int osai_inkling_engram_inject_bwd(
    void* ctx_stream,
    const void* gate_lin_bf16,  /* [BT, D] BF16 */
    const void* gate_bias,      /* [D] FP32 if gate_bias_is_f32 else BF16 (or NULL) */
    const void* proj_e_bf16,    /* [BT, D] BF16 */
    const float* res_scale_f32, /* [D] FP32 */
    const void* d_out_bf16,     /* [BT, D] BF16 */
    void* d_h_bf16,             /* [BT, D] BF16 or NULL */
    void* d_gate_lin_bf16,      /* [BT, D] BF16 */
    float* d_gate_bias_f32,     /* [D] FP32 (accumulated, NOT zeroed) or NULL */
    void* d_proj_e_bf16,        /* [BT, D] BF16 */
    float* d_res_scale_f32,     /* [D] FP32 (accumulated, NOT zeroed) or NULL */
    int BT,
    int D,
    int gate_bias_is_f32        /* 0 = BF16, non-zero = FP32 */
);

/* ---------------------------------------------------------------------------
 * 4c. Exact Inkling-2 Per-Layer Unigram PLE Gather/Scatter
 *     out[t] = emb[tok_ids[t] & (buckets - 1)]
 *     buckets must be a power of 2 (e.g. 16384).
 * --------------------------------------------------------------------------- */
int osai_inkling_ple_gather_fwd(
    void* ctx_stream,
    const uint32_t* tok_ids,    /* [BT] uint32 */
    const void* emb_bf16,       /* [buckets, d_ple] BF16 */
    void* out_bf16,             /* [BT, d_ple] BF16 */
    int BT,
    int buckets,                /* power of 2, e.g. 16384 */
    int d_ple                   /* e.g. 64 */
);

int osai_inkling_ple_gather_bwd(
    void* ctx_stream,
    const uint32_t* tok_ids,    /* [BT] uint32 */
    const void* d_out_bf16,     /* [BT, d_ple] BF16 */
    void* d_emb,                /* [buckets, d_ple] FP32 or BF16 (accumulated) */
    int BT,
    int buckets,                /* power of 2, e.g. 16384 */
    int d_ple,                  /* e.g. 64 */
    int d_emb_is_f32            /* 0 = BF16 atomicAdd, non-zero = FP32 atomicAdd */
);

/* ---------------------------------------------------------------------------
 * 4d. Exact X0 / Backout Scaled Residual Add
 *     out = h + (sign * alpha_f32[0]) * src
 *     sign = +1.0f for X0 anchor, -1.0f for Backout subtraction.
 *     alpha_f32 is a 1-element device pointer (100% CUDA-Graph safe).
 * --------------------------------------------------------------------------- */
int osai_inkling_scaled_add_fwd(
    void* ctx_stream,
    const void* h_bf16,         /* [n] BF16 */
    const void* src_bf16,       /* [n] BF16 */
    const float* alpha_f32,     /* [1] FP32 device scalar */
    float sign,                 /* +1.0f (X0) or -1.0f (Backout) */
    void* out_bf16,             /* [n] BF16 (may alias h_bf16 or src_bf16) */
    size_t n
);

/* Backward computes d_h (= d_out if non-NULL and != d_out),
 * d_src (overwrite or += sign * alpha * d_out), and
 * d_alpha_f32[0] += sign * dot(d_out, src) (accumulated, NOT zeroed).
 */
int osai_inkling_scaled_add_bwd(
    void* ctx_stream,
    const void* src_bf16,       /* [n] BF16 */
    const void* d_out_bf16,     /* [n] BF16 */
    const float* alpha_f32,     /* [1] FP32 device scalar */
    float sign,                 /* +1.0f (X0) or -1.0f (Backout) */
    void* d_h_bf16,             /* [n] BF16 or NULL */
    void* d_src_bf16,           /* [n] BF16 or NULL */
    float* d_alpha_f32,         /* [1] FP32 device scalar (accumulated) or NULL */
    size_t n,
    int add_to_existing_src     /* 0 = overwrite d_src, non-zero = d_src += grad */
);

/* ---------------------------------------------------------------------------
 * 4e. Exact Loop-MoE Pass Router Bias Add
 *     out[t, e] = router_logits[t, e] + bias_f32[e]
 * --------------------------------------------------------------------------- */
int osai_inkling_add_row_bias_fwd(
    void* ctx_stream,
    const void* router_logits_bf16, /* [BT, E] BF16 */
    const float* bias_f32,          /* [E] FP32 */
    void* out_bf16,                 /* [BT, E] BF16 (may alias router_logits_bf16) */
    int BT,
    int E
);

int osai_inkling_add_row_bias_bwd(
    void* ctx_stream,
    const void* d_router_logits_bf16, /* [BT, E] BF16 */
    float* d_bias_f32,                /* [E] FP32 (accumulated, NOT zeroed) */
    int BT,
    int E
);

/* ---------------------------------------------------------------------------
 * 5. Chunked Cut-Cross-Entropy + Softcap + Online Goldilocks Token Weighting
 *    - Pass V = 200058 to slice W_head[:200058, :] cleanly.
 *    - softcap > 0.0f applies z = softcap * tanh(x / softcap) (30.0f Inkling-2).
 *    - dW runs BEFORE dH per chunk so dH_bf16 == H_bf16 in-place is safe!
 *    - token_weight_mode == 0: unweighted standard CE.
 *    - token_weight_mode == 1: Online Goldilocks token weighting (stop-grad):
 *        w_raw = (floor + (1 - floor) * sigmoid((nll - low_tau) / 0.15))
 *              * (0.25 + 0.75 * sigmoid((high_tau - nll) / 1.0))
 *        normalized per chunk to mean 1.0 while ALWAYS reporting the exact
 *        UNWEIGHTED mean CE loss in loss_out_f32.
 *    - Eval-only mode (dH_bf16 == NULL && dW_head_bf16 == NULL): single-pass
 *      read-only exact unweighted loss (ignores token_weight_mode).
 *    - Lock-free std::atomic_flag SpinLock 128-slot LRU cuBLASLt plan cache.
 * --------------------------------------------------------------------------- */
size_t osai_inkling_cce_scratch_bytes(int BT, int V, int chunk_tokens);

size_t osai_inkling_cce_scratch_bytes_ex(int BT, int V_stride, int chunk_tokens);

int osai_inkling_cce_weighted_fwd_bwd(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    const void* H_bf16,             /* [BT, D] BF16 */
    const void* W_head_bf16,        /* [V, D] BF16 (e.g. W_head[:200058, :]) */
    const uint32_t* targets,        /* [BT] uint32 (targets >= V are masked to 0 grad/loss) */
    float* loss_out_f32,            /* [1] FP32 device scalar (zeroed async inside call) */
    void* dH_bf16,                  /* [BT, D] BF16 or NULL (dH == H is safe) */
    void* dW_head_bf16,             /* [V, D] BF16 or NULL */
    void* scratch_buf,              /* >= osai_inkling_cce_scratch_bytes(BT, V, chunk_tokens) */
    size_t scratch_bytes,
    int BT,
    int D,
    int V,                          /* e.g. 200058 */
    float softcap,                  /* e.g. 30.0f (<= 0 disables) */
    int chunk_tokens,               /* <= 0 => auto (2048 if V<=65536 else 1024) */
    int token_weight_mode,          /* 0 = unweighted, 1 = online Goldilocks */
    float goldilocks_floor,         /* in [0, 1] */
    float goldilocks_low_tau,       /* e.g. 0.5f */
    float goldilocks_high_tau       /* e.g. 8.0f */
);

/* Aligned strided Cut-Cross-Entropy variant:
 *   - W_head_bf16 & dW_head_bf16 have row stride V_stride (e.g. 201024, 16B aligned).
 *   - All 3 cuBLASLt BF16 GEMMs run at aligned width V_stride to hit Hopper/Blackwell
 *     align16 Tensor Cores instead of Turing align1 fallback kernels.
 *   - Softmax / cross-entropy strictly sum v in [0, V_valid) (tgt >= V_valid masked to 0),
 *     and Pass 2 writes exact +0.0 into dLogits[:, V_valid .. V_stride - 1].
 */
int osai_inkling_cce_weighted_fwd_bwd_ex(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    const void* H_bf16,             /* [BT, D] BF16 */
    const void* W_head_bf16,        /* [V_stride, D] BF16 */
    const uint32_t* targets,        /* [BT] uint32 (targets >= V_valid masked to 0) */
    float* loss_out_f32,            /* [1] FP32 device scalar (zeroed async inside call) */
    void* dH_bf16,                  /* [BT, D] BF16 or NULL (dH == H is safe) */
    void* dW_head_bf16,             /* [V_stride, D] BF16 or NULL */
    void* scratch_buf,              /* >= osai_inkling_cce_scratch_bytes_ex(BT, V_stride, chunk_tokens) */
    size_t scratch_bytes,
    int BT,
    int D,
    int V_valid,                    /* e.g. 200058 (strictly 1 <= V_valid <= V_stride) */
    int V_stride,                   /* e.g. 201024 (16B-aligned row stride of W_head & logits scratch) */
    float softcap,                  /* e.g. 30.0f (<= 0 disables) */
    int chunk_tokens,               /* <= 0 => auto (2048 if V_stride<=65536 else 1024) */
    int token_weight_mode,          /* 0 = unweighted, 1 = online Goldilocks */
    float goldilocks_floor,         /* in [0, 1] */
    float goldilocks_low_tau,       /* e.g. 0.5f */
    float goldilocks_high_tau       /* e.g. 8.0f */
);

/* Destroy all cached cuBLASLt descriptors in the internal 128-slot LRU cache.
 * Call only when no stream or CUDA Graph is concurrently invoking CCE.
 */
void osai_inkling_cce_plan_cache_clear(void);

/* ---------------------------------------------------------------------------
 * 5b. Aligned-Strided RLVR / GRPO / DAPO + Masked-SFT Cut-Cross-Entropy
 *     Reuses the exact V_stride cuBLASLt plan cache, [C, V_stride] BF16 logits
 *     scratch, and softcap c * tanh(z / c) math of osai_inkling_cce_weighted_fwd_bwd_ex.
 *
 *     Exact per-row contract (tgt = targets[t], w = token_weights_f32 ? token_weights_f32[t] : 0):
 *       - tgt >= V_valid: masked out (logp_out = 0.0f, zero dLogits, zero stats).
 *       - tgt < V_valid: computes exact FP32 lse over [0, V_valid) and logp = min(0, s_tgt - lse).
 *         Writes logp_out_f32[t] = logp whenever logp_out_f32 != NULL.
 *       - Policy gradient (when w != 0.0f):
 *           * old_logp_f32 == NULL: pg_w = w, pg_loss = -w * logp, clipped = 0.
 *           * old_logp_f32 != NULL:
 *               log_r = clamp(logp - old_logp_f32[t], -10, 10), r = expf(log_r)
 *               lo = 1 - clip_eps_low, hi = 1 + clip_eps_high
 *               clipped = (w > 0 && r > hi) || (w < 0 && r < lo)
 *               pg_w = clipped ? 0 : (r * w)
 *               pg_loss = -min(r * w, clamp(r, lo, hi) * w)
 *       - Schulman k3 KL penalty (when ref_logp_f32 != NULL && kl_token_scale > 0.0f &&
 *         (w != 0.0f || ref_logp_f32[t] < 0.0f)):
 *           * diff = clamp(ref_logp_f32[t] - logp, -10, 10), exp_diff = expf(diff)
 *           * kl = max(0, exp_diff - diff - 1)
 *           * kl_w = kl_token_scale * (exp_diff - 1)
 *         Caller pre-normalizes kl_token_scale (e.g. kl_beta / total_active_tokens) AND
 *         token_weights_f32 (e.g. A_i / total_active_tokens); kernel does NOT divide by BT.
 *         Prompt/pad tokens with tgt >= V_valid OR (w == 0 && ref_logp == 0) get zero PG & KL grad.
 *       - Active token definition for stats_out_f32[1] (active_nll) and stats_out_f32[2] (active_kl):
 *           * If token_weights_f32 != NULL: (w != 0.0f) || (ref_logp_f32 != NULL && kl_token_scale > 0 && ref_logp_f32[t] < 0.0f).
 *           * If token_weights_f32 == NULL (allowed in logp-only mode only): all valid tgt < V_valid.
 *       - stats_out_f32[4] (nullable; zeroed async inside call):
 *           [0] = sum(pg_loss), [1] = sum(active_nll), [2] = sum(active_kl), [3] = sum(clipped_tokens).
 *       - When dH_bf16 == NULL && dW_head_bf16 == NULL: logp/eval-only fast path (skips pass 2 & bwd GEMMs).
 *       - When writing dLogits: dLogits[t, v] = (pg_w + kl_w) * (p_v - 1_{v==tgt}) * softcap_deriv
 *         for v in [0, V_valid), and exact +0.0f for v in [V_valid, V_stride).
 * --------------------------------------------------------------------------- */
int osai_inkling_cce_rlvr_fwd_bwd_ex(
    void* ctx_stream,
    void* lt_handle,
    void* ws,
    size_t ws_bytes,
    const void* H_bf16,             /* [BT, D] BF16 */
    const void* W_head_bf16,        /* [V_stride, D] BF16 */
    const uint32_t* targets,        /* [BT] uint32 (targets >= V_valid masked to 0) */
    const float* token_weights_f32, /* [BT] FP32 signed weight (nullable iff dH==NULL && dW==NULL) */
    const float* old_logp_f32,      /* [BT] FP32 optional (NULL = REINFORCE/Dr.GRPO/SFT) */
    const float* ref_logp_f32,      /* [BT] FP32 optional (NULL = no KL) */
    float* logp_out_f32,            /* [BT] FP32 optional */
    float* stats_out_f32,           /* [4] FP32 device scalars optional (zeroed async) */
    void* dH_bf16,                  /* [BT, D] BF16 or NULL (dH == H is safe) */
    void* dW_head_bf16,             /* [V_stride, D] BF16 or NULL */
    void* scratch_buf,              /* >= osai_inkling_cce_scratch_bytes_ex(BT, V_stride, chunk_tokens) */
    size_t scratch_bytes,
    int BT,
    int D,
    int V_valid,
    int V_stride,
    float softcap,
    int chunk_tokens,
    float clip_eps_low,             /* e.g. 0.20f (in [0, 1)) */
    float clip_eps_high,            /* e.g. 0.28f (>= 0) */
    float kl_token_scale            /* e.g. kl_beta / total_active_tokens (<= 0 disables KL) */
);

/* ---------------------------------------------------------------------------
 * 6. FP32 Small-Parameter Optimizer & Gradient Scaling Helpers (CUDA-Graph safe)
 *    - osai_inkling_accum_grad_norm_sq_f32: norm_sq_f32[0] += sum(g_f32^2)
 *    - osai_inkling_adamw_f32_step: exact FP32 Cautious AdamW for tiny FP32 params
 *      (attn_res queries, sconv weights, loop_router_bias, alpha_x0, alpha_backout, res_scale)
 *    - osai_inkling_add_scaled_bf16: dst = (overwrite ? 0 : dst) + scale * src (aliasing safe)
 * --------------------------------------------------------------------------- */
int osai_inkling_accum_grad_norm_sq_f32(
    void* ctx_stream,
    const float* grad_f32,
    float* norm_sq_f32,
    size_t n
);

int osai_inkling_adamw_f32_step(
    void* ctx_stream,
    float* weight_f32,
    const float* grad_f32,
    float* m_f32,
    float* v_f32,
    const float* clip_scale_dev,
    const uint32_t* step_counter_dev,
    size_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd
);

int osai_inkling_add_scaled_bf16(
    void* ctx_stream,
    void* dst_bf16,
    const void* src_bf16,
    float scale,
    size_t n,
    int overwrite
);

#ifdef __cplusplus
}
#endif

#endif /* OSAI_INKLING_OPS_H */
