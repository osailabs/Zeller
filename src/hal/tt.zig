//! Direct Zero-Python C-ABI Bindings from Zig to Native Tenstorrent Blackhole (p150a)
//! `tt-metalium` / `ttnn-cpp` (`libosai_tt.so`, `kernels/tt/include/osai_tt.h`).

const std = @import("std");

pub const OsaiTtCtx = opaque {};
pub const OsaiTtTensor = opaque {};

pub const Status = enum(c_int) {
    ok = 0,
    invalid_arg = -1,
    device = -2,
    runtime = -3,
    oom = -4,
    unsupported = -5,
    trace = -6,
    unknown = -99,
    _,
};

pub const DType = enum(c_int) {
    bf16 = 0,
    bfp8_b = 1,
    bfp4_b = 2,
    f32 = 3,
};

pub const MathFidelity = enum(c_int) {
    lofi = 0,
    hifi2 = 1,
    hifi3 = 2,
    hifi4 = 3,
};

pub const MemLayout = enum(c_int) {
    dram_interleaved = 0,
    dram_width_sharded = 1,
    l1_interleaved = 2,
};

pub const default_l1_small_bytes: usize = 32 * 1024;
pub const default_trace_region_bytes: usize = 256 * 1024 * 1024;

// Lifecycle & Device Info
pub extern "C" fn osai_tt_init(device_id: c_int, l1_small_bytes: usize, trace_region_bytes: usize) ?*OsaiTtCtx;
pub extern "C" fn osai_tt_destroy(ctx: *OsaiTtCtx) void;
pub extern "C" fn osai_tt_device_info(
    ctx: *OsaiTtCtx,
    name_buf: [*]u8,
    name_cap: usize,
    grid_x: *c_int,
    grid_y: *c_int,
    dram_gb: *f64,
    num_dram_channels: *c_int,
) c_int;
pub extern "C" fn osai_tt_ai_clock_mhz(ctx: *OsaiTtCtx, out_mhz: *c_int) c_int;
pub extern "C" fn osai_tt_sync(ctx: *OsaiTtCtx) c_int;
pub extern "C" fn osai_tt_last_error() [*:0]const u8;

// Metal Trace Capture & Replay
pub extern "C" fn osai_tt_trace_begin(ctx: *OsaiTtCtx, out_trace_id: *u32) c_int;
pub extern "C" fn osai_tt_trace_end(ctx: *OsaiTtCtx, trace_id: u32) c_int;
pub extern "C" fn osai_tt_trace_replay(ctx: *OsaiTtCtx, trace_id: u32, blocking: c_int) c_int;
pub extern "C" fn osai_tt_trace_release(ctx: *OsaiTtCtx, trace_id: u32) c_int;

// Device-Resident Tiled Tensor Handles (raw IEEE BF16 u16 host I/O)
pub extern "C" fn osai_tt_tensor_create_from_bf16(
    ctx: *OsaiTtCtx,
    data_bf16: [*]const u16,
    shape: [*]const u32,
    rank: u32,
    dtype: c_int,
    mem_layout: c_int,
) ?*OsaiTtTensor;
pub extern "C" fn osai_tt_tensor_create_empty(
    ctx: *OsaiTtCtx,
    shape: [*]const u32,
    rank: u32,
    dtype: c_int,
    mem_layout: c_int,
) ?*OsaiTtTensor;
pub extern "C" fn osai_tt_tensor_upload_bf16(
    ctx: *OsaiTtCtx,
    tensor: *OsaiTtTensor,
    data_bf16: [*]const u16,
    num_elems: usize,
) c_int;
pub extern "C" fn osai_tt_tensor_download_bf16(
    ctx: *OsaiTtCtx,
    tensor: *const OsaiTtTensor,
    out_bf16: [*]u16,
    num_elems: usize,
) c_int;
pub extern "C" fn osai_tt_tensor_shape(
    tensor: *const OsaiTtTensor,
    out_shape: ?[*]u32,
    max_rank: u32,
    out_rank: ?*u32,
) c_int;
pub extern "C" fn osai_tt_tensor_dtype(tensor: *const OsaiTtTensor) c_int;
pub extern "C" fn osai_tt_tensor_destroy(tensor: *OsaiTtTensor) void;

// Core Zero-Python Transformer Ops
pub extern "C" fn osai_tt_matmul(
    ctx: *OsaiTtCtx,
    a: *const OsaiTtTensor,
    b: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    transpose_a: c_int,
    transpose_b: c_int,
    math_fidelity: c_int,
) c_int;
pub extern "C" fn osai_tt_rmsnorm_fwd(
    ctx: *OsaiTtCtx,
    x: *const OsaiTtTensor,
    w: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    eps: f32,
) c_int;
pub extern "C" fn osai_tt_add(
    ctx: *OsaiTtCtx,
    a: *const OsaiTtTensor,
    b: *const OsaiTtTensor,
    out: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_mul(
    ctx: *OsaiTtCtx,
    a: *const OsaiTtTensor,
    b: *const OsaiTtTensor,
    out: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_swiglu_fwd(
    ctx: *OsaiTtCtx,
    gate: *const OsaiTtTensor,
    up: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    use_softcap: c_int,
) c_int;
pub extern "C" fn osai_tt_sdpa_causal_fwd(
    ctx: *OsaiTtCtx,
    q: *const OsaiTtTensor,
    k: *const OsaiTtTensor,
    v: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_sgd_step(
    ctx: *OsaiTtCtx,
    weight: *OsaiTtTensor,
    grad: *const OsaiTtTensor,
    lr: f32,
) c_int;
pub extern "C" fn osai_tt_adamw_step(
    ctx: *OsaiTtCtx,
    weight: *OsaiTtTensor,
    grad: *const OsaiTtTensor,
    m: *OsaiTtTensor,
    v: *OsaiTtTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    step: u32,
) c_int;

// Direct Native tt-metalium Custom Tensix Kernels (ZERO ttnn op dispatch)
pub extern "C" fn osai_tt_metal_softcap_bf16(
    ctx: *OsaiTtCtx,
    in_tensor: *const OsaiTtTensor,
    out_tensor: *OsaiTtTensor,
    softcap: f32,
) c_int;
pub extern "C" fn osai_tt_metal_add_bf16(
    ctx: *OsaiTtCtx,
    a: *const OsaiTtTensor,
    b: *const OsaiTtTensor,
    out: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_metal_silu_mul_bf16(
    ctx: *OsaiTtCtx,
    gate_bf16: *const OsaiTtTensor,
    up_bf16: *const OsaiTtTensor,
    out_bf16: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_metal_rmsnorm_bf16(
    ctx: *OsaiTtCtx,
    x_bf16: *const OsaiTtTensor,
    w_bf16: *const OsaiTtTensor,
    out_bf16: *OsaiTtTensor,
    eps: f32,
) c_int;

// Training Backward, Loss, Embedding, Casting & Causal GQA Attention Ops
pub extern "C" fn osai_tt_cast(
    ctx: *OsaiTtCtx,
    src: *const OsaiTtTensor,
    dst: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_zero(
    ctx: *OsaiTtCtx,
    tensor: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_add_inplace(
    ctx: *OsaiTtCtx,
    dst: *OsaiTtTensor,
    src: *const OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_sum_sq_f32(
    ctx: *OsaiTtCtx,
    tensor: *const OsaiTtTensor,
    out_sum_sq_f32: *f32,
) c_int;
pub extern "C" fn osai_tt_scale_inplace(
    ctx: *OsaiTtCtx,
    tensor: *OsaiTtTensor,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_rmsnorm_bwd(
    ctx: *OsaiTtCtx,
    x: *const OsaiTtTensor,
    w: *const OsaiTtTensor,
    dy: *const OsaiTtTensor,
    dx: *OsaiTtTensor,
    dw: *OsaiTtTensor,
    eps: f32,
) c_int;
pub extern "C" fn osai_tt_swiglu_bwd(
    ctx: *OsaiTtCtx,
    gate: *const OsaiTtTensor,
    up: *const OsaiTtTensor,
    dout: *const OsaiTtTensor,
    dgate: *OsaiTtTensor,
    dup: *OsaiTtTensor,
    use_softcap: c_int,
) c_int;
pub extern "C" fn osai_tt_ce_fwd_bwd(
    ctx: *OsaiTtCtx,
    logits: *const OsaiTtTensor,
    targets_host: [*]const u32,
    bt: c_int,
    vocab: c_int,
    softcap: f32,
    dlogits_out: ?*OsaiTtTensor,
    out_loss_f32: *f32,
) c_int;
pub extern "C" fn osai_tt_embed_fwd(
    ctx: *OsaiTtCtx,
    weight: *const OsaiTtTensor,
    tokens_host: [*]const u32,
    bt: c_int,
    d_model: c_int,
    out: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_embed_bwd(
    ctx: *OsaiTtCtx,
    tokens_host: [*]const u32,
    bt: c_int,
    vocab: c_int,
    d_model: c_int,
    dy: *const OsaiTtTensor,
    dweight: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_gqa_causal_fwd_train(
    ctx: *OsaiTtCtx,
    q: *const OsaiTtTensor,
    k: *const OsaiTtTensor,
    v: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    probs_out: *OsaiTtTensor,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_gqa_causal_bwd(
    ctx: *OsaiTtCtx,
    q: *const OsaiTtTensor,
    k: *const OsaiTtTensor,
    v: *const OsaiTtTensor,
    probs: *const OsaiTtTensor,
    dout: *const OsaiTtTensor,
    dq: *OsaiTtTensor,
    dk: *OsaiTtTensor,
    dv: *OsaiTtTensor,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_rope_half_split_fwd(
    ctx: *OsaiTtCtx,
    x: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    n_heads: c_int,
    head_dim: c_int,
    rope_theta: f32,
) c_int;
pub extern "C" fn osai_tt_rope_half_split_bwd(
    ctx: *OsaiTtCtx,
    dy: *const OsaiTtTensor,
    dx: *OsaiTtTensor,
    n_heads: c_int,
    head_dim: c_int,
    rope_theta: f32,
) c_int;

// Batched [B, T] Ops (2D [B*T, dim] activation layout)
pub extern "C" fn osai_tt_rope_half_split_fwd_batched(
    ctx: *OsaiTtCtx,
    x: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    head_dim: c_int,
    rope_theta: f32,
) c_int;
pub extern "C" fn osai_tt_rope_half_split_bwd_batched(
    ctx: *OsaiTtCtx,
    dy: *const OsaiTtTensor,
    dx: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    head_dim: c_int,
    rope_theta: f32,
) c_int;
pub extern "C" fn osai_tt_gqa_causal_fwd_train_batched(
    ctx: *OsaiTtCtx,
    q: *const OsaiTtTensor,
    k: *const OsaiTtTensor,
    v: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    probs_out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_gqa_causal_bwd_batched(
    ctx: *OsaiTtCtx,
    q: *const OsaiTtTensor,
    k: *const OsaiTtTensor,
    v: *const OsaiTtTensor,
    probs: *const OsaiTtTensor,
    dout: *const OsaiTtTensor,
    dq: *OsaiTtTensor,
    dk: *OsaiTtTensor,
    dv: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    scale: f32,
) c_int;

// 100% On-Device Embedding Fwd/Bwd & Chunked LM-Head + Softcap + CE
pub extern "C" fn osai_tt_embed_fwd_fast(
    ctx: *OsaiTtCtx,
    weight: *const OsaiTtTensor,
    tokens_host: [*]const u32,
    bt: c_int,
    d_model: c_int,
    out: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_embed_bwd_fast(
    ctx: *OsaiTtCtx,
    tokens_host: [*]const u32,
    bt: c_int,
    vocab: c_int,
    d_model: c_int,
    dy: *const OsaiTtTensor,
    dweight: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_lm_head_ce_chunked_fwd_bwd(
    ctx: *OsaiTtCtx,
    x_final: *const OsaiTtTensor,
    lm_head_w: *const OsaiTtTensor,
    targets_host: [*]const u32,
    bt: c_int,
    d_model: c_int,
    vocab: c_int,
    chunk_tokens: c_int,
    softcap: f32,
    math_fidelity: c_int,
    dx_final_out: ?*OsaiTtTensor,
    dlm_head_out: ?*OsaiTtTensor,
    out_loss_f32: *f32,
) c_int;

// Fused On-Device Optimizers, Grad Clipping & Compute-Multiplier Helpers
pub extern "C" fn osai_tt_adamw_step_ex(
    ctx: *OsaiTtCtx,
    weight: *OsaiTtTensor,
    grad: *const OsaiTtTensor,
    m: *OsaiTtTensor,
    v: *OsaiTtTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    cautious_wd: c_int,
    step: u32,
) c_int;
pub extern "C" fn osai_tt_adamw_step_cast_ex(
    ctx: *OsaiTtCtx,
    weight: *OsaiTtTensor,
    grad: *const OsaiTtTensor,
    m: *OsaiTtTensor,
    v: *OsaiTtTensor,
    exec_out: *OsaiTtTensor,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    cautious_wd: c_int,
    step: u32,
) c_int;
pub extern "C" fn osai_tt_clip_grad_norm_multi(
    ctx: *OsaiTtCtx,
    grads: [*]const *OsaiTtTensor,
    n_grads: usize,
    max_norm: f32,
    out_norm_f32: *f32,
) c_int;
pub extern "C" fn osai_tt_normuon_step(
    ctx: *OsaiTtCtx,
    weight_f32: *OsaiTtTensor,
    grad_bf16: *const OsaiTtTensor,
    momentum_f32: *OsaiTtTensor,
    lr: f32,
    beta: f32,
    wd: f32,
    cautious_wd: c_int,
    ns_steps: c_int,
    nesterov: c_int,
) c_int;
pub extern "C" fn osai_tt_normuon_step_ex(
    ctx: *OsaiTtCtx,
    weight_f32: *OsaiTtTensor,
    grad_bf16: *const OsaiTtTensor,
    momentum_f32: *OsaiTtTensor,
    lr: f32,
    beta: f32,
    wd: f32,
    cautious_wd: c_int,
    ns_steps: c_int,
    nesterov: c_int,
    use_polarexpress: c_int,
) c_int;
pub extern "C" fn osai_tt_gqa_rope_causal_fwd_train_batched(
    ctx: *OsaiTtCtx,
    q_in: *const OsaiTtTensor,
    k_in: *const OsaiTtTensor,
    v_in: *const OsaiTtTensor,
    q_rope_4d_out: *OsaiTtTensor,
    k_rope_4d_out: *OsaiTtTensor,
    out: *OsaiTtTensor,
    probs_out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    do_qk_norm: c_int,
    rms_eps: f32,
    rope_theta: f32,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_gqa_rope_causal_bwd_batched(
    ctx: *OsaiTtCtx,
    q_rope_4d: *const OsaiTtTensor,
    k_rope_4d: *const OsaiTtTensor,
    q_pre_opt: ?*const OsaiTtTensor,
    k_pre_opt: ?*const OsaiTtTensor,
    v_in: *const OsaiTtTensor,
    probs: *const OsaiTtTensor,
    dout: *const OsaiTtTensor,
    dq_out: *OsaiTtTensor,
    dk_out: *OsaiTtTensor,
    dv_out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    do_qk_norm: c_int,
    rms_eps: f32,
    rope_theta: f32,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_shortconv4_fwd_batched(
    ctx: *OsaiTtCtx,
    x: *const OsaiTtTensor,
    w: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    d_model: c_int,
) c_int;
pub extern "C" fn osai_tt_shortconv4_bwd_batched(
    ctx: *OsaiTtCtx,
    x: *const OsaiTtTensor,
    w: *const OsaiTtTensor,
    dy: *const OsaiTtTensor,
    dx: *OsaiTtTensor,
    dw: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    d_model: c_int,
) c_int;
pub extern "C" fn osai_tt_block_attn_res_fwd(
    ctx: *OsaiTtCtx,
    states: [*]const *const OsaiTtTensor,
    n_states: c_int,
    w_q: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    alphas_out: *OsaiTtTensor,
    rms_eps: f32,
) c_int;
pub extern "C" fn osai_tt_block_attn_res_bwd(
    ctx: *OsaiTtCtx,
    states: [*]const *const OsaiTtTensor,
    n_states: c_int,
    w_q: *const OsaiTtTensor,
    alphas: *const OsaiTtTensor,
    dout: *const OsaiTtTensor,
    dstates_out: [*]const *OsaiTtTensor,
    dw_q_out: *OsaiTtTensor,
    rms_eps: f32,
) c_int;
pub extern "C" fn osai_tt_qk_norm_fwd(
    ctx: *OsaiTtCtx,
    x: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    n_heads: c_int,
    head_dim: c_int,
    eps: f32,
) c_int;
pub extern "C" fn osai_tt_qk_norm_bwd(
    ctx: *OsaiTtCtx,
    x: *const OsaiTtTensor,
    dy: *const OsaiTtTensor,
    dx: *OsaiTtTensor,
    n_heads: c_int,
    head_dim: c_int,
    eps: f32,
) c_int;
pub extern "C" fn osai_tt_axpby(
    ctx: *OsaiTtCtx,
    a: f32,
    x: *const OsaiTtTensor,
    b: f32,
    y: *const OsaiTtTensor,
    out: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_dot_f32(
    ctx: *OsaiTtCtx,
    a: *const OsaiTtTensor,
    b: *const OsaiTtTensor,
    out_dot_f32: *f32,
) c_int;

// Zeller TT v4 High-MFU Unlocks (additive, backward-compatible ABI)
pub extern "C" fn osai_tt_metal_swiglu_fwd_fused_gu(
    ctx: *OsaiTtCtx,
    gu: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    use_softcap: c_int,
) c_int;
pub extern "C" fn osai_tt_metal_swiglu_bwd_fused_gu(
    ctx: *OsaiTtCtx,
    gu: *const OsaiTtTensor,
    dout: *const OsaiTtTensor,
    d_gu: *OsaiTtTensor,
    use_softcap: c_int,
) c_int;
pub extern "C" fn osai_tt_metal_rope_half_split_4d(
    ctx: *OsaiTtCtx,
    x4: *const OsaiTtTensor,
    out4: *OsaiTtTensor,
    rope_theta: f32,
    inverse: c_int,
) c_int;
pub extern "C" fn osai_tt_metal_causal_scale_softmax(
    ctx: *OsaiTtCtx,
    scores: *const OsaiTtTensor,
    probs: *OsaiTtTensor,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_metal_softmax_bwd_scale(
    ctx: *OsaiTtCtx,
    probs: *const OsaiTtTensor,
    dp: *const OsaiTtTensor,
    ds: *OsaiTtTensor,
    scale: f32,
) c_int;
pub extern "C" fn osai_tt_gqa_rope_causal_fwd_train_batched_ex(
    ctx: *OsaiTtCtx,
    q_in: *const OsaiTtTensor,
    k_in: *const OsaiTtTensor,
    v_in: *const OsaiTtTensor,
    q_rope_4d_out: *OsaiTtTensor,
    k_rope_4d_out: *OsaiTtTensor,
    out: *OsaiTtTensor,
    probs_out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    do_qk_norm: c_int,
    rms_eps: f32,
    rope_theta: f32,
    scale: f32,
    attn_dtype: c_int,
    math_fidelity: c_int,
) c_int;
pub extern "C" fn osai_tt_gqa_rope_causal_bwd_batched_ex(
    ctx: *OsaiTtCtx,
    q_rope_4d: *const OsaiTtTensor,
    k_rope_4d: *const OsaiTtTensor,
    q_pre_opt: ?*const OsaiTtTensor,
    k_pre_opt: ?*const OsaiTtTensor,
    v_in: *const OsaiTtTensor,
    probs: *const OsaiTtTensor,
    dout: *const OsaiTtTensor,
    dq_out: *OsaiTtTensor,
    dk_out: *OsaiTtTensor,
    dv_out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    do_qk_norm: c_int,
    rms_eps: f32,
    rope_theta: f32,
    scale: f32,
    attn_dtype: c_int,
    math_fidelity: c_int,
) c_int;
pub extern "C" fn osai_tt_gqa_qkv_rope_causal_fwd_train_batched_ex(
    ctx: *OsaiTtCtx,
    qkv_in: *const OsaiTtTensor,
    q_rope_4d_out: *OsaiTtTensor,
    k_rope_4d_out: *OsaiTtTensor,
    v_4d_out: *OsaiTtTensor,
    out: *OsaiTtTensor,
    probs_out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    do_qk_norm: c_int,
    rms_eps: f32,
    rope_theta: f32,
    scale: f32,
    attn_dtype: c_int,
    math_fidelity: c_int,
) c_int;
pub extern "C" fn osai_tt_gqa_qkv_rope_causal_bwd_batched_ex(
    ctx: *OsaiTtCtx,
    q_rope_4d: *const OsaiTtTensor,
    k_rope_4d: *const OsaiTtTensor,
    v_4d: *const OsaiTtTensor,
    q_pre_opt: ?*const OsaiTtTensor,
    k_pre_opt: ?*const OsaiTtTensor,
    probs: *const OsaiTtTensor,
    dout: *const OsaiTtTensor,
    dqkv_out: *OsaiTtTensor,
    batch: c_int,
    seq_len: c_int,
    n_heads: c_int,
    n_kv_heads: c_int,
    head_dim: c_int,
    do_qk_norm: c_int,
    rms_eps: f32,
    rope_theta: f32,
    scale: f32,
    attn_dtype: c_int,
    math_fidelity: c_int,
) c_int;
pub extern "C" fn osai_tt_tensor_create_u32_rm(
    ctx: *OsaiTtCtx,
    shape: [*]const u32,
    rank: u32,
) ?*OsaiTtTensor;
pub extern "C" fn osai_tt_tensor_upload_u32_rm(
    ctx: *OsaiTtCtx,
    tensor: *OsaiTtTensor,
    data: [*]const u32,
    num_elems: usize,
) c_int;
pub extern "C" fn osai_tt_tensor_create_f32_rm(
    ctx: *OsaiTtCtx,
    shape: [*]const u32,
    rank: u32,
) ?*OsaiTtTensor;
pub extern "C" fn osai_tt_tensor_download_f32(
    ctx: *OsaiTtCtx,
    tensor: *const OsaiTtTensor,
    out_f32: [*]f32,
    num_elems: usize,
) c_int;
pub extern "C" fn osai_tt_embed_fwd_dev(
    ctx: *OsaiTtCtx,
    weight: *const OsaiTtTensor,
    idx_u32_rm: *const OsaiTtTensor,
    bt: c_int,
    d_model: c_int,
    out: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_embed_bwd_dev(
    ctx: *OsaiTtCtx,
    idx_u32_rm_4d: *const OsaiTtTensor,
    bt: c_int,
    vocab: c_int,
    d_model: c_int,
    dy: *const OsaiTtTensor,
    dweight: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_lm_head_ce_chunked_fwd_bwd_dev(
    ctx: *OsaiTtCtx,
    x_final: *const OsaiTtTensor,
    lm_head_w: *const OsaiTtTensor,
    targets_u32_rm: *const OsaiTtTensor,
    bt: c_int,
    d_model: c_int,
    vocab: c_int,
    chunk_tokens: c_int,
    softcap: f32,
    math_fidelity: c_int,
    dx_final_out: ?*OsaiTtTensor,
    dlm_head_out: ?*OsaiTtTensor,
    loss_f32_out: *OsaiTtTensor,
) c_int;
pub extern "C" fn osai_tt_matmul_ex(
    ctx: *OsaiTtCtx,
    a: *const OsaiTtTensor,
    b: *const OsaiTtTensor,
    out: *OsaiTtTensor,
    transpose_a: c_int,
    transpose_b: c_int,
    math_fidelity: c_int,
    use_2d_mcast: c_int,
) c_int;

pub const Error = error{
    TtInvalidArg,
    TtDeviceError,
    TtRuntimeError,
    TtOutOfMemory,
    TtUnsupported,
    TtTraceError,
    TtKernelFailed,
};

pub inline fn check(rc: c_int) Error!void {
    if (rc == 0) return;
    return switch (@as(Status, @enumFromInt(rc))) {
        .ok => {},
        .invalid_arg => error.TtInvalidArg,
        .device => error.TtDeviceError,
        .runtime => error.TtRuntimeError,
        .oom => error.TtOutOfMemory,
        .unsupported => error.TtUnsupported,
        .trace => error.TtTraceError,
        else => error.TtKernelFailed,
    };
}

test "C-ABI enum values and opaque handle invariants match osai_tt.h" {
    try std.testing.expectEqual(@as(c_int, 0), @intFromEnum(Status.ok));
    try std.testing.expectEqual(@as(c_int, -1), @intFromEnum(Status.invalid_arg));
    try std.testing.expectEqual(@as(c_int, -2), @intFromEnum(Status.device));
    try std.testing.expectEqual(@as(c_int, -3), @intFromEnum(Status.runtime));
    try std.testing.expectEqual(@as(c_int, -4), @intFromEnum(Status.oom));
    try std.testing.expectEqual(@as(c_int, -5), @intFromEnum(Status.unsupported));
    try std.testing.expectEqual(@as(c_int, -6), @intFromEnum(Status.trace));
    try std.testing.expectEqual(@as(c_int, -99), @intFromEnum(Status.unknown));

    try std.testing.expectEqual(@as(c_int, 0), @intFromEnum(DType.bf16));
    try std.testing.expectEqual(@as(c_int, 1), @intFromEnum(DType.bfp8_b));
    try std.testing.expectEqual(@as(c_int, 2), @intFromEnum(DType.bfp4_b));
    try std.testing.expectEqual(@as(c_int, 3), @intFromEnum(DType.f32));

    try std.testing.expectEqual(@as(c_int, 0), @intFromEnum(MathFidelity.lofi));
    try std.testing.expectEqual(@as(c_int, 1), @intFromEnum(MathFidelity.hifi2));
    try std.testing.expectEqual(@as(c_int, 2), @intFromEnum(MathFidelity.hifi3));
    try std.testing.expectEqual(@as(c_int, 3), @intFromEnum(MathFidelity.hifi4));

    try std.testing.expectEqual(@as(c_int, 0), @intFromEnum(MemLayout.dram_interleaved));
    try std.testing.expectEqual(@as(c_int, 1), @intFromEnum(MemLayout.dram_width_sharded));
    try std.testing.expectEqual(@as(c_int, 2), @intFromEnum(MemLayout.l1_interleaved));

    try std.testing.expectEqual(@sizeOf(usize), @sizeOf(*OsaiTtCtx));
    try std.testing.expectEqual(@sizeOf(usize), @sizeOf(*OsaiTtTensor));
    try std.testing.expectEqual(@as(usize, 32 * 1024), default_l1_small_bytes);
    try std.testing.expectEqual(@as(usize, 256 * 1024 * 1024), default_trace_region_bytes);

    try check(0);
    try std.testing.expectError(error.TtInvalidArg, check(-1));
    try std.testing.expectError(error.TtDeviceError, check(-2));
    try std.testing.expectError(error.TtRuntimeError, check(-3));
    try std.testing.expectError(error.TtOutOfMemory, check(-4));
    try std.testing.expectError(error.TtUnsupported, check(-5));
    try std.testing.expectError(error.TtTraceError, check(-6));
    try std.testing.expectError(error.TtKernelFailed, check(-99));
}
