//! Direct Zero-Overhead C-ABI Bindings from Zig to Native CUDA/PTX + cuBLASLt (`osai_kernels.cu`).

const std = @import("std");

pub const OsaiCudaCtx = opaque {};

pub extern "C" fn osai_cuda_init(device_id: c_int, cublas_workspace: ?*anyopaque, workspace_bytes: usize) ?*OsaiCudaCtx;
pub extern "C" fn osai_cuda_destroy(ctx: *OsaiCudaCtx) void;
pub extern "C" fn osai_cuda_get_stream(ctx: *OsaiCudaCtx) ?*anyopaque;
pub extern "C" fn osai_cuda_get_lt_handle(ctx: *OsaiCudaCtx) ?*anyopaque;
pub extern "C" fn osai_cuda_get_lt_workspace(ctx: *OsaiCudaCtx) ?*anyopaque;
pub extern "C" fn osai_cuda_get_lt_workspace_bytes(ctx: *OsaiCudaCtx) usize;
pub extern "C" fn osai_cuda_device_info(
    device_id: c_int,
    name_buf: [*]u8,
    name_cap: usize,
    sm_major: *c_int,
    sm_minor: *c_int,
    sm_count: *c_int,
    total_vram_gb: *f64,
) void;

pub extern "C" fn osai_cuda_malloc(bytes: usize) ?*anyopaque;
pub extern "C" fn osai_cuda_free(ptr: ?*anyopaque) void;
pub extern "C" fn osai_cuda_malloc_host_pinned(bytes: usize) ?*anyopaque;
pub extern "C" fn osai_cuda_free_host_pinned(ptr: ?*anyopaque) void;
pub extern "C" fn osai_cuda_memset_zero(ctx: *OsaiCudaCtx, dst: *anyopaque, bytes: usize) c_int;
pub extern "C" fn osai_cuda_memcpy_h2d_async(ctx: *OsaiCudaCtx, dst: *anyopaque, src: *const anyopaque, bytes: usize) c_int;
pub extern "C" fn osai_cuda_memcpy_d2h_async(ctx: *OsaiCudaCtx, dst: *anyopaque, src: *const anyopaque, bytes: usize) c_int;
pub extern "C" fn osai_cuda_sync(ctx: *OsaiCudaCtx) c_int;

pub extern "C" fn osai_cuda_graph_begin(ctx: *OsaiCudaCtx) c_int;
pub extern "C" fn osai_cuda_graph_end(ctx: *OsaiCudaCtx) c_int;
pub extern "C" fn osai_cuda_graph_launch(ctx: *OsaiCudaCtx) c_int;
pub extern "C" fn osai_cuda_graph_destroy(ctx: *OsaiCudaCtx) void;

pub extern "C" fn osai_cuda_timer_start(ctx: *OsaiCudaCtx) c_int;
pub extern "C" fn osai_cuda_timer_stop_ms(ctx: *OsaiCudaCtx) f32;

pub extern "C" fn osai_init_bf16_normal(ctx: *OsaiCudaCtx, dst: *anyopaque, n: usize, std_dev: f32, seed: u64) c_int;
pub extern "C" fn osai_init_bf16_const(ctx: *OsaiCudaCtx, dst: *anyopaque, n: usize, val: f32) c_int;
pub extern "C" fn osai_init_u32_synthetic_tokens(ctx: *OsaiCudaCtx, dst: *anyopaque, n: usize, vocab_size: u32, seed: u64) c_int;

pub extern "C" fn osai_gemm_bf16(
    ctx: *OsaiCudaCtx,
    trans_a: c_int,
    trans_b: c_int,
    M: c_int,
    N: c_int,
    K: c_int,
    alpha: f32,
    A: *const anyopaque,
    B: *const anyopaque,
    beta: f32,
    C: *anyopaque,
) c_int;

pub extern "C" fn osai_gemm_fp8_nt(
    ctx: *OsaiCudaCtx,
    M: c_int,
    N: c_int,
    K: c_int,
    alpha: f32,
    A_bf16: *const anyopaque,
    B_bf16: *const anyopaque,
    beta: f32,
    C_bf16: *anyopaque,
    scratch_a_fp8: *anyopaque,
    scratch_b_fp8: *anyopaque,
    scratch_scales_f32: *anyopaque,
) c_int;

pub extern "C" fn osai_embed_fwd(ctx: *OsaiCudaCtx, tok_ids: *const anyopaque, w_emb: *const anyopaque, out: *anyopaque, BT: c_int, D: c_int) c_int;
pub extern "C" fn osai_embed_bwd(ctx: *OsaiCudaCtx, tok_ids: *const anyopaque, dout: *const anyopaque, dw_emb: *anyopaque, BT: c_int, D: c_int) c_int;

pub extern "C" fn osai_rmsnorm_fwd(ctx: *OsaiCudaCtx, x: *const anyopaque, w: *const anyopaque, y: *anyopaque, rstd: *anyopaque, BT: c_int, D: c_int, eps: f32) c_int;
pub extern "C" fn osai_rmsnorm_bwd(ctx: *OsaiCudaCtx, x: *const anyopaque, w: *const anyopaque, rstd: *const anyopaque, dy: *const anyopaque, dx: *anyopaque, dw_f32: *anyopaque, BT: c_int, D: c_int) c_int;
pub extern "C" fn osai_f32_to_bf16_add(ctx: *OsaiCudaCtx, src_f32: *const anyopaque, dst_bf16: *anyopaque, n: usize) c_int;
pub extern "C" fn osai_f32_to_bf16_copy(ctx: *OsaiCudaCtx, src_f32: *const anyopaque, dst_bf16: *anyopaque, n: usize) c_int;

pub extern "C" fn osai_qkv_split_rope_fwd(ctx: *OsaiCudaCtx, qkv: *const anyopaque, Q: *anyopaque, K: *anyopaque, V: *anyopaque, B: c_int, T: c_int, H: c_int, Hkv: c_int, Dh: c_int, rope_theta: f32) c_int;
pub extern "C" fn osai_qkv_merge_rope_bwd(ctx: *OsaiCudaCtx, dQ: *const anyopaque, dK: *const anyopaque, dV: *const anyopaque, dqkv: *anyopaque, B: c_int, T: c_int, H: c_int, Hkv: c_int, Dh: c_int, rope_theta: f32) c_int;

pub extern "C" fn osai_flash_attn_gqa_fwd(ctx: *OsaiCudaCtx, Q: *const anyopaque, K: *const anyopaque, V: *const anyopaque, O_bthd: *anyopaque, lse: *anyopaque, B: c_int, T: c_int, H: c_int, Hkv: c_int, Dh: c_int) c_int;
pub extern "C" fn osai_flash_attn_gqa_bwd(ctx: *OsaiCudaCtx, Q: *const anyopaque, K: *const anyopaque, V: *const anyopaque, O_bthd: *const anyopaque, lse: *const anyopaque, dO_bthd: *const anyopaque, dQ: *anyopaque, dK: *anyopaque, dV: *anyopaque, B: c_int, T: c_int, H: c_int, Hkv: c_int, Dh: c_int) c_int;

pub extern "C" fn osai_swiglu_fwd(ctx: *OsaiCudaCtx, gu: *const anyopaque, out: *anyopaque, BT: c_int, FF: c_int, use_softcap: c_int) c_int;
pub extern "C" fn osai_swiglu_bwd(ctx: *OsaiCudaCtx, gu: *const anyopaque, dout: *const anyopaque, dgu: *anyopaque, BT: c_int, FF: c_int, use_softcap: c_int) c_int;

pub extern "C" fn osai_add_bf16(ctx: *OsaiCudaCtx, a: *const anyopaque, b: *const anyopaque, y: *anyopaque, n: usize) c_int;
pub extern "C" fn osai_add_inplace_bf16(ctx: *OsaiCudaCtx, dst: *anyopaque, src: *const anyopaque, n: usize) c_int;

pub extern "C" fn osai_fused_ce_fwd_bwd(ctx: *OsaiCudaCtx, logits_bf16: *anyopaque, targets: *const anyopaque, loss_out_f32: *anyopaque, BT: c_int, V: c_int, softcap: f32) c_int;

pub extern "C" fn osai_inc_u32_dev(ctx: *OsaiCudaCtx, counter_dev: *anyopaque) c_int;
pub extern "C" fn osai_accum_grad_norm_sq(ctx: *OsaiCudaCtx, grad_bf16: *const anyopaque, norm_sq_f32: *anyopaque, n: usize) c_int;
pub extern "C" fn osai_compute_clip_scale(ctx: *OsaiCudaCtx, norm_sq_f32: *const anyopaque, clip_scale_f32: *anyopaque, max_norm: f32) c_int;
pub extern "C" fn osai_stochastic_bf16_adamw_step(
    ctx: *OsaiCudaCtx,
    weight_bf16: *anyopaque,
    grad_bf16: *const anyopaque,
    m_bf16: *anyopaque,
    v_bf16: *anyopaque,
    clip_scale_dev: ?*const anyopaque,
    step_counter_dev: ?*const anyopaque,
    n: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    param_salt: u32,
) c_int;

pub extern "C" fn osai_bf16_l2_checksum(ctx: *OsaiCudaCtx, ptr: *const anyopaque, n: usize, out_sum_sq_f32: *anyopaque) c_int;

// Advanced Tensor-Core WMMA FlashAttention-2, 1x128 FP8 & PolarExpress NorMuon (osai_advanced.h)
pub extern "C" fn osai_flash_attn_wmma_fwd(stream: ?*anyopaque, Q: *const anyopaque, K: *const anyopaque, V: *const anyopaque, O_bthd: *anyopaque, lse: *anyopaque, B: c_int, T: c_int, H: c_int, Hkv: c_int, Dh: c_int) c_int;
pub extern "C" fn osai_flash_attn_wmma_bwd(stream: ?*anyopaque, Q: *const anyopaque, K: *const anyopaque, V: *const anyopaque, O_bthd: *const anyopaque, lse: *const anyopaque, dO_bthd: *const anyopaque, dQ: *anyopaque, dK: *anyopaque, dV: *anyopaque, B: c_int, T: c_int, H: c_int, Hkv: c_int, Dh: c_int) c_int;
pub extern "C" fn osai_flash_attn_wmma_bwd_ex(stream: ?*anyopaque, Q: *const anyopaque, K: *const anyopaque, V: *const anyopaque, O_bthd: *const anyopaque, lse: *const anyopaque, dO_bthd: *const anyopaque, dQ: *anyopaque, dK: *anyopaque, dV: *anyopaque, B: c_int, T: c_int, H: c_int, Hkv: c_int, Dh: c_int, scratch_D_f32: ?*anyopaque) c_int;
pub extern "C" fn osai_quant_fp8_block128(stream: ?*anyopaque, src_bf16: *const anyopaque, dst_fp8_e4m3: *anyopaque, block_scales_f32: *anyopaque, M: c_int, K: c_int) c_int;
pub extern "C" fn osai_normuon_step(
    stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    lt_workspace: ?*anyopaque,
    lt_workspace_bytes: usize,
    weight_bf16: *anyopaque,
    grad_bf16: *const anyopaque,
    momentum_bf16: *anyopaque,
    scratch_x_bf16: *anyopaque,
    scratch_a_bf16: *anyopaque,
    scratch_b_bf16: *anyopaque,
    clip_scale_dev: ?*const anyopaque,
    step_counter_dev: ?*const anyopaque,
    rows: c_int,
    cols: c_int,
    lr: f32,
    momentum_beta: f32,
    wd: f32,
    ns_steps: c_int,
    param_salt: u32,
) c_int;
pub extern "C" fn osai_normuon_step_fast(
    stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    lt_workspace: ?*anyopaque,
    lt_workspace_bytes: usize,
    weight_bf16: *anyopaque,
    grad_bf16: *const anyopaque,
    momentum_bf16: *anyopaque,
    scratch_x_bf16: *anyopaque,
    scratch_a_bf16: *anyopaque,
    scratch_b_bf16: *anyopaque,
    clip_scale_dev: ?*const anyopaque,
    step_counter_dev: ?*const anyopaque,
    rows: c_int,
    cols: c_int,
    lr: f32,
    momentum_beta: f32,
    wd: f32,
    ns_steps: c_int,
    param_salt: u32,
) c_int;
pub extern "C" fn osai_normuon_plan_cache_clear() void;

// Ultra-Fast 128-bit Vectorized & Fused Ops (osai_fast_ops.h)
pub extern "C" fn osai_swiglu_fwd_fast(stream: ?*anyopaque, gu: *const anyopaque, out: *anyopaque, BT: c_int, FF: c_int, use_softcap: c_int) c_int;
pub extern "C" fn osai_swiglu_bwd_fast(stream: ?*anyopaque, gu: *const anyopaque, dout: *const anyopaque, dgu: *anyopaque, BT: c_int, FF: c_int, use_softcap: c_int) c_int;
pub extern "C" fn osai_add_rmsnorm_fwd_fast(stream: ?*anyopaque, a: *const anyopaque, b: *const anyopaque, w: *const anyopaque, h_out: *anyopaque, y_norm: *anyopaque, rstd: *anyopaque, BT: c_int, D: c_int, eps: f32) c_int;
pub extern "C" fn osai_rmsnorm_fwd_fast(stream: ?*anyopaque, x: *const anyopaque, w: *const anyopaque, y: *anyopaque, rstd: *anyopaque, BT: c_int, D: c_int, eps: f32) c_int;
pub extern "C" fn osai_rmsnorm_bwd_fast(stream: ?*anyopaque, x: *const anyopaque, w: *const anyopaque, rstd: *const anyopaque, dy: *const anyopaque, dx: *anyopaque, dw_f32: *anyopaque, BT: c_int, D: c_int) c_int;
pub extern "C" fn osai_rmsnorm_bwd_add_fast(stream: ?*anyopaque, x: *const anyopaque, w: *const anyopaque, rstd: *const anyopaque, dy: *const anyopaque, dx_add_in_out: *anyopaque, dw_f32: *anyopaque, BT: c_int, D: c_int) c_int;
pub extern "C" fn osai_fused_ce_fwd_bwd_fast(stream: ?*anyopaque, logits_bf16: *anyopaque, targets: *const anyopaque, loss_out_f32: *anyopaque, BT: c_int, V: c_int, softcap: f32) c_int;
pub extern "C" fn osai_add_bf16_fast(stream: ?*anyopaque, a: *const anyopaque, b: *const anyopaque, y: *anyopaque, n: usize) c_int;
pub extern "C" fn osai_stochastic_bf16_adamw_fast(
    stream: ?*anyopaque,
    weight_bf16: *anyopaque,
    grad_bf16: *const anyopaque,
    m_bf16: *anyopaque,
    v_bf16: *anyopaque,
    clip_scale_dev: ?*const anyopaque,
    step_counter_dev: ?*const anyopaque,
    n: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
    param_salt: u32,
) c_int;

// High-MFU 3-GEMM Delayed-Scaling FP8 E4M3 Engine (osai_fp8_fast.h)
pub extern "C" fn osai_fp8_linear_fwd(
    ctx_stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    ws: ?*anyopaque,
    ws_bytes: usize,
    M: c_int,
    N: c_int,
    K: c_int,
    X_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    Y_bf16: *anyopaque,
    scratch_a_fp8: *anyopaque,
    scratch_b_fp8: *anyopaque,
    state_x: ?*anyopaque,
    state_w: ?*anyopaque,
) c_int;
pub extern "C" fn osai_fp8_linear_bwd_dx(
    ctx_stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    ws: ?*anyopaque,
    ws_bytes: usize,
    M: c_int,
    N: c_int,
    K: c_int,
    dY_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    dX_bf16: *anyopaque,
    scratch_dy_fp8: *anyopaque,
    scratch_wt_fp8: *anyopaque,
    state_dy: ?*anyopaque,
    state_w: ?*anyopaque,
) c_int;
pub extern "C" fn osai_fp8_linear_bwd_dw(
    ctx_stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    ws: ?*anyopaque,
    ws_bytes: usize,
    M: c_int,
    N: c_int,
    K: c_int,
    dY_bf16: *const anyopaque,
    X_bf16: *const anyopaque,
    beta: f32,
    dW_bf16: *anyopaque,
    scratch_dyt_fp8: *anyopaque,
    scratch_xt_fp8: *anyopaque,
    state_dy: ?*anyopaque,
    state_x: ?*anyopaque,
) c_int;
pub extern "C" fn osai_fp8_linear_bwd_pair(
    ctx_stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    ws: ?*anyopaque,
    ws_bytes: usize,
    M: c_int,
    N: c_int,
    K: c_int,
    dY_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    X_bf16: *const anyopaque,
    beta: f32,
    dX_bf16: *anyopaque,
    dW_bf16: *anyopaque,
    scratch_dy_fp8: *anyopaque,
    scratch_dyt_fp8: *anyopaque,
    scratch_b_fp8: *anyopaque,
    state_dy: ?*anyopaque,
    state_w: ?*anyopaque,
    state_x: ?*anyopaque,
) c_int;
pub extern "C" fn osai_fp8_set_skip_bootstrap(skip: c_int) void;

// Native Blackwell (sm_120a/sm_100a) & Hopper (sm_90a) FP4 Engine (kernels/cuda/include/osai_fp4.h)
pub const OSAI_FP4_BLOCKFP4: c_int = 0;
pub const OSAI_FP4_MXFP4: c_int = 1;
pub const OSAI_FP4_NVFP4: c_int = 2;

pub const OSAI_FP4_FLAG_NONE: u32 = 0;
pub const OSAI_FP4_FLAG_RHT: u32 = 1 << 0;
pub const OSAI_FP4_FLAG_SR_BWD: u32 = 1 << 1;
pub const OSAI_FP4_FLAG_SR_ALL: u32 = 1 << 2;
pub const OSAI_FP4_FLAG_2D_WEIGHT_SCALE: u32 = 1 << 3;
pub const OSAI_FP4_FLAG_FORCE_EMULATE: u32 = 1 << 4;

pub extern "C" fn osai_fp4_device_supports_native(device_id: c_int) c_int;
pub extern "C" fn osai_fp4_scratch_bytes(max_M: c_int, max_N: c_int, max_K: c_int, format: c_int) usize;
pub extern "C" fn osai_fp4_linear_fwd(
    ctx_stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    ws: ?*anyopaque,
    ws_bytes: usize,
    M: c_int,
    N: c_int,
    K: c_int,
    X_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    Y_bf16: *anyopaque,
    scratch: *anyopaque,
    scratch_bytes: usize,
    format: c_int,
    flags: u32,
    sr_seed: u64,
    step_counter_dev: ?*const anyopaque,
) c_int;
pub extern "C" fn osai_fp4_linear_bwd_dx(
    ctx_stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    ws: ?*anyopaque,
    ws_bytes: usize,
    M: c_int,
    N: c_int,
    K: c_int,
    dY_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    dX_bf16: *anyopaque,
    scratch: *anyopaque,
    scratch_bytes: usize,
    format: c_int,
    flags: u32,
    sr_seed: u64,
    step_counter_dev: ?*const anyopaque,
) c_int;
pub extern "C" fn osai_fp4_linear_bwd_dw(
    ctx_stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    ws: ?*anyopaque,
    ws_bytes: usize,
    M: c_int,
    N: c_int,
    K: c_int,
    dY_bf16: *const anyopaque,
    X_bf16: *const anyopaque,
    beta: f32,
    dW_bf16: *anyopaque,
    scratch: *anyopaque,
    scratch_bytes: usize,
    format: c_int,
    flags: u32,
    sr_seed: u64,
    step_counter_dev: ?*const anyopaque,
) c_int;
pub extern "C" fn osai_fp4_plan_cache_clear() void;

// Chunked Cut-Cross-Entropy + Logit Softcap Engine (kernels/cuda/include/osai_cce.h)
pub extern "C" fn osai_cce_scratch_bytes(BT: c_int, V: c_int, chunk_tokens: c_int) usize;
pub extern "C" fn osai_cce_fwd_bwd(
    ctx_stream: ?*anyopaque,
    lt_handle: ?*anyopaque,
    ws: ?*anyopaque,
    ws_bytes: usize,
    H_bf16: *const anyopaque,
    W_head_bf16: *const anyopaque,
    targets: *const anyopaque,
    loss_out_f32: *anyopaque,
    dH_bf16: ?*anyopaque,
    dW_head_bf16: ?*anyopaque,
    scratch_logits_bf16: *anyopaque,
    scratch_bytes: usize,
    BT: c_int,
    D: c_int,
    V: c_int,
    softcap: f32,
    chunk_tokens: c_int,
) c_int;
pub extern "C" fn osai_cce_plan_cache_clear() void;

// Zero-Host-Sync CUDA-Graph PTX Grouped-GEMM Sparse Top-K MoE Pack (kernels/cuda/include/osai_moe.h)
pub extern "C" fn osai_moe_scratch_bytes(BT: c_int, D: c_int, FF_exp: c_int, E: c_int, top_k: c_int) usize;
pub extern "C" fn osai_moe_router_topk_fwd(
    ctx_stream: ?*anyopaque,
    router_logits_bf16: *const anyopaque,
    expert_bias_f32: ?*const anyopaque,
    topk_idx_i32: *anyopaque,
    topk_weights_f32: *anyopaque,
    expert_counts_i32: *anyopaque,
    expert_offsets_i32: *anyopaque,
    perm_tok_i32: *anyopaque,
    perm_slot_of_tk_i32: *anyopaque,
    BT: c_int,
    E: c_int,
    top_k: c_int,
    route_scale: f32,
    use_sigmoid: c_int,
) c_int;
pub extern "C" fn osai_moe_gather_tokens(
    ctx_stream: ?*anyopaque,
    X_bf16: *const anyopaque,
    perm_tok_i32: *const anyopaque,
    X_perm_bf16: *anyopaque,
    BT: c_int,
    D: c_int,
    top_k: c_int,
) c_int;
pub extern "C" fn osai_moe_scatter_combine_fwd(
    ctx_stream: ?*anyopaque,
    Y_perm_bf16: *const anyopaque,
    topk_weights_f32: *const anyopaque,
    perm_slot_of_tk_i32: *const anyopaque,
    Y_bf16: *anyopaque,
    BT: c_int,
    D: c_int,
    top_k: c_int,
) c_int;
pub extern "C" fn osai_moe_scatter_combine_bwd(
    ctx_stream: ?*anyopaque,
    dY_bf16: *const anyopaque,
    Y_perm_bf16: *const anyopaque,
    topk_weights_f32: *const anyopaque,
    perm_slot_of_tk_i32: *const anyopaque,
    dY_perm_bf16: *anyopaque,
    d_topk_weights_f32: *anyopaque,
    BT: c_int,
    D: c_int,
    top_k: c_int,
) c_int;
pub extern "C" fn osai_moe_router_bwd(
    ctx_stream: ?*anyopaque,
    router_logits_bf16: *const anyopaque,
    topk_idx_i32: *const anyopaque,
    topk_weights_f32: *const anyopaque,
    d_topk_weights_f32: *const anyopaque,
    d_router_logits_bf16: *anyopaque,
    BT: c_int,
    E: c_int,
    top_k: c_int,
    route_scale: f32,
    use_sigmoid: c_int,
) c_int;
pub extern "C" fn osai_moe_gather_bwd(
    ctx_stream: ?*anyopaque,
    dX_perm_bf16: *const anyopaque,
    perm_slot_of_tk_i32: *const anyopaque,
    dX_bf16: *anyopaque,
    BT: c_int,
    D: c_int,
    top_k: c_int,
) c_int;
pub extern "C" fn osai_moe_grouped_gemm_fwd(
    ctx_stream: ?*anyopaque,
    X_perm_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    expert_offsets_i32: *const anyopaque,
    Y_perm_bf16: *anyopaque,
    E: c_int,
    total_tokens: c_int,
    N: c_int,
    K: c_int,
) c_int;
pub extern "C" fn osai_moe_grouped_gemm_bwd_dx(
    ctx_stream: ?*anyopaque,
    dY_perm_bf16: *const anyopaque,
    W_bf16: *const anyopaque,
    expert_offsets_i32: *const anyopaque,
    dX_perm_bf16: *anyopaque,
    E: c_int,
    total_tokens: c_int,
    N: c_int,
    K: c_int,
) c_int;
pub extern "C" fn osai_moe_grouped_gemm_bwd_dw(
    ctx_stream: ?*anyopaque,
    dY_perm_bf16: *const anyopaque,
    X_perm_bf16: *const anyopaque,
    expert_offsets_i32: *const anyopaque,
    dW_bf16: *anyopaque,
    E: c_int,
    total_tokens: c_int,
    N: c_int,
    K: c_int,
    beta: f32,
) c_int;

pub inline fn check(rc: c_int) !void {
    if (rc != 0) return error.CudaKernelFailed;
}
