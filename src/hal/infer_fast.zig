//! Direct Zero-Overhead C-ABI Bindings from Zig to Native CUDA Track 2
//! Fast Inference Kernels (`osai_infer_fast.h`).

const std = @import("std");

pub extern fn osai_kv_cache_append_rope_fp8(
    stream: ?*anyopaque,
    qkv_bf16: *const anyopaque,
    Q_out_bf16: *anyopaque,
    K_cache_fp8: *anyopaque,
    K_scales_f32: *f32,
    V_cache_fp8: *anyopaque,
    V_scales_f32: *f32,
    pos_dev: ?*const i32,
    pos_scalar: c_int,
    B: c_int,
    S_new: c_int,
    H: c_int,
    Hkv: c_int,
    Dh: c_int,
    max_seq: c_int,
    rope_theta: f32,
    q_layout_bthd: c_int,
) callconv(.C) c_int;

pub extern fn osai_kv_cache_quant_append_fp8(
    stream: ?*anyopaque,
    K_in_bf16: *const anyopaque,
    V_in_bf16: *const anyopaque,
    K_cache_fp8: *anyopaque,
    K_scales_f32: *f32,
    V_cache_fp8: *anyopaque,
    V_scales_f32: *f32,
    pos_dev: ?*const i32,
    pos_scalar: c_int,
    B: c_int,
    S_new: c_int,
    Hkv: c_int,
    Dh: c_int,
    max_seq: c_int,
) callconv(.C) c_int;

pub extern fn osai_flash_decode_fp8_scratch_bytes(
    B: c_int,
    H: c_int,
    Dh: c_int,
    num_splits: c_int,
) callconv(.C) usize;

pub extern fn osai_flash_decode_gqa_fp8(
    stream: ?*anyopaque,
    Q_bf16: *const anyopaque,
    K_cache_fp8: *const anyopaque,
    K_scales_f32: *const f32,
    V_cache_fp8: *const anyopaque,
    V_scales_f32: *const f32,
    kv_lens_dev: ?*const i32,
    kv_len_scalar: c_int,
    O_bf16: *anyopaque,
    scratch_f32: ?*f32,
    scratch_bytes: usize,
    B: c_int,
    H: c_int,
    Hkv: c_int,
    Dh: c_int,
    max_seq: c_int,
    window_size: c_int,
    num_splits: c_int,
) callconv(.C) c_int;

pub extern fn osai_quant_weight_fp8_rowwise(
    stream: ?*anyopaque,
    W_bf16: *const anyopaque,
    W_fp8: *anyopaque,
    W_scales_f32: *f32,
    N: c_int,
    K: c_int,
) callconv(.C) c_int;

pub extern fn osai_gemv_w8a16_fp8(
    stream: ?*anyopaque,
    X_bf16: *const anyopaque,
    W_fp8: *const anyopaque,
    W_scales_f32: *const f32,
    Y_bf16: *anyopaque,
    M: c_int,
    N: c_int,
    K: c_int,
) callconv(.C) c_int;

pub extern fn osai_spec_verify_reject(
    stream: ?*anyopaque,
    draft_toks_u32: ?*const u32,
    draft_probs_f32: ?*const f32,
    target_logits_bf16: *const anyopaque,
    out_accepted_u32: *u32,
    out_n_accepted_i32: *i32,
    B: c_int,
    K_draft: c_int,
    V: c_int,
    softcap: f32,
    temperature: f32,
    rng_seed: u64,
    step_idx: u32,
) callconv(.C) c_int;

pub inline fn check(rc: c_int) !void {
    if (rc != 0) return error.CudaKernelFailed;
}

inline fn alignUp64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

inline fn alignUp256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

/// Pure-Zig mirror of `osai_flash_decode_fp8_scratch_bytes` for compile-time/CPU validation.
pub fn expectedDecodeFp8ScratchBytes(B: usize, H: usize, Dh: usize, num_splits: usize) usize {
    if (B == 0 or H == 0 or (Dh != 64 and Dh != 128)) return 0;
    const splits = if (num_splits == 0) 1 else num_splits;
    const bhs = B * H * splits;
    const o_floats = alignUp64(bhs * Dh);
    const ml_floats = alignUp64(bhs);
    return alignUp256((o_floats + 2 * ml_floats) * @sizeOf(f32));
}

test "osai_infer_fast C-ABI binding signatures and pure helpers" {
    const KvAppendRopeFp8Fn = fn (
        ?*anyopaque,
        *const anyopaque,
        *anyopaque,
        *anyopaque,
        *f32,
        *anyopaque,
        *f32,
        ?*const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
    ) callconv(.C) c_int;
    const KvQuantAppendFp8Fn = fn (
        ?*anyopaque,
        *const anyopaque,
        *const anyopaque,
        *anyopaque,
        *f32,
        *anyopaque,
        *f32,
        ?*const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const FlashScratchFp8Fn = fn (c_int, c_int, c_int, c_int) callconv(.C) usize;
    const FlashDecodeFp8Fn = fn (
        ?*anyopaque,
        *const anyopaque,
        *const anyopaque,
        *const f32,
        *const anyopaque,
        *const f32,
        ?*const i32,
        c_int,
        *anyopaque,
        ?*f32,
        usize,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const QuantWeightFp8Fn = fn (
        ?*anyopaque,
        *const anyopaque,
        *anyopaque,
        *f32,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const GemvW8A16Fp8Fn = fn (
        ?*anyopaque,
        *const anyopaque,
        *const anyopaque,
        *const f32,
        *anyopaque,
        c_int,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const SpecVerifyRejectFn = fn (
        ?*anyopaque,
        ?*const u32,
        ?*const f32,
        *const anyopaque,
        *u32,
        *i32,
        c_int,
        c_int,
        c_int,
        f32,
        f32,
        u64,
        u32,
    ) callconv(.C) c_int;

    try std.testing.expect(@TypeOf(osai_kv_cache_append_rope_fp8) == KvAppendRopeFp8Fn);
    try std.testing.expect(@TypeOf(osai_kv_cache_quant_append_fp8) == KvQuantAppendFp8Fn);
    try std.testing.expect(@TypeOf(osai_flash_decode_fp8_scratch_bytes) == FlashScratchFp8Fn);
    try std.testing.expect(@TypeOf(osai_flash_decode_gqa_fp8) == FlashDecodeFp8Fn);
    try std.testing.expect(@TypeOf(osai_quant_weight_fp8_rowwise) == QuantWeightFp8Fn);
    try std.testing.expect(@TypeOf(osai_gemv_w8a16_fp8) == GemvW8A16Fp8Fn);
    try std.testing.expect(@TypeOf(osai_spec_verify_reject) == SpecVerifyRejectFn);

    try std.testing.expectEqual(@as(usize, 0), expectedDecodeFp8ScratchBytes(0, 32, 128, 8));
    try std.testing.expectEqual(@as(usize, 0), expectedDecodeFp8ScratchBytes(1, 0, 128, 8));
    try std.testing.expectEqual(@as(usize, 0), expectedDecodeFp8ScratchBytes(1, 32, 96, 8));
    const sb1 = expectedDecodeFp8ScratchBytes(1, 32, 128, 0);
    const sb16 = expectedDecodeFp8ScratchBytes(1, 32, 128, 16);
    try std.testing.expectEqual(sb1, expectedDecodeFp8ScratchBytes(1, 32, 128, 1));
    try std.testing.expectEqual(@as(usize, 0), sb16 % 256);
    try std.testing.expect(sb16 >= 1 * 32 * 16 * (128 + 2) * @sizeOf(f32));
}
