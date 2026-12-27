//! Direct Zero-Overhead C-ABI Bindings from Zig to Native CUDA Inference Kernels (`osai_infer.h`).

const std = @import("std");

pub const MAX_TOP_K: usize = 64;

pub extern fn osai_kv_cache_append_rope(
    stream: ?*anyopaque,
    qkv_bf16: *const anyopaque,
    Q_out_bf16: *anyopaque,
    K_cache_bf16: *anyopaque,
    V_cache_bf16: *anyopaque,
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

pub extern fn osai_flash_decode_scratch_bytes(
    B: c_int,
    H: c_int,
    Dh: c_int,
    num_splits: c_int,
) callconv(.C) usize;

pub extern fn osai_flash_decode_gqa(
    stream: ?*anyopaque,
    Q_bf16: *const anyopaque,
    K_cache_bf16: *const anyopaque,
    V_cache_bf16: *const anyopaque,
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

pub extern fn osai_sample_scratch_bytes(
    B: c_int,
    V: c_int,
    top_k: c_int,
) callconv(.C) usize;

pub extern fn osai_sample_top_p_k(
    stream: ?*anyopaque,
    logits_bf16: *const anyopaque,
    out_tok_u32: *u32,
    out_logp_f32: ?*f32,
    B: c_int,
    V: c_int,
    softcap: f32,
    temperature: f32,
    top_k: c_int,
    top_p: f32,
    rng_seed: u64,
    step_idx: u32,
) callconv(.C) c_int;

pub extern fn osai_infer_advance_pos(
    stream: ?*anyopaque,
    pos_dev: ?*i32,
    kv_len_dev: ?*i32,
    B: c_int,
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

/// Pure-Zig mirror of `osai_flash_decode_scratch_bytes` for compile-time/CPU validation.
pub fn expectedDecodeScratchBytes(B: usize, H: usize, Dh: usize, num_splits: usize) usize {
    if (B == 0 or H == 0 or (Dh != 64 and Dh != 128)) return 0;
    const splits = if (num_splits == 0) 1 else num_splits;
    const bhs = B * H * splits;
    const o_floats = alignUp64(bhs * Dh);
    const ml_floats = alignUp64(bhs);
    return alignUp256((o_floats + 2 * ml_floats) * @sizeOf(f32));
}

/// Pure-Zig mirror of `osai_sample_top_p_k`'s top-K clamping rule.
pub fn clampTopK(top_k: i32, vocab_size: usize) usize {
    const raw: usize = if (top_k <= 0 or top_k > @as(i32, @intCast(MAX_TOP_K)))
        MAX_TOP_K
    else
        @intCast(top_k);
    return @min(raw, vocab_size);
}

/// Heuristic Split-K partition count targeting full SM saturation across 48-132 SMs.
pub fn recommendedSplits(B: usize, Hkv: usize, max_seq: usize) usize {
    const base_ctas = @max(@as(usize, 1), B * Hkv);
    const target_ctas: usize = 128;
    const want = (target_ctas + base_ctas - 1) / base_ctas;
    const seq_cap = @max(@as(usize, 1), max_seq / 64);
    return @max(@as(usize, 1), @min(@as(usize, 32), @min(want, seq_cap)));
}

test "osai_infer C-ABI binding signatures and pure helpers" {
    const KvAppendFn = fn (
        ?*anyopaque,
        *const anyopaque,
        *anyopaque,
        *anyopaque,
        *anyopaque,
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
    const FlashScratchFn = fn (c_int, c_int, c_int, c_int) callconv(.C) usize;
    const FlashDecodeFn = fn (
        ?*anyopaque,
        *const anyopaque,
        *const anyopaque,
        *const anyopaque,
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
    const SampleScratchFn = fn (c_int, c_int, c_int) callconv(.C) usize;
    const SampleFn = fn (
        ?*anyopaque,
        *const anyopaque,
        *u32,
        ?*f32,
        c_int,
        c_int,
        f32,
        f32,
        c_int,
        f32,
        u64,
        u32,
    ) callconv(.C) c_int;
    const AdvancePosFn = fn (?*anyopaque, ?*i32, ?*i32, c_int) callconv(.C) c_int;

    try std.testing.expect(@TypeOf(osai_kv_cache_append_rope) == KvAppendFn);
    try std.testing.expect(@TypeOf(osai_flash_decode_scratch_bytes) == FlashScratchFn);
    try std.testing.expect(@TypeOf(osai_flash_decode_gqa) == FlashDecodeFn);
    try std.testing.expect(@TypeOf(osai_sample_scratch_bytes) == SampleScratchFn);
    try std.testing.expect(@TypeOf(osai_sample_top_p_k) == SampleFn);
    try std.testing.expect(@TypeOf(osai_infer_advance_pos) == AdvancePosFn);

    try std.testing.expectEqual(@as(usize, 0), expectedDecodeScratchBytes(1, 24, 96, 8));
    const sb = expectedDecodeScratchBytes(1, 24, 128, 16);
    try std.testing.expectEqual(@as(usize, 0), sb % 256);
    try std.testing.expect(sb >= 1 * 24 * 16 * (128 + 2) * @sizeOf(f32));

    try std.testing.expectEqual(@as(usize, 64), clampTopK(0, 200058));
    try std.testing.expectEqual(@as(usize, 64), clampTopK(128, 200058));
    try std.testing.expectEqual(@as(usize, 16), clampTopK(16, 200058));
    try std.testing.expectEqual(@as(usize, 10), clampTopK(64, 10));

    try std.testing.expectEqual(@as(usize, 16), recommendedSplits(1, 8, 2048));
    try std.testing.expectEqual(@as(usize, 2), recommendedSplits(8, 8, 2048));
    try std.testing.expectEqual(@as(usize, 1), recommendedSplits(32, 8, 2048));
}
