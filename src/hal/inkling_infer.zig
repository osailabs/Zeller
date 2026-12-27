//! Direct Zero-Overhead C-ABI Bindings from Zig to Native CUDA Inkling-2
//! Decode Inference Kernels (`osai_inkling_infer.h`).

const std = @import("std");

pub extern fn osai_inkling_sconv_static_step(
    ctx_stream: ?*anyopaque,
    x_bf16: *const anyopaque,
    w_f32: *const anyopaque,
    hist_bf16: *anyopaque,
    y_bf16: *anyopaque,
    B: c_int,
    C: c_int,
) callconv(.C) c_int;

pub extern fn osai_inkling_sconv_static_prefill_hist(
    ctx_stream: ?*anyopaque,
    x_bf16: ?*const anyopaque,
    hist_bf16: *anyopaque,
    B: c_int,
    T: c_int,
    C: c_int,
) callconv(.C) c_int;

pub extern fn osai_inkling_sconv_dyn_step(
    ctx_stream: ?*anyopaque,
    x_bf16: *const anyopaque,
    static_w_bf16: *const anyopaque,
    dw_dyn_bf16: *const anyopaque,
    hist_bf16: *anyopaque,
    y_bf16: *anyopaque,
    B: c_int,
    Hkv: c_int,
    Dh: c_int,
) callconv(.C) c_int;

pub extern fn osai_inkling_l2clip_decode_step(
    ctx_stream: ?*anyopaque,
    x_bf16: *const anyopaque,
    scale_bf16: ?*const anyopaque,
    y_bf16: *anyopaque,
    pos_dev: ?*const i32,
    pos_scalar: c_int,
    B: c_int,
    H: c_int,
    Dh: c_int,
    clip_thr: f32,
    use_log_tau: c_int,
    log_alpha: f32,
    n_floor: f32,
) callconv(.C) c_int;

pub extern fn osai_inkling_kv_append_step(
    ctx_stream: ?*anyopaque,
    K_in_bf16: *const anyopaque,
    V_in_bf16: *const anyopaque,
    K_cache_bf16: *anyopaque,
    V_cache_bf16: *anyopaque,
    pos_dev: ?*const i32,
    pos_scalar: c_int,
    B: c_int,
    S_new: c_int,
    Hkv: c_int,
    Dh: c_int,
    max_seq: c_int,
) callconv(.C) c_int;

pub extern fn osai_inkling_rpb_decode_scratch_bytes(
    B: c_int,
    H: c_int,
    Dh: c_int,
    num_splits: c_int,
) callconv(.C) usize;

pub extern fn osai_inkling_rpb_decode_gqa(
    ctx_stream: ?*anyopaque,
    Q_bf16: *const anyopaque,
    K_cache_bf16: *const anyopaque,
    V_cache_bf16: *const anyopaque,
    R_bf16: *const anyopaque,
    rel_proj_bf16: *const anyopaque,
    sink_bf16: *const anyopaque,
    kv_lens_dev: ?*const i32,
    kv_len_scalar: c_int,
    O_bf16: *anyopaque,
    scratch_f32: ?*f32,
    scratch_bytes: usize,
    B: c_int,
    H: c_int,
    Hkv: c_int,
    Dh: c_int,
    d_rel: c_int,
    rel_extent: c_int,
    max_seq: c_int,
    window_size: c_int,
    num_splits: c_int,
) callconv(.C) c_int;

pub extern fn osai_inkling_engram_step(
    ctx_stream: ?*anyopaque,
    tok_ids_u32: *const u32,
    prev2_ids_u32: *u32,
    tab_bi_bf16: *const anyopaque,
    tab_tri_bf16: *const anyopaque,
    tab_skip_bf16: *const anyopaque,
    out_bf16: *anyopaque,
    B: c_int,
    n_buckets: c_int,
    d_head: c_int,
    site_idx: c_int,
) callconv(.C) c_int;

pub extern fn osai_inkling_engram_prefill_hist(
    ctx_stream: ?*anyopaque,
    prompt_ids_u32: ?*const u32,
    prev2_ids_u32: *u32,
    B: c_int,
    T: c_int,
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

/// Pure-Zig mirror of `osai_inkling_rpb_decode_scratch_bytes` with overflow checks.
pub fn expectedRpbDecodeScratchBytes(B: usize, H: usize, Dh: usize, num_splits: usize) usize {
    if (B == 0 or H == 0 or (Dh != 64 and Dh != 128)) return 0;
    const splits = if (num_splits == 0) 1 else num_splits;
    const bh = std.math.mul(usize, B, H) catch return 0;
    const bhs = std.math.mul(usize, bh, splits) catch return 0;
    const o_raw = std.math.mul(usize, bhs, Dh) catch return 0;
    const o_plus = std.math.add(usize, o_raw, 63) catch return 0;
    const ml_plus = std.math.add(usize, bhs, 63) catch return 0;
    const o_floats = o_plus & ~@as(usize, 63);
    const ml_floats = ml_plus & ~@as(usize, 63);
    const ml2 = std.math.mul(usize, ml_floats, 2) catch return 0;
    const total_floats = std.math.add(usize, o_floats, ml2) catch return 0;
    const total_bytes = std.math.mul(usize, total_floats, @sizeOf(f32)) catch return 0;
    const bytes_plus = std.math.add(usize, total_bytes, 255) catch return 0;
    return alignUp256(bytes_plus - 255);
}

test "osai_inkling_infer C-ABI binding signatures and pure helpers" {
    const SconvStaticStepFn = fn (
        ?*anyopaque,
        *const anyopaque,
        *const anyopaque,
        *anyopaque,
        *anyopaque,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const SconvStaticPrefillHistFn = fn (
        ?*anyopaque,
        ?*const anyopaque,
        *anyopaque,
        c_int,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const SconvDynStepFn = fn (
        ?*anyopaque,
        *const anyopaque,
        *const anyopaque,
        *const anyopaque,
        *anyopaque,
        *anyopaque,
        c_int,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const L2ClipDecodeStepFn = fn (
        ?*anyopaque,
        *const anyopaque,
        ?*const anyopaque,
        *anyopaque,
        ?*const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        f32,
        c_int,
        f32,
        f32,
    ) callconv(.C) c_int;
    const KvAppendStepFn = fn (
        ?*anyopaque,
        *const anyopaque,
        *const anyopaque,
        *anyopaque,
        *anyopaque,
        ?*const i32,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const RpbScratchBytesFn = fn (c_int, c_int, c_int, c_int) callconv(.C) usize;
    const RpbDecodeGqaFn = fn (
        ?*anyopaque,
        *const anyopaque,
        *const anyopaque,
        *const anyopaque,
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
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const EngramStepFn = fn (
        ?*anyopaque,
        *const u32,
        *u32,
        *const anyopaque,
        *const anyopaque,
        *const anyopaque,
        *anyopaque,
        c_int,
        c_int,
        c_int,
        c_int,
    ) callconv(.C) c_int;
    const EngramPrefillHistFn = fn (
        ?*anyopaque,
        ?*const u32,
        *u32,
        c_int,
        c_int,
    ) callconv(.C) c_int;

    try std.testing.expect(@TypeOf(osai_inkling_sconv_static_step) == SconvStaticStepFn);
    try std.testing.expect(@TypeOf(osai_inkling_sconv_static_prefill_hist) == SconvStaticPrefillHistFn);
    try std.testing.expect(@TypeOf(osai_inkling_sconv_dyn_step) == SconvDynStepFn);
    try std.testing.expect(@TypeOf(osai_inkling_l2clip_decode_step) == L2ClipDecodeStepFn);
    try std.testing.expect(@TypeOf(osai_inkling_kv_append_step) == KvAppendStepFn);
    try std.testing.expect(@TypeOf(osai_inkling_rpb_decode_scratch_bytes) == RpbScratchBytesFn);
    try std.testing.expect(@TypeOf(osai_inkling_rpb_decode_gqa) == RpbDecodeGqaFn);
    try std.testing.expect(@TypeOf(osai_inkling_engram_step) == EngramStepFn);
    try std.testing.expect(@TypeOf(osai_inkling_engram_prefill_hist) == EngramPrefillHistFn);

    try std.testing.expectEqual(@as(usize, 0), expectedRpbDecodeScratchBytes(0, 24, 128, 8));
    try std.testing.expectEqual(@as(usize, 0), expectedRpbDecodeScratchBytes(1, 0, 128, 8));
    try std.testing.expectEqual(@as(usize, 0), expectedRpbDecodeScratchBytes(1, 24, 96, 8));
    try std.testing.expectEqual(@as(usize, 0), expectedRpbDecodeScratchBytes(std.math.maxInt(usize), 24, 128, 8));

    const sb1 = expectedRpbDecodeScratchBytes(1, 24, 128, 16);
    try std.testing.expectEqual(@as(usize, 0), sb1 % 256);
    try std.testing.expectEqual(
        alignUp256((alignUp64(1 * 24 * 16 * 128) + 2 * alignUp64(1 * 24 * 16)) * @sizeOf(f32)),
        sb1,
    );
    try std.testing.expectEqual(
        expectedRpbDecodeScratchBytes(1, 24, 128, 1),
        expectedRpbDecodeScratchBytes(1, 24, 128, 0),
    );
}
