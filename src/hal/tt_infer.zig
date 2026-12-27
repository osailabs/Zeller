//! Direct Zero-Python C-ABI Bindings from Zig to Native Tenstorrent Blackhole (p150a)
//! KV-Cache Autoregressive Inference Engine (`libosai_tt_infer.so`, `kernels/tt/include/osai_tt_infer.h`).

const std = @import("std");

pub const OsaiTtInferCtx = opaque {};
pub const OsaiTtInferTensor = opaque {};
pub const OsaiTtInferPosTensor = opaque {};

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
    int32 = 4,
    uint32 = 5,

    pub fn parseWeight(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "bfp8") or std.mem.eql(u8, s, "bfp8_b")) return .bfp8_b;
        if (std.mem.eql(u8, s, "bfp4") or std.mem.eql(u8, s, "bfp4_b")) return .bfp4_b;
        return error.InvalidWeightDType;
    }

    pub fn parseKv(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "bfp8") or std.mem.eql(u8, s, "bfp8_b")) return .bfp8_b;
        return error.InvalidKvDType;
    }

    pub fn asStr(self: DType) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .bfp8_b => "bfp8",
            .bfp4_b => "bfp4",
            .f32 => "f32",
            .int32 => "int32",
            .uint32 => "uint32",
        };
    }

    /// Physical tile bytes per 1024-element (32x32) tile on Tenstorrent Tensix/GDDR6.
    pub fn bytesPerTile(self: DType) usize {
        return switch (self) {
            .bf16 => 2048,
            .bfp8_b => 1088, // 1024 mantissa + 64 shared exponents
            .bfp4_b => 576, // 512 mantissa + 64 shared exponents
            .f32, .int32, .uint32 => 4096,
        };
    }

    /// Effective bytes per scalar element including block-floating shared exponents.
    pub fn bytesPerElem(self: DType) f64 {
        return @as(f64, @floatFromInt(self.bytesPerTile())) / 1024.0;
    }

    pub fn defaultFidelity(self: DType) MathFidelity {
        return switch (self) {
            .bf16 => .hifi4,
            .bfp8_b => .hifi2,
            .bfp4_b => .lofi,
            else => .hifi4,
        };
    }
};

pub const MathFidelity = enum(c_int) {
    lofi = 0,
    hifi2 = 1,
    hifi3 = 2,
    hifi4 = 3,
};

pub const default_l1_small_bytes: usize = 64 * 1024;
pub const default_trace_region_bytes: usize = 64 * 1024 * 1024;

// Lifecycle & Device Info
pub extern "C" fn osai_tt_infer_init(device_id: c_int, trace_region_bytes: usize) ?*OsaiTtInferCtx;
pub extern "C" fn osai_tt_infer_destroy(ctx: *OsaiTtInferCtx) void;
pub extern "C" fn osai_tt_infer_sync(ctx: *OsaiTtInferCtx) c_int;
pub extern "C" fn osai_tt_infer_device_info(
    ctx: *OsaiTtInferCtx,
    name_buf: [*]u8,
    name_cap: usize,
    grid_x: *c_int,
    grid_y: *c_int,
    dram_gb: *f64,
    num_dram_channels: *c_int,
) c_int;
pub extern "C" fn osai_tt_infer_ai_clock_mhz(ctx: *OsaiTtInferCtx, out_mhz: *c_int) c_int;
pub extern "C" fn osai_tt_infer_set_dram_workers(ctx: *OsaiTtInferCtx, num_workers_per_bank: c_int) c_int;
pub extern "C" fn osai_tt_infer_set_dram_multicore_pipeline(ctx: *OsaiTtInferCtx, enable: c_int) c_int;
pub extern "C" fn osai_tt_infer_last_error() [*:0]const u8;

// Tensor & Weight Allocation / Upload / Download
pub extern "C" fn osai_tt_infer_upload_weight(
    ctx: *OsaiTtInferCtx,
    f32_data: [*]const f32,
    rows: u32,
    cols: u32,
    dtype: c_int,
    dram_sharded: c_int,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_upload_weight_bf16(
    ctx: *OsaiTtInferCtx,
    bf16_data: [*]const u16,
    rows: u32,
    cols: u32,
    dtype: c_int,
    dram_sharded: c_int,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_upload_embed_f32(
    ctx: *OsaiTtInferCtx,
    f32_data: [*]const f32,
    vocab: u32,
    d_model: u32,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_upload_embed_bf16(
    ctx: *OsaiTtInferCtx,
    bf16_data: [*]const u16,
    vocab: u32,
    d_model: u32,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_tensor_create_empty(
    ctx: *OsaiTtInferCtx,
    shape: [*]const u32,
    rank: u32,
    dtype: c_int,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_tensor_create_from_f32(
    ctx: *OsaiTtInferCtx,
    f32_data: [*]const f32,
    shape: [*]const u32,
    rank: u32,
    dtype: c_int,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_tensor_create_from_bf16(
    ctx: *OsaiTtInferCtx,
    bf16_data: [*]const u16,
    shape: [*]const u32,
    rank: u32,
    dtype: c_int,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_tensor_create_u32_rm(
    ctx: *OsaiTtInferCtx,
    data: [*]const u32,
    rows: u32,
    cols: u32,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_tensor_set_u32_rm(
    ctx: *OsaiTtInferCtx,
    tensor: *OsaiTtInferTensor,
    data: [*]const u32,
    num_elems: usize,
) c_int;
pub extern "C" fn osai_tt_infer_tensor_download_f32(
    ctx: *OsaiTtInferCtx,
    tensor: *const OsaiTtInferTensor,
    out_f32: [*]f32,
    num_elems: usize,
) c_int;
pub extern "C" fn osai_tt_infer_tensor_download_bf16(
    ctx: *OsaiTtInferCtx,
    tensor: *const OsaiTtInferTensor,
    out_bf16: [*]u16,
    num_elems: usize,
) c_int;
pub extern "C" fn osai_tt_infer_tensor_download_u32(
    ctx: *OsaiTtInferCtx,
    tensor: *const OsaiTtInferTensor,
    out_u32: [*]u32,
    num_elems: usize,
) c_int;
pub extern "C" fn osai_tt_infer_tensor_shape(
    tensor: *const OsaiTtInferTensor,
    out_shape: ?[*]u32,
    max_rank: u32,
    out_rank: ?*u32,
) c_int;
pub extern "C" fn osai_tt_infer_tensor_dtype(tensor: *const OsaiTtInferTensor) c_int;
pub extern "C" fn osai_tt_infer_tensor_is_dram_sharded(tensor: *const OsaiTtInferTensor) c_int;
pub extern "C" fn osai_tt_infer_tensor_num_bytes(tensor: *const OsaiTtInferTensor) u64;
pub extern "C" fn osai_tt_infer_tensor_destroy(tensor: *OsaiTtInferTensor) void;

// Persistent Position Tensor
pub extern "C" fn osai_tt_infer_pos_create(
    ctx: *OsaiTtInferCtx,
    batch_size: u32,
    init_pos: u32,
) ?*OsaiTtInferPosTensor;
pub extern "C" fn osai_tt_infer_set_pos_u32(
    ctx: *OsaiTtInferCtx,
    pos_tensor: *OsaiTtInferPosTensor,
    pos_val: u32,
) c_int;
pub extern "C" fn osai_tt_infer_pos_destroy(pos_tensor: *OsaiTtInferPosTensor) void;

// KV Cache & RoPE
pub extern "C" fn osai_tt_infer_kv_cache_alloc(
    ctx: *OsaiTtInferCtx,
    max_batch_tile: u32,
    n_kv_heads: u32,
    max_seq: u32,
    head_dim: u32,
    dtype: c_int,
) ?*OsaiTtInferTensor;
pub extern "C" fn osai_tt_infer_kv_cache_zero(ctx: *OsaiTtInferCtx, cache: *OsaiTtInferTensor) c_int;
pub extern "C" fn osai_tt_infer_rope_prepare(
    ctx: *OsaiTtInferCtx,
    max_seq: u32,
    head_dim: u32,
    rope_theta: f32,
) c_int;

// Prefill & Decode Attention
pub extern "C" fn osai_tt_infer_prefill_attn(
    ctx: *OsaiTtInferCtx,
    q: *const OsaiTtInferTensor,
    k: *const OsaiTtInferTensor,
    v: *const OsaiTtInferTensor,
    k_cache: *OsaiTtInferTensor,
    v_cache: *OsaiTtInferTensor,
    o_out: *OsaiTtInferTensor,
    n_heads: u32,
    n_kv_heads: u32,
    seq_len: u32,
    head_dim: u32,
    rope_theta: f32,
) c_int;
pub extern "C" fn osai_tt_infer_decode_attn(
    ctx: *OsaiTtInferCtx,
    q_step: *const OsaiTtInferTensor,
    k_step: *const OsaiTtInferTensor,
    v_step: *const OsaiTtInferTensor,
    k_cache: *OsaiTtInferTensor,
    v_cache: *OsaiTtInferTensor,
    o_out: *OsaiTtInferTensor,
    pos_tensor: ?*const OsaiTtInferPosTensor,
    pos_scalar: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_theta: f32,
) c_int;

// Core Transformer Ops
pub extern "C" fn osai_tt_infer_linear(
    ctx: *OsaiTtInferCtx,
    x: *const OsaiTtInferTensor,
    w_transposed: *const OsaiTtInferTensor,
    out: *OsaiTtInferTensor,
    math_fidelity: c_int,
) c_int;
pub extern "C" fn osai_tt_infer_rmsnorm(
    ctx: *OsaiTtInferCtx,
    x: *const OsaiTtInferTensor,
    w: *const OsaiTtInferTensor,
    out: *OsaiTtInferTensor,
    eps: f32,
) c_int;
pub extern "C" fn osai_tt_infer_add_inplace(
    ctx: *OsaiTtInferCtx,
    dst: *OsaiTtInferTensor,
    src: *const OsaiTtInferTensor,
) c_int;
pub extern "C" fn osai_tt_infer_add(
    ctx: *OsaiTtInferCtx,
    a: *const OsaiTtInferTensor,
    b: *const OsaiTtInferTensor,
    out: *OsaiTtInferTensor,
) c_int;
pub extern "C" fn osai_tt_infer_swiglu(
    ctx: *OsaiTtInferCtx,
    gate: *const OsaiTtInferTensor,
    up: *const OsaiTtInferTensor,
    out: *OsaiTtInferTensor,
    use_softcap: c_int,
) c_int;
pub extern "C" fn osai_tt_infer_softcap(
    ctx: *OsaiTtInferCtx,
    x: *const OsaiTtInferTensor,
    out: *OsaiTtInferTensor,
    cap: f32,
) c_int;
pub extern "C" fn osai_tt_infer_embed_lookup(
    ctx: *OsaiTtInferCtx,
    embed_rm: *const OsaiTtInferTensor,
    token_ids_rm: *const OsaiTtInferTensor,
    out: *OsaiTtInferTensor,
) c_int;
pub extern "C" fn osai_tt_infer_slice_last_row(
    ctx: *OsaiTtInferCtx,
    x: *const OsaiTtInferTensor,
    seq_len: u32,
    dim: u32,
    out: *OsaiTtInferTensor,
) c_int;
pub extern "C" fn osai_tt_infer_argmax_u32(
    ctx: *OsaiTtInferCtx,
    logits: *const OsaiTtInferTensor,
    out_tok_rm: ?*OsaiTtInferTensor,
    out_host_u32: ?*u32,
) c_int;

// Metal Trace Capture & Replay
pub extern "C" fn osai_tt_infer_trace_begin(ctx: *OsaiTtInferCtx, out_trace_id: *u32) c_int;
pub extern "C" fn osai_tt_infer_trace_end(ctx: *OsaiTtInferCtx, trace_id: u32) c_int;
pub extern "C" fn osai_tt_infer_trace_replay(ctx: *OsaiTtInferCtx, trace_id: u32, blocking: c_int) c_int;
pub extern "C" fn osai_tt_infer_trace_release(ctx: *OsaiTtInferCtx, trace_id: u32) c_int;

// Dispatch Diagnostics
pub extern "C" fn osai_tt_infer_reset_stats(ctx: *OsaiTtInferCtx) void;
pub extern "C" fn osai_tt_infer_get_stats(
    ctx: *const OsaiTtInferCtx,
    out_dram_sharded_calls: ?*u64,
    out_interleaved_calls: ?*u64,
) void;

pub const Error = error{
    TtInferInvalidArg,
    TtInferDeviceError,
    TtInferRuntimeError,
    TtInferOutOfMemory,
    TtInferUnsupported,
    TtInferTraceError,
    TtInferKernelFailed,
};

pub inline fn check(rc: c_int) Error!void {
    if (rc == 0) return;
    return switch (@as(Status, @enumFromInt(rc))) {
        .ok => {},
        .invalid_arg => error.TtInferInvalidArg,
        .device => error.TtInferDeviceError,
        .runtime => error.TtInferRuntimeError,
        .oom => error.TtInferOutOfMemory,
        .unsupported => error.TtInferUnsupported,
        .trace => error.TtInferTraceError,
        else => error.TtInferKernelFailed,
    };
}

/// Pure-Zig helper: align sequence length up to Tenstorrent 32-row tile boundary.
pub inline fn padToTile(n: usize) usize {
    return ((n + 31) / 32) * 32;
}

/// Pure-Zig helper: estimate physical DRAM bytes per decode step (active weights + KV cache reads).
pub fn estimateDecodeBytesPerStep(
    active_matmul_params: u64,
    norm_and_embed_params: u64,
    weight_dtype: DType,
    kv_dtype: DType,
    effective_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    avg_kv_len: f64,
) f64 {
    const w_bytes = @as(f64, @floatFromInt(active_matmul_params)) * weight_dtype.bytesPerElem();
    const misc_bytes = @as(f64, @floatFromInt(norm_and_embed_params)) * DType.bf16.bytesPerElem();
    const kv_bytes = 2.0 *
        @as(f64, @floatFromInt(effective_layers)) *
        @as(f64, @floatFromInt(n_kv_heads)) *
        avg_kv_len *
        @as(f64, @floatFromInt(head_dim)) *
        kv_dtype.bytesPerElem();
    return w_bytes + misc_bytes + kv_bytes;
}

test "C-ABI enum values, dtype helpers, and tile math match osai_tt_infer.h" {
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
    try std.testing.expectEqual(@as(c_int, 4), @intFromEnum(DType.int32));
    try std.testing.expectEqual(@as(c_int, 5), @intFromEnum(DType.uint32));

    try std.testing.expectEqual(DType.bf16, try DType.parseWeight("bf16"));
    try std.testing.expectEqual(DType.bfp8_b, try DType.parseWeight("bfp8"));
    try std.testing.expectEqual(DType.bfp8_b, try DType.parseWeight("bfp8_b"));
    try std.testing.expectEqual(DType.bfp4_b, try DType.parseWeight("bfp4"));
    try std.testing.expectEqual(DType.bfp4_b, try DType.parseWeight("bfp4_b"));
    try std.testing.expectError(error.InvalidWeightDType, DType.parseWeight("fp16"));

    try std.testing.expectEqual(DType.bf16, try DType.parseKv("bf16"));
    try std.testing.expectEqual(DType.bfp8_b, try DType.parseKv("bfp8"));
    try std.testing.expectError(error.InvalidKvDType, DType.parseKv("bfp4"));

    try std.testing.expectEqual(MathFidelity.hifi4, DType.bf16.defaultFidelity());
    try std.testing.expectEqual(MathFidelity.hifi2, DType.bfp8_b.defaultFidelity());
    try std.testing.expectEqual(MathFidelity.lofi, DType.bfp4_b.defaultFidelity());

    try std.testing.expectEqual(@as(usize, 2048), DType.bf16.bytesPerTile());
    try std.testing.expectEqual(@as(usize, 1088), DType.bfp8_b.bytesPerTile());
    try std.testing.expectEqual(@as(usize, 576), DType.bfp4_b.bytesPerTile());

    try std.testing.expectEqual(@as(usize, 32), padToTile(1));
    try std.testing.expectEqual(@as(usize, 32), padToTile(32));
    try std.testing.expectEqual(@as(usize, 64), padToTile(33));

    try std.testing.expectEqual(@sizeOf(usize), @sizeOf(*OsaiTtInferCtx));
    try std.testing.expectEqual(@sizeOf(usize), @sizeOf(*OsaiTtInferTensor));
    try std.testing.expectEqual(@sizeOf(usize), @sizeOf(*OsaiTtInferPosTensor));

    const bytes_bf16 = estimateDecodeBytesPerStep(1_000_000, 1000, .bf16, .bf16, 4, 2, 64, 64.0);
    const bytes_bfp8 = estimateDecodeBytesPerStep(1_000_000, 1000, .bfp8_b, .bfp8_b, 4, 2, 64, 64.0);
    const bytes_bfp4 = estimateDecodeBytesPerStep(1_000_000, 1000, .bfp4_b, .bfp8_b, 4, 2, 64, 64.0);
    try std.testing.expect(bytes_bf16 > bytes_bfp8);
    try std.testing.expect(bytes_bfp8 > bytes_bfp4);

    try check(0);
    try std.testing.expectError(error.TtInferInvalidArg, check(-1));
    try std.testing.expectError(error.TtInferDeviceError, check(-2));
    try std.testing.expectError(error.TtInferRuntimeError, check(-3));
    try std.testing.expectError(error.TtInferOutOfMemory, check(-4));
    try std.testing.expectError(error.TtInferUnsupported, check(-5));
    try std.testing.expectError(error.TtInferTraceError, check(-6));
    try std.testing.expectError(error.TtInferKernelFailed, check(-99));
}
