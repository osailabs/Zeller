//! Direct Zero-Python C-ABI Bindings from Zig to Zeller Distributed Collectives,
//! Async Stream/Copy Overlap, and Dynamic NVML Telemetry (`osai_dist.h` / `osai_dist.cu`).

const std = @import("std");
const builtin = @import("builtin");

pub const OsaiDistCtx = opaque {};

pub const OsaiNvmlSample = extern struct {
    valid: i32 = 0,
    device_id: i32 = 0,
    power_watts: f32 = 0.0,
    temp_c: f32 = 0.0,
    sm_clock_mhz: u32 = 0,
    mem_clock_mhz: u32 = 0,
    gpu_util_pct: u32 = 0,
    mem_util_pct: u32 = 0,
    mem_used_bytes: u64 = 0,
    mem_total_bytes: u64 = 0,
    throttle_reasons: u64 = 0,
    ecc_uncorrected: u64 = 0,
};

pub const EnvDistConfig = struct {
    rank: c_int = 0,
    local_rank: c_int = 0,
    world_size: c_int = 1,
    rendezvous_file: ?[:0]const u8 = null,

    pub fn parseEnv(
        rank_env: ?[]const u8,
        local_rank_env: ?[]const u8,
        world_size_env: ?[]const u8,
        rendezvous_env: ?[:0]const u8,
    ) EnvDistConfig {
        var cfg: EnvDistConfig = .{};
        if (rank_env) |s| {
            if (s.len > 0) {
                cfg.rank = std.fmt.parseInt(c_int, s, 10) catch 0;
            }
        }
        if (local_rank_env) |s| {
            if (s.len > 0) {
                cfg.local_rank = std.fmt.parseInt(c_int, s, 10) catch 0;
            }
        }
        if (world_size_env) |s| {
            if (s.len > 0) {
                const parsed = std.fmt.parseInt(c_int, s, 10) catch 1;
                cfg.world_size = if (parsed < 1) 1 else parsed;
            }
        }
        if (rendezvous_env) |s| {
            if (s.len > 0) {
                cfg.rendezvous_file = s;
            }
        }
        if (cfg.rank < 0) cfg.rank = 0;
        if (cfg.local_rank < 0) cfg.local_rank = 0;
        return cfg;
    }

    pub fn fromEnv() EnvDistConfig {
        if (builtin.os.tag == .windows) {
            return .{};
        }
        return parseEnv(
            std.posix.getenv("RANK"),
            std.posix.getenv("LOCAL_RANK"),
            std.posix.getenv("WORLD_SIZE"),
            std.posix.getenv("ZELLER_RENDEZVOUS_FILE"),
        );
    }
};

// Lifecycle & Topology
pub extern "C" fn osai_dist_init(
    rank: c_int,
    local_rank: c_int,
    world_size: c_int,
    rendezvous_file: ?[*:0]const u8,
) ?*OsaiDistCtx;
pub extern "C" fn osai_dist_destroy(dctx: ?*OsaiDistCtx) void;

pub extern "C" fn osai_dist_rank(dctx: *const OsaiDistCtx) c_int;
pub extern "C" fn osai_dist_local_rank(dctx: *const OsaiDistCtx) c_int;
pub extern "C" fn osai_dist_world_size(dctx: *const OsaiDistCtx) c_int;
pub extern "C" fn osai_dist_has_nccl(dctx: *const OsaiDistCtx) c_int;

// Dedicated async streams (cast to void* matching cudaStream_t)
pub extern "C" fn osai_dist_get_comm_stream(dctx: *OsaiDistCtx) ?*anyopaque;
pub extern "C" fn osai_dist_get_copy_stream(dctx: *OsaiDistCtx) ?*anyopaque;

// Zero-host-sync cross-stream CUDA event dependencies
pub extern "C" fn osai_dist_record_compute_ready(dctx: *OsaiDistCtx, compute_stream: ?*anyopaque) c_int;
pub extern "C" fn osai_dist_comm_wait_compute(dctx: *OsaiDistCtx) c_int;
pub extern "C" fn osai_dist_record_comm_done(dctx: *OsaiDistCtx) c_int;
pub extern "C" fn osai_dist_compute_wait_comm(dctx: *OsaiDistCtx, compute_stream: ?*anyopaque) c_int;

// Async H2D / D2H on dedicated copy_stream with event sync to compute_stream
pub extern "C" fn osai_dist_async_h2d(dctx: *OsaiDistCtx, dst_dev: *anyopaque, src_pinned: *const anyopaque, bytes: usize) c_int;
pub extern "C" fn osai_dist_async_d2h(dctx: *OsaiDistCtx, dst_pinned: *anyopaque, src_dev: *const anyopaque, bytes: usize) c_int;
pub extern "C" fn osai_dist_compute_wait_copy(dctx: *OsaiDistCtx, compute_stream: ?*anyopaque) c_int;
pub extern "C" fn osai_dist_copy_wait_compute(dctx: *OsaiDistCtx, compute_stream: ?*anyopaque) c_int;
pub extern "C" fn osai_dist_sync_copy(dctx: *OsaiDistCtx) c_int;

// Collective ops (all no-ops returning 0 when world_size <= 1)
pub extern "C" fn osai_dist_allreduce_bf16(
    dctx: *OsaiDistCtx,
    buf_bf16: *anyopaque,
    elem_count: usize,
    average: c_int,
    stream_override: ?*anyopaque,
) c_int;
pub extern "C" fn osai_dist_allreduce_f32(
    dctx: *OsaiDistCtx,
    buf_f32: [*]f32,
    elem_count: usize,
    average: c_int,
    stream_override: ?*anyopaque,
) c_int;
pub extern "C" fn osai_dist_broadcast_bytes(
    dctx: *OsaiDistCtx,
    buf: *anyopaque,
    bytes: usize,
    root_rank: c_int,
    stream_override: ?*anyopaque,
) c_int;
pub extern "C" fn osai_dist_allgather_bf16(
    dctx: *OsaiDistCtx,
    send_bf16: *const anyopaque,
    recv_bf16: *anyopaque,
    send_count: usize,
    stream_override: ?*anyopaque,
) c_int;
pub extern "C" fn osai_dist_reducescatter_bf16(
    dctx: *OsaiDistCtx,
    send_bf16: *const anyopaque,
    recv_bf16: *anyopaque,
    recv_count: usize,
    average: c_int,
    stream_override: ?*anyopaque,
) c_int;

// Chunked overlapped AllReduce over a large contiguous gradient slab
pub extern "C" fn osai_dist_allreduce_bucketed_bf16(
    dctx: *OsaiDistCtx,
    buf_bf16: *anyopaque,
    total_elems: usize,
    bucket_elems: usize,
    average: c_int,
    stream_override: ?*anyopaque,
) c_int;

// Vectorized device-side scale kernels
pub extern "C" fn osai_dist_scale_bf16(
    stream: ?*anyopaque,
    buf_bf16: *anyopaque,
    elem_count: usize,
    scale: f32,
) c_int;
pub extern "C" fn osai_dist_scale_f32(
    stream: ?*anyopaque,
    buf_f32: [*]f32,
    elem_count: usize,
    scale: f32,
) c_int;

// Zero-Python live NVML telemetry
pub extern "C" fn osai_nvml_sample(device_id: c_int, out: *OsaiNvmlSample) c_int;

test "OsaiNvmlSample C-ABI layout and alignment match osai_dist.h" {
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(OsaiNvmlSample));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(OsaiNvmlSample));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(OsaiNvmlSample, "valid"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(OsaiNvmlSample, "device_id"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(OsaiNvmlSample, "power_watts"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(OsaiNvmlSample, "temp_c"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(OsaiNvmlSample, "sm_clock_mhz"));
    try std.testing.expectEqual(@as(usize, 20), @offsetOf(OsaiNvmlSample, "mem_clock_mhz"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(OsaiNvmlSample, "gpu_util_pct"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(OsaiNvmlSample, "mem_util_pct"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(OsaiNvmlSample, "mem_used_bytes"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(OsaiNvmlSample, "mem_total_bytes"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(OsaiNvmlSample, "throttle_reasons"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(OsaiNvmlSample, "ecc_uncorrected"));
    try std.testing.expectEqual(@sizeOf(usize), @sizeOf(*OsaiDistCtx));
}

test "EnvDistConfig defaults and parsing" {
    const def = EnvDistConfig.parseEnv(null, null, null, null);
    try std.testing.expectEqual(@as(c_int, 0), def.rank);
    try std.testing.expectEqual(@as(c_int, 0), def.local_rank);
    try std.testing.expectEqual(@as(c_int, 1), def.world_size);
    try std.testing.expect(def.rendezvous_file == null);

    const parsed = EnvDistConfig.parseEnv("3", "1", "8", "/tmp/zeller.rdv");
    try std.testing.expectEqual(@as(c_int, 3), parsed.rank);
    try std.testing.expectEqual(@as(c_int, 1), parsed.local_rank);
    try std.testing.expectEqual(@as(c_int, 8), parsed.world_size);
    try std.testing.expectEqualStrings("/tmp/zeller.rdv", parsed.rendezvous_file.?);

    const clamped = EnvDistConfig.parseEnv("-2", "bad", "0", "");
    try std.testing.expectEqual(@as(c_int, 0), clamped.rank);
    try std.testing.expectEqual(@as(c_int, 0), clamped.local_rank);
    try std.testing.expectEqual(@as(c_int, 1), clamped.world_size);
    try std.testing.expect(clamped.rendezvous_file == null);

    // Ensure fromEnv compiles and returns valid invariants on CPU with no GPU.
    const live = EnvDistConfig.fromEnv();
    try std.testing.expect(live.world_size >= 1);
    try std.testing.expect(live.rank >= 0);
    try std.testing.expect(live.local_rank >= 0);
}
