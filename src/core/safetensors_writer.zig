//! Pure-Zig HuggingFace `.safetensors` Checkpoint Writer.
//!
//! Produces standard `.safetensors` files compatible with HuggingFace tooling and
//! `safetensors.zig` (`SafetensorsView.openFile`):
//!   - 8-byte little-endian `u64` JSON header byte length
//!   - UTF-8 JSON header padded with ASCII spaces (`0x20`) to an 8-byte boundary
//!     so the raw tensor payload starts at an 8-byte-aligned file offset
//!   - Contiguous raw little-endian tensor payloads in header order
//!
//! `writeSafetensorsFile` streams payloads directly to `<path>.tmp`, syncs, and
//! atomically renames into place so interrupted saves never corrupt checkpoints.

const std = @import("std");

pub const DType = enum {
    BF16,
    F32,
    F16,
    U32,
    I32,
    U8,

    pub fn asStr(self: DType) []const u8 {
        return switch (self) {
            .BF16 => "BF16",
            .F32 => "F32",
            .F16 => "F16",
            .U32 => "U32",
            .I32 => "I32",
            .U8 => "U8",
        };
    }

    pub fn elemBytes(self: DType) usize {
        return switch (self) {
            .BF16, .F16 => 2,
            .F32, .U32, .I32 => 4,
            .U8 => 1,
        };
    }
};

pub const TensorSpec = struct {
    name: []const u8,
    dtype: DType,
    shape: []const usize,
    bytes: []const u8, // raw little-endian payload bytes
};

pub const MetaEntry = struct {
    key: []const u8,
    value: []const u8,
};

const HeaderInfo = struct {
    json: []u8,
    total_data_bytes: usize,
};

fn computeExpectedBytes(dtype: DType, shape: []const usize) !usize {
    var count: usize = 1;
    for (shape) |dim| {
        count = std.math.mul(usize, count, dim) catch return error.ShapeOverflow;
    }
    return std.math.mul(usize, count, dtype.elemBytes()) catch return error.ShapeOverflow;
}

fn appendJsonString(out: *std.ArrayList(u8), s: []const u8) !void {
    if (!std.unicode.utf8ValidateSlice(s)) return error.InvalidUtf8;
    const hex = "0123456789abcdef";
    try out.append('"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice("\\\""),
            '\\' => try out.appendSlice("\\\\"),
            '\x08' => try out.appendSlice("\\b"),
            '\x0c' => try out.appendSlice("\\f"),
            '\n' => try out.appendSlice("\\n"),
            '\r' => try out.appendSlice("\\r"),
            '\t' => try out.appendSlice("\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => {
                try out.appendSlice("\\u00");
                try out.append(hex[(ch >> 4) & 0x0f]);
                try out.append(hex[ch & 0x0f]);
            },
            else => try out.append(ch),
        }
    }
    try out.append('"');
}

fn buildHeader(
    allocator: std.mem.Allocator,
    tensors: []const TensorSpec,
    metadata: []const MetaEntry,
) !HeaderInfo {
    // Validate metadata keys and tensor descriptors before allocating output files.
    var seen_meta = std.StringHashMap(void).init(allocator);
    defer seen_meta.deinit();
    for (metadata) |entry| {
        const gop = try seen_meta.getOrPut(entry.key);
        if (gop.found_existing) return error.DuplicateMetadataKey;
    }

    var seen_tensors = std.StringHashMap(void).init(allocator);
    defer seen_tensors.deinit();

    var hdr = std.ArrayList(u8).init(allocator);
    errdefer hdr.deinit();

    try hdr.append('{');
    var first_entry = true;

    if (metadata.len > 0) {
        first_entry = false;
        try hdr.appendSlice("\"__metadata__\":{");
        for (metadata, 0..) |entry, idx| {
            if (idx > 0) try hdr.append(',');
            try appendJsonString(&hdr, entry.key);
            try hdr.append(':');
            try appendJsonString(&hdr, entry.value);
        }
        try hdr.append('}');
    }

    const writer = hdr.writer();
    var offset: usize = 0;
    for (tensors) |spec| {
        if (spec.name.len == 0) return error.EmptyTensorName;
        if (std.mem.eql(u8, spec.name, "__metadata__")) return error.ReservedTensorName;
        const gop = try seen_tensors.getOrPut(spec.name);
        if (gop.found_existing) return error.DuplicateTensorName;

        const expected_bytes = try computeExpectedBytes(spec.dtype, spec.shape);
        if (spec.bytes.len != expected_bytes) return error.TensorByteLengthMismatch;
        const next_offset = std.math.add(usize, offset, spec.bytes.len) catch return error.PayloadOverflow;

        if (!first_entry) try hdr.append(',');
        first_entry = false;

        try appendJsonString(&hdr, spec.name);
        try hdr.appendSlice(":{\"dtype\":\"");
        try hdr.appendSlice(spec.dtype.asStr());
        try hdr.appendSlice("\",\"shape\":[");
        for (spec.shape, 0..) |dim, dim_idx| {
            if (dim_idx > 0) try hdr.append(',');
            try writer.print("{d}", .{dim});
        }
        try writer.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, next_offset });
        offset = next_offset;
    }

    try hdr.append('}');

    // Pad header with ASCII spaces (0x20) to an 8-byte boundary so `8 + hdr.len` is 8-byte aligned.
    const pad = (8 - (hdr.items.len % 8)) % 8;
    if (pad != 0) {
        try hdr.appendNTimes(' ', pad);
    }

    return .{
        .json = try hdr.toOwnedSlice(),
        .total_data_bytes = offset,
    };
}

/// Serialize tensors and optional `__metadata__` into a newly allocated `.safetensors` buffer.
pub fn writeSafetensorsToBuffer(
    allocator: std.mem.Allocator,
    tensors: []const TensorSpec,
    metadata: []const MetaEntry,
) ![]u8 {
    const header = try buildHeader(allocator, tensors, metadata);
    defer allocator.free(header.json);

    const hdr_plus_prefix = std.math.add(usize, 8, header.json.len) catch return error.PayloadOverflow;
    const total_len = std.math.add(usize, hdr_plus_prefix, header.total_data_bytes) catch return error.PayloadOverflow;

    const out = try allocator.alloc(u8, total_len);
    errdefer allocator.free(out);

    std.mem.writeInt(u64, out[0..8], @intCast(header.json.len), .little);
    var cursor: usize = 8;
    @memcpy(out[cursor .. cursor + header.json.len], header.json);
    cursor += header.json.len;

    for (tensors) |spec| {
        if (spec.bytes.len == 0) continue;
        @memcpy(out[cursor .. cursor + spec.bytes.len], spec.bytes);
        cursor += spec.bytes.len;
    }
    return out;
}

/// Atomically write a `.safetensors` file via `<path>.tmp`, fsync, and rename.
pub fn writeSafetensorsFile(
    allocator: std.mem.Allocator,
    path: []const u8,
    tensors: []const TensorSpec,
    metadata: []const MetaEntry,
) !void {
    if (path.len == 0) return error.InvalidPath;

    const header = try buildHeader(allocator, tensors, metadata);
    defer allocator.free(header.json);

    if (std.fs.path.dirname(path)) |dir| {
        if (dir.len > 0) {
            try std.fs.cwd().makePath(dir);
        }
    }

    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{path});
    defer allocator.free(tmp_path);

    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(header.json.len), .little);

    var tmp_created = false;
    errdefer if (tmp_created) {
        std.fs.cwd().deleteFile(tmp_path) catch {};
    };

    {
        const file = try std.fs.cwd().createFile(tmp_path, .{ .truncate = true });
        tmp_created = true;
        defer file.close();

        try file.writeAll(&len_le);
        try file.writeAll(header.json);
        for (tensors) |spec| {
            if (spec.bytes.len == 0) continue;
            try file.writeAll(spec.bytes);
        }
        try file.sync();
    }

    try std.fs.cwd().rename(tmp_path, path);
    tmp_created = false;
}

test "roundtrip BF16 F32 U32 tensors and metadata via SafetensorsView.openFile" {
    const alloc = std.testing.allocator;
    const SafetensorsView = @import("safetensors.zig").SafetensorsView;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(dir_path);
    const ckpt_path = try std.fs.path.join(alloc, &.{ dir_path, "nested", "model.safetensors" });
    defer alloc.free(ckpt_path);

    const bf16_bytes = [_]u8{ 0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40, 0xa0, 0x40, 0xc0, 0x40 };
    var f32_bytes: [16]u8 = undefined;
    const f32_vals = [_]f32{ 1.0, -2.5, 3.25, 0.125 };
    for (f32_vals, 0..) |val, idx| {
        const bits: u32 = @bitCast(val);
        std.mem.writeInt(u32, f32_bytes[idx * 4 ..][0..4], bits, .little);
    }
    var u32_bytes: [12]u8 = undefined;
    const u32_vals = [_]u32{ 0, 42, 0xdead_beef };
    for (u32_vals, 0..) |val, idx| {
        std.mem.writeInt(u32, u32_bytes[idx * 4 ..][0..4], val, .little);
    }

    const tensors = [_]TensorSpec{
        .{ .name = "layers.0.attn.q_proj.weight", .dtype = .BF16, .shape = &.{ 2, 3 }, .bytes = &bf16_bytes },
        .{ .name = "layers.0.norm.weight", .dtype = .F32, .shape = &.{4}, .bytes = &f32_bytes },
        .{ .name = "trainer.token_cursor", .dtype = .U32, .shape = &.{3}, .bytes = &u32_bytes },
    };
    const metadata = [_]MetaEntry{
        .{ .key = "format", .value = "pt" },
        .{ .key = "arch", .value = "zeller-loop3" },
        .{ .key = "step", .value = "128" },
    };

    try writeSafetensorsFile(alloc, ckpt_path, &tensors, &metadata);

    // Verify atomic rename left no `.tmp` artifact behind.
    const tmp_path = try std.fmt.allocPrint(alloc, "{s}.tmp", .{ckpt_path});
    defer alloc.free(tmp_path);
    try std.testing.expectError(error.FileNotFound, std.fs.cwd().access(tmp_path, .{}));

    var view = try SafetensorsView.openFile(alloc, ckpt_path);
    defer view.deinit();

    // Header + 8-byte prefix must be 8-byte aligned.
    try std.testing.expectEqual(@as(usize, 0), view.data_offset % 8);
    try std.testing.expectEqual(@as(usize, tensors.len), view.tensors.count());

    // Metadata round-trip.
    const meta_val = view.parsed_json.value.object.get("__metadata__").?;
    try std.testing.expectEqualStrings("pt", meta_val.object.get("format").?.string);
    try std.testing.expectEqualStrings("zeller-loop3", meta_val.object.get("arch").?.string);
    try std.testing.expectEqualStrings("128", meta_val.object.get("step").?.string);

    // Exact byte-for-byte + dtype + shape checks.
    for (tensors) |spec| {
        const meta = view.tensors.get(spec.name).?;
        try std.testing.expectEqualStrings(spec.dtype.asStr(), meta.dtype);
        try std.testing.expectEqualSlices(usize, spec.shape, meta.shape);
        const got = view.getBytes(spec.name) orelse return error.MissingTensor;
        try std.testing.expectEqualSlices(u8, spec.bytes, got);
    }

    // Overwrite atomically with updated content and verify replacement.
    const replacement_bytes = [_]u8{ 0x01, 0x02, 0x03, 0x04 };
    const replacement = [_]TensorSpec{
        .{ .name = "scalar_f32", .dtype = .F32, .shape = &.{}, .bytes = &replacement_bytes },
    };
    try writeSafetensorsFile(alloc, ckpt_path, &replacement, &.{});
    var view2 = try SafetensorsView.openFile(alloc, ckpt_path);
    defer view2.deinit();
    try std.testing.expectEqual(@as(usize, 1), view2.tensors.count());
    try std.testing.expect(view2.parsed_json.value.object.get("__metadata__") == null);
    try std.testing.expectEqualSlices(u8, &replacement_bytes, view2.getBytes("scalar_f32").?);
}

test "empty metadata, all dtypes, zero-sized tensor, and empty tensor list" {
    const alloc = std.testing.allocator;
    const SafetensorsView = @import("safetensors.zig").SafetensorsView;

    const f16_bytes = [_]u8{ 0x00, 0x3c, 0x00, 0x40 };
    const i32_bytes = [_]u8{ 0xff, 0xff, 0xff, 0xff };
    const u8_bytes = [_]u8{ 1, 2, 3, 4, 5 };

    const tensors = [_]TensorSpec{
        .{ .name = "half", .dtype = .F16, .shape = &.{2}, .bytes = &f16_bytes },
        .{ .name = "signed", .dtype = .I32, .shape = &.{}, .bytes = &i32_bytes },
        .{ .name = "raw", .dtype = .U8, .shape = &.{ 1, 5 }, .bytes = &u8_bytes },
        .{ .name = "empty", .dtype = .F32, .shape = &.{ 0, 4 }, .bytes = &.{} },
    };

    const buf = try writeSafetensorsToBuffer(alloc, &tensors, &.{});
    defer alloc.free(buf);

    const hdr_len: usize = @intCast(std.mem.readInt(u64, buf[0..8], .little));
    try std.testing.expectEqual(@as(usize, 0), hdr_len % 8);

    var view = try SafetensorsView.fromBytes(alloc, buf);
    defer view.deinit();
    try std.testing.expect(view.parsed_json.value.object.get("__metadata__") == null);
    try std.testing.expectEqualSlices(u8, &f16_bytes, view.getBytes("half").?);
    try std.testing.expectEqualSlices(u8, &i32_bytes, view.getBytes("signed").?);
    try std.testing.expectEqualSlices(u8, &u8_bytes, view.getBytes("raw").?);
    try std.testing.expectEqualSlices(u8, &.{}, view.getBytes("empty").?);

    const empty_buf = try writeSafetensorsToBuffer(alloc, &.{}, &.{});
    defer alloc.free(empty_buf);
    var empty_view = try SafetensorsView.fromBytes(alloc, empty_buf);
    defer empty_view.deinit();
    try std.testing.expectEqual(@as(usize, 0), empty_view.data_offset % 8);
    try std.testing.expectEqual(@as(usize, 0), empty_view.tensors.count());
}

test "json-escaped metadata and tensor names roundtrip cleanly" {
    const alloc = std.testing.allocator;
    const SafetensorsView = @import("safetensors.zig").SafetensorsView;

    const special_val = "line1\nline2\t\"quoted\"\\slash\r\x08\x0c\x01\x1f-utf8:\xc3\xa9";
    const special_key = "meta\"\\key\n";
    const special_name = "blk.\"0\"\\w";
    const payload = [_]u8{ 0xaa, 0xbb };

    const buf = try writeSafetensorsToBuffer(
        alloc,
        &.{.{ .name = special_name, .dtype = .BF16, .shape = &.{1}, .bytes = &payload }},
        &.{.{ .key = special_key, .value = special_val }},
    );
    defer alloc.free(buf);

    var view = try SafetensorsView.fromBytes(alloc, buf);
    defer view.deinit();
    const meta_obj = view.parsed_json.value.object.get("__metadata__").?.object;
    try std.testing.expectEqualStrings(special_val, meta_obj.get(special_key).?.string);
    try std.testing.expectEqualSlices(u8, &payload, view.getBytes(special_name).?);
}

test "validation rejects mismatched lengths, duplicates, and invalid names" {
    const alloc = std.testing.allocator;

    const bad_len = [_]TensorSpec{
        .{ .name = "w", .dtype = .F32, .shape = &.{ 2, 2 }, .bytes = &[_]u8{0} ** 12 },
    };
    try std.testing.expectError(
        error.TensorByteLengthMismatch,
        writeSafetensorsToBuffer(alloc, &bad_len, &.{}),
    );

    const dup_names = [_]TensorSpec{
        .{ .name = "w", .dtype = .U8, .shape = &.{2}, .bytes = &.{ 1, 2 } },
        .{ .name = "w", .dtype = .U8, .shape = &.{2}, .bytes = &.{ 3, 4 } },
    };
    try std.testing.expectError(
        error.DuplicateTensorName,
        writeSafetensorsToBuffer(alloc, &dup_names, &.{}),
    );

    const empty_name = [_]TensorSpec{
        .{ .name = "", .dtype = .U8, .shape = &.{1}, .bytes = &.{1} },
    };
    try std.testing.expectError(
        error.EmptyTensorName,
        writeSafetensorsToBuffer(alloc, &empty_name, &.{}),
    );

    const reserved_name = [_]TensorSpec{
        .{ .name = "__metadata__", .dtype = .U8, .shape = &.{1}, .bytes = &.{1} },
    };
    try std.testing.expectError(
        error.ReservedTensorName,
        writeSafetensorsToBuffer(alloc, &reserved_name, &.{}),
    );

    const dup_meta = [_]MetaEntry{
        .{ .key = "k", .value = "v1" },
        .{ .key = "k", .value = "v2" },
    };
    try std.testing.expectError(
        error.DuplicateMetadataKey,
        writeSafetensorsToBuffer(alloc, &.{}, &dup_meta),
    );

    const overflow_shape = [_]TensorSpec{
        .{ .name = "huge", .dtype = .F32, .shape = &.{ std.math.maxInt(usize), 2 }, .bytes = &.{} },
    };
    try std.testing.expectError(
        error.ShapeOverflow,
        writeSafetensorsToBuffer(alloc, &overflow_shape, &.{}),
    );
}
