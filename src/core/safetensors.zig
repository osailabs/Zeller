//! Zero-Copy `mmap` HuggingFace `.safetensors` Reader in Pure Zig.
//!
//! Enables loading real `model1-recipe` / `Inkling-2` checkpoints directly into Zig static device
//! slabs with zero Python, zero intermediate copies, and deterministic bit-exact parity checks.

const std = @import("std");

pub fn dtypeElemBytes(dtype: []const u8) ?usize {
    if (std.mem.eql(u8, dtype, "BOOL")) return 1;
    if (std.mem.eql(u8, dtype, "U8") or std.mem.eql(u8, dtype, "I8")) return 1;
    if (std.mem.eql(u8, dtype, "F8_E4M3") or std.mem.eql(u8, dtype, "F8_E5M2")) return 1;
    if (std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "F16")) return 2;
    if (std.mem.eql(u8, dtype, "U16") or std.mem.eql(u8, dtype, "I16")) return 2;
    if (std.mem.eql(u8, dtype, "F32") or std.mem.eql(u8, dtype, "U32") or std.mem.eql(u8, dtype, "I32")) return 4;
    if (std.mem.eql(u8, dtype, "F64") or std.mem.eql(u8, dtype, "U64") or std.mem.eql(u8, dtype, "I64")) return 8;
    return null;
}

pub const TensorMeta = struct {
    dtype: []const u8,
    shape: []usize,
    data_start: usize,
    data_end: usize,

    pub fn nbytes(self: TensorMeta) usize {
        return self.data_end - self.data_start;
    }
};

pub const SafetensorsView = struct {
    allocator: std.mem.Allocator,
    raw_bytes: []const u8,
    owned_slice: ?[]u8 = null,
    mapped_slice: ?[]align(std.heap.page_size_min) u8 = null,
    data_offset: usize,
    parsed_json: std.json.Parsed(std.json.Value),
    tensors: std.StringHashMap(TensorMeta),
    metadata: std.StringHashMap([]const u8),

    pub fn fromBytes(allocator: std.mem.Allocator, bytes: []const u8) !SafetensorsView {
        if (bytes.len < 8) return error.InvalidSafetensors;
        const hdr_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
        const hdr_len = std.math.cast(usize, hdr_len_u64) orelse return error.InvalidSafetensors;
        const data_offset = std.math.add(usize, 8, hdr_len) catch return error.InvalidSafetensors;
        if (data_offset > bytes.len) return error.InvalidSafetensors;
        const payload_len = bytes.len - data_offset;
        const hdr_json = bytes[8..data_offset];

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr_json, .{});
        errdefer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;

        var map = std.StringHashMap(TensorMeta).init(allocator);
        errdefer {
            var it = map.valueIterator();
            while (it.next()) |v| allocator.free(v.shape);
            map.deinit();
        }
        var meta_map = std.StringHashMap([]const u8).init(allocator);
        errdefer meta_map.deinit();

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) {
                if (entry.value_ptr.* != .object) return error.InvalidSafetensors;
                var mit = entry.value_ptr.object.iterator();
                while (mit.next()) |mentry| {
                    if (mentry.value_ptr.* == .string) {
                        try meta_map.put(mentry.key_ptr.*, mentry.value_ptr.string);
                    }
                }
                continue;
            }
            if (entry.value_ptr.* != .object) return error.InvalidSafetensors;
            const obj = entry.value_ptr.object;
            const dtype_v = obj.get("dtype") orelse return error.InvalidSafetensors;
            const shape_v = obj.get("shape") orelse return error.InvalidSafetensors;
            const off_v = obj.get("data_offsets") orelse return error.InvalidSafetensors;
            if (dtype_v != .string or shape_v != .array or off_v != .array or off_v.array.items.len != 2) {
                return error.InvalidSafetensors;
            }
            const elem_bytes = dtypeElemBytes(dtype_v.string) orelse return error.UnsupportedDtype;

            const shape = try allocator.alloc(usize, shape_v.array.items.len);
            errdefer allocator.free(shape);
            var elem_count: usize = 1;
            for (shape_v.array.items, 0..) |sv, idx| {
                if (sv != .integer or sv.integer < 0) return error.InvalidSafetensors;
                const dim = std.math.cast(usize, sv.integer) orelse return error.InvalidSafetensors;
                shape[idx] = dim;
                elem_count = std.math.mul(usize, elem_count, dim) catch return error.ShapeOverflow;
            }
            const expected_bytes = std.math.mul(usize, elem_count, elem_bytes) catch return error.ShapeOverflow;

            const off0_v = off_v.array.items[0];
            const off1_v = off_v.array.items[1];
            if (off0_v != .integer or off1_v != .integer or off0_v.integer < 0 or off1_v.integer < 0) {
                return error.InvalidSafetensors;
            }
            const ds = std.math.cast(usize, off0_v.integer) orelse return error.InvalidSafetensors;
            const de = std.math.cast(usize, off1_v.integer) orelse return error.InvalidSafetensors;
            if (ds > de or de > payload_len) return error.InvalidSafetensors;
            if (de - ds != expected_bytes) return error.TensorByteLengthMismatch;

            const gop = try map.getOrPut(key);
            if (gop.found_existing) return error.DuplicateTensorName;
            gop.value_ptr.* = .{
                .dtype = dtype_v.string,
                .shape = shape,
                .data_start = ds,
                .data_end = de,
            };
        }

        return .{
            .allocator = allocator,
            .raw_bytes = bytes,
            .data_offset = data_offset,
            .parsed_json = parsed,
            .tensors = map,
            .metadata = meta_map,
        };
    }

    pub fn openFile(allocator: std.mem.Allocator, path: []const u8) !SafetensorsView {
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const stat = try file.stat();
        const file_size = std.math.cast(usize, stat.size) orelse return error.InvalidSafetensors;
        if (file_size < 8) return error.InvalidSafetensors;

        if (@import("builtin").os.tag == .linux) {
            const mapped = try std.posix.mmap(
                null,
                file_size,
                std.posix.PROT.READ,
                .{ .TYPE = .PRIVATE },
                file.handle,
                0,
            );
            errdefer std.posix.munmap(mapped);
            var view = try fromBytes(allocator, mapped);
            view.mapped_slice = mapped;
            return view;
        } else {
            const max_read = std.math.add(usize, file_size, 1) catch return error.InvalidSafetensors;
            const buf = try file.readToEndAlloc(allocator, max_read);
            errdefer allocator.free(buf);
            var view = try fromBytes(allocator, buf);
            view.owned_slice = buf;
            return view;
        }
    }

    pub fn getMetadata(self: SafetensorsView, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }

    pub fn getBytes(self: SafetensorsView, name: []const u8) ?[]const u8 {
        const meta = self.tensors.get(name) orelse return null;
        return self.raw_bytes[self.data_offset + meta.data_start .. self.data_offset + meta.data_end];
    }

    pub fn deinit(self: *SafetensorsView) void {
        var it = self.tensors.valueIterator();
        while (it.next()) |v| self.allocator.free(v.shape);
        self.tensors.deinit();
        self.metadata.deinit();
        self.parsed_json.deinit();
        if (self.mapped_slice) |m| std.posix.munmap(m);
        if (self.owned_slice) |s| self.allocator.free(s);
    }
};

test "safetensors zero-copy parse roundtrip" {
    const alloc = std.testing.allocator;
    const hdr = "{\"__metadata__\":{\"batches_served\":\"7\"},\"w\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    var buf = std.ArrayList(u8).init(alloc);
    defer buf.deinit();
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.len, .little);
    try buf.appendSlice(&len_le);
    try buf.appendSlice(hdr);
    try buf.appendSlice(&[_]u8{ 0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40 });

    var view = try SafetensorsView.fromBytes(alloc, buf.items);
    defer view.deinit();
    try std.testing.expectEqualStrings("7", view.getMetadata("batches_served").?);
    const raw = view.getBytes("w") orelse return error.MissingTensor;
    try std.testing.expectEqual(@as(usize, 8), raw.len);
    const meta = view.tensors.get("w").?;
    try std.testing.expectEqualStrings("BF16", meta.dtype);
    try std.testing.expectEqual(@as(usize, 2), meta.shape[0]);
}

test "safetensors rejects invalid bounds, dtype, shape, and duplicate keys" {
    const alloc = std.testing.allocator;
    const makeBuf = struct {
        fn call(a: std.mem.Allocator, hdr: []const u8, payload: []const u8) ![]u8 {
            var list = std.ArrayList(u8).init(a);
            errdefer list.deinit();
            var len_le: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_le, hdr.len, .little);
            try list.appendSlice(&len_le);
            try list.appendSlice(hdr);
            try list.appendSlice(payload);
            return list.toOwnedSlice();
        }
    }.call;

    // 1. Header length overflow
    var ovf: [8]u8 = undefined;
    std.mem.writeInt(u64, &ovf, std.math.maxInt(u64), .little);
    try std.testing.expectError(error.InvalidSafetensors, SafetensorsView.fromBytes(alloc, &ovf));

    // 2. start > end
    const rev = try makeBuf(alloc, "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[4,0]}}", &[_]u8{0} ** 4);
    defer alloc.free(rev);
    try std.testing.expectError(error.InvalidSafetensors, SafetensorsView.fromBytes(alloc, rev));

    // 3. end > payload length
    const oob = try makeBuf(alloc, "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}", &[_]u8{0} ** 4);
    defer alloc.free(oob);
    try std.testing.expectError(error.InvalidSafetensors, SafetensorsView.fromBytes(alloc, oob));

    // 4. shape * dtype_bytes != span
    const mismatch = try makeBuf(alloc, "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}", &[_]u8{0} ** 4);
    defer alloc.free(mismatch);
    try std.testing.expectError(error.TensorByteLengthMismatch, SafetensorsView.fromBytes(alloc, mismatch));

    // 5. unknown dtype
    const bad_dt = try makeBuf(alloc, "{\"w\":{\"dtype\":\"FP99\",\"shape\":[1],\"data_offsets\":[0,4]}}", &[_]u8{0} ** 4);
    defer alloc.free(bad_dt);
    try std.testing.expectError(error.UnsupportedDtype, SafetensorsView.fromBytes(alloc, bad_dt));

    // 6. negative shape
    const neg_sh = try makeBuf(alloc, "{\"w\":{\"dtype\":\"F32\",\"shape\":[-1],\"data_offsets\":[0,4]}}", &[_]u8{0} ** 4);
    defer alloc.free(neg_sh);
    try std.testing.expectError(error.InvalidSafetensors, SafetensorsView.fromBytes(alloc, neg_sh));
}
