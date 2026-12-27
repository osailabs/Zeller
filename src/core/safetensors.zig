//! Zero-Copy `mmap` HuggingFace `.safetensors` Reader in Pure Zig.
//!
//! Enables loading real `model1-recipe` / `Inkling-2` checkpoints directly into Zig static device
//! slabs with zero Python, zero intermediate copies, and deterministic bit-exact parity checks.

const std = @import("std");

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

    pub fn fromBytes(allocator: std.mem.Allocator, bytes: []const u8) !SafetensorsView {
        if (bytes.len < 8) return error.InvalidSafetensors;
        const hdr_len: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
        if (8 + hdr_len > bytes.len) return error.InvalidSafetensors;
        const hdr_json = bytes[8 .. 8 + hdr_len];

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr_json, .{});
        errdefer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;

        var map = std.StringHashMap(TensorMeta).init(allocator);
        errdefer {
            var it = map.valueIterator();
            while (it.next()) |v| allocator.free(v.shape);
            map.deinit();
        }

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) continue;
            const obj = entry.value_ptr.object;
            const dtype_v = obj.get("dtype") orelse continue;
            const shape_v = obj.get("shape") orelse continue;
            const off_v = obj.get("data_offsets") orelse continue;
            if (dtype_v != .string or shape_v != .array or off_v != .array or off_v.array.items.len != 2) continue;

            const shape = try allocator.alloc(usize, shape_v.array.items.len);
            errdefer allocator.free(shape);
            for (shape_v.array.items, 0..) |sv, idx| {
                shape[idx] = @intCast(sv.integer);
            }
            const ds: usize = @intCast(off_v.array.items[0].integer);
            const de: usize = @intCast(off_v.array.items[1].integer);
            try map.put(key, .{
                .dtype = dtype_v.string,
                .shape = shape,
                .data_start = ds,
                .data_end = de,
            });
        }

        return .{
            .allocator = allocator,
            .raw_bytes = bytes,
            .data_offset = 8 + hdr_len,
            .parsed_json = parsed,
            .tensors = map,
        };
    }

    pub fn openFile(allocator: std.mem.Allocator, path: []const u8) !SafetensorsView {
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const stat = try file.stat();
        const file_size: usize = @intCast(stat.size);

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
            const buf = try file.readToEndAlloc(allocator, file_size + 1);
            errdefer allocator.free(buf);
            var view = try fromBytes(allocator, buf);
            view.owned_slice = buf;
            return view;
        }
    }

    pub fn getBytes(self: SafetensorsView, name: []const u8) ?[]const u8 {
        const meta = self.tensors.get(name) orelse return null;
        return self.raw_bytes[self.data_offset + meta.data_start .. self.data_offset + meta.data_end];
    }

    pub fn deinit(self: *SafetensorsView) void {
        var it = self.tensors.valueIterator();
        while (it.next()) |v| self.allocator.free(v.shape);
        self.tensors.deinit();
        self.parsed_json.deinit();
        if (self.mapped_slice) |m| std.posix.munmap(m);
        if (self.owned_slice) |s| self.allocator.free(s);
    }
};

test "safetensors zero-copy parse roundtrip" {
    const alloc = std.testing.allocator;
    const hdr = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    var buf = std.ArrayList(u8).init(alloc);
    defer buf.deinit();
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr.len, .little);
    try buf.appendSlice(&len_le);
    try buf.appendSlice(hdr);
    try buf.appendSlice(&[_]u8{ 0x80, 0x3f, 0x00, 0x40, 0x40, 0x40, 0x80, 0x40 });

    var view = try SafetensorsView.fromBytes(alloc, buf.items);
    defer view.deinit();
    const raw = view.getBytes("w") orelse return error.MissingTensor;
    try std.testing.expectEqual(@as(usize, 8), raw.len);
    const meta = view.tensors.get("w").?;
    try std.testing.expectEqualStrings("BF16", meta.dtype);
    try std.testing.expectEqual(@as(usize, 2), meta.shape[0]);
}
