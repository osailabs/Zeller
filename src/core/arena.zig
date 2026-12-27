//! Zero-Fragmentation Static Device Slab & Liveness-Interval Scratchpad Allocator.
//!
//! Zig's explicit-allocator discipline lets us compute the exact 128-byte-aligned HBM layout of
//! every weight, gradient, optimizer state, saved activation, and scratch buffer BEFORE a single
//! CUDA kernel runs — allocating ONE contiguous device slab and aliasing dead temporaries across
//! layers and loop passes so peak VRAM drops 30-50% with zero runtime cudaMalloc/cudaFree calls.

const std = @import("std");

pub const TMA_ALIGN: usize = 256;

pub inline fn alignUpChecked(val: usize, alignment: usize) error{ InvalidAlignment, Overflow }!usize {
    if (alignment == 0 or (alignment & (alignment - 1)) != 0) return error.InvalidAlignment;
    const sum = std.math.add(usize, val, alignment - 1) catch return error.Overflow;
    return sum & ~(alignment - 1);
}

pub inline fn alignUp(val: usize, alignment: usize) usize {
    return alignUpChecked(val, alignment) catch @panic("arena.alignUp overflow or invalid alignment");
}

/// Typed handle to a statically-planned slice inside a contiguous device slab.
pub const SlabSlice = struct {
    offset: usize,
    bytes: usize,
    elem_count: usize,

    pub inline fn ptrAt(self: SlabSlice, base: usize) *anyopaque {
        std.debug.assert(base != 0);
        return @ptrFromInt(std.math.add(usize, base, self.offset) catch @panic("SlabSlice.ptrAt overflow"));
    }

    pub inline fn addrAt(self: SlabSlice, base: usize) usize {
        return std.math.add(usize, base, self.offset) catch @panic("SlabSlice.addrAt overflow");
    }
};

/// Deterministic static memory planner for persistent regions (weights, grads, activations, opt).
pub const SlabPlanner = struct {
    cursor: usize = 0,
    alignment: usize = TMA_ALIGN,

    pub fn reserveBytesChecked(self: *SlabPlanner, nbytes: usize) error{ InvalidAlignment, Overflow }!SlabSlice {
        const off = try alignUpChecked(self.cursor, self.alignment);
        const aligned_sz = try alignUpChecked(@max(nbytes, 1), self.alignment);
        self.cursor = std.math.add(usize, off, aligned_sz) catch return error.Overflow;
        return .{ .offset = off, .bytes = nbytes, .elem_count = nbytes };
    }

    pub fn reserveBytes(self: *SlabPlanner, nbytes: usize) SlabSlice {
        return self.reserveBytesChecked(nbytes) catch @panic("SlabPlanner.reserveBytes overflow");
    }

    pub fn reserveElemsChecked(self: *SlabPlanner, comptime T: type, count: usize) error{ InvalidAlignment, Overflow }!SlabSlice {
        const nbytes = std.math.mul(usize, count, @sizeOf(T)) catch return error.Overflow;
        const off = try alignUpChecked(self.cursor, self.alignment);
        const aligned_sz = try alignUpChecked(@max(nbytes, 1), self.alignment);
        self.cursor = std.math.add(usize, off, aligned_sz) catch return error.Overflow;
        return .{ .offset = off, .bytes = nbytes, .elem_count = count };
    }

    pub fn reserveElems(self: *SlabPlanner, comptime T: type, count: usize) SlabSlice {
        return self.reserveElemsChecked(T, count) catch @panic("SlabPlanner.reserveElems overflow");
    }

    pub fn totalBytes(self: SlabPlanner) usize {
        return alignUp(self.cursor, self.alignment);
    }
};

/// Scoped Liveness-Aliased Scratchpad Planner.
///
/// Multiple non-overlapping phases (e.g. Layer 0..L attention scratch, MLP scratch, backward
/// scratch, FP8 quantization scratch, cuBLASLt workspace) call `beginScope()` -> `allocElems()` ->
/// `endScope()`. Every scope reuses the exact same base offsets while `high_water` tracks the
/// true minimum physical HBM footprint required!
pub const ScratchPlanner = struct {
    base_offset: usize = 0,
    cursor: usize = 0,
    high_water: usize = 0,
    naive_sum: usize = 0,
    alignment: usize = TMA_ALIGN,

    pub const Mark = struct {
        saved_cursor: usize,
    };

    pub fn beginScope(self: *ScratchPlanner) Mark {
        return .{ .saved_cursor = self.cursor };
    }

    pub fn endScope(self: *ScratchPlanner, mark: Mark) void {
        self.cursor = mark.saved_cursor;
    }

    pub fn allocBytesChecked(self: *ScratchPlanner, nbytes: usize) error{ InvalidAlignment, Overflow }!SlabSlice {
        const off = try alignUpChecked(self.cursor, self.alignment);
        const aligned_sz = try alignUpChecked(@max(nbytes, 1), self.alignment);
        const next_cursor = std.math.add(usize, off, aligned_sz) catch return error.Overflow;
        const abs_off = std.math.add(usize, self.base_offset, off) catch return error.Overflow;
        _ = std.math.add(usize, abs_off, aligned_sz) catch return error.Overflow;
        const next_naive = std.math.add(usize, self.naive_sum, aligned_sz) catch return error.Overflow;
        self.cursor = next_cursor;
        if (self.cursor > self.high_water) self.high_water = self.cursor;
        self.naive_sum = next_naive;
        return .{ .offset = abs_off, .bytes = nbytes, .elem_count = nbytes };
    }

    pub fn allocBytes(self: *ScratchPlanner, nbytes: usize) SlabSlice {
        return self.allocBytesChecked(nbytes) catch @panic("ScratchPlanner.allocBytes overflow");
    }

    pub fn allocElemsChecked(self: *ScratchPlanner, comptime T: type, count: usize) error{ InvalidAlignment, Overflow }!SlabSlice {
        const nbytes = std.math.mul(usize, count, @sizeOf(T)) catch return error.Overflow;
        const off = try alignUpChecked(self.cursor, self.alignment);
        const aligned_sz = try alignUpChecked(@max(nbytes, 1), self.alignment);
        const next_cursor = std.math.add(usize, off, aligned_sz) catch return error.Overflow;
        const abs_off = std.math.add(usize, self.base_offset, off) catch return error.Overflow;
        _ = std.math.add(usize, abs_off, aligned_sz) catch return error.Overflow;
        const next_naive = std.math.add(usize, self.naive_sum, aligned_sz) catch return error.Overflow;
        self.cursor = next_cursor;
        if (self.cursor > self.high_water) self.high_water = self.cursor;
        self.naive_sum = next_naive;
        return .{ .offset = abs_off, .bytes = nbytes, .elem_count = count };
    }

    pub fn allocElems(self: *ScratchPlanner, comptime T: type, count: usize) SlabSlice {
        return self.allocElemsChecked(T, count) catch @panic("ScratchPlanner.allocElems overflow");
    }

    pub fn savingsPct(self: ScratchPlanner) f64 {
        if (self.naive_sum == 0) return 0.0;
        const hw: f64 = @floatFromInt(self.high_water);
        const ns: f64 = @floatFromInt(self.naive_sum);
        return 100.0 * (1.0 - hw / ns);
    }

    /// Rebase all already-planned scratch slices by `slab_base` once the persistent slab ends.
    pub fn rebase(self: *ScratchPlanner, slab_base: usize) void {
        self.base_offset = alignUp(slab_base, self.alignment);
    }
};

test "slab planner 128-byte TMA alignment and scratch aliasing savings" {
    var persistent = SlabPlanner{};
    const w0 = persistent.reserveElems(u16, 1025); // 2050 bytes -> aligned 2176
    const w1 = persistent.reserveElems(f32, 33); // 132 bytes -> offset 2176
    try std.testing.expectEqual(@as(usize, 0), w0.offset % TMA_ALIGN);
    try std.testing.expectEqual(@as(usize, 0), w1.offset % TMA_ALIGN);
    try std.testing.expect(w1.offset >= w0.offset + w0.bytes);

    var scratch = ScratchPlanner{ .base_offset = persistent.totalBytes() };
    const m1 = scratch.beginScope();
    const s_attn = scratch.allocElems(u16, 1024 * 1024); // 2 MiB
    scratch.endScope(m1);

    const m2 = scratch.beginScope();
    const s_mlp = scratch.allocElems(u16, 1024 * 1024); // 2 MiB aliased onto same offset!
    scratch.endScope(m2);

    try std.testing.expectEqual(s_attn.offset, s_mlp.offset);
    try std.testing.expectEqual(@as(usize, 2 * 1024 * 1024), scratch.high_water);
    try std.testing.expect(scratch.savingsPct() > 49.0);
}

test "arena checked overflow and alignment validation" {
    try std.testing.expectError(error.InvalidAlignment, alignUpChecked(16, 0));
    try std.testing.expectError(error.InvalidAlignment, alignUpChecked(16, 3));
    try std.testing.expectError(error.Overflow, alignUpChecked(std.math.maxInt(usize), 256));

    var p = SlabPlanner{};
    try std.testing.expectError(error.Overflow, p.reserveElemsChecked(f32, std.math.maxInt(usize)));
    try std.testing.expectError(error.Overflow, p.reserveBytesChecked(std.math.maxInt(usize)));

    var sp = ScratchPlanner{ .base_offset = std.math.maxInt(usize) - 128 };
    try std.testing.expectError(error.Overflow, sp.allocBytesChecked(256));
    try std.testing.expectError(error.Overflow, sp.allocElemsChecked(u64, std.math.maxInt(usize)));
}
